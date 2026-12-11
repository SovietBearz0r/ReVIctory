//! Clean-up of a finished module before it is written: the lowering emits
//! one instruction after another as the console code names them, and
//! nothing stands between it and the driver's compiler. Every pass here is
//! exact: the module computes the same values and has the same effects for
//! every input.
//!
//! - [`DEAD`]: instructions without an effect whose result nothing reads
//!   are left out (the lowering computes every dword of every register a
//!   console instruction writes; a guarded write reads the register's old
//!   value whether anything reads the new one or not).
//! - [`FOLD`]: integer arithmetic on constants is done here, and identities
//!   (`x + 0`, `x & -1`, a select between a value and itself, a cast there
//!   and back, a join of one value) give their operand. Float arithmetic is
//!   left alone: `x + 0.0` and `x * 1.0` are not `x` for every `x`.
//! - [`REUSE`]: an instruction without an effect whose operands are those
//!   of an earlier one that every path to it has run gives that one's
//!   result (a descriptor handle made again in each block, an index clamped
//!   again, a register read as a float again).
//! - [`FACTS`]: in the blocks only one side of a branch leads to, the
//!   branch's condition is that side's constant, and so is what the
//!   condition was made of (both terms of an `and` that held, the opposite
//!   comparison). The lowering branches on a lane's condition and then
//!   guards each instruction behind the branch with the same condition.
//! - [`LOADS`]: within a block, a read of the same place as an earlier read
//!   gives that one's result while no store, atomic, barrier or other call
//!   with an effect stands between them (another thread's unsynchronised
//!   store may fall between any two reads or before both: the title's code
//!   cannot tell which).
//! - [`DOM_LOADS`]: extends this to raw SRV loads across dominated blocks
//!   when every path from the first load is free of writes and barriers.
//!
//! Which passes run is `emit::shader_opt()` (`VICTORY_SHADER_OPT`), part of
//! the translation and so of the shader cache's key.

use std::collections::{HashMap, HashSet};

use super::{
    Attr, Bin, Cast, Const, Func, Inst, MdDef, Module, Op, Term, Ty, TypeDef, V, for_each_operand,
    pred, successors,
};

/// Space and root SRV slots populated by the host runtime (`SLOT_MEMORY_VAS`,
/// `SLOT_MEMORY`, `SLOT_STRIDES` in `victory-shader`): read-only tables never
/// written or aliased by shaders.
const HOST_TABLE_SPACE: u64 = 1;
const HOST_TABLE_SLOTS: [u64; 3] = [252, 254, 255];

/// Dead-code elimination.
pub const DEAD: u32 = 1;
/// Constants folded, identities removed.
pub const FOLD: u32 = 2;
/// One instruction for one value.
pub const REUSE: u32 = 4;
/// What a branch taken says about its condition.
pub const FACTS: u32 = 8;
/// One read for one place within a block, while nothing is stored.
pub const LOADS: u32 = 16;
/// Not a pass over the module: the lowering of a first-lane read in a
/// wave64 program run as two host waves skips the exchange that asks which
/// half has a lane where every lane is in EXEC (`valu.rs`,
/// `v_readfirstlane_b32`).
pub const FIRST: u32 = 32;
/// Not a pass over the module either: the lowering reads the dwords of one
/// console load (`s_buffer_load_dwordx2` to `x16` from an SRV, a
/// `global_load_dwordx2` to `x4`) by one call for every four of them, not
/// by a call each (`lower.rs`, `raw_dwords`). The same bytes are read.
/// From fxceless/victory-fork c36971b2. On an RX 7900 XTX it is worth nothing:
/// the yard's frame replayed turn by turn, dispatches and draws 18.47 -> 18.45
/// ms (12 loops) and 18.23 -> 18.16 (5 loops): the driver joins the loads.
pub const WIDE: u32 = 64;
/// Reuse raw SRV loads across blocks dominated by the original load, while
/// every path preserves its memory. Opt in (`VICTORY_SHADER_OPT=191`) until
/// replay timings are verified.
pub const DOM_LOADS: u32 = 128;
/// The passes over the module.
pub const MODULE: u32 = DEAD | FOLD | REUSE | FACTS | LOADS | DOM_LOADS;
/// Every pass.
pub const ALL: u32 = MODULE | FIRST | WIDE;
/// The established passes (`63`). [`WIDE`] (`127`) and [`DOM_LOADS`] (`191`)
/// can be opted into separately via `VICTORY_SHADER_OPT`.
pub const DEFAULT: u32 = ALL & !(WIDE | DOM_LOADS);

/// What the instructions a module writes use, of the features a shader
/// declares by flag (the validator's "flags must match usage").
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Usage {
    /// A wave or quad operation.
    pub wave_ops: bool,
    /// A rasterizer ordered view.
    pub rovs: bool,
    /// A 64-bit integer, as a result or an operand.
    pub int64: bool,
    /// A typed load of several components from a UAV.
    pub typed_uav_loads: bool,
    /// A handle from the view heap.
    pub heap_views: bool,
    /// A handle from the sampler heap.
    pub heap_samplers: bool,
    /// A 64-bit atomic.
    pub atomic64: bool,
    /// A 16-bit floating-point (`half`) or integer (`i16`) value.
    pub low_precision: bool,
    /// DXR 1.1 inline ray tracing (`RayQuery`, `VICTORY_HW_RT`).
    pub raytracing_tier_1_1: bool,
}

/// What makes two instructions without an effect the same value.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Key {
    BufferRead(usize, u32, Vec<V>),
    Bin(u8, u8, V, V),
    Cast(u8, Ty, V),
    Cmp(u8, V, V),
    Select(V, V, V),
    Extract(V, u32),
    Call(u32, Vec<V>),
    Gep(Ty, V, Vec<V>),
    Load(V),
}

/// The blocks reached from the entry, each after the blocks that dominate
/// it, and each block's children in the dominator tree.
struct Tree {
    order: Vec<usize>,
    idom: Vec<usize>,
    children: Vec<Vec<usize>>,
    /// Per block: the reached blocks that branch to it, once per edge.
    preds: Vec<Vec<usize>>,
}

/// The comparison that holds exactly when `p` does not (floats 0-15,
/// integers 32-41).
fn opposite(p: u8) -> u8 {
    match p {
        0..=15 => 15 - p,
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        pred::SGT => pred::SLE,
        pred::SLE => pred::SGT,
        pred::SGE => pred::SLT,
        _ => pred::SGE,
    }
}

fn swap_int_pred(p: u8) -> u8 {
    match p {
        pred::IUGT => pred::IULT,
        pred::IULT => pred::IUGT,
        pred::IUGE => pred::IULE,
        pred::IULE => pred::IUGE,
        pred::SGT => pred::SLT,
        pred::SLT => pred::SGT,
        pred::SGE => pred::SLE,
        pred::SLE => pred::SGE,
        _ => p,
    }
}

fn next_pow2_m1(u: u64) -> u64 {
    if u == 0 {
        0
    } else {
        u64::MAX >> u.leading_zeros()
    }
}

fn low_zero_mask(bits: u32, tz: u32) -> u64 {
    let tz = tz.min(bits);
    let keep = if tz >= 64 { 0 } else { !((1u64 << tz) - 1) };
    mask(bits) & keep
}

/// Sound unsigned upper bound and may-be-one bitmask for an integer value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct IntRange {
    max: u64,
    may_one: u64,
}

impl IntRange {
    fn new(bits: u32, max: u64, may_one: u64) -> Self {
        let m = mask(bits);
        let max = max.min(m);
        let mut may_one = may_one & m & next_pow2_m1(max);
        let max = max.min(may_one);
        may_one &= next_pow2_m1(max);
        Self { max, may_one }
    }

    fn top(bits: u32) -> Self {
        let m = mask(bits);
        Self { max: m, may_one: m }
    }

    fn exact(bits: u32, k: u64) -> Self {
        let k = k & mask(bits);
        Self { max: k, may_one: k }
    }

    fn clamp_max(self, bits: u32, cap: u64) -> Self {
        Self::new(bits, self.max.min(cap), self.may_one)
    }

    fn join(bits: u32, a: Self, b: Self) -> Self {
        Self::new(bits, a.max.max(b.max), a.may_one | b.may_one)
    }
}

/// What holds in the block being walked: values that are a known bit there,
/// comparisons (by their operands) with a known outcome, and unsigned upper
/// bounds on integer instructions.
#[derive(Default)]
struct Facts {
    bits: HashMap<V, bool>,
    compares: HashMap<(u8, V, V), bool>,
    max_u: HashMap<V, u64>,
    or_pairs: HashSet<(V, V)>,
}

impl Facts {
    fn pair_key(a: V, b: V) -> (V, V) {
        if a <= b { (a, b) } else { (b, a) }
    }

    fn record_or_pair(&mut self, a: V, b: V, learned: &mut Learned) {
        if a == b {
            return;
        }
        let key = Self::pair_key(a, b);
        if self.or_pairs.insert(key) {
            learned.or_pairs.push(key);
        }
    }

    fn has_or_pair(&self, a: V, b: V) -> bool {
        self.or_pairs.contains(&Self::pair_key(a, b))
    }
}

/// The facts a block added, to forget when its part of the tree is done.
#[derive(Default)]
struct Learned {
    bits: Vec<V>,
    compares: Vec<(u8, V, V)>,
    max_u: Vec<(V, Option<u64>)>,
    or_pairs: Vec<(V, V)>,
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { !0 } else { (1 << bits) - 1 }
}

/// `x` of `bits` bits as a signed number.
fn signed(bits: u32, x: u64) -> i64 {
    if bits < 64 && x >> (bits - 1) & 1 != 0 {
        (x | !mask(bits)) as i64
    } else {
        x as i64
    }
}

/// What `v` stands for after the replacements so far.
fn resolve(repl: &[Option<V>], mut v: V) -> V {
    while let V::Inst(i) = v {
        match repl[i as usize] {
            Some(r) => v = r,
            None => break,
        }
    }
    v
}

/// Replaces every value `op` reads by `f` of it.
fn map_operands(op: &mut Op, mut f: impl FnMut(V) -> V) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => *v = f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            *a = f(*a);
            *b = f(*b);
            *c = f(*c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(|a| *a = f(*a)),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| x.0 = f(x.0)),
        Op::Gep(_, p, idx) => {
            *p = f(*p);
            idx.iter_mut().for_each(|i| *i = f(*i));
        }
    }
}

/// What a call does besides returning its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Effect {
    /// Nothing, and the result depends on the arguments alone for the whole
    /// run of the shader (arithmetic, handles, inputs, constant buffers,
    /// resource sizes).
    Pure,
    /// Nothing, but the result depends on memory a store may change
    /// (buffer and texture reads).
    Reads,
    /// Nothing, but the result depends on which lanes run the instruction
    /// (wave and quad operations).
    Lanes,
    /// Stores, atomics, barriers, outputs, discards: always kept.
    Writes,
}

pub(super) fn effect(f: &Func) -> Effect {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    match f.attr {
        Some(Attr::ReadNone) => Effect::Pure,
        // A shader cannot write a constant buffer, resize a resource, or change its lane index.
        Some(Attr::ReadOnly)
            if name.starts_with("cbufferLoadLegacy")
                || name.starts_with("getDimensions")
                || name == "waveGetLaneIndex" =>
        {
            Effect::Pure
        }
        Some(Attr::ReadOnly) if name.starts_with("wave") => Effect::Lanes,
        Some(Attr::ReadOnly) => Effect::Reads,
        // Declared with the attribute of calls that have effects, and have
        // none: they read the other lanes' values.
        _ if name.starts_with("wave") || name.starts_with("quad") => Effect::Lanes,
        _ => Effect::Writes,
    }
}

impl Module {
    /// Runs the clean-up passes named in `passes` ([`ALL`]: every one).
    pub fn optimise(&mut self, passes: u32) {
        #[cfg(feature = "profiling")]
        let _optimise = crate::profile::span("module.optimise");
        macro_rules! time_pass {
            ($pass:literal, $call:expr) => {{
                #[cfg(feature = "profiling")]
                let _pass = crate::profile::span($pass);
                $call
            }};
        }
        if passes & (FOLD | REUSE | FACTS | LOADS | DOM_LOADS) != 0 {
            // Values merged in one round can make two joins the same in
            // the next (a loop's registers that only go round), and a
            // branch that goes one way leaves blocks with one way in.
            for _ in 0..4 {
                // (What is finite is looked at again once a round has joined
                // the values it made the same.)
                self.nonfinite_cache = None;
                let mut changed = time_pass!("opt.merge", self.merge(passes));
                if passes & FOLD != 0 {
                    changed |= time_pass!("opt.narrow_guarded_selects", self.narrow_guarded_selects());
                    changed |= time_pass!("opt.prune", self.prune());
                    changed |= time_pass!("opt.simplify_cfg", self.simplify_cfg());
                }
                if passes & REUSE != 0 {
                    changed |= time_pass!("opt.hoist_loop_invariant", self.hoist_loop_invariant(passes & DOM_LOADS != 0));
                    changed |= time_pass!("opt.hoist_heap_handles", self.hoist_heap_handles());
                }
                if passes & FOLD != 0 {
                    changed |= time_pass!("opt.fold_uniform_wave_reads", self.fold_uniform_wave_reads());
                    changed |= time_pass!("opt.collapse_invariant_wave_waterfalls", self.collapse_invariant_wave_waterfalls());
                }
                if !changed {
                    break;
                }
            }
        }
        if passes & DEAD != 0 {
            time_pass!("opt.drop_dead", self.drop_dead());
            if passes & FOLD != 0 && time_pass!("opt.simplify_cfg", self.simplify_cfg()) {
                time_pass!("opt.drop_dead", self.drop_dead());
            }
        }
    }

    /// Per function: what a call of it does.
    pub(super) fn effects(&self) -> Vec<Effect> {
        self.funcs.iter().map(effect).collect()
    }

    /// The blocks reached from the entry.
    pub(super) fn reached(&self) -> Vec<bool> {
        let mut seen = vec![false; self.blocks.len()];
        if self.blocks.is_empty() {
            return seen;
        }
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        seen
    }

    fn dominator_tree(&self) -> Tree {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
        // Reverse postorder, as `write` lays the blocks out.
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let order = post;
        let mut number = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            number[b] = k;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &order {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        // Immediate dominators (Cooper, Harvey and Kennedy's iteration).
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &order[1..] {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while number[x] > number[y] {
                            x = idom[x];
                        }
                        while number[y] > number[x] {
                            y = idom[y];
                        }
                    }
                    new = x;
                }
                if idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let mut children = vec![Vec::new(); n];
        for &b in &order[1..] {
            children[idom[b]].push(b);
        }
        Tree {
            order,
            idom,
            children,
            preds,
        }
    }

    fn bool_not(&self, v: V) -> Option<V> {
        let V::Inst(xi) = v else { return None };
        let Op::Bin(Bin::Xor, x, y) = self.insts[xi as usize].op else {
            return None;
        };
        if self.int_k(y) == Some((1, 1)) {
            Some(x)
        } else if self.int_k(x) == Some((1, 1)) {
            Some(y)
        } else {
            None
        }
    }

    /// Notes that `v` (an i1) is `holds` in the block being walked, and what
    /// follows from it for the values `v` was made of.
    fn learn(&self, v: V, holds: bool, facts: &mut Facts, learned: &mut Learned, depth: u32) {
        let V::Inst(i) = v else { return };
        if facts.bits.contains_key(&v) {
            return;
        }
        facts.bits.insert(v, holds);
        learned.bits.push(v);
        if depth == 0 {
            return;
        }
        match self.insts[i as usize].op {
            // Both terms of an `and` that holds hold; neither of an `or`
            // that does not.
            Op::Bin(Bin::And, a, b) if holds => {
                self.learn(a, true, facts, learned, depth - 1);
                self.learn(b, true, facts, learned, depth - 1);
            }
            Op::Bin(Bin::Or, a, b) => {
                if holds {
                    facts.record_or_pair(a, b, learned);
                } else {
                    self.learn(a, false, facts, learned, depth - 1);
                    self.learn(b, false, facts, learned, depth - 1);
                }
            }
            Op::Bin(Bin::Xor, a, b) => {
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k),
                    (Some((1, k)), None) => (b, k),
                    _ => return,
                };
                self.learn(x, holds != (k != 0), facts, learned, depth - 1);
            }
            Op::Select(c, t, f) if self.int_bits(self.insts[i as usize].ty) == Some(1) => {
                let kt = self.int_k(t).map(|k| k.1);
                let kf = self.int_k(f).map(|k| k.1);
                if holds {
                    if kt == Some(0) {
                        self.learn(c, false, facts, learned, depth - 1);
                        self.learn(f, true, facts, learned, depth - 1);
                    } else if kf == Some(0) {
                        self.learn(c, true, facts, learned, depth - 1);
                        self.learn(t, true, facts, learned, depth - 1);
                    } else if kt == Some(1) {
                        facts.record_or_pair(c, f, learned);
                    }
                } else if kt == Some(1) {
                    self.learn(c, false, facts, learned, depth - 1);
                    self.learn(f, false, facts, learned, depth - 1);
                } else if kf == Some(1) {
                    self.learn(c, true, facts, learned, depth - 1);
                    self.learn(t, false, facts, learned, depth - 1);
                } else if kt == Some(0)
                    && let Some(nf) = self.bool_not(f)
                {
                    facts.record_or_pair(c, nf, learned);
                }
            }
            // The opposite comparison of the same operands, plus any unsigned
            // upper bound implied for integer comparisons against a constant.
            Op::Cmp(p, a, b) => {
                let key = (opposite(p), a, b);
                if let std::collections::hash_map::Entry::Vacant(e) = facts.compares.entry(key) {
                    e.insert(!holds);
                    learned.compares.push(key);
                }
                if (pred::EQ..=pred::SLE).contains(&p) {
                    let ep = if holds { p } else { opposite(p) };
                    let bound = if let (V::Inst(_), Some((bits, k))) = (a, self.int_k(b)) {
                        Some((a, bits, k, ep))
                    } else if let (Some((bits, k)), V::Inst(_)) = (self.int_k(a), b) {
                        Some((b, bits, k, swap_int_pred(ep)))
                    } else {
                        None
                    };
                    if let Some((x, bits, k, np)) = bound {
                        let nonneg_pair = || {
                            bits > 1
                                && k < (1u64 << (bits - 1))
                                && self
                                    .int_range(x, facts)
                                    .is_some_and(|(_, r)| r.max < (1u64 << (bits - 1)))
                        };
                        let cap = match np {
                            pred::IULT => k.checked_sub(1),
                            pred::IULE | pred::EQ => Some(k),
                            pred::SLT if nonneg_pair() => k.checked_sub(1),
                            pred::SLE if nonneg_pair() => Some(k),
                            _ => None,
                        };
                        if let Some(cap) = cap
                            && facts.max_u.get(&x).is_none_or(|&old| cap < old)
                        {
                            let prev = facts.max_u.insert(x, cap);
                            learned.max_u.push((x, prev));
                        }
                    }
                }
            }
            _ => {}
        }
    }

    /// Simplifies boolean/select expressions implied by dominated [`Facts`].
    fn fold_with_facts(&self, facts: &Facts, i: u32, yes: V) -> Option<V> {
        match self.insts[i as usize].op {
            Op::Bin(Bin::Or, a, b) if facts.has_or_pair(a, b) => Some(yes),
            Op::Select(c, t, f) => {
                let V::Inst(fi) = f else { return None };
                match self.insts[fi as usize].op {
                    Op::Bin(Bin::And, p, q)
                        if (p == t && facts.has_or_pair(c, q))
                            || (q == t && facts.has_or_pair(c, p)) =>
                    {
                        Some(t)
                    }
                    Op::Select(c2, t2, _) if t2 == t && facts.has_or_pair(c, c2) => Some(t),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn int_bits(&self, ty: Ty) -> Option<u32> {
        match self.types[ty.0 as usize] {
            TypeDef::Int(bits) => Some(bits),
            _ => None,
        }
    }

    /// An integer constant's width and value (the bits of that width).
    pub fn int_k(&self, v: V) -> Option<(u32, u64)> {
        let V::Const(i) = v else { return None };
        let (ty, Const::Int(x)) = &self.consts[i as usize] else {
            return None;
        };
        let bits = self.int_bits(*ty)?;
        Some((bits, *x as u64 & mask(bits)))
    }

    /// The bits of a 32-bit float that is a constant, given as one or as a
    /// cast of an integer constant.
    pub fn float_k(&self, v: V) -> Option<f32> {
        let (v, cast) = match v {
            V::Inst(i) => match self.insts[i as usize].op {
                Op::Cast(Cast::Bitcast, x) => (x, true),
                _ => return None,
            },
            _ => (v, false),
        };
        let V::Const(i) = v else { return None };
        match &self.consts[i as usize].1 {
            Const::Float(bits) if !cast => Some(f32::from_bits(*bits)),
            Const::Int(_) if cast => {
                let (bits, x) = self.int_k(v)?;
                (bits == 32).then_some(f32::from_bits(x as u32))
            }
            _ => None,
        }
    }

    /// The bits of a 16-bit half float that is a constant, given as one or as a
    /// cast of a 16-bit integer constant.
    pub fn half_k(&self, v: V) -> Option<u16> {
        let (v, cast) = match v {
            V::Inst(i) => match self.insts[i as usize].op {
                Op::Cast(Cast::Bitcast, x) => (x, true),
                _ => return None,
            },
            _ => (v, false),
        };
        let V::Const(i) = v else { return None };
        match &self.consts[i as usize].1 {
            Const::Half(bits) if !cast => Some(*bits),
            Const::Int(_) if cast => {
                let (bits, x) = self.int_k(v)?;
                (bits == 16).then_some(x as u16)
            }
            _ => None,
        }
    }

    /// For a float that is a number and not an infinity whatever the program
    /// reads: a power of two its magnitude does not pass.
    pub fn bounded(&self, v: V, depth: u32) -> Option<f32> {
        self.bounded_in(v, depth, false)
    }

    /// [`Module::bounded`]; `joins`: through joins (a register's join is of
    /// integers, read as a float by a cast).
    fn bounded_in(&self, v: V, depth: u32, joins: bool) -> Option<f32> {
        if let Some(k) = self.float_k(v) {
            return k.is_finite().then(|| k.abs().max(1e-30).log2().ceil());
        }
        let V::Inst(i) = v else { return None };
        let depth = depth.checked_sub(1)?;
        let of = |v: V| self.bounded_in(v, depth, joins);
        if joins && !matches!(self.types[self.type_of(v).0 as usize], TypeDef::Float) {
            // An integer register: only as the bits of a float it holds.
            return match &self.insts[i as usize].op {
                Op::Phi(incoming) if !incoming.is_empty() => {
                    let mut most = f32::MIN;
                    for &(x, _) in incoming {
                        most = most.max(of(x)?);
                    }
                    Some(most)
                }
                Op::Cast(Cast::Bitcast, x) if matches!(self.types[self.type_of(*x).0 as usize], TypeDef::Float) => of(*x),
                Op::Select(_, a, b) => Some(of(*a)?.max(of(*b)?)),
                _ => None,
            };
        }
        if joins {
            match &self.insts[i as usize].op {
                Op::Phi(incoming) if !incoming.is_empty() => {
                    let mut most = f32::MIN;
                    for &(x, _) in incoming {
                        most = most.max(of(x)?);
                    }
                    return Some(most);
                }
                Op::Cast(Cast::Bitcast, x) => {
                    // A float kept in an integer register, or such a register read.
                    if let Some(b) = of(*x) {
                        return Some(b);
                    }
                }
                _ => {}
            }
        }
        // (A power that overflows, or might with rounding, is no bound.)
        let held = |b: f32| (b < 126.0).then_some(b);
        match &self.insts[i as usize].op {
            Op::Cast(Cast::UiToFp | Cast::SiToFp, _) => Some(32.0),
            Op::Cast(Cast::Bitcast, x) => match *x {
                V::Inst(j) => match self.insts[j as usize].op {
                    Op::Cast(Cast::Bitcast, y) if self.type_of(y) == self.type_of(v) => of(y),
                    _ => None,
                },
                _ => None,
            },
            Op::Bin(Bin::Mul, a, b) => held(of(*a)? + of(*b)?),
            Op::Bin(Bin::Add | Bin::Sub, a, b) => held(of(*a)?.max(of(*b)?) + 1.0),
            Op::Bin(Bin::SDiv | Bin::UDiv, a, b) => {
                let k = self.float_k(*b).filter(|k| k.is_finite() && *k != 0.0)?;
                held(of(*a)? - k.abs().log2().floor() + 1.0)
            }
            Op::Select(_, a, b) => Some(of(*a)?.max(of(*b)?)),
            Op::Call(_, args) => {
                let (_, code) = self.int_k(*args.first()?)?;
                match (code, &args[1..]) {
                    // Saturated, a fraction, a cosine or sine (of a number).
                    (7, [_]) => Some(0.0),
                    (6, [x]) => of(*x),
                    (22 | 12 | 13, [x]) => of(*x).map(|_| 0.0),
                    (21, [x]) => of(*x).and_then(|e| (e <= 6.0).then(|| 2.0f32.powf(e).ceil().max(0.0))),
                    (24, [x]) => {
                        let e = of(*x)?;
                        self.exact_nonneg(*x, depth, joins).then(|| (e * 0.5).ceil())
                    }
                    (26..=29, [x]) => held(of(*x)? + 1.0),
                    // Of two numbers; or one of them the other way round: the
                    // minimum (36) of a constant and a maximum of another.
                    (35 | 36, [a, b]) => match (of(*a), of(*b)) {
                        (Some(x), Some(y)) => Some(x.max(y)),
                        _ => {
                            let other = if code == 35 { 36 } else { 35 };
                            let (inner, k) = if self.float_k(*b).is_some() { (*a, *b) } else { (*b, *a) };
                            let k = self.float_k(k).and_then(|_| of(k))?;
                            let V::Inst(j) = self.strip(inner) else { return None };
                            let Op::Call(_, inner) = &self.insts[j as usize].op else { return None };
                            let (_, code) = self.int_k(*inner.first()?)?;
                            let low = inner[1..].iter().find(|x| self.float_k(**x).is_some())?;
                            (code == other).then_some(())?;
                            Some(k.max(of(*low)?))
                        }
                    },
                    (46, [a, b, c]) => held((of(*a)? + of(*b)?).max(of(*c)?) + 1.0),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Whether `v` (already known finite by [`Module::bounded_in`]) is
    /// guaranteed `>= 0.0` (exact, no approximations).
    fn exact_nonneg(&self, v: V, depth: u32, joins: bool) -> bool {
        if let Some(k) = self.float_k(v) {
            return k.is_finite() && k >= 0.0;
        }
        let Some(depth) = depth.checked_sub(1) else { return false };
        let V::Inst(i) = self.strip(v) else { return false };
        let inst = &self.insts[i as usize];
        let float = matches!(self.types[inst.ty.0 as usize], TypeDef::Float);
        match &inst.op {
            Op::Cast(Cast::UiToFp, _) => true,
            Op::Bin(Bin::Add, a, b) if float => {
                self.exact_nonneg(*a, depth, joins) && self.exact_nonneg(*b, depth, joins)
            }
            Op::Bin(Bin::Mul, a, b) if float => {
                (self.strip(*a) == self.strip(*b) && self.bounded_in(*a, depth, joins).is_some())
                    || (self.exact_nonneg(*a, depth, joins) && self.exact_nonneg(*b, depth, joins))
            }
            Op::Select(_, a, b) if float => {
                self.exact_nonneg(*a, depth, joins) && self.exact_nonneg(*b, depth, joins)
            }
            Op::Call(_, args) => {
                let Some((_, code)) = args.first().and_then(|a| self.int_k(*a)) else { return false };
                match (code, &args[1..]) {
                    (7, [_]) => true,
                    (6 | 22, [x]) => self.bounded_in(*x, depth, joins).is_some(),
                    (21, [x]) => self.bounded_in(*x, depth, joins).is_some_and(|e| e <= 6.0),
                    (24, [x]) => self.bounded_in(*x, depth, joins).is_some() && self.exact_nonneg(*x, depth, joins),
                    (35, [a, b]) => {
                        (self.exact_nonneg(*a, depth, joins) && self.bounded_in(*b, depth, joins).is_some())
                            || (self.exact_nonneg(*b, depth, joins) && self.bounded_in(*a, depth, joins).is_some())
                    }
                    (36, [a, b]) => self.exact_nonneg(*a, depth, joins) && self.exact_nonneg(*b, depth, joins),
                    (46, [a, b, c]) => {
                        self.exact_nonneg(*c, depth, joins)
                            && ((self.strip(*a) == self.strip(*b) && self.bounded_in(*a, depth, joins).is_some())
                                || (self.exact_nonneg(*a, depth, joins) && self.exact_nonneg(*b, depth, joins)))
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// A legacy product's select ([`Module::legacy`]),
    /// `select(a == 0 || b == 0, 0, a * b)`, now that every join is known:
    /// the product where both factors are finite, a test of `a` alone where
    /// `a` is (if `a` is 0 the product is 0 whatever `b` is; if not, `a * b`
    /// is the legacy product, an infinity or no number of `b` included), and
    /// likewise of `b`. Finite is [`Module::bounded_late`], and with
    /// [`Module::finite_reads`] also [`Module::finite_data`].
    fn legacy_product(&mut self, i: u32, changed: &mut bool) -> Option<V> {
        let Op::Select(cond, zero, m) = self.insts[i as usize].op else { return None };
        if self.float_k(zero) != Some(0.0) {
            return None;
        }
        let V::Inst(mi) = m else { return None };
        let Op::Bin(Bin::Mul, a, b) = self.insts[mi as usize].op else { return None };
        let test_of = |s: &Self, c: V, x: V| match c {
            V::Inst(ci) => matches!(s.insts[ci as usize].op,
                Op::Cmp(p, y, k) if p == pred::OEQ && y == x && s.float_k(k) == Some(0.0)),
            _ => false,
        };
        // (Only the form the lowering makes, or one test left of it.)
        let (ta, tb) = match cond {
            V::Inst(ci) => match self.insts[ci as usize].op {
                Op::Bin(Bin::Or, x, y) if test_of(self, x, a) && test_of(self, y, b) => (Some(x), Some(y)),
                _ if test_of(self, cond, a) => (Some(cond), None),
                _ if test_of(self, cond, b) => (None, Some(cond)),
                _ => return None,
            },
            _ => return None,
        };
        if self.strip(a) == self.strip(b) {
            LEGACY_DROPPED.set(LEGACY_DROPPED.get() + 1);
            let fm = self.fast_math;
            if fm != 0 {
                self.set_flags(m, fm);
            }
            return Some(m);
        }
        if self.finite_reads && self.nonfinite_cache.is_none() {
            self.nonfinite_cache = Some(self.nonfinite());
        }
        let nf = self.nonfinite_cache.as_deref().unwrap_or(&[]);
        let finite = |x: V| self.bounded_late(x) || self.finite_reads && self.finite_data(x, nf);
        let nonzero = |x: V| {
            self.float_k(x).is_some_and(|k| k != 0.0 && k.is_finite())
                || (self.finite_reads
                    && (self.floor(x, nf).is_some_and(|f| f > 0.0)
                        || self.ceiling(x, nf).is_some_and(|c| c < 0.0)))
        };
        let (fa, fb) = (finite(a), finite(b));
        let need_a = !fb && !nonzero(a);
        let need_b = !fa && !nonzero(b);
        if !need_a && !need_b {
            LEGACY_DROPPED.set(LEGACY_DROPPED.get() + 1);
            let fm = self.fast_math;
            if fm != 0 {
                self.set_flags(m, fm);
            }
            return Some(m);
        }
        let keep = match (need_a, need_b, ta, tb) {
            (true, false, Some(t), Some(_)) => t,
            (false, true, Some(_), Some(t)) => t,
            _ => return None,
        };
        self.insts[i as usize].op = Op::Select(keep, zero, m);
        *changed = true;
        None
    }

    /// [`Module::bounded`], through joins whose values are all bounded (none
    /// of a loop: a join met again on the way is no bound).
    pub fn bounded_late(&self, v: V) -> bool {
        self.bounded_in(v, 12, true).is_some()
    }

    /// Whether the 32-bit value `v` (a float, or an integer whose bits are
    /// read as one) is a number and not an infinity when everything the
    /// program reads is: what memory, constants and inputs hold, and what
    /// other lanes send, is taken to be finite, and so are sums and products
    /// of finite values (no overflow). Only what the program makes itself can
    /// be an infinity or no number: a quotient, a reciprocal square root, a
    /// logarithm or a square root of what may be 0 or below, a power, the
    /// registers it keeps in arrays. A saturation and a clamp between two
    /// constants are numbers whatever they are given; a component times the
    /// reciprocal length of its vector is taken to be one (no underflow: the
    /// length is 0 only where the component is, and the legacy product is 0).
    /// 16-bit arithmetic is as finite as what it is given (no overflow).
    /// (`VICTORY_LEGACY_MUL=data`, an approximation; [`Module::bounded`] is
    /// the exact test.) `nonfinite`: [`Module::nonfinite`].
    pub fn finite_data(&self, v: V, nonfinite: &[bool]) -> bool {
        match v {
            V::Inst(i) => !nonfinite.get(i as usize).copied().unwrap_or(true),
            V::Const(_) => self.const_finite(v),
            _ => false,
        }
    }

    /// A constant's value, or its bits read as a float, is finite.
    fn const_finite(&self, v: V) -> bool {
        if let Some(k) = self.float_k(v) {
            return k.is_finite();
        }
        if let V::Const(i) = v
            && let Const::Half(bits) = self.consts[i as usize].1
        {
            return (bits & 0x7C00) != 0x7C00;
        }
        self.int_k(v).is_some_and(|(bits, x)| bits != 32 || f32::from_bits(x as u32).is_finite())
    }

    /// Per instruction: whether its value may be an infinity or no number in
    /// [`Module::finite_data`]'s sense. Taken to be finite at first, then
    /// marked where an operand or the operation itself may not be, until
    /// nothing changes (so a loop's join stays finite only if each step is).
    /// Joins must be complete.
    pub fn nonfinite(&self) -> Vec<bool> {
        let mut nf = vec![false; self.insts.len()];
        loop {
            let mut changed = false;
            for i in 0..self.insts.len() {
                if !nf[i] && self.may_be_nonfinite(i, &nf) {
                    nf[i] = true;
                    changed = true;
                }
            }
            if !changed {
                return nf;
            }
        }
    }

    fn may_be_nonfinite(&self, i: usize, nf: &[bool]) -> bool {
        let inst = &self.insts[i];
        let float = matches!(self.types[inst.ty.0 as usize], TypeDef::Float);
        let half = matches!(self.types[inst.ty.0 as usize], TypeDef::Half);
        let bad = |x: V| !self.finite_data(x, nf);
        match &inst.op {
            Op::Cast(Cast::Bitcast | Cast::FpExt, x) => bad(*x),
            // Narrowing `f32 -> half` can overflow finite inputs `|x| >= 65520`
            // to `+-Inf`, so stay conservative.
            Op::Cast(Cast::FpTrunc, _) => true,
            // Integers made from floats or other integers, and floats from
            // integers.
            Op::Cast(_, _) => false,
            Op::Bin(Bin::Add | Bin::Sub | Bin::Mul, a, b) if half => bad(*a) || bad(*b),
            Op::Bin(_, _, _) if half => true,
            Op::Bin(Bin::SDiv | Bin::UDiv, a, b) if float => {
                // (A quotient by a constant that is not zero, or by a value
                // kept strictly above or below 0, of a finite number.)
                let by = self.float_k(*b).is_some_and(|k| k != 0.0 && k.is_finite())
                    || self.floor(*b, nf).is_some_and(|f| f > 0.0)
                    || self.ceiling(*b, nf).is_some_and(|c| c < 0.0);
                !by || bad(*a)
            }
            Op::Bin(Bin::Add | Bin::Sub | Bin::Mul, a, b) if float => bad(*a) || bad(*b),
            Op::Bin(_, _, _) if float => true,
            // A sign or magnitude taken with a mask keeps an infinity.
            Op::Bin(Bin::And | Bin::Or | Bin::Xor, a, b) => match (self.int_k(*a), self.int_k(*b)) {
                (_, Some(_)) => bad(*a),
                (Some(_), _) => bad(*b),
                _ => bad(*a) || bad(*b),
            },
            // Other integer arithmetic: the bits of a number it computes.
            Op::Bin(_, _, _) => false,
            // A legacy product of a component and the reciprocal length of
            // its vector (a normalisation): the length is 0 only where every
            // component is (no underflow), and then the product is 0.
            Op::Select(_, _, m) if self.legacy.contains(&(i as u32)) && self.normalised(*m, nf) => false,
            Op::Select(cond, a, b) => {
                let (ba, bb) = (bad(*a), bad(*b));
                !((!ba && !bb)
                    || (ba && !bb && self.select_branch_guarded(*cond, true, *a, nf))
                    || (!ba && bb && self.select_branch_guarded(*cond, false, *b, nf)))
            }
            Op::Phi(incoming) => incoming.is_empty() || incoming.iter().any(|&(x, _)| bad(x)),
            Op::Extract(x, _) => {
                let read = match *x {
                    V::Inst(j) => matches!(&self.insts[j as usize].op, Op::Call(_, args)
                        if args.first().and_then(|a| self.int_k(*a)).is_some_and(|(_, code)| reads_data(code))),
                    _ => false,
                };
                float && !read
            }
            Op::Call(_, args) => {
                let Some((_, code)) = args.first().and_then(|a| self.int_k(*a)) else { return true };
                match (code, &args[1..]) {
                    // Inputs and values of other lanes.
                    (4 | 81 | 137 | 89 | 90 | 91, _) => false,
                    (114 | 115 | 116 | 117 | 118 | 119 | 121 | 122 | 123 | 125 | 126, [x, ..]) => bad(*x),
                    // A saturation is a number whatever it is given (no number
                    // gives 0), and so is a clamp between two constants.
                    (7, [_]) => false,
                    (35 | 36, [_, _]) if self.bounded(V::Inst(i as u32), 2).is_some() => false,
                    // Absolute value, fraction, roundings, cosine and sine.
                    (6 | 22 | 26..=29 | 12 | 13, [x]) => bad(*x),
                    (35 | 36, [a, b]) => bad(*a) || bad(*b),
                    (46, [a, b, c]) => bad(*a) || bad(*b) || bad(*c),
                    // A square root of a value not below 0; a reciprocal
                    // square root and a logarithm of one kept above 0
                    // (`rsqrt(max(x, 1e-6))`, the normalisations); `exp2` of a
                    // bounded exponent (`<= 64`, never overflows `f32`) or
                    // `pow(sat, pos_exp)` (`exp2(log2([0, 1]) * pos_exp)`).
                    (21, [x]) => {
                        let ok = self.bounded_in(*x, 6, true).is_some_and(|e| e <= 6.0)
                            || (self.finite_data(*x, nf) && self.ceiling(*x, nf).is_some_and(|hi| hi <= 64.0))
                            || self.pow_exp_finite(*x, nf);
                        !ok
                    }
                    (24, [x]) => !self.floor(*x, nf).is_some_and(|f| f >= 0.0),
                    (23 | 25, [x]) => !self.floor(*x, nf).is_some_and(|f| f > 0.0),
                    // A 16-bit float made and widened again (the 16-bit
                    // arithmetic): as finite as what it was made of, the bits
                    // of halves read from memory being data.
                    (130 | 131, [x]) => bad(*x),
                    // Integer results (thread ids, bit counts ...) are data;
                    // other floats (powers ...) are not.
                    _ => float,
                }
            }
            // Constant tables (immutable LUTs) and LDS (`space == 3`) are finite
            // in `finite_data` mode, just like buffer/texture reads; writable
            // private arrays stay conservative.
            Op::Load(p) => {
                let mut cur = *p;
                for _ in 0..4 {
                    match cur {
                        V::Inst(j) => match &self.insts[j as usize].op {
                            Op::Gep(_, base, _) | Op::Cast(Cast::Bitcast, base) => cur = *base,
                            _ => break,
                        },
                        _ => break,
                    }
                }
                match cur {
                    V::Global(g) => {
                        let gl = &self.globals[g as usize];
                        !(gl.space == 3 || (gl.init.is_some() && !gl.writable))
                    }
                    _ => true,
                }
            }
            // Atomics' old values and other effects.
            _ => true,
        }
    }

    /// Whether `x` is a non-NaN `<= 64.0` exponent for `exp2(x)` — in
    /// particular `log2(base) * exp` (or `legacy_mul(log2(base), exp)`) where
    /// `base` is in `[0, 1]` (so `log2(base)` is in `[-inf, 0]`, never NaN)
    /// and `exp` is finite `>= 0` (either strictly `> 0`, or via legacy mul so
    /// `-inf * 0 = 0`). `exp2(-inf) = 0.0` is finite!
    fn pow_exp_finite(&self, x: V, nf: &[bool]) -> bool {
        let log2_of = |v: V| match self.strip(v) {
            V::Inst(j) => match &self.insts[j as usize].op {
                Op::Call(_, args) if args.len() == 2 && self.int_k(args[0]).is_some_and(|k| k.1 == 23) => Some(args[1]),
                _ => None,
            },
            _ => None,
        };
        let check_base = |base: V| {
            self.floor(base, nf).is_some_and(|lo| lo >= 0.0)
                && self.ceiling(base, nf).is_some_and(|hi| hi <= 1.0)
        };
        // Direct `log2(base)` with `base` in `[0, 1]` has `log2(base) in [-inf, 0]`.
        if let Some(base) = log2_of(x)
            && check_base(base)
        {
            return true;
        }
        let V::Inst(xi) = self.strip(x) else { return false };
        let (is_legacy, mul_v) = match self.insts[xi as usize].op {
            Op::Select(_, zero, m) if self.legacy.contains(&xi) && self.float_k(zero) == Some(0.0) => (true, m),
            _ => (false, V::Inst(xi)),
        };
        let V::Inst(mi) = self.strip(mul_v) else { return false };
        let Op::Bin(Bin::Mul, p, q) = self.insts[mi as usize].op else { return false };
        let (base, exp) = match (log2_of(p), log2_of(q)) {
            (Some(base), _) => (base, q),
            (_, Some(base)) => (base, p),
            _ => return false,
        };
        if !check_base(base) || !self.finite_data(exp, nf) {
            return false;
        }
        let Some(exp_lo) = self.floor(exp, nf) else { return false };
        if is_legacy { exp_lo >= 0.0 } else { exp_lo > 0.0 }
    }

    /// `m` is `c × rsqrt(s)` with `c` finite and `s` a sum of squares of
    /// finite values, `c²` among them, OR `c × (1.0 / s)` with `s` a sum of
    /// non-negative finite terms including `c` or `c²`.
    fn normalised(&self, m: V, nf: &[bool]) -> bool {
        let V::Inst(mi) = m else { return false };
        let Op::Bin(Bin::Mul, p, q) = self.insts[mi as usize].op else { return false };
        let rsqrt_of = |x: V| match x {
            V::Inst(j) => match &self.insts[j as usize].op {
                Op::Call(_, args) if args.len() == 2 && self.int_k(args[0]).is_some_and(|k| k.1 == 25) => Some(args[1]),
                _ => None,
            },
            _ => None,
        };
        let rcp_of = |x: V| match x {
            V::Inst(j) => match &self.insts[j as usize].op {
                Op::Bin(Bin::SDiv | Bin::UDiv, num, den) if self.float_k(*num).is_some_and(|k| k.is_finite()) => {
                    Some(*den)
                }
                _ => None,
            },
            _ => None,
        };
        if let Some((c, s)) = match (rsqrt_of(p), rsqrt_of(q)) {
            (_, Some(s)) => Some((p, s)),
            (Some(s), _) => Some((q, s)),
            _ => None,
        } {
            if !self.finite_data(c, nf) {
                return false;
            }
            let mut squares = Vec::new();
            let base = self.strip_sign(c);
            return self.sum_of_squares(s, nf, &mut squares, 8)
                && (squares.contains(&self.strip(c)) || squares.contains(&base));
        }
        let (c, s) = match (rcp_of(p), rcp_of(q)) {
            (_, Some(s)) => (p, s),
            (Some(s), _) => (q, s),
            _ => return false,
        };
        if !self.finite_data(c, nf) {
            return false;
        }
        let mut terms = Vec::new();
        let base = self.strip_sign(c);
        self.sum_of_nonneg(s, nf, &mut terms, 8) && (terms.contains(&self.strip(c)) || terms.contains(&base))
    }

    /// Strips bitcasts plus float negation/abs (`0 - x`, `FAbs(x)`,
    /// sign-bit flip/clear) so `-c * rsqrt(...)` and `|c| * rsqrt(...)` match `c`.
    fn strip_sign(&self, v: V) -> V {
        let mut cur = self.strip(v);
        for _ in 0..4 {
            let V::Inst(i) = cur else { break };
            match &self.insts[i as usize].op {
                Op::Bin(Bin::Sub, z, x) if self.float_k(*z) == Some(0.0) => cur = self.strip(*x),
                Op::Bin(Bin::Xor, x, m) if self.int_k(*m) == Some((32, 0x8000_0000)) => cur = self.strip(*x),
                Op::Bin(Bin::And, x, m) if self.int_k(*m) == Some((32, 0x7FFF_FFFF)) => cur = self.strip(*x),
                Op::Call(_, args) if args.len() == 2 && self.int_k(args[0]).is_some_and(|k| k.1 == 6) => {
                    cur = self.strip(args[1]);
                }
                _ => break,
            }
        }
        cur
    }

    /// Checks whether `cond` being `taken` guarantees that `branch_val`
    /// (typically a guarded division `a / d`, `rsqrt(d)`, `sqrt(d)`, or
    /// `log2(d)`) is finite.
    fn select_branch_guarded(&self, cond: V, taken: bool, branch_val: V, nf: &[bool]) -> bool {
        let V::Inst(ci) = cond else { return false };
        let Op::Cmp(p, lhs, rhs) = self.insts[ci as usize].op else { return false };
        if p > pred::TRUE {
            return false;
        }
        // Extract `(var, kind)` guaranteed on `var` when `cond == taken`:
        // kind: 0 = strictly positive (`> 0`), 1 = non-negative (`>= 0`), 2 = non-zero (`!= 0`).
        let eff_p = if taken { p } else { p ^ 0x0F };
        // Normalize `k cmp x` -> `x swapped_cmp k`.
        let (var, k, p_norm) = if let Some(k) = self.float_k(rhs) {
            (lhs, k, eff_p)
        } else if let Some(k) = self.float_k(lhs) {
            // Swap GT (2) <-> LT (4).
            let sw = (eff_p & 9) | ((eff_p & 2) << 1) | ((eff_p & 4) >> 1);
            (rhs, k, sw)
        } else {
            return false;
        };
        if !k.is_finite() {
            return false;
        }
        // Check ordered predicates (bit 3 clear => NaN does not satisfy `p_norm`).
        let ordered = (p_norm & 8) == 0;
        let gt = (p_norm & 2) != 0;
        let lt = (p_norm & 4) != 0;
        let eq = (p_norm & 1) != 0;
        let pos = ordered && gt && !lt && ((!eq && k >= 0.0) || (eq && k > 0.0));
        let nonneg = pos || (ordered && gt && !lt && eq && k == 0.0);
        let neg = ordered && lt && !gt && ((!eq && k <= 0.0) || (eq && k < 0.0));
        let nonzero = pos || neg || (ordered && gt && lt && !eq && k == 0.0);
        if !nonzero && !nonneg {
            return false;
        }
        let guarded_var = self.strip(var);
        let V::Inst(bi) = self.strip(branch_val) else { return false };
        match &self.insts[bi as usize].op {
            Op::Bin(Bin::SDiv | Bin::UDiv, a, b)
                if matches!(self.types[self.insts[bi as usize].ty.0 as usize], TypeDef::Float) =>
            {
                nonzero && self.strip(*b) == guarded_var && self.finite_data(*a, nf)
            }
            Op::Call(_, args) => {
                let Some((_, code)) = args.first().and_then(|a| self.int_k(*a)) else {
                    return false;
                };
                match (code, &args[1..]) {
                    (23 | 25, [x]) => pos && self.strip(*x) == guarded_var && self.finite_data(*x, nf),
                    (24, [x]) => nonneg && self.strip(*x) == guarded_var && self.finite_data(*x, nf),
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Whether `s` is a sum of finite non-negative values; collects each summand
    /// (and squared base) into `out`.
    fn sum_of_nonneg(&self, s: V, nf: &[bool], out: &mut Vec<V>, depth: u32) -> bool {
        if let Some(k) = self.float_k(s) {
            return k.is_finite() && k >= 0.0;
        }
        let Some(depth) = depth.checked_sub(1) else { return false };
        let stripped = self.strip(s);
        let V::Inst(i) = stripped else { return false };
        match &self.insts[i as usize].op {
            Op::Bin(Bin::Add, a, b) => {
                self.sum_of_nonneg(*a, nf, out, depth) && self.sum_of_nonneg(*b, nf, out, depth)
            }
            Op::Bin(Bin::Mul, a, b) if self.strip(*a) == self.strip(*b) => {
                // Only `a*a / (a*a + ...)` is bounded in `[0, 1]`; unsquared
                // `a / (a*a + ...)` overflows to `inf` when tiny `a` underflows
                // `a*a` to `0.0`.
                out.push(stripped);
                self.finite_data(*a, nf)
            }
            Op::Call(_, args)
                if args.len() == 4
                    && self.int_k(args[0]).is_some_and(|k| k.1 == 46)
                    && self.strip(args[1]) == self.strip(args[2]) =>
            {
                self.finite_data(args[1], nf) && self.sum_of_nonneg(args[3], nf, out, depth)
            }
            _ if self.finite_data(stripped, nf) && self.floor(stripped, nf).is_some_and(|lo| lo >= 0.0) => {
                out.push(stripped);
                true
            }
            _ => false,
        }
    }

    /// A float through casts there and back.
    fn strip(&self, mut v: V) -> V {
        while let V::Inst(i) = v {
            match self.insts[i as usize].op {
                Op::Cast(Cast::Bitcast, x) => v = x,
                _ => break,
            }
        }
        v
    }

    /// Whether `s` is a sum of squares of finite values (and finite constants
    /// not below 0); the values squared go to `out`.
    fn sum_of_squares(&self, s: V, nf: &[bool], out: &mut Vec<V>, depth: u32) -> bool {
        if let Some(k) = self.float_k(s) {
            return k.is_finite() && k >= 0.0;
        }
        let Some(depth) = depth.checked_sub(1) else { return false };
        let V::Inst(i) = self.strip(s) else { return false };
        let square = |u: V, out: &mut Vec<V>| {
            out.push(self.strip(u));
            self.finite_data(u, nf)
        };
        match &self.insts[i as usize].op {
            Op::Bin(Bin::Mul, a, b) if self.strip(*a) == self.strip(*b) => square(*a, out),
            Op::Bin(Bin::Add, a, b) => {
                self.sum_of_squares(*a, nf, out, depth) && self.sum_of_squares(*b, nf, out, depth)
            }
            Op::Call(_, args)
                if args.len() == 4 && self.int_k(args[0]).is_some_and(|k| k.1 == 46) && self.strip(args[1]) == self.strip(args[2]) =>
            {
                square(args[1], out) && self.sum_of_squares(args[3], nf, out, depth)
            }
            _ => false,
        }
    }

    /// For a finite float ([`Module::finite_data`]'s sense): a value it is
    /// never below. Tracks lower bounds through sums, non-negative products,
    /// squares, `fma`, `fmax`/`fmin` (including `clamp`), `saturate`, `abs`,
    /// `frc`, `sqrt`/`rsqrt`/`exp2`, `select`, unsigned casts, and quotients.
    fn floor(&self, v: V, nf: &[bool]) -> Option<f32> {
        self.floor_in(v, nf, 8)
    }

    fn ceiling(&self, v: V, nf: &[bool]) -> Option<f32> {
        self.ceiling_in(v, nf, 8)
    }

    fn ceiling_in(&self, v: V, nf: &[bool], depth: u32) -> Option<f32> {
        if let Some(k) = self.float_k(v) {
            return k.is_finite().then_some(k);
        }
        let V::Inst(i) = self.strip(v) else {
            return self.float_k(self.strip(v)).filter(|k| k.is_finite());
        };
        let depth = depth.checked_sub(1)?;
        let inst = &self.insts[i as usize];
        let float = matches!(self.types[inst.ty.0 as usize], TypeDef::Float);
        let finite = |x: V| self.finite_data(x, nf);
        let hi = |x: V| self.ceiling_in(x, nf, depth);
        let lo = |x: V| self.floor_in(x, nf, depth);
        match &inst.op {
            Op::Cast(Cast::Bitcast, x) => hi(*x),
            Op::Bin(Bin::Add, a, b) if float => {
                let s = hi(*a)? + hi(*b)?;
                s.is_finite().then_some(s)
            }
            Op::Bin(Bin::Sub, a, b) if float => {
                let d = hi(*a)? - lo(*b)?;
                d.is_finite().then_some(d)
            }
            Op::Bin(Bin::Mul, a, b) if float => {
                let (la, ha, lb, hb) = (lo(*a), hi(*a), lo(*b), hi(*b));
                if let (Some(la), Some(ha), Some(lb), Some(hb)) = (la, ha, lb, hb) {
                    let p = (la * lb).max(la * hb).max(ha * lb).max(ha * hb);
                    return p.is_finite().then_some(p);
                }
                if let (Some(ha), Some(lb)) = (ha, lb)
                    && ha <= 0.0
                    && lb >= 0.0
                    && finite(*b)
                {
                    return Some(0.0);
                }
                if let (Some(la), Some(hb)) = (la, hb)
                    && la >= 0.0
                    && hb <= 0.0
                    && finite(*a)
                {
                    return Some(0.0);
                }
                None
            }
            Op::Select(_, a, b) => Some(hi(*a)?.max(hi(*b)?)),
            Op::Phi(incoming) if !incoming.is_empty() && !incoming.iter().any(|&(x, _)| x == V::Inst(i)) => {
                let mut best = f32::NEG_INFINITY;
                for &(x, _) in incoming {
                    best = best.max(hi(x)?);
                }
                best.is_finite().then_some(best)
            }
            Op::Call(_, args) => {
                let (_, code) = self.int_k(*args.first()?)?;
                match (code, &args[1..]) {
                    (36, [a, b]) => match (hi(*a), hi(*b)) {
                        (Some(ha), Some(hb)) => Some(ha.min(hb)),
                        (Some(ha), None) if finite(*b) => Some(ha),
                        (None, Some(hb)) if finite(*a) => Some(hb),
                        _ => None,
                    },
                    (35, [a, b]) => Some(hi(*a)?.max(hi(*b)?)),
                    (7, [_]) => Some(1.0),
                    (12 | 13, [x]) => finite(*x).then_some(1.0),
                    (21, [x]) => {
                        let hx = hi(*x)?;
                        (hx <= 127.0 && finite(v)).then(|| 2.0f32.powf(hx)).filter(|r| r.is_finite())
                    }
                    (22, [x]) => finite(*x).then_some(1.0),
                    (23, [x]) => {
                        let hx = hi(*x)?;
                        (hx > 0.0 && lo(*x).is_some_and(|l| l >= 0.0)).then(|| hx.log2())
                    }
                    (24, [x]) => {
                        let hx = hi(*x)?;
                        (hx >= 0.0 && lo(*x).is_some_and(|l| l >= 0.0)).then(|| hx.sqrt())
                    }
                    (25, [x]) => {
                        let lx = lo(*x)?;
                        (lx > 0.0 && finite(v)).then(|| 1.0 / lx.sqrt()).filter(|r| r.is_finite())
                    }
                    (130 | 131, [x]) => hi(*x).map(|h| h.clamp(-65504.0, 65504.0)).or_else(|| finite(*x).then_some(65504.0)),
                    (46, [a, b, c]) => {
                        let hc = hi(*c)?;
                        let (la, ha, lb, hb) = (lo(*a)?, hi(*a)?, lo(*b)?, hi(*b)?);
                        let p = (la * lb).max(la * hb).max(ha * lb).max(ha * hb) + hc;
                        p.is_finite().then_some(p)
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn floor_in(&self, v: V, nf: &[bool], depth: u32) -> Option<f32> {
        if let Some(k) = self.float_k(v) {
            return k.is_finite().then_some(k);
        }
        let V::Inst(i) = self.strip(v) else {
            return self.float_k(self.strip(v)).filter(|k| k.is_finite());
        };
        let depth = depth.checked_sub(1)?;
        let inst = &self.insts[i as usize];
        let float = matches!(self.types[inst.ty.0 as usize], TypeDef::Float);
        let finite = |x: V| self.finite_data(x, nf);
        let of = |x: V| self.floor_in(x, nf, depth);
        let hi = |x: V| self.ceiling_in(x, nf, depth);
        match &inst.op {
            Op::Cast(Cast::Bitcast, x) => of(*x),
            Op::Cast(Cast::UiToFp, _) => Some(0.0),
            Op::Bin(Bin::Add, a, b) if float => {
                let s = of(*a)? + of(*b)?;
                s.is_finite().then_some(s)
            }
            Op::Bin(Bin::Sub, a, b) if float => {
                let hi_b = self.ceiling_in(*b, nf, depth)?;
                let d = of(*a)? - hi_b;
                d.is_finite().then_some(d)
            }
            Op::Bin(Bin::And, a, b) => match (self.int_k(*a), self.int_k(*b)) {
                (_, Some((32, 0x7FFF_FFFF))) if finite(*a) => Some(0.0),
                (Some((32, 0x7FFF_FFFF)), _) if finite(*b) => Some(0.0),
                _ => None,
            },
            Op::Bin(Bin::Mul, a, b) if float => {
                if self.strip(*a) == self.strip(*b) {
                    if !finite(*a) {
                        return None;
                    }
                    if let Some(fa) = of(*a)
                        && fa > 0.0
                    {
                        let sq = fa * fa;
                        if sq.is_finite() {
                            return Some(sq);
                        }
                    }
                    return Some(0.0);
                }
                let (la, lb) = (of(*a), of(*b));
                if let (Some(fa), Some(fb)) = (la, lb)
                    && fa >= 0.0
                    && fb >= 0.0
                {
                    let p = fa * fb;
                    return p.is_finite().then_some(p);
                }
                if let (Some(la), Some(ha), Some(lb), Some(hb)) = (la, hi(*a), lb, hi(*b)) {
                    let p = (la * lb).min(la * hb).min(ha * lb).min(ha * hb);
                    return p.is_finite().then_some(p);
                }
                None
            }
            Op::Bin(Bin::SDiv | Bin::UDiv, a, b) if float => {
                let fa = of(*a)?;
                if fa < 0.0 {
                    return None;
                }
                if let Some(k) = self.float_k(*b)
                    && k.is_finite()
                    && k > 0.0
                {
                    let q = fa / k;
                    return q.is_finite().then_some(q);
                }
                if of(*b).is_some_and(|fb| fb > 0.0) {
                    // Float division `a / b` can underflow to `0.0` even when
                    // `a > 0` and `b` is finite, so only `>= 0.0` is sound.
                    Some(0.0)
                } else {
                    None
                }
            }
            Op::Select(_, a, b) => Some(of(*a)?.min(of(*b)?)),
            Op::Phi(incoming) if !incoming.is_empty() && !incoming.iter().any(|&(x, _)| x == V::Inst(i)) => {
                let mut best = f32::INFINITY;
                for &(x, _) in incoming {
                    best = best.min(of(x)?);
                }
                best.is_finite().then_some(best)
            }
            Op::Call(_, args) => {
                let (_, code) = self.int_k(*args.first()?)?;
                match (code, &args[1..]) {
                    (35, [a, b]) => match (of(*a), of(*b)) {
                        (Some(fa), Some(fb)) => Some(fa.max(fb)),
                        (Some(fa), None) if finite(*b) => Some(fa),
                        (None, Some(fb)) if finite(*a) => Some(fb),
                        _ => None,
                    },
                    (36, [a, b]) => Some(of(*a)?.min(of(*b)?)),
                    (7, [_]) => Some(0.0),
                    (12 | 13, [x]) => finite(*x).then_some(-1.0),
                    (6 | 22, [x]) => finite(*x).then_some(0.0),
                    (21, [x]) => {
                        if let Some(lo) = of(*x)
                            && lo >= -126.0
                            && finite(v)
                        {
                            Some(2.0f32.powf(lo).max(f32::MIN_POSITIVE))
                        } else {
                            finite(v).then_some(0.0)
                        }
                    }
                    (25, [_]) => finite(v).then_some(f32::MIN_POSITIVE),
                    (24, [x]) => finite(v).then(|| of(*x).filter(|&f| f >= 0.0).map_or(0.0, f32::sqrt)),
                    (26..=29, [x]) => of(*x).and_then(|f| (f >= 0.0).then_some(0.0)),
                    (130 | 131, [x]) => of(*x).map(|f| f.clamp(-65504.0, 65504.0)),
                    (46, [a, b, c]) => {
                        let fc = of(*c)?;
                        if self.strip(*a) == self.strip(*b) {
                            if !finite(*a) {
                                return None;
                            }
                            if let Some(fa) = of(*a)
                                && fa > 0.0
                            {
                                let lo = fa * fa + fc;
                                if lo.is_finite() {
                                    return Some(lo);
                                }
                            }
                            return Some(fc);
                        }
                        let (la, lb) = (of(*a), of(*b));
                        if let (Some(fa), Some(fb)) = (la, lb)
                            && fa >= 0.0
                            && fb >= 0.0
                        {
                            let lo = fa * fb + fc;
                            return lo.is_finite().then_some(lo);
                        }
                        if let (Some(la), Some(ha), Some(lb), Some(hb)) = (la, hi(*a), lb, hi(*b)) {
                            let lo = (la * lb).min(la * hb).min(ha * lb).min(ha * hb) + fc;
                            return lo.is_finite().then_some(lo);
                        }
                        None
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Sound unsigned upper bound and may-one bitmask of integer value `v`.
    fn int_range(&self, v: V, facts: &Facts) -> Option<(u32, IntRange)> {
        let mut budget = 64u32;
        self.int_range_in(v, facts, 10, &mut budget)
    }

    fn int_range_in(
        &self,
        v: V,
        facts: &Facts,
        depth: u32,
        budget: &mut u32,
    ) -> Option<(u32, IntRange)> {
        if let Some((bits, k)) = self.int_k(v) {
            return Some((bits, IntRange::exact(bits, k)));
        }
        let bits = self.int_bits(self.type_of(v))?;
        let apply_fact = |r: IntRange| match facts.max_u.get(&v) {
            Some(&cap) => r.clamp_max(bits, cap),
            None => r,
        };
        if depth == 0 || *budget == 0 {
            return Some((bits, apply_fact(IntRange::top(bits))));
        }
        *budget -= 1;
        let V::Inst(i) = v else {
            return Some((bits, apply_fact(IntRange::top(bits))));
        };
        let next_depth = depth - 1;
        let rec = |u: V, budget: &mut u32| self.int_range_in(u, facts, next_depth, budget);
        let range = match &self.insts[i as usize].op {
            Op::Cast(Cast::ZExt, x) => rec(*x, budget)
                .map_or_else(|| IntRange::top(bits), |(_, rx)| IntRange::new(bits, rx.max, rx.may_one)),
            Op::Cast(Cast::Trunc, x) => rec(*x, budget).map_or_else(
                || IntRange::top(bits),
                |(_, rx)| {
                    let m = mask(bits);
                    let may_one = rx.may_one & m;
                    let max = if rx.max <= m { rx.max } else { may_one };
                    IntRange::new(bits, max, may_one)
                },
            ),
            Op::Bin(Bin::And, a, b) => match (rec(*a, budget), rec(*b, budget)) {
                (Some((_, ra)), Some((_, rb))) => {
                    IntRange::new(bits, ra.max.min(rb.max), ra.may_one & rb.may_one)
                }
                _ => IntRange::top(bits),
            },
            Op::Bin(Bin::Or | Bin::Xor, a, b) => match (rec(*a, budget), rec(*b, budget)) {
                (Some((_, ra)), Some((_, rb))) => {
                    IntRange::new(bits, ra.max.saturating_add(rb.max), ra.may_one | rb.may_one)
                }
                _ => IntRange::top(bits),
            },
            Op::Bin(Bin::LShr, a, b) => match rec(*a, budget) {
                Some((_, ra)) => match self.int_k(*b) {
                    Some((_, sh)) if sh < u64::from(bits) => {
                        IntRange::new(bits, ra.max >> sh, ra.may_one >> sh)
                    }
                    _ => IntRange::new(bits, ra.max, mask(bits)),
                },
                None => IntRange::top(bits),
            },
            Op::Bin(Bin::Shl, a, b) => match (self.int_k(*b), rec(*a, budget)) {
                (Some((_, sh)), Some((_, ra))) if sh < u64::from(bits) => {
                    let sh = sh as u32;
                    let m = mask(bits);
                    let may_one = ra.may_one.wrapping_shl(sh) & m;
                    let shifted = u128::from(ra.max) << sh;
                    let max = if shifted <= u128::from(m) {
                        shifted as u64
                    } else {
                        may_one
                    };
                    IntRange::new(bits, max, may_one)
                }
                _ => IntRange::top(bits),
            },
            Op::Bin(Bin::Add, a, b) => match (rec(*a, budget), rec(*b, budget)) {
                (Some((_, ra)), Some((_, rb))) => {
                    let m = mask(bits);
                    let sum = u128::from(ra.max) + u128::from(rb.max);
                    let max = if sum <= u128::from(m) { sum as u64 } else { m };
                    let tz = (ra.may_one | rb.may_one).trailing_zeros();
                    IntRange::new(bits, max, low_zero_mask(bits, tz))
                }
                _ => IntRange::top(bits),
            },
            Op::Bin(Bin::Sub, a, b) => match (rec(*a, budget), rec(*b, budget)) {
                (Some((_, ra)), Some((_, rb))) => {
                    let tz = (ra.may_one | rb.may_one).trailing_zeros();
                    IntRange::new(bits, mask(bits), low_zero_mask(bits, tz))
                }
                _ => IntRange::top(bits),
            },
            Op::Bin(Bin::Mul, a, b) => match (rec(*a, budget), rec(*b, budget)) {
                (Some((_, ra)), Some((_, rb))) => {
                    let m = mask(bits);
                    let prod = u128::from(ra.max) * u128::from(rb.max);
                    let max = if prod <= u128::from(m) { prod as u64 } else { m };
                    let tz = ra
                        .may_one
                        .trailing_zeros()
                        .saturating_add(rb.may_one.trailing_zeros());
                    IntRange::new(bits, max, low_zero_mask(bits, tz))
                }
                _ => IntRange::top(bits),
            },
            Op::Bin(Bin::UDiv, a, b) => match rec(*a, budget) {
                Some((_, ra)) => match self.int_k(*b) {
                    Some((_, k)) if k > 0 => IntRange::new(bits, ra.max / k, mask(bits)),
                    _ => IntRange::new(bits, ra.max, mask(bits)),
                },
                None => IntRange::top(bits),
            },
            Op::Bin(Bin::URem, a, b) => match rec(*a, budget) {
                Some((_, ra)) => match self.int_k(*b) {
                    Some((_, k)) if k > 0 => IntRange::new(bits, ra.max.min(k - 1), mask(bits)),
                    _ => match rec(*b, budget) {
                        Some((_, rb)) => IntRange::new(bits, ra.max.min(rb.max), mask(bits)),
                        None => IntRange::new(bits, ra.max, mask(bits)),
                    },
                },
                None => IntRange::top(bits),
            },
            Op::Select(_, a, b) => match (rec(*a, budget), rec(*b, budget)) {
                (Some((_, ra)), Some((_, rb))) => IntRange::join(bits, ra, rb),
                _ => IntRange::top(bits),
            },
            Op::Phi(incoming)
                if !incoming.is_empty() && !incoming.iter().any(|&(x, _)| x == v) =>
            {
                let mut joined: Option<IntRange> = None;
                let mut ok = true;
                for &(x, _) in incoming {
                    // Incoming operands hold at their predecessor edges, not
                    // under dominator branch facts that only hold at `v`.
                    let Some((_, rx)) =
                        self.int_range_in(x, &Facts::default(), next_depth, budget)
                    else {
                        ok = false;
                        break;
                    };
                    joined = Some(match joined {
                        None => rx,
                        Some(cur) => IntRange::join(bits, cur, rx),
                    });
                }
                if ok {
                    joined.unwrap_or_else(|| IntRange::top(bits))
                } else {
                    IntRange::top(bits)
                }
            }
            Op::Call(_, args) => {
                if let Some((_, code)) = args.first().and_then(|&a| self.int_k(a)) {
                    match (code, &args[1..]) {
                        (95, [axis])
                            if self.threads.is_some()
                                && self.int_k(*axis).is_some_and(|(_, ax)| ax < 3) =>
                        {
                            let dim = self.threads.expect("checked")[self.int_k(*axis).expect("checked").1 as usize];
                            if dim > 0 {
                                IntRange::new(bits, u64::from(dim - 1), mask(bits))
                            } else {
                                IntRange::top(bits)
                            }
                        }
                        (96, []) if self.threads.is_some() => {
                            let [tx, ty, tz] = self.threads.expect("checked");
                            let tot = u128::from(tx) * u128::from(ty) * u128::from(tz);
                            match tot.checked_sub(1).and_then(|m| u64::try_from(m).ok()) {
                                Some(max_id) => IntRange::new(bits, max_id, mask(bits)),
                                None => IntRange::top(bits),
                            }
                        }
                        (111, []) if self.wave_size.is_some_and(|w| w > 0) => {
                            let w = self.wave_size.expect("checked");
                            IntRange::new(bits, u64::from(w - 1), mask(bits))
                        }
                        (135, [_]) if self.wave_size.is_some_and(|w| w > 0) => {
                            let w = self.wave_size.expect("checked");
                            IntRange::new(bits, u64::from(w), mask(bits))
                        }
                        (136, [_]) if self.wave_size.is_some_and(|w| w > 0) => {
                            let w = self.wave_size.expect("checked");
                            IntRange::new(bits, u64::from(w - 1), mask(bits))
                        }
                        (40, [a, b]) => match (rec(*a, budget), rec(*b, budget)) {
                            (Some((_, ra)), Some((_, rb))) => {
                                IntRange::new(bits, ra.max.min(rb.max), ra.may_one | rb.may_one)
                            }
                            _ => IntRange::top(bits),
                        },
                        (39, [a, b]) => match (rec(*a, budget), rec(*b, budget)) {
                            (Some((_, ra)), Some((_, rb))) => {
                                IntRange::new(bits, ra.max.max(rb.max), ra.may_one | rb.may_one)
                            }
                            _ => IntRange::top(bits),
                        },
                        (31, [arg]) => self.int_bits(self.type_of(*arg)).map_or_else(
                            || IntRange::top(bits),
                            |abits| IntRange::new(bits, u64::from(abits), mask(bits)),
                        ),
                        (130, [_]) => IntRange::new(bits, 0xFFFF, 0xFFFF),
                        _ => IntRange::top(bits),
                    }
                } else {
                    IntRange::top(bits)
                }
            }
            _ => IntRange::top(bits),
        };
        Some((bits, apply_fact(range)))
    }

    /// Reinterprets `v` as `dst_ty` without a new `Bitcast` when it already
    /// has `dst_ty`, is a `Bitcast` from `dst_ty`, or is a scalar constant.
    fn try_bitcast_value(&mut self, v: V, dst_ty: Ty) -> Option<V> {
        let from = self.type_of(v);
        if from == dst_ty {
            return Some(v);
        }
        if let V::Inst(j) = v
            && let Op::Cast(Cast::Bitcast, inner) = self.insts[j as usize].op
            && self.type_of(inner) == dst_ty
        {
            return Some(inner);
        }
        let V::Const(c) = v else { return None };
        let to_float = matches!(self.types[dst_ty.0 as usize], TypeDef::Float);
        let to_half = matches!(self.types[dst_ty.0 as usize], TypeDef::Half);
        let dst_int_bits = self.int_bits(dst_ty);
        match self.consts[c as usize].1 {
            Const::Int(bits) if to_float && self.int_bits(from) == Some(32) => {
                Some(self.f32(bits as u32))
            }
            Const::Float(bits) if dst_int_bits == Some(32) => {
                Some(self.int_const(dst_ty, i64::from(bits as i32)))
            }
            Const::Int(bits) if to_half && self.int_bits(from) == Some(16) => {
                Some(self.f16(bits as u16))
            }
            Const::Half(bits) if dst_int_bits == Some(16) => {
                Some(self.int_const(dst_ty, i64::from(bits as i16)))
            }
            _ => None,
        }
    }

    /// The constant `x` of the integer type `ty`, kept sign-extended as
    /// [`Module::i32`] and [`Module::bool`] keep theirs.
    fn k(&mut self, ty: Ty, bits: u32, x: u64) -> V {
        self.int_const(ty, signed(bits, x & mask(bits)))
    }

    /// The value instruction `i` is known to have without it, if any: a
    /// constant or an earlier value. May instead give `i` simpler operands
    /// (`changed` says so).
    fn match_mbcnt_clamped_32(&self, v: V) -> Option<V> {
        let V::Inst(idx) = v else {
            return None;
        };
        match &self.insts[idx as usize].op {
            Op::Select(cond, t, f) => {
                let V::Inst(ci) = *cond else { return None };
                let Op::Cmp(p, x, k) = self.insts[ci as usize].op else {
                    return None;
                };
                if self.int_k(k) != Some((32, 32)) {
                    return None;
                }
                match p {
                    pred::IUGE if self.int_k(*t) == Some((32, 32)) && *f == x => Some(x),
                    pred::IULT if self.int_k(*f) == Some((32, 32)) && *t == x => Some(x),
                    _ => None,
                }
            }
            Op::Call(f, args) if self.funcs[*f as usize].name == "dx.op.binary.i32" => {
                let [op_v, a, b] = args.as_slice() else {
                    return None;
                };
                if self.int_k(*op_v) != Some((32, 40)) {
                    return None;
                }
                if self.int_k(*b) == Some((32, 32)) {
                    Some(*a)
                } else if self.int_k(*a) == Some((32, 32)) {
                    Some(*b)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn match_mbcnt_excess_32(&self, v: V) -> Option<V> {
        let V::Inst(idx) = v else {
            return None;
        };
        let Op::Select(cond, t, f) = self.insts[idx as usize].op else {
            return None;
        };
        let V::Inst(ci) = cond else { return None };
        let Op::Cmp(p, x, k) = self.insts[ci as usize].op else {
            return None;
        };
        if self.int_k(k) != Some((32, 32)) {
            return None;
        }
        let is_sub_32 = |sub_v: V| -> bool {
            let V::Inst(si) = sub_v else { return false };
            matches!(
                self.insts[si as usize].op,
                Op::Bin(Bin::Sub, a, b) if a == x && self.int_k(b) == Some((32, 32))
            )
        };
        match p {
            pred::IULT if self.int_k(t) == Some((32, 0)) && is_sub_32(f) => Some(x),
            pred::IUGE if self.int_k(f) == Some((32, 0)) && is_sub_32(t) => Some(x),
            _ => None,
        }
    }

    fn u32_upper_bound(&self, v: V, depth: u32) -> u32 {
        if let Some((32, k)) = self.int_k(v) {
            return k as u32;
        }
        if depth == 0 {
            return u32::MAX;
        }
        let V::Inst(idx) = v else {
            return u32::MAX;
        };
        match &self.insts[idx as usize].op {
            Op::Bin(Bin::And, a, b) => self
                .u32_upper_bound(*a, depth - 1)
                .min(self.u32_upper_bound(*b, depth - 1)),
            Op::Bin(Bin::LShr, a, b) => {
                if let Some((32, sh)) = self.int_k(*b)
                    && sh < 32
                {
                    self.u32_upper_bound(*a, depth - 1) >> sh
                } else {
                    u32::MAX
                }
            }
            Op::Bin(Bin::Add, a, b) => self
                .u32_upper_bound(*a, depth - 1)
                .saturating_add(self.u32_upper_bound(*b, depth - 1)),
            Op::Cast(Cast::ZExt, x) => {
                if let Some(from_bits) = self.int_bits(self.type_of(*x))
                    && from_bits < 32
                {
                    let src_max = ((1u64 << from_bits) - 1) as u32;
                    self.u32_upper_bound(*x, depth - 1).min(src_max)
                } else {
                    u32::MAX
                }
            }
            Op::Select(_cond, t, f) => {
                if let Some(x) = self.match_mbcnt_excess_32(v) {
                    let ub = self.u32_upper_bound(x, depth - 1);
                    if ub < u32::MAX {
                        return ub.saturating_sub(32);
                    }
                }
                self.u32_upper_bound(*t, depth - 1)
                    .max(self.u32_upper_bound(*f, depth - 1))
            }
            Op::Call(f, args) if self.funcs[*f as usize].name == "dx.op.binary.i32" => {
                if let [op_v, a, b] = args.as_slice()
                    && self.int_k(*op_v) == Some((32, 40))
                {
                    self.u32_upper_bound(*a, depth - 1)
                        .min(self.u32_upper_bound(*b, depth - 1))
                } else {
                    u32::MAX
                }
            }
            _ => u32::MAX,
        }
    }

    fn split_add_sub_k(&self, bits: u32, v: V) -> Option<(V, u64)> {
        let V::Inst(id) = v else { return None };
        match self.insts[id as usize].op {
            Op::Bin(Bin::Add, a, b) => {
                if let Some((b_bits, kb)) = self.int_k(b)
                    && b_bits == bits
                {
                    Some((a, kb))
                } else if let Some((a_bits, ka)) = self.int_k(a)
                    && a_bits == bits
                {
                    Some((b, ka))
                } else {
                    None
                }
            }
            Op::Bin(Bin::Sub, a, b) => {
                if let Some((b_bits, kb)) = self.int_k(b)
                    && b_bits == bits
                {
                    Some((a, kb.wrapping_neg()))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn simplify(&mut self, i: u32, facts: &Facts, changed: &mut bool) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        if self.legacy.contains(&i)
            && let Some(v) = self.legacy_product(i, changed)
        {
            return Some(v);
        }
        match self.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                // Floats: `x + 0.0`, `x * 1.0` and the like are not `x` for
                // every `x` (a negative zero, a signalling NaN).
                let bits = self.int_bits(ty)?;
                let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
                let all = mask(bits);
                if let (Some(x), Some(y)) = (ka, kb) {
                    // A shift by the width or more and a division by zero
                    // have no defined result: left as they are.
                    let amount = u32::try_from(y).ok().filter(|&y| y < bits);
                    let r = match op {
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Mul => x.wrapping_mul(y),
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                        Bin::Shl => x << amount?,
                        Bin::LShr => x >> amount?,
                        Bin::AShr => (signed(bits, x) >> amount?) as u64,
                        Bin::UDiv if y != 0 => x / y,
                        Bin::URem if y != 0 => x % y,
                        _ => return None,
                    };
                    return Some(self.k(ty, bits, r));
                }
                match (op, ka, kb) {
                    (
                        Bin::Add | Bin::Sub | Bin::Or | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr,
                        _,
                        Some(0),
                    ) => Some(a),
                    (Bin::Add | Bin::Or | Bin::Xor, Some(0), _) => Some(b),
                    (Bin::Mul | Bin::UDiv, _, Some(1)) => Some(a),
                    (Bin::Mul, Some(1), _) => Some(b),
                    (Bin::Mul | Bin::And, _, Some(0)) => Some(b),
                    (Bin::Mul | Bin::And, Some(0), _) => Some(a),
                    (Bin::And, _, Some(m)) if m == all => Some(a),
                    (Bin::And, Some(m), _) if m == all => Some(b),
                    (Bin::Or, _, Some(m)) if m == all => Some(b),
                    (Bin::Or, Some(m), _) if m == all => Some(a),
                    (Bin::And | Bin::Or, _, _) if a == b => Some(a),
                    (Bin::And | Bin::Or, _, _) if bits == 1 => {
                        if self.bool_not(a) == Some(b) || self.bool_not(b) == Some(a) {
                            Some(self.bool(op == Bin::Or))
                        } else {
                            None
                        }
                    }
                    (Bin::Sub | Bin::Xor, _, _) if a == b => Some(self.k(ty, bits, 0)),
                    (Bin::LShr, _, Some(kb)) if bits == 32 && kb < 32 => {
                        if let V::Inst(si) = a
                            && let Op::Bin(Bin::Shl, x, shl_kv) = self.insts[si as usize].op
                            && let Some((32, ka)) = self.int_k(shl_kv)
                            && ka > 0
                            && ka <= kb
                            && self.u32_upper_bound(x, 4) <= (u32::MAX >> (ka as u32))
                        {
                            if ka == kb {
                                Some(x)
                            } else {
                                let diff = self.k(ty, 32, kb - ka);
                                self.insts[i as usize].op = Op::Bin(Bin::LShr, x, diff);
                                *changed = true;
                                None
                            }
                        } else {
                            None
                        }
                    }
                    // `And(ZExt(x: i16), 0xFFFF)` -> `ZExt(x: i16)`, plus sound bitmask elimination.
                    (Bin::And, None, Some(m)) | (Bin::And, Some(m), None) => {
                        let (non_k, kv) = if ka.is_none() { (a, b) } else { (b, a) };
                        if bits == 32
                            && let V::Inst(li) = non_k
                            && let Op::Bin(Bin::LShr, sv, lshr_kv) = self.insts[li as usize].op
                            && let Some((32, k_sh)) = self.int_k(lshr_kv)
                            && k_sh > 0
                            && k_sh < 32
                            && let V::Inst(si) = sv
                            && let Op::Bin(Bin::Shl, x, shl_kv) = self.insts[si as usize].op
                            && self.int_k(shl_kv) == Some((32, k_sh))
                            && ((m as u32) >> (32 - k_sh)) == 0
                        {
                            self.insts[i as usize].op = Op::Bin(Bin::And, x, kv);
                            *changed = true;
                            return None;
                        }
                        if bits == 32
                            && (m as u32) < u32::MAX
                            && (m as u32 + 1).is_power_of_two()
                            && self.u32_upper_bound(non_k, 4) <= m as u32
                        {
                            return Some(non_k);
                        }
                        if let Some((_, r)) = self.int_range(non_k, facts) {
                            if (r.may_one & m) == 0 {
                                return Some(self.k(ty, bits, 0));
                            }
                            if (r.may_one & !m) == 0 {
                                return Some(non_k);
                            }
                        }
                        if let V::Inst(zi) = non_k
                            && let Op::Cast(Cast::ZExt, inner) = self.insts[zi as usize].op
                            && let Some(src_bits) = self.int_bits(self.type_of(inner))
                            && src_bits < bits
                            && (m & mask(src_bits)) == mask(src_bits)
                        {
                            return Some(non_k);
                        }
                        // Reassociate `And(And(x, k1), k2) -> And(x, k1 & k2)`.
                        if let V::Inst(ai) = non_k
                            && let Op::Bin(Bin::And, x, y) = self.insts[ai as usize].op
                        {
                            let inner_k = match (self.int_k(x), self.int_k(y)) {
                                (None, Some((_, k1))) => Some((x, k1)),
                                (Some((_, k1)), None) => Some((y, k1)),
                                _ => None,
                            };
                            if let Some((base, k1)) = inner_k {
                                let combined = self.k(ty, bits, k1 & m);
                                self.insts[i as usize].op = Op::Bin(Bin::And, base, combined);
                                *changed = true;
                            }
                        }
                        None
                    }
                    // Reassociate `Add((x +/- k1), k2)` and `Sub((x +/- k1), k2)`.
                    (Bin::Add, None, Some(k2)) | (Bin::Add, Some(k2), None) => {
                        let non_k = if ka.is_none() { a } else { b };
                        if let Some((base, k1)) = self.split_add_sub_k(bits, non_k) {
                            let net = k1.wrapping_add(k2) & all;
                            if net == 0 {
                                return Some(base);
                            }
                            let combined = self.k(ty, bits, net);
                            self.insts[i as usize].op = Op::Bin(Bin::Add, base, combined);
                            *changed = true;
                        }
                        None
                    }
                    (Bin::Sub, None, Some(k2)) => {
                        if let Some((base, k1)) = self.split_add_sub_k(bits, a) {
                            let net = k1.wrapping_sub(k2) & all;
                            if net == 0 {
                                return Some(base);
                            }
                            let combined = self.k(ty, bits, net);
                            self.insts[i as usize].op = Op::Bin(Bin::Add, base, combined);
                            *changed = true;
                        }
                        None
                    }
                    // Reassociate `Or(Or(x, k1), k2) -> Or(x, k1 | k2)`.
                    (Bin::Or, None, Some(k2)) | (Bin::Or, Some(k2), None) => {
                        let non_k = if ka.is_none() { a } else { b };
                        if let V::Inst(ai) = non_k
                            && let Op::Bin(Bin::Or, x, y) = self.insts[ai as usize].op
                        {
                            let inner_k = match (self.int_k(x), self.int_k(y)) {
                                (None, Some((_, k1))) => Some((x, k1)),
                                (Some((_, k1)), None) => Some((y, k1)),
                                _ => None,
                            };
                            if let Some((base, k1)) = inner_k {
                                let combined = self.k(ty, bits, k1 | k2);
                                self.insts[i as usize].op = Op::Bin(Bin::Or, base, combined);
                                *changed = true;
                            }
                        }
                        None
                    }
                    (Bin::Add, None, None) => {
                        if let (Some(x1), Some(x2)) =
                            (self.match_mbcnt_clamped_32(a), self.match_mbcnt_excess_32(b))
                            && x1 == x2
                        {
                            Some(x1)
                        } else if let (Some(x1), Some(x2)) =
                            (self.match_mbcnt_clamped_32(b), self.match_mbcnt_excess_32(a))
                            && x1 == x2
                        {
                            Some(x1)
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            }
            Op::Cmp(p, a, b) if p <= pred::TRUE => {
                // Two float constants compare one way (`v_mul_legacy` asks
                // whether its constant factor is zero).
                let (V::Const(x), V::Const(y)) = (a, b) else {
                    return None;
                };
                let (Const::Float(x), Const::Float(y)) =
                    (&self.consts[x as usize].1, &self.consts[y as usize].1)
                else {
                    return None;
                };
                let (x, y) = (f32::from_bits(*x), f32::from_bits(*y));
                let unordered = x.is_nan() || y.is_nan();
                // Bits 0-2 of a predicate: equal, greater, less; bit 3:
                // or unordered.
                let holds = if unordered {
                    p & 8 != 0
                } else {
                    (p & 1 != 0 && x == y) || (p & 2 != 0 && x > y) || (p & 4 != 0 && x < y)
                };
                Some(self.bool(holds))
            }
            Op::Cmp(p, a, b) => {
                if !(pred::EQ..=pred::SLE).contains(&p) {
                    return None;
                }
                let holds = |x: u64, y: u64, bits: u32| {
                    let (sx, sy) = (signed(bits, x), signed(bits, y));
                    match p {
                        pred::EQ => x == y,
                        pred::NE => x != y,
                        pred::IUGT => x > y,
                        pred::IUGE => x >= y,
                        pred::IULT => x < y,
                        pred::IULE => x <= y,
                        pred::SGT => sx > sy,
                        pred::SGE => sx >= sy,
                        pred::SLT => sx < sy,
                        _ => sx <= sy,
                    }
                };
                if let (Some((bits, x)), Some((_, y))) = (self.int_k(a), self.int_k(b)) {
                    return Some(self.bool(holds(x, y, bits)));
                }
                if a == b {
                    return Some(self.bool(holds(0, 0, 32)));
                }
                if let Some((32, kb)) = self.int_k(b) {
                    let ub = self.u32_upper_bound(a, 4);
                    if ub < kb as u32 {
                        return match p {
                            pred::IULT | pred::IULE | pred::NE => Some(self.bool(true)),
                            pred::IUGE | pred::IUGT | pred::EQ => Some(self.bool(false)),
                            _ => None,
                        };
                    }
                }
                // A bit widened and tested again is the bit.
                if p == pred::NE
                    && self.int_k(b).is_some_and(|k| k.1 == 0)
                    && let V::Inst(z) = a
                    && let Op::Cast(Cast::ZExt, x) = self.insts[z as usize].op
                    && self.type_of(x) == ty
                {
                    return Some(x);
                }
                let cmp_const = if let Some((_, k)) = self.int_k(b) {
                    Some((a, k, p))
                } else if let Some((_, k)) = self.int_k(a) {
                    Some((b, k, swap_int_pred(p)))
                } else {
                    None
                };
                if let Some((x, k, np)) = cmp_const
                    && let Some((_, r)) = self.int_range(x, facts)
                {
                    let folded = match np {
                        pred::IULT => {
                            if k == 0 {
                                Some(false)
                            } else if r.max < k {
                                Some(true)
                            } else {
                                None
                            }
                        }
                        pred::IULE => (r.max <= k).then_some(true),
                        pred::IUGE => {
                            if k == 0 {
                                Some(true)
                            } else if r.max < k {
                                Some(false)
                            } else {
                                None
                            }
                        }
                        pred::IUGT => (r.max <= k).then_some(false),
                        pred::EQ => (r.max < k || (k & !r.may_one) != 0).then_some(false),
                        pred::NE => (r.max < k || (k & !r.may_one) != 0).then_some(true),
                        _ => None,
                    };
                    if let Some(res) = folded {
                        return Some(self.bool(res));
                    }
                }
                if let Some((x, 0x7F80_0000, np)) = cmp_const
                    && matches!(np, pred::IUGT | pred::IULE)
                    && self.int_bits(self.type_of(x)) == Some(32)
                    && let V::Inst(ai) = x
                    && let Op::Bin(Bin::And, u, v) = self.insts[ai as usize].op
                    && let Some(src) = match (self.int_k(u), self.int_k(v)) {
                        (None, Some((_, 0x7FFF_FFFF))) => Some(u),
                        (Some((_, 0x7FFF_FFFF)), None) => Some(v),
                        _ => None,
                    }
                    && self.bounded_late(src)
                {
                    return Some(self.bool(np == pred::IULE));
                }
                None
            }
            Op::Select(c, mut t, mut f) => {
                if let Some((_, c)) = self.int_k(c) {
                    return Some(if c != 0 { t } else { f });
                }
                // Under the same condition an inner select is one of its
                // operands (two guarded writes of one register in a row).
                let mut inner = false;
                while let V::Inst(x) = t
                    && let Op::Select(c2, t2, _) = self.insts[x as usize].op
                    && c2 == c
                {
                    (t, inner) = (t2, true);
                }
                while let V::Inst(x) = f
                    && let Op::Select(c2, _, f2) = self.insts[x as usize].op
                    && c2 == c
                {
                    (f, inner) = (f2, true);
                }
                if t == f {
                    return Some(t);
                }
                if self.int_bits(ty) == Some(1)
                    && self.int_k(t).is_some_and(|k| k.1 == 1)
                    && self.int_k(f).is_some_and(|k| k.1 == 0)
                {
                    return Some(c);
                }
                if inner {
                    self.insts[i as usize].op = Op::Select(c, t, f);
                    *changed = true;
                }
                None
            }
            Op::Cast(op, x) => {
                let through = match x {
                    V::Inst(y) => match self.insts[y as usize].op {
                        Op::Cast(op2, z) => Some((op2, z)),
                        _ => None,
                    },
                    _ => None,
                };
                match op {
                    Cast::Bitcast => {
                        if let Some(v) = self.try_bitcast_value(x, ty) {
                            return Some(v);
                        }
                        if let V::Inst(si) = x
                            && let Op::Select(c, ta, fb) = self.insts[si as usize].op
                            && let (Some(a0), Some(b0)) =
                                (self.try_bitcast_value(ta, ty), self.try_bitcast_value(fb, ty))
                        {
                            if a0 == b0 {
                                return Some(a0);
                            }
                            self.insts[i as usize].op = Op::Select(c, a0, b0);
                            *changed = true;
                        }
                        None
                    }
                    Cast::ZExt | Cast::SExt | Cast::Trunc => {
                        let to = self.int_bits(ty)?;
                        if let Some((bits, k)) = self.int_k(x) {
                            let k = if op == Cast::SExt {
                                signed(bits, k) as u64
                            } else {
                                k
                            };
                            return Some(self.k(ty, to, k));
                        }
                        // Widened and narrowed again.
                        if op == Cast::Trunc
                            && let Some((Cast::ZExt | Cast::SExt, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        // Pack/unpack peepholes for 16-bit half-word pairs packed in i32:
                        // 1) `Trunc(Or(lo, Shl(hi, 16)), i16)` -> `Trunc(lo, i16)`
                        // 2) `Trunc(LShr(Or(lo16, Shl(ZExt(hi: i16), 16)), 16), i16)` -> `hi`
                        if op == Cast::Trunc && to == 16 && let V::Inst(xi) = x {
                            match self.insts[xi as usize].op {
                                Op::Bin(Bin::Or, a, b) => {
                                    let is_hi_shift = |v: V| {
                                        matches!(v, V::Inst(s) if matches!(self.insts[s as usize].op, Op::Bin(Bin::Shl, _, sh) if self.int_k(sh).is_some_and(|k| k.1 >= 16)))
                                    };
                                    if is_hi_shift(b) {
                                        self.insts[i as usize].op = Op::Cast(Cast::Trunc, a);
                                        *changed = true;
                                        return None;
                                    }
                                    if is_hi_shift(a) {
                                        self.insts[i as usize].op = Op::Cast(Cast::Trunc, b);
                                        *changed = true;
                                        return None;
                                    }
                                }
                                Op::Bin(Bin::LShr, src, sh) if self.int_k(sh).is_some_and(|k| k.1 == 16) => {
                                    if let V::Inst(oi) = src
                                        && let Op::Bin(Bin::Or, a, b) = self.insts[oi as usize].op
                                    {
                                        let is_lo16 = |v: V| {
                                            if let Some((_, k)) = self.int_k(v) {
                                                return (k >> 16) == 0;
                                            }
                                            let V::Inst(vi) = v else { return false };
                                            match self.insts[vi as usize].op {
                                                Op::Cast(Cast::ZExt, inner) => {
                                                    self.int_bits(self.type_of(inner)).is_some_and(|b| b <= 16)
                                                }
                                                Op::Bin(Bin::And, x, y) => {
                                                    self.int_k(x)
                                                        .or_else(|| self.int_k(y))
                                                        .is_some_and(|k| (k.1 >> 16) == 0)
                                                }
                                                _ => false,
                                            }
                                        };
                                        let shl16_of_i16 = |v: V| -> Option<V> {
                                            let V::Inst(si) = v else { return None };
                                            let Op::Bin(Bin::Shl, val, s) = self.insts[si as usize].op else {
                                                return None;
                                            };
                                            if !self.int_k(s).is_some_and(|k| k.1 == 16) {
                                                return None;
                                            }
                                            let V::Inst(zi) = val else { return None };
                                            if let Op::Cast(Cast::ZExt | Cast::SExt, inner) = self.insts[zi as usize].op
                                                && self.type_of(inner) == ty
                                            {
                                                return Some(inner);
                                            }
                                            None
                                        };
                                        if is_lo16(a) && let Some(hi) = shl16_of_i16(b) {
                                            return Some(hi);
                                        }
                                        if is_lo16(b) && let Some(hi) = shl16_of_i16(a) {
                                            return Some(hi);
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                        None
                    }
                    _ => None,
                }
            }
            Op::Call(f, ref args) if !args.is_empty() => {
                let name = self.funcs[f as usize].name.as_str();
                let code = self.int_k(args[0])?.1;
                if name == "dx.op.unary.i32"
                    && code == 30
                    && let [_, x] = args.as_slice()
                    && let Some((32, kx)) = self.int_k(*x)
                {
                    return Some(self.k(ty, 32, u64::from((kx as u32).reverse_bits())));
                }
                if name == "dx.op.binary.f32"
                    && matches!(code, 35 | 36)
                    && let [_, a, b] = args.as_slice()
                {
                    let (a, b) = (*a, *b);
                    if let (Some(ka), Some(kb)) = (self.float_k(a), self.float_k(b))
                        && ka.is_finite()
                        && kb.is_finite()
                        && !(ka == 0.0 && kb == 0.0 && ka.to_bits() != kb.to_bits())
                    {
                        let res = if code == 35 { ka.max(kb) } else { ka.min(kb) };
                        return Some(self.f32(res.to_bits()));
                    }
                    if a == b && self.bounded(a, 4).is_some() {
                        return Some(a);
                    }
                    let same_op = |v: V| -> Option<(V, V)> {
                        let V::Inst(vi) = v else { return None };
                        let Op::Call(vf, vargs) = &self.insts[vi as usize].op else {
                            return None;
                        };
                        if self.funcs[*vf as usize].name == "dx.op.binary.f32"
                            && let [vop, va, vb] = vargs.as_slice()
                            && self.int_k(*vop) == Some((32, code))
                        {
                            Some((*va, *vb))
                        } else {
                            None
                        }
                    };
                    if let Some((ia, ib)) = same_op(a)
                        && (ia == b || ib == b)
                    {
                        return Some(a);
                    }
                    if let Some((ia, ib)) = same_op(b)
                        && (ia == a || ib == a)
                    {
                        return Some(b);
                    }
                    for (nested, outer_k_v) in [(a, b), (b, a)] {
                        if let Some(k2) = self.float_k(outer_k_v)
                            && k2.is_finite()
                            && let Some((ia, ib)) = same_op(nested)
                        {
                            for (inner_x, inner_k_v) in [(ia, ib), (ib, ia)] {
                                if let Some(k1) = self.float_k(inner_k_v)
                                    && k1.is_finite()
                                    && !(k1 == 0.0 && k2 == 0.0 && k1.to_bits() != k2.to_bits())
                                {
                                    let merged_k =
                                        if code == 35 { k1.max(k2) } else { k1.min(k2) };
                                    let kv = self.f32(merged_k.to_bits());
                                    if let Op::Call(_, ref mut mut_args) =
                                        self.insts[i as usize].op
                                    {
                                        mut_args[1] = inner_x;
                                        mut_args[2] = kv;
                                        *changed = true;
                                    }
                                    return None;
                                }
                            }
                        }
                    }
                }
                if name == "dx.op.tertiary.f32"
                    && code == 46
                    && let [_, a, b, c] = args.as_slice()
                    && let (Some(ka), Some(kb), Some(kc)) =
                        (self.float_k(*a), self.float_k(*b), self.float_k(*c))
                    && ka.is_finite()
                    && kb.is_finite()
                    && kc.is_finite()
                {
                    let res = ka.mul_add(kb, kc);
                    if res != 0.0
                        || ((ka.is_sign_negative() ^ kb.is_sign_negative())
                            == kc.is_sign_negative())
                    {
                        return Some(self.f32(res.to_bits()));
                    }
                }
                if name == "dx.op.unaryBits.i32"
                    && code == 31
                    && let [_, x] = args.as_slice()
                {
                    let x = *x;
                    let extract_low_mask_shift = |val: V| -> Option<V> {
                        let V::Inst(sub_i) = val else { return None };
                        let Op::Bin(Bin::Sub, shl_v, one_v) = self.insts[sub_i as usize].op else {
                            return None;
                        };
                        if self.int_k(one_v) != Some((32, 1)) {
                            return None;
                        }
                        let V::Inst(shl_i) = shl_v else { return None };
                        let Op::Bin(Bin::Shl, one2_v, sh_v) = self.insts[shl_i as usize].op else {
                            return None;
                        };
                        (self.int_k(one2_v) == Some((32, 1))).then_some(sh_v)
                    };
                    if let Some(sh_v) = extract_low_mask_shift(x) {
                        if let V::Inst(sh_i) = sh_v
                            && let Op::Bin(Bin::And, _, m31) = self.insts[sh_i as usize].op
                            && self.int_k(m31) == Some((32, 31))
                        {
                            return Some(sh_v);
                        }
                        if self.u32_upper_bound(sh_v, 4) < 32 {
                            return Some(sh_v);
                        }
                    }
                    let mut rewrite_select = None;
                    if let V::Inst(sel_i) = x
                        && let Op::Select(cond, t, f_arm) = self.insts[sel_i as usize].op
                        && let V::Inst(cmp_i) = cond
                        && let Op::Cmp(p, below, k32) = self.insts[cmp_i as usize].op
                        && self.int_k(k32) == Some((32, 32))
                    {
                        let matches_low_mask = |val: V| -> bool {
                            let Some(sh_v) = extract_low_mask_shift(val) else {
                                return false;
                            };
                            if sh_v == below {
                                return true;
                            }
                            let V::Inst(and_i) = sh_v else { return false };
                            let Op::Bin(Bin::And, lhs, rhs) = self.insts[and_i as usize].op else {
                                return false;
                            };
                            let b2 = if self.int_k(rhs) == Some((32, 31)) {
                                lhs
                            } else if self.int_k(lhs) == Some((32, 31)) {
                                rhs
                            } else {
                                return false;
                            };
                            if b2 == below {
                                return true;
                            }
                            if let V::Inst(bi) = below
                                && let Op::Bin(Bin::And, bx, bm) = self.insts[bi as usize].op
                            {
                                (bx == b2 && self.int_k(bm).is_some_and(|(w, m)| w == 32 && (m & 31) == 31))
                                    || (bm == b2 && self.int_k(bx).is_some_and(|(w, m)| w == 32 && (m & 31) == 31))
                            } else {
                                false
                            }
                        };
                        if p == pred::IUGE
                            && self.int_k(t) == Some((32, 0xffff_ffff))
                            && matches_low_mask(f_arm)
                        {
                            rewrite_select = Some(Op::Select(cond, k32, below));
                        } else if p == pred::IULT
                            && self.int_k(f_arm) == Some((32, 0xffff_ffff))
                            && matches_low_mask(t)
                        {
                            rewrite_select = Some(Op::Select(cond, below, k32));
                        }
                    }
                    if let Some(op) = rewrite_select {
                        self.insts[i as usize].op = op;
                        *changed = true;
                        return None;
                    }
                }
                match (code, &args[1..]) {
                    // `Saturate(Saturate(x)) -> Saturate(x)` (op 7).
                    (7, &[x]) => {
                        if let V::Inst(xi) = x
                            && let Op::Call(_, ref inner) = self.insts[xi as usize].op
                            && inner.first().and_then(|v| self.int_k(*v)).is_some_and(|k| k.1 == 7)
                        {
                            return Some(x);
                        }
                        None
                    }
                    // `FAbs(FAbs(x)) -> FAbs(x)`, `FAbs(Saturate(x)) -> Saturate(x)` (op 6).
                    (6, &[x]) => {
                        if let V::Inst(xi) = x
                            && let Op::Call(_, ref inner) = self.insts[xi as usize].op
                            && inner.first().and_then(|v| self.int_k(*v)).is_some_and(|k| matches!(k.1, 6 | 7))
                        {
                            return Some(x);
                        }
                        None
                    }
                    // `UMin(k1, k2) -> min(k1, k2)` & `UMin(UMin(x, k1), k2) -> UMin(x, min(k1, k2))` (op 40).
                    (40, &[a, b]) => {
                        if let (Some((bits, x)), Some((_, y))) = (self.int_k(a), self.int_k(b)) {
                            return Some(self.k(ty, bits, x.min(y)));
                        }
                        if a == b {
                            return Some(a);
                        }
                        let (non_k, bits, k2) = match (self.int_k(a), self.int_k(b)) {
                            (None, Some((bits, k))) => (a, bits, k),
                            (Some((bits, k)), None) => (b, bits, k),
                            _ => return None,
                        };
                        if let Some((_, r)) = self.int_range(non_k, facts)
                            && r.max <= k2
                        {
                            return Some(non_k);
                        }
                        if let V::Inst(ui) = non_k
                            && let Op::Call(_, ref inner) = self.insts[ui as usize].op
                            && inner.len() == 3
                            && inner.first().and_then(|v| self.int_k(*v)).is_some_and(|k| k.1 == 40)
                        {
                            let (ia, ib) = (inner[1], inner[2]);
                            let inner_k = match (self.int_k(ia), self.int_k(ib)) {
                                (None, Some((_, k1))) => Some((ia, k1)),
                                (Some((_, k1)), None) => Some((ib, k1)),
                                _ => None,
                            };
                            if let Some((base, k1)) = inner_k {
                                let kmin = self.k(ty, bits, k1.min(k2));
                                if let Op::Call(_, ref mut cur_args) = self.insts[i as usize].op {
                                    cur_args[1] = base;
                                    cur_args[2] = kmin;
                                    *changed = true;
                                }
                            }
                        }
                        None
                    }
                    // `legacyF16ToF32(ZExt(Bitcast(h: half, i16), i32)) -> FpExt(h, f32)` (op 131).
                    (131, &[x]) => {
                        if let V::Inst(zi) = x
                            && let Op::Cast(Cast::ZExt, b) = self.insts[zi as usize].op
                            && let V::Inst(bi) = b
                            && let Op::Cast(Cast::Bitcast, h) = self.insts[bi as usize].op
                            && matches!(self.types[self.type_of(h).0 as usize], TypeDef::Half)
                        {
                            self.insts[i as usize].op = Op::Cast(Cast::FpExt, h);
                            *changed = true;
                        }
                        None
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// What kind of instruction `i` is for merging.
    fn class(&self, effects: &[Effect], i: u32) -> Effect {
        match &self.insts[i as usize].op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => Effect::Pure,
            Op::Load(p) => {
                // A constant table reads the same whatever is stored.
                let base = match *p {
                    V::Inst(g) => match &self.insts[g as usize].op {
                        Op::Gep(_, base, _) => *base,
                        _ => *p,
                    },
                    _ => *p,
                };
                match base {
                    V::Global(g)
                        if self.globals[g as usize].init.is_some() && !self.globals[g as usize].writable =>
                    {
                        Effect::Pure
                    }
                    _ => Effect::Reads,
                }
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => Effect::Writes,
            Op::Phi(_) => Effect::Lanes,
            Op::Call(f, _) => {
                if self.pure_reads.contains(&i) || self.is_host_table_read(i) {
                    Effect::Pure
                } else {
                    effects[*f as usize]
                }
            }
        }
    }

    fn key(&self, i: u32) -> Option<Key> {
        let inst = &self.insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                // Integer sums, products and bit operations whichever way
                // round; float ones as written (which NaN an operation of
                // two NaNs gives is the hardware's choice by operand).
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && self.int_bits(inst.ty).is_some();
                let (a, b) = if commutes && b < a {
                    (*b, *a)
                } else {
                    (*a, *b)
                };
                Key::Bin(*op as u8, inst.flags, a, b)
            }
            Op::Cast(op, v) => Key::Cast(*op as u8, inst.ty, *v),
            Op::Cmp(p, a, b) => Key::Cmp(*p, *a, *b),
            Op::Select(c, t, f) => Key::Select(*c, *t, *f),
            Op::Extract(a, n) => Key::Extract(*a, *n),
            // A size query stays where the lowering put it: AMD's D3D12
            // compiler (amdxc64 32.0.32029.2010, RDNA4) crashes making the
            // pipeline of some compute programs when one `getDimensions`
            // serves the uses of another below it (29 of the title's
            // `CS_RaytracingResolve` programs; RDNA2 makes them either way).
            Op::Call(f, _) if self.funcs[*f as usize].name == "dx.op.getDimensions" => return None,
            Op::Call(f, args) => Key::Call(*f, args.clone()),
            Op::Gep(ty, p, idx) => Key::Gep(*ty, *p, idx.clone()),
            Op::Load(p) => Key::Load(*p),
            _ => return None,
        })
    }

    /// Whether instruction `i` can modify or synchronize global buffer memory
    /// (potentially aliasing a `RawBuffer` SRV): only buffer UAV stores,
    /// buffer atomics, and global UAV barriers (`dx.op.barrier` with bit 2).
    /// LDS / private `Op::Store`, `Op::AtomicRmw`, `storeOutput`,
    /// `textureStore`, and group/LDS-only barriers cannot modify a `RawBuffer` SRV.
    fn is_global_buffer_write(&self, effects: &[Effect], i: u32) -> bool {
        if self.class(effects, i) != Effect::Writes {
            return false;
        }
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => false,
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                let short = name.strip_prefix("dx.op.").unwrap_or(name);
                if short.starts_with("storeOutput")
                    || short.starts_with("storePatchConstant")
                    || short.starts_with("storeVertexOutput")
                    || short.starts_with("storePrimitiveOutput")
                    || short.starts_with("setMeshOutputCounts")
                    || short.starts_with("emitStream")
                    || short.starts_with("cutStream")
                    || short.starts_with("discard")
                    || short.starts_with("textureStore")
                {
                    return false;
                }
                if short == "barrier" {
                    // DXIL barrier mode bit 2 = UAV_FENCE_GLOBAL, bit 4 = UAV_FENCE_THREAD_GROUP;
                    // bit 1 = SYNC_THREAD_GROUP, bit 8 = TGSM_FENCE.
                    return args.get(1).and_then(|v| self.int_k(*v)).is_none_or(|(_, m)| m & 6 != 0);
                }
                true
            }
            _ => true,
        }
    }

    /// Global-buffer-only memory regions for read-only `RawBuffer` SRVs (`kind 11`,
    /// including `-Cbv` raw constant buffer twins). If the shader performs no
    /// global buffer writes at all, returns all zeros (full cross-block &
    /// cross-loop CSE!).
    fn srv_memory_regions(&self, tree: &Tree, effects: &[Effect]) -> Vec<usize> {
        let n = self.blocks.len();
        let any_global = tree
            .order
            .iter()
            .any(|&b| self.blocks[b].body.iter().any(|&i| self.is_global_buffer_write(effects, i)));
        if !any_global {
            return vec![0; n];
        }
        let mut entry: Vec<_> = (0..n).collect();
        let mut exit = vec![None; n];
        for &b in &tree.order {
            if let Some((&p, rest)) = tree.preds[b].split_first()
                && let Some(region) = exit[p]
                && rest.iter().all(|&p| exit[p] == Some(region))
            {
                entry[b] = region;
            }
            exit[b] = Some(
                self.blocks[b]
                    .body
                    .iter()
                    .rev()
                    .find(|&&i| self.is_global_buffer_write(effects, i))
                    .map_or(entry[b], |&i| n + i as usize),
            );
        }
        entry
    }

    /// For a raw-buffer SRV `dx.op.rawBufferLoad.*` (`ResourceProperties` kind
    /// `11`), returns `(func, args, source_handle)` from `annotateHandle`.
    fn raw_srv_load(&self, i: u32) -> Option<(u32, &[V], V)> {
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return None;
        };
        if !self.funcs[*f as usize]
            .name
            .starts_with("dx.op.rawBufferLoad.")
        {
            return None;
        }
        let V::Inst(handle) = *args.get(1)? else {
            return None;
        };
        let Op::Call(annotate, a) = &self.insts[handle as usize].op else {
            return None;
        };
        if self.funcs[*annotate as usize].name != "dx.op.annotateHandle" {
            return None;
        }
        let V::Const(props) = *a.get(2)? else {
            return None;
        };
        let Const::Aggregate(words) = &self.consts[props as usize].1 else {
            return None;
        };
        let src = *a.get(1)?;
        (self.int_k(V::Const(*words.first()?)) == Some((32, 11)))
            .then_some((*f, args.as_slice(), src))
    }

    /// Host-populated read-only root SRV tables (`SLOT_STRIDES`, `SLOT_MEMORY`,
    /// `SLOT_MEMORY_VAS`) in `ROOT_CBV_SPACE` are never written or aliased by
    /// shaders, so reads from them are pure.
    fn is_host_table_read(&self, i: u32) -> bool {
        let Some((_, _, V::Inst(create))) = self.raw_srv_load(i) else {
            return false;
        };
        let Op::Call(f, args) = &self.insts[create as usize].op else {
            return false;
        };
        if self.funcs[*f as usize].name != "dx.op.createHandleFromBinding" {
            return false;
        }
        let Some(V::Const(bind)) = args.get(1) else {
            return false;
        };
        let Const::Aggregate(fields) = &self.consts[*bind as usize].1 else {
            return false;
        };
        let [lower, upper, space, kind] = fields.as_slice() else {
            return false;
        };
        let Some((32, slot)) = self.int_k(V::Const(*lower)) else {
            return false;
        };
        self.int_k(V::Const(*upper)) == Some((32, slot))
            && self.int_k(V::Const(*space)) == Some((32, HOST_TABLE_SPACE))
            && self.int_k(V::Const(*kind)) == Some((8, 0))
            && HOST_TABLE_SLOTS.contains(&slot)
    }

    fn raw_srv_key(&self, i: u32, region: usize) -> Option<Key> {
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return None;
        };
        let fname = self.funcs[*f as usize].name.as_str();
        let is_raw = fname.starts_with("dx.op.rawBufferLoad.");
        let is_typed = !is_raw && fname.starts_with("dx.op.bufferLoad.");
        if !is_raw && !is_typed {
            return None;
        }
        let V::Inst(handle) = *args.get(1)? else {
            return None;
        };
        let Op::Call(annotate, a) = &self.insts[handle as usize].op else {
            return None;
        };
        if self.funcs[*annotate as usize].name != "dx.op.annotateHandle" {
            return None;
        }
        let V::Const(props) = *a.get(2)? else {
            return None;
        };
        let Const::Aggregate(words) = &self.consts[props as usize].1 else {
            return None;
        };
        // Read-only SRVs with no UAV/coherent/ROV flags:
        // RawBuffer SRV (kind 11), StructuredBuffer SRV (kind 12), TypedBuffer SRV (kind 10).
        let kind = self.int_k(V::Const(*words.first()?));
        let ok = if is_raw {
            matches!(kind, Some((32, 11 | 12)))
        } else {
            kind == Some((32, 10))
        };
        ok.then(|| Key::BufferRead(region, *f, args.clone()))
    }

    /// [`FOLD`], [`REUSE`], [`FACTS`], [`LOADS`] and [`DOM_LOADS`]: one walk
    /// over the dominator tree. Returns whether anything changed.
    fn merge(&mut self, passes: u32) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let tree = {
            #[cfg(feature = "profiling")]
            let _span = crate::profile::span("merge.dominators");
            self.dominator_tree()
        };
        let regions = (passes & DOM_LOADS != 0).then(|| {
            #[cfg(feature = "profiling")]
            let _span = crate::profile::span("merge.memory_regions");
            self.srv_memory_regions(&tree, &effects)
        });
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut changed = false;
        // Joins of one value: until none is left (one gone can leave
        // another with one value).
        if passes & FOLD != 0 {
            #[cfg(feature = "profiling")]
            let _span = crate::profile::span("merge.phis");
            let mut again = true;
            while again {
                again = false;
                for &b in &tree.order {
                    for &p in &self.blocks[b].phis {
                        if repl[p as usize].is_some() {
                            continue;
                        }
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            continue;
                        };
                        let mut one = None;
                        let mut same = true;
                        for &(v, _) in incoming {
                            let v = resolve(&repl, v);
                            if v == V::Inst(p) {
                                continue;
                            }
                            match one {
                                None => one = Some(v),
                                Some(o) if o == v => {}
                                Some(_) => same = false,
                            }
                        }
                        if let (true, Some(v)) = (same, one) {
                            repl[p as usize] = Some(v);
                            again = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        // The values every path to the block being walked has computed
        // (those of the blocks above it in the tree, and its own so far).
        let mut known: HashMap<Key, V> = HashMap::new();
        #[cfg(feature = "profiling")]
        let entry_keys = crate::profile::merge_entry();
        #[cfg(not(feature = "profiling"))]
        let entry_keys = true;
        // The reads of the block being walked since its last store.
        let mut read: HashMap<Key, V> = HashMap::new();
        let mut facts = Facts::default();
        let (yes, no) = (self.bool(true), self.bool(false));
        enum Step {
            Enter(usize),
            Leave(Vec<Key>, Learned),
        }
        let mut steps = vec![Step::Enter(0)];
        #[cfg(feature = "profiling")]
        let walk = crate::profile::span("merge.walk");
        while let Some(step) = steps.pop() {
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(keys, learned) => {
                    for k in keys {
                        known.remove(&k);
                    }
                    for v in learned.bits {
                        facts.bits.remove(&v);
                    }
                    for k in learned.compares {
                        facts.compares.remove(&k);
                    }
                    for (v, prev) in learned.max_u.into_iter().rev() {
                        match prev {
                            Some(old) => {
                                facts.max_u.insert(v, old);
                            }
                            None => {
                                facts.max_u.remove(&v);
                            }
                        }
                    }
                    for pair in learned.or_pairs {
                        facts.or_pairs.remove(&pair);
                    }
                    continue;
                }
            };
            let mut added = Vec::new();
            // Reached from one block alone, by one side of its branch: the
            // condition is that side's, here and in every block below.
            let mut learned = Learned::default();
            if passes & FACTS != 0
                && let [p] = tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                self.learn(resolve(&repl, c), b == t, &mut facts, &mut learned, 8);
            }
            let known_bit = |facts: &Facts, v: V| match facts.bits.get(&v) {
                Some(true) => yes,
                Some(false) => no,
                None => v,
            };
            let mut region = regions.as_ref().map_or(0, |r| r[b]);
            read.clear();
            // Two joins of the same values from the same blocks are one.
            if passes & REUSE != 0 && self.blocks[b].phis.len() > 1 {
                let mut joins: HashMap<Vec<(usize, V)>, V> = HashMap::new();
                for &p in &self.blocks[b].phis {
                    if repl[p as usize].is_some() {
                        continue;
                    }
                    let ty = self.insts[p as usize].ty;
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        continue;
                    };
                    let mut key: Vec<(usize, V)> = incoming
                        .iter()
                        .map(|&(v, from)| (from, resolve(&repl, v)))
                        .collect();
                    key.sort();
                    // The type too: an undefined value of one type is not
                    // that of another.
                    key.push((ty.0 as usize, V::Global(u32::MAX)));
                    match joins.get(&key) {
                        Some(&first) => {
                            repl[p as usize] = Some(first);
                            changed = true;
                        }
                        None => {
                            joins.insert(key, V::Inst(p));
                        }
                    }
                }
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            for i in body {
                map_operands(&mut self.insts[i as usize].op, |v| {
                    let v = resolve(&repl, v);
                    let bit = known_bit(&facts, v);
                    changed |= bit != v;
                    bit
                });
                if let Op::Cmp(p, x, y) = self.insts[i as usize].op
                    && let Some(&holds) = facts.compares.get(&(p, x, y))
                {
                    repl[i as usize] = Some(if holds { yes } else { no });
                    changed = true;
                    continue;
                }
                if passes & FOLD != 0
                    && let Some(v) = self.simplify(i, &facts, &mut changed)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                if passes & FACTS != 0
                    && let Some(v) = self.fold_with_facts(&facts, i, yes)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                let class = self.class(&effects, i);
                let across = if passes & REUSE != 0 && class == Effect::Pure {
                    self.key(i)
                } else if regions.is_some() && class == Effect::Reads {
                    self.raw_srv_key(i, region)
                } else {
                    None
                };
                if let Some(key) = across {
                    let first = if entry_keys {
                        match known.entry(key) {
                            std::collections::hash_map::Entry::Occupied(entry) => Some(*entry.get()),
                            std::collections::hash_map::Entry::Vacant(entry) => {
                                added.push(entry.key().clone());
                                entry.insert(V::Inst(i));
                                None
                            }
                        }
                    } else if let Some(&first) = known.get(&key) {
                        Some(first)
                    } else {
                        known.insert(key.clone(), V::Inst(i));
                        added.push(key);
                        None
                    };
                    if let Some(first) = first {
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                }
                // Reads of memory, and wave operations (the same lanes run
                // the whole block): the block's own earlier one.
                if passes & LOADS != 0
                    && matches!(class, Effect::Reads | Effect::Lanes)
                    && let Some(key) = self.key(i)
                {
                    if let Some(&first) = read.get(&key) {
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                    read.insert(key, V::Inst(i));
                }
                if class == Effect::Writes {
                    if self.is_global_buffer_write(&effects, i) {
                        region = self.blocks.len() + i as usize;
                    }
                    read.clear();
                }
                kept.push(i);
            }
            self.blocks[b].body = kept;
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                let c = known_bit(&facts, resolve(&repl, c));
                self.blocks[b].term = Some(Term::CondBr(c, t, f));
            }
            steps.push(Step::Leave(added, learned));
            for &c in tree.children[b].iter().rev() {
                steps.push(Step::Enter(c));
            }
        }
        #[cfg(feature = "profiling")]
        drop(walk);
        if !changed {
            return false;
        }
        #[cfg(feature = "profiling")]
        let _rewrite = crate::profile::span("merge.rewrite_uses");
        // Everything that read a replaced value reads its replacement
        // (joins read values from blocks walked after them).
        for blk in &mut self.blocks {
            blk.phis.retain(|&p| repl[p as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// [`FOLD`]: a branch on a constant goes one way. The side not taken
    /// loses the branching block's values at its joins, and so do the joins
    /// of blocks that nothing reaches any more. Returns whether a branch
    /// changed.
    fn prune(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let Some(Term::CondBr(c, t, f)) = self.blocks[b].term else {
                continue;
            };
            // Both sides one block: two edges into it, left as they are.
            if t == f {
                continue;
            }
            let Some((_, k)) = self.int_k(c) else {
                continue;
            };
            let (taken, not) = if k != 0 { (t, f) } else { (f, t) };
            self.blocks[b].term = Some(Term::Br(taken));
            changed = true;
            for n in 0..self.blocks[not].phis.len() {
                let p = self.blocks[not].phis[n];
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    incoming.retain(|&(_, from)| from != b);
                }
            }
        }
        if !changed {
            return false;
        }
        let reached = self.reached();
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for (_, blk) in blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &p in &blk.phis {
                if let Op::Phi(incoming) = &mut insts[p as usize].op {
                    incoming.retain(|&(_, from)| reached[from]);
                }
            }
        }
        true
    }

    /// [`FOLD`]: contracts empty unconditional forward trampoline blocks,
    /// folds degenerate `CondBr(c, s, s)`, and merges linear single-predecessor
    /// chains (`P -> B`) while preserving loop headers and critical-edge phi
    /// trampolines.
    fn simplify_cfg(&mut self) -> bool {
        if self.blocks.len() <= 1 {
            return false;
        }
        let mut any_changed = false;
        for _ in 0..8 {
            let n = self.blocks.len();
            let tree = self.dominator_tree();
            let mut rpo = vec![usize::MAX; n];
            for (idx, &b) in tree.order.iter().enumerate() {
                rpo[b] = idx;
            }
            let mut is_loop_header = vec![false; n];
            for &b in &tree.order {
                for &p in &tree.preds[b] {
                    if rpo[p] != usize::MAX && rpo[p] >= rpo[b] {
                        is_loop_header[b] = true;
                        break;
                    }
                }
            }

            let mut round_changed = false;

            // Pass A: fold identical CondBr(c, s, s) -> Br(s) when phi values match.
            for &b in &tree.order {
                let Some(Term::CondBr(_, t, f)) = self.blocks[b].term else {
                    continue;
                };
                if t != f {
                    continue;
                }
                let s = t;
                let phis_ok = self.blocks[s].phis.iter().all(|&p| {
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        return true;
                    };
                    let mut first: Option<V> = None;
                    for &(v, from) in incoming {
                        if from == b {
                            match first {
                                None => first = Some(v),
                                Some(prev) if prev != v => return false,
                                _ => {}
                            }
                        }
                    }
                    true
                });
                if !phis_ok {
                    continue;
                }
                self.blocks[b].term = Some(Term::Br(s));
                for &p in &self.blocks[s].phis {
                    if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                        let mut kept_one = false;
                        incoming.retain(|&(_, from)| {
                            if from != b {
                                true
                            } else if !kept_one {
                                kept_one = true;
                                true
                            } else {
                                false
                            }
                        });
                    }
                }
                round_changed = true;
            }

            // Pass B: bypass empty unconditional non-header trampolines `P -> B -> S`.
            for &b in &tree.order {
                if b == 0 || is_loop_header[b] {
                    continue;
                }
                let Some(Term::Br(s)) = self.blocks[b].term else {
                    continue;
                };
                if s == b || !self.blocks[b].phis.is_empty() || !self.blocks[b].body.is_empty() {
                    continue;
                }
                let preds = tree.preds[b].clone();
                let s_has_phis = !self.blocks[s].phis.is_empty();
                for p in preds {
                    if p == b || rpo[p] == usize::MAX {
                        continue;
                    }
                    let Some(p_term) = self.blocks[p].term else {
                        continue;
                    };
                    if matches!(p_term, Term::CondBr(_, t, f) if t == b && f == b) {
                        continue;
                    }
                    let already_pred = successors(Some(p_term)).contains(&s);
                    // Do not undo critical-edge splitting into multi-predecessor joins or
                    // loop headers when `p` stays a `CondBr` (collapsing `CondBr -> Br(s)`
                    // when `already_pred` is true is still safe).
                    if matches!(p_term, Term::CondBr(_, t, f) if t != s && f != s)
                        && (tree.preds[s].len() >= 2 || is_loop_header[s])
                    {
                        continue;
                    }
                    if s_has_phis && already_pred {
                        let compatible = self.blocks[s].phis.iter().all(|&phi| {
                            let Op::Phi(incoming) = &self.insts[phi as usize].op else {
                                return true;
                            };
                            let vb = incoming.iter().find(|&&(_, from)| from == b).map(|&(v, _)| v);
                            let vp = incoming.iter().find(|&&(_, from)| from == p).map(|&(v, _)| v);
                            vb.is_some() && vb == vp
                        });
                        if !compatible {
                            continue;
                        }
                    }
                    let new_term = match p_term {
                        Term::Br(x) if x == b => Term::Br(s),
                        Term::CondBr(c, t, f) if t == b => {
                            if f == s {
                                Term::Br(s)
                            } else {
                                Term::CondBr(c, s, f)
                            }
                        }
                        Term::CondBr(c, t, f) if f == b => {
                            if t == s {
                                Term::Br(s)
                            } else {
                                Term::CondBr(c, t, s)
                            }
                        }
                        _ => continue,
                    };
                    self.blocks[p].term = Some(new_term);
                    if s_has_phis && !already_pred {
                        for &phi in &self.blocks[s].phis {
                            if let Op::Phi(incoming) = &mut self.insts[phi as usize].op
                                && let Some(&(v, _)) = incoming.iter().find(|&&(_, from)| from == b)
                            {
                                incoming.push((v, p));
                            }
                        }
                    }
                    round_changed = true;
                }
            }

            if round_changed {
                let reached = self.reached();
                let (blocks, insts) = (&mut self.blocks, &mut self.insts);
                for (b, blk) in blocks.iter_mut().enumerate() {
                    if reached[b] {
                        for &p in &blk.phis {
                            if let Op::Phi(incoming) = &mut insts[p as usize].op {
                                incoming.retain(|&(_, from)| reached[from]);
                            }
                        }
                    } else {
                        blk.body.clear();
                        blk.phis.clear();
                        blk.term = None;
                    }
                }
                any_changed = true;
                continue;
            }

            // Pass C: merge linear single-predecessor chain `P -> B` (`P.term == Br(B)`).
            let mut touched = vec![false; n];
            for &b in &tree.order {
                if b == 0 || is_loop_header[b] || touched[b] || !self.blocks[b].phis.is_empty() {
                    continue;
                }
                if tree.preds[b].len() != 1 {
                    continue;
                }
                let p = tree.preds[b][0];
                if p == b
                    || touched[p]
                    || !matches!(self.blocks[p].term, Some(Term::Br(t)) if t == b)
                {
                    continue;
                }
                let Some(b_term) = self.blocks[b].term else {
                    continue;
                };
                let mut b_body = std::mem::take(&mut self.blocks[b].body);
                self.blocks[p].body.append(&mut b_body);
                self.blocks[p].term = Some(b_term);
                self.blocks[b].term = None;
                let succs = successors(Some(b_term));
                for (idx, &s) in succs.iter().enumerate() {
                    if succs[..idx].contains(&s) {
                        continue;
                    }
                    for &phi in &self.blocks[s].phis {
                        if let Op::Phi(incoming) = &mut self.insts[phi as usize].op {
                            for (_, from) in incoming.iter_mut() {
                                if *from == b {
                                    *from = p;
                                }
                            }
                        }
                    }
                }
                touched[p] = true;
                touched[b] = true;
                round_changed = true;
            }
            if !round_changed {
                break;
            }
            any_changed = true;
        }
        any_changed
    }

    /// Whether instruction `i` must stay whatever reads it.
    fn has_effect(&self, effects: &[Effect], i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
            _ => false,
        }
    }

    /// [`DEAD`]: keeps the instructions with an effect, the branch
    /// conditions, and what they read, transitively; the rest leave their
    /// blocks. Blocks no branch reaches are emptied (they are not written).
    fn drop_dead(&mut self) {
        let effects = self.effects();
        let reached = self.reached();
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if self.has_effect(&effects, i) {
                    mark(&mut live, &mut work, V::Inst(i));
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if reached[b] {
                blk.body.retain(|&i| live[i as usize]);
                blk.phis.retain(|&i| live[i as usize]);
            } else {
                blk.body.clear();
                blk.phis.clear();
            }
        }
        self.drop_unused_functions();
        self.drop_unused_tables();
    }

    fn dominates(idom: &[usize], a: usize, mut b: usize) -> bool {
        loop {
            if b == a {
                return true;
            }
            let p = idom[b];
            if p == b || p == usize::MAX {
                return false;
            }
            b = p;
        }
    }

    /// True if `v` is provably clamped to a bounded descriptor-heap slot
    /// (constant, `dx.op.binary.i32` UMin against a constant limit, or a raw-twin
    /// `or`/`add` of such a clamped index with a constant offset). Speculatively
    /// hoisting a uniform `createHandleFromHeap` on such an index into a loop
    /// preheader is always in-bounds and fault-free.
    fn is_clamped_heap_index(&self, v: V) -> bool {
        if self.int_k(v).is_some() {
            return true;
        }
        let V::Inst(id) = v else {
            return false;
        };
        match &self.insts[id as usize].op {
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                (name == "dx.op.binary.i32"
                    && args.first().is_some_and(|&op| self.int_k(op) == Some((32, 40)))
                    && args.get(2).is_some_and(|&lim| self.int_k(lim).is_some()))
                    || (name == "dx.op.waveReadLaneFirst.i32"
                        && args.get(1).is_some_and(|&src| self.is_clamped_heap_index(src)))
            }
            Op::Bin(Bin::Or | Bin::Add, a, b) => {
                (self.int_k(*b).is_some() && self.is_clamped_heap_index(*a))
                    || (self.int_k(*a).is_some() && self.is_clamped_heap_index(*b))
            }
            _ => false,
        }
    }

    /// True if `idx` can execute in the loop preheader without altering faults or
    /// wave/quad semantics (`in_header`: block unconditionally executes whenever
    /// the loop header runs).
    fn is_hoistable_pure(&self, effects: &[Effect], idx: u32, in_header: bool) -> bool {
        if self.class(effects, idx) != Effect::Pure {
            return false;
        }
        match &self.insts[idx as usize].op {
            Op::Bin(op, ..) => in_header || !matches!(op, Bin::SDiv | Bin::UDiv | Bin::URem),
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                let short = name.strip_prefix("dx.op.").unwrap_or(name);
                if short.starts_with("deriv") || name == "dx.op.getDimensions" {
                    return false;
                }
                if name == "dx.op.createHandleFromHeap" {
                    let non_uniform = args
                        .get(3)
                        .is_some_and(|&v| self.int_k(v) == Some((1, 1)));
                    if non_uniform {
                        return false;
                    }
                    return in_header || args.get(1).is_some_and(|&v| self.is_clamped_heap_index(v));
                }
                if self.pure_reads.contains(&idx) || self.is_host_table_read(idx) {
                    return in_header;
                }
                true
            }
            _ => true,
        }
    }

    fn operands_outside_loop(&self, def_block: &[usize], in_loop: &[bool], op: &Op) -> bool {
        let mut ok = true;
        for_each_operand(op, |v| {
            if let V::Inst(d) = v {
                let db = def_block[d as usize];
                if db == usize::MAX || in_loop[db] {
                    ok = false;
                }
            }
        });
        ok
    }

    /// True if `idx` is a constant-offset `dx.op.rawBufferLoad.*` on a read-only
    /// `ByteAddressBuffer` SRV (`ResourceProperties` kind 11). Hardware bounds
    /// checks guarantee out-of-bounds returns 0 with no faults, so hoisting it
    /// out of a loop with no buffer writes/atomics/barriers is always safe.
    fn is_hoistable_const_raw_srv_load(&self, idx: u32) -> bool {
        let Some((_, args, _)) = self.raw_srv_load(idx) else {
            return false;
        };
        args.get(2).is_some_and(|&off| self.int_k(off).is_some())
    }

    /// [`REUSE`]: hoists pure loop-invariant instructions (handles, annotations,
    /// cbuffer/immutable-table loads, invariant address arithmetic) out of
    /// natural loops into their single unconditional preheader. When
    /// `hoist_raw_srv` (`DOM_LOADS`) is set, also hoists constant-offset
    /// read-only `rawBufferLoad`s out of loops with no buffer writes or barriers.
    fn hoist_loop_invariant(&mut self, hoist_raw_srv: bool) -> bool {
        let n = self.blocks.len();
        if n == 0 {
            return false;
        }
        let tree = self.dominator_tree();
        let effects = self.effects();
        let mut headers: HashMap<usize, Vec<usize>> = HashMap::new();
        for &h in &tree.order {
            for &p in &tree.preds[h] {
                if Self::dominates(&tree.idom, h, p) {
                    headers.entry(h).or_default().push(p);
                }
            }
        }
        if headers.is_empty() {
            return false;
        }
        let mut def_block = vec![usize::MAX; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &p in &blk.phis {
                def_block[p as usize] = b;
            }
            for &id in &blk.body {
                def_block[id as usize] = b;
            }
        }
        let mut any_changed = false;
        loop {
            let mut round_changed = false;
            for &h in tree.order.iter().rev() {
                let Some(tails) = headers.get(&h) else {
                    continue;
                };
                let preheader = tree.idom[h];
                if preheader == h
                    || preheader >= n
                    || !matches!(self.blocks[preheader].term, Some(Term::Br(t)) if t == h)
                {
                    continue;
                }
                let mut in_loop = vec![false; n];
                in_loop[h] = true;
                let mut work = Vec::new();
                for &t in tails {
                    if !in_loop[t] {
                        in_loop[t] = true;
                        work.push(t);
                    }
                }
                while let Some(b) = work.pop() {
                    for &p in &tree.preds[b] {
                        if p < n && !in_loop[p] {
                            in_loop[p] = true;
                            work.push(p);
                        }
                    }
                }
                if !tree.preds[h].iter().all(|&p| in_loop[p] || p == preheader) {
                    continue;
                }
                let loop_blocks: Vec<usize> = tree
                    .order
                    .iter()
                    .copied()
                    .filter(|&b| in_loop[b])
                    .collect();
                let loop_no_buf_write = hoist_raw_srv
                    && loop_blocks.iter().all(|&b| {
                        self.blocks[b].body.iter().all(|&id| {
                            self.class(&effects, id) != Effect::Writes
                                || matches!(
                                    &self.insts[id as usize].op,
                                    Op::Call(f, _)
                                        if self.funcs[*f as usize]
                                            .name
                                            .starts_with("dx.op.textureStore.")
                                )
                        })
                    });
                let mut hoisted = Vec::new();
                for &b in &loop_blocks {
                    let in_header = b == h;
                    let body = std::mem::take(&mut self.blocks[b].body);
                    let mut keep = Vec::with_capacity(body.len());
                    for id in body {
                        let hoistable = self.is_hoistable_pure(&effects, id, in_header)
                            || (loop_no_buf_write && self.is_hoistable_const_raw_srv_load(id));
                        if hoistable
                            && self.operands_outside_loop(
                                &def_block,
                                &in_loop,
                                &self.insts[id as usize].op,
                            )
                        {
                            def_block[id as usize] = preheader;
                            hoisted.push(id);
                            round_changed = true;
                            any_changed = true;
                        } else {
                            keep.push(id);
                        }
                    }
                    self.blocks[b].body = keep;
                }
                if !hoisted.is_empty() {
                    self.blocks[preheader].body.extend(hoisted);
                }
            }
            if !round_changed {
                break;
            }
        }
        any_changed
    }

    fn narrow_guarded_selects(&mut self) -> bool {
        let reached = self.reached();
        let mut uses = vec![0u32; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize] += 1;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(u), _, _)) = blk.term {
                uses[u as usize] += 1;
            }
        }
        let is_safe_passthrough = |id: u32, insts: &[Inst], funcs: &[Func]| -> bool {
            let eff = match &insts[id as usize].op {
                Op::Call(f, _) => effect(&funcs[*f as usize]),
                _ => Effect::Pure,
            };
            if eff != Effect::Pure {
                return false;
            }
            matches!(
                insts[id as usize].op,
                Op::Bin(b, ..) if !matches!(b, Bin::SDiv | Bin::UDiv | Bin::URem)
            ) || matches!(
                insts[id as usize].op,
                Op::Cast(..) | Op::Cmp(..) | Op::Extract(..) | Op::Select(..)
            )
        };
        let mut dead_q = Vec::new();
        let drop_dead_uses = |dead_q: &mut Vec<u32>,
                              uses: &mut [u32],
                              insts: &[Inst],
                              funcs: &[Func]| {
            while let Some(d) = dead_q.pop() {
                let is_pure = match &insts[d as usize].op {
                    Op::Call(f, _) => effect(&funcs[*f as usize]) == Effect::Pure,
                    Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => false,
                    _ => true,
                };
                if !is_pure {
                    continue;
                }
                for_each_operand(&insts[d as usize].op, |v| {
                    if let V::Inst(op) = v
                        && uses[op as usize] > 0
                    {
                        uses[op as usize] -= 1;
                        if uses[op as usize] == 0 {
                            dead_q.push(op);
                        }
                    }
                });
            }
        };

        let mut changed = false;
        let block_count = self.blocks.len();
        for b in (0..block_count).rev() {
            if !reached[b] {
                continue;
            }
            for idx in (0..self.blocks[b].body.len()).rev() {
                let s_id = self.blocks[b].body[idx];
                let Op::Select(cond, t, f) = self.insts[s_id as usize].op else {
                    continue;
                };
                let mut stack = vec![(t, true), (f, false)];
                let mut seen = HashSet::new();
                while let Some((val, want)) = stack.pop() {
                    let V::Inst(u) = val else {
                        continue;
                    };
                    if uses[u as usize] != 1
                        || !seen.insert(u)
                        || !is_safe_passthrough(u, &self.insts, &self.funcs)
                    {
                        continue;
                    }
                    let mut op = self.insts[u as usize].op.clone();
                    let mut local_changed = false;
                    let mut next = Vec::new();
                    map_operands(&mut op, |v| {
                        if let V::Inst(s2) = v
                            && let Op::Select(c2, t2, f2) = self.insts[s2 as usize].op
                            && c2 == cond
                        {
                            let chosen = if want { t2 } else { f2 };
                            if chosen != v {
                                if uses[s2 as usize] > 0 {
                                    uses[s2 as usize] -= 1;
                                    if uses[s2 as usize] == 0 {
                                        dead_q.push(s2);
                                    }
                                }
                                if let V::Inst(cn) = chosen {
                                    uses[cn as usize] += 1;
                                }
                                drop_dead_uses(&mut dead_q, &mut uses, &self.insts, &self.funcs);
                                local_changed = true;
                                next.push(chosen);
                                return chosen;
                            }
                        }
                        next.push(v);
                        v
                    });
                    if local_changed {
                        self.insts[u as usize].op = op;
                        changed = true;
                    }
                    for nv in next {
                        stack.push((nv, want));
                    }
                }
            }
        }
        changed
    }

    /// [`REUSE`]: hoists duplicate pure `createHandleFromHeap` / `annotateHandle`
    /// chains across sibling branches to their lowest common dominator when all
    /// operands already dominate that block, then lets `merge()` deduplicate them.
    fn hoist_heap_handles(&mut self) -> bool {
        let effects = self.effects();
        let is_pure_handle_op = |id: u32| -> bool {
            if self.class(&effects, id) != Effect::Pure {
                return false;
            }
            match &self.insts[id as usize].op {
                Op::Bin(..) | Op::Cmp(..) | Op::Select(..) | Op::Cast(..) => true,
                Op::Call(f, args) => {
                    let f = &self.funcs[*f as usize];
                    f.attr == Some(Attr::ReadNone)
                        && (f.name != "dx.op.createHandleFromHeap"
                            || args.get(3).is_some_and(|&nu| self.int_k(nu) == Some((1, 0))))
                }
                _ => false,
            }
        };

        let mut needed = vec![false; self.insts.len()];
        let mut work = Vec::new();
        for blk in &self.blocks {
            for &id in &blk.body {
                if let Op::Call(f, args) = &self.insts[id as usize].op
                    && self.funcs[*f as usize].name == "dx.op.createHandleFromHeap"
                    && args.get(3).is_some_and(|&nu| self.int_k(nu) == Some((1, 0)))
                    && !needed[id as usize]
                {
                    needed[id as usize] = true;
                    work.push(id);
                }
            }
        }
        if work.is_empty() {
            return false;
        }
        while let Some(id) = work.pop() {
            for_each_operand(&self.insts[id as usize].op, |v| {
                if let V::Inst(u) = v
                    && !needed[u as usize]
                    && is_pure_handle_op(u)
                {
                    needed[u as usize] = true;
                    work.push(u);
                }
            });
        }
        for blk in &self.blocks {
            for &id in &blk.body {
                if let Op::Call(f, args) = &self.insts[id as usize].op
                    && self.funcs[*f as usize].name == "dx.op.annotateHandle"
                    && let Some(&V::Inst(h)) = args.get(1)
                    && needed[h as usize]
                {
                    needed[id as usize] = true;
                }
            }
        }

        let mut any_changed = false;
        for _ in 0..8 {
            let tree = self.dominator_tree();
            if tree.order.len() < 3 {
                break;
            }
            let n = self.blocks.len();
            let mut depth = vec![0usize; n];
            for &b in tree.order.iter().skip(1) {
                depth[b] = depth[tree.idom[b]] + 1;
            }
            let lca_of = |mut a: usize, mut b: usize| -> usize {
                while depth[a] > depth[b] {
                    a = tree.idom[a];
                }
                while depth[b] > depth[a] {
                    b = tree.idom[b];
                }
                while a != b {
                    a = tree.idom[a];
                    b = tree.idom[b];
                }
                a
            };

            let mut def_block = vec![usize::MAX; self.insts.len()];
            for &b in &tree.order {
                for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                    def_block[id as usize] = b;
                }
            }

            let mut index_by_key: HashMap<Key, usize> = HashMap::new();
            let mut groups: Vec<Vec<(usize, u32)>> = Vec::new();
            for &b in &tree.order {
                if b == 0 {
                    continue;
                }
                for &id in &self.blocks[b].body {
                    if !needed[id as usize] {
                        continue;
                    }
                    let Some(key) = self.key(id) else {
                        continue;
                    };
                    if let Some(&gi) = index_by_key.get(&key) {
                        groups[gi].push((b, id));
                    } else {
                        index_by_key.insert(key, groups.len());
                        groups.push(vec![(b, id)]);
                    }
                }
            }

            let mut move_out = vec![false; self.insts.len()];
            let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
            let mut hoist_to: Vec<Vec<u32>> = vec![Vec::new(); n];
            let mut round_changed = false;

            for occs in groups {
                if occs.len() < 2 {
                    continue;
                }
                let first_b = occs[0].0;
                if occs.iter().all(|&(b, _)| b == first_b) {
                    continue;
                }
                let lca = occs.iter().skip(1).fold(first_b, |acc, &(b, _)| lca_of(acc, b));
                if occs.iter().any(|&(b, _)| b == lca) {
                    continue;
                }
                let rep = occs[0].1;
                let mut ready = true;
                for_each_operand(&self.insts[rep as usize].op, |v| {
                    if let V::Inst(op) = v {
                        let db = def_block[op as usize];
                        if db == usize::MAX || !Self::dominates(&tree.idom, db, lca) {
                            ready = false;
                        }
                    }
                });
                if !ready {
                    continue;
                }
                move_out[rep as usize] = true;
                hoist_to[lca].push(rep);
                for &(_, other) in &occs[1..] {
                    repl[other as usize] = Some(V::Inst(rep));
                }
                round_changed = true;
            }

            if !round_changed {
                break;
            }
            any_changed = true;
            for &b in &tree.order {
                self.blocks[b]
                    .body
                    .retain(|&id| !move_out[id as usize] && repl[id as usize].is_none());
                if !hoist_to[b].is_empty() {
                    self.blocks[b].body.extend(hoist_to[b].iter().copied());
                }
            }
            for blk in &mut self.blocks {
                for &id in blk.phis.iter().chain(&blk.body) {
                    map_operands(&mut self.insts[id as usize].op, |v| resolve(&repl, v));
                }
                if let Some(Term::CondBr(c, t, f)) = blk.term {
                    blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
            }
        }
        any_changed
    }

    fn wave_rlf_arg(&self, v: V) -> Option<V> {
        let V::Inst(id) = v else { return None };
        let Op::Call(f, args) = &self.insts[id as usize].op else {
            return None;
        };
        if self.funcs[*f as usize]
            .name
            .starts_with("dx.op.waveReadLaneFirst.")
            && args.first().is_some_and(|&op| self.int_k(op) == Some((32, 118)))
        {
            args.get(1).copied()
        } else {
            None
        }
    }

    /// Computes which SSA values are guaranteed wave-uniform across all active lanes.
    fn wave_uniform_set(&self) -> Vec<bool> {
        let mut uni = vec![false; self.insts.len()];
        let tree = (!self.blocks.is_empty()).then(|| self.dominator_tree());
        let mut def_block = vec![usize::MAX; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &p in &blk.phis {
                def_block[p as usize] = b;
            }
        }
        let op_uniform = |id: u32, uni: &[bool]| -> bool {
            let is_u = |v: V| match v {
                V::Const(_) | V::Global(_) | V::Func(_) => true,
                V::Inst(i) => uni[i as usize],
            };
            match &self.insts[id as usize].op {
                Op::Bin(_, a, b) | Op::Cmp(_, a, b) => is_u(*a) && is_u(*b),
                Op::Cast(_, v) | Op::Extract(v, _) => is_u(*v),
                Op::Select(c, t, f) => {
                    (is_u(*t) && is_u(*f))
                        && (is_u(*c)
                            || self.wave_rlf_arg(*t) == Some(*f)
                            || self.wave_rlf_arg(*f) == Some(*t))
                }
                Op::Phi(incoming) => {
                    let Some(ref tree) = tree else {
                        return false;
                    };
                    let b = def_block[id as usize];
                    if b == usize::MAX || b == 0 || tree.idom[b] == usize::MAX {
                        return false;
                    }
                    if !incoming.iter().all(|&(v, _)| is_u(v)) {
                        return false;
                    }
                    let n_blocks = self.blocks.len();
                    let mut visited = vec![false; n_blocks];
                    let mut can_escape = vec![false; n_blocks];
                    let mut region = Vec::new();
                    let mut stack = Vec::new();
                    for &(_, pred) in incoming {
                        if pred >= n_blocks || tree.idom[pred] == usize::MAX {
                            return false;
                        }
                        let stop = if Self::dominates(&tree.idom, b, pred) {
                            b
                        } else {
                            tree.idom[b]
                        };
                        for &u in &region {
                            visited[u] = false;
                            can_escape[u] = false;
                        }
                        region.clear();
                        stack.clear();
                        stack.push(pred);
                        visited[pred] = true;
                        region.push(pred);
                        while let Some(x) = stack.pop() {
                            if x == stop {
                                continue;
                            }
                            if x == 0 {
                                return false;
                            }
                            for &p in &tree.preds[x] {
                                if !visited[p] {
                                    visited[p] = true;
                                    region.push(p);
                                    stack.push(p);
                                }
                            }
                        }
                        let mut changed_esc = true;
                        while changed_esc {
                            changed_esc = false;
                            for &u in &region {
                                if u == pred || u == stop || can_escape[u] {
                                    continue;
                                }
                                let escapes = successors(self.blocks[u].term).iter().any(|&s| {
                                    !visited[s]
                                        || (stop == b && s == stop)
                                        || (s != pred && s != stop && can_escape[s])
                                });
                                if escapes {
                                    can_escape[u] = true;
                                    changed_esc = true;
                                }
                            }
                        }
                        for &x in &region {
                            let Some(Term::CondBr(c, t, f)) = self.blocks[x].term else {
                                continue;
                            };
                            if is_u(c) {
                                continue;
                            }
                            if x == pred || x == stop {
                                return false;
                            }
                            if !visited[t]
                                || !visited[f]
                                || (stop == b && (t == stop || f == stop))
                                || can_escape[t]
                                || can_escape[f]
                            {
                                return false;
                            }
                        }
                    }
                    true
                }
                Op::Call(f, args) => {
                    let name = self.funcs[*f as usize].name.as_str();
                    let short = name.strip_prefix("dx.op.").unwrap_or(name);
                    if short.starts_with("groupId.")
                        || short.starts_with("waveReadLaneFirst.")
                        || short.starts_with("waveActiveAllEqual.")
                        || short.starts_with("waveActiveOp.")
                        || short.starts_with("waveActiveBit.")
                        || short == "waveAnyTrue"
                        || short == "waveAllTrue"
                        || short == "waveActiveBallot"
                        || short == "createHandleFromBinding"
                    {
                        true
                    } else if short.starts_with("cbufferLoadLegacy.") {
                        args.get(1).is_some_and(|&h| is_u(h))
                            && args.get(2).is_some_and(|&row| is_u(row))
                    } else if short == "createHandleFromHeap" {
                        args.get(3).is_some_and(|&nu| self.int_k(nu) == Some((1, 0)))
                            || args.get(1).is_some_and(|&idx| is_u(idx))
                    } else if short == "annotateHandle" {
                        args.get(1).is_some_and(|&h| is_u(h))
                    } else if short.starts_with("waveReadLaneAt.") {
                        args.get(2).is_some_and(|&lane| is_u(lane))
                    } else if short.starts_with("rawBufferLoad.") {
                        self.raw_srv_load(id).is_some()
                            && args.get(1).is_some_and(|&h| is_u(h))
                            && args.get(2).is_some_and(|&idx| is_u(idx))
                            && args.get(3).is_none_or(|&off| {
                                matches!(
                                    off,
                                    V::Const(c) if matches!(self.consts[c as usize].1, Const::Undef)
                                ) || is_u(off)
                            })
                    } else if short.starts_with("unary.")
                        || short.starts_with("unaryBits.")
                        || short.starts_with("binary.")
                        || short.starts_with("tertiary.")
                        || short.starts_with("isSpecialFloat.")
                        || short.starts_with("dot")
                    {
                        args.iter().skip(1).all(|&a| is_u(a))
                    } else {
                        false
                    }
                }
                _ => false,
            }
        };
        for id in 0..self.insts.len() as u32 {
            if matches!(
                self.insts[id as usize].op,
                Op::Bin(..)
                    | Op::Cmp(..)
                    | Op::Cast(..)
                    | Op::Extract(..)
                    | Op::Select(..)
                    | Op::Phi(..)
                    | Op::Call(..)
            ) {
                uni[id as usize] = true;
            }
        }
        loop {
            let mut changed = false;
            for id in 0..self.insts.len() as u32 {
                if uni[id as usize] && !op_uniform(id, &uni) {
                    uni[id as usize] = false;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        uni
    }

    /// Eliminates `dx.op.waveReadLaneFirst.*(v)` when `v` is provably wave-uniform,
    /// and clears `nonUniformIndex` on `dx.op.createHandleFromHeap` when its index
    /// is provably wave-uniform.
    fn fold_uniform_wave_reads(&mut self) -> bool {
        let uni = self.wave_uniform_set();
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut clear_nu: Vec<usize> = Vec::new();
        let mut any_repl = false;
        let is_u = |v: V| match v {
            V::Const(_) | V::Global(_) | V::Func(_) => true,
            V::Inst(u) => uni[u as usize],
        };
        for (id, inst) in self.insts.iter().enumerate() {
            if let Op::Call(f, args) = &inst.op {
                let name = self.funcs[*f as usize].name.as_str();
                if name.starts_with("dx.op.waveReadLaneFirst.")
                    && args.first().is_some_and(|&op| self.int_k(op) == Some((32, 118)))
                    && let Some(&arg) = args.get(1)
                    && is_u(arg)
                {
                    repl[id] = Some(arg);
                    any_repl = true;
                } else if name == "dx.op.createHandleFromHeap"
                    && let Some(&idx) = args.get(1)
                    && let Some(&nu) = args.get(3)
                    && self.int_k(nu) == Some((1, 1))
                    && is_u(idx)
                {
                    clear_nu.push(id);
                }
            }
        }
        if !any_repl && clear_nu.is_empty() {
            return false;
        }
        if !clear_nu.is_empty() {
            let f_false = self.bool(false);
            for id in clear_nu {
                if let Op::Call(_, ref mut args) = self.insts[id].op {
                    args[3] = f_false;
                }
            }
        }
        if any_repl {
            for inst in &mut self.insts {
                map_operands(&mut inst.op, |v| resolve(&repl, v));
            }
            for blk in &mut self.blocks {
                if let Some(Term::CondBr(c, t, f)) = blk.term {
                    blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
            }
        }
        true
    }

    /// Checks that `rlf_v`, after replacing `dx.op.waveReadLaneFirst(118, arg)`
    /// calls inside `hdr` with `arg`, is structurally equal to loop-invariant `inv_v`.
    fn strip_rlf_eq(&self, in_hdr: &[bool], rlf_v: V, inv_v: V, depth: u8) -> bool {
        if depth > 16 {
            return false;
        }
        if let Some(arg) = self.wave_rlf_arg(rlf_v) {
            return self.strip_rlf_eq(in_hdr, arg, inv_v, depth + 1);
        }
        if let (Some(ka), Some(kb)) = (self.int_k(rlf_v), self.int_k(inv_v)) {
            return ka == kb;
        }
        if let V::Inst(ri) = rlf_v
            && !in_hdr[ri as usize]
        {
            return rlf_v == inv_v;
        }
        let (V::Inst(ri), V::Inst(ii)) = (rlf_v, inv_v) else {
            return rlf_v == inv_v;
        };
        if in_hdr[ii as usize] {
            return false;
        }
        match (&self.insts[ri as usize].op, &self.insts[ii as usize].op) {
            (Op::Cast(ca, xa), Op::Cast(cb, xb)) => {
                ca == cb && self.strip_rlf_eq(in_hdr, *xa, *xb, depth + 1)
            }
            (Op::Extract(xa, ia), Op::Extract(xb, ib)) => {
                ia == ib && self.strip_rlf_eq(in_hdr, *xa, *xb, depth + 1)
            }
            (Op::Bin(oa, la, ra), Op::Bin(ob, lb, rb)) if oa == ob => {
                let direct = self.strip_rlf_eq(in_hdr, *la, *lb, depth + 1)
                    && self.strip_rlf_eq(in_hdr, *ra, *rb, depth + 1);
                if direct {
                    return true;
                }
                matches!(oa, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && self.strip_rlf_eq(in_hdr, *la, *rb, depth + 1)
                    && self.strip_rlf_eq(in_hdr, *ra, *lb, depth + 1)
            }
            (Op::Cmp(pa, la, ra), Op::Cmp(pb, lb, rb)) if pa == pb => {
                let direct = self.strip_rlf_eq(in_hdr, *la, *lb, depth + 1)
                    && self.strip_rlf_eq(in_hdr, *ra, *rb, depth + 1);
                if direct {
                    return true;
                }
                matches!(
                    *pa,
                    pred::EQ | pred::NE | pred::OEQ | pred::ONE | pred::UEQ | pred::UNE
                ) && self.strip_rlf_eq(in_hdr, *la, *rb, depth + 1)
                    && self.strip_rlf_eq(in_hdr, *ra, *lb, depth + 1)
            }
            (Op::Select(ca, ta, fa), Op::Select(cb, tb, fb)) => {
                self.strip_rlf_eq(in_hdr, *ca, *cb, depth + 1)
                    && self.strip_rlf_eq(in_hdr, *ta, *tb, depth + 1)
                    && self.strip_rlf_eq(in_hdr, *fa, *fb, depth + 1)
            }
            _ => false,
        }
    }

    fn flatten_bool_and(&self, v: V, out: &mut Vec<V>, depth: u8) {
        if depth < 16
            && let V::Inst(id) = v
            && let Op::Bin(Bin::And, a, b) = self.insts[id as usize].op
        {
            self.flatten_bool_and(a, out, depth + 1);
            self.flatten_bool_and(b, out, depth + 1);
            return;
        }
        out.push(v);
    }

    fn collect_negated_conjuncts(&self, v: V, out: &mut Vec<V>, depth: u8) -> bool {
        if depth > 16 {
            return false;
        }
        let V::Inst(id) = v else { return false };
        match self.insts[id as usize].op {
            Op::Bin(Bin::Xor, a, b) => {
                if self.int_k(b) == Some((1, 1)) {
                    self.flatten_bool_and(a, out, 0);
                    true
                } else if self.int_k(a) == Some((1, 1)) {
                    self.flatten_bool_and(b, out, 0);
                    true
                } else {
                    false
                }
            }
            Op::Select(cond, t, f) if self.int_k(f) == Some((1, 1)) => {
                self.flatten_bool_and(cond, out, 0);
                self.collect_negated_conjuncts(t, out, depth + 1)
            }
            Op::Select(cond, t, f) if self.int_k(t) == Some((1, 1)) => {
                let V::Inst(cid) = cond else { return false };
                let Op::Bin(Bin::Xor, a, b) = self.insts[cid as usize].op else {
                    return false;
                };
                if self.int_k(b) == Some((1, 1)) {
                    self.flatten_bool_and(a, out, 0);
                } else if self.int_k(a) == Some((1, 1)) {
                    self.flatten_bool_and(b, out, 0);
                } else {
                    return false;
                }
                self.collect_negated_conjuncts(f, out, depth + 1)
            }
            Op::Bin(Bin::Or, a, b) => {
                self.collect_negated_conjuncts(a, out, depth + 1)
                    && self.collect_negated_conjuncts(b, out, depth + 1)
            }
            _ => false,
        }
    }

    /// [`FOLD`]: collapses single-block `dx.op.waveReadLaneFirst` waterfall
    /// self-loops (including empty spinloops) whose match payload is loop-invariant
    /// and whose match condition compares `waveReadLaneFirst`-scalarized words
    /// against the lane's own pre-loop words over `>= 64` iterations.
    fn collapse_invariant_wave_waterfalls(&mut self) -> bool {
        let n_blocks = self.blocks.len();
        if n_blocks < 3 {
            return false;
        }
        let effects = self.effects();
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n_blocks];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &s in successors(blk.term).iter() {
                preds[s].push(b);
            }
        }
        let mut uses = vec![0u32; self.insts.len()];
        for blk in &self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize] += 1;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), _, _)) = blk.term {
                uses[c as usize] += 1;
            }
        }

        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut any = false;

        for hdr in 1..n_blocks {
            if preds[hdr].len() != 2 {
                continue;
            }
            let pre = if preds[hdr][0] == hdr && preds[hdr][1] != hdr {
                preds[hdr][1]
            } else if preds[hdr][1] == hdr && preds[hdr][0] != hdr {
                preds[hdr][0]
            } else {
                continue;
            };
            if !matches!(self.blocks[pre].term, Some(Term::Br(t)) if t == hdr) {
                continue;
            }
            let Some(Term::CondBr(cond_v, t_blk, f_blk)) = self.blocks[hdr].term else {
                continue;
            };
            let (cont_on_true, exit_b) = if t_blk == hdr && f_blk != hdr {
                (true, f_blk)
            } else if f_blk == hdr && t_blk != hdr {
                (false, t_blk)
            } else {
                continue;
            };
            if self.blocks[hdr].phis.is_empty() {
                continue;
            }

            let effects_ok = self.blocks[hdr].body.iter().all(|&id| {
                match self.class(&effects, id) {
                    Effect::Pure | Effect::Reads => true,
                    Effect::Lanes => self.wave_rlf_arg(V::Inst(id)).is_some(),
                    Effect::Writes => false,
                }
            });
            if !effects_ok {
                continue;
            }

            let mut in_hdr = vec![false; self.insts.len()];
            for &id in self.blocks[hdr].phis.iter().chain(&self.blocks[hdr].body) {
                in_hdr[id as usize] = true;
            }

            let two_arm = |phi_id: u32| -> Option<(V, V)> {
                let Op::Phi(inc) = &self.insts[phi_id as usize].op else {
                    return None;
                };
                if inc.len() != 2 {
                    return None;
                }
                if inc[0].1 == pre && inc[1].1 == hdr {
                    Some((inc[0].0, inc[1].0))
                } else if inc[1].1 == pre && inc[0].1 == hdr {
                    Some((inc[1].0, inc[0].0))
                } else {
                    None
                }
            };

            let mut counter: Option<(u32, u32, u32)> = None;
            let mut acc_phis: Vec<(u32, u32)> = Vec::new();
            let mut match_cond: Option<V> = None;
            let mut phis_ok = true;
            for &phi_id in &self.blocks[hdr].phis {
                let Some((pre_v, back_v)) = two_arm(phi_id) else {
                    phis_ok = false;
                    break;
                };
                if let Some((w, 0)) = self.int_k(pre_v)
                    && let V::Inst(next_id) = back_v
                    && in_hdr[next_id as usize]
                    && let Op::Bin(Bin::Add, a, b) = self.insts[next_id as usize].op
                    && ((a == V::Inst(phi_id) && self.int_k(b) == Some((w, 1)))
                        || (b == V::Inst(phi_id) && self.int_k(a) == Some((w, 1))))
                {
                    if counter.is_some() {
                        phis_ok = false;
                        break;
                    }
                    counter = Some((phi_id, w, next_id));
                    continue;
                }
                let V::Inst(upd_id) = back_v else {
                    phis_ok = false;
                    break;
                };
                let Op::Select(sel_c, _, sel_f) = self.insts[upd_id as usize].op else {
                    phis_ok = false;
                    break;
                };
                if !in_hdr[upd_id as usize] || sel_f != V::Inst(phi_id) {
                    phis_ok = false;
                    break;
                }
                match match_cond {
                    None => match_cond = Some(sel_c),
                    Some(prev_c) if prev_c == sel_c => {}
                    Some(_) => {
                        phis_ok = false;
                        break;
                    }
                }
                acc_phis.push((phi_id, upd_id));
            }
            if !phis_ok {
                continue;
            }
            let Some((i_phi, cnt_w, i_next)) = counter else {
                continue;
            };
            if acc_phis.is_empty() != match_cond.is_none() {
                continue;
            }

            let V::Inst(cond_id) = cond_v else {
                continue;
            };
            let is_bound = |v: V| -> bool {
                let V::Inst(id) = v else { return false };
                let Op::Cmp(p, x, y) = self.insts[id as usize].op else {
                    return false;
                };
                let next_v = V::Inst(i_next);
                if cont_on_true {
                    match (p, x == next_v, y == next_v) {
                        (pred::IULT, true, false) => {
                            self.int_k(y).is_some_and(|(w, k)| w == cnt_w && k >= 64)
                        }
                        (pred::IULE, true, false) => {
                            self.int_k(y).is_some_and(|(w, k)| w == cnt_w && k >= 63)
                        }
                        (pred::IUGT, false, true) => {
                            self.int_k(x).is_some_and(|(w, k)| w == cnt_w && k >= 64)
                        }
                        (pred::IUGE, false, true) => {
                            self.int_k(x).is_some_and(|(w, k)| w == cnt_w && k >= 63)
                        }
                        _ => false,
                    }
                } else {
                    match (p, x == next_v, y == next_v) {
                        (pred::IUGE, true, false) => {
                            self.int_k(y).is_some_and(|(w, k)| w == cnt_w && k >= 64)
                        }
                        (pred::IUGT, true, false) => {
                            self.int_k(y).is_some_and(|(w, k)| w == cnt_w && k >= 63)
                        }
                        (pred::IULE, false, true) => {
                            self.int_k(x).is_some_and(|(w, k)| w == cnt_w && k >= 64)
                        }
                        (pred::IULT, false, true) => {
                            self.int_k(x).is_some_and(|(w, k)| w == cnt_w && k >= 63)
                        }
                        _ => false,
                    }
                }
            };
            let mut conjs = Vec::new();
            let mut branch_ok = false;
            match self.insts[cond_id as usize].op {
                Op::Bin(Bin::And, ca, cb) if cont_on_true => {
                    let no_match = if is_bound(cb) {
                        Some(ca)
                    } else if is_bound(ca) {
                        Some(cb)
                    } else {
                        None
                    };
                    if let (Some(no_match), Some(mc)) = (no_match, match_cond) {
                        self.flatten_bool_and(mc, &mut conjs, 0);
                        let mut neg_conjs = Vec::new();
                        if self.collect_negated_conjuncts(no_match, &mut neg_conjs, 0)
                            && conjs.len() == neg_conjs.len()
                            && conjs.iter().all(|c| neg_conjs.contains(c))
                            && neg_conjs.iter().all(|c| conjs.contains(c))
                        {
                            branch_ok = true;
                        }
                    }
                }
                Op::Bin(Bin::Or, ca, cb) if !cont_on_true => {
                    let pos_match = if is_bound(cb) {
                        Some(ca)
                    } else if is_bound(ca) {
                        Some(cb)
                    } else {
                        None
                    };
                    if let Some(pm) = pos_match {
                        self.flatten_bool_and(pm, &mut conjs, 0);
                        if let Some(mc) = match_cond {
                            let mut mc_conjs = Vec::new();
                            self.flatten_bool_and(mc, &mut mc_conjs, 0);
                            branch_ok = conjs.len() == mc_conjs.len()
                                && conjs.iter().all(|c| mc_conjs.contains(c))
                                && mc_conjs.iter().all(|c| conjs.contains(c));
                        } else {
                            branch_ok = !conjs.is_empty();
                        }
                    }
                }
                _ => {}
            }
            if !branch_ok {
                continue;
            }

            let conjuncts_ok = conjs.iter().all(|&c| {
                let V::Inst(cid) = c else { return false };
                let Op::Cmp(pred::EQ, lhs, rhs) = self.insts[cid as usize].op else {
                    return false;
                };
                let inv_lhs = !matches!(lhs, V::Inst(i) if in_hdr[i as usize]);
                let inv_rhs = !matches!(rhs, V::Inst(i) if in_hdr[i as usize]);
                (inv_rhs && self.strip_rlf_eq(&in_hdr, lhs, rhs, 0))
                    || (inv_lhs && self.strip_rlf_eq(&in_hdr, rhs, lhs, 0))
            });
            if !conjuncts_ok {
                continue;
            }

            if uses[i_phi as usize] != 1
                || acc_phis.iter().any(|&(acc, _)| uses[acc as usize] != 1)
            {
                continue;
            }

            let mut is_upd = vec![false; self.insts.len()];
            let mut roots = Vec::new();
            for &(_, upd_id) in &acc_phis {
                is_upd[upd_id as usize] = true;
                let Op::Select(_, val_m, _) = self.insts[upd_id as usize].op else {
                    unreachable!();
                };
                roots.push(val_m);
            }
            let mut ext_uses = vec![0u32; self.insts.len()];
            for &id in self.blocks[hdr].phis.iter().chain(&self.blocks[hdr].body) {
                ext_uses[id as usize] = uses[id as usize];
            }
            for &id in self.blocks[hdr].phis.iter().chain(&self.blocks[hdr].body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v
                        && in_hdr[u as usize]
                    {
                        ext_uses[u as usize] -= 1;
                    }
                });
            }
            if let Term::CondBr(V::Inst(c), _, _) = self.blocks[hdr].term.unwrap()
                && in_hdr[c as usize]
            {
                ext_uses[c as usize] -= 1;
            }
            if ext_uses[i_phi as usize] != 0
                || ext_uses[i_next as usize] != 0
                || acc_phis.iter().any(|&(acc, _)| ext_uses[acc as usize] != 0)
            {
                continue;
            }
            for &id in &self.blocks[hdr].body {
                if !is_upd[id as usize] && ext_uses[id as usize] > 0 {
                    roots.push(V::Inst(id));
                }
            }

            let mut hoist_mark = vec![false; self.insts.len()];
            let mut stack = roots;
            let mut payload_ok = true;
            while let Some(v) = stack.pop() {
                let V::Inst(id) = v else { continue };
                if !in_hdr[id as usize] || hoist_mark[id as usize] {
                    continue;
                }
                if matches!(self.insts[id as usize].op, Op::Phi(..))
                    || is_upd[id as usize]
                    || matches!(self.class(&effects, id), Effect::Lanes | Effect::Writes)
                {
                    payload_ok = false;
                    break;
                }
                hoist_mark[id as usize] = true;
                for_each_operand(&self.insts[id as usize].op, |op| stack.push(op));
            }
            if !payload_ok {
                continue;
            }

            let hoisted: Vec<u32> = self.blocks[hdr]
                .body
                .iter()
                .copied()
                .filter(|&id| hoist_mark[id as usize])
                .collect();
            self.blocks[pre].body.extend(hoisted);
            for &(_, upd_id) in &acc_phis {
                let Op::Select(_, val_m, _) = self.insts[upd_id as usize].op else {
                    unreachable!();
                };
                repl[upd_id as usize] = Some(val_m);
            }

            self.blocks[pre].term = Some(Term::Br(exit_b));
            for &phi_id in &self.blocks[exit_b].phis {
                if let Op::Phi(inc) = &mut self.insts[phi_id as usize].op {
                    for (_, b) in inc.iter_mut() {
                        if *b == hdr {
                            *b = pre;
                        }
                    }
                }
            }
            self.blocks[hdr].phis.clear();
            self.blocks[hdr].body.clear();
            self.blocks[hdr].term = Some(Term::Ret);
            preds[hdr].clear();
            preds[exit_b].retain(|&p| p != hdr);
            preds[exit_b].push(pre);
            any = true;
        }

        if !any {
            return false;
        }
        for inst in &mut self.insts {
            map_operands(&mut inst.op, |v| resolve(&repl, v));
        }
        for blk in &mut self.blocks {
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        true
    }

    /// See [`Usage`]: over the blocks reached from the entry.
    pub fn usage(&self) -> Usage {
        let mut u = Usage::default();
        let reached = self.reached();
        let wide = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Int(64);
        let low16 = |ty: Ty| matches!(self.types[ty.0 as usize], TypeDef::Half | TypeDef::Int(16));
        // The first field of a handle's annotation: its kind, with the UAV
        // bit; the second: the component type and count.
        let annotation = |h: V| -> Option<(i64, i64)> {
            let V::Inst(a) = h else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            if self.funcs[*f as usize].name != "dx.op.annotateHandle" {
                return None;
            }
            let V::Const(props) = *args.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            match (
                &self.consts[fields[0] as usize].1,
                &self.consts[fields[1] as usize].1,
            ) {
                (Const::Int(kind), Const::Int(components)) => Some((*kind, *components)),
                _ => None,
            }
        };
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[i as usize];
                u.int64 |= wide(inst.ty);
                u.low_precision |= low16(inst.ty);
                for_each_operand(&inst.op, |v| {
                    let t = self.type_of(v);
                    u.int64 |= wide(t);
                    u.low_precision |= low16(t);
                });
                let Op::Call(f, args) = &inst.op else {
                    continue;
                };
                let name = self.funcs[*f as usize].name.as_str();
                let name = name.strip_prefix("dx.op.").unwrap_or(name);
                if name.starts_with("wave") || name.starts_with("quad") {
                    u.wave_ops = true;
                } else if name == "createHandleFromHeap" {
                    match args.get(2).and_then(|&s| self.int_k(s)) {
                        Some((_, 0)) => u.heap_views = true,
                        _ => u.heap_samplers = true,
                    }
                } else if name == "annotateHandle" {
                    u.rovs |= annotation(V::Inst(i)).is_some_and(|(kind, _)| kind & 0x2000 != 0);
                } else if name.starts_with("atomic") && name.ends_with(".i64") {
                    u.atomic64 = true;
                } else if name == "allocateRayQuery" || name.starts_with("rayQuery_") {
                    u.raytracing_tier_1_1 = true;
                } else if name.starts_with("textureLoad") || name.starts_with("bufferLoad") {
                    u.typed_uav_loads |= args.get(1).and_then(|&h| annotation(h)).is_none_or(
                        |(kind, components)| kind & 0x1000 != 0 && components >> 8 & 0xff > 1,
                    );
                }
            }
        }
        u
    }

    /// A constant table no remaining load reads leaves the module (the
    /// validator refuses an internal declaration nothing uses). Shared
    /// memory stays declared whether it is read or not.
    fn drop_unused_tables(&mut self) {
        let mut used: Vec<bool> = self.globals.iter().map(|g| g.init.is_none()).collect();
        if used.iter().all(|&u| u) {
            return;
        }
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Global(g) = v {
                        used[g as usize] = true;
                    }
                });
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Global(g)) = md {
                used[*g as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.globals.retain(|_| {
            old += 1;
            used[old - 1]
        });
        let renumber = |v: V| match v {
            V::Global(g) if used[g as usize] => V::Global(new[g as usize]),
            v => v,
        };
        for inst in &mut self.insts {
            map_operands(&mut inst.op, renumber);
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, v) = md {
                *v = renumber(*v);
            }
        }
    }

    /// Declarations no remaining call names leave the module (the validator
    /// refuses an external function nothing uses); the others keep their
    /// order, so `main` stays function 0.
    fn drop_unused_functions(&mut self) {
        let mut used: Vec<bool> = self.funcs.iter().map(|f| f.body).collect();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Call(f, _) = self.insts[i as usize].op {
                    used[f as usize] = true;
                }
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                used[*f as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.funcs.retain(|_| {
            old += 1;
            used[old - 1]
        });
        self.func_ids = self
            .funcs
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.clone(), i as u32))
            .collect();
        // Instructions that left their block keep a stale number: nothing
        // reads them again.
        for inst in &mut self.insts {
            if let Op::Call(f, _) = &mut inst.op
                && used[*f as usize]
            {
                *f = new[*f as usize];
            }
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                *f = new[*f as usize];
            }
        }
    }
}

thread_local! {
    /// Legacy products whose tests the clean-up dropped, on this thread (tests).
    pub static LEGACY_DROPPED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Whether `dx.op` `code` reads memory or constants (its result's fields are
/// data, [`Module::finite_data`]).
fn reads_data(code: u64) -> bool {
    matches!(code, 59 | 60..=66 | 68 | 73 | 74 | 116 | 139)
}

#[cfg(test)]
#[path = "opt_tests.rs"]
mod tests;
