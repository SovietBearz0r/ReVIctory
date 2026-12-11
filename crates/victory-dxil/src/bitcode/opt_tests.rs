use super::*;

/// `main` with one block and a function of each kind of effect.
struct Kit {
    m: Module,
    b: usize,
    pure: V,
    reads: V,
    writes: V,
}

fn kit() -> Kit {
    let mut m = Module::default();
    let i32t = m.int(32);
    let void = m.void();
    let fty = m.func_ty(i32t, vec![i32t, i32t]);
    m.ptr(fty);
    let pure = m.function("dx.op.binary.i32", fty, Some(Attr::ReadNone), false);
    let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
    let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
    let main_ty = m.func_ty(void, vec![]);
    m.ptr(main_ty);
    m.function("main", main_ty, None, true);
    let b = m.new_block();
    Kit {
        m,
        b,
        pure,
        reads,
        writes,
    }
}

fn body(m: &Module, b: usize) -> usize {
    m.blocks[b].body.len()
}

#[test]
fn unread_results_without_effect_are_dropped() {
    let Kit {
        mut m,
        b,
        pure,
        reads,
        writes,
    } = kit();
    let (one, two) = (m.i32(1), m.i32(2));
    let used = m.call(b, reads, vec![one, two]);
    let dead = m.call(b, reads, vec![two, one]);
    let chain = m.bin(b, Bin::Add, dead, one);
    let _unread = m.call(b, pure, vec![chain, two]);
    // A store's result is unread and stays, with what it reads.
    let kept = m.bin(b, Bin::Add, used, two);
    m.call(b, writes, vec![kept, one]);
    m.terminate(b, Term::Ret);
    m.optimise(DEAD);
    assert_eq!(body(&m, b), 3, "the load, the add and the store");
    m.write();
}

#[test]
fn branch_conditions_and_phi_cycles() {
    let Kit {
        mut m,
        b,
        reads,
        writes,
        ..
    } = kit();
    let i32t = m.int(32);
    let (zero, one) = (m.i32(0), m.i32(1));
    let (head, exit) = (m.new_block(), m.new_block());
    m.terminate(b, Term::Br(head));
    // A counter that decides the branch, and a register that only
    // feeds itself round the loop.
    let count = m.phi(head, i32t);
    let idle = m.phi(head, i32t);
    let next = m.bin(head, Bin::Add, count, one);
    let idle_next = m.call(head, reads, vec![idle, one]);
    let more = m.cmp(head, pred::IULT, next, one);
    m.terminate(head, Term::CondBr(more, head, exit));
    m.set_phi(count, vec![(zero, b), (next, head)]);
    m.set_phi(idle, vec![(zero, b), (idle_next, head)]);
    m.call(exit, writes, vec![zero, one]);
    m.terminate(exit, Term::Ret);
    m.optimise(DEAD);
    assert_eq!(m.blocks[head].phis.len(), 1, "the counter");
    assert_eq!(body(&m, head), 2, "the step and the test");
    assert_eq!(body(&m, exit), 1);
    m.write();
}

#[test]
fn wave_operations_have_no_effect_of_their_own() {
    let mut k = kit();
    let i32t = k.m.int(32);
    let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
    let first = k.m.function(
        "dx.op.waveReadLaneFirst.i32",
        fty,
        Some(Attr::NoUnwind),
        false,
    );
    let barrier =
        k.m.function("dx.op.barrier", fty, Some(Attr::NoDuplicate), false);
    let one = k.m.i32(1);
    k.m.call(k.b, first, vec![one, one]);
    k.m.call(k.b, barrier, vec![one, one]);
    k.m.terminate(k.b, Term::Ret);
    k.m.optimise(DEAD);
    assert_eq!(body(&k.m, k.b), 1, "the barrier");
    // The declarations nothing calls any more are gone, and the call
    // that stayed names its function by the new number.
    let names: Vec<&str> = k.m.funcs.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(names, ["main", "dx.op.barrier"]);
    let Op::Call(f, _) = k.m.insts[k.m.blocks[k.b].body[0] as usize].op else {
        panic!("a call");
    };
    assert_eq!(k.m.funcs[f as usize].name, "dx.op.barrier");
    k.m.write();
}

/// The operands of each store left in block `b`.
fn stores(m: &Module, b: usize) -> Vec<Vec<V>> {
    m.blocks[b]
        .body
        .iter()
        .filter_map(|&i| match &m.insts[i as usize].op {
            Op::Call(g, args) if m.funcs[*g as usize].name.contains("Store") => {
                Some(args.clone())
            }
            _ => None,
        })
        .collect()
}

#[test]
fn constants_and_identities_fold() {
    let Kit {
        mut m,
        b,
        reads,
        writes,
        ..
    } = kit();
    let (i32t, f32t) = (m.int(32), m.float());
    let (zero, one, all) = (m.i32(0), m.i32(1), m.i32(u32::MAX));
    let x = m.call(b, reads, vec![one, one]);
    // x + 0, -1 & x, x >> 0, x * 1, x | x: all x.
    let a = m.bin(b, Bin::Add, x, zero);
    let a = m.bin(b, Bin::And, all, a);
    let a = m.bin(b, Bin::LShr, a, zero);
    let a = m.bin(b, Bin::Mul, a, one);
    let a = m.bin(b, Bin::Or, a, a);
    // There and back.
    let f = m.cast(b, Cast::Bitcast, a, f32t);
    let a = m.cast(b, Cast::Bitcast, f, i32t);
    // Constants: (262168 >> 16) & 127 = 4, 7 & 31 = 7, -8 >>s 1 = -4.
    let k = m.i32(262168);
    let sixteen = m.i32(16);
    let k = m.bin(b, Bin::LShr, k, sixteen);
    let k127 = m.i32(127);
    let k = m.bin(b, Bin::And, k, k127);
    let minus8 = m.i32(-8i32 as u32);
    let s = m.bin(b, Bin::AShr, minus8, one);
    // A shift by the width is left alone.
    let k32 = m.i32(32);
    let wide = m.bin(b, Bin::Shl, one, k32);
    // A select between a value and itself, and on a constant.
    let c = m.cmp(b, pred::IULT, zero, one);
    let sel = m.select(b, c, a, wide);
    let same = m.select(b, c, sel, sel);
    m.call(b, writes, vec![same, k]);
    m.call(b, writes, vec![s, wide]);
    m.terminate(b, Term::Ret);
    m.optimise(FOLD | DEAD);
    assert_eq!(body(&m, b), 4, "the read, the wide shift and two stores");
    let four = m.i32(4);
    let minus4 = m.i32(-4i32 as u32);
    let stores = stores(&m, b);
    assert_eq!(stores, [vec![x, four], vec![minus4, wide]]);
    m.write();
}

#[test]
fn float_arithmetic_is_not_folded() {
    let Kit {
        mut m, b, writes, ..
    } = kit();
    let f32t = m.float();
    let fty = m.func_ty(f32t, vec![f32t, f32t]);
    let input = m.function("dx.op.loadInput.f32", fty, Some(Attr::ReadNone), false);
    let (zero, one, two) = (m.f32(0), m.f32(1.0f32.to_bits()), m.f32(2.0f32.to_bits()));
    let x = m.call(b, input, vec![zero, zero]);
    let y = m.call(b, input, vec![one, one]);
    let a = m.bin(b, Bin::Add, x, zero);
    let p = m.bin(b, Bin::Mul, a, one);
    // The same sum the other way round is another instruction.
    let xy = m.bin(b, Bin::Add, x, y);
    let yx = m.bin(b, Bin::Add, y, x);
    // Constants compare here: 1 < 2, and nothing equals a NaN.
    let nan = m.f32(f32::NAN.to_bits());
    let lt = m.cmp(b, pred::OLT, one, two);
    let eq = m.cmp(b, pred::OEQ, nan, nan);
    let une = m.cmp(b, pred::UNE, nan, one);
    let sel = m.select(b, lt, xy, yx);
    let sel = m.select(b, eq, p, sel);
    let sel = m.select(b, une, sel, p);
    m.call(b, writes, vec![sel, p]);
    m.terminate(b, Term::Ret);
    m.optimise(ALL);
    // Two inputs, x + 0.0, * 1.0, x + y and the store: y + x and the
    // selects are gone.
    assert_eq!(body(&m, b), 6);
    assert_eq!(stores(&m, b), [[xy, p]]);
    m.write();
}

/// entry: `c = x < y`, branch to `then` or `other`, which join.
struct Diamond {
    k: Kit,
    x: V,
    y: V,
    c: V,
    then: usize,
    other: usize,
    join: usize,
}

fn diamond() -> Diamond {
    let mut k = kit();
    let (one, two) = (k.m.i32(1), k.m.i32(2));
    let x = k.m.call(k.b, k.reads, vec![one, one]);
    let y = k.m.call(k.b, k.reads, vec![two, two]);
    let c = k.m.cmp(k.b, pred::IULT, x, y);
    let (then, other, join) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
    k.m.terminate(k.b, Term::CondBr(c, then, other));
    k.m.terminate(then, Term::Br(join));
    k.m.terminate(other, Term::Br(join));
    k.m.terminate(join, Term::Ret);
    Diamond {
        k,
        x,
        y,
        c,
        then,
        other,
        join,
    }
}

#[test]
fn a_value_is_reused_below_its_block_and_not_beside_it() {
    let Diamond {
        k:
            Kit {
                mut m,
                b,
                pure,
                writes,
                ..
            },
        x,
        y,
        then,
        other,
        join,
        ..
    } = diamond();
    // The entry's value again in a branch; a branch's value again in
    // the other branch and in the join (neither is on every path).
    let top = m.call(b, pure, vec![x, y]);
    m.call(b, writes, vec![top, top]);
    let again = m.call(then, pure, vec![x, y]);
    let side = m.bin(then, Bin::Add, y, x);
    m.call(then, writes, vec![again, side]);
    let beside = m.bin(other, Bin::Add, x, y);
    m.call(other, writes, vec![beside, beside]);
    let after = m.bin(join, Bin::Add, x, y);
    m.call(join, writes, vec![after, after]);
    m.optimise(REUSE);
    assert_eq!(stores(&m, then), [[top, side]]);
    assert_eq!(body(&m, then), 2);
    assert_eq!(body(&m, other), 2);
    assert_eq!(body(&m, join), 2);
    m.write();
}

#[test]
fn a_size_query_is_not_reused() {
    let Diamond {
        k: Kit { mut m, b, writes, .. },
        x,
        y,
        then,
        ..
    } = diamond();
    let i32t = m.int(32);
    let fty = m.func_ty(i32t, vec![i32t, i32t]);
    m.ptr(fty);
    let dims = m.function("dx.op.getDimensions", fty, Some(Attr::ReadOnly), false);
    let top = m.call(b, dims, vec![x, y]);
    m.call(b, writes, vec![top, top]);
    let again = m.call(then, dims, vec![x, y]);
    m.call(then, writes, vec![again, again]);
    m.optimise(REUSE);
    assert_eq!(stores(&m, then), [[again, again]]);
    assert_eq!(body(&m, then), 2);
    m.write();
}

#[test]
fn a_branch_taken_says_what_its_condition_is() {
    let Diamond {
        k:
            Kit {
                mut m,
                b,
                reads,
                writes,
                ..
            },
        x,
        y,
        c,
        then,
        other,
        join,
    } = diamond();
    let three = m.i32(3);
    let d = m.call(b, reads, vec![three, three]);
    let d = m.cmp(b, pred::NE, d, three);
    let both = m.bin(b, Bin::And, c, d);
    // Behind the branch: the condition again (a guard), its opposite
    // comparison, and a guarded write.
    let guard = m.bin(then, Bin::And, c, d);
    let old = m.select(then, guard, x, y);
    let not = m.cmp(then, pred::IUGE, x, y);
    let new = m.select(then, not, y, old);
    m.call(then, writes, vec![new, new]);
    let kept = m.select(other, c, x, y);
    m.call(other, writes, vec![kept, kept]);
    // After the join nothing is known.
    let open = m.select(join, c, x, y);
    m.call(join, writes, vec![open, open]);
    m.optimise(FOLD | FACTS);
    // then: select(d, x, y) and the store; other: y is stored.
    assert_eq!(body(&m, then), 2);
    let V::Inst(sel) = stores(&m, then)[0][0] else {
        panic!()
    };
    assert!(matches!(m.insts[sel as usize].op, Op::Select(g, a, z) if (g, a, z) == (d, x, y)));
    assert_eq!(stores(&m, other), [[y, y]]);
    assert_eq!(body(&m, join), 2);
    let _ = both;
    m.write();

    // Both terms of an `and` that held hold behind it.
    let Diamond {
        k:
            Kit {
                mut m,
                b,
                reads,
                writes,
                ..
            },
        x,
        y,
        c,
        ..
    } = diamond();
    let three = m.i32(3);
    let d = m.call(b, reads, vec![three, three]);
    let d = m.cmp(b, pred::NE, d, three);
    let both = m.bin(b, Bin::And, c, d);
    let (inner, out) = (m.new_block(), m.new_block());
    m.terminate(b, Term::CondBr(both, inner, out));
    let a = m.select(inner, c, x, y);
    let z = m.select(inner, d, a, y);
    m.call(inner, writes, vec![z, z]);
    m.terminate(inner, Term::Br(out));
    // Where the `and` did not hold either term may.
    let w = m.select(out, d, x, y);
    m.call(out, writes, vec![w, w]);
    m.terminate(out, Term::Ret);
    m.optimise(FOLD | FACTS);
    assert_eq!(stores(&m, inner), [[x, x]]);
    assert_eq!(body(&m, out), 2);
    m.write();
}

#[test]
fn a_branch_on_a_constant_goes_one_way() {
    let Diamond {
        k: Kit {
            mut m, b, writes, ..
        },
        x,
        y,
        c,
        then,
        other,
        join,
    } = diamond();
    let i32t = m.int(32);
    // Behind the branch the same test again: its other side is never
    // run, and the join behind it has one value.
    let (deep, never, meet) = (m.new_block(), m.new_block(), m.new_block());
    m.terminate(then, Term::CondBr(c, deep, never));
    m.terminate(deep, Term::Br(meet));
    m.call(never, writes, vec![y, y]);
    m.terminate(never, Term::Br(meet));
    let p = m.phi(meet, i32t);
    m.set_phi(p, vec![(x, deep), (y, never)]);
    m.call(meet, writes, vec![p, p]);
    m.terminate(meet, Term::Br(join));
    let q = m.phi(join, i32t);
    m.set_phi(q, vec![(p, meet), (y, other)]);
    m.call(join, writes, vec![q, q]);
    m.optimise(ALL);
    // `simplify_cfg` bypasses empty `then` and `deep` trampolines into
    // single-predecessor `meet` so `entry` branches straight to `meet`, while
    // `other` (critical edge into 2-pred `join`) is preserved.
    assert!(matches!(m.blocks[b].term, Some(Term::CondBr(_, t, f)) if t == meet && f == other));
    assert_eq!(stores(&m, meet), [[x, x]]);
    assert!(m.blocks[meet].phis.is_empty());
    assert_eq!(body(&m, never), 0, "emptied: nothing reaches it");
    let Op::Phi(incoming) = &m.insts[m.blocks[join].phis[0] as usize].op else {
        panic!()
    };
    assert_eq!(incoming, &vec![(x, meet), (y, other)]);
    m.write();
}

#[test]
fn a_read_is_reused_within_its_block_until_a_store() {
    let Diamond {
        k:
            Kit {
                mut m,
                b,
                reads,
                writes,
                ..
            },
        x,
        y,
        then,
        ..
    } = diamond();
    let i32t = m.int(32);
    // The entry reads (1, 1) for x: again in the entry it is x; in the
    // next block it is read again.
    let one = m.i32(1);
    let again = m.call(b, reads, vec![one, one]);
    m.call(b, writes, vec![again, y]);
    let after = m.call(b, reads, vec![one, one]);
    let twice = m.call(b, reads, vec![one, one]);
    let sum = m.bin(b, Bin::Add, after, twice);
    m.call(b, writes, vec![sum, sum]);
    let below = m.call(then, reads, vec![one, one]);
    m.call(then, writes, vec![below, below]);
    // A constant buffer cannot change: one load for the function.
    let cfty = m.func_ty(i32t, vec![i32t, i32t]);
    let cb = m.function(
        "dx.op.cbufferLoadLegacy.i32",
        cfty,
        Some(Attr::ReadOnly),
        false,
    );
    let top = m.call(b, cb, vec![one, one]);
    m.call(b, writes, vec![top, top]);
    let under = m.call(then, cb, vec![one, one]);
    m.call(then, writes, vec![under, under]);
    m.optimise(REUSE | LOADS);
    let stores = stores(&m, b);
    assert_eq!(stores[0], [x, y], "the second read is the first");
    let V::Inst(sum) = stores[1][0] else { panic!() };
    assert!(
        matches!(m.insts[sum as usize].op, Op::Bin(Bin::Add, a, z) if a == after && z == after),
        "read again after the store, once"
    );
    assert_eq!(stores[2], [top, top]);
    assert_eq!(
        super::tests::stores(&m, then),
        [vec![below, below], vec![top, top]]
    );
    m.write();
}

#[test]
fn raw_srv_reuse_requires_dominance_and_an_unbroken_memory_region() {
    for (uav, write, back_edge, different_offset, same) in [
        (false, false, false, false, true),
        (false, true, false, false, false),
        (false, false, true, false, false),
        (true, false, false, false, false),
        (false, false, false, true, false),
    ] {
        let Diamond {
            k: Kit { mut m, b, writes, .. },
            then,
            other,
            join,
            x,
            y,
            c,
        } = diamond();
        let i32t = m.int(32);
        let props = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ty = m.func_ty(i32t, vec![i32t, i32t, props]);
        let annotate = m.function("dx.op.annotateHandle", ty, Some(Attr::ReadNone), false);
        let ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let load = m.function("dx.op.rawBufferLoad.i32", ty, Some(Attr::ReadOnly), false);
        let (op, zero) = (m.i32(216), m.i32(0));
        let kind = m.i32(if uav { 0x100b } else { 11 });
        let desc = m.aggregate(props, &[kind, zero]);
        let h = m.call(b, annotate, vec![op, x, desc]);
        let op = m.i32(139);
        let first = m.call(b, load, vec![op, h, x]);
        if write {
            m.call(other, writes, vec![x, y]);
        }
        if back_edge {
            let tail = m.new_block();
            m.terminate(join, Term::CondBr(c, then, tail));
            m.terminate(tail, Term::Ret);
            // The next iteration observes this store before reaching join.
            m.call(then, writes, vec![y, x]);
        }
        let second = m.call(join, load, vec![op, h, if different_offset { y } else { x }]);
        m.call(join, writes, vec![first, second]);
        m.optimise(DOM_LOADS);
        assert_eq!(stores(&m, join), [vec![first, if same { first } else { second }]]);
    }
}

/// The page directory a title-memory access is lowered through
/// (`victory-shader`'s `Lower::memory_lookup`) is the host's copy on the
/// card: a store a shader makes cannot change an entry, so the lowering marks
/// its read pure (`Module::mark_pure`) and one lookup serves the next across
/// a store on a branch (the fault note of a page without a copy is such a
/// store). PR #166 of `lobomfz/VIctory-xmem`, via the closed
/// `xmem-windows-ports` branch.
#[test]
fn a_read_marked_pure_is_reused_past_a_store_on_a_branch() {
    for marked in [true, false] {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    reads,
                    writes,
                    ..
                },
            other,
            join,
            x,
            y,
            ..
        } = diamond();
        let first = m.call(b, reads, vec![x, y]);
        m.call(other, writes, vec![x, y]);
        let second = m.call(join, reads, vec![x, y]);
        let elsewhere = m.call(join, reads, vec![y, x]);
        if marked {
            for v in [first, second, elsewhere] {
                m.mark_pure(v);
            }
        }
        m.call(join, writes, vec![first, second]);
        m.call(join, writes, vec![first, elsewhere]);
        m.optimise(REUSE | LOADS);
        assert_eq!(
            stores(&m, join),
            [
                vec![first, if marked { first } else { second }],
                vec![first, elsewhere]
            ]
        );
        m.write();
    }
}

#[test]
fn a_join_of_one_value_and_two_equal_joins() {
    let Diamond {
        k: Kit { mut m, writes, .. },
        x,
        y,
        then,
        other,
        join,
        ..
    } = diamond();
    let i32t = m.int(32);
    let one = m.phi(join, i32t);
    m.set_phi(one, vec![(x, then), (x, other)]);
    let p = m.phi(join, i32t);
    m.set_phi(p, vec![(x, then), (y, other)]);
    let q = m.phi(join, i32t);
    m.set_phi(q, vec![(y, other), (x, then)]);
    m.call(join, writes, vec![one, p]);
    let sum = m.bin(join, Bin::Add, p, q);
    m.call(join, writes, vec![sum, q]);
    m.optimise(FOLD | REUSE);
    assert_eq!(
        m.blocks[join].phis,
        [match p {
            V::Inst(i) => i,
            _ => unreachable!(),
        }]
    );
    let stores = stores(&m, join);
    assert_eq!(stores[0], [x, p]);
    assert_eq!(stores[1][1], p);
    m.write();
}

// ---- the passes against an interpreter, on random programs ----

/// Runs `m` on `inputs`: the stores it makes, in order (and how it
/// ended). Reads a value before its definition ran: a panic.
fn run(m: &Module, inputs: &[u32]) -> Vec<(String, Vec<u64>)> {
    let mut vals: Vec<Option<u64>> = vec![None; m.insts.len()];
    let mut memory = [0u64; 16];
    let mut trace = Vec::new();
    let eval = |vals: &[Option<u64>], v: V| -> u64 {
        match v {
            V::Inst(i) => vals[i as usize].expect("a value defined before its use"),
            V::Const(c) => {
                match (&m.consts[c as usize].1, m.int_bits(m.consts[c as usize].0)) {
                    (Const::Int(x), Some(bits)) => *x as u64 & mask(bits),
                    (Const::Float(bits), _) => u64::from(*bits),
                    _ => 0,
                }
            }
            _ => panic!("a global or function as a value"),
        }
    };
    let (mut b, mut from) = (0usize, usize::MAX);
    for _ in 0..4000 {
        let blk = &m.blocks[b];
        // Joins take their values together, before any is assigned.
        let joined: Vec<(u32, u64)> = blk
            .phis
            .iter()
            .map(|&p| {
                let Op::Phi(incoming) = &m.insts[p as usize].op else {
                    panic!("a join")
                };
                let v = incoming
                    .iter()
                    .find(|x| x.1 == from)
                    .expect("a value for the edge taken");
                (p, eval(&vals, v.0))
            })
            .collect();
        for (p, x) in joined {
            vals[p as usize] = Some(x);
        }
        for &i in &blk.body {
            let inst = &m.insts[i as usize];
            let bits = m.int_bits(inst.ty);
            let float = |x: u64| f32::from_bits(x as u32);
            let r = match &inst.op {
                Op::Bin(op, x, y) => {
                    let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                    match bits {
                        Some(bits) => {
                            let r = match op {
                                Bin::Add => x.wrapping_add(y),
                                Bin::Sub => x.wrapping_sub(y),
                                Bin::Mul => x.wrapping_mul(y),
                                Bin::And => x & y,
                                Bin::Or => x | y,
                                Bin::Xor => x ^ y,
                                Bin::Shl => x << y,
                                Bin::LShr => x >> y,
                                Bin::AShr => (signed(bits, x) >> y) as u64,
                                _ => panic!("no divisions here"),
                            };
                            r & mask(bits)
                        }
                        None => {
                            let (x, y) = (float(x), float(y));
                            let r = match op {
                                Bin::Add => x + y,
                                Bin::Sub => x - y,
                                _ => x * y,
                            };
                            u64::from(r.to_bits())
                        }
                    }
                }
                Op::Cmp(p, x, y) => {
                    let wide = m.int_bits(m.type_of(*x));
                    let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                    let holds = match wide {
                        Some(bits) => {
                            let (sx, sy) = (signed(bits, x), signed(bits, y));
                            match *p {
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
                        }
                        None => {
                            let (x, y) = (float(x), float(y));
                            if x.is_nan() || y.is_nan() {
                                p & 8 != 0
                            } else {
                                (p & 1 != 0 && x == y)
                                    || (p & 2 != 0 && x > y)
                                    || (p & 4 != 0 && x < y)
                            }
                        }
                    };
                    u64::from(holds)
                }
                Op::Select(c, t, f) => {
                    if eval(&vals, *c) != 0 {
                        eval(&vals, *t)
                    } else {
                        eval(&vals, *f)
                    }
                }
                Op::Cast(op, x) => {
                    let from_bits = m.int_bits(m.type_of(*x));
                    let x = eval(&vals, *x);
                    match (op, from_bits, bits) {
                        (Cast::Bitcast, _, _) => x,
                        (Cast::ZExt, _, _) => x,
                        (Cast::SExt, Some(f), Some(t)) => signed(f, x) as u64 & mask(t),
                        (Cast::Trunc, _, Some(t)) => x & mask(t),
                        _ => panic!("a cast the generator does not make"),
                    }
                }
                Op::Call(f, args) => {
                    let a: Vec<u64> = args.iter().map(|&v| eval(&vals, v)).collect();
                    let name = m.funcs[*f as usize].name.as_str();
                    match name {
                        "dx.op.loadInput.i32" => {
                            u64::from(inputs[(a[0] ^ a[1]) as usize % inputs.len()])
                        }
                        "dx.op.binary.i32" => a[0].min(a[1]),
                        "dx.op.cbufferLoadLegacy.i32" => u64::from(
                            inputs[a[0] as usize % inputs.len()].rotate_left(a[1] as u32 & 31),
                        ),
                        "dx.op.bufferLoad.i32" => memory[(a[0] ^ a[1]) as usize % 16],
                        "dx.op.waveReadLaneFirst.i32" => a[0] ^ a[1],
                        _ => {
                            memory[a[0] as usize % 16] = a[1];
                            trace.push((name.to_owned(), a));
                            0
                        }
                    }
                }
                _ => panic!("an instruction the generator does not make"),
            };
            vals[i as usize] = Some(r);
        }
        from = b;
        b = match blk.term.expect("a terminator") {
            Term::Ret => {
                trace.push(("ret".into(), Vec::new()));
                return trace;
            }
            Term::Br(t) => t,
            Term::CondBr(c, t, f) => {
                if eval(&vals, c) != 0 {
                    t
                } else {
                    f
                }
            }
        };
    }
    trace.push(("still running".into(), Vec::new()));
    trace
}

/// A random structured program over a few registers, as the lowering
/// makes them: every register joined at every join, conditions tested
/// again behind their branch, values computed again.
struct Gen {
    k: Kit,
    rng: u64,
    regs: Vec<V>,
    conds: Vec<V>,
    cur: usize,
    input: V,
    table: V,
    wave: V,
    /// The operands of the block's last read (to read the place again,
    /// and to store to it).
    last: Option<(V, V)>,
}

impl Gen {
    fn next(&mut self, n: u64) -> u64 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        (self.rng >> 11) % n
    }

    fn reg(&mut self) -> V {
        let n = self.next(self.regs.len() as u64) as usize;
        self.regs[n]
    }

    /// A register or a small constant.
    fn value(&mut self) -> V {
        match self.next(4) {
            0 => {
                let k = [0u32, 1, 2, 31, u32::MAX, 0x8000_0000, 7][self.next(7) as usize];
                self.k.m.i32(k)
            }
            _ => self.reg(),
        }
    }

    fn cond(&mut self) -> V {
        let c = self.cur;
        let made = match self.next(6) {
            0 if !self.conds.is_empty() => {
                let n = self.next(self.conds.len() as u64) as usize;
                return self.conds[n];
            }
            1 if self.conds.len() > 1 => {
                let (a, b) = (
                    self.next(self.conds.len() as u64),
                    self.next(self.conds.len() as u64),
                );
                let op = [Bin::And, Bin::Or, Bin::Xor][self.next(3) as usize];
                self.k
                    .m
                    .bin(c, op, self.conds[a as usize], self.conds[b as usize])
            }
            2 if !self.conds.is_empty() => {
                let n = self.next(self.conds.len() as u64) as usize;
                let t = self.k.m.bool(true);
                self.k.m.bin(c, Bin::Xor, self.conds[n], t)
            }
            _ => {
                let p = pred::EQ + self.next(10) as u8;
                let (x, y) = (self.reg(), self.value());
                self.k.m.cmp(c, p, x, y)
            }
        };
        self.conds.push(made);
        made
    }

    fn statement(&mut self) {
        let c = self.cur;
        let d = self.next(self.regs.len() as u64) as usize;
        let i32t = self.k.m.int(32);
        let f32t = self.k.m.float();
        let r = match self.next(14) {
            0..=3 => {
                let op = [Bin::Add, Bin::Sub, Bin::Mul, Bin::And, Bin::Or, Bin::Xor]
                    [self.next(6) as usize];
                let (x, y) = (self.value(), self.value());
                self.k.m.bin(c, op, x, y)
            }
            4 => {
                let op = [Bin::Shl, Bin::LShr, Bin::AShr][self.next(3) as usize];
                let x = self.value();
                let by = self.next(32) as u32;
                let by = self.k.m.i32(by);
                self.k.m.bin(c, op, x, by)
            }
            5 | 6 => {
                // A guarded write: the old value where the guard fails.
                let g = self.cond();
                let x = self.value();
                self.k.m.select(self.cur, g, x, self.regs[d])
            }
            7 => {
                let (x, y) = (self.value(), self.value());
                let f = [self.k.pure, self.input, self.table, self.wave][self.next(4) as usize];
                self.k.m.call(c, f, vec![x, y])
            }
            8 | 9 => {
                let again = self.next(2) == 0;
                let (x, y) = match self.last {
                    Some(last) if again => last,
                    _ => (self.value(), self.value()),
                };
                self.last = Some((x, y));
                self.k.m.call(c, self.k.reads, vec![x, y])
            }
            10 => {
                // A store, half the time to the place read last.
                let (mut x, y) = (self.value(), self.value());
                let there = self.next(2) == 0;
                if let Some((a, b)) = self.last
                    && there
                {
                    x = self.k.m.bin(c, Bin::Xor, a, b);
                }
                self.k.m.call(c, self.k.writes, vec![x, y]);
                return;
            }
            11 => {
                // Float arithmetic, read back as bits.
                let (x, y) = (self.value(), self.value());
                let (x, y) = (
                    self.k.m.cast(c, Cast::Bitcast, x, f32t),
                    self.k.m.cast(c, Cast::Bitcast, y, f32t),
                );
                let op = [Bin::Add, Bin::Sub, Bin::Mul][self.next(3) as usize];
                let f = self.k.m.bin(c, op, x, y);
                if self.next(2) == 0 {
                    let p = self.next(16) as u8;
                    let t = self.k.m.cmp(c, p, f, y);
                    self.conds.push(t);
                }
                self.k.m.cast(c, Cast::Bitcast, f, i32t)
            }
            12 => {
                let g = self.cond();
                self.k.m.cast(self.cur, Cast::ZExt, g, i32t)
            }
            _ => {
                let x = self.value();
                let f = self.k.m.cast(c, Cast::Bitcast, x, f32t);
                self.k.m.cast(c, Cast::Bitcast, f, i32t)
            }
        };
        self.regs[d] = r;
    }

    fn code(&mut self, depth: u32) {
        for _ in 0..1 + self.next(6) {
            match self.next(8) {
                0 | 1 if depth > 0 => self.branch(depth - 1),
                2 if depth > 0 => self.repeat(depth - 1),
                _ => self.statement(),
            }
        }
    }

    /// if / else, every register joined.
    fn branch(&mut self, depth: u32) {
        let c = self.cond();
        let i32t = self.k.m.int(32);
        let (then, other, join) = (
            self.k.m.new_block(),
            self.k.m.new_block(),
            self.k.m.new_block(),
        );
        self.k.m.terminate(self.cur, Term::CondBr(c, then, other));
        let (before, known) = (self.regs.clone(), self.conds.len());
        self.cur = then;
        self.last = None;
        self.code(depth);
        let (then_regs, then_end) = (std::mem::replace(&mut self.regs, before), self.cur);
        self.k.m.terminate(then_end, Term::Br(join));
        self.conds.truncate(known);
        self.cur = other;
        self.last = None;
        if self.next(3) != 0 {
            self.code(depth);
        }
        let other_end = self.cur;
        self.k.m.terminate(other_end, Term::Br(join));
        self.conds.truncate(known);
        for (r, &t) in then_regs.iter().enumerate() {
            let p = self.k.m.phi(join, i32t);
            self.k
                .m
                .set_phi(p, vec![(t, then_end), (self.regs[r], other_end)]);
            self.regs[r] = p;
        }
        self.cur = join;
        self.last = None;
    }

    /// A loop that runs at most a few times, every register joined at
    /// its head.
    fn repeat(&mut self, depth: u32) {
        let i32t = self.k.m.int(32);
        let (head, exit) = (self.k.m.new_block(), self.k.m.new_block());
        let before = self.cur;
        self.k.m.terminate(before, Term::Br(head));
        let entering = self.regs.clone();
        let joins: Vec<V> = (0..self.regs.len())
            .map(|_| self.k.m.phi(head, i32t))
            .collect();
        let count = self.k.m.phi(head, i32t);
        self.regs = joins.clone();
        let known = self.conds.len();
        self.cur = head;
        self.last = None;
        self.code(depth);
        let one = self.k.m.i32(1);
        let next = self.k.m.bin(self.cur, Bin::Add, count, one);
        let limit = 1 + self.next(3) as u32;
        let limit = self.k.m.i32(limit);
        let mut more = self.k.m.cmp(self.cur, pred::IULT, next, limit);
        if self.next(2) == 0 {
            let c = self.cond();
            more = self.k.m.bin(self.cur, Bin::And, more, c);
        }
        let latch = self.cur;
        self.k.m.terminate(latch, Term::CondBr(more, head, exit));
        for (r, &p) in joins.iter().enumerate() {
            self.k
                .m
                .set_phi(p, vec![(entering[r], before), (self.regs[r], latch)]);
        }
        let zero = self.k.m.i32(0);
        self.k.m.set_phi(count, vec![(zero, before), (next, latch)]);
        self.conds.truncate(known);
        self.cur = exit;
        self.last = None;
    }
}

fn random_program(seed: u64) -> Module {
    let mut k = kit();
    let i32t = k.m.int(32);
    let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
    let input =
        k.m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
    let table = k.m.function(
        "dx.op.cbufferLoadLegacy.i32",
        fty,
        Some(Attr::ReadOnly),
        false,
    );
    let wave = k.m.function(
        "dx.op.waveReadLaneFirst.i32",
        fty,
        Some(Attr::NoUnwind),
        false,
    );
    let b = k.b;
    let mut g = Gen {
        k,
        rng: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
        regs: Vec::new(),
        conds: Vec::new(),
        cur: b,
        input,
        table,
        wave,
        last: None,
    };
    for r in 0..5 {
        let (x, y) = (g.k.m.i32(r), g.k.m.i32(r * 3));
        let v = g.k.m.call(b, input, vec![x, y]);
        g.regs.push(v);
    }
    g.code(3);
    g.code(2);
    // Every register is read at the end.
    for r in 0..g.regs.len() {
        let at = g.k.m.i32(r as u32);
        g.k.m.call(g.cur, g.k.writes, vec![at, g.regs[r]]);
    }
    g.k.m.terminate(g.cur, Term::Ret);
    g.k.m
}

#[test]
fn every_pass_leaves_what_random_programs_store() {
    let mut removed = 0;
    for seed in 1..=400u64 {
        let plain = random_program(seed);
        let inputs: Vec<Vec<u32>> = (0..6u32)
            .map(|n| {
                (0..7u32)
                    .map(|i| match n {
                        0 => 0,
                        1 => i,
                        2 => u32::MAX - i,
                        _ => {
                            (seed as u32 ^ n)
                                .wrapping_mul(0x9E37_79B9)
                                .rotate_left(i * 5)
                                ^ (i << 28)
                        }
                    })
                    .collect()
            })
            .collect();
        let expected: Vec<_> = inputs.iter().map(|i| run(&plain, i)).collect();
        let written: usize = plain
            .blocks
            .iter()
            .map(|b| b.body.len() + b.phis.len())
            .sum();
        for passes in [
            DEAD,
            FOLD,
            REUSE,
            FACTS,
            LOADS,
            FOLD | FACTS,
            FOLD | REUSE | DEAD,
            ALL,
        ] {
            let mut m = random_program(seed);
            m.optimise(passes);
            for (i, want) in inputs.iter().zip(&expected) {
                assert_eq!(&run(&m, i), want, "seed {seed}, passes {passes}");
            }
            if passes == ALL {
                let left: usize = m.blocks.iter().map(|b| b.body.len() + b.phis.len()).sum();
                removed += written - left;
            }
            m.write();
        }
    }
    // The programs are of the wasteful kind: the passes find work.
    assert!(removed > 4000, "{removed} instructions removed");
}

#[test]
fn floor_and_bounded_prove_positive_divisors_and_keep_unsafe_ones_guarded() {
    let mut k = kit();
    let b = k.b;
    let i32t = k.m.int(32);
    let f32t = k.m.float();
    let in_ty = k.m.func_ty(f32t, vec![i32t, i32t]);
    let input = k.m.function("dx.op.loadInput.f32", in_ty, Some(Attr::ReadNone), false);
    let u_ty = k.m.func_ty(f32t, vec![i32t, f32t]);
    let unary = k.m.function("dx.op.unary.f32", u_ty, Some(Attr::ReadNone), false);
    let b_ty = k.m.func_ty(f32t, vec![i32t, f32t, f32t]);
    let binary = k.m.function("dx.op.binary.f32", b_ty, Some(Attr::ReadNone), false);
    let t_ty = k.m.func_ty(f32t, vec![i32t, f32t, f32t, f32t]);
    let tertiary = k.m.function("dx.op.tertiary.f32", t_ty, Some(Attr::ReadNone), false);

    let load_op = k.m.i32(4);
    let zero = k.m.i32(0);
    let one_i = k.m.i32(1);
    let x = k.m.call(b, input, vec![load_op, zero]);
    let y = k.m.call(b, input, vec![load_op, one_i]);

    let op_abs = k.m.i32(6);
    let op_sat = k.m.i32(7);
    let op_exp2 = k.m.i32(21);
    let op_sqrt = k.m.i32(24);
    let op_rsqrt = k.m.i32(25);
    let op_fmax = k.m.i32(35);
    let op_fmin = k.m.i32(36);
    let op_fma = k.m.i32(46);

    let one = k.m.f32(1.0f32.to_bits());
    let two = k.m.f32(2.0f32.to_bits());
    let eps = k.m.f32(1e-6f32.to_bits());

    // 1. rsqrt(fma(x, x, 1e-6)) — previously failed because floor returned 0.0.
    let fma_sq = k.m.call(b, tertiary, vec![op_fma, x, x, eps]);
    let rsqrt_fma = k.m.call(b, unary, vec![op_rsqrt, fma_sq]);

    // 2. 1.0 / clamp(x, 1e-6, 1.0) = 1.0 / fmin(fmax(x, 1e-6), 1.0).
    let clamped_lo = k.m.call(b, binary, vec![op_fmax, x, eps]);
    let clamped = k.m.call(b, binary, vec![op_fmin, clamped_lo, one]);
    let div_clamped = k.m.bin(b, Bin::SDiv, one, clamped);

    // 3. rsqrt(x*x + y*y + 1e-6).
    let x2 = k.m.bin(b, Bin::Mul, x, x);
    let y2 = k.m.bin(b, Bin::Mul, y, y);
    let x2_y2 = k.m.bin(b, Bin::Add, x2, y2);
    let x2_y2_eps = k.m.bin(b, Bin::Add, x2_y2, eps);
    let rsqrt_sum = k.m.call(b, unary, vec![op_rsqrt, x2_y2_eps]);

    // 4. 1.0 / (abs(x) + 1e-6) and 1.0 / (exp2(saturate(x)) + 1e-6).
    let abs_x = k.m.call(b, unary, vec![op_abs, x]);
    let abs_eps = k.m.bin(b, Bin::Add, abs_x, eps);
    let div_abs = k.m.bin(b, Bin::SDiv, one, abs_eps);

    let sat_x = k.m.call(b, unary, vec![op_sat, x]);
    let exp_sat = k.m.call(b, unary, vec![op_exp2, sat_x]);
    let exp_eps = k.m.bin(b, Bin::Add, exp_sat, eps);
    let div_exp = k.m.bin(b, Bin::SDiv, one, exp_eps);

    // 5. Exact bounded_late: exp2(saturate(x)), sqrt(saturate(x)), saturate(x) / 2.0.
    let sqrt_sat = k.m.call(b, unary, vec![op_sqrt, sat_x]);
    let sat_half = k.m.bin(b, Bin::SDiv, sat_x, two);

    // 6. Unsafe cases that MUST remain non-finite.
    let div_x = k.m.bin(b, Bin::SDiv, one, x);
    let rsqrt_x2 = k.m.call(b, unary, vec![op_rsqrt, x2]);
    let exp_x = k.m.call(b, unary, vec![op_exp2, x]);
    let sqrt_x = k.m.call(b, unary, vec![op_sqrt, x]);
    let x_minus_1 = k.m.bin(b, Bin::Sub, x, one);
    let div_sub = k.m.bin(b, Bin::SDiv, one, x_minus_1);

    k.m.terminate(b, Term::Ret);
    let nf = k.m.nonfinite();

    assert!(k.m.finite_data(rsqrt_fma, &nf), "rsqrt(fma(x, x, 1e-6)) should be finite");
    assert!(k.m.finite_data(div_clamped, &nf), "1 / clamp(x, 1e-6, 1) should be finite");
    assert!(k.m.finite_data(rsqrt_sum, &nf), "rsqrt(x*x + y*y + 1e-6) should be finite");
    assert!(k.m.finite_data(div_abs, &nf), "1 / (abs(x) + 1e-6) should be finite");
    assert!(k.m.finite_data(exp_sat, &nf), "exp2(saturate(x)) should be finite");
    assert!(k.m.finite_data(div_exp, &nf), "1 / (exp2(saturate(x)) + 1e-6) should be finite");

    assert!(k.m.bounded_late(exp_sat), "exp2(saturate(x)) should be bounded");
    assert!(k.m.bounded_late(sqrt_sat), "sqrt(saturate(x)) should be bounded");
    assert!(k.m.bounded_late(sat_half), "saturate(x) / 2.0 should be bounded");

    assert!(!k.m.finite_data(div_x, &nf), "1 / x may divide by zero");
    assert!(!k.m.finite_data(rsqrt_x2, &nf), "rsqrt(x*x) may divide by zero");
    assert!(!k.m.finite_data(exp_x, &nf), "exp2(x) may overflow");
    assert!(!k.m.finite_data(sqrt_x, &nf), "sqrt(x) may take negative input");
    assert!(!k.m.finite_data(div_sub, &nf), "1 / (x - 1) may divide by zero");
    assert!(!k.m.bounded_late(exp_x), "exp2(x) is unbounded");
    assert!(!k.m.bounded_late(sqrt_x), "sqrt(x) is unbounded");
}

#[test]
fn simplify_cfg_contracts_empty_trampolines_and_merges_linear_chains() {
    let mut k = kit();
    let i32t = k.m.int(32);
    let (k0, k1, k2) = (k.m.i32(0), k.m.i32(1), k.m.i32(2));
    let raw = k.m.call(k.b, k.reads, vec![k0, k1]);
    let cond = k.m.cmp(k.b, pred::NE, raw, k0);

    let t1 = k.m.new_block();
    let t2 = k.m.new_block();
    let f1 = k.m.new_block();
    let join = k.m.new_block();
    let tail = k.m.new_block();

    // entry -> CondBr(t1, f1); t1 -> t2 -> join (empty chain); f1 -> join (empty); join -> tail
    k.m.terminate(k.b, Term::CondBr(cond, t1, f1));
    k.m.terminate(t1, Term::Br(t2));
    k.m.terminate(t2, Term::Br(join));
    k.m.terminate(f1, Term::Br(join));

    // Phi at join distinguishes t2 vs f1: one critical-edge trampoline must stay,
    // while t1->t2 collapses to a single hop and join->tail merges cleanly.
    let p = k.m.phi(join, i32t);
    k.m.set_phi(p, vec![(k1, t2), (k2, f1)]);
    k.m.terminate(join, Term::Br(tail));
    k.m.call(tail, k.writes, vec![p, raw]);
    k.m.terminate(tail, Term::Ret);

    k.m.optimise(FOLD | DEAD);
    let reached = k.m.reached();
    let live_blocks = reached.iter().filter(|&&r| r).count();
    // t1->t2 collapsed to a single critical-edge hop, critical edges into 2-pred `join`
    // are preserved, and `tail` merged cleanly into `join` (6 -> 4 live blocks).
    assert_eq!(
        live_blocks, 4,
        "expected 4 live blocks after trampoline contraction & linear merge, got {live_blocks}"
    );
    k.m.write();
}

#[test]
fn int_range_prunes_provably_in_bounds_lds_branch() {
    let mut k = kit();
    k.m.threads = Some([64, 1, 1]);
    let i32t = k.m.int(32);
    let zero = k.m.i32(0);
    let four = k.m.i32(4);
    let end = k.m.i32(252);
    let op95 = k.m.i32(95);
    let tid_fn_ty = k.m.func_ty(i32t, vec![i32t, i32t]);
    let tid_fn = k.m.function("dx.op.threadIdInGroup.i32", tid_fn_ty, Some(Attr::ReadNone), false);
    let lds_ty = k.m.array(256, i32t);
    let lds = k.m.global("lds", lds_ty, 3);

    let tid_x = k.m.call(k.b, tid_fn, vec![op95, zero]);
    let idx0 = k.m.bin(k.b, Bin::Mul, tid_x, four);
    let all_in = k.m.cmp(k.b, pred::IULE, idx0, end);
    let fast = k.m.new_block();
    let slow = k.m.new_block();
    let join = k.m.new_block();
    k.m.terminate(k.b, Term::CondBr(all_in, fast, slow));

    let p_fast = k.m.element(fast, lds, idx0);
    let v_fast = k.m.load(fast, p_fast);
    k.m.terminate(fast, Term::Br(join));

    let p_slow = k.m.element(slow, lds, zero);
    let v_slow = k.m.load(slow, p_slow);
    k.m.terminate(slow, Term::Br(join));

    let phi = k.m.phi(join, i32t);
    k.m.set_phi(phi, vec![(v_fast, fast), (v_slow, slow)]);
    k.m.call(join, k.writes, vec![phi, zero]);
    k.m.terminate(join, Term::Ret);

    k.m.optimise(ALL);
    let live_blocks = k.m.reached().iter().filter(|&&r| r).count();
    assert_eq!(live_blocks, 1, "bounded idx0 <= 252 should fold and collapse into 1 block");
    k.m.write();
}

#[test]
fn int_range_overflow_stays_sound() {
    let mut k = kit();
    k.m.threads = Some([64, 1, 1]);
    let i32t = k.m.int(32);
    let tid_fn_ty = k.m.func_ty(i32t, vec![i32t, i32t]);
    let tid_fn = k.m.function("dx.op.threadIdInGroup.i32", tid_fn_ty, Some(Attr::ReadNone), false);
    let (k0, k1, k30, k95, k100, k_max_m1) = (
        k.m.i32(0),
        k.m.i32(1),
        k.m.i32(30),
        k.m.i32(95),
        k.m.i32(100),
        k.m.i32(0xFFFF_FFFE),
    );
    let raw = k.m.call(k.b, k.reads, vec![k0, k1]);
    let tid = k.m.call(k.b, tid_fn, vec![k95, k0]);
    // Shift left by 30 on [0..63] may overflow u32 -> must NOT assume bound.
    let overflow_shl = k.m.bin(k.b, Bin::Shl, tid, k30);
    let overflow_add = k.m.bin(k.b, Bin::Add, raw, k1);
    let cmp_shl = k.m.cmp(k.b, pred::IULT, overflow_shl, k100);
    let cmp_add = k.m.cmp(k.b, pred::IULE, overflow_add, k_max_m1);
    k.m.call(k.b, k.writes, vec![cmp_shl, cmp_add]);
    k.m.terminate(k.b, Term::Ret);

    k.m.optimise(ALL);
    assert_eq!(body(&k.m, k.b), 7, "potentially overflowing ops must not fold comparisons");
    k.m.write();
}

#[test]
fn int_range_known_zero_low_bits_and_umin() {
    let mut k = kit();
    k.m.threads = Some([64, 1, 1]);
    k.m.wave_size = Some(64);
    let i32t = k.m.int(32);
    let fty = k.m.func_ty(i32t, vec![i32t]);
    let tid_fn_ty = k.m.func_ty(i32t, vec![i32t, i32t]);
    let tid_fn = k.m.function("dx.op.threadIdInGroup.i32", tid_fn_ty, Some(Attr::ReadNone), false);
    let lane_fn = k.m.function("dx.op.waveGetLaneIndex", fty, Some(Attr::ReadOnly), false);
    let (k0, k1, k2, k3, k4, k31, k40, k63, k95, k111, kff) = (
        k.m.i32(0),
        k.m.i32(1),
        k.m.i32(2),
        k.m.i32(3),
        k.m.i32(4),
        k.m.i32(31),
        k.m.i32(40),
        k.m.i32(63),
        k.m.i32(95),
        k.m.i32(111),
        k.m.i32(0xFF),
    );
    let raw = k.m.call(k.b, k.reads, vec![k0, k1]);

    // `(raw << 1) + 4` has bit 0 == 0, so `& 3 == 3` is impossible (`false`).
    let sh1 = k.m.bin(k.b, Bin::Shl, raw, k1);
    let addr = k.m.bin(k.b, Bin::Add, sh1, k4);
    let within = k.m.bin(k.b, Bin::And, addr, k3);
    let straddles = k.m.cmp(k.b, pred::EQ, within, k3);

    // `(raw << 2) & 3` folds to 0.
    let sh2 = k.m.bin(k.b, Bin::Shl, raw, k2);
    let low2 = k.m.bin(k.b, Bin::And, sh2, k3);

    // `tid & 0xFF` and `UMin(lane, 63)` fold to their operands.
    let tid = k.m.call(k.b, tid_fn, vec![k95, k0]);
    let tid_masked = k.m.bin(k.b, Bin::And, tid, kff);
    let lane = k.m.call(k.b, lane_fn, vec![k111]);
    let umin_63 = k.m.call(k.b, k.pure, vec![k40, lane, k63]);
    let umin_31 = k.m.call(k.b, k.pure, vec![k40, lane, k31]);

    k.m.call(k.b, k.writes, vec![straddles, low2]);
    k.m.call(k.b, k.writes, vec![tid_masked, umin_63]);
    k.m.call(k.b, k.writes, vec![umin_31, lane]);
    k.m.terminate(k.b, Term::Ret);

    k.m.optimise(ALL);
    // `raw` itself becomes dead once both bit-pattern checks fold;
    // remaining: tid, lane, umin_31, plus 3 writes = 6 ops.
    let straddles_folded = matches!(
        k.m.insts[k.m.blocks[k.b].body[k.m.blocks[k.b].body.len() - 3] as usize].op,
        Op::Call(_, ref args) if k.m.int_k(args[0]) == Some((1, 0)) && k.m.int_k(args[1]) == Some((32, 0))
    );
    assert!(straddles_folded, "aligned low-bit check and zero mask should fold to false/0");
    assert_eq!(body(&k.m, k.b), 6);
    k.m.write();
}

#[test]
fn int_range_dominator_facts_are_scoped() {
    let mut k = kit();
    let i1t = k.m.int(1);
    let (k0, k1, k4, k16, k60, b_false) = (
        k.m.i32(0),
        k.m.i32(1),
        k.m.i32(4),
        k.m.i32(16),
        k.m.i32(60),
        k.m.bool(false),
    );
    let raw = k.m.call(k.b, k.reads, vec![k0, k1]);
    let in_guard = k.m.cmp(k.b, pred::IULT, raw, k16);
    let then_b = k.m.new_block();
    let else_b = k.m.new_block();
    let join_b = k.m.new_block();
    k.m.terminate(k.b, Term::CondBr(in_guard, then_b, else_b));

    let scaled_then = k.m.bin(then_b, Bin::Mul, raw, k4);
    let check_then = k.m.cmp(then_b, pred::IULE, scaled_then, k60);
    k.m.terminate(then_b, Term::Br(join_b));

    k.m.terminate(else_b, Term::Br(join_b));

    let joined_check = k.m.phi(join_b, i1t);
    k.m.set_phi(joined_check, vec![(check_then, then_b), (b_false, else_b)]);
    // Outside `then_b`, `raw` is NOT guaranteed < 16!
    let scaled_after = k.m.bin(join_b, Bin::Mul, raw, k4);
    let check_after = k.m.cmp(join_b, pred::IULE, scaled_after, k60);
    k.m.call(join_b, k.writes, vec![joined_check, check_after]);
    k.m.terminate(join_b, Term::Ret);

    k.m.optimise(ALL);
    // Inside `then_b`, `check_then` folded to `true` (so `scaled_then` became dead);
    // `join_b` must keep `check_after`.
    assert!(body(&k.m, then_b) == 0, "then_b check should fold to true and leave no body");
    assert!(body(&k.m, join_b) >= 3, "join_b must preserve check_after outside dominated branch");
    k.m.write();
}

#[test]
fn int_range_phi_backedge_ignores_loop_body_facts() {
    let mut k = kit();
    let i32t = k.m.int(32);
    let (k0, k1, k4, k7, k8, k40) = (
        k.m.i32(0),
        k.m.i32(1),
        k.m.i32(4),
        k.m.i32(7),
        k.m.i32(8),
        k.m.i32(40),
    );
    let raw0 = k.m.call(k.b, k.reads, vec![k0, k1]);
    let init = k.m.call(k.b, k.pure, vec![k40, raw0, k4]);
    let loop_hdr = k.m.new_block();
    let then_b = k.m.new_block();
    let else_b = k.m.new_block();
    let exit_b = k.m.new_block();
    k.m.terminate(k.b, Term::Br(loop_hdr));

    let p = k.m.phi(loop_hdr, i32t);
    let step = k.m.call(loop_hdr, k.reads, vec![k0, k1]);
    let stop = k.m.call(loop_hdr, k.reads, vec![k1, k0]);
    let step_lt8 = k.m.cmp(loop_hdr, pred::IULT, step, k8);
    k.m.terminate(loop_hdr, Term::CondBr(step_lt8, then_b, else_b));

    // Inside `then_b`, `step < 8` holds (`max_u[step] = 7`), but `p` may have
    // arrived from `else_b` on the previous iteration with `step >= 8`.
    let check_p = k.m.cmp(then_b, pred::IULE, p, k7);
    let check_u32 = k.m.cast(then_b, Cast::ZExt, check_p, i32t);
    k.m.call(then_b, k.writes, vec![check_u32, k0]);
    let done_then = k.m.cmp(then_b, pred::EQ, stop, k0);
    k.m.terminate(then_b, Term::CondBr(done_then, exit_b, loop_hdr));

    let done_else = k.m.cmp(else_b, pred::EQ, stop, k0);
    k.m.terminate(else_b, Term::CondBr(done_else, exit_b, loop_hdr));

    k.m.set_phi(p, vec![(init, k.b), (step, then_b), (step, else_b)]);
    k.m.terminate(exit_b, Term::Ret);

    k.m.optimise(ALL);
    // `check_p` and `check_u32` must stay alive in `then_b`; the write's first arg must not become const 1.
    let write_call = k.m.blocks[then_b].body.iter().find_map(|&id| match &k.m.insts[id as usize].op {
        Op::Call(f, args) if k.m.funcs[*f as usize].name == "dx.op.bufferStore.i32" => Some(args[0]),
        _ => None,
    });
    assert_eq!(k.m.int_k(write_call.expect("write call")), None, "loop phi must not inherit loop-body branch fact on backedge");
    k.m.write();
}

#[test]
fn int_range_wave_bit_counts_use_opcodes_135_and_136_and_i64_countbits() {
    let mut k = kit();
    k.m.wave_size = Some(64);
    let i1t = k.m.int(1);
    let i32t = k.m.int(32);
    let i64t = k.m.int(64);
    let wave_ty = k.m.func_ty(i32t, vec![i32t, i1t]);
    let all_fn = k.m.function("dx.op.waveAllOp", wave_ty, Some(Attr::NoUnwind), false);
    let pfx_fn = k.m.function("dx.op.wavePrefixOp", wave_ty, Some(Attr::NoUnwind), false);
    let cb64_ty = k.m.func_ty(i32t, vec![i32t, i64t]);
    let cb64_fn = k.m.function("dx.op.unaryBits.i64", cb64_ty, Some(Attr::ReadNone), false);
    let (k0, k1, k31, k32, k63, k64, k135, k136) = (
        k.m.i32(0),
        k.m.i32(1),
        k.m.i32(31),
        k.m.i32(32),
        k.m.i32(63),
        k.m.i32(64),
        k.m.i32(135),
        k.m.i32(136),
    );
    let raw = k.m.call(k.b, k.reads, vec![k0, k1]);
    let flag = k.m.cmp(k.b, pred::NE, raw, k0);
    let all_bc = k.m.call(k.b, all_fn, vec![k135, flag]);
    let pfx_bc = k.m.call(k.b, pfx_fn, vec![k136, flag]);
    let all_le_64 = k.m.cmp(k.b, pred::IULE, all_bc, k64);
    let all_lt_64 = k.m.cmp(k.b, pred::IULT, all_bc, k64);
    let pfx_lt_64 = k.m.cmp(k.b, pred::IULT, pfx_bc, k64);
    let pfx_lt_63 = k.m.cmp(k.b, pred::IULT, pfx_bc, k63);
    let raw64 = k.m.cast(k.b, Cast::ZExt, raw, i64t);
    let cb64 = k.m.call(k.b, cb64_fn, vec![k31, raw64]);
    let cb64_le_32 = k.m.cmp(k.b, pred::IULE, cb64, k32);
    let cb64_le_64 = k.m.cmp(k.b, pred::IULE, cb64, k64);
    k.m.call(k.b, k.writes, vec![all_le_64, all_lt_64]);
    k.m.call(k.b, k.writes, vec![pfx_lt_64, pfx_lt_63]);
    k.m.call(k.b, k.writes, vec![cb64_le_32, cb64_le_64]);
    k.m.terminate(k.b, Term::Ret);

    k.m.optimise(ALL);
    let calls: Vec<(Option<(u32, u64)>, Option<(u32, u64)>)> = k.m.blocks[k.b]
        .body
        .iter()
        .filter_map(|&id| match &k.m.insts[id as usize].op {
            Op::Call(f, args) if k.m.funcs[*f as usize].name == "dx.op.bufferStore.i32" => {
                Some((k.m.int_k(args[0]), k.m.int_k(args[1])))
            }
            _ => None,
        })
        .collect();
    assert_eq!(calls.len(), 3);
    assert_eq!(calls[0], (Some((1, 1)), None), "waveAllOp(135) is bounded to 0..=64");
    assert_eq!(calls[1], (Some((1, 1)), None), "wavePrefixOp(136) is bounded to 0..=63");
    assert_eq!(calls[2], (None, Some((1, 1))), "i64 countbits(31) is bounded to 0..=64, not 32");
    k.m.write();
}

#[test]
fn bitcast_select_mixed_const_folds() {
    let mut k = kit();
    let f32t = k.m.float();
    let (k0, k1, fzero) = (k.m.i32(0), k.m.i32(1), k.m.f32(0));
    let raw = k.m.call(k.b, k.reads, vec![k0, k1]);
    let cond = k.m.cmp(k.b, pred::IULT, raw, k1);
    let as_f = k.m.cast(k.b, Cast::Bitcast, raw, f32t);
    let sel_f = k.m.select(k.b, cond, as_f, fzero);
    let i32t = k.m.int(32);
    let back_i = k.m.cast(k.b, Cast::Bitcast, sel_f, i32t);
    k.m.call(k.b, k.writes, vec![back_i, k0]);
    k.m.terminate(k.b, Term::Ret);

    k.m.optimise(ALL);
    let has_bitcast = k.m.blocks[k.b]
        .body
        .iter()
        .any(|&i| matches!(k.m.insts[i as usize].op, Op::Cast(Cast::Bitcast, _)));
    assert!(!has_bitcast, "Bitcast(Select(c, Bitcast(raw), f32(0))) should fold without Bitcast");
    let has_select = k.m.blocks[k.b]
        .body
        .iter()
        .any(|&i| matches!(k.m.insts[i as usize].op, Op::Select(_, a, b) if a == raw && b == k0));
    assert!(has_select, "expected folded integer Select(cond, raw, 0)");
    k.m.write();
}

#[test]
fn is_nan_f32_folds_for_finite_med3() {
    // Part A: strictly bounded float (without `finite_reads`) folds `is_nan_f32`
    // in both operand orders (`abs > inf` -> false, `inf < abs` -> false).
    let mut k = kit();
    let (i32t, f32t) = (k.m.int(32), k.m.float());
    let (k0, k1, kabs, kinf) = (k.m.i32(0), k.m.i32(1), k.m.i32(0x7FFF_FFFF), k.m.i32(0x7F80_0000));
    let raw_int = k.m.call(k.b, k.reads, vec![k0, k1]);
    let bounded_f = k.m.cast(k.b, Cast::UiToFp, raw_int, f32t);
    let bits = k.m.cast(k.b, Cast::Bitcast, bounded_f, i32t);
    let abs = k.m.bin(k.b, Bin::And, bits, kabs);
    let is_nan = k.m.cmp(k.b, pred::IUGT, abs, kinf);
    let is_nan_comm = k.m.cmp(k.b, pred::IULT, kinf, abs);
    k.m.call(k.b, k.writes, vec![is_nan, is_nan_comm]);
    k.m.terminate(k.b, Term::Ret);
    k.m.optimise(ALL);
    let b_false = k.m.bool(false);
    let folded_false = k.m.blocks[k.b].body.iter().any(|&i| {
        matches!(&k.m.insts[i as usize].op, Op::Call(_, args) if args[0] == b_false && args[1] == b_false)
    });
    assert!(folded_false, "strictly bounded float must fold is_nan_f32 to false in both operand orders");
    k.m.write();

    // Part B: arbitrary data reads are NEVER proven finite for `is_nan_f32`
    // (must stay unfolded even when `finite_reads = true`, since BVH boxes,
    // NAN_SCRUB, and HDR_CLAMP depend on catching loaded NaNs).
    for finite_reads in [false, true] {
        let mut m = Module { finite_reads, ..Module::default() };
        let (i32t, i8t, f32t, void) = (m.int(32), m.int(8), m.float(), m.void());
        let res_ty = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let p_i8 = m.ptr(i8t);
        let hty = m.named_struct("dx.types.Handle", vec![p_i8]);
        let raw_load_ty = m.func_ty(res_ty, vec![i32t, hty, i32t, i32t, i8t, i32t]);
        let raw_load = m.function("dx.op.rawBufferLoad.f32", raw_load_ty, Some(Attr::ReadOnly), false);
        let write_ty = m.func_ty(void, vec![i32t, i32t]);
        let writes = m.function("dx.op.bufferStore.i32", write_ty, Some(Attr::NoUnwind), false);
        let h_ty = m.func_ty(hty, vec![i32t]);
        let get_h = m.function("dx.op.createHandleFromHeap", h_ty, Some(Attr::ReadNone), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        let (k0, k139, m1, k4, iu, kabs, kinf) = (
            m.i32(0),
            m.i32(139),
            m.i8(1),
            m.i32(4),
            m.undef(i32t),
            m.i32(0x7FFF_FFFF),
            m.i32(0x7F80_0000),
        );
        let h = m.call(b, get_h, vec![k0]);
        let ret = m.call(b, raw_load, vec![k139, h, k0, iu, m1, k4]);
        let fval = m.extract(b, ret, 0);
        let bits = m.cast(b, Cast::Bitcast, fval, i32t);
        let abs = m.bin(b, Bin::And, bits, kabs);
        let is_nan = m.cmp(b, pred::IUGT, abs, kinf);
        m.call(b, writes, vec![is_nan, k0]);
        m.terminate(b, Term::Ret);
        m.optimise(ALL);
        let cmp_left = m.blocks[b]
            .body
            .iter()
            .any(|&i| matches!(m.insts[i as usize].op, Op::Cmp(pred::IUGT, _, _)));
        assert!(cmp_left, "rawBufferLoad is_nan_f32 must remain unfolded for finite_reads={finite_reads}");
        m.write();
    }
}

#[test]
fn is_nan_f32_preserved_for_nonfinite() {
    let mut k = kit();
    k.m.finite_reads = true;
    let (i32t, f32t) = (k.m.int(32), k.m.float());
    let (k0, k1, kabs, kinf, knan_bits) = (
        k.m.i32(0),
        k.m.i32(1),
        k.m.i32(0x7FFF_FFFF),
        k.m.i32(0x7F80_0000),
        k.m.i32(0x7FC0_0000),
    );
    let r1 = k.m.call(k.b, k.reads, vec![k0, k1]);
    let r2 = k.m.call(k.b, k.reads, vec![k1, k0]);
    let f1 = k.m.cast(k.b, Cast::UiToFp, r1, f32t);
    let f2 = k.m.cast(k.b, Cast::UiToFp, r2, f32t);
    // Unguarded division may produce Inf or NaN -> must NOT fold is_nan_f32.
    let q = k.m.bin(k.b, Bin::SDiv, f1, f2);
    let q_bits = k.m.cast(k.b, Cast::Bitcast, q, i32t);
    let q_abs = k.m.bin(k.b, Bin::And, q_bits, kabs);
    let q_nan = k.m.cmp(k.b, pred::IUGT, q_abs, kinf);
    // Pure integer arithmetic that may yield NaN bit-patterns must NOT fold either.
    let int_pat = k.m.bin(k.b, Bin::Add, r1, knan_bits);
    let int_abs = k.m.bin(k.b, Bin::And, int_pat, kabs);
    let int_nan = k.m.cmp(k.b, pred::IUGT, int_abs, kinf);
    k.m.call(k.b, k.writes, vec![q_nan, int_nan]);
    k.m.terminate(k.b, Term::Ret);
    k.m.optimise(ALL);
    let cmps = k.m.blocks[k.b]
        .body
        .iter()
        .filter(|&&i| matches!(k.m.insts[i as usize].op, Op::Cmp(pred::IUGT, _, _)))
        .count();
    assert_eq!(cmps, 2, "nonfinite division and integer bit math must keep is_nan_f32 checks");
    k.m.write();
}

#[test]
fn is_nan_f16_preserved_for_data_loads_and_nonfinite() {
    let mut m = Module { finite_reads: true, ..Module::default() };
    let (i32t, i16t, i8t, f32t, f16t, void) = (
        m.int(32),
        m.int(16),
        m.int(8),
        m.float(),
        m.half(),
        m.void(),
    );
    let res_ty = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
    let p_i8 = m.ptr(i8t);
    let hty = m.named_struct("dx.types.Handle", vec![p_i8]);
    let raw_load_ty = m.func_ty(res_ty, vec![i32t, hty, i32t, i32t, i8t, i32t]);
    let raw_load = m.function("dx.op.rawBufferLoad.f32", raw_load_ty, Some(Attr::ReadOnly), false);
    let cvt_ty = m.func_ty(i32t, vec![i32t, f32t]);
    let cvt_f16 = m.function("dx.op.legacyF32ToF16", cvt_ty, Some(Attr::ReadNone), false);
    let h_ty = m.func_ty(hty, vec![i32t]);
    let get_h = m.function("dx.op.createHandleFromHeap", h_ty, Some(Attr::ReadNone), false);
    let write_ty = m.func_ty(void, vec![i32t, i32t]);
    let writes = m.function("dx.op.bufferStore.i32", write_ty, Some(Attr::NoUnwind), false);
    let main_ty = m.func_ty(void, vec![]);
    m.ptr(main_ty);
    m.function("main", main_ty, None, true);
    let b = m.new_block();
    let (k0, k130, k139, m1, k4, iu) = (
        m.i32(0),
        m.i32(130),
        m.i32(139),
        m.i8(1),
        m.i32(4),
        m.undef(i32t),
    );
    let (k16_mask, k16_inf) = (m.int_const(i16t, 0x7FFF), m.int_const(i16t, 0x7C00));
    let h = m.call(b, get_h, vec![k0]);
    let ret = m.call(b, raw_load, vec![k139, h, k0, iu, m1, k4]);
    let f0 = m.extract(b, ret, 0);
    let i0 = m.cast(b, Cast::Bitcast, f0, i32t);
    let t0 = m.cast(b, Cast::Trunc, i0, i16t);
    let h0 = m.cast(b, Cast::Bitcast, t0, f16t);
    let bits_fin = m.cast(b, Cast::Bitcast, h0, i16t);
    let abs_fin = m.bin(b, Bin::And, bits_fin, k16_mask);
    let nan_fin = m.cmp(b, pred::IUGT, abs_fin, k16_inf);

    // Nonfinite f32 division converted via legacyF32ToF16 must stay un-folded.
    let ret1 = m.call(b, raw_load, vec![k139, h, k4, iu, m1, k4]);
    let f1 = m.extract(b, ret1, 0);
    let div = m.bin(b, Bin::SDiv, f0, f1);
    let pk = m.call(b, cvt_f16, vec![k130, div]);
    let t_bad = m.cast(b, Cast::Trunc, pk, i16t);
    let h_bad = m.cast(b, Cast::Bitcast, t_bad, f16t);
    let bits_bad = m.cast(b, Cast::Bitcast, h_bad, i16t);
    let abs_bad = m.bin(b, Bin::And, bits_bad, k16_mask);
    let nan_bad = m.cmp(b, pred::IUGT, abs_bad, k16_inf);

    let z_fin = m.cast(b, Cast::ZExt, nan_fin, i32t);
    let z_bad = m.cast(b, Cast::ZExt, nan_bad, i32t);
    m.call(b, writes, vec![z_fin, z_bad]);
    m.terminate(b, Term::Ret);

    m.optimise(ALL);
    let cmps = m.blocks[b]
        .body
        .iter()
        .filter(|&&i| matches!(m.insts[i as usize].op, Op::Cmp(pred::IUGT, _, _)))
        .count();
    assert_eq!(cmps, 2, "both rawBufferLoad+Trunc and nonfinite-derived is_nan_f16 checks must remain");
    m.write();
}

#[test]
fn host_table_reads_hoist_out_of_loops_and_reuse_across_writes() {
    let Kit { mut m, b: pre, writes, .. } = kit();
    let i1t = m.int(1);
    let i8t = m.int(8);
    let i32t = m.int(32);
    let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
    let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
    let create_ty = m.func_ty(i32t, vec![i32t, bind_ty, i32t, i1t]);
    let create = m.function("dx.op.createHandleFromBinding", create_ty, Some(Attr::ReadNone), false);
    let ann_ty = m.func_ty(i32t, vec![i32t, i32t, props_ty]);
    let annotate = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
    let load_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
    let load = m.function("dx.op.rawBufferLoad.i32", load_ty, Some(Attr::ReadOnly), false);
    let gid_ty = m.func_ty(i32t, vec![i32t]);
    let gid_fn = m.function("dx.op.groupId.i32", gid_ty, Some(Attr::ReadNone), false);

    let slot_c = m.i32(254);
    let space_c = m.i32(1);
    let srv_kind = m.i8(0);
    let bind = m.aggregate(bind_ty, &[slot_c, slot_c, space_c, srv_kind]);
    let (zero, one, limit, eleven) = (m.i32(0), m.i32(1), m.i32(4), m.i32(11));
    let props = m.aggregate(props_ty, &[eleven, zero]);
    let (op_create, op_ann, op_load, f_false) = (m.i32(217), m.i32(216), m.i32(139), m.bool(false));

    let hdr = m.new_block();
    let exit = m.new_block();
    let idx = m.call(pre, gid_fn, vec![zero]);
    m.terminate(pre, Term::Br(hdr));

    let iv = m.phi(hdr, i32t);
    let raw_tbl = m.call(hdr, create, vec![op_create, bind, slot_c, f_false]);
    let tbl = m.call(hdr, annotate, vec![op_ann, raw_tbl, props]);
    let inv_read = m.call(hdr, load, vec![op_load, tbl, idx]);
    let var_read = m.call(hdr, load, vec![op_load, tbl, iv]);
    m.call(hdr, writes, vec![inv_read, var_read]);
    let next_iv = m.bin(hdr, Bin::Add, iv, one);
    m.set_phi(iv, vec![(zero, pre), (next_iv, hdr)]);
    let cond = m.cmp(hdr, pred::IULT, next_iv, limit);
    m.terminate(hdr, Term::CondBr(cond, hdr, exit));
    m.terminate(exit, Term::Ret);

    m.optimise(REUSE);

    let pre_loads = m.blocks[pre]
        .body
        .iter()
        .filter(|&&id| matches!(m.insts[id as usize].op, Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.rawBufferLoad.i32"))
        .count();
    let hdr_loads = m.blocks[hdr]
        .body
        .iter()
        .filter(|&&id| matches!(m.insts[id as usize].op, Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.rawBufferLoad.i32"))
        .count();
    assert_eq!(pre_loads, 1, "loop-invariant host table read should hoist to preheader");
    assert_eq!(hdr_loads, 1, "only loop-variant host table read should remain in loop");
}

#[test]
fn empty_and_invariant_wave_waterfalls_and_uniform_reads_collapse() {
    let Kit { mut m, b: entry, writes, .. } = kit();
    let i1t = m.int(1);
    let i32t = m.int(32);
    let k0 = m.i32(0);
    let k1 = m.i32(1);
    let k5 = m.i32(5);
    let k256 = m.i32(256);
    let bfalse = m.bool(false);
    let btrue = m.bool(true);

    let gid_ty = m.func_ty(i32t, vec![i32t, i32t]);
    let gid_fn = m.function("dx.op.groupId.i32", gid_ty, Some(Attr::ReadNone), false);
    let rlf_ty = m.func_ty(i32t, vec![i32t, i32t]);
    let rlf_fn = m.function("dx.op.waveReadLaneFirst.i32", rlf_ty, Some(Attr::NoUnwind), false);
    let heap_ty = m.func_ty(i32t, vec![i32t, i32t, i1t, i1t]);
    let heap_fn = m.function("dx.op.createHandleFromHeap", heap_ty, Some(Attr::ReadNone), false);
    let load_in_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
    let load_in = m.function("dx.op.loadInput.i32", load_in_ty, Some(Attr::ReadNone), false);

    // 1. Uniform waveReadLaneFirst + uniform heap handle nonUniformIndex clearing
    let k94 = m.i32(94);
    let k118 = m.i32(118);
    let k218 = m.i32(218);
    let k4 = m.i32(4);
    let gid = m.call(entry, gid_fn, vec![k94, k0]);
    let scaled = m.bin(entry, Bin::Shl, gid, k5);
    let rlf_uni = m.call(entry, rlf_fn, vec![k118, scaled]);
    let nu_h = m.call(entry, heap_fn, vec![k218, rlf_uni, bfalse, btrue]);

    // 2. Empty waveReadLaneFirst waterfall spinloop
    let idx = m.call(entry, load_in, vec![k4, k0, k0]);
    let hdr = m.new_block();
    let exit = m.new_block();
    m.terminate(entry, Term::Br(hdr));
    let i_phi = m.phi(hdr, i32t);
    let rlf = m.call(hdr, rlf_fn, vec![k118, idx]);
    let eq = m.cmp(hdr, pred::EQ, rlf, idx);
    let i_next = m.bin(hdr, Bin::Add, i_phi, k1);
    let bound = m.cmp(hdr, pred::IUGE, i_next, k256);
    let exit_cond = m.bin(hdr, Bin::Or, eq, bound);
    m.terminate(hdr, Term::CondBr(exit_cond, exit, hdr));
    m.set_phi(i_phi, vec![(k0, entry), (i_next, hdr)]);

    m.call(exit, writes, vec![nu_h, idx]);
    m.terminate(exit, Term::Ret);

    m.optimise(ALL);
    let reached = m.reached();
    assert!(!reached[hdr], "empty waterfall spinloop should collapse");
    for (b, blk) in m.blocks.iter().enumerate() {
        if !reached[b] {
            continue;
        }
        for &id in &blk.body {
            if let Op::Call(f, args) = &m.insts[id as usize].op {
                assert_ne!(m.funcs[*f as usize].name, "dx.op.waveReadLaneFirst.i32");
                if m.funcs[*f as usize].name == "dx.op.createHandleFromHeap" {
                    assert_eq!(m.int_k(args[3]), Some((1, 0)), "uniform heap handle clears nonUniformIndex");
                }
            }
        }
    }
}

#[test]
fn countbits_mask_pair_and_select_facts_fold() {
    let Kit { mut m, b: entry, reads, writes, .. } = kit();
    let i32t = m.int(32);
    let fty = m.func_ty(i32t, vec![i32t, i32t]);
    let unary_bits = m.function("dx.op.unaryBits.i32", fty, Some(Attr::ReadNone), false);
    let (k63, k32, k31, k1, k0, km1) = (m.i32(63), m.i32(32), m.i32(31), m.i32(1), m.i32(0), m.i32(u32::MAX));

    let tid = m.call(entry, reads, vec![k0, k0]);
    let cl = m.bin(entry, Bin::And, tid, k63);
    // Low half countbits
    let sh_lo = m.bin(entry, Bin::And, cl, k31);
    let s1_lo = m.bin(entry, Bin::Shl, k1, sh_lo);
    let sub_lo = m.bin(entry, Bin::Sub, s1_lo, k1);
    let uge_lo = m.cmp(entry, pred::IUGE, cl, k32);
    let sel_lo = m.select(entry, uge_lo, km1, sub_lo);
    let cnt_lo = m.call(entry, unary_bits, vec![k31, sel_lo]);
    // High half countbits
    let ult_cl = m.cmp(entry, pred::IULT, cl, k32);
    let cl_m32 = m.bin(entry, Bin::Sub, cl, k32);
    let below_hi = m.select(entry, ult_cl, k0, cl_m32);
    let sh_hi = m.bin(entry, Bin::And, below_hi, k31);
    let s1_hi = m.bin(entry, Bin::Shl, k1, sh_hi);
    let sub_hi = m.bin(entry, Bin::Sub, s1_hi, k1);
    let uge_hi = m.cmp(entry, pred::IUGE, below_hi, k32);
    let sel_hi = m.select(entry, uge_hi, km1, sub_hi);
    let cnt_hi = m.call(entry, unary_bits, vec![k31, sel_hi]);
    let total = m.bin(entry, Bin::Add, cnt_hi, cnt_lo);
    // Also test add/sub constant cancellation: (total + 17336) - 17336 -> total
    let k17336 = m.i32(17336);
    let plus = m.bin(entry, Bin::Add, total, k17336);
    let cancel = m.bin(entry, Bin::Sub, plus, k17336);
    m.call(entry, writes, vec![cancel, k0]);
    m.terminate(entry, Term::Ret);

    m.optimise(ALL);
    let kept_cb = m.blocks[entry]
        .body
        .iter()
        .filter(|&&id| matches!(m.insts[id as usize].op, Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.unaryBits.i32"))
        .count();
    assert_eq!(kept_cb, 0, "countbits low+high pair should collapse to console lane");
    let has_17336 = m.blocks[entry].body.iter().any(|&id| match m.insts[id as usize].op {
        Op::Bin(Bin::Add | Bin::Sub, _, k) => m.int_k(k) == Some((32, 17336)),
        _ => false,
    });
    assert!(!has_17336, "add/sub constant pair should cancel");
}

#[cfg(feature = "profiling")]
#[test]
fn one_lookup_merge_writes_identical_large_modules() {
    fn build(use_entry: bool) -> (Vec<u8>, usize) {
        let Kit { mut m, b, pure, writes, .. } = kit();
        let zero = m.i32(0);
        for n in 1..=2048 {
            let at = m.i32(n);
            let first = m.call(b, pure, vec![zero, at]);
            let repeated = m.call(b, pure, vec![zero, at]);
            m.call(b, writes, vec![first, repeated]);
        }
        m.terminate(b, Term::Ret);
        let ((), profile) = crate::profile::collect(true, use_entry, || m.optimise(REUSE));
        assert!(profile.stages["opt.merge"].calls > 0);
        (m.write(), body(&m, b))
    }

    let baseline = build(false);
    assert_eq!(baseline.1, 4096);
    assert_eq!(build(true), baseline);
}
