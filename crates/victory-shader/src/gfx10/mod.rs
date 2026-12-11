//! GFX10 machine code: instruction boundaries, encodings and opcodes.
//!
//! Instructions are found by following control flow from offset 0, not by a
//! linear sweep: compilers place data (constant tables) in the code region
//! after the end of the program. [`Instruction::fields`] decodes the operand
//! fields and [`Instruction::text`] prints them in AMD's SP3 syntax.
//!
//! Encodings by the top bits of the first dword:
//!
//! ```text
//! 0xxxxxxx  VOP2; 0111111 VOP1; 0111110 VOPC
//! 10        SOP2; 1011 SOPK; 101111101 SOP1; 101111110 SOPC; 101111111 SOPP
//! 110010 VINTRP  110011 VOP3P  110101 VOP3  110110 DS  110111 FLAT/GLOBAL/SCRATCH
//! 111000 MUBUF   111010 MTBUF  111100 MIMG  111101 SMEM  111110 EXP
//! ```

mod fields;
mod opcodes;
pub mod signature;
mod sp3;

pub use fields::{Cache, Dpp, Fields, NULL, Operand, Sdwa, Valu};

use std::collections::BTreeMap;

use crate::ShaderError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Encoding {
    Sop2,
    Sopk,
    Sop1,
    Sopc,
    Sopp,
    Smem,
    Vop2,
    Vop1,
    Vopc,
    Vop3,
    Vop3p,
    Vintrp,
    Ds,
    Mubuf,
    Mtbuf,
    Mimg,
    Exp,
    Flat,
    Global,
    Scratch,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Instruction {
    /// Byte offset in the program.
    pub offset: usize,
    pub encoding: Encoding,
    pub opcode: u16,
    /// Every dword of the instruction, including literals and extra dwords.
    pub words: Vec<u32>,
    /// [`name`] of `encoding` and `opcode`, resolved once at decode time.
    /// The translator asks about every instruction eight times; the table is
    /// a binary search.
    name: Option<&'static str>,
}

impl Instruction {
    /// An instruction of these words, its name resolved.
    pub fn new(offset: usize, encoding: Encoding, opcode: u16, words: Vec<u32>) -> Self {
        Self { offset, encoding, opcode, words, name: name(encoding, opcode) }
    }

    /// AMD's name for the opcode, if it is in our table.
    pub fn name(&self) -> Option<&'static str> {
        self.name
    }
}

/// Decodes every instruction reachable from offset 0, sorted by offset.
pub fn decode(code: &[u8]) -> Result<Vec<Instruction>, ShaderError> {
    if !code.len().is_multiple_of(4) {
        return Err(isa(code.len(), "code size is not a multiple of 4"));
    }
    #[cfg(feature = "profiling")]
    let _decode = victory_dxil::profile::span("decode");
    #[cfg(feature = "profiling")]
    let lazy = victory_dxil::profile::decoder().unwrap_or_else(grown_slots);
    #[cfg(not(feature = "profiling"))]
    let lazy = grown_slots();
    let decoded = if lazy {
        decode_grown_slots(code)
    } else {
        decode_indexed(code)
    };
    #[cfg(feature = "profiling")]
    if let Ok(instructions) = &decoded {
        victory_dxil::profile::instructions(instructions.len());
    }
    decoded
}

/// `VICTORY_DECODE_SLOTS_LAZY=1`: the decode index (word offset to position in
/// the instruction list) is grown only as control flow reaches new offsets,
/// instead of reserving one entry per input word up front (larp #2088). The
/// input can carry padding or another payload after the program's end, which
/// the old index paid for word by word. Bounded: a far jump still fills every
/// slot up to its target, and growth may reserve extra capacity. Off by
/// default; the emitted modules are identical either way.
pub(crate) fn grown_slots() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_GROWN_SLOTS.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_DECODE_SLOTS_LAZY").is_some_and(|v| v == "1");
        if on {
            eprintln!("victory-shader: decode slots grow on reach (VICTORY_DECODE_SLOTS_LAZY=1)");
        }
        on
    })
}

/// The default decode: a `BTreeMap` from offset, which keeps only reached
/// instructions but pays a node allocation for each of them.
fn decode_indexed(code: &[u8]) -> Result<Vec<Instruction>, ShaderError> {
    let mut found = BTreeMap::new();
    let mut pending = vec![0usize];
    while let Some(mut offset) = pending.pop() {
        while !found.contains_key(&offset) {
            let inst = instruction(code, offset)?;
            let next = offset + 4 * inst.words.len();
            let flow = control(&inst, code.len(), |at| {
                found.range(..at).next_back().map(|(_, i)| i)
            })?;
            found.insert(offset, inst);
            match flow {
                Flow::Next => offset = next,
                Flow::Stop => break,
                Flow::Jump(target) => offset = target,
                Flow::Branch(target) => {
                    pending.push(target);
                    offset = next;
                }
            }
        }
    }
    finish(found.into_values().collect())
}

/// [`decode`] with [`grown_slots`]: a flat word index against the list, its
/// initialized length grown up to each reachable offset. A slot is only
/// written where control flow reaches the instruction that fills it.
fn decode_grown_slots(code: &[u8]) -> Result<Vec<Instruction>, ShaderError> {
    let words = code.len() / 4;
    let mut slot: Vec<u32> = Vec::with_capacity(words.min(8192));
    let mut list: Vec<Instruction> = Vec::with_capacity((words / 2).min(4096));
    #[cfg(test)]
    let mut writes = 0usize;
    let mut pending = vec![0usize];
    while let Some(mut offset) = pending.pop() {
        while slot.get(offset / 4).is_none_or(|&id| id == u32::MAX) {
            let inst = instruction(code, offset)?;
            let next = offset + 4 * inst.words.len();
            let flow = control(&inst, code.len(), |at| {
                let end = at.div_ceil(4).min(slot.len());
                (0..end)
                    .rev()
                    .find_map(|idx| (slot[idx] != u32::MAX).then(|| &list[slot[idx] as usize]))
            })?;
            let index = offset / 4;
            #[cfg(test)]
            {
                writes += 1;
            }
            if index == slot.len() {
                slot.push(list.len() as u32);
            } else {
                if index > slot.len() {
                    // A jump grows the index through its target in one reservation.
                    slot.resize(index + 1, u32::MAX);
                }
                slot[index] = list.len() as u32;
            }
            list.push(inst);
            match flow {
                Flow::Next => offset = next,
                Flow::Stop => break,
                Flow::Jump(target) => offset = target,
                Flow::Branch(target) => {
                    pending.push(target);
                    offset = next;
                }
            }
        }
    }
    #[cfg(test)]
    {
        SLOT_WRITES.set(writes);
        SLOT_LEN.set(slot.len());
    }
    list.sort_unstable_by_key(|i| i.offset);
    finish(list)
}

/// The checks both decode indices share: instructions may not overlap.
fn finish(list: Vec<Instruction>) -> Result<Vec<Instruction>, ShaderError> {
    if let Some(w) = list
        .windows(2)
        .find(|w| w[0].offset + 4 * w[0].words.len() > w[1].offset)
    {
        return Err(isa(w[1].offset, "a branch lands inside an instruction"));
    }
    Ok(list)
}

#[cfg(test)]
thread_local! {
    /// Forces [`grown_slots`] for one thread (`Some`), or leaves it to
    /// `VICTORY_DECODE_SLOTS_LAZY` (`None`): tests drive both states without
    /// racing on the process environment.
    static TEST_GROWN_SLOTS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Slots [`decode_grown_slots`] wrote on this thread, its last call.
    static SLOT_WRITES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Initialized length of its slot index, its last call.
    static SLOT_LEN: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn with_grown_slots<T>(on: bool, f: impl FnOnce() -> T) -> T {
    let previous = TEST_GROWN_SLOTS.replace(Some(on));
    let out = f();
    TEST_GROWN_SLOTS.set(previous);
    out
}

/// Where execution goes after an instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Flow {
    Next,
    /// End of the program, or an indirect jump that is not a far jump.
    Stop,
    Jump(usize),
    /// Conditional: to the target or the next instruction.
    Branch(usize),
}

/// Control flow after `inst`, resolving far jumps. `before(at)` returns the
/// decoded instruction with the highest offset below `at`, if any.
pub(crate) fn control<'a>(
    inst: &Instruction,
    len: usize,
    before: impl Fn(usize) -> Option<&'a Instruction>,
) -> Result<Flow, ShaderError> {
    Ok(match flow(inst, inst.offset + 4 * inst.words.len(), len)? {
        Flow::Stop if inst.name() == Some("s_setpc_b64") => {
            far_jump(before, inst, len)?.map_or(Flow::Stop, Flow::Jump)
        }
        flow => flow,
    })
}

fn flow(inst: &Instruction, next: usize, len: usize) -> Result<Flow, ShaderError> {
    let target = || {
        let delta = 4 * i64::from(inst.words[0] as u16 as i16);
        usize::try_from(next as i64 + delta)
            .ok()
            .filter(|&t| t < len)
            .ok_or(isa(inst.offset, "branch target outside the code"))
    };
    Ok(match (inst.encoding, inst.name().unwrap_or("")) {
        (
            Encoding::Sopp,
            "s_endpgm" | "s_endpgm_saved" | "s_endpgm_ordered_ps_done" | "s_code_end",
        ) => Flow::Stop,
        (Encoding::Sopp, "s_branch") => Flow::Jump(target()?),
        (Encoding::Sopp, name) if name.starts_with("s_cbranch_") => Flow::Branch(target()?),
        (Encoding::Sopk, "s_call_b64") => Flow::Branch(target()?),
        // Indirect jump; `decode` resolves the compiler's far-jump form.
        (Encoding::Sop1, "s_setpc_b64") => Flow::Stop,
        _ => Flow::Next,
    })
}

/// Resolves the far jump compilers emit beyond the reach of a branch offset:
/// `s_getpc_b64 s[n:n+1]`, `s_add_u32|s_sub_u32 sn, sn, literal`, a carry
/// into s(n+1), `s_setpc_b64 s[n:n+1]`, looking back over the straight-line
/// run just decoded. Any other `s_setpc_b64` (e.g. a handover to the next
/// merged stage through registers) gives `None`.
fn far_jump<'a>(
    before: impl Fn(usize) -> Option<&'a Instruction>,
    setpc: &Instruction,
    len: usize,
) -> Result<Option<usize>, ShaderError> {
    let n = setpc.words[0] & 0xFF;
    let mut delta = None;
    let mut at = setpc.offset;
    for _ in 0..4 {
        let Some(prev) = before(at) else {
            break;
        };
        if prev.offset + 4 * prev.words.len() != at {
            break;
        }
        let w = prev.words[0];
        let (sdst, ssrc0, ssrc1) = ((w >> 16) & 0x7F, w & 0xFF, (w >> 8) & 0xFF);
        match (prev.encoding, prev.name()) {
            (Encoding::Sop2, Some(op @ ("s_add_u32" | "s_sub_u32")))
                if sdst == n && ssrc0 == n && ssrc1 == 0xFF && delta.is_none() =>
            {
                // The low dword of a signed 64-bit offset: a backward jump
                // adds a negative one (its high dword is -1).
                let literal = i64::from(prev.words[1] as i32);
                delta = Some(if op == "s_add_u32" { literal } else { -literal });
            }
            (Encoding::Sop1, Some("s_getpc_b64")) if sdst == n => {
                let Some(delta) = delta else { break };
                // s_getpc_b64 yields the address of the instruction after it.
                return usize::try_from(prev.offset as i64 + 4 + delta)
                    .ok()
                    .filter(|&t| t < len)
                    .map(Some)
                    .ok_or(isa(setpc.offset, "far jump target outside the code"));
            }
            _ => {}
        }
        at = prev.offset;
    }
    Ok(None)
}

fn instruction(code: &[u8], offset: usize) -> Result<Instruction, ShaderError> {
    let word = |i: usize| {
        code.get(offset + 4 * i..offset + 4 * i + 4)
            .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")))
            .ok_or(isa(offset, "instruction runs past the end of the code"))
    };
    let w = word(0)?;
    let (encoding, opcode, len) = if w >> 31 == 0 {
        let src0 = w & 0x1FF;
        // Literal constant, SDWA, DPP16, DPP8, DPP8 with fetch-inactive.
        let extra = usize::from(matches!(src0, 0xFF | 0xF9 | 0xFA | 0xE9 | 0xEA));
        match w >> 25 {
            0x3F => (Encoding::Vop1, (w >> 9) & 0xFF, 1 + extra),
            0x3E => (Encoding::Vopc, (w >> 17) & 0xFF, 1 + extra),
            op => {
                let mk_ak = name(Encoding::Vop2, op as u16).is_some_and(|n| {
                    matches!(
                        n,
                        "v_madmk_f32"
                            | "v_madak_f32"
                            | "v_fmamk_f32"
                            | "v_fmaak_f32"
                            | "v_madmk_f16"
                            | "v_madak_f16"
                            | "v_fmamk_f16"
                            | "v_fmaak_f16"
                    )
                });
                (Encoding::Vop2, op, 1 + extra.max(usize::from(mk_ak)))
            }
        }
    } else if w >> 30 == 0b10 {
        let literal = |srcs: &[u32]| 1 + usize::from(srcs.contains(&0xFF));
        match w >> 23 {
            0x17D => (Encoding::Sop1, (w >> 8) & 0xFF, literal(&[w & 0xFF])),
            0x17E => (
                Encoding::Sopc,
                (w >> 16) & 0x7F,
                literal(&[w & 0xFF, (w >> 8) & 0xFF]),
            ),
            0x17F => (Encoding::Sopp, (w >> 16) & 0x7F, 1),
            _ if w >> 28 == 0b1011 => {
                let op = (w >> 23) & 0x1F;
                let imm32 = name(Encoding::Sopk, op as u16) == Some("s_setreg_imm32_b32");
                (Encoding::Sopk, op, 1 + usize::from(imm32))
            }
            _ => (
                Encoding::Sop2,
                (w >> 23) & 0x7F,
                literal(&[w & 0xFF, (w >> 8) & 0xFF]),
            ),
        }
    } else {
        let vop3 =
            |w1: u32| 2 + usize::from([w1, w1 >> 9, w1 >> 18].iter().any(|s| s & 0x1FF == 0xFF));
        match w >> 26 {
            0x32 => (Encoding::Vintrp, (w >> 16) & 0x3, 1),
            0x33 => (Encoding::Vop3p, (w >> 16) & 0x7F, vop3(word(1)?)),
            0x35 => (Encoding::Vop3, (w >> 16) & 0x3FF, vop3(word(1)?)),
            0x36 => (Encoding::Ds, (w >> 18) & 0xFF, 2),
            0x37 => {
                let encoding = match (w >> 14) & 3 {
                    0 => Encoding::Flat,
                    1 => Encoding::Scratch,
                    2 => Encoding::Global,
                    _ => return Err(isa(offset, "reserved FLAT segment")),
                };
                (encoding, (w >> 18) & 0x7F, 2)
            }
            0x38 => (Encoding::Mubuf, (w >> 18) & 0x7F | (w >> 25 & 1) << 7, 2),
            0x3A => (
                Encoding::Mtbuf,
                (w >> 16) & 0x7 | (word(1)? >> 21 & 1) << 3,
                2,
            ),
            // Bits 2:1 count extra dwords of non-sequential address registers.
            0x3C => (
                Encoding::Mimg,
                (w >> 18) & 0x7F | (w & 1) << 7,
                2 + (w as usize >> 1 & 3),
            ),
            0x3D => (Encoding::Smem, (w >> 18) & 0xFF, 2),
            0x3E => (Encoding::Exp, 0, 2),
            _ => return Err(isa(offset, "unknown encoding")),
        }
    };
    let opcode = opcode as u16;
    Ok(Instruction {
        offset,
        encoding,
        opcode,
        words: (0..len).map(word).collect::<Result<_, _>>()?,
        name: name(encoding, opcode),
    })
}

fn name(encoding: Encoding, opcode: u16) -> Option<&'static str> {
    use opcodes as t;
    let (table, op) = match encoding {
        Encoding::Sop2 => (t::SOP2, opcode),
        Encoding::Sopk => (t::SOPK, opcode),
        Encoding::Sop1 => (t::SOP1, opcode),
        Encoding::Sopc => (t::SOPC, opcode),
        Encoding::Sopp => (t::SOPP, opcode),
        Encoding::Smem => (t::SMEM, opcode),
        Encoding::Vop2 => (t::VOP2, opcode),
        Encoding::Vop1 => (t::VOP1, opcode),
        Encoding::Vopc => (t::VOPC, opcode),
        // VOP3 also encodes the VOPC, VOP2 and VOP1 opcodes at fixed bases.
        Encoding::Vop3 => match opcode {
            0x000..0x100 => (t::VOPC, opcode),
            0x100..0x140 => (t::VOP2, opcode - 0x100),
            0x180..0x200 => (t::VOP1, opcode - 0x180),
            _ => (t::VOP3, opcode),
        },
        Encoding::Vop3p => (t::VOP3P, opcode),
        Encoding::Vintrp => (t::VINTRP, opcode),
        Encoding::Ds => (t::DS, opcode),
        Encoding::Mubuf => (t::MUBUF, opcode),
        Encoding::Mtbuf => (t::MTBUF, opcode),
        Encoding::Mimg => (t::MIMG, opcode),
        Encoding::Exp => return Some("exp"),
        Encoding::Flat => (t::FLAT, opcode),
        Encoding::Global => (t::GLOBAL, opcode),
        Encoding::Scratch => (t::SCRATCH, opcode),
    };
    table
        .binary_search_by_key(&op, |&(o, _)| o)
        .ok()
        .map(|i| table[i].1)
}

/// The encoding and opcode of a VALU instruction by name, for tests that
/// write programs: its VOP1, VOP2 or VOPC form where it has one (VOP3
/// opcode: add 0x180, 0x100 or 0), else VOP3 or VOP3P.
#[cfg(test)]
pub(crate) fn valu_opcode(name: &str) -> Option<(Encoding, u16)> {
    use opcodes as t;
    [
        (Encoding::Sop1, t::SOP1),
        (Encoding::Sop2, t::SOP2),
        (Encoding::Sopc, t::SOPC),
        (Encoding::Sopk, t::SOPK),
        (Encoding::Ds, t::DS),
        (Encoding::Vop1, t::VOP1),
        (Encoding::Vop2, t::VOP2),
        (Encoding::Vopc, t::VOPC),
        (Encoding::Vop3, t::VOP3),
        (Encoding::Vop3p, t::VOP3P),
    ]
    .into_iter()
    .find_map(|(e, table)| table.iter().find(|&&(_, n)| n == name).map(|&(o, _)| (e, o)))
}

fn isa(offset: usize, reason: &'static str) -> ShaderError {
    ShaderError::Isa { offset, reason }
}

#[cfg(test)]
mod tests {
    use super::*;

    const S_ENDPGM: u32 = 0xBF81_0000;
    /// s_branch / s_cbranch_scc0 with a dword offset relative to the next instruction.
    const fn sopp(op: u32, simm16: i16) -> u32 {
        0xBF80_0000 | op << 16 | simm16 as u16 as u32
    }

    fn bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn summary(code: &[u32]) -> Vec<(usize, usize, &'static str)> {
        let code = bytes(code);
        let eager = decode_indexed(&code).unwrap();
        let lazy = with_grown_slots(true, || decode(&code)).unwrap();
        assert_eq!(lazy, eager, "the grown slot index decodes as the map");
        eager
            .iter()
            .map(|i| (i.offset, i.words.len(), i.name().unwrap_or("?")))
            .collect()
    }

    /// The same program through both decode indices, eager first.
    fn either(code: &[u32]) -> (Vec<Instruction>, Vec<Instruction>) {
        let code = bytes(code);
        (
            with_grown_slots(false, || decode(&code)).unwrap(),
            with_grown_slots(true, || decode(&code)).unwrap(),
        )
    }

    #[test]
    fn grown_slots_decode_an_instruction_the_branch_skips_as_before() {
        // s_cmp_eq_u32 s0, s1; s_cbranch_scc1 over two moves to s_endpgm.
        // Both arms are reachable, so both decode; the arms control flow does
        // not take in a run must keep the value the eager index gave them.
        let code = [
            0xBF06_0100,
            0xBF85_0002,
            0x7E02_0280,
            0x7E04_0280,
            S_ENDPGM,
        ];
        let (eager, lazy) = either(&code);
        assert_eq!(lazy, eager, "a skipped instruction keeps its eager decode");
        assert_eq!(
            lazy.iter().map(|i| i.offset).collect::<Vec<_>>(),
            [0, 4, 8, 12, 16]
        );
    }

    #[test]
    fn grown_slots_initialize_a_shared_target_once() {
        // Two conditional branches to the same s_endpgm: the second arrival
        // must find the slot filled instead of writing it again.
        let code = [
            0xBF06_0100,
            0xBF85_0003,
            0xBF06_0100,
            0xBF84_0001,
            0x7E02_0280,
            S_ENDPGM,
        ];
        let (eager, lazy) = either(&code);
        assert_eq!(lazy, eager);
        assert_eq!(lazy.iter().filter(|i| i.offset == 20).count(), 1);
        assert_eq!(
            SLOT_WRITES.with(std::cell::Cell::get),
            lazy.len(),
            "each reached instruction fills exactly one slot, the shared target once"
        );
    }

    #[test]
    fn grown_slots_ignore_a_trailing_payload() {
        // s_branch over a skipped move to s_endpgm, then padding as a real
        // input may carry: 32 KiB more words do not touch the index.
        let code = [0xBF82_0001, 0x7E02_0280, S_ENDPGM];
        let mut bytes = bytes(&code);
        let (eager, lazy) = either(&code);
        assert_eq!(lazy, eager);
        let (writes, len) = (
            SLOT_WRITES.with(std::cell::Cell::get),
            SLOT_LEN.with(std::cell::Cell::get),
        );
        assert_eq!(lazy.iter().map(|i| i.offset).collect::<Vec<_>>(), [0, 8]);
        let padding = vec![0xA5u8; 32 * 1024];
        bytes.extend_from_slice(&padding);
        assert_eq!(with_grown_slots(true, || decode(&bytes)).unwrap(), lazy);
        assert_eq!(with_grown_slots(false, || decode(&bytes)).unwrap(), eager);
        assert_eq!(SLOT_WRITES.with(std::cell::Cell::get), writes);
        assert_eq!(
            SLOT_LEN.with(std::cell::Cell::get),
            len,
            "the index stops at the program's end, not at the input's"
        );
    }

    #[test]
    fn flat_offsets_ignore_bit_eleven() {
        let offset = |word0: u32| {
            let code = bytes(&[word0, 0x0000_0001, S_ENDPGM]);
            match decode(&code).unwrap()[0].fields(false) {
                Fields::Flat { offset, .. } => offset,
                fields => panic!("{fields:?}"),
            }
        };
        // flat_load_dword v0, v[1:2]: the FLAT offset is 11-bit and
        // unsigned, so bit 11 is ignored (0x800 -> 0, 0xfff -> 0x7ff).
        assert_eq!(offset(0xDC30_0800), 0);
        assert_eq!(offset(0xDC30_0FFF), 0x7FF);
    }

    #[test]
    fn tables_are_sorted() {
        for t in [
            opcodes::SOP2,
            opcodes::SOPK,
            opcodes::SOP1,
            opcodes::SOPC,
            opcodes::SOPP,
            opcodes::SMEM,
            opcodes::VOP2,
            opcodes::VOP1,
            opcodes::VOPC,
            opcodes::VOP3,
            opcodes::VOP3P,
            opcodes::VINTRP,
            opcodes::DS,
            opcodes::MUBUF,
            opcodes::MTBUF,
            opcodes::MIMG,
            opcodes::FLAT,
            opcodes::GLOBAL,
            opcodes::SCRATCH,
        ] {
            assert!(t.windows(2).all(|w| w[0].0 < w[1].0));
        }
    }

    #[test]
    fn lengths_and_names() {
        let code = [
            0xBE80_03FF,
            0x3F80_0000, // s_mov_b32 s0, literal
            0x0600_0000, // v_add_f32 v0, s0, v0
            0xD54B_0000,
            0x03FE_0000,
            0x4000_0000, // v_fma_f32 with a literal src2
            0xF080_0F0A,
            0,
            0, // image_sample (2D) with one extra address dword
            0xF800_080F,
            0, // exp
            S_ENDPGM,
        ];
        assert_eq!(
            summary(&code),
            [
                (0, 2, "s_mov_b32"),
                (8, 1, "v_add_f32"),
                (12, 3, "v_fma_f32"),
                (24, 3, "image_sample"),
                (36, 2, "exp"),
                (44, 1, "s_endpgm"),
            ]
        );
    }

    #[test]
    fn follows_branches_and_skips_data() {
        let code = [
            sopp(0x04, 1), // s_cbranch_scc0 -> 8
            sopp(0x02, 1), // s_branch -> 12
            S_ENDPGM,
            S_ENDPGM,
            S_ENDPGM, // data follows the program end
            0xFFFF_FFFF,
        ];
        let found: Vec<_> = summary(&code).iter().map(|i| i.0).collect();
        assert_eq!(found, [0, 4, 8, 12]);
    }

    #[test]
    fn follows_far_jumps() {
        let code = [
            0xBE88_1F00, // s_getpc_b64 s[8:9]
            0x8008_FF08,
            20,          // s_add_u32 s8, s8, 20  -> 4 + 20 = 24
            0x8209_8009, // s_addc_u32 s9, s9, 0
            0xBE80_2008, // s_setpc_b64 s[8:9]
            0xFFFF_FFFF, // not code
            S_ENDPGM,
        ];
        let found: Vec<_> = summary(&code).iter().map(|i| (i.0, i.2)).collect();
        assert_eq!(
            found,
            [
                (0, "s_getpc_b64"),
                (4, "s_add_u32"),
                (12, "s_addc_u32"),
                (16, "s_setpc_b64"),
                (24, "s_endpgm"),
            ]
        );
        // Through other registers (a handover to another stage): the path ends.
        assert_eq!(summary(&[0xBE80_2018, S_ENDPGM]).len(), 1);
    }

    #[test]
    fn follows_far_jumps_backward() {
        // The compiler's backward far jump adds a negative offset: the low
        // dword as a 32-bit literal, the high dword as -1 with the carry.
        let code = [
            sopp(0x02, 1), // s_branch -> 8, past the jump target
            S_ENDPGM,      // the far jump's target: only it reaches here
            0xBE88_1F00,   // s_getpc_b64 s[8:9]
            0x8008_FF08,
            0xFFFF_FFF8, // s_add_u32 s8, s8, -8 -> 12 - 8 = 4
            0x8209_C109, // s_addc_u32 s9, s9, -1
            0xBE80_2008, // s_setpc_b64 s[8:9]
        ];
        let found: Vec<_> = summary(&code).iter().map(|i| (i.0, i.2)).collect();
        assert_eq!(
            found,
            [
                (0, "s_branch"),
                (4, "s_endpgm"),
                (8, "s_getpc_b64"),
                (12, "s_add_u32"),
                (20, "s_addc_u32"),
                (24, "s_setpc_b64"),
            ]
        );
    }

    #[test]
    fn rejects_bad_code() {
        // Both decode indices must refuse the same malformed programs.
        for lazy in [false, true] {
            let err = |code: &[u8]| with_grown_slots(lazy, || decode(code)).is_err();
            assert!(err(&[0; 3]), "size not a multiple of 4 (grown {lazy})");
            assert!(
                err(&bytes(&[sopp(0x02, 100)])),
                "branch out of range (grown {lazy})"
            );
            assert!(
                err(&bytes(&[0xBE80_03FF])),
                "literal past the end (grown {lazy})"
            );
            assert!(
                err(&bytes(&[0xE400_0000, 0])),
                "unknown encoding (grown {lazy})"
            );
            // s_cbranch_scc0 into the literal of the s_mov_b32 at 4.
            assert!(
                err(&bytes(&[sopp(0x04, 1), 0xBE80_03FF, S_ENDPGM, S_ENDPGM])),
                "branch into an instruction (grown {lazy})"
            );
        }
    }
}
