//! Mac, tests only: checks of the clean-up passes ([`super`]) on whole
//! translated programs (the recorded game containers, `offline_scan`'s
//! `shader_clean_scan`), not only on the made-up programs of its own tests.
//!
//! - [`ssa`]: every value a reached block reads is defined where it
//!   dominates the read (a join's value: at the end of the block it comes
//!   from), and every join has a value for each edge into its block.
//! - [`run`]: the module run by a small interpreter on made-up inputs. Pure
//!   calls give a hash of their arguments; reads of memory and wave
//!   operations a hash of their arguments and of the writes (and, for wave
//!   operations, the blocks) since the start; groupshared memory is kept
//!   exactly. What it does is the list of its effects in order (stores,
//!   atomics, calls with an effect, with their operands' values) and how it
//!   ended. The passes must leave that list as it was for every input.
//!
//! [`Shader::finish`](crate::emit::shader) runs both before and after the
//! passes when [`arm`] asked for it, and keeps the result for [`take`].

use std::cell::{Cell, RefCell};
use std::collections::HashMap;

use super::super::{Bin, Cast, Const, Op, Term, Ty, TypeDef, V, for_each_operand, pred};
use super::{Effect, Module, Tree, mask, signed};

/// The blocks run before [`run`] stops a program (loops whose count comes
/// from made-up values run long).
const MAX_BLOCKS: u32 = 4000;

/// Made-up inputs a program is run on.
pub(crate) const SEEDS: [u64; 3] = [1, 0x9E37_79B9_7F4A_7C15, 0xDEAD_BEEF_0BAD_F00D];

/// What [`Shader::finish`](crate::emit::shader) found for one module.
#[derive(Debug, Clone, Default)]
pub(crate) struct Report {
    /// Written blocks, instructions (joins included) and conditional
    /// branches, without and with the passes (`Module::written_shape`).
    pub before: (usize, usize, usize),
    pub after: (usize, usize, usize),
    /// The bitcode's bytes without the passes.
    pub bytes_before: usize,
    /// [`ssa`] of the module without and with the passes.
    pub ssa_before: Option<String>,
    pub ssa_after: Option<String>,
    /// The first input whose effects differ, and how (`None`: the same for
    /// every input of [`SEEDS`]).
    pub differs: Option<String>,
    /// Whether some run stopped at [`MAX_BLOCKS`] (the effects then compare
    /// up to there).
    pub cut: bool,
    /// The bitcode's length and hash, to find the report of a container.
    pub bitcode: (usize, u64),
}

thread_local! {
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static REPORTS: RefCell<Vec<Report>> = const { RefCell::new(Vec::new()) };
}

/// Asks [`Shader::finish`](crate::emit::shader) on this thread to check the
/// passes (or not) from now on.
pub(crate) fn arm(on: bool) {
    ARMED.with(|a| a.set(on));
    REPORTS.with(|r| r.borrow_mut().clear());
}

pub(crate) fn armed() -> bool {
    ARMED.with(Cell::get)
}

pub(crate) fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// The state of a module before the passes, for [`after`].
pub(crate) struct Before {
    shape: (usize, usize, usize),
    bytes: usize,
    ssa: Option<String>,
    runs: Vec<(Vec<Event>, bool)>,
}

/// One effect of a run: what (a function's name, or the instruction's
/// kind) and its operands' values; or how the run ended.
type Event = (String, Vec<u64>);

pub(crate) fn before(m: &Module) -> Before {
    Before {
        shape: m.written_shape(),
        bytes: if armed() { m.write().len() } else { 0 },
        ssa: ssa(m).err(),
        runs: SEEDS.iter().map(|&s| run(m, s)).collect(),
    }
}

/// Compares `m` (after the passes) with what [`before`] found, and keeps the
/// report for [`take`] under the written `bitcode`. `strict`: a module the
/// passes changed what it does, or left out of SSA form, is a panic.
pub(crate) fn after(m: &Module, before: Before, bitcode: &[u8], strict: bool) {
    let mut report = Report {
        before: before.shape,
        after: m.written_shape(),
        bytes_before: before.bytes,
        ssa_before: before.ssa,
        ssa_after: ssa(m).err(),
        bitcode: (bitcode.len(), fnv(bitcode)),
        ..Report::default()
    };
    for (n, (&seed, (want, cut))) in SEEDS.iter().zip(&before.runs).enumerate() {
        let (got, cut_after) = run(m, seed);
        report.cut |= *cut || cut_after;
        if &got != want || *cut != cut_after {
            let at = want
                .iter()
                .zip(&got)
                .position(|(a, b)| a != b)
                .unwrap_or(want.len().min(got.len()));
            report.differs = Some(format!(
                "input {n}: effect {at} of {}/{}: {:?} became {:?}",
                want.len(),
                got.len(),
                want.get(at),
                got.get(at)
            ));
            break;
        }
    }
    if strict {
        assert!(
            report.differs.is_none(),
            "the clean-up changed what a program does: {report:?}"
        );
        assert!(
            report.ssa_after.is_none() || report.ssa_before.is_some(),
            "the clean-up left a program out of SSA form: {report:?}"
        );
    }
    if armed() {
        REPORTS.with(|r| r.borrow_mut().push(report));
    }
}

/// The report of the module the container `dxil` holds, if this thread
/// wrote it since [`arm`] or the last call (which forgets the others).
pub(crate) fn take(dxil: &[u8]) -> Option<Report> {
    let reports = REPORTS.with(|r| std::mem::take(&mut *r.borrow_mut()));
    let at = dxil.windows(4).position(|w| w == b"BC\xC0\xDE")?;
    reports.into_iter().rev().find(|r| {
        dxil.get(at..at + r.bitcode.0)
            .is_some_and(|b| fnv(b) == r.bitcode.1)
    })
}

/// Whether `m` is in SSA form over the blocks reached from its entry.
pub(crate) fn ssa(m: &Module) -> Result<(), String> {
    if m.blocks.is_empty() {
        return Ok(());
    }
    let tree: Tree = m.dominator_tree();
    let n = m.blocks.len();
    // Dominance by the tree's preorder and postorder numbers.
    let (mut pre, mut post) = (vec![usize::MAX; n], vec![usize::MAX; n]);
    let mut clock = 0;
    let mut stack = vec![(0usize, false)];
    while let Some((b, done)) = stack.pop() {
        if done {
            post[b] = clock;
            clock += 1;
            continue;
        }
        pre[b] = clock;
        clock += 1;
        stack.push((b, true));
        for &c in tree.children[b].iter().rev() {
            stack.push((c, false));
        }
    }
    let reached = |b: usize| pre[b] != usize::MAX;
    // What `Module::write` writes: a value nothing reads is not checked.
    let live = m.live();
    let dominates = |a: usize, b: usize| pre[a] <= pre[b] && post[b] <= post[a];
    // Where each instruction of a reached block is: its block, and its place
    // (joins 0, the body from 1).
    let mut at: HashMap<u32, (usize, usize)> = HashMap::new();
    for b in (0..n).filter(|&b| reached(b)) {
        let blk = &m.blocks[b];
        for &p in &blk.phis {
            if at.insert(p, (b, 0)).is_some() {
                return Err(format!("%{p} is in two places"));
            }
        }
        for (k, &i) in blk.body.iter().enumerate() {
            if at.insert(i, (b, k + 1)).is_some() {
                return Err(format!("%{i} is in two places"));
            }
        }
    }
    let defined_before = |v: V, b: usize, k: usize| -> Result<(), String> {
        let V::Inst(j) = v else { return Ok(()) };
        match at.get(&j) {
            None => Err(format!(
                "block {b} reads %{j}, which no reached block defines"
            )),
            Some(&(bj, kj)) if bj == b && kj < k => Ok(()),
            Some(&(bj, _)) if bj != b && dominates(bj, b) => Ok(()),
            Some(&(bj, kj)) => Err(format!(
                "block {b} (place {k}) reads %{j} of block {bj} (place {kj}), which does not dominate it"
            )),
        }
    };
    for b in (0..n).filter(|&b| reached(b)) {
        let blk = &m.blocks[b];
        for (k, &i) in blk
            .body
            .iter()
            .enumerate()
            .filter(|(_, i)| live[**i as usize])
        {
            let mut err = Ok(());
            for_each_operand(&m.insts[i as usize].op, |v| {
                if err.is_ok() {
                    err = defined_before(v, b, k + 1);
                }
            });
            err?;
        }
        if let Some(Term::CondBr(c, ..)) = blk.term {
            defined_before(c, b, usize::MAX)?;
        }
        // Each edge into the block, once.
        let mut from: Vec<usize> = tree.preds[b].clone();
        from.sort_unstable();
        from.dedup();
        for &p in blk.phis.iter().filter(|p| live[**p as usize]) {
            let Op::Phi(incoming) = &m.insts[p as usize].op else {
                return Err(format!("%{p} among the joins is no join"));
            };
            for &e in &from {
                // An edge through blocks that only branch on, each with one
                // way in, has its value under the block it starts from:
                // `Module::write` folds those blocks away.
                let Some(x) = through(m, &tree.preds, e, |x| incoming.iter().any(|y| y.1 == x))
                else {
                    return Err(format!(
                        "join %{p} of block {b} has no value from block {e}"
                    ));
                };
                for &(v, _) in incoming.iter().filter(|y| y.1 == x) {
                    defined_before(v, x, usize::MAX)?;
                }
            }
        }
    }
    Ok(())
}

/// The block an edge from `e` into a join's block starts from, as
/// `Module::write` sees it: `e`, or while `e` only branches on (no joins,
/// one way in, an unconditional branch), its predecessor; the first for
/// which `has` holds.
fn through(
    m: &Module,
    preds: &[Vec<usize>],
    mut e: usize,
    has: impl Fn(usize) -> bool,
) -> Option<usize> {
    for _ in 0..m.blocks.len() {
        if has(e) {
            return Some(e);
        }
        let blk = &m.blocks[e];
        let mut p = preds[e].clone();
        p.dedup();
        match (&p[..], blk.term) {
            ([q], Some(Term::Br(_))) if blk.phis.is_empty() => e = *q,
            _ => return None,
        }
    }
    None
}

/// A 64-bit mix of `words` under `seed` (splitmix64 steps).
fn hash(seed: u64, words: &[u64]) -> u64 {
    let mut h = seed ^ 0x6A09_E667_F3BC_C908;
    for &w in words {
        h ^= w;
        h = h.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = h;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        h = z ^ (z >> 31);
    }
    h
}

fn name_word(name: &str) -> u64 {
    fnv(name.as_bytes())
}

/// Runs `m` with the made-up inputs of `seed`: its effects in order, and
/// whether it was stopped at [`MAX_BLOCKS`].
pub(crate) fn run(m: &Module, seed: u64) -> (Vec<Event>, bool) {
    let mut trace: Vec<Event> = Vec::new();
    if m.blocks.is_empty() {
        return (trace, false);
    }
    let effects = m.effects();
    // A join nothing reads may lack values (`Module::write` leaves it out).
    let live = m.live();
    let bits = |ty: Ty| match m.types[ty.0 as usize] {
        TypeDef::Int(b) => Some(b),
        _ => None,
    };
    let is_float = |ty: Ty| matches!(m.types[ty.0 as usize], TypeDef::Float);
    let fit = |ty: Ty, x: u64| match m.types[ty.0 as usize] {
        TypeDef::Int(b) => x & mask(b),
        TypeDef::Float => x & 0xFFFF_FFFF,
        _ => x,
    };
    let mut vals: Vec<Option<u64>> = vec![None; m.insts.len()];
    let mut memory: HashMap<u64, u64> = HashMap::new();
    // Bumped by every effect: what reads of memory see.
    let mut writes = 0u64;
    // Bumped by every effect and every block entered: what wave operations
    // see (the lanes running them).
    let mut lanes = 0u64;
    fn constant(m: &Module, c: u32, seed: u64) -> u64 {
        let (ty, k) = &m.consts[c as usize];
        match k {
            Const::Int(x) => match m.types[ty.0 as usize] {
                TypeDef::Int(b) => *x as u64 & mask(b),
                _ => *x as u64,
            },
            Const::Float(b) => u64::from(*b),
            Const::Undef => 0,
            Const::Aggregate(fields) => {
                let f: Vec<u64> = fields.iter().map(|&f| constant(m, f, seed)).collect();
                hash(
                    seed,
                    &[u64::from(ty.0)].into_iter().chain(f).collect::<Vec<_>>(),
                )
            }
        }
    }
    let eval = |vals: &[Option<u64>], v: V| -> Result<u64, String> {
        match v {
            V::Inst(i) => vals[i as usize].ok_or_else(|| format!("%{i} read before it ran")),
            V::Const(c) => Ok(constant(m, c, seed)),
            V::Global(g) => Ok(hash(seed, &[1, u64::from(g)])),
            V::Func(f) => Ok(hash(seed, &[2, u64::from(f)])),
        }
    };
    let fail = |trace: &mut Vec<Event>, why: String| {
        trace.push((format!("error: {why}"), Vec::new()));
    };
    let (mut b, mut from) = (0usize, usize::MAX);
    // The blocks run since the last one that did more than branch on (no
    // joins, an unconditional branch): where a join's value is looked up
    // when the block it came from has none (`through`).
    let mut path: Vec<usize> = Vec::new();
    for _ in 0..MAX_BLOCKS {
        let blk = &m.blocks[b];
        lanes += 1;
        // Joins take their values together, before any is assigned.
        let mut joined = Vec::with_capacity(blk.phis.len());
        for &p in &blk.phis {
            let Op::Phi(incoming) = &m.insts[p as usize].op else {
                fail(&mut trace, format!("%{p} among the joins is no join"));
                return (trace, false);
            };
            let found = path
                .iter()
                .rev()
                .find_map(|&q| incoming.iter().find(|x| x.1 == q));
            let Some(&(v, _)) = found else {
                if !live[p as usize] {
                    joined.push((p, None));
                    continue;
                }
                fail(
                    &mut trace,
                    format!("join %{p} has no value from block {from}"),
                );
                return (trace, false);
            };
            match eval(&vals, v) {
                Ok(x) => joined.push((p, Some(x))),
                Err(_) if !live[p as usize] => joined.push((p, None)),
                Err(e) => {
                    fail(&mut trace, e);
                    return (trace, false);
                }
            }
        }
        for (p, x) in joined {
            vals[p as usize] = x;
        }
        // What `Module::write` writes: an instruction nothing reads that
        // has no effect is not run.
        for &i in blk.body.iter().filter(|i| live[**i as usize]) {
            let inst = &m.insts[i as usize];
            let mut args = Vec::new();
            let mut err = None;
            for_each_operand(&inst.op, |v| match eval(&vals, v) {
                Ok(x) => args.push(x),
                Err(e) => err = err.take().or(Some(e)),
            });
            if let Some(e) = err {
                fail(&mut trace, e);
                return (trace, false);
            }
            let ty = inst.ty;
            let r = match &inst.op {
                Op::Bin(op, ..) => {
                    let (x, y) = (args[0], args[1]);
                    match bits(ty) {
                        Some(w) => {
                            let r = match op {
                                Bin::Add => x.wrapping_add(y),
                                Bin::Sub => x.wrapping_sub(y),
                                Bin::Mul => x.wrapping_mul(y),
                                Bin::UDiv => x.checked_div(y).unwrap_or(0),
                                Bin::SDiv => {
                                    let (sx, sy) = (signed(w, x), signed(w, y));
                                    sx.checked_div(sy).unwrap_or(0) as u64
                                }
                                Bin::URem => x.checked_rem(y).unwrap_or(0),
                                Bin::Shl => {
                                    if y < u64::from(w) {
                                        x << y
                                    } else {
                                        0
                                    }
                                }
                                Bin::LShr => {
                                    if y < u64::from(w) {
                                        x >> y
                                    } else {
                                        0
                                    }
                                }
                                Bin::AShr => (signed(w, x) >> y.min(u64::from(w) - 1)) as u64,
                                Bin::And => x & y,
                                Bin::Or => x | y,
                                Bin::Xor => x ^ y,
                            };
                            r & mask(w)
                        }
                        None if is_float(ty) => {
                            let (x, y) = (f32::from_bits(x as u32), f32::from_bits(y as u32));
                            let r = match op {
                                Bin::Add => x + y,
                                Bin::Sub => x - y,
                                Bin::Mul => x * y,
                                Bin::SDiv => x / y,
                                _ => f32::from_bits(hash(
                                    seed,
                                    &[3, *op as u64, x.to_bits().into(), y.to_bits().into()],
                                ) as u32),
                            };
                            u64::from(r.to_bits())
                        }
                        None => hash(seed, &[4, *op as u64, x, y]),
                    }
                }
                Op::Cmp(p, a, _) => {
                    let (x, y) = (args[0], args[1]);
                    let holds = match bits(m.type_of(*a)) {
                        Some(w) => {
                            let (sx, sy) = (signed(w, x), signed(w, y));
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
                            let (x, y) = (f32::from_bits(x as u32), f32::from_bits(y as u32));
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
                Op::Select(..) => {
                    if args[0] & 1 != 0 {
                        args[1]
                    } else {
                        args[2]
                    }
                }
                Op::Cast(op, x) => {
                    let from_ty = m.type_of(*x);
                    let x = args[0];
                    let f = || f32::from_bits(x as u32);
                    let r = match op {
                        Cast::Trunc | Cast::ZExt | Cast::Bitcast => x,
                        Cast::SExt => signed(bits(from_ty).unwrap_or(64), x) as u64,
                        Cast::FpToUi => f() as u64,
                        Cast::FpToSi => f() as i64 as u64,
                        Cast::UiToFp => u64::from((x as f32).to_bits()),
                        Cast::SiToFp => {
                            u64::from((signed(bits(from_ty).unwrap_or(64), x) as f32).to_bits())
                        }
                    };
                    fit(ty, r)
                }
                Op::Extract(_, n) => fit(ty, hash(seed, &[5, args[0], u64::from(*n)])),
                Op::Gep(t, ..) => {
                    let mut w = vec![6, u64::from(t.0)];
                    w.extend(&args);
                    hash(seed, &w)
                }
                Op::Load(_) => {
                    let p = args[0];
                    let x = memory
                        .get(&p)
                        .copied()
                        .unwrap_or_else(|| hash(seed, &[7, p]));
                    fit(ty, x)
                }
                Op::Store(..) => {
                    memory.insert(args[0], args[1]);
                    trace.push(("store".into(), args.clone()));
                    writes += 1;
                    lanes += 1;
                    0
                }
                Op::AtomicRmw(op, ..) => {
                    let p = args[0];
                    let old = memory
                        .get(&p)
                        .copied()
                        .unwrap_or_else(|| fit(ty, hash(seed, &[7, p])));
                    let new = fit(ty, hash(seed, &[8, *op as u64, old, args[1]]));
                    memory.insert(p, new);
                    trace.push(("atomicrmw".into(), args.clone()));
                    writes += 1;
                    lanes += 1;
                    old
                }
                Op::CmpXchg(..) => {
                    let p = args[0];
                    let old = memory
                        .get(&p)
                        .copied()
                        .unwrap_or_else(|| hash(seed, &[7, p]) & 0xFFFF_FFFF);
                    if old == args[1] {
                        memory.insert(p, args[2]);
                    }
                    trace.push(("cmpxchg".into(), args.clone()));
                    writes += 1;
                    lanes += 1;
                    hash(seed, &[9, old, u64::from(old == args[1])])
                }
                Op::Alloca(_) => hash(seed, &[11, u64::from(i)]),
                Op::Call(f, raw_args) => {
                    let func = &m.funcs[*f as usize];
                    let mut w = vec![10, name_word(&func.name)];
                    w.extend(&args);
                    let eff = match effects[*f as usize] {
                        Effect::Reads
                            if raw_args
                                .get(1)
                                .is_some_and(|h| m.immutable_handles.contains(h)) =>
                        {
                            Effect::Pure
                        }
                        e => e,
                    };
                    match eff {
                        Effect::Pure => {}
                        Effect::Reads => w.push(writes),
                        Effect::Lanes => w.push(lanes),
                        Effect::Writes => {
                            trace.push((func.name.clone(), args.clone()));
                            writes += 1;
                            lanes += 1;
                            w.push(writes);
                        }
                    }
                    fit(ty, hash(seed, &w))
                }
                Op::Phi(_) => {
                    fail(&mut trace, format!("join %{i} in a block's body"));
                    return (trace, false);
                }
            };
            vals[i as usize] = Some(r);
        }
        from = b;
        let passes_on = blk.phis.is_empty() && matches!(blk.term, Some(Term::Br(_)));
        if !passes_on {
            path.clear();
        }
        path.push(b);
        b = match blk.term {
            None => {
                fail(&mut trace, format!("block {b} has no terminator"));
                return (trace, false);
            }
            Some(Term::Ret) => {
                trace.push(("ret".into(), Vec::new()));
                return (trace, false);
            }
            Some(Term::Br(t)) => t,
            Some(Term::CondBr(c, t, f)) => match eval(&vals, c) {
                Ok(x) if x & 1 != 0 => t,
                Ok(_) => f,
                Err(e) => {
                    fail(&mut trace, e);
                    return (trace, false);
                }
            },
        };
    }
    (trace, true)
}

#[cfg(test)]
mod tests {
    use super::super::{ALL, Attr};
    use super::*;

    /// The interpreter tells a program that stores another value from one
    /// that stores the same, and [`ssa`] a read its definition does not
    /// dominate.
    #[test]
    fn the_checks_see_a_changed_effect_and_a_read_out_of_place() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let input = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let store = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        let (zero, one) = (m.i32(0), m.i32(1));
        let x = m.call(b, input, vec![zero, one]);
        let y = m.bin(b, Bin::Add, x, zero);
        let c = m.cmp(b, super::pred::IULT, y, one);
        let (t, f, j) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(c, t, f));
        let in_t = m.bin(t, Bin::Mul, y, y);
        m.call(t, store, vec![in_t, one]);
        m.terminate(t, Term::Br(j));
        m.terminate(f, Term::Br(j));
        m.call(j, store, vec![y, zero]);
        m.terminate(j, Term::Ret);
        assert_eq!(ssa(&m), Ok(()));
        let want: Vec<_> = SEEDS.iter().map(|&s| run(&m, s)).collect();
        let mut opt = m;
        opt.optimise(ALL);
        assert_eq!(ssa(&opt), Ok(()));
        let got: Vec<_> = SEEDS.iter().map(|&s| run(&opt, s)).collect();
        assert_eq!(got, want);
        // A store of another value is seen.
        let Op::Call(_, args) = &mut opt.insts[opt.blocks[j].body[0] as usize].op else {
            panic!("the store")
        };
        args[1] = one;
        let changed: Vec<_> = SEEDS.iter().map(|&s| run(&opt, s)).collect();
        assert_ne!(changed, want);
        // The join block reading the `then` side's value: not dominated.
        let Op::Call(_, args) = &mut opt.insts[opt.blocks[j].body[0] as usize].op else {
            panic!("the store")
        };
        args[1] = in_t;
        assert!(ssa(&opt).is_err());
    }
}
