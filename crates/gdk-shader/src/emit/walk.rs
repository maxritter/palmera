//! Hand-overs across the 32-lane halves in code only some lanes ran
//! (`Options::halves_walk`, with `Options::halves_exchange`).
//!
//! A console wave64 that runs as two host waves can hand a value across its
//! halves only in a block every lane runs exactly once
//! (`lower::exchange`). The title's tiled sun-shadow programs count lane
//! masks ("does any lane of the wave still need the wide filter?", "did any
//! lane see a caster?") behind their early-out and inside `if` bodies,
//! where the per-lane form sends the lanes outside EXEC round the code. So
//! each half answered for itself: refused, or with half-local reads two
//! answers where the console has one.
//!
//! Here such a program is translated a second way: with the skips around
//! those places left out ([`crate::ir::walk`]), so every lane walks the
//! skipped code, EXEC bit clear, and the places are blocks every lane runs.
//! The second way is taken only if it is the same program for every lane
//! and exact across the halves:
//!
//! 1. Only skips the console takes when no lane of the wave is left
//!    (`s_cbranch_execz`, and the early-out's long form), around a region
//!    with one way in and one way out whose scalars nothing after it reads
//!    (`ir::walk::skip`).
//! 2. A lane outside the EXEC the skip tested does nothing in the region
//!    ([`idle`], checked on the new program's lane masks): no vector
//!    instruction of the region can run in it, and it leaves the region
//!    outside EXEC. Its registers, the memory and the masks it is counted
//!    in are then what they were when it went round.
//! 3. The new program translates with no read across the halves answered
//!    by a half alone (half-local reads off): every such read is handed
//!    over, or was exact before.
//!
//! If any of the three fails the program is translated as before, bit for
//! bit. So is a program that is exact already, and one that reads nothing
//! across its halves where not every lane runs.
//!
//! What it costs the GPU: the walked code's scalar instructions and its
//! unguarded arithmetic run in every lane of the group, where the lanes
//! outside EXEC used to leave. Regions that hold no hand-over are still
//! gone round.
//!
//! The first round opens the places the program as it stands asks for; a
//! hand-over made there can uncover the next (a count that decided a branch
//! around another count), so the rounds repeat a few times.
//!
//! # Whole-wave code
//!
//! Mac (`Options::halves_whole_wave`, off unless asked for;
//! `internal notes`). The console's compiler writes a wave's sum or
//! prefix sum inside an `if` with EXEC set to every lane
//! (`s_or_saveexec_b64 s, -1` ... `s_mov_b64 exec, s`): the lanes outside
//! the `if` run that code too, adding nothing (`v_cndmask_b32` of the saved
//! EXEC gives them 0). The title's ray and shader bin offsets
//! (`a whole-wave binning shader`, `a shader-binning offset shader`) count their
//! packets that way, one bin per lane, and rule 2 refuses them: a lane
//! outside the tested EXEC runs vector code there. With the switch rule 2
//! lets such a lane run vector arithmetic (no memory, no LDS) of the
//! region, where no lane reads what that left in its VGPRs after the region
//! ([`unread_after`]). Why each lane then does what it did on the console:
//!
//! * a console wave with some lane inside ran the region in every lane, the
//!   whole-wave code included: the walked program is that program with a
//!   branch left out that this wave did not take;
//! * a console wave with no lane inside went round the region. Walked, its
//!   lanes run only the region's whole-wave arithmetic (rule 2's other
//!   instructions need a lane inside), which changes their VGPRs and
//!   scalars only: no lane reads those VGPRs after the region before
//!   writing them, and no scalar the region changed is read after it
//!   (rule 1). EXEC leaves as it came (rule 2's last check).
//!
//! What a whole-wave instruction left in a VGPR counts as read where a later
//! instruction names the register as an operand ([`ir::walk::operand_vgprs`]:
//! not the old value a vector write keeps in the lanes it skips), and as
//! gone where an instruction every lane that reaches it runs writes it; a
//! write under a guard ends it only for a later read under the same guard.
//! Over the program's edges and its per-lane form's, so over every way a
//! lane goes.
//!
//! LDS that a group of one console wave shares with no barrier the halves
//! can use (the title's ray budgeting with ray bins,
//! `a wave-compaction compute shader`: threads 0 to 7 clear eight
//! counters, every lane with a ray adds to one, threads 0 to 7 read them;
//! all behind the early-out) asks for its blocks to be opened as a
//! hand-over does (`lower::exchange::want_lds`). In the walked form the
//! accesses are in blocks every lane runs, where `split_wave_barriers`
//! orders them. The form the walk keeps must then order its LDS: it is
//! lowered without the race (`Options::halves_shared_lds`), and only the
//! lowering that finds the places to open may race.
//!
//! The reads across the halves in such code are then handed over where the
//! group runs together (`lower::exchange`): with the switch also in blocks
//! every thread runs as often as every other on a loop's body
//! (`lower::lds_rounds::met_with`), and a first-lane read under a narrowed
//! EXEC (the base the bin's atomic returned) by the console's EXEC as a
//! ballot and that lane's value.
//!
//! # A form opened in part (local fix)
//!
//! All or nothing, one read no hand-over can reach (a count in a loop each
//! host wave goes round for itself, a read in a region rule 2 refuses)
//! leaves the whole program as it was, with half-local reads, also where
//! opening would hand a value over exactly. The common case: one lane
//! (`s_ff1_i32_b64` of EXEC, `v_cmpx_eq` of its id) loads data for the
//! wave in an `if` every lane of a tile runs but those outside the target,
//! and the lanes read its first lane after; the upper half reads its own
//! first lane, which never loaded.
//!
//! With half-local reads, and where the caller allows it
//! (`emit::set_walk_partial`), such a program is opened in part
//! ([`partial`]): only around the reads opening makes exact, and kept only
//! if that hands over a value the halves can hold differently, leaves no
//! read worse than before, and leaves no half-local read in code a lane
//! outside the tested EXEC now walks ([`walked_by_idle`]). Rule 3 above
//! then holds for the walked code; the rest is translated as before. A
//! program with atomics or LDS is not opened in part where the caller asks
//! for the safe kind: a half-local answer beside an exact one could put the
//! slots its threads share in the wrong place.

use super::*;
use crate::gfx10::Fields;
use crate::ir::walk::Skip;
use crate::ir::{EXEC, Reg};
use crate::structure::{Atom, Bool, Map, Structured};

thread_local! {
    /// Local fix: whether the program translated next on this thread may
    /// keep a form opened in part ([`set_walk_partial`]).
    static WALK_PARTIAL: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    /// Local fix: the last translation on this thread kept one.
    static KEPT_PARTIAL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Local fix: whether the program translated next on this thread may keep a
/// form opened in part where no form is exact everywhere ([`partial`]):
/// 0 no; 1 yes; 2 yes if it is safe to ([`partial_safe`]).
pub(super) fn set_walk_partial(mode: u8) {
    WALK_PARTIAL.set(mode);
}

/// Whether a form of `p` opened in part, with half-local reads left where
/// no hand-over can go, can be kept without risk to memory the group's
/// threads share: no atomics (counters, list appends) and no LDS, whose
/// slots a half-local answer beside an exact one would put in the wrong
/// place.
fn partial_safe(p: &ir::Program) -> bool {
    !p.blocks.iter().flat_map(|b| b.insts.iter()).any(|i| {
        let n = i.name();
        n.contains("atomic")
            || matches!(i.fields, Fields::Ds { .. })
                && !n.starts_with("ds_swizzle")
                && !n.contains("permute")
    })
}

/// Whether the last translation on this thread kept a form opened in part;
/// clears it.
pub(super) fn take_kept_partial() -> bool {
    KEPT_PARTIAL.replace(false)
}

/// How often a program is opened further before it is left as it was.
const ROUNDS: usize = 4;

/// A program in another form, with everything the emitter needs of it.
pub(super) struct Form {
    pub p: ir::Program,
    pub st: Structured,
    pub io: io::Io,
    pub res: resource::Resources,
}

/// `input`'s program translated with the skips around its hand-overs left
/// out, if that makes every read across the halves exact (the module
/// notes); `None`: translate it as it is.
pub(super) fn exact(input: &EmitInput<'_>, options: Options) -> Option<HostShader> {
    let native = input.native;
    if !(options.halves_walk
        && options.halves_exchange
        && options.host_wave32
        && native.wave64
        && native.stage == HwStage::Cs)
    {
        return None;
    }
    let start = (input.p, input.st, input.io, input.res);
    let mode = WALK_PARTIAL.get();
    let keep_partial = options.halves_local && (mode == 1 || mode == 2 && partial_safe(input.p));
    let made = open_keeping(native, start, options.halves_whole_wave, keep_partial, |(p, st, io, res), local| {
        let form = EmitInput {
            c: input.c,
            native,
            p,
            st,
            io,
            res,
        };
        // Mac (`whole_wave`): the form the walk keeps (translated without
        // half-local reads) must not leave LDS to race between the halves
        // either; the one that only finds the places to open (with them,
        // never kept) may, so that it gets to every place (the module
        // notes, "Whole-wave code").
        let race = if options.halves_whole_wave && !options.halves_whole_wave_no_lds {
            local
        } else {
            options.halves_shared_lds
        };
        let options = Options {
            halves_local: local,
            halves_shared_lds: race,
            ..options
        };
        emit_form(&form, options, None)
    });
    let (made, partial) = made?;
    KEPT_PARTIAL.set(partial);
    Some(made)
}

/// A program as the stages before the emitter leave it.
pub(super) type Stages<'a> = (
    &'a ir::Program,
    &'a Structured,
    &'a io::Io,
    &'a resource::Resources,
);

/// [`exact`] with the lowering given: `lower` translates a form of the
/// program, with half-local reads (its second argument) or without.
///
/// With `whole_wave` (`Options::halves_whole_wave`) it also opens a region
/// whose whole-wave code runs in lanes outside the tested EXEC ([`idle`]).
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn open<T>(
    native: &NativeProgram,
    start: Stages<'_>,
    whole_wave: bool,
    lower: impl FnMut(Stages<'_>, bool) -> Result<T, ShaderError>,
) -> Option<T> {
    open_keeping(native, start, whole_wave, false, lower).map(|(made, _)| made)
}

/// [`open`]; with `keep_partial` (half-local reads allowed), where no form
/// is exact everywhere, the form [`partial`] opens in part, if any: `true`
/// with it (local fix).
pub(super) fn open_keeping<T>(
    native: &NativeProgram,
    start: Stages<'_>,
    whole_wave: bool,
    keep_partial: bool,
    mut lower: impl FnMut(Stages<'_>, bool) -> Result<T, ShaderError>,
) -> Option<(T, bool)> {
    let mut form: Option<Form> = None;
    // With `keep_partial`: the half-local reads of the program as it stands,
    // and of `form` once it has been lowered with them.
    let mut base: Option<Vec<lower::LocalRead>> = None;
    let mut opened: Option<Vec<lower::LocalRead>> = None;
    for _ in 0..ROUNDS {
        let next = 'next: {
            let cur = match &form {
                Some(f) => (&f.p, &f.st, &f.io, &f.res),
                None => start,
            };
            // Where this form asks for a hand-over and not every lane runs.
            let ((made, wanted), local) =
                lower::half_local_reads(|| lower::exchanges_wanted(|| lower(cur, true)));
            if made.is_err() {
                break 'next None;
            }
            if form.is_none() {
                base = Some(local);
            } else {
                opened = Some(local);
            }
            // Nothing to open, or the program is exact as it stands (what
            // was asked for there is a value nothing ends up needing).
            if form.is_none() && (wanted.is_empty() || lower(cur, false).is_ok()) {
                return None;
            }
            if wanted.is_empty() {
                break 'next None;
            }
            let mut around = vec![false; cur.0.blocks.len()];
            for b in wanted {
                around[b] = true;
            }
            let Some((p, skips)) = ir::walk::walked(cur.0, &around) else {
                break 'next None;
            };
            let Ok(st) = structure::structure(&p) else {
                break 'next None;
            };
            if !idle(&p, &st, &skips, whole_wave) {
                break 'next None;
            }
            let Ok(res) = resource::track(&p, &native.layout, native.stage, Some(&st)) else {
                break 'next None;
            };
            let Ok(io) = io::raise(&p, native) else {
                break 'next None;
            };
            Some(Form { p, st, io, res })
        };
        let Some(next) = next else {
            break;
        };
        if let Ok(made) = lower((&next.p, &next.st, &next.io, &next.res), false) {
            return Some((made, false));
        }
        form = Some(next);
        opened = None;
    }
    if !keep_partial {
        return None;
    }
    let (Some(base), Some(f)) = (base, &form) else {
        return None;
    };
    // The form opened last, lowered with half-local reads where the rounds
    // ran out before it was.
    let full = match opened {
        Some(full) => full,
        None => {
            let (made, full) =
                lower::half_local_reads(|| lower((&f.p, &f.st, &f.io, &f.res), true));
            made.ok()?;
            full
        }
    };
    partial(native, start, whole_wave, &base, &full, &mut lower).map(|made| (made, true))
}

/// Local fix: where no opened form of the program is exact everywhere, the
/// program opened only around the reads opening makes exact, kept if it
/// hands over another lane's value the program as it stands answers by
/// halves, is no worse anywhere, and is exact in all the code it walks.
///
/// `base` and `full` are the half-local reads ([`lower::half_local_reads`])
/// of the program as it stands and of the form [`open`] opened last.
/// Blocks keep their numbers through [`ir::walk::walked`], so the two
/// compare block by block: where `full` has fewer, opening made reads
/// hand-overs. Only the skips around those blocks are left out: a skip
/// whose region holds none only made lanes walk code that still answers by
/// halves, and stays.
///
/// What the opening must buy is a read of another lane's value
/// ([`lower::LocalRead::value`]: a first lane, a lane by number, of a value
/// the halves may hold differently) made exact: the half-local answer to
/// such a read can be wrong in every lane of a half (one lane wrote the
/// value, the other half reads its own first lane, which never did). A
/// half-local mask holds its own half's lanes exactly, and a value every
/// lane holds alike is the same in either half; reads like those made
/// exact are taken along, but are no reason to walk code.
///
/// The form opened that way is kept if, lowered with half-local reads:
///
/// 1. no block has more of them than the program as it stands, and some
///    block fewer reads of another lane's value: every answer is what it
///    was or exact, and one that could be wrong is exact;
/// 2. none is in a block a lane outside the EXEC a left-out skip tested
///    reaches ([`walked_by_idle`]): the code lanes now walk instead of
///    going round is exact across the halves, as [`exact`] asks of all of
///    it. The half-local reads left are in code no lane walks that did not
///    run it before, answered as before.
///
/// Else `None`, and the program is translated as it stands.
fn partial<T>(
    native: &NativeProgram,
    start: Stages<'_>,
    whole_wave: bool,
    base: &[lower::LocalRead],
    full: &[lower::LocalRead],
    lower: &mut impl FnMut(Stages<'_>, bool) -> Result<T, ShaderError>,
) -> Option<T> {
    let n = start.0.blocks.len();
    // Per block: the half-local reads, all or of another lane's value.
    let count = |reads: &[lower::LocalRead], value: bool| {
        let mut c = vec![0usize; n];
        for r in reads.iter().filter(|r| r.value || !value) {
            if let Some(k) = c.get_mut(r.block) {
                *k += 1;
            }
        }
        c
    };
    let (before, values) = (count(base, false), count(base, true));
    let around: Vec<bool> = count(full, false).iter().zip(&before).map(|(a, b)| a < b).collect();
    let value_made = count(full, true).iter().zip(&values).any(|(a, b)| a < b);
    if !value_made {
        return None;
    }
    let (p, skips) = ir::walk::walked(start.0, &around)?;
    let st = structure::structure(&p).ok()?;
    if !idle(&p, &st, &skips, whole_wave) {
        return None;
    }
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).ok()?;
    let io = io::raise(&p, native).ok()?;
    let (made, reads) = lower::half_local_reads(|| lower((&p, &st, &io, &res), true));
    let made = made.ok()?;
    let (now, now_values) = (count(&reads, false), count(&reads, true));
    let walked = walked_by_idle(&p, &st, &skips);
    let better = (0..n).all(|b| now[b] <= before[b]) && (0..n).any(|b| now_values[b] < values[b]);
    let exact_walked = reads.iter().all(|r| !walked.get(r.block).copied().unwrap_or(true));
    (better && exact_walked).then_some(made)
}

/// The blocks of `p` ([`ir::walk::walked`] left `skips` out) that a lane
/// outside the EXEC a left-out skip tested reaches: the code such a lane
/// walks where it went round before. Regions inside one that are still
/// gone round are not walked; a skip whose EXEC is not known as a mask
/// counts all its region.
fn walked_by_idle(p: &ir::Program, st: &Structured, skips: &[Skip]) -> Vec<bool> {
    let mask = |v: ir::Value| {
        let known = st.masks.get(&v).or_else(|| st.other.get(&v));
        known.or_else(|| st.joined.get(&v)).copied()
    };
    let mut walked = vec![false; p.blocks.len()];
    for s in skips {
        let Some(tested) = mask(s.exec) else {
            for (w, i) in walked.iter_mut().zip(&s.inside) {
                *w |= *i;
            }
            continue;
        };
        let joins = inside(p, st, s, tested, &mask);
        for (x, w) in walked.iter_mut().enumerate() {
            if !s.inside[x] || *w {
                continue;
            }
            let mut all = vec![(st.reach[x], true), (tested, false)];
            all.extend(joins.iter().map(|j| (*j, false)));
            *w = st.bools.meet(&all);
        }
    }
    walked
}

/// Whether, in the program `p` that [`ir::walk::walked`] made, a lane
/// outside the EXEC a left-out skip tested does nothing in the skip's
/// region (the module notes, 2).
///
/// A loop in the region joins EXEC at its head, and the join is a mask of
/// its own to the structure pass. Such joins are taken by induction over
/// the lane's steps ([`inside`]): a join holds no lane outside the tested
/// EXEC if no mask it takes in does, the other joins being granted.
///
/// With `whole_wave` (`Options::halves_whole_wave`; the module notes,
/// "Whole-wave code") such a lane may also run vector arithmetic of the
/// region, where nothing after the region reads what it leaves in its
/// VGPRs ([`unread_after`]).
pub(super) fn idle(p: &ir::Program, st: &Structured, skips: &[Skip], whole_wave: bool) -> bool {
    let mask = |v| {
        let known = st.masks.get(&v).or_else(|| st.other.get(&v));
        known.or_else(|| st.joined.get(&v)).copied()
    };
    skips.iter().all(|s| {
        let Some(tested) = mask(s.exec) else {
            return false;
        };
        let joins = inside(p, st, s, tested, &mask);
        // Whether a lane at block `at` can meet `runs` outside that EXEC.
        let outside = |at: usize, runs: Bool| {
            let mut all = vec![(st.reach[at], true), (runs, true), (tested, false)];
            all.extend(joins.iter().map(|j| (*j, false)));
            st.bools.meet(&all)
        };
        // VGPRs whole-wave code of the region writes in such a lane.
        let mut written = Vgprs::default();
        for (x, block) in p.blocks.iter().enumerate().filter(|(x, _)| s.inside[*x]) {
            for (i, inst) in block.insts.iter().enumerate() {
                if matches!(
                    inst.fields,
                    Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. }
                ) {
                    continue;
                }
                if inst.read(Reg::S(EXEC)).is_none() {
                    // (`v_writelane_b32` writes its lane whatever EXEC is)
                    if inst.writes.iter().any(|w| matches!(w.0, Reg::V(_))) {
                        return false;
                    }
                    continue;
                }
                if outside(x, st.guards[x][i].unwrap_or(Bool::TRUE)) {
                    // Only arithmetic: no memory, no LDS.
                    if !(whole_wave && matches!(inst.fields, Fields::Valu(_))) {
                        return false;
                    }
                    for &(reg, _) in &inst.writes {
                        if let Reg::V(v) = reg {
                            written.insert(v);
                        }
                    }
                }
            }
        }
        let unread = written.is_empty()
            || s.join.is_none_or(|j| unread_after(p, st, j, &written));
        unread
            && s.leaves
                .iter()
                .all(|&(x, e)| mask(e).is_some_and(|m| !outside(x, m)))
    })
}

/// The lane-mask joins in the region of `s` (each as its own mask, an
/// [`Atom::Phi`]) that hold no lane outside `tested`: all of them taken to
/// hold first, then those taken out one of whose incoming masks is unknown
/// or can, on its edge and with the others still granted, hold a lane
/// outside `tested`, until none is. What is left holds at every step of a
/// lane: a join's value is one of its incoming masks, made of masks that
/// held it before.
fn inside(
    p: &ir::Program,
    st: &Structured,
    s: &Skip,
    tested: Bool,
    mask: &dyn Fn(ir::Value) -> Option<Bool>,
) -> Vec<Bool> {
    let own = |f: &ir::Phi| {
        mask(f.value).filter(|m| {
            matches!(st.bools.node(*m), Some((Atom::Phi(v), Bool::FALSE, Bool::TRUE)) if v == f.value)
        })
    };
    let mut joins: Vec<(usize, &ir::Phi, Bool)> = (0..p.blocks.len())
        .filter(|b| s.inside[*b])
        .flat_map(|b| p.blocks[b].phis.iter().map(move |f| (b, f)))
        .filter_map(|(b, f)| own(f).map(|m| (b, f, m)))
        .collect();
    loop {
        let granted: Vec<(Bool, bool)> = joins.iter().map(|j| (j.2, false)).collect();
        let holds = |(b, f, _): &(usize, &ir::Phi, Bool)| {
            p.blocks[*b].preds.iter().zip(&f.args).all(|(&q, &a)| {
                mask(a).is_some_and(|m| {
                    let mut all = vec![(st.reach[q], true), (m, true), (tested, false)];
                    all.extend(&granted);
                    !st.bools.meet(&all)
                })
            })
        };
        let kept: Vec<_> = joins.iter().filter(|j| holds(j)).copied().collect();
        if kept.len() == joins.len() {
            return joins.iter().map(|j| j.2).collect();
        }
        joins = kept;
    }
}

/// A set of VGPRs, by number.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Vgprs([u64; 4]);

impl Vgprs {
    fn insert(&mut self, v: u8) {
        self.0[usize::from(v / 64)] |= 1 << (v % 64);
    }

    fn contains(&self, v: u8) -> bool {
        self.0[usize::from(v / 64)] >> (v % 64) & 1 == 1
    }

    fn is_empty(&self) -> bool {
        self.0 == [0; 4]
    }
}

/// Whether no lane reads, from block `join` on, a VGPR of `written` before
/// it writes it again itself (the module notes, "Whole-wave code"): what
/// whole-wave code left there in a lane that went round the region before
/// is never seen. A VGPR is read where an instruction names it as an
/// operand ([`ir::walk::operand_vgprs`]); a lane writes it where an
/// instruction runs in every lane that reaches it (no guard). A guarded
/// write keeps the old value in the lanes it skips, so it ends nothing.
/// Over every edge of the program and of its per-lane form, so over every
/// way a lane can go.
fn unread_after(p: &ir::Program, st: &Structured, join: usize, written: &Vgprs) -> bool {
    use crate::structure::LaneExit;
    let n = p.blocks.len();
    let mut uses = vec![Vgprs::default(); n];
    let mut ends = vec![Vgprs::default(); n];
    for (b, block) in p.blocks.iter().enumerate() {
        // VGPRs last written in this block under a guard, with the guard: a
        // read under the same guard reads what those lanes wrote.
        let mut by: Map<u8, Bool> = Map::default();
        for (i, inst) in block.insts.iter().enumerate() {
            if matches!(
                inst.fields,
                Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. }
            ) {
                continue;
            }
            let Some(operands) = ir::walk::operand_vgprs(inst, p.wave64) else {
                return false;
            };
            let guard = st.guards[b][i].filter(|g| *g != Bool::TRUE);
            for v in operands {
                if !ends[b].contains(v) && (guard.is_none() || by.get(&v) != guard.as_ref()) {
                    uses[b].insert(v);
                }
            }
            for &(reg, _) in &inst.writes {
                if let Reg::V(v) = reg {
                    match guard {
                        None => {
                            ends[b].insert(v);
                            by.remove(&v);
                        }
                        Some(g) => {
                            by.insert(v, g);
                        }
                    }
                }
            }
        }
    }
    let successors = |b: usize| {
        let mut s = p.blocks[b].exit.successors();
        match st.exits.get(b) {
            Some(LaneExit::Jump(t)) => s.push(*t),
            Some(LaneExit::Branch {
                taken, not_taken, ..
            }) => s.extend([*taken, *not_taken]),
            _ => {}
        }
        s
    };
    let mut live = vec![Vgprs::default(); n];
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..n).rev() {
            let mut out = Vgprs::default();
            for t in successors(b) {
                for (o, l) in out.0.iter_mut().zip(live[t].0) {
                    *o |= l;
                }
            }
            let mut inn = Vgprs::default();
            for w in 0..4 {
                inn.0[w] = uses[b].0[w] | out.0[w] & !ends[b].0[w];
            }
            if inn != live[b] {
                live[b] = inn;
                changed = true;
            }
        }
    }
    (0..4).all(|w| live[join].0[w] & written.0[w] == 0)
}
