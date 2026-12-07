//! Console wave64 compute programs whose UAV accesses lean on the console
//! wave's lockstep (hand port of macOS port,
//! , for macOS port).
//!
//! On the console a wave64 runs its 64 lanes together: what one lane stores
//! to a UAV is there for a later load by any lane of the same wave, with no
//! barrier between (the console compiler leaves none out that it needs).
//! Here a group of more than 32 threads is several 32-lane host waves
//! (Apple's SIMD groups, `host_wave32`), which run on their own: a load in
//! one half can come before the other half's store. Programs that read
//! other lanes or share LDS in one wave are already handled
//! (`lower::halves`, `lower::lds_order`); this is the rest: any wave64
//! compute program of more than 32 threads that loads (or runs an atomic on)
//! a UAV after a UAV store (or after an atomic, for a load) with no group
//! barrier between.
//!
//! [`analyze`] finds those programs and where a group barrier (with the UAV
//! fence, `Lower::group_barrier`) orders them: before such a load or atomic
//! in a block every lane of the group runs together ([`super::in_step`]),
//! or at the end of such a block before code only some lanes run that can
//! reach one. A load in divergent code that only divergent code's stores
//! reach since the last barrier has no place for a group barrier: it is
//! counted ([`Order::unordered`]) and left as it was. (The source PR puts a
//! UAV fence alone there; a fence does not make the other host wave wait,
//! so here none is added.) Which addresses are accessed is not looked at:
//! a lane that loads back only what it stored itself counts too, so the
//! programs found are an upper bound on those that race.
//!
//! The count is always made and logged once per translation
//! ([`take_halves_order`], `gdk_gpu`'s "UAV order across 32-lane
//! halves" line); the barriers only with `emit::Options::halves_order`
//! (`PALMERA_HALVES_ORDER=1`, mac).

use super::*;

/// How a program's UAV accesses are ordered across its host waves.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Order {
    /// Group barriers that order it: (block, instruction) to sync before,
    /// the instruction index being the block's length for its end (as
    /// [`super::split_wave_barriers`]).
    pub barriers: Set<(usize, usize)>,
    /// Loads and atomics in divergent code that a store since the last
    /// barrier may precede in the other host wave, with no block every lane
    /// runs together between: no barrier can go there.
    pub unordered: Set<(usize, usize)>,
}

impl Order {
    /// Whether the program has the pattern at all.
    pub(crate) fn needed(&self) -> bool {
        !self.barriers.is_empty() || !self.unordered.is_empty()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Op {
    /// A UAV (or title memory) load.
    Read,
    /// A UAV store.
    Write,
    /// A UAV atomic: a write for loads after it, an access for stores
    /// before it.
    Atomic,
    /// A group barrier the program has (`s_barrier`, or one placed for
    /// LDS).
    Sync,
}

thread_local! {
    /// What the last translation on this thread found
    /// ([`take_halves_order`]): barriers placed, divergent sites.
    static FOUND: std::cell::Cell<Option<[u32; 2]>> = const { std::cell::Cell::new(None) };
}

/// The pattern in the translation this thread made last, since the last
/// call: group barriers that order it and divergent sites left unordered.
/// `None`: no program with the pattern.
pub(crate) fn take_halves_order() -> Option<[u32; 2]> {
    FOUND.take()
}

/// Notes what a translation found, for [`take_halves_order`].
pub(super) fn note(order: Option<&Order>) {
    FOUND.set(order.filter(|o| o.needed()).map(|o| {
        [
            o.barriers.len().try_into().unwrap_or(u32::MAX),
            o.unordered.len().try_into().unwrap_or(u32::MAX),
        ]
    }));
}

/// Whether `x` is a program this is about: a wave64 compute program of
/// more than 32 threads on a host of 32-lane waves.
pub(super) fn applies(x: &Parts) -> bool {
    match x.native.io {
        StageIo::Cs(cs) => {
            x.native.wave64 && x.host_wave32 && cs.threads.iter().product::<u32>() > 32
        }
        _ => false,
    }
}

/// The used-resource entry a descriptor falls in (`Lower::used_kind`, as a
/// free function).
fn used_kind<'a>(
    native: &'a NativeProgram,
    scalar: &HashMap<Site, Address>,
    src: &Source,
) -> Option<&'a UsedResource> {
    if let Source::Phi { args, .. } | Source::Select { args, .. } | Source::Lanes { args, .. } = src
    {
        return used_kind(native, scalar, args.first()?);
    }
    if let Source::LanePhi { args, .. } = src {
        return args.iter().flatten().find_map(|a| used_kind(native, scalar, a));
    }
    if let Source::Built { address, .. } = src {
        let rp = native.layout.get(address.param)?;
        return native
            .used
            .iter()
            .find(|u| u.root == RootType::Descriptor && u.user_data == rp.user_data);
    }
    let (Source::Loaded { load, first } | Source::Fetched { load, first }) = src else {
        return None;
    };
    let a = scalar.get(load)?;
    let rp = native.layout.get(a.param)?;
    if rp.root != RootType::Table {
        return None;
    }
    let dword = (a.offset / 4) + u32::from(*first);
    native
        .used
        .iter()
        .filter(|u| {
            u.root == RootType::Table && u.user_data == rp.user_data && u.table_offset_dwords <= dword
        })
        .max_by_key(|u| u.table_offset_dwords)
}

/// The UAV accesses and barriers of each block, in order.
fn accesses(
    p: &Program,
    native: &NativeProgram,
    res: &Resources,
    syncs: &Set<(usize, usize)>,
) -> Vec<Vec<(usize, Op)>> {
    let scalar: HashMap<Site, Address> = res.scalar.iter().copied().collect();
    let descriptors: HashMap<Site, &Source> = res
        .descriptors
        .iter()
        .filter(|d| d.role != Role::Sampler)
        .map(|d| (d.site, &d.source))
        .collect();
    let uav = |site: Site| {
        descriptors
            .get(&site)
            .and_then(|src| used_kind(native, &scalar, src))
            .is_some_and(|u| u.kind == ResourceType::Uav)
    };
    // Title memory: loads of it may see stores through views.
    let mutable = |site: Site| {
        scalar.get(&site).is_some_and(|a| match a.param {
            CODE => false,
            MEMORY => true,
            param => native.layout.get(param).is_some_and(|rp| {
                native.used.iter().any(|u| {
                    u.root == RootType::Descriptor
                        && u.user_data == rp.user_data
                        && u.kind == ResourceType::Uav
                })
            }),
        })
    };
    p.blocks
        .iter()
        .enumerate()
        .map(|(b, block)| {
            let mut ops = Vec::new();
            for (i, inst) in block.insts.iter().enumerate() {
                if syncs.contains(&(b, i)) {
                    ops.push((i, Op::Sync));
                }
                let name = inst.name();
                let op = match &inst.fields {
                    Fields::Sopp { .. } if name == "s_barrier" => Some(Op::Sync),
                    Fields::Buffer { lds: false, .. } => {
                        if name.contains("store") {
                            Some(Op::Write)
                        } else if name.contains("atomic") {
                            Some(Op::Atomic)
                        } else if (name.starts_with("buffer_load") || name.starts_with("tbuffer_load"))
                            && uav((b, i))
                        {
                            Some(Op::Read)
                        } else {
                            None
                        }
                    }
                    Fields::Image { .. } => {
                        if name.starts_with("image_store") {
                            Some(Op::Write)
                        } else if name.starts_with("image_atomic") {
                            Some(Op::Atomic)
                        } else if name.starts_with("image_load") && uav((b, i)) {
                            Some(Op::Read)
                        } else {
                            None
                        }
                    }
                    Fields::Flat { lds: false, .. } if name.starts_with("global_") => {
                        if name.starts_with("global_load") {
                            mutable((b, i)).then_some(Op::Read)
                        } else if name.starts_with("global_atomic") {
                            Some(Op::Atomic)
                        } else {
                            Some(Op::Write)
                        }
                    }
                    Fields::Smem { .. }
                        if name.starts_with("s_load_dword")
                            && scalar.get(&(b, i)).is_some_and(|a| a.param == MEMORY) =>
                    {
                        Some(Op::Read)
                    }
                    _ => None,
                };
                if let Some(op) = op {
                    ops.push((i, op));
                }
            }
            if syncs.contains(&(b, block.insts.len())) {
                ops.push((block.insts.len(), Op::Sync));
            }
            ops
        })
        .collect()
}

/// UAV accesses since the last group barrier.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Since {
    /// A store.
    written: bool,
    /// An atomic.
    atomic: bool,
}

impl Since {
    fn or(self, o: Since) -> Since {
        Since {
            written: self.written || o.written,
            atomic: self.atomic || o.atomic,
        }
    }

    /// Whether `op` may run before what these did in the other host wave.
    fn stale(self, op: Op) -> bool {
        match op {
            Op::Read => self.written || self.atomic,
            Op::Atomic => self.written,
            Op::Write | Op::Sync => false,
        }
    }

    fn after(self, op: Op) -> Since {
        match op {
            Op::Sync => Since::default(),
            Op::Write => Since {
                written: true,
                ..self
            },
            Op::Atomic => Since {
                atomic: true,
                ..self
            },
            Op::Read => self,
        }
    }
}

/// Where `p` needs group barriers to keep its UAV order across 32-lane host
/// waves (the module notes), given barriers already placed (`syncs`, for
/// LDS: (block, instruction), the block's length for its end). `None`: the
/// program does not have the pattern.
pub(crate) fn analyze(
    p: &Program,
    st: &Structured,
    native: &NativeProgram,
    res: &Resources,
    syncs: &Set<(usize, usize)>,
) -> Option<Order> {
    let ops = accesses(p, native, res, syncs);
    let any = |want: &dyn Fn(Op) -> bool| ops.iter().flatten().any(|&(_, op)| want(op));
    let writes = any(&|op| op == Op::Write);
    if !(writes || any(&|op| op == Op::Atomic))
        || !(any(&|op| op == Op::Read) || writes && any(&|op| op == Op::Atomic))
    {
        return None;
    }
    let n = p.blocks.len();
    // An indirect branch: successors are not known. Every load and every
    // atomic after a store is taken as unordered.
    if p.blocks.iter().any(|b| matches!(b.exit, Exit::Indirect)) {
        let unordered: Set<(usize, usize)> = ops
            .iter()
            .enumerate()
            .flat_map(|(b, o)| o.iter().map(move |&(i, op)| (b, i, op)))
            .filter(|&(_, _, op)| op == Op::Read || op == Op::Atomic && writes)
            .map(|(b, i, _)| (b, i))
            .collect();
        let order = Order {
            barriers: Set::default(),
            unordered,
        };
        return order.needed().then_some(order);
    }
    let step = in_step(p, st);
    let succ = |b: usize| p.blocks[b].exit.successors();
    // For blocks outside the step: whether a load (`.0`), or an atomic
    // (`.1`), is reached from the block's start through such blocks with no
    // barrier first.
    let mut reach = vec![(false, false); n];
    let mut through = vec![false; n];
    for b in (0..n).filter(|&b| !step[b]) {
        let mut synced = false;
        for &(_, op) in &ops[b] {
            match op {
                Op::Sync => {
                    synced = true;
                    break;
                }
                Op::Read => reach[b].0 = true,
                Op::Atomic => reach[b].1 = true,
                Op::Write => {}
            }
        }
        through[b] = !synced;
    }
    loop {
        let mut changed = false;
        for b in (0..n).filter(|&b| !step[b] && through[b]) {
            for t in succ(b) {
                if !step[t] {
                    let r = (reach[b].0 || reach[t].0, reach[b].1 || reach[t].1);
                    changed |= std::mem::replace(&mut reach[b], r) != r;
                }
            }
        }
        if !changed {
            break;
        }
    }
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut out = vec![Since::default(); n];
    loop {
        let mut found = Order::default();
        let mut changed = false;
        for &b in &order {
            let mut since = p.blocks[b]
                .preds
                .iter()
                .fold(Since::default(), |a, &q| a.or(out[q]));
            for &(i, op) in &ops[b] {
                if since.stale(op) {
                    if step[b] {
                        found.barriers.insert((b, i));
                        since = Since::default();
                    } else {
                        found.unordered.insert((b, i));
                    }
                }
                since = since.after(op);
            }
            // Into code only some lanes run that reaches a load (or an
            // atomic, after a store) before any barrier: sync at the end.
            let into = |t: usize| !step[t] && (reach[t].0 || since.written && reach[t].1);
            if step[b] && since.stale(Op::Read) && succ(b).into_iter().any(into) {
                found.barriers.insert((b, p.blocks[b].insts.len()));
                since = Since::default();
            }
            // What reaches a block only grows, so this ends; barriers placed
            // for more than reaches it are still right.
            let since = out[b].or(since);
            changed |= std::mem::replace(&mut out[b], since) != since;
        }
        if !changed {
            return found.needed().then_some(found);
        }
    }
}
