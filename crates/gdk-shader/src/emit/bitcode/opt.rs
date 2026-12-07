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
//!
//! Which passes run is `emit::Options::shader_clean`
//! (`PALMERA_SHADER_CLEAN=1`, `PALMERA_SHADER_CLEAN_PASSES`), part of the
//! translation and so of the shader cache's key; off by default, and then
//! [`Module::optimise`] is never called.
//!
//! Mac: ported from staged-copy (upstream), `emit/bitcode/opt.rs`. Left out
//! of the port: his `FIRST` bit (a change to his `lower.rs`, not a pass over
//! the module); his `Usage` (the flags a module declares follow what
//! `Module::uses` finds in what `Module::write` writes, here as before); and
//! his removal of unused declarations and constant tables (`Module::write`
//! already leaves them out, so function and global numbers stay as the
//! lowering made them). Added: no facts for the entry block (a branch back to
//! it would otherwise be taken for its only way in).

use std::collections::HashMap;

#[cfg(test)]
pub(crate) mod check;

use super::{
    Attr, Bin, Cast, Const, Func, Module, Op, Term, Ty, TypeDef, V, for_each_operand, pred,
    successors,
};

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
/// The passes over the module.
pub const MODULE: u32 = DEAD | FOLD | REUSE | FACTS | LOADS;
/// Every pass.
pub const ALL: u32 = MODULE;

/// What makes two instructions without an effect the same value.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Key {
    Bin(u8, V, V),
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

/// The comparison with its operands swapped (`a p b` <=> `b swap_pred(p) a`).
fn swap_pred(p: u8) -> u8 {
    match p {
        // Float predicates: bit 1 = GT, bit 2 = LT; swap bits 1 and 2.
        0..=15 => (p & !6) | ((p & 2) << 1) | ((p & 4) >> 1),
        pred::EQ => pred::EQ,
        pred::NE => pred::NE,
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

/// What holds in the block being walked: values that are a known bit there,
/// and comparisons (by their operands) with a known outcome.
#[derive(Default)]
struct Facts {
    bits: HashMap<V, bool>,
    compares: HashMap<(u8, V, V), bool>,
}

/// The facts a block added, to forget when its part of the tree is done.
#[derive(Default)]
struct Learned {
    bits: Vec<V>,
    compares: Vec<(u8, V, V)>,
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
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) | Op::Alloca(v) => *v = f(*v),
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
        // A shader cannot write a constant buffer or resize a resource, and a
        // thread's lane index / wave lane count never changes during execution.
        Some(Attr::ReadOnly)
            if name.starts_with("cbufferLoadLegacy")
                || name.starts_with("getDimensions")
                || name == "waveGetLaneIndex"
                || name == "waveGetLaneCount" =>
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
    pub(crate) fn optimise(&mut self, passes: u32) {
        if passes & (FOLD | REUSE | FACTS | LOADS) != 0 {
            // Values merged in one round can make two joins the same in
            // the next (a loop's registers that only go round), and a
            // branch that goes one way leaves blocks with one way in.
            for _ in 0..6 {
                let mut changed = self.merge(passes);
                if passes & FOLD != 0 {
                    changed |= self.prune();
                    changed |= self.unbox_float_phis();
                }
                if passes & REUSE != 0 {
                    changed |= self.hoist_loop_invariants();
                }
                if !changed {
                    break;
                }
            }
        }
        if passes & DEAD != 0 {
            self.drop_dead();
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
            children,
            preds,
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
            Op::Bin(Bin::Or, a, b) if !holds => {
                self.learn(a, false, facts, learned, depth - 1);
                self.learn(b, false, facts, learned, depth - 1);
            }
            Op::Bin(Bin::Xor, a, b) => {
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k),
                    (Some((1, k)), None) => (b, k),
                    _ => return,
                };
                self.learn(x, holds != (k != 0), facts, learned, depth - 1);
            }
            // The opposite comparison of the same operands.
            Op::Cmp(p, a, b) => {
                let key = (opposite(p), a, b);
                if let std::collections::hash_map::Entry::Vacant(e) = facts.compares.entry(key) {
                    e.insert(!holds);
                    learned.compares.push(key);
                }
            }
            _ => {}
        }
    }

    fn int_bits(&self, ty: Ty) -> Option<u32> {
        match self.types[ty.0 as usize] {
            TypeDef::Int(bits) => Some(bits),
            _ => None,
        }
    }

    /// An integer constant's width and value (the bits of that width).
    fn int_k(&self, v: V) -> Option<(u32, u64)> {
        let V::Const(i) = v else { return None };
        let (ty, Const::Int(x)) = &self.consts[i as usize] else {
            return None;
        };
        let bits = self.int_bits(*ty)?;
        Some((bits, *x as u64 & mask(bits)))
    }

    /// The constant `x` of the integer type `ty`, kept sign-extended as
    /// [`Module::i32`] and [`Module::bool`] keep theirs.
    fn k(&mut self, ty: Ty, bits: u32, x: u64) -> V {
        self.int_const(ty, signed(bits, x & mask(bits)))
    }

    /// The value instruction `i` is known to have without it, if any: a
    /// constant or an earlier value. May instead give `i` simpler operands
    /// (`changed` says so).
    fn simplify(&mut self, i: u32, changed: &mut bool) -> Option<V> {
        let ty = self.insts[i as usize].ty;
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
                if let Some(v) = match (op, ka, kb) {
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
                    (Bin::Sub | Bin::Xor, _, _) if a == b => Some(self.k(ty, bits, 0)),
                    _ => None,
                } {
                    return Some(v);
                }
                // Complement identities: `x & ~x = 0`, `x | ~x = -1`.
                if matches!(op, Bin::And | Bin::Or) {
                    let is_not = |cand: V, other: V| {
                        let V::Inst(j) = cand else { return false };
                        let Op::Bin(Bin::Xor, x, y) = self.insts[j as usize].op else {
                            return false;
                        };
                        (x == other && self.int_k(y).is_some_and(|k| k.1 == all))
                            || (y == other && self.int_k(x).is_some_and(|k| k.1 == all))
                    };
                    if is_not(a, b) || is_not(b, a) {
                        return Some(self.k(ty, bits, if op == Bin::And { 0 } else { all }));
                    }
                }
                // Exact power-of-two strength reductions for unsigned ops.
                if let Some(y) = kb.filter(|&y| y.is_power_of_two() && y > 1) {
                    let shift = y.trailing_zeros();
                    if shift < bits {
                        match op {
                            Bin::UDiv => {
                                let k = self.k(ty, bits, u64::from(shift));
                                self.insts[i as usize].op = Op::Bin(Bin::LShr, a, k);
                                *changed = true;
                                return None;
                            }
                            Bin::URem => {
                                let k = self.k(ty, bits, y - 1);
                                self.insts[i as usize].op = Op::Bin(Bin::And, a, k);
                                *changed = true;
                                return None;
                            }
                            Bin::Mul => {
                                let k = self.k(ty, bits, u64::from(shift));
                                self.insts[i as usize].op = Op::Bin(Bin::Shl, a, k);
                                *changed = true;
                                return None;
                            }
                            _ => {}
                        }
                    }
                }
                if op == Bin::Mul
                    && let Some(x) = ka.filter(|&x| x.is_power_of_two() && x > 1)
                    && x.trailing_zeros() < bits
                {
                    let k = self.k(ty, bits, u64::from(x.trailing_zeros()));
                    self.insts[i as usize].op = Op::Bin(Bin::Shl, b, k);
                    *changed = true;
                    return None;
                }
                // Associative constant folding: `(x op c1) op c2 => x op (c1 op c2)`.
                if matches!(op, Bin::Add | Bin::And | Bin::Or | Bin::Xor) {
                    let (inner_v, c2) = match (ka, kb) {
                        (None, Some(c2)) => (a, c2),
                        (Some(c2), None) => (b, c2),
                        _ => (a, 0),
                    };
                    if (ka.is_some() ^ kb.is_some())
                        && let V::Inst(j) = inner_v
                        && let Op::Bin(op2, x, y) = self.insts[j as usize].op
                        && op2 == op
                    {
                        let inner_pair = match (self.int_k(x), self.int_k(y)) {
                            (None, Some((_, c1))) => Some((x, c1)),
                            (Some((_, c1)), None) => Some((y, c1)),
                            _ => None,
                        };
                        if let Some((base, c1)) = inner_pair {
                            let combined = match op {
                                Bin::Add => c1.wrapping_add(c2) & all,
                                Bin::And => c1 & c2,
                                Bin::Or => c1 | c2,
                                Bin::Xor => c1 ^ c2,
                                _ => unreachable!(),
                            };
                            if matches!(op, Bin::Add | Bin::Or | Bin::Xor) && combined == 0 {
                                return Some(base);
                            }
                            if op == Bin::And && combined == 0 {
                                return Some(self.k(ty, bits, 0));
                            }
                            if op == Bin::Or && combined == all {
                                return Some(self.k(ty, bits, all));
                            }
                            if matches!(op, Bin::And | Bin::Or) && combined == c1 {
                                return Some(inner_v);
                            }
                            let k = self.k(ty, bits, combined);
                            self.insts[i as usize].op = Op::Bin(op, base, k);
                            *changed = true;
                            return None;
                        }
                    }
                }
                // Shift chaining: `(x << k1) << k2`, `(x >>u k1) >>u k2`, and
                // `(x << k) >>u k => x & mask(bits - k)`.
                if matches!(op, Bin::Shl | Bin::LShr)
                    && let Some(k2) = kb
                    && let V::Inst(j) = a
                    && let Op::Bin(op2, base, s1) = self.insts[j as usize].op
                    && let Some((_, k1)) = self.int_k(s1)
                {
                    if op2 == op
                        && let Some(sum) = k1.checked_add(k2)
                        && sum < u64::from(bits)
                    {
                        let k = self.k(ty, bits, sum);
                        self.insts[i as usize].op = Op::Bin(op, base, k);
                        *changed = true;
                        return None;
                    }
                    if op == Bin::LShr && op2 == Bin::Shl && k1 == k2 && k1 < u64::from(bits) {
                        let m = self.k(ty, bits, mask(bits - k1 as u32));
                        self.insts[i as usize].op = Op::Bin(Bin::And, base, m);
                        *changed = true;
                        return None;
                    }
                }
                // Redundant masks on `ZExt`, `LShr`, `Shl`, and `Or(..., Shl)`.
                if op == Bin::And && (ka.is_some() ^ kb.is_some()) {
                    let (val, m) = if let Some(m) = kb { (a, m) } else { (b, ka.unwrap()) };
                    let disjoint_shl = |v: V| -> bool {
                        let V::Inst(s) = v else { return false };
                        let Op::Bin(Bin::Shl, _, sh) = self.insts[s as usize].op else {
                            return false;
                        };
                        self.int_k(sh).is_some_and(|(_, k)| {
                            k < u64::from(bits) && (((all << k) & all) & m) == 0
                        })
                    };
                    if let V::Inst(j) = val {
                        match self.insts[j as usize].op {
                            Op::Cast(Cast::ZExt, src) => {
                                if let Some(src_bits) = self.int_bits(self.type_of(src))
                                    && src_bits < bits
                                {
                                    let low = mask(src_bits);
                                    if m & low == low {
                                        return Some(val);
                                    }
                                    if m & low == 0 {
                                        return Some(self.k(ty, bits, 0));
                                    }
                                }
                            }
                            Op::Bin(Bin::LShr, _, sh) => {
                                if let Some((_, k)) = self.int_k(sh)
                                    && k < u64::from(bits)
                                {
                                    let top = mask(bits - k as u32);
                                    if m & top == top {
                                        return Some(val);
                                    }
                                }
                            }
                            Op::Bin(Bin::Shl, _, sh) => {
                                if let Some((_, k)) = self.int_k(sh)
                                    && k < u64::from(bits)
                                    && (((all << k) & all) & m) == 0
                                {
                                    return Some(self.k(ty, bits, 0));
                                }
                            }
                            Op::Bin(Bin::Or, x, y) => {
                                if disjoint_shl(y) {
                                    let km = self.k(ty, bits, m);
                                    self.insts[i as usize].op = Op::Bin(Bin::And, x, km);
                                    *changed = true;
                                    return None;
                                }
                                if disjoint_shl(x) {
                                    let km = self.k(ty, bits, m);
                                    self.insts[i as usize].op = Op::Bin(Bin::And, y, km);
                                    *changed = true;
                                    return None;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                None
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
                // `i1` comparisons against constants and widened-bit tests.
                if matches!(p, pred::EQ | pred::NE) {
                    let (val, kc) = match (self.int_k(a), self.int_k(b)) {
                        (None, Some((bw, k))) => (a, Some((bw, k))),
                        (Some((bw, k)), None) => (b, Some((bw, k))),
                        _ => (a, None),
                    };
                    if let Some((bw, k)) = kc {
                        let unwrap_bit = |v: V| -> Option<V> {
                            if bw == 1 {
                                return Some(v);
                            }
                            let V::Inst(z) = v else { return None };
                            let Op::Cast(Cast::ZExt, x) = self.insts[z as usize].op else {
                                return None;
                            };
                            (self.type_of(x) == ty).then_some(x)
                        };
                        if let Some(bit) = unwrap_bit(val) {
                            let same = (p == pred::NE && k == 0) || (p == pred::EQ && k == 1);
                            let inv = (p == pred::EQ && k == 0) || (p == pred::NE && k == 1);
                            if same {
                                return Some(bit);
                            }
                            if inv {
                                if let V::Inst(j) = bit
                                    && let Op::Bin(Bin::Xor, x, y) = self.insts[j as usize].op
                                {
                                    if self.int_k(y).is_some_and(|k| k.1 == 1) {
                                        return Some(x);
                                    }
                                    if self.int_k(x).is_some_and(|k| k.1 == 1) {
                                        return Some(y);
                                    }
                                }
                                let t = self.bool(true);
                                self.insts[i as usize].op = Op::Bin(Bin::Xor, bit, t);
                                *changed = true;
                                return None;
                            }
                        }
                    }
                }
                None
            }
            Op::Select(mut c, mut t, mut f) => {
                if let Some((_, c)) = self.int_k(c) {
                    return Some(if c != 0 { t } else { f });
                }
                let mut inner = false;
                // Flip `select(!b, t, f)` -> `select(b, f, t)`.
                if let V::Inst(j) = c
                    && let Op::Bin(Bin::Xor, x, y) = self.insts[j as usize].op
                {
                    if self.int_k(y).is_some_and(|k| k.1 == 1) {
                        (c, t, f, inner) = (x, f, t, true);
                    } else if self.int_k(x).is_some_and(|k| k.1 == 1) {
                        (c, t, f, inner) = (y, f, t, true);
                    }
                }
                // Under the same condition an inner select is one of its
                // operands (two guarded writes of one register in a row).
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
                if self.int_bits(ty) == Some(1) {
                    let kt = self.int_k(t).map(|k| k.1);
                    let kf = self.int_k(f).map(|k| k.1);
                    if kt == Some(1) && kf == Some(0) {
                        return Some(c);
                    }
                    if kt == Some(0) && kf == Some(1) {
                        let one = self.bool(true);
                        self.insts[i as usize].op = Op::Bin(Bin::Xor, c, one);
                        *changed = true;
                        return None;
                    }
                    if kt == Some(1) || t == c {
                        self.insts[i as usize].op = Op::Bin(Bin::Or, c, f);
                        *changed = true;
                        return None;
                    }
                    if kf == Some(0) || f == c {
                        self.insts[i as usize].op = Op::Bin(Bin::And, c, t);
                        *changed = true;
                        return None;
                    }
                }
                if inner {
                    self.insts[i as usize].op = Op::Select(c, t, f);
                    *changed = true;
                }
                None
            }
            Op::Cast(op, x) => {
                let from = self.type_of(x);
                let through = match x {
                    V::Inst(y) => match self.insts[y as usize].op {
                        Op::Cast(op2, z) => Some((op2, z)),
                        _ => None,
                    },
                    _ => None,
                };
                match op {
                    Cast::Bitcast => {
                        if from == ty {
                            return Some(x);
                        }
                        // There and back: the bits are the same.
                        if let Some((Cast::Bitcast, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        // `bitcast(select(c, bitcast(a), b))` -> `select(c, a, cast(b))`
                        // when at least one arm unwraps a bitcast back to `ty`.
                        if let V::Inst(y) = x
                            && let Op::Select(c, t, f) = self.insts[y as usize].op
                        {
                            let to_float = matches!(self.types[ty.0 as usize], TypeDef::Float);
                            let to_i32 = self.int_bits(ty) == Some(32);
                            let unwrap = |m: &mut Self, v: V| -> Option<(V, bool)> {
                                if let V::Inst(k) = v
                                    && let Op::Cast(Cast::Bitcast, z) = m.insts[k as usize].op
                                    && m.type_of(z) == ty
                                {
                                    return Some((z, true));
                                }
                                if let V::Const(k) = v {
                                    let (cty, cval) = m.consts[k as usize].clone();
                                    match cval {
                                        Const::Int(bits)
                                            if to_float && m.int_bits(cty) == Some(32) =>
                                        {
                                            return Some((m.f32(bits as u32), false));
                                        }
                                        Const::Float(bits) if to_i32 => {
                                            return Some((
                                                m.int_const(ty, i64::from(bits as i32)),
                                                false,
                                            ));
                                        }
                                        _ => {}
                                    }
                                }
                                None
                            };
                            if let (Some((nt, dt)), Some((nf, df))) =
                                (unwrap(self, t), unwrap(self, f))
                                && (dt || df)
                            {
                                self.insts[i as usize].op = Op::Select(c, nt, nf);
                                *changed = true;
                                return None;
                            }
                        }
                        let V::Const(c) = x else { return None };
                        let to_float = matches!(self.types[ty.0 as usize], TypeDef::Float);
                        match self.consts[c as usize].1 {
                            Const::Int(bits) if to_float && self.int_bits(from) == Some(32) => {
                                Some(self.f32(bits as u32))
                            }
                            Const::Float(bits) if self.int_bits(ty) == Some(32) => {
                                Some(self.int_const(ty, i64::from(bits as i32)))
                            }
                            _ => None,
                        }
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
                        // Chained same-kind integer casts: `zext(zext(z))` -> `zext(z)`.
                        if let Some((op2, z)) = through
                            && op2 == op
                        {
                            self.insts[i as usize].op = Op::Cast(op, z);
                            *changed = true;
                            return None;
                        }
                        // Truncating a redundant low-bit mask: `trunc(y & mask)` -> `trunc(y)`.
                        if op == Cast::Trunc
                            && let V::Inst(y) = x
                            && let Op::Bin(Bin::And, a, b) = self.insts[y as usize].op
                        {
                            let low = mask(to);
                            let base = if self.int_k(b).is_some_and(|k| k.1 & low == low) {
                                Some(a)
                            } else if self.int_k(a).is_some_and(|k| k.1 & low == low) {
                                Some(b)
                            } else {
                                None
                            };
                            if let Some(base) = base {
                                self.insts[i as usize].op = Op::Cast(Cast::Trunc, base);
                                *changed = true;
                                return None;
                            }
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
                    V::Global(g) if self.globals[g as usize].init.is_some() => Effect::Pure,
                    _ => Effect::Reads,
                }
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => Effect::Writes,
            Op::Phi(_) | Op::Alloca(_) => Effect::Lanes,
            Op::Call(f, args) => {
                let eff = effects[*f as usize];
                if eff == Effect::Reads
                    && args.get(1).is_some_and(|h| self.immutable_handles.contains(h))
                {
                    Effect::Pure
                } else {
                    eff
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
                Key::Bin(*op as u8, a, b)
            }
            Op::Cast(op, v) => Key::Cast(*op as u8, inst.ty, *v),
            Op::Cmp(p, a, b) => {
                if *b < *a {
                    Key::Cmp(swap_pred(*p), *b, *a)
                } else {
                    Key::Cmp(*p, *a, *b)
                }
            }
            Op::Select(c, t, f) => Key::Select(*c, *t, *f),
            Op::Extract(a, n) => Key::Extract(*a, *n),
            Op::Call(f, args) => Key::Call(*f, args.clone()),
            Op::Gep(ty, p, idx) => Key::Gep(*ty, *p, idx.clone()),
            Op::Load(p) => Key::Load(*p),
            _ => return None,
        })
    }

    /// [`FOLD`], [`REUSE`], [`FACTS`] and [`LOADS`]: one walk over the
    /// dominator tree. Returns whether anything changed.
    fn merge(&mut self, passes: u32) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut changed = false;
        // Joins of one value: until none is left (one gone can leave
        // another with one value).
        if passes & FOLD != 0 {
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
        // The reads of the block being walked since its last store.
        let mut read: HashMap<Key, V> = HashMap::new();
        let mut facts = Facts::default();
        let (yes, no) = (self.bool(true), self.bool(false));
        enum Step {
            Enter(usize),
            Leave(Vec<Key>, Learned),
        }
        let mut steps = vec![Step::Enter(0)];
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
                    continue;
                }
            };
            let mut added = Vec::new();
            // Reached from one block alone, by one side of its branch: the
            // condition is that side's, here and in every block below.
            let mut learned = Learned::default();
            if passes & FACTS != 0
                && b != 0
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
                    && let Some(v) = self.simplify(i, &mut changed)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                let class = self.class(&effects, i);
                if passes & REUSE != 0
                    && class == Effect::Pure
                    && let Some(key) = self.key(i)
                {
                    if let Some(&first) = known.get(&key) {
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                    known.insert(key.clone(), V::Inst(i));
                    added.push(key);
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
                    read.clear();
                }
                kept.push(i);
            }
            self.blocks[b].body = kept;
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                let c = known_bit(&facts, resolve(&repl, c));
                if passes & FOLD != 0
                    && let V::Inst(j) = c
                    && let Op::Bin(Bin::Xor, x, y) = self.insts[j as usize].op
                {
                    if self.int_k(y).is_some_and(|k| k.1 == 1) {
                        self.blocks[b].term = Some(Term::CondBr(x, f, t));
                        changed = true;
                    } else if self.int_k(x).is_some_and(|k| k.1 == 1) {
                        self.blocks[b].term = Some(Term::CondBr(y, f, t));
                        changed = true;
                    } else {
                        self.blocks[b].term = Some(Term::CondBr(c, t, f));
                    }
                } else {
                    self.blocks[b].term = Some(Term::CondBr(c, t, f));
                }
            }
            steps.push(Step::Leave(added, learned));
            for &c in tree.children[b].iter().rev() {
                steps.push(Step::Enter(c));
            }
        }
        if !changed {
            return false;
        }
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

    /// [`REUSE`]: hoists loop-invariant `Effect::Pure` instructions out of
    /// natural loops into an unconditional unique preheader (`pre -> h` via
    /// `Term::Br(h)`), preserving exact execution semantics (no speculative
    /// loads from conditional loop blocks and no execution on 0-trip paths).
    fn hoist_loop_invariants(&mut self) -> bool {
        let n = self.blocks.len();
        if n < 2 {
            return false;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        // DFS entry/exit timestamps on the dominator tree for O(1) dominance queries.
        let mut tin = vec![0u32; n];
        let mut tout = vec![0u32; n];
        let mut timer = 0u32;
        let mut dfs = vec![(0usize, false)];
        while let Some((b, leave)) = dfs.pop() {
            if leave {
                tout[b] = timer;
            } else {
                timer += 1;
                tin[b] = timer;
                dfs.push((b, true));
                for &c in tree.children[b].iter().rev() {
                    dfs.push((c, false));
                }
            }
        }
        let dom = |a: usize, b: usize| tin[a] != 0 && tin[a] <= tin[b] && tout[b] <= tout[a];

        // Map every instruction to its defining block (`usize::MAX` if unreachable).
        let mut def_blk = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                def_blk[i as usize] = b;
            }
        }

        let mut changed = false;
        // Walk innermost loop headers first (reverse dominator order) so
        // invariants hoisted out of an inner loop can continue out of an outer
        // loop in the same pass.
        for &h in tree.order.iter().rev() {
            if h == 0 {
                continue;
            }
            let mut latches = Vec::new();
            let mut entries = Vec::new();
            for &p in &tree.preds[h] {
                if dom(h, p) {
                    latches.push(p);
                } else {
                    entries.push(p);
                }
            }
            if latches.is_empty() || entries.len() != 1 {
                continue;
            }
            let pre = entries[0];
            if !matches!(self.blocks[pre].term, Some(Term::Br(t)) if t == h) {
                continue;
            }
            // Collect natural loop blocks (all blocks reaching a latch without
            // passing through `h`, all dominated by `h`).
            let mut in_loop = vec![false; n];
            in_loop[h] = true;
            let mut work = latches;
            while let Some(b) = work.pop() {
                if !in_loop[b] && dom(h, b) {
                    in_loop[b] = true;
                    for &p in &tree.preds[b] {
                        if !in_loop[p] {
                            work.push(p);
                        }
                    }
                }
            }
            // Process loop blocks in RPO (`tree.order`) so defs precede uses.
            let loop_blocks: Vec<usize> = tree
                .order
                .iter()
                .copied()
                .filter(|&b| in_loop[b])
                .collect();
            for b in loop_blocks {
                let body = std::mem::take(&mut self.blocks[b].body);
                let mut kept = Vec::with_capacity(body.len());
                for i in body {
                    let pure = self.class(&effects, i) == Effect::Pure;
                    // Header `h` always runs on loop entry, so any `Effect::Pure`
                    // instruction (including immutable-handle SRV/CBV loads) is
                    // safe to hoist to `pre`. From conditional loop blocks, only
                    // hoist non-load, non-division pure ops so nothing is read
                    // speculatively.
                    let safe_in_block = pure
                        && (b == h
                            || match &self.insts[i as usize].op {
                                Op::Bin(Bin::UDiv | Bin::URem | Bin::SDiv, _, _) | Op::Load(_) => {
                                    false
                                }
                                Op::Call(f, _) => {
                                    let name = self.funcs[*f as usize]
                                        .name
                                        .strip_prefix("dx.op.")
                                        .unwrap_or(&self.funcs[*f as usize].name);
                                    self.funcs[*f as usize].attr == Some(Attr::ReadNone)
                                        || matches!(
                                            name,
                                            "waveGetLaneIndex" | "waveGetLaneCount"
                                        )
                                        || name.starts_with("getDimensions")
                                }
                                _ => true,
                            });
                    let mut invariant = safe_in_block;
                    if invariant {
                        for_each_operand(&self.insts[i as usize].op, |v| {
                            if let V::Inst(op_i) = v {
                                let d = def_blk[op_i as usize];
                                if d == usize::MAX || !dom(d, pre) {
                                    invariant = false;
                                }
                            }
                        });
                    }
                    if invariant {
                        self.blocks[pre].body.push(i);
                        def_blk[i as usize] = pre;
                        changed = true;
                    } else {
                        kept.push(i);
                    }
                }
                self.blocks[b].body = kept;
            }
        }
        changed
    }

    /// [`FOLD`]: converts `i32` phis whose incoming values are all `bitcast
    /// f32 -> i32`, 32-bit integer constants, or other float phis — and whose
    /// Converts `i32` phis and `i32` selects that strictly carry `f32` bits —
    /// where every value input is `bitcast f32 -> i32`, a 32-bit constant /
    /// undef, or another float carrier, and every user is `bitcast i32 -> f32`
    /// or another float carrier — directly into native `f32` phis and selects.
    /// Handling phis and selects together unboxes guarded writes inside loops
    /// (`select(active, bitcast(f), old_phi)`) in a single fixpoint pass.
    fn unbox_float_phis(&mut self) -> bool {
        let Some(f32_idx) = self
            .types
            .iter()
            .position(|t| matches!(t, TypeDef::Float))
        else {
            return false;
        };
        let f32_ty = Ty(f32_idx as u32);
        let reached = self.reached();
        let mut users: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut candidates: std::collections::HashSet<u32> = std::collections::HashSet::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                if self.int_bits(self.insts[p as usize].ty) == Some(32) {
                    candidates.insert(p);
                }
            }
            for &i in &blk.body {
                if matches!(self.insts[i as usize].op, Op::Select(..))
                    && self.int_bits(self.insts[i as usize].ty) == Some(32)
                {
                    candidates.insert(i);
                }
            }
        }
        if candidates.is_empty() {
            return false;
        }
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(op) = v
                        && candidates.contains(&op)
                    {
                        users.entry(op).or_default().push(i);
                    }
                });
            }
        }
        // Only keep carriers that have at least one user.
        candidates.retain(|p| users.get(p).is_some_and(|u| !u.is_empty()));
        let input_ok = |cands: &std::collections::HashSet<u32>, v: V| -> bool {
            match v {
                V::Inst(k) if cands.contains(&k) => true,
                V::Inst(k) => matches!(
                    self.insts[k as usize].op,
                    Op::Cast(Cast::Bitcast, z) if self.type_of(z) == f32_ty
                ),
                V::Const(c) => matches!(
                    self.consts[c as usize],
                    (ty, Const::Int(_) | Const::Undef) if self.int_bits(ty) == Some(32)
                ),
                _ => false,
            }
        };
        // Fixpoint prune: keep only phis/selects whose value inputs and users
        // are all float bitcasts, 32-bit int constants/undefs, or other kept
        // float carriers.
        loop {
            let mut removed = Vec::new();
            for &p in &candidates {
                let inc_ok = match &self.insts[p as usize].op {
                    Op::Phi(inc) => {
                        !inc.is_empty() && inc.iter().all(|&(v, _)| input_ok(&candidates, v))
                    }
                    Op::Select(_, t, f) => input_ok(&candidates, *t) && input_ok(&candidates, *f),
                    _ => false,
                };
                let users_ok = inc_ok
                    && users.get(&p).is_some_and(|us| {
                        us.iter().all(|&u| {
                            if candidates.contains(&u) {
                                return true;
                            }
                            self.insts[u as usize].ty == f32_ty
                                && matches!(
                                    self.insts[u as usize].op,
                                    Op::Cast(Cast::Bitcast, V::Inst(src)) if src == p
                                )
                        })
                    });
                if !users_ok {
                    removed.push(p);
                }
            }
            if removed.is_empty() {
                break;
            }
            for p in removed {
                candidates.remove(&p);
            }
        }
        if candidates.is_empty() {
            return false;
        }
        // Keep only components that actually touch at least one real `f32`
        // bitcast input or user (never convert pure-constant integer cycles).
        let mut touches_float: std::collections::HashSet<u32> = std::collections::HashSet::new();
        let mut work: Vec<u32> = Vec::new();
        let is_f32_cast_input = |cands: &std::collections::HashSet<u32>, v: V| -> bool {
            matches!(v, V::Inst(k) if !cands.contains(&k))
        };
        for &p in &candidates {
            let has_in = match &self.insts[p as usize].op {
                Op::Phi(inc) => inc.iter().any(|&(v, _)| is_f32_cast_input(&candidates, v)),
                Op::Select(_, t, f) => {
                    is_f32_cast_input(&candidates, *t) || is_f32_cast_input(&candidates, *f)
                }
                _ => false,
            };
            let has_out = users
                .get(&p)
                .is_some_and(|us| us.iter().any(|&u| !candidates.contains(&u)));
            if (has_in || has_out) && touches_float.insert(p) {
                work.push(p);
            }
        }
        while let Some(p) = work.pop() {
            match &self.insts[p as usize].op {
                Op::Phi(inc) => {
                    for &(v, _) in inc {
                        if let V::Inst(k) = v
                            && candidates.contains(&k)
                            && touches_float.insert(k)
                        {
                            work.push(k);
                        }
                    }
                }
                Op::Select(_, t, f) => {
                    for v in [*t, *f] {
                        if let V::Inst(k) = v
                            && candidates.contains(&k)
                            && touches_float.insert(k)
                        {
                            work.push(k);
                        }
                    }
                }
                _ => {}
            }
            if let Some(us) = users.get(&p) {
                for &u in us {
                    if candidates.contains(&u) && touches_float.insert(u) {
                        work.push(u);
                    }
                }
            }
        }
        candidates = touches_float;
        if candidates.is_empty() {
            return false;
        }
        // Rewrite each kept phi/select to `f32` and replace all outgoing
        // `bitcast(carrier -> f32)` users with `carrier` directly.
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut kept_list: Vec<u32> = candidates.iter().copied().collect();
        kept_list.sort_unstable();
        let convert_val = |m: &mut Self, v: V| -> V {
            match v {
                V::Inst(k) if candidates.contains(&k) => v,
                V::Inst(k) => {
                    let Op::Cast(Cast::Bitcast, z) = m.insts[k as usize].op else {
                        unreachable!()
                    };
                    z
                }
                V::Const(c) => match m.consts[c as usize].1 {
                    Const::Int(bits) => m.f32(bits as u32),
                    Const::Undef => m.undef(f32_ty),
                    _ => unreachable!(),
                },
                _ => unreachable!(),
            }
        };
        for p in kept_list {
            let op = self.insts[p as usize].op.clone();
            let new_op = match op {
                Op::Phi(inc) => Op::Phi(
                    inc.into_iter()
                        .map(|(v, from)| (convert_val(self, v), from))
                        .collect(),
                ),
                Op::Select(cond, t, f) => {
                    let nt = convert_val(self, t);
                    let nf = convert_val(self, f);
                    Op::Select(cond, nt, nf)
                }
                _ => continue,
            };
            self.insts[p as usize].ty = f32_ty;
            self.insts[p as usize].op = new_op;
            if let Some(us) = users.get(&p) {
                for &u in us {
                    if !candidates.contains(&u) {
                        repl[u as usize] = Some(V::Inst(p));
                    }
                }
            }
        }
        for blk in &mut self.blocks {
            blk.body.retain(|&i| repl[i as usize].is_none());
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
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
        // Function-local `alloca` slots that are never read (only stored to)
        // have no observable effect; dropping their stores lets `live` drop
        // the `alloca` and any value computed solely to feed those stores.
        let mut alloca_used = vec![false; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in blk.phis.iter().chain(&blk.body) {
                match &self.insts[i as usize].op {
                    Op::Store(_, val) => {
                        if let V::Inst(v) = *val
                            && matches!(self.insts[v as usize].op, Op::Alloca(_))
                        {
                            alloca_used[v as usize] = true;
                        }
                    }
                    op => for_each_operand(op, |v| {
                        if let V::Inst(id) = v
                            && matches!(self.insts[id as usize].op, Op::Alloca(_))
                        {
                            alloca_used[id as usize] = true;
                        }
                    }),
                }
            }
        }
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
                let dead_alloca_store = matches!(
                    self.insts[i as usize].op,
                    Op::Store(V::Inst(a), _)
                        if matches!(self.insts[a as usize].op, Op::Alloca(_))
                            && !alloca_used[a as usize]
                );
                if !dead_alloca_store && self.has_effect(&effects, i) {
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
    }
}

#[cfg(test)]
mod tests {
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
        let Op::Call(f, _) = k.m.insts[k.m.blocks[k.b].body[0] as usize].op else {
            panic!("a call");
        };
        assert_eq!(k.m.funcs[f as usize].name, "dx.op.barrier");
        // Mac: the declarations nothing calls any more are left out when
        // the module is written (`Module::kept`), not here: `main` and the
        // barrier.
        let (_, (_, written)) = k.m.kept(&k.m.plan());
        assert_eq!(written, 2);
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
        assert!(matches!(m.blocks[then].term, Some(Term::Br(t)) if t == deep));
        assert_eq!(stores(&m, meet), [[x, x]]);
        assert!(m.blocks[meet].phis.is_empty());
        assert_eq!(body(&m, never), 0, "emptied: nothing reaches it");
        let Op::Phi(incoming) = &m.insts[m.blocks[join].phis[0] as usize].op else {
            panic!()
        };
        assert_eq!(incoming, &vec![(x, meet), (y, other)]);
        let _ = b;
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
                                    Bin::UDiv if y != 0 => x / y,
                                    Bin::URem if y != 0 => x % y,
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
                            "dx.op.rawBufferLoad.f32" => memory[(a[1] ^ a[2]) as usize % 16],
                            "dx.op.waveReadLaneFirst.i32" => a[0] ^ a[1],
                            "dx.op.waveGetLaneIndex" => 7,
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
    fn strength_reduction_reassociation_and_boolean_cleanups() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
            ..
        } = kit();
        let (i1t, i8t, i32t) = (m.int(1), m.int(8), m.int(32));
        let (k0, k1, k3, k4, k8, k16, kff, kffff) = (
            m.i32(0),
            m.i32(1),
            m.i32(3),
            m.i32(4),
            m.i32(8),
            m.i32(16),
            m.i32(0xFF),
            m.i32(0xFFFF),
        );
        let fty2 = m.func_ty(i32t, vec![i32t, i32t]);
        let input = m.function("dx.op.loadInput.i32", fty2, Some(Attr::ReadNone), false);
        let x = m.call(b, input, vec![k0, k0]);
        let y = m.call(b, input, vec![k0, k1]);
        let _ = reads;

        // Self-cancel: x - x = 0, x ^ x = 0; complement: x & ~x = 0.
        let sub_self = m.bin(b, Bin::Sub, x, x);
        let xor_self = m.bin(b, Bin::Xor, x, x);
        let all = m.i32(u32::MAX);
        let nx = m.bin(b, Bin::Xor, x, all);
        let and_comp = m.bin(b, Bin::And, x, nx);
        let zero_sum = m.bin(b, Bin::Or, sub_self, xor_self);
        let zero_sum = m.bin(b, Bin::Or, zero_sum, and_comp);

        // Associative constant folding + redundant mask after LShr.
        let a1 = m.bin(b, Bin::Add, x, k4);
        let a2 = m.bin(b, Bin::Add, a1, k8); // -> x + 12
        let sh = m.bin(b, Bin::LShr, y, k16);
        let masked_sh = m.bin(b, Bin::And, sh, kffff); // -> sh (redundant mask!)

        // Power-of-two strength reduction: udiv 8 -> lshr 3, urem 16 -> and 15, mul 4 -> shl 2.
        let d = m.bin(b, Bin::UDiv, x, k8);
        let r = m.bin(b, Bin::URem, x, k16);
        let p = m.bin(b, Bin::Mul, x, k4);
        // Shift chaining: (x << 2) << 3 -> x << 5.
        let p2 = m.bin(b, Bin::Shl, p, k3);

        // Canonical cmp CSE: (x < y) reused by (y > x).
        let lt = m.cmp(b, pred::IULT, x, y);
        let gt = m.cmp(b, pred::IUGT, y, x);
        // Double negation + select(!c, t, f) -> select(c, f, t).
        let t = m.bool(true);
        let nlt = m.bin(b, Bin::Xor, lt, t);
        let nnlt = m.bin(b, Bin::Xor, nlt, t); // -> lt
        let sel1 = m.select(b, nlt, x, y);     // -> select(lt, y, x)
        let sel2 = m.select(b, gt, y, x);      // CSEs with sel1!
        let both = m.bin(b, Bin::And, nnlt, gt); // lt & lt -> lt
        let wide = m.cast(b, Cast::ZExt, both, i32t);
        let wide_masked = m.bin(b, Bin::And, wide, k1); // redundant mask on ZExt(i1)

        // Trunc(x & 0xFF) -> Trunc(x).
        let m8 = m.bin(b, Bin::And, x, kff);
        let tr = m.cast(b, Cast::Trunc, m8, i8t);
        let tr32 = m.cast(b, Cast::ZExt, tr, i32t);

        // waveGetLaneIndex is Effect::Pure and CSEs across stores.
        let lane_fn = m.function("dx.op.waveGetLaneIndex", fty2, Some(Attr::ReadOnly), false);
        let l1 = m.call(b, lane_fn, vec![k0, k0]);
        m.call(b, writes, vec![zero_sum, a2]);
        m.call(b, writes, vec![masked_sh, d]);
        m.call(b, writes, vec![r, p2]);
        m.call(b, writes, vec![sel1, sel2]);
        let l2 = m.call(b, lane_fn, vec![k0, k0]);
        m.call(b, writes, vec![wide_masked, tr32]);
        m.call(b, writes, vec![l1, l2]);
        let _ = i1t;
        m.terminate(b, Term::Ret);

        let before = run(&m, &[0x1234_5678, 0x00AB_CDEF]);
        m.optimise(ALL);
        let after = run(&m, &[0x1234_5678, 0x00AB_CDEF]);
        assert_eq!(after, before, "optimised module must preserve exact outputs");

        let st = stores(&m, b);
        assert_eq!(st[0][0], k0, "x-x, x^x, x&~x must fold to 0");
        assert_eq!(st[1][0], sh, "(y >> 16) & 0xFFFF must drop redundant mask");
        assert_eq!(st[3][0], st[3][1], "select(!lt, x, y) must CSE with select(y > x, y, x)");
        assert_eq!(st[5][0], st[5][1], "waveGetLaneIndex must CSE across stores");
        // Verify strength reductions happened.
        let has_udiv_or_urem = m.blocks[b].body.iter().any(|&id| {
            matches!(m.insts[id as usize].op, Op::Bin(Bin::UDiv | Bin::URem, _, _))
        });
        assert!(!has_udiv_or_urem, "power-of-two udiv/urem must be strength-reduced");
        m.write();
    }

    #[test]
    fn immutable_host_srv_reads_reuse_across_stores_and_blocks() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    writes,
                    ..
                },
            then,
            ..
        } = diamond();
        let i32t = m.int(32);
        let fty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let raw_load = m.function("dx.op.rawBufferLoad.f32", fty, Some(Attr::ReadOnly), false);
        let op_k = m.i32(139);
        let imm_h = m.i32(77);
        let mut_h = m.i32(88);
        m.immutable_handles.insert(imm_h);
        let off = m.i32(16);

        let a1 = m.call(b, raw_load, vec![op_k, imm_h, off]);
        let m1 = m.call(b, raw_load, vec![op_k, mut_h, off]);
        m.call(b, writes, vec![a1, m1]);
        // After a store and in a dominated block: immutable handle CSEs, mutable reloads.
        let a2 = m.call(then, raw_load, vec![op_k, imm_h, off]);
        let m2 = m.call(then, raw_load, vec![op_k, mut_h, off]);
        m.call(then, writes, vec![a2, m2]);

        m.optimise(REUSE | DEAD);
        let st_then = stores(&m, then);
        assert_eq!(st_then[0][0], a1, "immutable host SRV load must CSE across stores/blocks");
        assert_ne!(st_then[0][1], m1, "mutable SRV load must NOT CSE across stores/blocks");
        m.write();
    }

    #[test]
    fn bitcast_select_shift_mask_and_licm_preserve_semantics_and_shrink_ir() {
        let Kit {
            mut m,
            b: pre,
            reads,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let f32t = m.float();
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let x = m.call(pre, reads, vec![k0, k0]);
        let y = m.call(pre, reads, vec![k1, k0]);
        let fty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let raw_load = m.function("dx.op.rawBufferLoad.f32", fty, Some(Attr::ReadOnly), false);
        let op_k = m.i32(139);
        let imm_h = m.i32(55);
        m.immutable_handles.insert(imm_h);

        let k4 = m.i32(4);
        let k16 = m.i32(16);
        let kffff = m.i32(0xFFFF);

        // 1. `bitcast(select(c, bitcast(f), i32(0)), f32)` -> `select(c, f, f32(0))`
        let fx = m.cast(pre, Cast::Bitcast, x, f32t);
        let cond = m.cmp(pre, pred::NE, y, k0);
        let ix = m.cast(pre, Cast::Bitcast, fx, i32t);
        let sel_i = m.select(pre, cond, ix, k0);
        let sel_f = m.cast(pre, Cast::Bitcast, sel_i, f32t);
        let out_f = m.cast(pre, Cast::Bitcast, sel_f, i32t);

        // 2. `(x << 16) >>u 16` -> `x & 0xFFFF`, `((x | (y << 16)) & 0xFFFF)` -> `x & 0xFFFF`
        let shl16 = m.bin(pre, Bin::Shl, x, k16);
        let low1 = m.bin(pre, Bin::LShr, shl16, k16);
        let yshl = m.bin(pre, Bin::Shl, y, k16);
        let packed = m.bin(pre, Bin::Or, x, yshl);
        let low2 = m.bin(pre, Bin::And, packed, kffff);
        m.call(pre, writes, vec![out_f, low1]);
        m.call(pre, writes, vec![low2, k0]);

        // 3. Natural loop: `pre -> head -> latch -> head / exit`, with loop-invariant
        // pure arithmetic and an immutable-handle SRV load inside `head`.
        let head = m.new_block();
        let exit = m.new_block();
        m.blocks[pre].term = Some(Term::Br(head));

        let iv = m.phi(head, i32t);
        let inv_mul = m.bin(head, Bin::Add, x, y);
        let inv_load = m.call(head, raw_load, vec![op_k, imm_h, inv_mul]);
        let step_val = m.bin(head, Bin::Add, iv, inv_load);
        m.call(head, writes, vec![step_val, iv]);
        let next = m.bin(head, Bin::Add, iv, k1);
        let more = m.cmp(head, pred::IULT, next, k4);
        m.blocks[head].term = Some(Term::CondBr(more, head, exit));
        m.set_phi(iv, vec![(k0, pre), (next, head)]);
        m.blocks[exit].term = Some(Term::Ret);

        let before = run(&m, &[0x1234_5678, 0x00AB_CDEF]);
        m.optimise(ALL);
        let after = run(&m, &[0x1234_5678, 0x00AB_CDEF]);
        assert_eq!(after, before, "optimised loop/select/mask must match exact outputs");

        // `low1` and `low2` both simplify to `x & 0xFFFF` and CSE.
        let st_pre = stores(&m, pre);
        assert_eq!(st_pre[0][1], st_pre[1][0], "(x<<16)>>16 and (x|(y<<16))&0xFFFF must CSE");
        // Loop-invariant `inv_mul` and `inv_load` must be hoisted from `head` to `pre`.
        let head_has_load = m.blocks[head]
            .body
            .iter()
            .any(|&id| matches!(m.insts[id as usize].op, Op::Call(f, _) if V::Func(f) == raw_load));
        assert!(!head_has_load, "immutable loop-invariant SRV load must hoist to preheader");
        let pre_has_load = m.blocks[pre]
            .body
            .iter()
            .any(|&id| matches!(m.insts[id as usize].op, Op::Call(f, _) if V::Func(f) == raw_load));
        assert!(pre_has_load, "hoisted SRV load must live in preheader");
        m.write();
    }

    #[test]
    fn unbox_float_phis_eliminates_bitcast_wrappers_in_diamond_and_loop() {
        let Kit {
            mut m,
            b: entry,
            reads,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let f32t = m.float();
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k4 = m.i32(4);
        let f_one_bits = m.i32(1.0f32.to_bits());
        let f_one = m.f32(1.0f32.to_bits());

        let x = m.call(entry, reads, vec![k0, k0]);
        let y = m.call(entry, reads, vec![k1, k0]);
        let fx = m.cast(entry, Cast::Bitcast, x, f32t);
        let cond = m.cmp(entry, pred::NE, y, k0);

        // Diamond: `i32` phi merging `bitcast(f32->i32)` and constant `1.0f` bits.
        let then_b = m.new_block();
        let else_b = m.new_block();
        let join = m.new_block();
        m.blocks[entry].term = Some(Term::CondBr(cond, then_b, else_b));
        let fx_plus = m.bin(then_b, Bin::Add, fx, f_one);
        let fx_bits = m.cast(then_b, Cast::Bitcast, fx_plus, i32t);
        m.blocks[then_b].term = Some(Term::Br(join));
        m.blocks[else_b].term = Some(Term::Br(join));

        let dphi = m.phi(join, i32t);
        m.set_phi(dphi, vec![(fx_bits, then_b), (f_one_bits, else_b)]);

        // Loop: `i32` phi initialized from `dphi`, incremented in `f32` each trip.
        let head = m.new_block();
        let exit = m.new_block();
        m.blocks[join].term = Some(Term::Br(head));

        let iv = m.phi(head, i32t);
        let acc = m.phi(head, i32t);
        let acc_f = m.cast(head, Cast::Bitcast, acc, f32t);
        let acc_next_f = m.bin(head, Bin::Add, acc_f, f_one);
        let acc_next_i = m.cast(head, Cast::Bitcast, acc_next_f, i32t);
        let next_iv = m.bin(head, Bin::Add, iv, k1);
        let more = m.cmp(head, pred::IULT, next_iv, k4);
        m.blocks[head].term = Some(Term::CondBr(more, head, exit));
        m.set_phi(iv, vec![(k0, join), (next_iv, head)]);
        m.set_phi(acc, vec![(dphi, join), (acc_next_i, head)]);

        let out_f = m.cast(exit, Cast::Bitcast, acc_next_i, f32t);
        let out_scaled = m.bin(exit, Bin::Mul, out_f, f_one);
        let out_i = m.cast(exit, Cast::Bitcast, out_scaled, i32t);
        m.call(exit, writes, vec![out_i, k0]);
        m.blocks[exit].term = Some(Term::Ret);

        let inputs = [2.5f32.to_bits(), 1];
        let before = run(&m, &inputs);
        m.optimise(ALL);
        let after = run(&m, &inputs);
        assert_eq!(after, before, "unboxed float phis must match exact bit output");

        let V::Inst(dphi_id) = dphi else { unreachable!() };
        let V::Inst(acc_id) = acc else { unreachable!() };
        assert_eq!(m.insts[dphi_id as usize].ty, f32t, "diamond phi must unbox to f32");
        assert_eq!(m.insts[acc_id as usize].ty, f32t, "loop phi must unbox to f32");
        let head_bitcasts = m.blocks[head]
            .body
            .iter()
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Cast(Cast::Bitcast, _)))
            .count();
        assert_eq!(head_bitcasts, 0, "loop body must have zero float/int bitcasts");
        m.write();
    }

    #[test]
    fn unbox_float_carriers_handles_coupled_select_and_phi_in_loop() {
        let Kit {
            mut m,
            b: entry,
            reads,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let f32t = m.float();
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k4 = m.i32(4);
        let f_one = m.f32(1.0f32.to_bits());
        let zero_bits = m.i32(0);

        let x = m.call(entry, reads, vec![k0, k0]);
        let y = m.call(entry, reads, vec![k1, k0]);
        let active = m.cmp(entry, pred::NE, y, k0);
        let head = m.new_block();
        let exit = m.new_block();
        m.blocks[entry].term = Some(Term::Br(head));

        // Guarded-write loop: `i32` phi feeds into `select(active, bitcast(f32->i32), phi)`
        // which feeds back into `phi` — coupled Phi+Select cycle.
        let iv = m.phi(head, i32t);
        let acc = m.phi(head, i32t);
        let acc_f = m.cast(head, Cast::Bitcast, acc, f32t);
        let x_f = m.cast(head, Cast::Bitcast, x, f32t);
        let sum_f = m.bin(head, Bin::Add, acc_f, x_f);
        let sum_i = m.cast(head, Cast::Bitcast, sum_f, i32t);
        let guarded = m.select(head, active, sum_i, acc);
        let next_iv = m.bin(head, Bin::Add, iv, k1);
        let more = m.cmp(head, pred::IULT, next_iv, k4);
        m.blocks[head].term = Some(Term::CondBr(more, head, exit));
        m.set_phi(iv, vec![(k0, entry), (next_iv, head)]);
        m.set_phi(acc, vec![(zero_bits, entry), (guarded, head)]);

        let out_f = m.cast(exit, Cast::Bitcast, guarded, f32t);
        let out_plus = m.bin(exit, Bin::Add, out_f, f_one);
        let out_i = m.cast(exit, Cast::Bitcast, out_plus, i32t);
        m.call(exit, writes, vec![out_i, k0]);
        m.blocks[exit].term = Some(Term::Ret);

        let inputs = [1.5f32.to_bits(), 1];
        let before = run(&m, &inputs);
        m.optimise(ALL);
        let after = run(&m, &inputs);
        assert_eq!(after, before, "coupled phi+select unboxing must be bit-exact");

        let V::Inst(acc_id) = acc else { unreachable!() };
        let V::Inst(sel_id) = guarded else { unreachable!() };
        assert_eq!(m.insts[acc_id as usize].ty, f32t, "loop phi must unbox to f32");
        assert_eq!(m.insts[sel_id as usize].ty, f32t, "guarded select must unbox to f32");
        let head_bitcasts = m.blocks[head]
            .body
            .iter()
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Cast(Cast::Bitcast, _)))
            .count();
        assert_eq!(head_bitcasts, 0, "loop body must have zero float/int bitcasts");
        m.write();
    }

    #[test]
    fn alloca_entry_and_write_only_alloca_dce() {
        let Kit {
            mut m,
            b: entry,
            reads,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let k0 = m.i32(0);
        let k7 = m.i32(7);
        let k9 = m.i32(9);

        let used = m.alloca_entry(i32t);
        let dead = m.alloca_entry(i32t);
        m.store_entry(used, k7);
        m.store_entry(dead, k9);

        let x = m.call(entry, reads, vec![k0, k0]);
        let cond = m.cmp(entry, pred::NE, x, k0);
        let then_b = m.new_block();
        let join = m.new_block();
        m.blocks[entry].term = Some(Term::CondBr(cond, then_b, join));

        m.store(then_b, used, x);
        m.store(then_b, dead, x);
        m.blocks[then_b].term = Some(Term::Br(join));

        let loaded = m.load(join, used);
        m.call(join, writes, vec![loaded, k0]);
        m.blocks[join].term = Some(Term::Ret);

        m.optimise(ALL);

        let V::Inst(used_id) = used else { unreachable!() };
        let V::Inst(dead_id) = dead else { unreachable!() };
        assert!(
            m.blocks[entry].body.contains(&used_id),
            "read alloca must stay live in entry block"
        );
        assert!(
            !m.blocks[entry].body.contains(&dead_id),
            "write-only alloca must be dropped by drop_dead"
        );
        for blk in &m.blocks {
            for &id in &blk.body {
                assert!(
                    !matches!(m.insts[id as usize].op, Op::Store(p, _) if p == dead),
                    "stores to write-only alloca must be dropped"
                );
            }
        }
        m.write();
    }
}
