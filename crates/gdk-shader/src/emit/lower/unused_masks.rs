use super::*;

pub(super) struct MaskUses {
    unused: Set<(Value, usize)>,
    reads: Map<Value, Vec<(usize, usize)>>,
    // Source value -> (destination block, phi value, incoming edge).
    relays: Map<Value, Vec<(usize, Value, usize)>>,
}

/// Incoming SGPR bits that cannot reach an observable use. A same-block
/// AND with EXEC discards the bits of lanes excluded from that edge's EXEC.
/// A conditional vector select reads the predicate bit only in active lanes.
/// A phi that forwards the value also needs it unless the outgoing edge
/// excludes those lanes or that phi itself discards the incoming bits.
impl Lower<'_> {
    pub(super) fn unused_mask_input(&self, block: usize, edge: usize, value: Value) -> bool {
        let uses = self.mask_uses.get_or_init(|| self.mask_uses());
        if uses.unused.contains(&(value, edge)) {
            return true;
        }

        // Keep this particular incoming edge's lane conditions through later
        // joins. A predicate defined inside a loop can change on the next
        // iteration, so only carry conditions fixed for the invocation.
        if uses.reads.contains_key(&value) {
            return false;
        }
        let p = self.x.p;
        let origin = self.lane_edge(p.blocks[block].preds[edge], block);
        let mut checked = Set::default();
        for &(condition, _) in &origin {
            for atom in self.x.st.bools.support(condition) {
                let v = match atom {
                    Atom::Constant(_) => continue,
                    Atom::Lane(v)
                    | Atom::Uniform(v)
                    | Atom::Phi(v)
                    | Atom::Opaque(v)
                    | Atom::Quad(v) => v,
                };
                let defined = self
                    .phi_at
                    .get(&v)
                    .map(|&(b, _)| b)
                    .or_else(|| self.def_site(v).map(|(b, _, _)| b));
                match defined {
                    Some(b) if checked.insert(b) && self.on_cycle(b) => return false,
                    None if !p.inputs.iter().any(|&(_, input)| input == v) => return false,
                    _ => {}
                }
            }
        }

        // Every use reached along a compatible edge needs the value. Following
        // only phi arguments makes this a per-value walk even for cyclic SSA.
        let mut pending = vec![value];
        let mut seen = Set::default();
        while let Some(v) = pending.pop() {
            if !seen.insert(v) {
                continue;
            }
            if uses.reads.contains_key(&v) {
                return false;
            }
            for &(next, result, edge) in uses.relays.get(&v).into_iter().flatten() {
                let mut conditions = self.lane_edge(p.blocks[next].preds[edge], next);
                conditions.extend_from_slice(&origin);
                if self.x.st.bools.meet(&conditions) {
                    pending.push(result);
                }
            }
        }
        true
    }

    fn mask_uses(&self) -> MaskUses {
        let (p, st) = (self.x.p, self.x.st);
        let mut reads: Map<Value, Vec<(usize, usize)>> = Map::default();
        let mut uses: Map<Value, Vec<(usize, Value, usize)>> = Map::default();
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, inst) in block.insts.iter().enumerate() {
                for &(_, value) in &inst.reads {
                    reads.entry(value).or_default().push((b, i));
                }
            }
            for phi in &block.phis {
                for (edge, &arg) in phi.args.iter().enumerate() {
                    uses.entry(arg).or_default().push((b, phi.value, edge));
                }
            }
        }

        let mut unused = Set::default();
        let mut required_by: Map<(Value, usize), Vec<(Value, usize)>> = Map::default();
        let mut regions = Map::default();
        let mut single_visit = |b: usize, end: usize| {
            *regions.entry((b, end)).or_insert_with(|| {
                b <= end
                    && (b + 1..=end).all(|at| {
                        let preds = &p.blocks[at].preds;
                        !preds.is_empty() && preds.iter().all(|&q| b <= q && q < at)
                    })
            })
        };
        let mut cyclic = vec![None; p.blocks.len()];
        for (b, block) in p.blocks.iter().enumerate() {
            for phi in &block.phis {
                if !matches!(phi.reg, Reg::S(s) if s != EXEC && s != EXEC + 1) {
                    continue;
                }
                for (edge, &pred) in block.preds.iter().enumerate() {
                    let input = (phi.value, edge);
                    let excluded = reads.get(&phi.value).into_iter().flatten().all(|&(bb, i)| {
                        let inst = &p.blocks[bb].insts[i];
                        if !filtered_by_exec(inst, phi.value, bb == b) {
                            return false;
                        }
                        if bb != b {
                            // Compare lane facts across blocks only within a single
                            // visit to this join. Reject back edges or outside entries.
                            if !single_visit(b, bb)
                                || *cyclic[b].get_or_insert_with(|| self.on_cycle(b))
                            {
                                return false;
                            }
                        }
                        let Some(exec) = inst.read(Reg::S(EXEC)) else {
                            return false;
                        };
                        let incoming_exec = self
                            .phi_at
                            .get(&exec)
                            .filter(|&&(pb, _)| pb == b)
                            .map_or(exec, |&(_, i)| block.phis[i].args[edge]);
                        let Some(&mask) = st.masks.get(&incoming_exec) else {
                            return false;
                        };
                        let mut lanes = self.lane_edge(pred, b);
                        lanes.push((mask, true));
                        !st.bools.meet(&lanes)
                    });
                    if !excluded {
                        continue;
                    }
                    unused.insert(input);
                    for &(next, value, next_edge) in uses.get(&phi.value).into_iter().flatten() {
                        let via = p.blocks[next].preds[next_edge];
                        if single_visit(b, via)
                            && !*cyclic[b].get_or_insert_with(|| self.on_cycle(b))
                        {
                            let mut lanes = self.lane_edge(pred, b);
                            lanes.extend(self.lane_edge(via, next));
                            if !st.bools.meet(&lanes) {
                                continue;
                            }
                        }
                        required_by
                            .entry((value, next_edge))
                            .or_default()
                            .push(input);
                    }
                }
            }
        }

        // Propagate every observable use backwards, including through
        // cycles. Each removed input enters the worklist once.
        let mut live: Vec<_> = required_by
            .keys()
            .filter(|k| !unused.contains(*k))
            .copied()
            .collect();
        while let Some(edge) = live.pop() {
            for &parent in required_by.get(&edge).into_iter().flatten() {
                if unused.remove(&parent) {
                    live.push(parent);
                }
            }
        }
        MaskUses {
            unused,
            reads,
            relays: uses,
        }
    }
}

/// Whether this instruction can observe the value only in EXEC's active bits.
fn filtered_by_exec(inst: &Inst, value: Value, same_block: bool) -> bool {
    match &inst.fields {
        Fields::Valu(v) if inst.name() == "v_cndmask_b32" => {
            let reads_value = |op: &Operand| {
                matches!(*op, Operand::Scalar { code, .. }
                if inst.read(Reg::S(code)) == Some(value))
            };
            v.sdwa.is_none()
                && v.dpp.is_none()
                && matches!(&v.src[..], [a, b, cond]
                if reads_value(cond) && !reads_value(a) && !reads_value(b))
        }
        Fields::Sop { src, .. } if same_block => {
            let exec_arg = |i| matches!(src.get(i), Some(Operand::Scalar { code: EXEC, .. }));
            match inst.name() {
                "s_and_b32" | "s_nand_b32" => exec_arg(0) || exec_arg(1),
                "s_orn2_b32" => exec_arg(1),
                _ => false,
            }
        }
        _ => false,
    }
}
