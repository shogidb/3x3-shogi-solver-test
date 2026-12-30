use crate::{
    apply, attack_mask_with_occupancy, canonical_key, cell, cell_kind, cell_owner,
    cell_promoted, file_of, has_legal_move, in_check, in_promotion_zone, is_dead_square,
    is_legal_position, legal_moves, perpetual_dtm_filtered,
    perpetual_dtm_with_mate_dtm_checkpoint, promotable, FilterStats, KeyIndex, Move, Position,
    Solution, GOTE, KING, MATERIAL_CAPS, PAWN, ROOK, SENTE,
};

/// All legal positions `p` with a legal move `p -> pos`
/// (predecessors / unmoves), in the full (non-canonical) space.
///
/// Candidates are constructed by reversing each possible last move
/// (board move with/without capture and promotion, or drop) and
/// then verified by forward legality, so the result is sound by
/// construction; completeness is by case analysis on the last
/// move and is tested exhaustively against forward generation.
/// This enables sparse reverse propagation from a small set of
/// positions without building a reverse edge list for the whole
/// space (482M edges for the largest 6-piece signature).
pub fn predecessors(pos: &Position) -> Vec<Position> {
    let mover = 1 - pos.turn;
    let mut out: Vec<Position> = Vec::new();
    let mut seen: std::collections::HashSet<u128> = std::collections::HashSet::new();
    let mut consider = |p: Position, mv: Move, out: &mut Vec<Position>| {
        if !is_legal_position(&p) {
            return;
        }
        // Direct legality of the reversed move (equivalent to
        // `legal_moves(&p).contains(&mv)`, tested exhaustively;
        // much cheaper than generating every move per candidate).
        // King safety of the mover in `pos` follows from `pos`
        // being a legal position (side not to move not in check).
        let legal = match mv.from {
            Some(from) => {
                let c = p.board[from];
                let occupancy = p.occupancy(SENTE) | p.occupancy(GOTE);
                attack_mask_with_occupancy(&p, from, occupancy) & (1 << mv.to) != 0
                    && !(p.board[mv.to] != 0 && cell_kind(p.board[mv.to]) == KING)
                    && {
                        let can_promote = promotable(mv.kind)
                            && !cell_promoted(c)
                            && (in_promotion_zone(mover, from)
                                || in_promotion_zone(mover, mv.to));
                        let must_promote = promotable(mv.kind)
                            && !cell_promoted(c)
                            && is_dead_square(mv.kind, mover, mv.to);
                        if must_promote {
                            mv.promote
                        } else {
                            !mv.promote || can_promote
                        }
                    }
            }
            None => {
                p.board[mv.to] == 0
                    && !is_dead_square(mv.kind, mover, mv.to)
                    && !(mv.kind == PAWN
                        && (0..3).any(|rank| {
                            let c = p.board[rank * 3 + file_of(mv.to) as usize];
                            c != 0
                                && cell_kind(c) == PAWN
                                && cell_owner(c) == mover
                                && !cell_promoted(c)
                        }))
                    && !(mv.kind == PAWN
                        && in_check(pos, pos.turn)
                        && !has_legal_move(pos, 1))
            }
        };
        if !legal {
            return;
        }
        debug_assert_eq!(apply(&p, mv), *pos);
        if seen.insert(p.key()) {
            out.push(p);
        }
    };
    for to in 0..9usize {
        let c = pos.board[to];
        if c == 0 || cell_owner(c) != mover {
            continue;
        }
        let kind = cell_kind(c);
        let promoted = cell_promoted(c);
        if promoted && !promotable(kind) {
            continue;
        }
        // Drop: the piece was in the mover's hand, `to` was empty.
        if !promoted && kind != KING {
            let mut p = *pos;
            p.turn = mover;
            p.board[to] = 0;
            p.hands[mover as usize][(kind - 1) as usize] += 1;
            if p.hands[mover as usize][(kind - 1) as usize]
                <= MATERIAL_CAPS[(kind - 1) as usize]
            {
                consider(p, Move { from: None, to, kind, promote: false }, &mut out);
            }
        }
        // Board move: `from` is empty in `pos`.
        let src_promoted_options: &[bool] = if promoted {
            if promotable(kind) {
                &[true, false]
            } else {
                &[true]
            }
        } else {
            &[false]
        };
        for from in 0..9usize {
            if from == to || pos.board[from] != 0 {
                continue;
            }
            for &src_promoted in src_promoted_options {
                let mv = Move {
                    from: Some(from),
                    to,
                    kind,
                    promote: promoted && !src_promoted,
                };
                // No capture.
                let mut p = *pos;
                p.turn = mover;
                p.board[to] = 0;
                p.board[from] = cell(kind, mover, src_promoted);
                consider(p, mv, &mut out);
                // Capture: the captured piece is in the mover's
                // hand in `pos`, and stood on `to` in `p`.
                for ck in ROOK..=PAWN {
                    if pos.hands[mover as usize][(ck - 1) as usize] == 0 {
                        continue;
                    }
                    for cp in [false, true] {
                        if cp && !promotable(ck) {
                            continue;
                        }
                        let mut p = *pos;
                        p.turn = mover;
                        p.hands[mover as usize][(ck - 1) as usize] -= 1;
                        p.board[to] = cell(ck, pos.turn, cp);
                        p.board[from] = cell(kind, mover, src_promoted);
                        consider(p, mv, &mut out);
                    }
                }
            }
        }
    }
    out
}

/// Exact fresh-position DTM for every decisive position, given
/// exact perpetual DTMs (`perpetual_dtm` output).
///
/// Mate DTM alone is only an upper bound on the fresh value: a
/// mate win may have a move to a perpetual-loss successor that
/// ends the game sooner by continuous check (29,032 such seed
/// positions over the 4- and 5-piece tablebases, gap 2..52
/// plies), and the shortening propagates backwards through mate
/// losses (defender's slowest successor may shorten) and mate
/// wins (a shortened mate-loss successor). The exact DTM D
/// satisfies, for mate positions,
///   win:  D(p) = 1 + min D(q) over losing successors q
///         (mate losses and perpetual losses alike),
///   loss: D(p) = 1 + max D(q) over successors q,
/// and D = perpetual DTM on perpetual positions, -1 on genuine
/// draws. The mate recurrence is exact, not merely a bound:
/// history accumulated inside the mate region consists of
/// mate-classified positions, disjoint from the residual region
/// where repetition can occur, and D strictly decreases along
/// optimal mate-region play, so no repetition can intervene
/// before the game ends; entering the residual region, the extra
/// mate-region history cannot complete a repetition either.
///
/// Computed by sparse reverse propagation from the seed wins
/// (predecessors of perpetual losses), so the cost is
/// proportional to the shortened set, not the whole space.
/// Returns one entry per stored key.
pub fn exact_dtm(solution: &Solution, perpetual_dtm: &[i16]) -> Vec<i16> {
    let n = solution.len();
    let mut exact: Vec<i16> = (0..n)
        .map(|i| match solution.value[i] {
            0 => {
                if solution.perpetual[i] != 0 {
                    perpetual_dtm[i]
                } else {
                    -1
                }
            }
            _ => solution.dtm[i],
        })
        .collect();
    let seeds: Vec<usize> = (0..n)
        .filter(|&i| solution.value[i] == 0 && solution.perpetual[i] == -1)
        .collect();
    exact_dtm_from(solution, &mut exact, &seeds);
    exact
}

/// Incremental G: propagate decreases from `seeds` (perpetual-loss
/// indices whose new, smaller DTM the caller has already stored
/// in `exact`) into mate entries of `exact` in place; returns the
/// mate indices that decreased. Seed completeness rests on: a
/// mate-loss position has no perpetual successor (else the mover
/// would avoid mate), so perpetual-win shortening cannot decrease
/// mate entries except via a shortened perpetual-loss chain --
/// exactly these seeds. Starting from the previous iterate
/// (componentwise >= the new fixed point, since terminals only
/// decrease), the chaotic queue iteration reaches the same fixed
/// point as a full `exact_dtm` recomputation.
fn exact_dtm_from(
    solution: &Solution,
    exact: &mut [i16],
    seeds: &[usize],
) -> Vec<usize> {
    let n = solution.len();
    let mut decreased_mate: Vec<usize> = Vec::new();
    let index = KeyIndex::build_with(n, |i| solution.keys[i]);
    let idx_of = |pos: &Position| -> Option<usize> {
        let key = if solution.canonical {
            canonical_key(pos)
        } else {
            pos.key()
        };
        index
            .get(key, |i| solution.keys[i as usize])
            .map(|i| i as usize)
    };
    // Work queue of positions whose exact DTM just decreased.
    let mut queue: Vec<usize> = Vec::new();
    let mut in_queue = vec![false; n];
    let mut push = |i: usize, queue: &mut Vec<usize>, in_queue: &mut Vec<bool>| {
        if !in_queue[i] {
            in_queue[i] = true;
            queue.push(i);
        }
    };
    // Seeds: mate wins with a faster perpetual-loss successor.
    // `exact[i]` already holds the seed's (new) perpetual DTM.
    for &i in seeds {
        debug_assert!(solution.value[i] == 0 && solution.perpetual[i] == -1);
        let q = Position::from_key(solution.keys[i]);
        let candidate = exact[i] + 1;
        for p in predecessors(&q) {
            if let Some(pi) = idx_of(&p) {
                if solution.value[pi] == 1 && candidate < exact[pi] {
                    exact[pi] = candidate;
                    decreased_mate.push(pi);
                    push(pi, &mut queue, &mut in_queue);
                }
            }
        }
    }
    while let Some(x) = queue.pop() {
        in_queue[x] = false;
        let q = Position::from_key(solution.keys[x]);
        for p in predecessors(&q) {
            let Some(pi) = idx_of(&p) else { continue };
            match solution.value[pi] {
                // Predecessor of a shortened loss may win sooner.
                1 if solution.value[x] == -1 || solution.perpetual[x] == -1 => {
                    let candidate = exact[x] + 1;
                    if candidate < exact[pi] {
                        exact[pi] = candidate;
                        decreased_mate.push(pi);
                        push(pi, &mut queue, &mut in_queue);
                    }
                }
                // Predecessor of a shortened win may lose sooner:
                // recompute the defender's slowest successor.
                -1 if solution.value[x] == 1 => {
                    let worst = legal_moves(&p)
                        .iter()
                        .filter_map(|&mv| idx_of(&apply(&p, mv)))
                        .map(|si| exact[si])
                        .max();
                    if let Some(worst) = worst {
                        let candidate = worst + 1;
                        if candidate < exact[pi] {
                            exact[pi] = candidate;
                            decreased_mate.push(pi);
                            push(pi, &mut queue, &mut in_queue);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    decreased_mate.sort_unstable();
    decreased_mate.dedup();
    decreased_mate
}

/// Exact fresh-position DTM for every decisive position, solving
/// the mutual dependence between perpetual DTMs (whose history
/// search uses mate positions as terminals) and exact mate DTMs
/// (which depend on perpetual DTMs) by monotone decreasing
/// iteration from the mate-DTM upper bounds. Each round can only
/// decrease values, which are bounded below, so this terminates;
/// the iteration is load-bearing, not just insurance: on SSPP
/// the joint iteration shortens 92 positions beyond the first
/// perpetual computation (see tests/exact_dtm.rs), and it is
/// what makes the result exact rather than an upper bound.
pub fn exact_dtm_all(solution: &Solution) -> Vec<i16> {
    let ckpt = std::env::var_os("SH33_PERP_CHECKPOINT").map(std::path::PathBuf::from);
    exact_dtm_all_with_checkpoint(solution, ckpt.as_deref())
}

/// Like `exact_dtm_all`, but the checkpoint path is explicit
/// instead of read from `SH33_PERP_CHECKPOINT` (the test seam;
/// see `perpetual_dtm_with_checkpoint`). Round 1 checkpoints
/// to `checkpoint` itself; later worklist/legacy rounds
/// checkpoint to `<checkpoint>.filtered`, bound by input hash
/// to that round's mate terminals (and changed mask), so a
/// restart mid-round resumes its roots instead of redoing the
/// round. Resume reconstructs the round inputs deterministically
/// from the round-1 checkpoint.
pub fn exact_dtm_all_with_checkpoint(
    solution: &Solution,
    checkpoint: Option<&std::path::Path>,
) -> Vec<i16> {
    if std::env::var_os("SH33_EXACT_DTM_NO_WORKLIST").is_some() {
        return exact_dtm_all_legacy(solution, checkpoint);
    }
    exact_dtm_all_worklist(solution, checkpoint)
}

/// Legacy joint iteration: full F + full G every round until the
/// mate entries stop changing. Kept verbatim behind
/// `SH33_EXACT_DTM_NO_WORKLIST` for same-binary A/B and rollback.
fn filtered_checkpoint_path(
    checkpoint: Option<&std::path::Path>,
) -> Option<std::path::PathBuf> {
    checkpoint.map(|p| std::path::PathBuf::from(format!("{}.filtered", p.display())))
}

pub(crate) fn exact_dtm_all_legacy(
    solution: &Solution,
    checkpoint: Option<&std::path::Path>,
) -> Vec<i16> {
    let mut mate: Option<Vec<i16>> = None;
    let mut round = 0;
    let filtered_ckpt = filtered_checkpoint_path(checkpoint);
    loop {
        round += 1;
        let pdtm = perpetual_dtm_with_mate_dtm_checkpoint(
            solution,
            mate.as_deref(),
            if mate.is_none() {
                checkpoint
            } else {
                filtered_ckpt.as_deref()
            },
        );
        let exact = exact_dtm(solution, &pdtm);
        if let Some(prev) = &mate {
            let changed = prev.iter().zip(&exact).filter(|(a, b)| a != b).count();
            eprintln!("[exact-dtm] round {round} changed {changed}");
        }
        // Perpetual DTMs depend only on mate-position terminals, so
        // once the mate entries stop changing, the next perpetual
        // recomputation would reproduce pdtm exactly and this round
        // is already the fixed point; skip the confirmation round.
        let stable = (0..solution.len()).all(|i| {
            solution.value[i] == 0
                || exact[i] == mate.as_ref().map_or(solution.dtm[i], |m| m[i])
        });
        if stable {
            return exact;
        }
        mate = Some(exact);
    }
}

/// Worklist joint iteration: round 1 is identical to legacy;
/// later rounds recompute only perpetual roots that can reach a
/// mate entry decreased since the previous F call (filtered F)
/// and propagate only from shortened perpetual-loss seeds
/// (incremental G). After each batch `(pdtm, exact)` equals the
/// legacy iteration's next iterate, hence the same fixed point.
/// Early returns: no changed mate entries == legacy stable;
/// perpetual change with no perpetual-loss seed (only
/// perpetual-win shortening) leaves mate entries unchanged under
/// G; seeds with no mate decrease leave the next F input
/// unchanged. All three are the legacy fixed point.
pub(crate) fn exact_dtm_all_worklist(
    solution: &Solution,
    checkpoint: Option<&std::path::Path>,
) -> Vec<i16> {
    let n = solution.len();
    let mut pdtm = perpetual_dtm_with_mate_dtm_checkpoint(solution, None, checkpoint);
    let mut exact = exact_dtm(solution, &pdtm);
    let mut changed = vec![0u64; n.div_ceil(64)];
    let mut any_changed = false;
    for i in 0..n {
        if solution.value[i] != 0 && exact[i] < solution.dtm[i] {
            changed[i >> 6] |= 1 << (i & 63);
            any_changed = true;
        }
    }
    let mut total = FilterStats::default();
    let mut batches = 0usize;
    let filtered_ckpt = filtered_checkpoint_path(checkpoint);
    loop {
        if !any_changed {
            break;
        }
        batches += 1;
        let (updates, stats) = perpetual_dtm_filtered(
            solution,
            Some(&exact),
            Some(&changed),
            filtered_ckpt.as_deref(),
        );
        total.seeds += stats.seeds;
        total.affected += stats.affected;
        total.residual += stats.residual;
        total.roots_computed += stats.roots_computed;
        total.roots_total += stats.roots_total;
        total.valve_tripped += stats.valve_tripped;
        let mut seeds: Vec<usize> = Vec::new();
        let mut any_p_change = false;
        for (i, v) in updates {
            // Monotonicity + parity tripwires (release-active):
            // a violation is the cheapest possible signal of a
            // seed-completeness bug.
            assert!(
                v <= pdtm[i] && (v - pdtm[i]) % 2 == 0,
                "worklist F: root {i} pdtm {} -> {v} not a same-parity decrease",
                pdtm[i]
            );
            if v < pdtm[i] {
                any_p_change = true;
                pdtm[i] = v;
                exact[i] = v;
                if solution.perpetual[i] == -1 {
                    seeds.push(i);
                }
            }
        }
        if !any_p_change || seeds.is_empty() {
            break;
        }
        let decreased_mate = exact_dtm_from(solution, &mut exact, &seeds);
        changed.iter_mut().for_each(|w| *w = 0);
        any_changed = !decreased_mate.is_empty();
        for i in decreased_mate {
            changed[i >> 6] |= 1 << (i & 63);
        }
    }
    // Single summary line, last stderr output of the call, so it
    // survives the conversion chain's tail-3 stderr retention.
    eprintln!(
        "[exact-dtm] worklist batches {batches} seeds {} affected {}/{} roots {}/{} valve {}",
        total.seeds,
        total.affected,
        total.residual,
        total.roots_computed,
        total.roots_total,
        total.valve_tripped
    );
    exact
}

/// Exhaustive exact-DTM verification census over ALL positions:
/// mate positions must satisfy recurrence equality, perpetual
/// positions the fresh-value inequalities (equality need not hold:
/// history shortening), genuine draws must be -1. This is the
/// acceptance check for HASH64-memo conversions (owner-approved
/// 2026-12-31): a 64-bit hash collision corrupting a root value
/// would break parity/bounds/recurrence somewhere in the census.
/// Returns (mate_win, mate_loss, pwin, ploss, draw) counts.
pub fn verify_exact_dtm(sol: &Solution, exact: &[i16]) -> Result<(usize, usize, usize, usize, usize), String> {
    if exact.len() != sol.len() {
        return Err(format!("length {} != positions {}", exact.len(), sol.len()));
    }
    let index = KeyIndex::build_with(sol.keys.len(), |i| sol.keys[i]);
    let (mut mw, mut ml, mut pw, mut pl, mut dr) = (0, 0, 0, 0, 0);
    for i in 0..sol.len() {
        let pos = Position::from_key(sol.keys[i]);
        let succ: Vec<(i8, i8, i16)> = legal_moves(&pos)
            .iter()
            .map(|&mv| {
                let idx = index
                    .get(canonical_key(&apply(&pos, mv)), |j| sol.keys[j as usize])
                    .ok_or_else(|| format!("successor not in space at {}", pos.to_sfen()))?
                    as usize;
                Ok::<_, String>((sol.value[idx], sol.perpetual[idx], exact[idx]))
            })
            .collect::<Result<_, _>>()?;
        let losing = |&(v, p, _): &(i8, i8, i16)| v == -1 || (v == 0 && p == -1);
        let bad = |what: &str| format!("{what} at {} exact={}", pos.to_sfen(), exact[i]);
        match (sol.value[i], sol.perpetual[i]) {
            (1, _) => {
                mw += 1;
                if !(exact[i] >= 1 && exact[i] % 2 == 1 && exact[i] <= sol.dtm[i]) {
                    return Err(bad("mate-win bounds"));
                }
                let best = succ.iter().filter(|&s| losing(s)).map(|s| s.2).min()
                    .ok_or_else(|| bad("mate win w/o losing successor"))?;
                if exact[i] != best + 1 {
                    return Err(bad("mate-win recurrence"));
                }
            }
            (-1, _) => {
                ml += 1;
                if !(exact[i] >= 0 && exact[i] % 2 == 0 && exact[i] <= sol.dtm[i]) {
                    return Err(bad("mate-loss bounds"));
                }
                if sol.dtm[i] == 0 {
                    if exact[i] != 0 {
                        return Err(bad("terminal loss"));
                    }
                } else {
                    let worst = succ.iter().map(|s| s.2).max().unwrap();
                    if exact[i] != worst + 1 {
                        return Err(bad("mate-loss recurrence"));
                    }
                }
            }
            (0, 1) => {
                pw += 1;
                if !(exact[i] >= 1 && exact[i] % 2 == 1) {
                    return Err(bad("pwin parity"));
                }
                if !succ.iter().any(|s| losing(s)) {
                    return Err(bad("pwin w/o losing succ"));
                }
                if !succ.iter().filter(|&s| losing(s)).all(|s| s.2 >= exact[i] - 1) {
                    return Err(bad("pwin has faster losing succ"));
                }
            }
            (0, -1) => {
                pl += 1;
                if !(exact[i] >= 2 && exact[i] % 2 == 0) {
                    return Err(bad("ploss parity/bound"));
                }
                if !succ.iter().all(|s| s.0 == 1 || (s.0 == 0 && s.1 == 1)) {
                    return Err(bad("ploss with non-win succ"));
                }
                if !succ.iter().any(|s| s.2 >= exact[i] - 1) {
                    return Err(bad("ploss with only faster win succ"));
                }
            }
            _ => {
                dr += 1;
                if exact[i] != -1 {
                    return Err(bad("genuine draw"));
                }
            }
        }
    }
    Ok((mw, ml, pw, pl, dr))
}
