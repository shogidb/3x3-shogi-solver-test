use crate::{
    apply, canonical_key, flip_swap, in_check, legal_moves, mirror, rotate_swap, KeyIndex,
    Position, Solution, GOTE, SENTE,
};

/// Approach 1 of the perpetual-DTM research report
/// (~/workspace/research_notes/perpetual-dtm-root-explosion-*):
/// global interleaved retrograde + maximum checking pattern
/// (Fang/Hsu/Hsu for Xiangqi), layered by exit DTM.
///
/// WDL is already exact here (parity-game classification in
/// `classify_perpetual`), so this computes the layered metric
/// only: for a fixed attacker (perpetual winner), delete the
/// defender's checking moves from the residual graph -- in the
/// maximum checking pattern the defender can only avoid losing
/// by checking, and checking forever loses by the
/// continuous-check rule, so the pattern is declared lost at
/// its exit layer. The metric M is the attractor distance in
/// the remaining graph:
///
///   attacker node: M = 1 + min over successors
///   defender node: M = max over *non-checking* successors
///                      (1 + M of successor; 2 if there are none,
///                      the defender must check and then loses)
///
/// with mate positions as terminals at their (exact) DTM + 1.
/// Checking plies are not counted. Measured on solved
/// signatures (tests/trap_metric.rs, RRGLPP): M is finite
/// exactly on perpetual positions and parity matches, but M is
/// not a lower bound on exact fresh DTM (history shortening:
/// a defender exit can lose sooner than the successor's fresh
/// value; M > exact on 169/123883 RRGLPP roots, mean gap
/// exact-M = 26.6, equality on ~1%). So the metric validates
/// WDL and seeds MTD-f guesses; it does not shrink the hard
/// set by equality. Hard-set shrinking is by per-root search
/// budget (easy roots checkpointed, hard roots deferred to
/// the shared history-state graph attractor).
///
/// Returns one entry per stored key: M for perpetual positions,
/// -1 otherwise. `mate_dtm` gives exact mate terminals when
/// available (later exact-DTM rounds); otherwise mate DTM.
pub fn trap_metric(solution: &Solution, mate_dtm: Option<&[i16]>) -> Vec<i16> {
    const INF: i32 = 1_000_000_000;
    let mut out = vec![-1i16; solution.len()];

    // Full (non-canonical) residual positions, as in
    // classify_perpetual / perpetual_dtm_filtered: the checking
    // pattern is about absolute players.
    let mut positions: Vec<Position> = Vec::new();
    let mut pos_index: std::collections::HashMap<u128, u32> = std::collections::HashMap::new();
    for i in 0..solution.len() {
        if solution.value[i] != 0 {
            continue;
        }
        let p = Position::from_key(solution.keys[i]);
        let orbit = if solution.canonical {
            vec![p, mirror(&p), rotate_swap(&p), flip_swap(&p)]
        } else {
            vec![p]
        };
        for q in orbit {
            let qk = q.key();
            if !pos_index.contains_key(&qk) {
                pos_index.insert(qk, positions.len() as u32);
                positions.push(q);
            }
        }
    }
    if positions.is_empty() {
        return out;
    }
    let index = KeyIndex::build_with(solution.len(), |i| solution.keys[i]);
    let classify = |pos: &Position| -> (i8, i16, i8) {
        let key = if solution.canonical {
            canonical_key(pos)
        } else {
            pos.key()
        };
        let idx = index
            .get(key, |i| solution.keys[i as usize])
            .expect("position in solved space") as usize;
        (
            solution.value[idx],
            match mate_dtm {
                Some(d) if solution.value[idx] != 0 => d[idx],
                _ => solution.dtm[idx],
            },
            solution.perpetual[idx],
        )
    };

    for attacker in [SENTE, GOTE] {
        // Nodes: residual positions in this attacker's region.
        let mut node_of: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
        let mut nodes: Vec<u32> = Vec::new(); // residual index
        for (ri, pos) in positions.iter().enumerate() {
            let (_, _, perpetual) = classify(pos);
            if perpetual == 0 {
                continue;
            }
            let winner = if perpetual == 1 { pos.turn } else { 1 - pos.turn };
            if winner != attacker {
                continue;
            }
            node_of.insert(ri as u32, nodes.len() as u32);
            nodes.push(ri as u32);
        }
        let n = nodes.len();
        if n == 0 {
            continue;
        }
        // Successors that count for the metric: all attacker
        // moves, defender non-checking moves only. Terminal
        // payoff folded into `term` (attacker: min, defender:
        // max; defender non-checking escape = INF blocks).
        let mut succ: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut pred: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut term = vec![0i32; n];
        let mut remaining = vec![0u32; n]; // defender internal succs
        let mut blocked = vec![false; n];
        for (id, &ri) in nodes.iter().enumerate() {
            let pos = positions[ri as usize];
            let is_attacker = pos.turn == attacker;
            let mut t = if is_attacker { INF } else { 0 };
            let mut any_counted = false;
            for mv in legal_moves(&pos) {
                let next = apply(&pos, mv);
                let gives_check = in_check(&next, next.turn);
                if !is_attacker && gives_check {
                    continue; // checking pattern: not counted
                }
                any_counted = true;
                let (value, dtm, perpetual) = classify(&next);
                let payoff = if value != 0 {
                    let winner = if value == 1 { next.turn } else { 1 - next.turn };
                    if winner == attacker {
                        dtm as i32 + 1
                    } else {
                        INF
                    }
                } else if perpetual == 0 {
                    INF
                } else {
                    let winner = if perpetual == 1 { next.turn } else { 1 - next.turn };
                    if winner != attacker {
                        INF
                    } else {
                        let nri = pos_index[&next.key()];
                        let nid = node_of[&nri];
                        if !succ[id].contains(&nid) {
                            succ[id].push(nid);
                            pred[nid as usize].push(id as u32);
                        }
                        continue;
                    }
                };
                t = if is_attacker { t.min(payoff) } else { t.max(payoff) };
            }
            if !is_attacker {
                if t >= INF {
                    blocked[id] = true;
                }
                if !any_counted {
                    // Defender must check: loses by repetition;
                    // at least defender move + attacker win.
                    t = t.max(2);
                }
                remaining[id] = succ[id].len() as u32;
            }
            term[id] = t;
        }
        // Attractor layers (Dial buckets; M is small).
        let mut metric = vec![-1i32; n];
        let mut worst = vec![0i32; n];
        let mut layers: Vec<Vec<u32>> = Vec::new();
        let mut push = |layers: &mut Vec<Vec<u32>>, d: i32, id: u32| {
            if d < 0 || d >= INF {
                return;
            }
            let d = d as usize;
            if layers.len() <= d {
                layers.resize(d + 1, Vec::new());
            }
            layers[d].push(id);
        };
        for id in 0..n {
            let pos = positions[nodes[id] as usize];
            if pos.turn == attacker {
                if term[id] < INF {
                    push(&mut layers, term[id], id as u32);
                }
            } else {
                worst[id] = term[id];
                if remaining[id] == 0 && !blocked[id] {
                    push(&mut layers, term[id], id as u32);
                }
            }
        }
        let mut d = 0usize;
        while d < layers.len() {
            let layer = std::mem::take(&mut layers[d]);
            for id in layer {
                let id = id as usize;
                if metric[id] >= 0 {
                    continue;
                }
                metric[id] = d as i32;
                for &p in &pred[id] {
                    let p = p as usize;
                    if metric[p] >= 0 {
                        continue;
                    }
                    let ppos = positions[nodes[p] as usize];
                    if ppos.turn == attacker {
                        push(&mut layers, d as i32 + 1, p as u32);
                    } else if !blocked[p] {
                        worst[p] = worst[p].max(d as i32 + 1);
                        remaining[p] -= 1;
                        if remaining[p] == 0 {
                            push(&mut layers, worst[p], p as u32);
                        }
                    }
                }
            }
            d += 1;
        }
        // Map back to stored keys (canonical root positions).
        for i in 0..solution.len() {
            if solution.value[i] != 0 || solution.perpetual[i] == 0 {
                continue;
            }
            let pos = Position::from_key(solution.keys[i]);
            let root_attacker = if solution.perpetual[i] == 1 {
                pos.turn
            } else {
                1 - pos.turn
            };
            if root_attacker != attacker {
                continue;
            }
            let ri = pos_index[&solution.keys[i]];
            let id = node_of[&ri] as usize;
            assert!(
                metric[id] >= 0,
                "trap metric unresolved at {} (attacker {attacker})",
                pos.to_sfen()
            );
            out[i] = metric[id] as i16;
        }
        // Region graph stats (all moves, incl. defender checks):
        // SCC sizes and branching, to size the history game.
        {
            let mut edges: Vec<Vec<u32>> = vec![Vec::new(); n];
            let (mut atk_out, mut def_check_out, mut def_noncheck_out) = (0usize, 0usize, 0usize);
            let (mut atk_nodes, mut def_nodes) = (0usize, 0usize);
            for (id, &ri) in nodes.iter().enumerate() {
                let pos = positions[ri as usize];
                if pos.turn == attacker {
                    atk_nodes += 1;
                } else {
                    def_nodes += 1;
                }
                for mv in legal_moves(&pos) {
                    let next = apply(&pos, mv);
                    let gives_check = in_check(&next, next.turn);
                    if pos.turn == attacker {
                        atk_out += 1;
                    } else if gives_check {
                        def_check_out += 1;
                    } else {
                        def_noncheck_out += 1;
                    }
                    let (value, _, perpetual) = classify(&next);
                    if value == 0 && perpetual != 0 {
                        let winner = if perpetual == 1 { next.turn } else { 1 - next.turn };
                        if winner == attacker {
                            let nid = node_of[&pos_index[&next.key()]];
                            if !edges[id].contains(&nid) {
                                edges[id].push(nid);
                            }
                        }
                    }
                }
            }
            // Kosaraju SCC sizes.
            let mut radj: Vec<Vec<u32>> = vec![Vec::new(); n];
            for (i, es) in edges.iter().enumerate() {
                for &j in es {
                    radj[j as usize].push(i as u32);
                }
            }
            let mut visited = vec![false; n];
            let mut order: Vec<u32> = Vec::with_capacity(n);
            for s in 0..n as u32 {
                if visited[s as usize] {
                    continue;
                }
                visited[s as usize] = true;
                let mut stack = vec![(s, 0usize)];
                while let Some(&(v, ci)) = stack.last() {
                    if ci < edges[v as usize].len() {
                        stack.last_mut().unwrap().1 += 1;
                        let w = edges[v as usize][ci];
                        if !visited[w as usize] {
                            visited[w as usize] = true;
                            stack.push((w, 0));
                        }
                    } else {
                        order.push(v);
                        stack.pop();
                    }
                }
            }
            let mut assigned = vec![false; n];
            let mut sizes: Vec<usize> = Vec::new();
            for &s in order.iter().rev() {
                if assigned[s as usize] {
                    continue;
                }
                let mut size = 0usize;
                let mut stack = vec![s];
                assigned[s as usize] = true;
                while let Some(v) = stack.pop() {
                    size += 1;
                    for &u in &radj[v as usize] {
                        if !assigned[u as usize] {
                            assigned[u as usize] = true;
                            stack.push(u);
                        }
                    }
                }
                sizes.push(size);
            }
            sizes.sort_unstable_by(|a, b| b.cmp(a));
            eprintln!(
                "[trap-metric] attacker {attacker} nodes {n} (atk {atk_nodes} def {def_nodes}) \
                 atk_out/node {:.2} def_check/node {:.2} def_noncheck/node {:.2} \
                 scc_count {} scc_top {:?}",
                atk_out as f64 / atk_nodes.max(1) as f64,
                def_check_out as f64 / def_nodes.max(1) as f64,
                def_noncheck_out as f64 / def_nodes.max(1) as f64,
                sizes.len(),
                &sizes[..sizes.len().min(8)]
            );
        }
        eprintln!(
            "[trap-metric] attacker {attacker} nodes {n} max {}",
            metric.iter().max().copied().unwrap_or(-1)
        );
    }
    out
}
