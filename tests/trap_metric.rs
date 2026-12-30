use shogi33_solver::*;

// Approach 1 (Xiangqi-style maximum checking pattern, layered by
// exit DTM): the trap metric M is the attractor distance in the
// residual graph with the defender's checking moves removed --
// the defender must exit the checking pattern by a non-checking
// move (or lose by continuous-check repetition), so checking
// plies are not counted.
//
// Measured on solved signatures (SSPP, RRGLPP): M is finite
// exactly on perpetual positions (exact WDL) and parity matches,
// but M is NOT a lower bound on exact fresh DTM: history
// shortening means a defender non-checking exit can lose sooner
// than the successor's fresh value, so M exceeds exact DTM on a
// small fraction of roots (RRGLPP: 169/123883, mean gap
// exact-M = 26.6). M == exact on only ~1% of roots, so the
// metric does not shrink the hard set by equality; its uses are
// WDL validation and MTD-f guess seeding.
#[test]
fn trap_metric_wdl_and_parity() {
    for name in ["GGGG", "SSPP", "BGSP", "RRGN"] {
        let sol = solve(material_from_str(name).unwrap());
        let exact = exact_dtm_all(&sol);
        let metric = trap_metric(&sol, None);
        assert_eq!(metric.len(), sol.len(), "{name}");
        let (mut perp, mut equal, mut viol) = (0usize, 0usize, 0usize);
        for i in 0..sol.len() {
            if sol.value[i] == 0 && sol.perpetual[i] != 0 {
                perp += 1;
                assert!(metric[i] >= 0, "{name} perpetual metric finite at {i}");
                assert_eq!(
                    metric[i] % 2 == 1,
                    sol.perpetual[i] == 1,
                    "{name} metric parity at {i}"
                );
                if metric[i] == exact[i] {
                    equal += 1;
                }
                if metric[i] > exact[i] {
                    viol += 1;
                }
            } else {
                assert_eq!(metric[i], -1, "{name} non-perpetual metric at {i}");
            }
        }
        assert!(perp > 0, "{name} has perpetual positions");
        eprintln!("{name} perpetual {perp} metric==exact {equal} metric>exact {viol}");
    }
}
