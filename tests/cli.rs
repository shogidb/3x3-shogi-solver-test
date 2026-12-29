//! CLI subprocess smoke tests.
//!
//! The production chains invoke the binary, not the library
//! (convert6_chain.py runs `upgrade-tb <in> <tmp>` and parses the
//! `upgraded ... shortened_mate ... max_exact_dtm ...` line;
//! hardest regeneration parses `hardest-tb` JSON). A format or
//! argument regression in src/main.rs would break the chain or,
//! worse, parse wrong numbers into checkpoints. These tests pin
//! the exact output fields for GGGG (10,584 positions, the
//! smallest signature with perpetual win/loss + genuine draws)
//! against results/all-4piece.log and docs/hardest.json.
//!
//! GGGG oracle row: positions 10584, edges 31628, win 4393,
//! loss 6099, draw 17, pwin 51, ploss 24, mate max_dtm 27;
//! v4 exact max DTM 35 (first 35 x1 sfen, second 33 x13),
//! shortened_mate 0.

use std::path::PathBuf;
use std::process::{Command, Output};

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_shogi33-solver"))
        .args(args)
        // Light and deterministic regardless of the host: the
        // conversion chain may be running concurrently.
        .env("SH33_THREADS", "1")
        .output()
        .expect("spawn shogi33-solver")
}

fn stdout(out: &Output) -> String {
    assert!(
        out.status.success(),
        "exit {:?}\nstdout: {}\nstderr: {}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout.clone()).expect("stdout is utf8")
}

/// Whitespace-normalised field check: the report lines pad numbers
/// to fixed widths, so compare token sequences instead of raw text.
fn assert_fields(line: &str, want: &[&str]) {
    let got: Vec<&str> = line.split_whitespace().collect();
    assert_eq!(&got[..want.len()], want, "line: {line}");
}

fn temp_tb(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!("shogi33-cli-{}-{tag}.tb", std::process::id()))
}

#[test]
fn cli_count_and_build_compact_gggg_matches_log() {
    // count_positions has no other oracle coverage.
    let out = stdout(&run(&["count", "GGGG"]));
    assert_fields(
        out.lines().next().unwrap(),
        &["material", "GGGG", "positions", "10584"],
    );

    let v3 = temp_tb("gggg-v3");
    let out = stdout(&run(&["build-compact", "GGGG", v3.to_str().unwrap()]));
    let mut lines = out.lines();
    assert_fields(
        lines.next().unwrap(),
        &[
            "material", "GGGG", "positions", "10584", "edges", "31628", "win", "4393",
            "loss", "6099", "draw", "17", "pwin", "51", "ploss", "24", "max_dtm", "27",
        ],
    );
    assert_eq!(lines.next().unwrap(), format!("saved {}", v3.display()));
    let bytes = std::fs::read(&v3).unwrap();
    std::fs::remove_file(&v3).ok();
    assert_eq!(&bytes[..8], b"SH33C003", "build-compact writes v3 magic");
}

#[test]
fn cli_upgrade_tb_hardest_tb_and_probe_gggg() {
    let v3 = temp_tb("gggg-upgrade-in");
    let v4 = temp_tb("gggg-upgrade-out");
    stdout(&run(&["build-compact", "GGGG", v3.to_str().unwrap()]));

    // The exact line convert6_chain.py parses.
    let out = stdout(&run(&[
        "upgrade-tb",
        v3.to_str().unwrap(),
        v4.to_str().unwrap(),
    ]));
    assert_fields(
        out.lines().next().unwrap(),
        &[
            "upgraded",
            "GGGG",
            "pwin",
            "51",
            "ploss",
            "24",
            "max_perpetual_dtm",
            "35",
            "shortened_mate",
            "0",
            "max_exact_dtm",
            "35",
        ],
    );
    let bytes = std::fs::read(&v4).unwrap();
    assert_eq!(&bytes[..8], b"SH33C004", "upgrade-tb writes v4 magic");
    let loaded = shogi33_solver::Solution::load(&v4).unwrap();
    assert_eq!(loaded.len(), 10_584);
    // v4 counts = mate + perpetual, genuine draws only.
    assert_eq!(loaded.counts(), (4_393 + 51, 6_099 + 24, 17));
    assert_eq!(loaded.perpetual_counts(), (0, 0, 17));
    assert_eq!(loaded.max_dtm(), 35);

    // hardest-tb JSON shape consumed by hardest regeneration,
    // cross-checked against docs/hardest.json GGGG row.
    let out = stdout(&run(&["hardest-tb", v4.to_str().unwrap()]));
    let json = out.trim();
    assert!(json.starts_with("{\"sig\":\"GGGG\",\"max_dtm\":35,"), "{json}");
    assert!(
        json.contains("\"first\":{\"dtm\":35,\"sfens\":[\"gK1/gG1/k2 b G\"]}"),
        "{json}"
    );
    assert!(json.contains("\"second\":{\"dtm\":33,\"sfens\":["), "{json}");
    let second_sfens = json
        .split("\"second\":{\"dtm\":33,\"sfens\":[")
        .nth(1)
        .unwrap()
        .trim_end_matches("}}");
    assert_eq!(second_sfens.matches(" b ").count(), 13, "{json}");

    // probe on the hardest position: ordinary win wording, plies.
    let out = stdout(&run(&["probe", v4.to_str().unwrap(), "gK1/gG1/k2 b G"]));
    let mut lines = out.lines();
    assert_eq!(
        lines.next().unwrap(),
        "gK1/gG1/k2 b G -> sente wins in 35 plies"
    );
    let best = lines.next().unwrap();
    assert!(best.starts_with("best: ") && best.len() > "best: ".len(), "{best}");

    std::fs::remove_file(&v3).ok();
    std::fs::remove_file(&v4).ok();
}

#[test]
fn cli_usage_errors_exit_nonzero() {
    for args in [&[][..], &["no-such-subcommand"][..]] {
        let out = run(args);
        assert_eq!(out.status.code(), Some(2), "args {args:?}");
        assert!(
            String::from_utf8_lossy(&out.stderr).contains("usage:"),
            "args {args:?} stderr should show usage"
        );
    }
    // Missing required argument: must fail (panic=abort profile),
    // never silently succeed or hang.
    for args in [
        &["count"][..],
        &["build-compact", "GGGG"][..],
        &["upgrade-tb", "only-input"][..],
        &["hardest-tb"][..],
    ] {
        let out = run(args);
        assert!(!out.status.success(), "args {args:?} unexpectedly succeeded");
    }
    // Unknown material letters are rejected, not solved.
    let out = run(&["count", "GGGX"]);
    assert!(!out.status.success(), "invalid material unexpectedly succeeded");
}
