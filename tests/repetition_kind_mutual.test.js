// Pin JS repetitionKind on the synthetic mutual-continuous-check
// scenario (both players checking on every cycle move). Assumed not
// to occur in real signatures; this documents the current
// convention (completing move illegal for the mover, either colour),
// which disagrees with Rust adjudicate_repetition (sente-first)
// exactly when the mover is gote. Harmonisation is an owner
// decision. Plain node, no harness: `node tests/repetition_kind_mutual.test.js`
// (not run by cargo test).
"use strict";
const assert = require("assert");
const { parseSfen, inCheck, repetitionKind } = require("../docs/app.js");

// Side to move is in check in both positions, so every move of the
// alternating cycle gave check. Boards need not be legal game
// positions: repetitionKind reads only SFEN equality and inCheck.
const A = parseSfen("1r1/3/1K1 b -"); // sente to move, in check
const B = parseSfen("1k1/3/1R1 w -"); // gote to move, in check
assert.strictEqual(inCheck(A, 0), true);
assert.strictEqual(inCheck(B, 1), true);

// Completing move by gote, and by sente: both illegal for the mover.
assert.strictEqual(repetitionKind([A, B, A, B, A, B], A), "illegal");
assert.strictEqual(repetitionKind([B, A, B, A, B, A], B), "illegal");
console.log("repetitionKind mutual-check convention pinned: illegal/illegal");
