# 3x3 shogi strong solver

Strong solving of 3x3 shogi with standard shogi pieces, in Rust, by
retrograde analysis.

**Strong solving** has one definition: determine the outcome
(win / loss / draw), the optimal moves, and the distance to mate for
**every** position. The final goal is every position of 3x3 shogi —
arbitrary piece counts, placements, and hands. There is no distinguished
initial position; any position can be given as input and answered.

Implementation is staged by *material signature* (the multiset of
non-king base kinds on board plus in hands). Captures and promotions
preserve the signature, so each signature's state space is closed under
the move rules and can be solved exactly. Solving signature by signature,
from small piece counts upward, is an implementation stage towards the
full space, not a redefinition of strong solving.

The full space is large: each square has 29 possibilities (empty, or
14 piece forms × 2 owners), so the board alone has
29^9 ≈ 1.45×10^13 configurations before hands. Legality (both kings,
side not to move not in check, no nifu, no dead pieces) and the material
signature cut this down to a tractable size per stage.

First focus: **3x3 shogi (san-san shogi) material — 2 pawns, 2 silvers, 2 kings in total**
(board + hands), signature `SSPP`. This subspace is solved exactly
(see results below) and browsable on GitHub Pages, with legal-move
navigation and optimal moves marked:

https://yuuki7.github.io/shogi-test/

The solver itself is general: any material signature can be given, e.g.
`solve RRBB`, and `query` derives the signature from an arbitrary input
position. A five-piece signature (`GSSPP`, 15.9M positions) is also
solved.

## Rules

Standard shogi rules on a 3×3 board:

- Pieces: king, rook, bishop, gold, silver, knight, lance, pawn, and
  their promoted forms, moving as in shogi.
- Promotion zone is the enemy home rank only (one rank): sente promotes
  on rank 1, gote on rank 3, when moving into, out of,
  or within that rank. Promotion is optional unless the piece would
  otherwise be dead (pawn/lance on the last rank, knight on the last
  two ranks), in which case it is forced.
- Captured pieces go to the capturer's hand (unpromoted) and may be
  dropped on any empty square, subject to:
  - **nifu**: no second unpromoted pawn on a file with an own
    unpromoted pawn;
  - **dead pieces**: no pawn/lance drop on the last
    rank, no knight drop on the last two ranks;
  - **uchifuzume**: a pawn drop that checkmates is illegal.
- Leaving one's own king in check is illegal. The enemy
  king is never captured; checkmate ends the game. Having no legal move
  loses, checkmated or not.
- **Sennichite**: fourfold repetition of the same position
  (board, hands, turn) is a draw — unresolved positions after
  retrograde propagation are exactly the positions from which neither
  side can force mate, so optimal play cycles.
  **Continuous-check repetition** (連続王手の千日手) is a loss for the
  checking side, and is folded into the solution: graph draws are
  classified by solving a parity game on the draw subgraph (a player
  who can only avoid mate by checking forever loses; a player who can
  force that on the opponent while playing non-checking moves
  infinitely often wins). In `SSPP`, of 5,240 canonical graph draws,
  787 are perpetual wins and 362 perpetual losses for the side to
  move, leaving 4,091 genuine draws. Mutual continuous check (both players
  checking forever) is assumed not to occur, without proof; any such
  position would be classified as a draw. `adjudicate_repetition` also
  adjudicates an actual game history.

Background: 9-masu shogi (Aono Teruichi) uses a 3×3 board, three chosen
pieces per side, 40 initial patterns, promotion on the enemy home rank,
and otherwise standard shogi rules. 3x3 shogi (san-san shogi) in its original form has the
kings on the board and silver + pawn in each hand. This project is the
generalisation: arbitrary 3x3 positions with shogi pieces, with no fixed
initial position.

Sources:

https://prtimes.jp/main/html/rd/p/000000013.000007567.html

https://gentosha-go.com/articles/-/4461

https://happyclam.github.io/shogi33simple

https://www.shogi.or.jp/match/taikyoku_rules/

## Position notation

SFEN-like, 3 ranks separated by `/`, sente uppercase, gote lowercase,
`+` for promoted, digits for empty runs, then turn (`b`/`w`), then hands
(`-` if none):

```
k2/3/2K b SPsp
```

Ranks are written from gote's home rank (rank 1) to sente's (rank 3),
files from file 3 to file 1, as in SFEN.

## Usage

```
cargo run --release -- query 'k2/3/2K b SPsp'   # arbitrary position
cargo run --release -- solve SSPP               # one material signature
cargo run --release -- san-san                  # king placements, S+P in hand
cargo run --release -- all 4 results/all-4piece.log  # all 161 four-piece signatures, resumable
cargo test --release
```

## Design

- Bitboards: 9 squares in a `u16`; occupancy per owner, attack masks per
  piece (step tables + sliding rays for rook/bishop/lance).
- Position key: `u128` (board 9×6 bits, hands 14×2 bits, turn 1 bit),
  hashed with a splitmix-style hasher into the position index.
- Enumeration per material signature with legality filtering, forward
  edge generation with full legal move generation (including
  uchifuzume), reverse CSR adjacency, then retrograde propagation:
  terminal losses (no legal move, DTM 0) → predecessors are wins →
  positions whose successors are all wins are losses. Residual =
  draw. DTM is in plies.
- Symmetry-group canonicalisation: the game is invariant under
  left-right mirror, and under 180-degree rotation / top-bottom flip
  combined with swapping owners, hands and turn (sente and gote
  exchange roles). Only the smallest key of each four-element orbit is
  stored, quartering the space — the same normalisation the
  dobutsu-shogi strong solver uses (rotate to sente-to-move, then
  mirror-min). Equivalence with the full solve is tested exhaustively
  on several signatures.

## Results so far

Release build, shared 1.5-CPU VM (times vary with load):

Full (non-canonical) counts; the solver now canonicalises under the
symmetry group, storing about a quarter as many positions
(`SSPP`: 529,345 canonical positions).

| material | positions | edges | win (side to move) | loss | draw | max DTM | time |
|---|---:|---:|---:|---:|---:|---:|---:|
| `SSPP` | 2,116,428 | 6,292,584 | 997,294 | 1,098,178 | 20,956 | 49 plies | ≈8 s |
| `GSSPP` | 15,894,412 | 46,467,532 | 6,839,078 | 8,994,012 | 61,322 | 64 plies | ≈88 s |

**All four-piece signatures are solved.** Every material signature with
four non-king pieces and at most two of a kind (161 signatures) has an
exact canonical solution recorded in `results/all-4piece.log`
(per-solve peak memory for the last 83 in
`results/all-4piece-memory.log`, at most 218 MB; that log uses
mirror-only canonicalisation, so its counts are twice the current
symmetry-group counts). Totals over the 161 mirror-canonical spaces:
244,080,202 positions, 655,172,458 edges,
102,523,164 wins / 140,197,264 losses / 1,359,774 draws for the side to
move. The largest space is `RBSP` (4,161,320 canonical positions); the
largest DTM is 59 plies (`BBSP`).

Example: `k2/3/2K b SPsp` (kings in opposite corners, silver + pawn in
each hand, sente to move) is a sente win in 27 plies, best move `S*2b`.

With silver + pawn in each hand and sente to move, **every** legal king
placement (32 of them) is a sente win, in 1 to 27 plies
(`cargo run --release -- san-san`).

Hardest positions (`longest` command): in `SSPP` the longest forced
win is 49 plies, e.g. `1sK/2P/SPk w -` (gote to move, best `2a1b`) and
`Kps/p2/kS1 b -` (sente to move, best `2c3b`). The longest loss
(slowest mate against optimal defence) is 48 plies, e.g.
`2K/2s/SPk b p`.

Tests (23) cover move generation, nifu, dead drops, forced promotion,
uchifuzume (illegal pawn-drop mate vs legal gold-drop mate), king
safety, mirror symmetry, kings-only all-draw, repetition adjudication,
the parity-game solver, continuous-check classification counts for
`SSPP` (cross-checked against an independent Python implementation),
and exhaustive agreement of legal-move generation with an independent
brute-force generator. Exhaustive verification tests
check, over *every* position of all signatures with up to two non-king
pieces and a selection of three-piece signatures: the retrograde
fixed-point conditions with exact DTM minimality/maximality and parity,
successor closure and legality, canonical-vs-full solve equivalence,
enumeration completeness against an independent brute-force enumerator,
and tablebase save/load round-trips.

## Next stages

- Larger material signatures (5, 6, ... non-king pieces; 266 five-piece
  signatures with at most two of a kind). Position count grows steeply:
  `RBSSP` already has 14.4M symmetry-group canonical positions.
  Symmetry-group canonicalisation, board-level enumeration pruning, an
  open-addressing position index and
  parallel edge generation are in place; parallel enumeration and
  memory-leaner edge storage are the next optimisations if needed.
  `all <size> <log>` resumes from a results log, so long runs checkpoint
  per signature.
- Persistent tablebase files per signature (`build` / `probe` commands
  exist; `SH33_TIMING=1` prints phase timings).
- Result logs recorded before the continuous-check classification
  report graph draws; the five-piece sweep is being re-run with
  `pwin`/`ploss` columns so every recorded draw count is rule-exact.
