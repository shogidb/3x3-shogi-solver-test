"use strict";
// 3x3 shogi strong-solution UI. Move generation mirrors the Rust
// solver exactly (nifu, dead pieces, forced promotion, uchifuzume,
// king safety). Outcomes come from compact tablebases (symmetry-group
// canonical keys), loaded on demand per material signature.

const SENTE = 0, GOTE = 1;
const KING = 0, ROOK = 1, BISHOP = 2, GOLD = 3, SILVER = 4, KNIGHT = 5, LANCE = 6, PAWN = 7;
const LETTERS = ["K", "R", "B", "G", "S", "N", "L", "P"];
const KANJI = ["玉", "飛", "角", "金", "銀", "桂", "香", "歩"];
const PROMOTED_KANJI = ["玉", "竜", "馬", "金", "全", "圭", "杏", "と"];

const cell = (kind, owner, promoted) => 1 + ((kind * 2 + owner) * 2 + (promoted ? 1 : 0));
const cellKind = (c) => Math.floor((c - 1) / 4);
const cellOwner = (c) => Math.floor((c - 1) / 2) % 2;
const cellPromoted = (c) => (c - 1) % 2 === 1;
const fileOf = (sq) => sq % 3;
const rankOf = (sq) => Math.floor(sq / 3);
const onBoard = (f, r) => f >= 0 && f < 3 && r >= 0 && r < 3;

function emptyPosition(turn) {
  return { board: new Array(9).fill(0), hands: [new Array(7).fill(0), new Array(7).fill(0)], turn };
}

function parseSfen(s) {
  const parts = s.trim().split(/\s+/);
  if (parts.length !== 3) throw new Error("expected '<board> <b|w> <hands>'");
  const pos = emptyPosition(SENTE);
  const ranks = parts[0].split("/");
  if (ranks.length !== 3) throw new Error("board must have 3 ranks");
  ranks.forEach((row, rank) => {
    let file = 0;
    for (let i = 0; i < row.length; i++) {
      const ch = row[i];
      if (ch >= "0" && ch <= "9") { file += Number(ch); continue; }
      let promoted = false;
      let letter = ch;
      if (ch === "+") { promoted = true; letter = row[++i]; }
      const kind = LETTERS.indexOf(letter.toUpperCase());
      if (kind < 0 || file >= 3) throw new Error("bad board");
      pos.board[rank * 3 + file] = cell(kind, letter === letter.toUpperCase() ? SENTE : GOTE, promoted);
      file++;
    }
    if (file !== 3) throw new Error("rank must have 3 squares");
  });
  pos.turn = parts[1] === "b" ? SENTE : parts[1] === "w" ? GOTE : (() => { throw new Error("bad turn"); })();
  if (parts[2] !== "-") {
    let count = 1;
    for (const ch of parts[2]) {
      if (ch >= "0" && ch <= "9") { count = Number(ch); continue; }
      const kind = LETTERS.indexOf(ch.toUpperCase());
      if (kind <= 0) throw new Error("bad hand piece");
      pos.hands[ch === ch.toUpperCase() ? SENTE : GOTE][kind - 1] += count;
      count = 1;
    }
  }
  return pos;
}

function toSfen(pos) {
  let out = "";
  for (let rank = 0; rank < 3; rank++) {
    let empty = 0;
    for (let file = 0; file < 3; file++) {
      const c = pos.board[rank * 3 + file];
      if (!c) { empty++; continue; }
      if (empty) { out += empty; empty = 0; }
      if (cellPromoted(c)) out += "+";
      const letter = LETTERS[cellKind(c)];
      out += cellOwner(c) === SENTE ? letter : letter.toLowerCase();
    }
    if (empty) out += empty;
    if (rank < 2) out += "/";
  }
  out += " " + (pos.turn === SENTE ? "b" : "w") + " ";
  let hands = "";
  for (const owner of [SENTE, GOTE]) {
    for (let kind = 1; kind <= 7; kind++) {
      const n = pos.hands[owner][kind - 1];
      if (n) hands += (n > 1 ? n : "") + (owner === SENTE ? LETTERS[kind] : LETTERS[kind].toLowerCase());
    }
  }
  return out + (hands || "-");
}

function occupancy(pos, owner) {
  let bb = 0;
  pos.board.forEach((c, sq) => { if (c && cellOwner(c) === owner) bb |= 1 << sq; });
  return bb;
}
function kingSquare(pos, owner) {
  const i = pos.board.findIndex((c) => c && cellKind(c) === KING && cellOwner(c) === owner);
  return i < 0 ? null : i;
}

function stepOffsets(kind, promoted) {
  const KING_S = [[-1,-1],[0,-1],[1,-1],[-1,0],[1,0],[-1,1],[0,1],[1,1]];
  const GOLD_S = [[-1,-1],[0,-1],[1,-1],[-1,0],[1,0],[0,1]];
  if (kind === KING) return KING_S;
  if (kind === GOLD) return GOLD_S;
  if (promoted && [SILVER, KNIGHT, LANCE, PAWN].includes(kind)) return GOLD_S;
  if (kind === SILVER && !promoted) return [[-1,-1],[0,-1],[1,-1],[-1,1],[1,1]];
  if (kind === KNIGHT && !promoted) return [[-1,-2],[1,-2]];
  if (kind === PAWN && !promoted) return [[0,-1]];
  if (kind === ROOK && promoted) return [[-1,-1],[1,-1],[-1,1],[1,1]];
  if (kind === BISHOP && promoted) return [[0,-1],[0,1],[-1,0],[1,0]];
  return [];
}
function slideDirs(kind, promoted) {
  if (kind === ROOK) return [[0,-1],[0,1],[-1,0],[1,0]];
  if (kind === BISHOP) return [[-1,-1],[1,-1],[-1,1],[1,1]];
  if (kind === LANCE && !promoted) return [[0,-1]];
  return [];
}

function attackMask(pos, sq, occ) {
  const c = pos.board[sq];
  if (!c) return 0;
  const kind = cellKind(c), owner = cellOwner(c), promoted = cellPromoted(c);
  const sign = owner === SENTE ? 1 : -1;
  const f = fileOf(sq), r = rankOf(sq);
  let mask = 0;
  for (const [df, dr] of stepOffsets(kind, promoted)) {
    const nf = f + df, nr = r + dr * sign;
    if (onBoard(nf, nr)) mask |= 1 << (nr * 3 + nf);
  }
  for (const [df, dr] of slideDirs(kind, promoted)) {
    let nf = f + df, nr = r + dr * sign;
    while (onBoard(nf, nr)) {
      const target = nr * 3 + nf;
      mask |= 1 << target;
      if (occ & (1 << target)) break;
      nf += df; nr += dr * sign;
    }
  }
  return mask;
}

function inCheck(pos, owner) {
  const ksq = kingSquare(pos, owner);
  if (ksq === null) return false;
  const occ = occupancy(pos, SENTE) | occupancy(pos, GOTE);
  let bb = occupancy(pos, 1 - owner);
  while (bb) {
    const sq = Math.log2(bb & -bb);
    bb &= bb - 1;
    if (attackMask(pos, sq, occ) & (1 << ksq)) return true;
  }
  return false;
}

const promotable = (kind) => [ROOK, BISHOP, SILVER, KNIGHT, LANCE, PAWN].includes(kind);
const inPromotionZone = (owner, sq) => rankOf(sq) === (owner === SENTE ? 0 : 2);
function isDeadSquare(kind, owner, sq) {
  const r = rankOf(sq);
  if (kind === PAWN || kind === LANCE) return r === (owner === SENTE ? 0 : 2);
  if (kind === KNIGHT) return owner === SENTE ? r <= 1 : r >= 1;
  return false;
}

function apply(pos, mv) {
  const next = { board: pos.board.slice(), hands: [pos.hands[0].slice(), pos.hands[1].slice()], turn: 1 - pos.turn };
  const mover = pos.turn;
  if (mv.from !== null) {
    const c = next.board[mv.from];
    next.board[mv.from] = 0;
    const captured = next.board[mv.to];
    if (captured) next.hands[mover][cellKind(captured) - 1]++;
    next.board[mv.to] = cell(cellKind(c), mover, cellPromoted(c) || mv.promote);
  } else {
    next.hands[mover][mv.kind - 1]--;
    next.board[mv.to] = cell(mv.kind, mover, false);
  }
  return next;
}

function pseudoMoves(pos) {
  const mover = pos.turn;
  const own = occupancy(pos, mover), enemy = occupancy(pos, 1 - mover);
  const occ = own | enemy;
  const moves = [];
  let bb = own;
  while (bb) {
    const from = Math.log2(bb & -bb);
    bb &= bb - 1;
    const c = pos.board[from], kind = cellKind(c), promoted = cellPromoted(c);
    let targets = attackMask(pos, from, occ) & ~own;
    const eksq = kingSquare(pos, 1 - mover);
    if (eksq !== null) targets &= ~(1 << eksq);
    while (targets) {
      const to = Math.log2(targets & -targets);
      targets &= targets - 1;
      const canPromote = promotable(kind) && !promoted &&
        (inPromotionZone(mover, from) || inPromotionZone(mover, to));
      const mustPromote = promotable(kind) && !promoted && isDeadSquare(kind, mover, to);
      if (mustPromote) moves.push({ from, to, kind, promote: true });
      else {
        moves.push({ from, to, kind, promote: false });
        if (canPromote) moves.push({ from, to, kind, promote: true });
      }
    }
  }
  for (let kind = ROOK; kind <= PAWN; kind++) {
    if (!pos.hands[mover][kind - 1]) continue;
    for (let to = 0; to < 9; to++) {
      if (occ & (1 << to)) continue;
      if (isDeadSquare(kind, mover, to)) continue;
      if (kind === PAWN) {
        const file = fileOf(to);
        let nifu = false;
        for (let rank = 0; rank < 3; rank++) {
          const c = pos.board[rank * 3 + file];
          if (c && cellKind(c) === PAWN && cellOwner(c) === mover && !cellPromoted(c)) nifu = true;
        }
        if (nifu) continue;
      }
      moves.push({ from: null, to, kind, promote: false });
    }
  }
  return moves;
}

function moveIsLegal(pos, mv, depth) {
  const mover = pos.turn;
  const next = apply(pos, mv);
  if (inCheck(next, mover)) return false;
  if (mv.from === null && mv.kind === PAWN && depth < 8) {
    const aheadRank = rankOf(mv.to) + (mover === SENTE ? -1 : 1);
    const givesCheck = onBoard(fileOf(mv.to), aheadRank) &&
      kingSquare(pos, 1 - mover) === aheadRank * 3 + fileOf(mv.to);
    if (givesCheck && !hasLegalMove(next, depth + 1)) return false;
  }
  return true;
}
function hasLegalMove(pos, depth) {
  return pseudoMoves(pos).some((mv) => moveIsLegal(pos, mv, depth));
}
function legalMoves(pos) {
  return pseudoMoves(pos).filter((mv) => moveIsLegal(pos, mv, 0));
}

function moveToUsi(mv) {
  const sq = (s) => `${3 - fileOf(s)}${"abc"[rankOf(s)]}`;
  return mv.from !== null
    ? `${sq(mv.from)}${sq(mv.to)}${mv.promote ? "+" : ""}`
    : `${LETTERS[mv.kind]}*${sq(mv.to)}`;
}

function positionKey(pos) {
  let k = 0n;
  pos.board.forEach((c, i) => { k |= BigInt(c) << BigInt(i * 6); });
  // Hand field widths sized to real piece caps R2 B2 G4 S4 N4 L4 P18,
  // matching the Rust solver's packed key (97 bits).
  const HAND_BITS = [2n, 2n, 3n, 3n, 3n, 3n, 5n];
  let shift = 54n;
  for (const owner of [0, 1]) {
    for (let kind = 0; kind < 7; kind++) {
      k |= BigInt(pos.hands[owner][kind]) << shift;
      shift += HAND_BITS[kind];
    }
  }
  if (pos.turn === GOTE) k |= 1n << shift;
  return k;
}
function mirror(pos) {
  const board = new Array(9).fill(0);
  for (let rank = 0; rank < 3; rank++)
    for (let file = 0; file < 3; file++)
      board[rank * 3 + (2 - file)] = pos.board[rank * 3 + file];
  return { board, hands: pos.hands, turn: pos.turn };
}
const swapOwnerCell = (c) => (c === 0 ? 0 : 1 + ((c - 1) ^ 2));
function rotateSwap(pos) {
  const board = new Array(9).fill(0);
  for (let sq = 0; sq < 9; sq++) board[8 - sq] = swapOwnerCell(pos.board[sq]);
  return { board, hands: [pos.hands[1], pos.hands[0]], turn: 1 - pos.turn };
}
function flipSwap(pos) {
  const board = new Array(9).fill(0);
  for (let rank = 0; rank < 3; rank++)
    for (let file = 0; file < 3; file++)
      board[(2 - rank) * 3 + file] = swapOwnerCell(pos.board[rank * 3 + file]);
  return { board, hands: [pos.hands[1], pos.hands[0]], turn: 1 - pos.turn };
}
// Canonical key under the symmetry group (identity, mirror,
// rotate+swap owners, flip+swap owners), matching the Rust solver.
function canonicalKey(pos) {
  let best = positionKey(pos);
  for (const transformed of [mirror(pos), rotateSwap(pos), flipSwap(pos)]) {
    const k = positionKey(transformed);
    if (k < best) best = k;
  }
  return best;
}

// Tablebase v3 (SH33C003): header 24 bytes, then delta-varint sorted
// canonical keys, then one varint outcome code per position:
// 0 draw, 1 perpetual win, 2 perpetual loss, >=3 DTM = code - 3
// (odd = win, even = loss). Matches the Rust solver.
// Material signature of a position: multiset of non-king base pieces
// on the board plus in hands, in RBGSNLP order (captures/promotions
// preserve it, so each signature is a closed subspace).
const SIG_ORDER = [ROOK, BISHOP, GOLD, SILVER, KNIGHT, LANCE, PAWN];
function signatureOf(pos) {
  const counts = new Array(8).fill(0);
  for (const c of pos.board) if (c && cellKind(c) !== KING) counts[cellKind(c)]++;
  for (const owner of [SENTE, GOTE])
    for (let kind = 1; kind <= 7; kind++) counts[kind] += pos.hands[owner][kind - 1];
  return SIG_ORDER.map((k) => LETTERS[k].repeat(counts[k])).join("");
}
// All 4-piece (196), 5-piece (402) and 729 6-piece signatures
// are available; each tablebase is fetched on demand (zstd,
// decompressed in the browser via fzstd). 6-piece tables are hosted
// temporarily on shard Pages sites 3x3-shogi-test-01..07 (release
// assets bundled same-origin there); SHARD6[i] is the shard digit for
// SIG6[i].
const SIG4 = "BBGG BBGL BBGN BBGP BBGS BBLL BBLP BBNL BBNN BBNP BBPP BBSL BBSN BBSP BBSS BGGG BGGL BGGN BGGP BGGS BGLL BGLP BGNL BGNN BGNP BGPP BGSL BGSN BGSP BGSS BLLL BLLP BLPP BNLL BNLP BNNL BNNN BNNP BNPP BPPP BSLL BSLP BSNL BSNN BSNP BSPP BSSL BSSN BSSP BSSS GGGG GGGL GGGN GGGP GGGS GGLL GGLP GGNL GGNN GGNP GGPP GGSL GGSN GGSP GGSS GLLL GLLP GLPP GNLL GNLP GNNL GNNN GNNP GNPP GPPP GSLL GSLP GSNL GSNN GSNP GSPP GSSL GSSN GSSP GSSS LLLL LLLP LLPP LPPP NLLL NLLP NLPP NNLL NNLP NNNL NNNN NNNP NNPP NPPP PPPP RBBG RBBL RBBN RBBP RBBS RBGG RBGL RBGN RBGP RBGS RBLL RBLP RBNL RBNN RBNP RBPP RBSL RBSN RBSP RBSS RGGG RGGL RGGN RGGP RGGS RGLL RGLP RGNL RGNN RGNP RGPP RGSL RGSN RGSP RGSS RLLL RLLP RLPP RNLL RNLP RNNL RNNN RNNP RNPP RPPP RRBB RRBG RRBL RRBN RRBP RRBS RRGG RRGL RRGN RRGP RRGS RRLL RRLP RRNL RRNN RRNP RRPP RRSL RRSN RRSP RRSS RSLL RSLP RSNL RSNN RSNP RSPP RSSL RSSN RSSP RSSS SLLL SLLP SLPP SNLL SNLP SNNL SNNN SNNP SNPP SPPP SSLL SSLP SSNL SSNN SSNP SSPP SSSL SSSN SSSP SSSS".split(" ");
const SIG5 = "BBGGG BBGGL BBGGN BBGGP BBGGS BBGLL BBGLP BBGNL BBGNN BBGNP BBGPP BBGSL BBGSN BBGSP BBGSS BBLLL BBLLP BBLPP BBNLL BBNLP BBNNL BBNNN BBNNP BBNPP BBPPP BBSLL BBSLP BBSNL BBSNN BBSNP BBSPP BBSSL BBSSN BBSSP BBSSS BGGGG BGGGL BGGGN BGGGP BGGGS BGGLL BGGLP BGGNL BGGNN BGGNP BGGPP BGGSL BGGSN BGGSP BGGSS BGLLL BGLLP BGLPP BGNLL BGNLP BGNNL BGNNN BGNNP BGNPP BGPPP BGSLL BGSLP BGSNL BGSNN BGSNP BGSPP BGSSL BGSSN BGSSP BGSSS BLLLL BLLLP BLLPP BLPPP BNLLL BNLLP BNLPP BNNLL BNNLP BNNNL BNNNN BNNNP BNNPP BNPPP BPPPP BSLLL BSLLP BSLPP BSNLL BSNLP BSNNL BSNNN BSNNP BSNPP BSPPP BSSLL BSSLP BSSNL BSSNN BSSNP BSSPP BSSSL BSSSN BSSSP BSSSS GGGGL GGGGN GGGGP GGGGS GGGLL GGGLP GGGNL GGGNN GGGNP GGGPP GGGSL GGGSN GGGSP GGGSS GGLLL GGLLP GGLPP GGNLL GGNLP GGNNL GGNNN GGNNP GGNPP GGPPP GGSLL GGSLP GGSNL GGSNN GGSNP GGSPP GGSSL GGSSN GGSSP GGSSS GLLLL GLLLP GLLPP GLPPP GNLLL GNLLP GNLPP GNNLL GNNLP GNNNL GNNNN GNNNP GNNPP GNPPP GPPPP GSLLL GSLLP GSLPP GSNLL GSNLP GSNNL GSNNN GSNNP GSNPP GSPPP GSSLL GSSLP GSSNL GSSNN GSSNP GSSPP GSSSL GSSSN GSSSP GSSSS LLLLP LLLPP LLPPP LPPPP NLLLL NLLLP NLLPP NLPPP NNLLL NNLLP NNLPP NNNLL NNNLP NNNNL NNNNP NNNPP NNPPP NPPPP PPPPP RBBGG RBBGL RBBGN RBBGP RBBGS RBBLL RBBLP RBBNL RBBNN RBBNP RBBPP RBBSL RBBSN RBBSP RBBSS RBGGG RBGGL RBGGN RBGGP RBGGS RBGLL RBGLP RBGNL RBGNN RBGNP RBGPP RBGSL RBGSN RBGSP RBGSS RBLLL RBLLP RBLPP RBNLL RBNLP RBNNL RBNNN RBNNP RBNPP RBPPP RBSLL RBSLP RBSNL RBSNN RBSNP RBSPP RBSSL RBSSN RBSSP RBSSS RGGGG RGGGL RGGGN RGGGP RGGGS RGGLL RGGLP RGGNL RGGNN RGGNP RGGPP RGGSL RGGSN RGGSP RGGSS RGLLL RGLLP RGLPP RGNLL RGNLP RGNNL RGNNN RGNNP RGNPP RGPPP RGSLL RGSLP RGSNL RGSNN RGSNP RGSPP RGSSL RGSSN RGSSP RGSSS RLLLL RLLLP RLLPP RLPPP RNLLL RNLLP RNLPP RNNLL RNNLP RNNNL RNNNN RNNNP RNNPP RNPPP RPPPP RRBBG RRBBL RRBBN RRBBP RRBBS RRBGG RRBGL RRBGN RRBGP RRBGS RRBLL RRBLP RRBNL RRBNN RRBNP RRBPP RRBSL RRBSN RRBSP RRBSS RRGGG RRGGL RRGGN RRGGP RRGGS RRGLL RRGLP RRGNL RRGNN RRGNP RRGPP RRGSL RRGSN RRGSP RRGSS RRLLL RRLLP RRLPP RRNLL RRNLP RRNNL RRNNN RRNNP RRNPP RRPPP RRSLL RRSLP RRSNL RRSNN RRSNP RRSPP RRSSL RRSSN RRSSP RRSSS RSLLL RSLLP RSLPP RSNLL RSNLP RSNNL RSNNN RSNNP RSNPP RSPPP RSSLL RSSLP RSSNL RSSNN RSSNP RSSPP RSSSL RSSSN RSSSP RSSSS SLLLL SLLLP SLLPP SLPPP SNLLL SNLLP SNLPP SNNLL SNNLP SNNNL SNNNN SNNNP SNNPP SNPPP SPPPP SSLLL SSLLP SSLPP SSNLL SSNLP SSNNL SSNNN SSNNP SSNPP SSPPP SSSLL SSSLP SSSNL SSSNN SSSNP SSSPP SSSSL SSSSN SSSSP".split(" ");
const SIG6 = "BBGGGG BBGGGL BBGGGN BBGGGP BBGGGS BBGGLL BBGGLP BBGGNL BBGGNN BBGGNP BBGGPP BBGGSL BBGGSN BBGGSP BBGGSS BBGLLL BBGLLP BBGLPP BBGNLL BBGNLP BBGNNL BBGNNN BBGNNP BBGNPP BBGPPP BBGSLL BBGSLP BBGSNL BBGSNN BBGSNP BBGSPP BBGSSL BBGSSN BBGSSP BBGSSS BBLLLL BBLLLP BBLLPP BBLPPP BBNLLL BBNLLP BBNLPP BBNNLL BBNNLP BBNNNL BBNNNN BBNNNP BBNNPP BBNPPP BBPPPP BBSLLL BBSLLP BBSLPP BBSNLL BBSNLP BBSNNL BBSNNN BBSNNP BBSNPP BBSPPP BBSSLL BBSSLP BBSSNL BBSSNN BBSSNP BBSSPP BBSSSL BBSSSN BBSSSP BBSSSS BGGGGL BGGGGN BGGGGP BGGGGS BGGGLL BGGGLP BGGGNL BGGGNN BGGGNP BGGGPP BGGGSL BGGGSN BGGGSP BGGGSS BGGLLL BGGLLP BGGLPP BGGNLL BGGNLP BGGNNL BGGNNN BGGNNP BGGNPP BGGPPP BGGSLL BGGSLP BGGSNL BGGSNN BGGSNP BGGSPP BGGSSL BGGSSN BGGSSP BGGSSS BGLLLL BGLLLP BGLLPP BGLPPP BGNLLL BGNLLP BGNLPP BGNNLL BGNNLP BGNNNL BGNNNN BGNNNP BGNNPP BGNPPP BGPPPP BGSLLL BGSLLP BGSLPP BGSNLL BGSNLP BGSNNL BGSNNN BGSNNP BGSNPP BGSPPP BGSSLL BGSSLP BGSSNL BGSSNN BGSSNP BGSSPP BGSSSL BGSSSN BGSSSP BGSSSS BLLLLP BLLLPP BLLPPP BLPPPP BNLLLL BNLLLP BNLLPP BNLPPP BNNLLL BNNLLP BNNLPP BNNNLL BNNNLP BNNNNL BNNNNP BNNNPP BNNPPP BNPPPP BPPPPP BSLLLL BSLLLP BSLLPP BSLPPP BSNLLL BSNLLP BSNLPP BSNNLL BSNNLP BSNNNL BSNNNN BSNNNP BSNNPP BSNPPP BSPPPP BSSLLL BSSLLP BSSLPP BSSNLL BSSNLP BSSNNL BSSNNN BSSNNP BSSNPP BSSPPP BSSSLL BSSSLP BSSSNL BSSSNN BSSSNP BSSSPP BSSSSL BSSSSN BSSSSP GGGGLL GGGGLP GGGGNL GGGGNN GGGGNP GGGGPP GGGGSL GGGGSN GGGGSP GGGGSS GGGLLL GGGLLP GGGLPP GGGNLL GGGNLP GGGNNL GGGNNN GGGNNP GGGNPP GGGPPP GGGSLL GGGSLP GGGSNL GGGSNN GGGSNP GGGSPP GGGSSL GGGSSN GGGSSP GGGSSS GGLLLL GGLLLP GGLLPP GGLPPP GGNLLL GGNLLP GGNLPP GGNNLL GGNNLP GGNNNL GGNNNN GGNNNP GGNNPP GGNPPP GGPPPP GGSLLL GGSLLP GGSLPP GGSNLL GGSNLP GGSNNL GGSNNN GGSNNP GGSNPP GGSPPP GGSSLL GGSSLP GGSSNL GGSSNN GGSSNP GGSSPP GGSSSL GGSSSN GGSSSP GGSSSS GLLLLP GLLLPP GLLPPP GLPPPP GNLLLL GNLLLP GNLLPP GNLPPP GNNLLL GNNLLP GNNLPP GNNNLL GNNNLP GNNNNL GNNNNP GNNNPP GNNPPP GNPPPP GPPPPP GSLLLL GSLLLP GSLLPP GSLPPP GSNLLL GSNLLP GSNLPP GSNNLL GSNNLP GSNNNL GSNNNN GSNNNP GSNNPP GSNPPP GSPPPP GSSLLL GSSLLP GSSLPP GSSNLL GSSNLP GSSNNL GSSNNN GSSNNP GSSNPP GSSPPP GSSSLL GSSSLP GSSSNL GSSSNN GSSSNP GSSSPP GSSSSL GSSSSN GSSSSP LLLLPP LLLPPP LLPPPP LPPPPP NLLLLP NLLLPP NLLPPP NLPPPP NNLLLL NNLLLP NNLLPP NNLPPP NNNLLL NNNLLP NNNLPP NNNNLL NNNNLP NNNNPP NNNPPP NNPPPP NPPPPP PPPPPP RBBGGG RBBGGL RBBGGN RBBGGP RBBGGS RBBGLL RBBGLP RBBGNL RBBGNN RBBGNP RBBGPP RBBGSL RBBGSN RBBGSP RBBGSS RBBLLL RBBLLP RBBLPP RBBNLL RBBNLP RBBNNL RBBNNN RBBNNP RBBNPP RBBPPP RBBSLL RBBSLP RBBSNL RBBSNN RBBSNP RBBSPP RBBSSL RBBSSN RBBSSP RBBSSS RBGGGG RBGGGL RBGGGN RBGGGP RBGGGS RBGGLL RBGGLP RBGGNL RBGGNN RBGGNP RBGGPP RBGGSL RBGGSN RBGGSP RBGGSS RBGLLL RBGLLP RBGLPP RBGNLL RBGNLP RBGNNL RBGNNN RBGNNP RBGNPP RBGPPP RBGSLL RBGSLP RBGSNL RBGSNN RBGSNP RBGSPP RBGSSL RBGSSN RBGSSP RBGSSS RBLLLL RBLLLP RBLLPP RBLPPP RBNLLL RBNLLP RBNLPP RBNNLL RBNNLP RBNNNL RBNNNN RBNNNP RBNNPP RBNPPP RBPPPP RBSLLL RBSLLP RBSLPP RBSNLL RBSNLP RBSNNL RBSNNN RBSNNP RBSNPP RBSPPP RBSSLL RBSSLP RBSSNL RBSSNN RBSSNP RBSSPP RBSSSL RBSSSN RBSSSP RBSSSS RGGGGL RGGGGN RGGGGP RGGGGS RGGGLL RGGGLP RGGGNL RGGGNN RGGGNP RGGGPP RGGGSL RGGGSN RGGGSP RGGGSS RGGLLL RGGLLP RGGLPP RGGNLL RGGNLP RGGNNL RGGNNN RGGNNP RGGNPP RGGPPP RGGSLL RGGSLP RGGSNL RGGSNN RGGSNP RGGSPP RGGSSL RGGSSN RGGSSP RGGSSS RGLLLL RGLLLP RGLLPP RGLPPP RGNLLL RGNLLP RGNLPP RGNNLL RGNNLP RGNNNL RGNNNN RGNNNP RGNNPP RGNPPP RGPPPP RGSLLL RGSLLP RGSLPP RGSNLL RGSNLP RGSNNL RGSNNN RGSNNP RGSNPP RGSPPP RGSSLL RGSSLP RGSSNL RGSSNN RGSSNP RGSSPP RGSSSL RGSSSN RGSSSP RGSSSS RLLLLP RLLLPP RLLPPP RLPPPP RNLLLL RNLLLP RNLLPP RNLPPP RNNLLL RNNLLP RNNLPP RNNNLL RNNNLP RNNNNL RNNNNP RNNNPP RNNPPP RNPPPP RPPPPP RRBBGG RRBBGL RRBBGN RRBBGP RRBBGS RRBBLL RRBBLP RRBBNL RRBBNN RRBBNP RRBBPP RRBBSL RRBBSN RRBBSP RRBBSS RRBGGG RRBGGL RRBGGN RRBGGP RRBGGS RRBGLL RRBGLP RRBGNL RRBGNN RRBGNP RRBGPP RRBGSL RRBGSN RRBGSP RRBGSS RRBLLL RRBLLP RRBLPP RRBNLL RRBNLP RRBNNL RRBNNN RRBNNP RRBNPP RRBPPP RRBSLL RRBSLP RRBSNL RRBSNN RRBSNP RRBSPP RRBSSL RRBSSN RRBSSP RRBSSS RRGGGG RRGGGL RRGGGN RRGGGP RRGGGS RRGGLL RRGGLP RRGGNL RRGGNN RRGGNP RRGGPP RRGGSL RRGGSN RRGGSP RRGGSS RRGLLL RRGLLP RRGLPP RRGNLL RRGNLP RRGNNL RRGNNN RRGNNP RRGNPP RRGPPP RRGSLL RRGSLP RRGSNL RRGSNN RRGSNP RRGSPP RRGSSL RRGSSN RRGSSP RRGSSS RRLLLL RRLLLP RRLLPP RRLPPP RRNLLL RRNLLP RRNLPP RRNNLL RRNNLP RRNNNL RRNNNN RRNNNP RRNNPP RRNPPP RRPPPP RRSLLL RRSLLP RRSLPP RRSNLL RRSNLP RRSNNL RRSNNN RRSNNP RRSNPP RRSPPP RRSSLL RRSSLP RRSSNL RRSSNN RRSSNP RRSSPP RRSSSL RRSSSN RRSSSP RRSSSS RSLLLL RSLLLP RSLLPP RSLPPP RSNLLL RSNLLP RSNLPP RSNNLL RSNNLP RSNNNL RSNNNN RSNNNP RSNNPP RSNPPP RSPPPP RSSLLL RSSLLP RSSLPP RSSNLL RSSNLP RSSNNL RSSNNN RSSNNP RSSNPP RSSPPP RSSSLL RSSSLP RSSSNL RSSSNN RSSSNP RSSSPP RSSSSL RSSSSN RSSSSP SLLLLP SLLLPP SLLPPP SLPPPP SNLLLL SNLLLP SNLLPP SNLPPP SNNLLL SNNLLP SNNLPP SNNNLL SNNNLP SNNNNL SNNNNP SNNNPP SNNPPP SNPPPP SPPPPP SSLLLL SSLLLP SSLLPP SSLPPP SSNLLL SSNLLP SSNLPP SSNNLL SSNNLP SSNNNL SSNNNN SSNNNP SSNNPP SSNPPP SSPPPP SSSLLL SSSLLP SSSLPP SSSNLL SSSNLP SSSNNL SSSNNN SSSNNP SSSNPP SSSPPP SSSSLL SSSSLP SSSSNL SSSSNN SSSSNP SSSSPP".split(" ");
const SHARD6 = "116656121626347616474325243711637553753112171245253356672747172415363666146276317222551642167417645767555726613555245534474475565331712612523566742636663415354764716127672551647641522154633345542147475674472436263547112142522771631635141716753143673617111377557777632111165151673423774513546557677272323651756661217126345716472355254441665455463766445215427275143635642224744763131541211511622122334372253434564334327551265143175726512423235277753752371162335476223545315322767754436227243275376336521423174576167632422234437216743323643256522733267434237263261367474233327617544234311342177425154213676535411362431177355231315532243234614626454651661111461456376557117263642444764676352757372441356721624515371144452351351464757";
const SHARD_OF = new Map(SIG6.map((sig, i) => [sig, SHARD6[i]]));
const AVAILABLE = new Set([...SIG4, ...SIG5, ...SIG6]);
const tableUrl = (sig) => sig.length === 6
  ? `https://shogigod.github.io/3x3-shogi-test-0${SHARD_OF.get(sig)}/tb6/${sig}.tb.zst`
  : `tb${sig.length}/${sig}.tb.zst`;
const tables = new Map(); // signature -> {lo, hi, codes, size} sorted keys
function decodeTable(buf, sig) {
  // Sorted canonical keys (97-bit) as lo/hi typed arrays + result codes;
  // a JS Map cannot hold the largest 5-piece tables (>16.7M entries).
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const n = Number(view.getBigUint64(16, true));
  let cursor = 24;
  const lo = new BigUint64Array(n);
  const hi = new Uint32Array(n);
  let prev = 0n;
  for (let i = 0; i < n; i++) {
    // Delta varint: fast Number path (deltas are small), BigInt fallback.
    const start = cursor;
    let delta = 0;
    let shift = 0;
    let b;
    do {
      b = buf[cursor++];
      delta += (b & 0x7f) * 2 ** shift;
      shift += 7;
    } while (b & 0x80);
    if (shift <= 49) {
      prev += BigInt(delta);
    } else {
      // Rare huge delta (e.g. first key): redo exactly with BigInt.
      let v = 0n;
      let sh = 0n;
      for (let j = start; j < cursor; j++) {
        v |= BigInt(buf[j] & 0x7f) << sh;
        sh += 7n;
      }
      prev += v;
    }
    lo[i] = prev & 0xffffffffffffffffn;
    hi[i] = Number(prev >> 64n);
  }
  const codes = new Uint16Array(n);
  for (let i = 0; i < n; i++) {
    let v = 0;
    let shift = 0;
    let b;
    do {
      b = buf[cursor++];
      v += (b & 0x7f) * 2 ** shift;
      shift += 7;
    } while (b & 0x80);
    codes[i] = v;
  }
  if (sig) tables.set(sig, { lo, hi, codes, size: n });
  return n;
}
const loading = new Map();
async function ensureTable(sig, onProgress) {
  if (tables.has(sig)) return tables.get(sig).size;
  if (!AVAILABLE.has(sig)) return null;
  if (!loading.has(sig)) {
    const promise = (async () => {
      const url = tableUrl(sig);
      const res = await fetch(url);
      if (!res.ok) throw new Error(`tablebase fetch failed for ${sig} (HTTP ${res.status})`);
      const total = Number(res.headers.get("content-length")) || 0;
      const reader = res.body.getReader();
      const chunks = [];
      let received = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        received += value.byteLength;
        if (onProgress) onProgress(received, total);
      }
      const compressed = new Uint8Array(received);
      let offset = 0;
      for (const chunk of chunks) { compressed.set(chunk, offset); offset += chunk.byteLength; }
      const decompress = typeof fzstd !== "undefined" ? fzstd.decompress : require("./fzstd.js").decompress;
      return decodeTable(decompress(compressed), sig);
    })();
    loading.set(sig, promise);
    promise.catch(() => loading.delete(sig)); // allow retry after failure
  }
  return loading.get(sig);
}
function lookup(pos) {
  const table = tables.get(signatureOf(pos));
  if (!table) return null;
  const key = canonicalKey(pos);
  const keyLo = key & 0xffffffffffffffffn;
  const keyHi = Number(key >> 64n);
  let a = 0;
  let b = table.size - 1;
  let code;
  while (a <= b) {
    const m = (a + b) >> 1;
    if (table.hi[m] < keyHi || (table.hi[m] === keyHi && table.lo[m] < keyLo)) a = m + 1;
    else if (table.hi[m] > keyHi || (table.hi[m] === keyHi && table.lo[m] > keyLo)) b = m - 1;
    else { code = table.codes[m]; break; }
  }
  if (code === undefined) return null;
  if (code === 0) return { outcome: "draw", dtm: null };
  if (code === 1) return { outcome: "perpetual-win", dtm: null };
  if (code === 2) return { outcome: "perpetual-loss", dtm: null };
  const dtm = code - 3;
  return { outcome: dtm % 2 === 1 ? "win" : "loss", dtm };
}

// Repetition adjudication for a candidate move, given the actual
// play history in this session. `positions` is the history of
// positions including the current one (last); `next` is the
// position the candidate move would reach. Returns:
//   null       - not a fourfold repetition
//   "illegal"  - completes fourfold repetition with the mover's
//                moves in the cycle all checks: continuous-check
//                repetition (連続王手の千日手) is an illegal move
//   "win"      - completes fourfold repetition with the opponent's
//                moves in the cycle all checks: opponent loses by
//                continuous check, mover wins
//   "draw"     - ordinary fourfold repetition (sennichite)
function repetitionKind(positions, next) {
  const nextSfen = toSfen(next);
  const occ = [];
  positions.forEach((pos, i) => { if (toSfen(pos) === nextSfen) occ.push(i); });
  if (occ.length < 3) return null;
  const start = occ[occ.length - 3];
  const mover = positions[positions.length - 1].turn;
  // Move i (positions[i] -> positions[i+1]) gave check iff the side
  // to move in positions[i+1] is in check there.
  let moverAllChecks = inCheck(next, next.turn);
  let oppAllChecks = true;
  let oppMoves = 0;
  for (let i = start; i < positions.length - 1; i++) {
    const gaveCheck = inCheck(positions[i + 1], positions[i + 1].turn);
    if (positions[i].turn === mover) {
      if (!gaveCheck) moverAllChecks = false;
    } else {
      oppMoves++;
      if (!gaveCheck) oppAllChecks = false;
    }
  }
  if (moverAllChecks) return "illegal";
  if (oppAllChecks && oppMoves > 0) return "win";
  return "draw";
}

if (typeof module !== "undefined") {
  module.exports = { parseSfen, toSfen, legalMoves, apply, moveToUsi, canonicalKey, mirror, inCheck, decodeTable, lookup, signatureOf, AVAILABLE, SIG4, SIG5, SIG6, tableUrl, repetitionKind };
}

// ---- UI ----
if (typeof document !== "undefined") {
  let current = parseSfen("2k/3/K2 b SPsp");
  // Play history in this session (for repetition adjudication):
  // stack of {pos, gameResult}; gameResult is set when the game
  // ended by repetition on reaching `current`.
  const history = [];
  let gameResult = null; // null | {winner: SENTE|GOTE} | {draw: true}

  const $ = (id) => document.getElementById(id);

  // Short outcome label. When no result is available (tablebase still
  // loading, or signature not in this UI) this stays terse; the reason
  // is shown once in the banner/status, not repeated on every move.
  function outcomeText(pos, result) {
    if (!result) return AVAILABLE.has(signatureOf(pos)) ? "loading tablebase…" : "—";
    if (result.outcome === "draw") return "draw (repetition)";
    if (result.outcome === "perpetual-win" || result.outcome === "perpetual-loss") {
      // Legacy tablebase without DTM for these positions; current
      // tablebases encode them as ordinary wins with DTM.
      const winner = result.outcome === "perpetual-win" ? pos.turn : 1 - pos.turn;
      return `${winner === SENTE ? "sente" : "gote"} wins`;
    }
    const winner = result.outcome === "win" ? pos.turn : 1 - pos.turn;
    return `${winner === SENTE ? "sente" : "gote"} wins in ${result.dtm} plies`;
  }

  // From the mover's perspective (mover = side not to move in `pos`,
  // the position after the move): "win 26" / "loss 25" / "draw".
  // The number is plies from that next position.
  function outcomeShort(pos, result) {
    if (result.outcome === "draw") return "draw";
    if (result.outcome === "perpetual-win") return "loss";
    if (result.outcome === "perpetual-loss") return "win";
    return `${result.outcome === "loss" ? "win" : "loss"} ${result.dtm}`;
  }

  let loadError = null; // tablebase fetch/decode error message, if any
  function showBanner(text, retry) {
    $("banner").hidden = !text;
    $("banner-text").textContent = text || "";
    $("retry").hidden = !retry;
  }

  let lastRenderedSfen = null;
  function renderNow() {
    const sfen = toSfen(current);
    // Do not clobber SFEN the user is typing while a tablebase loads.
    if (document.activeElement !== $("sfen") || $("sfen").value === lastRenderedSfen)
      $("sfen").value = sfen;
    lastRenderedSfen = sfen;
    // replaceState: no history entry per move; position in ?sfen= query.
    // (`history` in this scope is the play-history array, not window.history.)
    try { window.history.replaceState(null, "", "?sfen=" + encodeURIComponent(sfen).replace(/%20/g, "+")); } catch { /* file:// etc. */ }
    const sig = signatureOf(current);
    if (loadError) showBanner("tablebase load failed: " + loadError, true);
    else if (!AVAILABLE.has(sig))
      showBanner(`signature ${sig || "(none)"} is not available in this UI yet (all 4- and 5-piece and most 6-piece signatures are; see About below)`, false);
    else showBanner(null, false);
    const board = $("board");
    board.innerHTML = "";
    current.board.forEach((c) => {
      const div = document.createElement("div");
      div.className = "square";
      if (c) {
        const span = document.createElement("span");
        span.textContent = cellPromoted(c) ? PROMOTED_KANJI[cellKind(c)] : KANJI[cellKind(c)];
        if (cellOwner(c) === GOTE) span.className = "gote";
        if (cellPromoted(c)) span.classList.add("promoted");
        div.appendChild(span);
      }
      board.appendChild(div);
    });
    const handText = (owner) => {
      const parts = [];
      for (let kind = 1; kind <= 7; kind++) {
        const n = current.hands[owner][kind - 1];
        if (n) parts.push(KANJI[kind] + (n > 1 ? n : ""));
      }
      return parts.join(" ") || "none";
    };
    $("gote-hand").textContent = `gote hand: ${handText(GOTE)}`;
    $("hands").textContent =
      `sente hand: ${handText(SENTE)}` +
      (inCheck(current, current.turn) ? " (in check)" : "");
    const result = lookup(current);
    $("outcome").textContent = gameResult
      ? (gameResult.draw
          ? "draw (repetition)"
          : `${gameResult.winner === SENTE ? "sente" : "gote"} wins`)
      : outcomeText(current, result);
    const movesDiv = $("moves");
    movesDiv.innerHTML = "";
    const positions = [...history.map((h) => h.pos), current];
    // Sort by destination square (1a,1b,1c,2a,...), then origin
    // square in the same order; drops first among moves to the
    // same square, ordered by piece kind.
    const sqKey = (sq) => `${3 - fileOf(sq)}${"abc"[rankOf(sq)]}`;
    const sortedMoves = legalMoves(current).sort((a, b) =>
      sqKey(a.to).localeCompare(sqKey(b.to)) ||
      (a.from === null ? "0" : sqKey(a.from)).localeCompare(b.from === null ? "0" : sqKey(b.from)) ||
      a.kind - b.kind || (a.promote ? 1 : 0) - (b.promote ? 1 : 0));
    const moveInfos = sortedMoves.map((mv) => {
      const next = apply(current, mv);
      return { mv, next, nextResult: lookup(next), rep: gameResult ? null : repetitionKind(positions, next) };
    });
    // Optimal = extremal successor DTM (fastest win / slowest loss),
    // not successor DTM == result.dtm - 1: that recurrence fails for
    // history-shortened perpetual losses (no DTM-1 successor exists)
    // and for mate wins with a faster perpetual-loss successor.
    // Mirrors Solution::best_moves in src/lib.rs.
    let extremalDtm = null;
    if (result && (result.outcome === "win" || result.outcome === "loss")) {
      const want = result.outcome === "win" ? "loss" : "win";
      for (const { nextResult, rep } of moveInfos) {
        if (rep || !nextResult || nextResult.outcome !== want) continue;
        if (extremalDtm === null ||
            (result.outcome === "win" ? nextResult.dtm < extremalDtm : nextResult.dtm > extremalDtm))
          extremalDtm = nextResult.dtm;
      }
    }
    for (const { mv, next, nextResult, rep } of moveInfos) {
      // Links, not buttons: inline flow wraps naturally.  Compact
      // label "move (winner plies-from-next-position)".
      const play = (gr) => (e) => {
        e.preventDefault();
        history.push({ pos: current, gameResult });
        if (gr) gameResult = gr;
        current = next;
        try {
          window.history.pushState(null, "",
            "?sfen=" + encodeURIComponent(toSfen(current)).replace(/%20/g, "+"));
        } catch { /* file:// etc. */ }
        render();
      };
      let el;
      if (rep === "illegal") {
        el = document.createElement("span");
        el.textContent = `${moveToUsi(mv)} (illegal)`;
        el.className = "illegal";
        el.title = "illegal: continuous-check repetition";
      } else {
        el = document.createElement("a");
        el.href = "?sfen=" + encodeURIComponent(toSfen(next)).replace(/%20/g, "+");
        if (rep === "win") {
          el.textContent = `${moveToUsi(mv)} (win)`;
          el.className = "optimal";
          el.onclick = play({ winner: current.turn });
        } else if (rep === "draw") {
          el.textContent = `${moveToUsi(mv)} (draw)`;
          el.onclick = play({ draw: true });
        } else {
          el.textContent = nextResult
            ? `${moveToUsi(mv)} (${outcomeShort(next, nextResult)})`
            : moveToUsi(mv);
          // Bold every move that wins for the mover, shortest or not.
          if (!gameResult && nextResult &&
              (nextResult.outcome === "loss" || nextResult.outcome === "perpetual-loss"))
            el.className = "optimal";
          if (gameResult) { el.removeAttribute("href"); el.className += " disabled"; }
          else el.onclick = play(null);
        }
      }
      movesDiv.appendChild(el);
      movesDiv.appendChild(document.createTextNode(" "));
    }
    $("back").disabled = history.length === 0;
  }

  let renderToken = 0;
  async function render() {
    const token = ++renderToken;
    const sig = signatureOf(current);
    loadError = null;
    renderNow(); // board first; outcome fills in when the table arrives
    if (AVAILABLE.has(sig) && !tables.has(sig)) {
      $("status").textContent = `Loading ${sig} tablebase…`;
      try {
        const n = await ensureTable(sig, (received, total) => {
          if (token === renderToken)
            $("status").textContent =
              `Loading ${sig} tablebase… ${(received / 1048576).toFixed(1)}` +
              (total ? ` / ${(total / 1048576).toFixed(1)}` : "") + " MB";
        });
        if (token !== renderToken) return;
        $("status").textContent = `${sig}: ${n.toLocaleString()} canonical positions`;
      } catch (e) {
        if (token !== renderToken) return;
        loadError = e.message;
        $("status").textContent = `${sig} tablebase failed to load`;
      }
    } else if (tables.has(sig)) {
      $("status").textContent = `${sig}: ${tables.get(sig).size.toLocaleString()} canonical positions`;
    } else {
      $("status").textContent = `signature ${sig || "(none)"} not available in this UI yet`;
    }
    renderNow();
  }


  // Hardest list: fetch once, build each size section lazily on first
  // open (or on first filter input). Entries keep the file order
  // (4/5/6-piece, longest plies descending), with all 1st- and
  // 2nd-place ties; tie SFEN lists build on first expand.
  let hardestData = null;
  const hardestBuilt = new Set();
  const SIG_LETTERS = "RBGSNLP"; // canonical signature letter order
  const normalizeSigQuery = (q) =>
    [...q.toUpperCase()].filter((c) => SIG_LETTERS.includes(c))
      .sort((a, b) => SIG_LETTERS.indexOf(a) - SIG_LETTERS.indexOf(b)).join("");

  function buildHardestSection(size) {
    if (!hardestData || hardestBuilt.has(size)) return;
    hardestBuilt.add(size);
    const ul = $("hardest-list-" + size);
    const entries = hardestData[size] || [];
    // When every entry in the section is still mate-DTM, the note
    // above the list says so once; repeating it per entry only
    // bloats the grid. Mark entries individually only when mixed.
    const uniformPending = entries.length > 0 &&
      entries.every((e) => e.v4 === false);
    for (const e of entries) {
      const li = document.createElement("li");
      const head = document.createElement("a");
      head.href = "?sfen=" + encodeURIComponent(e.first.sfens[0]).replace(/%20/g, "+");
      head.textContent = e.sig;
      li.appendChild(head);
      li.appendChild(document.createTextNode(
        ` ${e.first.dtm} plies` +
        (e.max_dtm !== e.first.dtm ? ` (overall max ${e.max_dtm})` : "") +
        (e.v4 === false && !uniformPending
          ? " (mate DTM, exact pending)" : "")));
      for (const [label, tier] of [["1st", e.first], ["2nd", e.second]]) {
        if (!tier || tier.dtm === null) continue;
        const det = document.createElement("details");
        const sum = document.createElement("summary");
        sum.textContent = `${label}: ${tier.dtm} plies \u00d7 ${tier.sfens.length}`;
        det.appendChild(sum);
        const sub = document.createElement("ul");
        det.addEventListener("toggle", () => {
          if (!det.open || sub.childElementCount) return;
          for (const sfen of tier.sfens) {
            const sli = document.createElement("li");
            const a = document.createElement("a");
            a.href = "?sfen=" + encodeURIComponent(sfen).replace(/%20/g, "+");
            const code = document.createElement("code");
            code.textContent = sfen;
            a.appendChild(code);
            sli.appendChild(a);
            sub.appendChild(sli);
          }
        });
        det.appendChild(sub);
        li.appendChild(det);
      }
      li.dataset.sig = e.sig;
      ul.appendChild(li);
    }
  }

  function applyHardestFilter() {
    const q = normalizeSigQuery($("hardest-filter").value);
    if (!hardestData) { $("hardest-count").textContent = ""; return; }
    if (q) for (const size of ["4", "5", "6"]) { buildHardestSection(size); $("hardest-" + size).open = true; }
    let matches = 0, total = 0;
    for (const size of ["4", "5", "6"]) {
      let sizeMatches = 0;
      for (const e of hardestData[size] || []) {
        total++;
        if (!q || e.sig.includes(q)) { matches++; sizeMatches++; }
      }
      // Hide sections the filter empties entirely, so a lookup
      // does not leave bare headings above empty lists.
      $("hardest-" + size).hidden = q !== "" && sizeMatches === 0;
      for (const li of $("hardest-list-" + size).children)
        li.style.display = !q || li.dataset.sig.includes(q) ? "" : "none";
    }
    $("hardest-count").textContent = q
      ? `${matches} of ${total} signatures match ${q}`
      : `${total} signatures`;
  }

  async function renderHardest() {
    try {
      const res = await fetch("hardest.json");
      if (!res.ok) throw new Error(`hardest.json fetch failed (HTTP ${res.status})`);
      hardestData = await res.json();
      $("hardest-error").hidden = true;
      const pending = ["4", "5", "6"].map((size) => {
        const entries = hardestData[size] || [];
        return [size, entries.filter((e) => e.v4 === false).length,
                entries.length];
      }).filter(([, n]) => n > 0);
      $("hardest-note").hidden = false;
      $("hardest-note").textContent =
        "“overall max”, when shown, is the longest distance over all " +
        "positions of the signature (either side to move)." +
        (pending.length
          ? " Mate DTM (exact-DTM conversion pending): " +
            pending.map(([size, n, total]) =>
              `${n} of ${total} listed ${size}-piece signatures`)
              .join(", ") + "."
          : "");
      for (const size of ["4", "5", "6"])
        if ($("hardest-" + size).open) buildHardestSection(size);
      applyHardestFilter();
    } catch (e) {
      $("hardest-error-text").textContent = "hardest list failed to load: " + e.message;
      $("hardest-error").hidden = false;
    }
  }

  window.addEventListener("DOMContentLoaded", async () => {
    for (const size of ["4", "5", "6"])
      $("hardest-" + size).addEventListener("toggle", (e) => { if (e.target.open) buildHardestSection(size); });
    $("hardest-filter").addEventListener("input", applyHardestFilter);
    $("hardest-retry").onclick = () => renderHardest();
    $("retry").onclick = () => render();
    renderHardest();
    const qSfen = new URLSearchParams(location.search).get("sfen");
    if (qSfen) {
      try { current = parseSfen(qSfen); } catch { /* keep default */ }
    }
    const loadFromInput = () => {
      try {
        current = parseSfen($("sfen").value);
        history.length = 0;
        gameResult = null;
        $("sfen").blur();
        render();
      } catch (e) {
        $("outcome").textContent = "position notation error: " + e.message;
      }
    };
    $("load").onclick = loadFromInput;
    $("sfen").addEventListener("keydown", (e) => {
      if (e.key === "Enter") loadFromInput();
    });
    window.addEventListener("popstate", () => {
      const q = new URLSearchParams(location.search).get("sfen");
      if (q) {
        try {
          const next = parseSfen(q);
          if (toSfen(next) !== toSfen(current)) {
            // Browser back/forward: if it lands on the previous
            // position in our session history, pop back to it.
            const last = history[history.length - 1];
            if (last && toSfen(last.pos) === toSfen(next)) {
              history.pop();
              gameResult = last.gameResult;
            } else {
              history.length = 0;
              gameResult = null;
            }
            current = next;
            render();
          }
        } catch { /* ignore bad query */ }
      }
    });
    $("back").onclick = () => {
      if (history.length) {
        const prev = history.pop();
        current = prev.pos;
        gameResult = prev.gameResult;
        render();
      }
    };
    $("mirror").onclick = () => {
      // Mirror the whole session (current + history) so outcome,
      // DTM, optimal moves and repetition adjudication stay
      // consistent; the mirrored position is symmetry-equivalent.
      current = mirror(current);
      for (const h of history) h.pos = mirror(h.pos);
      render();
    };
    $("reset").onclick = () => {
      current = parseSfen("2k/3/K2 b SPsp");
      history.length = 0;
      gameResult = null;
      render();
    };
    render();
  });
}
