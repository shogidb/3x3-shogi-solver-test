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
// Signatures shipped with this page (tablebase fetched on demand).
const AVAILABLE = new Set(["SSPP", "RBGS", "GSNL", "RBPP", "RBNL", "BGSN", "SSSP", "RBSP"]);
const tables = new Map(); // signature -> Map(canonical key -> code)
function decodeTable(buf, sig) {
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const n = Number(view.getBigUint64(16, true));
  let cursor = 24;
  const readVarint = () => {
    let v = 0n;
    let shift = 0n;
    for (;;) {
      const b = buf[cursor++];
      v |= BigInt(b & 0x7f) << shift;
      if (!(b & 0x80)) return v;
      shift += 7n;
    }
  };
  const keys = new Array(n);
  let prev = 0n;
  for (let i = 0; i < n; i++) {
    prev += readVarint();
    keys[i] = prev;
  }
  const table = new Map();
  for (let i = 0; i < n; i++) table.set(keys[i], Number(readVarint()));
  if (sig) tables.set(sig, table);
  return n;
}
const loading = new Map();
async function ensureTable(sig) {
  if (tables.has(sig)) return tables.get(sig).size;
  if (!AVAILABLE.has(sig)) return null;
  if (!loading.has(sig)) {
    loading.set(sig, (async () => {
      const url = sig === "SSPP" ? "sspp.tb" : `tb/${sig}.tb`;
      const res = await fetch(url);
      if (!res.ok) throw new Error(`tablebase fetch failed for ${sig}`);
      return decodeTable(new Uint8Array(await res.arrayBuffer()), sig);
    })());
  }
  return loading.get(sig);
}
function lookup(pos) {
  const table = tables.get(signatureOf(pos));
  if (!table) return null;
  const code = table.get(canonicalKey(pos));
  if (code === undefined) return null;
  if (code === 0) return { outcome: "draw", dtm: null };
  if (code === 1) return { outcome: "perpetual-win", dtm: null };
  if (code === 2) return { outcome: "perpetual-loss", dtm: null };
  const dtm = code - 3;
  return { outcome: dtm % 2 === 1 ? "win" : "loss", dtm };
}

if (typeof module !== "undefined") {
  module.exports = { parseSfen, toSfen, legalMoves, apply, moveToUsi, canonicalKey, inCheck, decodeTable, lookup, signatureOf, AVAILABLE };
}

// ---- UI ----
if (typeof document !== "undefined") {
  let current = parseSfen("2k/3/K2 b SPsp");
  const history = [];

  const $ = (id) => document.getElementById(id);

  function outcomeText(pos, result) {
    if (!result) return AVAILABLE.has(signatureOf(pos)) ? "loading tablebase…" : `signature ${signatureOf(pos) || "(none)"} not shipped in this UI (see sweep results below)`;
    if (result.outcome === "draw") return "draw (repetition)";
    if (result.outcome === "perpetual-win" || result.outcome === "perpetual-loss") {
      const winner = result.outcome === "perpetual-win" ? pos.turn : 1 - pos.turn;
      return `${winner === SENTE ? "sente" : "gote"} wins by continuous-check repetition`;
    }
    const winner = result.outcome === "win" ? pos.turn : 1 - pos.turn;
    return `${winner === SENTE ? "sente" : "gote"} wins in ${result.dtm} plies`;
  }

  function renderNow() {
    $("sfen").value = toSfen(current);
    location.hash = encodeURIComponent(toSfen(current));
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
    $("hands").textContent =
      `gote hand: ${handText(GOTE)} / sente hand: ${handText(SENTE)} / ${current.turn === SENTE ? "sente" : "gote"} to move` +
      (inCheck(current, current.turn) ? " (in check)" : "");
    const result = lookup(current);
    $("outcome").textContent = outcomeText(current, result);
    if (result && result.dtm !== null && window.MathJax && MathJax.typesetPromise) {
      const span = document.createElement("span");
      span.textContent = ` \\(d = ${result.dtm}\\)`;
      $("outcome").appendChild(span);
      MathJax.typesetPromise([span]).catch(() => {});
    }
    const movesDiv = $("moves");
    movesDiv.innerHTML = "";
    for (const mv of legalMoves(current)) {
      const next = apply(current, mv);
      const nextResult = lookup(next);
      const btn = document.createElement("button");
      btn.textContent = `${moveToUsi(mv)} → ${outcomeText(next, nextResult)}`;
      if (result && nextResult) {
        const optimal =
          (result.outcome === "win" && nextResult.outcome === "loss" && nextResult.dtm === result.dtm - 1) ||
          (result.outcome === "loss" && nextResult.outcome === "win" && nextResult.dtm === result.dtm - 1) ||
          (result.outcome === "draw" && nextResult.outcome === "draw") ||
          (result.outcome === "perpetual-win" && nextResult.outcome === "perpetual-loss") ||
          (result.outcome === "perpetual-loss" && nextResult.outcome === "perpetual-win");
        if (optimal) btn.className = "optimal";
      }
      btn.onclick = () => { history.push(current); current = next; render(); };
      movesDiv.appendChild(btn);
    }
    $("back").disabled = history.length === 0;
  }

  let renderToken = 0;
  async function render() {
    const token = ++renderToken;
    const sig = signatureOf(current);
    if (AVAILABLE.has(sig) && !tables.has(sig)) {
      $("status").textContent = `Loading ${sig} tablebase…`;
      try {
        const n = await ensureTable(sig);
        if (token !== renderToken) return;
        $("status").textContent = `loaded ${n.toLocaleString()} canonical ${sig} positions`;
      } catch (e) {
        if (token !== renderToken) return;
        $("status").textContent = "tablebase load failed: " + e.message;
      }
    } else if (tables.has(sig)) {
      $("status").textContent = `${sig}: ${tables.get(sig).size.toLocaleString()} canonical positions`;
    } else {
      $("status").textContent = `signature ${sig || "(none)"} not shipped in this UI`;
    }
    renderNow();
  }

  window.addEventListener("DOMContentLoaded", async () => {
    if (location.hash.length > 1) {
      try { current = parseSfen(decodeURIComponent(location.hash.slice(1))); } catch { /* keep default */ }
    }
    $("load").onclick = () => {
      try {
        history.push(current);
        current = parseSfen($("sfen").value);
        render();
      } catch (e) {
        $("outcome").textContent = "position notation error: " + e.message;
      }
    };
    window.addEventListener("hashchange", () => {
      if (location.hash.length > 1) {
        try {
          const next = parseSfen(decodeURIComponent(location.hash.slice(1)));
          if (toSfen(next) !== toSfen(current)) { history.push(current); current = next; render(); }
        } catch { /* ignore bad hash */ }
      }
    });
    $("back").onclick = () => { if (history.length) { current = history.pop(); render(); } };
    $("reset").onclick = () => { history.push(current); current = parseSfen("2k/3/K2 b SPsp"); render(); };
    render();
  });
}
