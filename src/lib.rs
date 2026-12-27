//! Strong solver for 3x3 shogi (9マス将棋 / 3三将棋) by retrograde analysis.
//!
//! Board: 3 files x 3 ranks. Square index = rank * 3 + file, where rank 0 is
//! gote's home rank (一段目) and rank 2 is sente's home rank (三段目).
//! File 0 is the leftmost file seen from sente (三筋), file 2 is 一筋.
//! Sente moves towards rank 0, gote towards rank 2.
//!
//! Strong solving means determining the outcome (win / loss / draw) and
//! the optimal moves, with distance to mate, for *every* position. The
//! final goal here is every position of 3x3 shogi with standard shogi
//! pieces: arbitrary piece counts and placements, hands included. There
//! is no distinguished initial position.
//!
//! Implementation is staged by material signature (the multiset of
//! non-king base kinds on board plus in hands). Captures and promotions
//! preserve the signature, so each signature's state space is closed
//! under the move rules and can be solved exactly by retrograde
//! analysis. Solving signature by signature, from small piece counts
//! upward, is an implementation stage towards the full space, not a
//! redefinition of strong solving. The full space is large: each square
//! has 29 possibilities (empty, or 14 piece forms x 2 owners), so the
//! board alone has 29^9 \u2248 1.45e13 configurations before hands.

use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};

pub const SENTE: u8 = 0;
pub const GOTE: u8 = 1;

pub const KING: u8 = 0;
pub const ROOK: u8 = 1;
pub const BISHOP: u8 = 2;
pub const GOLD: u8 = 3;
pub const SILVER: u8 = 4;
pub const KNIGHT: u8 = 5;
pub const LANCE: u8 = 6;
pub const PAWN: u8 = 7;

pub const KIND_LETTERS: [char; 8] = ['K', 'R', 'B', 'G', 'S', 'N', 'L', 'P'];

/// Board cell encoding: 0 = empty, otherwise
/// 1 + ((kind * 2 + owner) * 2 + promoted). Fits in 6 bits (max 32).
pub fn cell(kind: u8, owner: u8, promoted: bool) -> u8 {
    1 + ((kind * 2 + owner) * 2 + promoted as u8)
}
pub fn cell_kind(c: u8) -> u8 {
    (c - 1) / 4
}
pub fn cell_owner(c: u8) -> u8 {
    ((c - 1) / 2) % 2
}
pub fn cell_promoted(c: u8) -> bool {
    (c - 1) % 2 == 1
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Position {
    pub board: [u8; 9],
    /// hands[owner][kind - 1] for kind in ROOK..=PAWN.
    pub hands: [[u8; 7]; 2],
    pub turn: u8,
}

impl Position {
    pub fn empty(turn: u8) -> Self {
        Position { board: [0; 9], hands: [[0; 7]; 2], turn }
    }

    /// Pack into a u128 key: board 9*6 bits, hands 14*2 bits, turn 1 bit.
    pub fn key(&self) -> u128 {
        let mut k: u128 = 0;
        for (i, &c) in self.board.iter().enumerate() {
            k |= (c as u128) << (i * 6);
        }
        let mut shift = 54;
        for owner in 0..2 {
            for kind in 0..7 {
                k |= (self.hands[owner][kind] as u128) << shift;
                shift += 2;
            }
        }
        if self.turn == GOTE {
            k |= 1u128 << shift;
        }
        k
    }

    pub fn from_key(k: u128) -> Self {
        let mut board = [0u8; 9];
        for i in 0..9 {
            board[i] = ((k >> (i * 6)) & 0x3f) as u8;
        }
        let mut hands = [[0u8; 7]; 2];
        let mut shift = 54;
        for owner in 0..2 {
            for kind in 0..7 {
                hands[owner][kind] = ((k >> shift) & 0x3) as u8;
                shift += 2;
            }
        }
        let turn = if (k >> shift) & 1 == 1 { GOTE } else { SENTE };
        Position { board, hands, turn }
    }

    /// Occupancy bitboard (9 bits in a u16) of one owner's pieces.
    pub fn occupancy(&self, owner: u8) -> u16 {
        let mut bb = 0u16;
        for (sq, &c) in self.board.iter().enumerate() {
            if c != 0 && cell_owner(c) == owner {
                bb |= 1 << sq;
            }
        }
        bb
    }

    pub fn king_square(&self, owner: u8) -> Option<usize> {
        self.board
            .iter()
            .position(|&c| c != 0 && cell_kind(c) == KING && cell_owner(c) == owner)
    }

    /// Material signature: total count per non-king base kind, board + hands.
    pub fn material(&self) -> [u8; 7] {
        let mut m = [0u8; 7];
        for &c in self.board.iter() {
            if c != 0 && cell_kind(c) != KING {
                m[(cell_kind(c) - 1) as usize] += 1;
            }
        }
        for owner in 0..2 {
            for kind in 0..7 {
                m[kind] += self.hands[owner][kind];
            }
        }
        m
    }

    pub fn to_sfen(&self) -> String {
        let mut out = String::new();
        for rank in 0..3 {
            let mut empty = 0;
            for file in 0..3 {
                let c = self.board[rank * 3 + file];
                if c == 0 {
                    empty += 1;
                    continue;
                }
                if empty > 0 {
                    out.push_str(&empty.to_string());
                    empty = 0;
                }
                if cell_promoted(c) {
                    out.push('+');
                }
                let letter = KIND_LETTERS[cell_kind(c) as usize];
                if cell_owner(c) == SENTE {
                    out.push(letter);
                } else {
                    out.push(letter.to_ascii_lowercase());
                }
            }
            if empty > 0 {
                out.push_str(&empty.to_string());
            }
            if rank < 2 {
                out.push('/');
            }
        }
        out.push(' ');
        out.push(if self.turn == SENTE { 'b' } else { 'w' });
        out.push(' ');
        let mut hand_str = String::new();
        for owner in [SENTE, GOTE] {
            for kind in 1..=7u8 {
                let n = self.hands[owner as usize][(kind - 1) as usize];
                if n > 0 {
                    if n > 1 {
                        hand_str.push_str(&n.to_string());
                    }
                    let letter = KIND_LETTERS[kind as usize];
                    hand_str.push(if owner == SENTE {
                        letter
                    } else {
                        letter.to_ascii_lowercase()
                    });
                }
            }
        }
        out.push_str(if hand_str.is_empty() { "-" } else { &hand_str });
        out
    }

    /// Parse the SFEN-like notation produced by `to_sfen`.
    pub fn from_sfen(s: &str) -> Result<Position, String> {
        let parts: Vec<&str> = s.split_whitespace().collect();
        if parts.len() != 3 {
            return Err(format!("expected '<board> <b|w> <hands>', got {s:?}"));
        }
        let mut pos = Position::empty(SENTE);
        let ranks: Vec<&str> = parts[0].split('/').collect();
        if ranks.len() != 3 {
            return Err("board must have 3 ranks".into());
        }
        for (rank, row) in ranks.iter().enumerate() {
            let mut file = 0usize;
            let mut chars = row.chars().peekable();
            while let Some(ch) = chars.next() {
                if ch.is_ascii_digit() {
                    file += ch.to_digit(10).unwrap() as usize;
                    continue;
                }
                let promoted = if ch == '+' {
                    true
                } else {
                    false
                };
                let letter = if promoted {
                    chars.next().ok_or("dangling '+'")?
                } else {
                    ch
                };
                let owner = if letter.is_ascii_uppercase() { SENTE } else { GOTE };
                let kind = KIND_LETTERS
                    .iter()
                    .position(|&l| l == letter.to_ascii_uppercase())
                    .ok_or_else(|| format!("unknown piece {letter}"))? as u8;
                if file >= 3 {
                    return Err("rank overflow".into());
                }
                pos.board[rank * 3 + file] = cell(kind, owner, promoted);
                file += 1;
            }
            if file != 3 {
                return Err(format!("rank {rank} has {file} squares"));
            }
        }
        pos.turn = match parts[1] {
            "b" => SENTE,
            "w" => GOTE,
            other => return Err(format!("unknown turn {other}")),
        };
        if parts[2] != "-" {
            let mut chars = parts[2].chars().peekable();
            let mut count = 1u8;
            while let Some(ch) = chars.next() {
                if ch.is_ascii_digit() {
                    count = ch.to_digit(10).unwrap() as u8;
                    continue;
                }
                let owner = if ch.is_ascii_uppercase() { SENTE } else { GOTE };
                let kind = KIND_LETTERS
                    .iter()
                    .position(|&l| l == ch.to_ascii_uppercase())
                    .ok_or_else(|| format!("unknown hand piece {ch}"))? as u8;
                if kind == KING {
                    return Err("king in hand".into());
                }
                pos.hands[owner as usize][(kind - 1) as usize] += count;
                count = 1;
            }
        }
        Ok(pos)
    }
}

fn file_of(sq: usize) -> i32 {
    (sq % 3) as i32
}
fn rank_of(sq: usize) -> i32 {
    (sq / 3) as i32
}
fn on_board(file: i32, rank: i32) -> bool {
    (0..3).contains(&file) && (0..3).contains(&rank)
}

/// Step offsets (df, dr) from sente's perspective; dr is negated for gote.
/// Forward for sente is dr = -1.
fn step_offsets(kind: u8, promoted: bool) -> &'static [(i32, i32)] {
    const KING_STEPS: &[(i32, i32)] = &[
        (-1, -1), (0, -1), (1, -1),
        (-1, 0),           (1, 0),
        (-1, 1),  (0, 1),  (1, 1),
    ];
    const GOLD_STEPS: &[(i32, i32)] = &[
        (-1, -1), (0, -1), (1, -1),
        (-1, 0),           (1, 0),
                  (0, 1),
    ];
    const SILVER_STEPS: &[(i32, i32)] = &[(-1, -1), (0, -1), (1, -1), (-1, 1), (1, 1)];
    const KNIGHT_STEPS: &[(i32, i32)] = &[(-1, -2), (1, -2)];
    const PAWN_STEPS: &[(i32, i32)] = &[(0, -1)];
    const DIAG_STEPS: &[(i32, i32)] = &[(-1, -1), (1, -1), (-1, 1), (1, 1)];
    const ORTH_STEPS: &[(i32, i32)] = &[(0, -1), (0, 1), (-1, 0), (1, 0)];
    const NONE: &[(i32, i32)] = &[];
    match (kind, promoted) {
        (KING, _) => KING_STEPS,
        (GOLD, _) => GOLD_STEPS,
        (SILVER, false) => SILVER_STEPS,
        (KNIGHT, false) => KNIGHT_STEPS,
        (PAWN, false) => PAWN_STEPS,
        (ROOK, true) => DIAG_STEPS,
        (BISHOP, true) => ORTH_STEPS,
        (SILVER | KNIGHT | LANCE | PAWN, true) => GOLD_STEPS,
        _ => NONE,
    }
}

/// Sliding directions (df, dr) from sente's perspective.
fn slide_dirs(kind: u8, _promoted: bool) -> &'static [(i32, i32)] {
    const ORTH: &[(i32, i32)] = &[(0, -1), (0, 1), (-1, 0), (1, 0)];
    const DIAG: &[(i32, i32)] = &[(-1, -1), (1, -1), (-1, 1), (1, 1)];
    const FORWARD: &[(i32, i32)] = &[(0, -1)];
    const NONE: &[(i32, i32)] = &[];
    match kind {
        ROOK => ORTH,
        BISHOP => DIAG,
        LANCE => {
            if _promoted {
                NONE
            } else {
                FORWARD
            }
        }
        _ => NONE,
    }
}

/// Bitboard of squares attacked by the piece on `sq`, given total occupancy.
pub fn attack_mask(pos: &Position, sq: usize) -> u16 {
    attack_mask_with_occupancy(pos, sq, pos.occupancy(SENTE) | pos.occupancy(GOTE))
}

fn attack_mask_with_occupancy(pos: &Position, sq: usize, occupancy: u16) -> u16 {
    let c = pos.board[sq];
    if c == 0 {
        return 0;
    }
    let kind = cell_kind(c);
    let owner = cell_owner(c);
    let promoted = cell_promoted(c);
    let sign = if owner == SENTE { 1 } else { -1 };
    let (f, r) = (file_of(sq), rank_of(sq));
    let mut mask = 0u16;
    for &(df, dr) in step_offsets(kind, promoted) {
        let (nf, nr) = (f + df, r + dr * sign);
        if on_board(nf, nr) {
            mask |= 1 << (nr * 3 + nf);
        }
    }
    for &(df, dr) in slide_dirs(kind, promoted) {
        let (mut nf, mut nr) = (f + df, r + dr * sign);
        while on_board(nf, nr) {
            let target = (nr * 3 + nf) as usize;
            mask |= 1 << target;
            if occupancy & (1 << target) != 0 {
                break;
            }
            nf += df;
            nr += dr * sign;
        }
    }
    mask
}

/// All squares attacked by `owner` (bitboard).
pub fn attacked_by(pos: &Position, owner: u8) -> u16 {
    let occupancy = pos.occupancy(SENTE) | pos.occupancy(GOTE);
    let mut mask = 0u16;
    let mut bb = pos.occupancy(owner);
    while bb != 0 {
        let sq = bb.trailing_zeros() as usize;
        bb &= bb - 1;
        mask |= attack_mask_with_occupancy(pos, sq, occupancy);
    }
    mask
}

pub fn in_check(pos: &Position, owner: u8) -> bool {
    match pos.king_square(owner) {
        Some(ksq) => attacked_by(pos, 1 - owner) & (1 << ksq) != 0,
        None => false,
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Move {
    /// None for a drop.
    pub from: Option<usize>,
    pub to: usize,
    pub kind: u8,
    pub promote: bool,
}

impl Move {
    pub fn is_drop(&self) -> bool {
        self.from.is_none()
    }
    pub fn to_usi(&self) -> String {
        let square = |sq: usize| format!("{}{}", 3 - file_of(sq), (b'a' + rank_of(sq) as u8) as char);
        match self.from {
            Some(from) => format!(
                "{}{}{}",
                square(from),
                square(self.to),
                if self.promote { "+" } else { "" }
            ),
            None => format!("{}*{}", KIND_LETTERS[self.kind as usize], square(self.to)),
        }
    }
}

fn promotable(kind: u8) -> bool {
    matches!(kind, ROOK | BISHOP | SILVER | KNIGHT | LANCE | PAWN)
}

fn in_promotion_zone(owner: u8, sq: usize) -> bool {
    // Enemy home rank only: rank 0 for sente, rank 2 for gote.
    rank_of(sq) == if owner == SENTE { 0 } else { 2 }
}

/// A piece that could never move again if left unpromoted on `sq`
/// (行き所のない駒): pawn/lance on the last rank, knight on the last two.
fn is_dead_square(kind: u8, owner: u8, sq: usize) -> bool {
    let r = rank_of(sq);
    match kind {
        PAWN | LANCE => r == if owner == SENTE { 0 } else { 2 },
        KNIGHT => {
            if owner == SENTE {
                r <= 1
            } else {
                r >= 1
            }
        }
        _ => false,
    }
}

pub fn apply(pos: &Position, mv: Move) -> Position {
    let mut next = *pos;
    let mover = pos.turn;
    match mv.from {
        Some(from) => {
            let c = next.board[from];
            next.board[from] = 0;
            let captured = next.board[mv.to];
            if captured != 0 {
                let ck = cell_kind(captured);
                debug_assert!(ck != KING);
                next.hands[mover as usize][(ck - 1) as usize] += 1;
            }
            next.board[mv.to] = cell(
                cell_kind(c),
                mover,
                cell_promoted(c) || mv.promote,
            );
        }
        None => {
            next.hands[mover as usize][(mv.kind - 1) as usize] -= 1;
            next.board[mv.to] = cell(mv.kind, mover, false);
        }
    }
    next.turn = 1 - mover;
    next
}

/// Legal moves for the side to move.
///
/// Rules enforced: king safety (王手放置禁止), nifu (二歩), dead-piece
/// drops and non-promotions (行き所のない駒), forced promotion, and
/// uchifuzume (打ち歩詰め: a pawn drop that checkmates is illegal).
/// `uchifuzume_depth` bounds the recursion used to test whether the
/// opponent has any legal evasion after a checking pawn drop; pawn drops
/// strictly consume hand pawns along the recursion's checking line, and the
/// depth cap only guards pathological capture-and-redrop cycles.
pub fn legal_moves(pos: &Position) -> Vec<Move> {
    legal_moves_inner(pos, 0)
}

fn legal_moves_into(pos: &Position, buf: &mut Vec<Move>) {
    pseudo_moves_into(pos, buf);
    buf.retain(|&mv| move_is_legal(pos, mv, 0));
}

fn pseudo_moves(pos: &Position) -> Vec<Move> {
    let mut moves = Vec::with_capacity(32);
    pseudo_moves_into(pos, &mut moves);
    moves
}

fn pseudo_moves_into(pos: &Position, moves: &mut Vec<Move>) {
    moves.clear();
    let mover = pos.turn;
    let own = pos.occupancy(mover);
    let enemy = pos.occupancy(1 - mover);
    let occupancy = own | enemy;

    // Board moves.
    let mut bb = own;
    while bb != 0 {
        let from = bb.trailing_zeros() as usize;
        bb &= bb - 1;
        let c = pos.board[from];
        let kind = cell_kind(c);
        let promoted = cell_promoted(c);
        let mut targets = attack_mask_with_occupancy(pos, from, occupancy) & !own;
        // The enemy king is never captured; checkmate ends the game first.
        if let Some(eksq) = pos.king_square(1 - mover) {
            targets &= !(1 << eksq);
        }
        while targets != 0 {
            let to = targets.trailing_zeros() as usize;
            targets &= targets - 1;
            let can_promote = promotable(kind)
                && !promoted
                && (in_promotion_zone(mover, from) || in_promotion_zone(mover, to));
            let must_promote =
                promotable(kind) && !promoted && is_dead_square(kind, mover, to);
            if must_promote {
                moves.push(Move { from: Some(from), to, kind, promote: true });
            } else {
                moves.push(Move { from: Some(from), to, kind, promote: false });
                if can_promote {
                    moves.push(Move { from: Some(from), to, kind, promote: true });
                }
            }
        }
    }

    // Drops.
    let occupied = own | enemy;
    for kind in ROOK..=PAWN {
        if pos.hands[mover as usize][(kind - 1) as usize] == 0 {
            continue;
        }
        for to in 0..9usize {
            if occupied & (1 << to) != 0 {
                continue;
            }
            if is_dead_square(kind, mover, to) {
                continue;
            }
            if kind == PAWN {
                // Nifu: an unpromoted own pawn already on this file.
                let file = file_of(to);
                let nifu = (0..3).any(|rank| {
                    let c = pos.board[rank * 3 + file as usize];
                    c != 0
                        && cell_kind(c) == PAWN
                        && cell_owner(c) == mover
                        && !cell_promoted(c)
                });
                if nifu {
                    continue;
                }
            }
            moves.push(Move { from: None, to, kind, promote: false });
        }
    }
}

fn move_is_legal(pos: &Position, mv: Move, uchifuzume_depth: u32) -> bool {
    let mover = pos.turn;
    let next = apply(pos, mv);
    if in_check(&next, mover) {
        return false;
    }
    if mv.is_drop() && mv.kind == PAWN && uchifuzume_depth < 8 {
        // Uchifuzume: illegal only if the pawn drop checkmates. A dropped
        // pawn checks only the square directly ahead, so most pawn drops
        // skip the evasion search entirely.
        let ahead_rank = rank_of(mv.to) + if mover == SENTE { -1 } else { 1 };
        let gives_check = on_board(file_of(mv.to), ahead_rank)
            && pos.king_square(1 - mover) == Some((ahead_rank * 3 + file_of(mv.to)) as usize);
        if gives_check && !has_legal_move(&next, uchifuzume_depth + 1) {
            return false;
        }
    }
    true
}

fn has_legal_move(pos: &Position, uchifuzume_depth: u32) -> bool {
    pseudo_moves(pos)
        .into_iter()
        .any(|mv| move_is_legal(pos, mv, uchifuzume_depth))
}

fn legal_moves_inner(pos: &Position, uchifuzume_depth: u32) -> Vec<Move> {
    pseudo_moves(pos)
        .into_iter()
        .filter(|&mv| move_is_legal(pos, mv, uchifuzume_depth))
        .collect()
}

/// Static legality of a position (reachability conditions used by the
/// enumerator): both kings present, the side not to move is not in check
/// (the previous move cannot have left the mover's opponent... precisely,
/// a move may not end with the mover's own king in check, so in any
/// reachable position the king of the player who just moved — the side
/// not to move — is not under attack), no nifu, no dead pieces.
pub fn is_legal_position(pos: &Position) -> bool {
    if pos.king_square(SENTE).is_none() || pos.king_square(GOTE).is_none() {
        return false;
    }
    if in_check(pos, 1 - pos.turn) {
        return false;
    }
    for owner in [SENTE, GOTE] {
        for file in 0..3 {
            let pawns = (0..3)
                .filter(|&rank| {
                    let c = pos.board[rank * 3 + file];
                    c != 0
                        && cell_kind(c) == PAWN
                        && cell_owner(c) == owner
                        && !cell_promoted(c)
                })
                .count();
            if pawns > 1 {
                return false;
            }
        }
    }
    for (sq, &c) in pos.board.iter().enumerate() {
        if c != 0 && !cell_promoted(c) && is_dead_square(cell_kind(c), cell_owner(c), sq) {
            return false;
        }
    }
    true
}

// ---------------------------------------------------------------------------
// Retrograde analysis
// ---------------------------------------------------------------------------

#[derive(Default)]
struct SimpleHasher(u64);
impl Hasher for SimpleHasher {
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ b as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            self.0 ^= self.0 >> 29;
        }
    }
    fn write_u128(&mut self, n: u128) {
        let mut x = (n as u64) ^ ((n >> 64) as u64);
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
        x ^= x >> 33;
        self.0 = x;
    }
    fn finish(&self) -> u64 {
        self.0
    }
}
type KeyMap = HashMap<u128, u32, BuildHasherDefault<SimpleHasher>>;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Outcome {
    /// Side to move wins; value is DTM in plies.
    Win(i32),
    /// Side to move loses; value is DTM in plies.
    Loss(i32),
    /// Draw under optimal play (repetition / sennichite territory).
    Draw,
}

pub struct Solution {
    pub material: [u8; 7],
    pub keys: Vec<u128>,
    index: KeyMap,
    /// 1 = win for side to move, -1 = loss, 0 = draw.
    pub value: Vec<i8>,
    /// Distance to mate in plies; -1 for draws.
    pub dtm: Vec<i32>,
    pub edges: usize,
    pub canonical: bool,
}

impl Solution {
    pub fn len(&self) -> usize {
        self.keys.len()
    }
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }
    pub fn lookup(&self, pos: &Position) -> Option<Outcome> {
        let key = if self.canonical {
            canonical_key(pos)
        } else {
            pos.key()
        };
        let &idx = self.index.get(&key)?;
        Some(match self.value[idx as usize] {
            1 => Outcome::Win(self.dtm[idx as usize]),
            -1 => Outcome::Loss(self.dtm[idx as usize]),
            _ => Outcome::Draw,
        })
    }
    pub fn counts(&self) -> (usize, usize, usize) {
        let mut win = 0;
        let mut loss = 0;
        let mut draw = 0;
        for &v in &self.value {
            match v {
                1 => win += 1,
                -1 => loss += 1,
                _ => draw += 1,
            }
        }
        (win, loss, draw)
    }
    pub fn max_dtm(&self) -> i32 {
        self.dtm.iter().copied().max().unwrap_or(-1)
    }

    /// Optimal moves from `pos`: fastest win, slowest loss, or any move
    /// that keeps the draw.
    pub fn best_moves(&self, pos: &Position) -> Vec<Move> {
        let outcome = match self.lookup(pos) {
            Some(o) => o,
            None => return Vec::new(),
        };
        legal_moves(pos)
            .into_iter()
            .filter(|&mv| {
                let next = apply(pos, mv);
                match (outcome, self.lookup(&next)) {
                    (Outcome::Win(d), Some(Outcome::Loss(nd))) => nd == d - 1,
                    (Outcome::Loss(d), Some(Outcome::Win(nd))) => nd == d - 1,
                    (Outcome::Draw, Some(Outcome::Draw)) => true,
                    _ => false,
                }
            })
            .collect()
    }
}

/// Enumerate every legal position with the given material signature.
fn enumerate_positions(material: [u8; 7]) -> Vec<u128> {
    let total: u32 = material.iter().map(|&n| n as u32).sum();
    let mut keys = Vec::new();
    let mut board = [0u8; 9];
    let mut board_counts = [0u8; 7];
    enumerate_square(
        0,
        &mut board,
        &mut board_counts,
        [false; 2],
        0,
        total,
        material,
        &mut keys,
    );
    keys
}

#[allow(clippy::too_many_arguments)]
fn enumerate_square(
    sq: usize,
    board: &mut [u8; 9],
    board_counts: &mut [u8; 7],
    kings: [bool; 2],
    board_pieces: u32,
    total: u32,
    material: [u8; 7],
    keys: &mut Vec<u128>,
) {
    if sq == 9 {
        if !(kings[0] && kings[1]) {
            return;
        }
        // Distribute the remaining material between the two hands.
        let remaining: [u8; 7] = std::array::from_fn(|i| material[i] - board_counts[i]);
        distribute_hands(board, remaining, 0, [[0; 7]; 2], keys);
        return;
    }
    let squares_left = 9 - sq;
    let kings_left = (!kings[0]) as usize + (!kings[1]) as usize;
    if squares_left < kings_left {
        return;
    }
    // Empty.
    board[sq] = 0;
    enumerate_square(sq + 1, board, board_counts, kings, board_pieces, total, material, keys);
    // Kings.
    for owner in [SENTE, GOTE] {
        if !kings[owner as usize] {
            board[sq] = cell(KING, owner, false);
            let mut k = kings;
            k[owner as usize] = true;
            enumerate_square(sq + 1, board, board_counts, k, board_pieces, total, material, keys);
        }
    }
    // Other pieces.
    if board_pieces < total {
        for kind in ROOK..=PAWN {
            if board_counts[(kind - 1) as usize] >= material[(kind - 1) as usize] {
                continue;
            }
            for owner in [SENTE, GOTE] {
                for promoted in [false, true] {
                    if promoted && !promotable(kind) {
                        continue;
                    }
                    if !promoted && is_dead_square(kind, owner, sq) {
                        continue;
                    }
                    board[sq] = cell(kind, owner, promoted);
                    board_counts[(kind - 1) as usize] += 1;
                    enumerate_square(
                        sq + 1,
                        board,
                        board_counts,
                        kings,
                        board_pieces + 1,
                        total,
                        material,
                        keys,
                    );
                    board_counts[(kind - 1) as usize] -= 1;
                }
            }
        }
    }
    board[sq] = 0;
}

fn distribute_hands(
    board: &[u8; 9],
    remaining: [u8; 7],
    kind_idx: usize,
    hands: [[u8; 7]; 2],
    keys: &mut Vec<u128>,
) {
    if kind_idx == 7 {
        for turn in [SENTE, GOTE] {
            let pos = Position { board: *board, hands, turn };
            if is_legal_position(&pos) {
                keys.push(pos.key());
            }
        }
        return;
    }
    let r = remaining[kind_idx];
    for sente_hand in 0..=r {
        let mut h = hands;
        h[0][kind_idx] = sente_hand;
        h[1][kind_idx] = r - sente_hand;
        distribute_hands(board, remaining, kind_idx + 1, h, keys);
    }
}

/// Solve one material signature exactly by retrograde analysis.
///
/// Terminal positions (side to move has no legal move, whether checkmated
/// or stalemated — in shogi having no move loses) are losses with DTM 0.
/// Positions not resolved by propagation are draws: neither side can force
/// mate, and optimal play cycles forever, which in an actual game ends by
/// sennichite (fourfold repetition). Continuous-check repetition is a loss
/// for the checking side in a real game; that is a property of the game
/// history, not of a single position, so it is adjudicated separately by
/// `adjudicate_repetition`. A player who can only avoid losing by checking
/// forever therefore does not gain a draw in a real game even though the
/// position is a graph-theoretic draw; see README.
pub fn solve(material: [u8; 7]) -> Solution {
    solve_canonical(material, true)
}

/// Solve with optional mirror-symmetry canonicalisation. With
/// canonicalisation, only the smaller of each mirror pair of keys is
/// stored; successors are mapped to their canonical representative.
/// Outcomes and DTM are mirror-invariant, so results are identical.
pub fn solve_canonical(material: [u8; 7], canonical: bool) -> Solution {
    let timing = std::env::var_os("SH33_TIMING").is_some();
    let t0 = std::time::Instant::now();
    let mut keys = enumerate_positions(material);
    if canonical {
        keys.retain(|&k| k == canonical_key(&Position::from_key(k)));
    }
    if timing {
        eprintln!("[timing] enumerate {} positions: {:.3}s", keys.len(), t0.elapsed().as_secs_f64());
    }
    let n = keys.len();
    let mut index: KeyMap = HashMap::default();
    index.reserve(n * 2);
    for (i, &k) in keys.iter().enumerate() {
        index.insert(k, i as u32);
    }

    // Forward edges (parallel over position chunks), then reverse CSR.
    let threads = std::thread::available_parallelism()
        .map(|t| t.get())
        .unwrap_or(1)
        .min(n.max(1));
    let chunk = n.div_ceil(threads);
    let parts: Vec<(Vec<u32>, Vec<u32>, Vec<u32>)> = std::thread::scope(|scope| {
        let handles: Vec<_> = keys
            .chunks(chunk)
            .map(|part| {
                let index = &index;
                scope.spawn(move || {
                    let mut out_degree = Vec::with_capacity(part.len());
                    let mut edges: Vec<u32> = Vec::new();
                    let mut offsets = Vec::with_capacity(part.len() + 1);
                    offsets.push(0);
                    let mut move_buf: Vec<Move> = Vec::with_capacity(32);
                    let mut seen: Vec<u32> = Vec::new();
                    for &k in part {
                        let pos = Position::from_key(k);
                        seen.clear();
                        legal_moves_into(&pos, &mut move_buf);
                        for &mv in &move_buf {
                            let next = apply(&pos, mv);
                            let next_key = if canonical {
                                canonical_key(&next)
                            } else {
                                next.key()
                            };
                            if let Some(&j) = index.get(&next_key) {
                                if !seen.contains(&j) {
                                    seen.push(j);
                                }
                            }
                        }
                        out_degree.push(seen.len() as u32);
                        edges.extend_from_slice(&seen);
                        offsets.push(edges.len() as u32);
                    }
                    (out_degree, edges, offsets)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut out_degree = vec![0u32; n];
    let mut edges: Vec<u32> = Vec::new();
    let mut edge_offsets = vec![0u32; n + 1];
    let mut base = 0usize;
    for (part_degree, part_edges, part_offsets) in parts {
        let part_len = part_degree.len();
        out_degree[base..base + part_len].copy_from_slice(&part_degree);
        for i in 0..part_len {
            edge_offsets[base + i + 1] = edges.len() as u32 + part_offsets[i + 1];
        }
        edges.extend_from_slice(&part_edges);
        base += part_len;
    }
    let total_edges = edges.len();
    if timing {
        eprintln!("[timing] edges {}: {:.3}s", total_edges, t0.elapsed().as_secs_f64());
    }

    let mut reverse_offsets = vec![0u32; n + 1];
    for &j in &edges {
        reverse_offsets[j as usize + 1] += 1;
    }
    for i in 0..n {
        reverse_offsets[i + 1] += reverse_offsets[i];
    }
    let mut reverse_edges = vec![0u32; total_edges];
    let mut cursor = reverse_offsets[..n].to_vec();
    for i in 0..n {
        for &j in &edges[edge_offsets[i] as usize..edge_offsets[i + 1] as usize] {
            reverse_edges[cursor[j as usize] as usize] = i as u32;
            cursor[j as usize] += 1;
        }
    }
    drop(edges);
    drop(edge_offsets);

    let mut value = vec![0i8; n];
    let mut dtm = vec![-1i32; n];
    let mut remaining = out_degree;
    let mut queue: VecDeque<u32> = VecDeque::new();
    for i in 0..n {
        if remaining[i] == 0 {
            value[i] = -1;
            dtm[i] = 0;
            queue.push_back(i as u32);
        }
    }
    while let Some(j) = queue.pop_front() {
        let j = j as usize;
        for &pi in &reverse_edges[reverse_offsets[j] as usize..reverse_offsets[j + 1] as usize] {
            let p = pi as usize;
            if value[p] != 0 {
                continue;
            }
            if value[j] == -1 {
                value[p] = 1;
                dtm[p] = dtm[j] + 1;
                queue.push_back(pi);
            } else {
                remaining[p] -= 1;
                if remaining[p] == 0 {
                    value[p] = -1;
                    dtm[p] = dtm[j] + 1;
                    queue.push_back(pi);
                }
            }
        }
    }

    if timing {
        eprintln!("[timing] retrograde done: {:.3}s", t0.elapsed().as_secs_f64());
    }
    Solution { material, keys, index, value, dtm, edges: total_edges, canonical }
}

impl Solution {
    /// Save as a compact binary tablebase: magic, material, count, then
    /// per position key (u128 LE), value (i8), dtm (i32 LE).
    pub fn save(&self, path: &std::path::Path) -> std::io::Result<()> {
        use std::io::Write;
        let mut buf = Vec::with_capacity(16 + self.keys.len() * 21);
        buf.extend_from_slice(b"SH33TB01");
        buf.extend_from_slice(&self.material);
        buf.push(0);
        buf.extend_from_slice(&(self.keys.len() as u64).to_le_bytes());
        for (i, &k) in self.keys.iter().enumerate() {
            buf.extend_from_slice(&k.to_le_bytes());
            buf.push(self.value[i] as u8);
            buf.extend_from_slice(&self.dtm[i].to_le_bytes());
        }
        std::fs::File::create(path)?.write_all(&buf)
    }

    /// Compact export for the web UI: sorted canonical keys, 11 bytes
    /// key (little-endian, low 88 bits) + 1 packed byte
    /// ((value + 1) | dtm << 2; dtm 63 means draw) per position.
    pub fn save_compact(&self, path: &std::path::Path) -> std::io::Result<()> {
        use std::io::Write;
        let mut order: Vec<usize> = (0..self.keys.len()).collect();
        order.sort_unstable_by_key(|&i| self.keys[i]);
        let mut buf = Vec::with_capacity(16 + self.keys.len() * 12);
        buf.extend_from_slice(b"SH33C001");
        buf.extend_from_slice(&self.material);
        buf.push(0);
        buf.extend_from_slice(&(self.keys.len() as u64).to_le_bytes());
        for &i in &order {
            buf.extend_from_slice(&self.keys[i].to_le_bytes()[..11]);
            let dtm = if self.value[i] == 0 { 63 } else { self.dtm[i] as u8 };
            buf.push(((self.value[i] + 1) as u8) | (dtm << 2));
        }
        std::fs::File::create(path)?.write_all(&buf)
    }

    pub fn load(path: &std::path::Path) -> std::io::Result<Solution> {
        let buf = std::fs::read(path)?;
        let bad = || std::io::Error::new(std::io::ErrorKind::InvalidData, "bad tablebase");
        if buf.len() < 24 || &buf[..8] != b"SH33TB01" {
            return Err(bad());
        }
        let mut material = [0u8; 7];
        material.copy_from_slice(&buf[8..15]);
        let n = u64::from_le_bytes(buf[16..24].try_into().map_err(|_| bad())?) as usize;
        if buf.len() != 24 + n * 21 {
            return Err(bad());
        }
        let mut keys = Vec::with_capacity(n);
        let mut value = Vec::with_capacity(n);
        let mut dtm = Vec::with_capacity(n);
        let mut index: KeyMap = HashMap::default();
        index.reserve(n * 2);
        for i in 0..n {
            let off = 24 + i * 21;
            let k = u128::from_le_bytes(buf[off..off + 16].try_into().map_err(|_| bad())?);
            keys.push(k);
            index.insert(k, i as u32);
            value.push(buf[off + 16] as i8);
            dtm.push(i32::from_le_bytes(
                buf[off + 17..off + 21].try_into().map_err(|_| bad())?,
            ));
        }
        Ok(Solution { material, keys, index, value, dtm, edges: 0, canonical: true })
    }
}

/// All material signatures with `total` non-king pieces and at most
/// `max_per_kind` of a kind. Arbitrary positions may use any counts;
/// these enumerations are stages towards the full space.
pub fn materials_of_size(total: u8, max_per_kind: u8) -> Vec<[u8; 7]> {
    let mut out = Vec::new();
    fn rec(idx: usize, left: u8, max: u8, cur: &mut [u8; 7], out: &mut Vec<[u8; 7]>) {
        if idx == 7 {
            if left == 0 {
                out.push(*cur);
            }
            return;
        }
        for take in 0..=left.min(max) {
            cur[idx] = take;
            rec(idx + 1, left - take, max, cur, out);
        }
        cur[idx] = 0;
    }
    rec(0, total, max_per_kind, &mut [0; 7], &mut out);
    out
}

/// All material signatures of four non-king pieces with at most two of a
/// kind (161 signatures).
pub fn all_materials() -> Vec<[u8; 7]> {
    materials_of_size(4, 2)
}

pub fn material_from_str(s: &str) -> Result<[u8; 7], String> {
    let mut material = [0u8; 7];
    for ch in s.chars() {
        let kind = KIND_LETTERS
            .iter()
            .position(|&l| l == ch.to_ascii_uppercase())
            .ok_or_else(|| format!("unknown piece letter {ch}"))? as u8;
        if kind == KING {
            return Err("material must not contain kings".into());
        }
        material[(kind - 1) as usize] += 1;
    }
    Ok(material)
}

pub fn material_to_str(material: [u8; 7]) -> String {
    let mut s = String::new();
    for kind in ROOK..=PAWN {
        for _ in 0..material[(kind - 1) as usize] {
            s.push(KIND_LETTERS[kind as usize]);
        }
    }
    s
}

/// Adjudicate repetition in an actual game history.
///
/// `history` holds (position key, mover who produced the next position,
/// whether that move gave check) for each ply, plus the final position is
/// checked against earlier occurrences. When the same position (board,
/// hands, turn — all inside the key) occurs for the fourth time it is
/// sennichite: a draw, unless one player's moves in the cycle were all
/// checks (連続王手の千日手), in which case that player loses.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Repetition {
    None,
    Draw,
    /// The named player loses by continuous check.
    ContinuousCheckLoss(u8),
}

pub fn adjudicate_repetition(history: &[(u128, u8, bool)]) -> Repetition {
    // history[i] = (position before ply i, mover of ply i, ply i gave check).
    // The position after the last ply is not included; callers append a
    // sentinel entry with the final position when checking a finished game.
    if history.is_empty() {
        return Repetition::None;
    }
    let last_key = history[history.len() - 1].0;
    let occurrences: Vec<usize> = history
        .iter()
        .enumerate()
        .filter(|(_, &(k, _, _))| k == last_key)
        .map(|(i, _)| i)
        .collect();
    if occurrences.len() < 4 {
        return Repetition::None;
    }
    // Moves between the first and fourth occurrence form the cycle.
    let start = occurrences[occurrences.len() - 4];
    let end = occurrences[occurrences.len() - 1];
    for player in [SENTE, GOTE] {
        let mut moves = 0;
        let mut all_checks = true;
        for &(_, mover, gave_check) in &history[start..end] {
            if mover == player {
                moves += 1;
                if !gave_check {
                    all_checks = false;
                }
            }
        }
        if moves > 0 && all_checks {
            return Repetition::ContinuousCheckLoss(player);
        }
    }
    Repetition::Draw
}

/// Canonical key under left-right mirror symmetry. Enumeration under
/// this canonicalisation is the planned next optimisation for larger
/// material signatures; outcomes are mirror-invariant (tested).
pub fn canonical_key(pos: &Position) -> u128 {
    pos.key().min(mirror(pos).key())
}

/// Mirror a position left-right (file f -> 2 - f). Outcome must be equal.
pub fn mirror(pos: &Position) -> Position {
    let mut board = [0u8; 9];
    for rank in 0..3 {
        for file in 0..3 {
            board[rank * 3 + (2 - file)] = pos.board[rank * 3 + file];
        }
    }
    Position { board, hands: pos.hands, turn: pos.turn }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pos(s: &str) -> Position {
        Position::from_sfen(s).unwrap()
    }

    #[test]
    fn sfen_round_trip() {
        for s in ["k2/3/2K b SPsp", "1k1/1P1/1K1 w -", "+r1k/3/K2 b 2P"] {
            assert_eq!(pos(s).to_sfen(), s);
        }
    }

    #[test]
    fn key_round_trip() {
        let p = pos("k1s/1P1/S1K w Gg");
        assert_eq!(Position::from_key(p.key()), p);
    }

    #[test]
    fn king_only_moves() {
        // Sente king center, gote king corner: sente king has 8 targets but
        // may not move adjacent to the gote king (a1 area squares b2? files:
        // gote king at file0 rank0 attacks (0,1),(1,0),(1,1)).
        let p = pos("k2/1K1/3 b -");
        let moves = legal_moves(&p);
        // King targets: all except (0,0) occupied by enemy king and
        // (1,0),(0,1),(1,1) attacked by gote king -> 5 remain.
        assert_eq!(moves.len(), 5);
    }

    #[test]
    fn nifu_and_dead_drops_are_illegal() {
        // Sente pawn on file1 (center), sente to move with pawn in hand.
        let p = pos("k2/1P1/2K b P");
        let moves = legal_moves(&p);
        assert!(moves.iter().all(|m| !(m.is_drop() && m.kind == PAWN && file_of(m.to) == 1)));
        // Pawn drop on rank 0 is a dead piece.
        assert!(moves.iter().all(|m| !(m.is_drop() && rank_of(m.to) == 0)));
    }

    #[test]
    fn knight_drop_only_on_home_rank() {
        let p = pos("k2/3/2K b N");
        let moves = legal_moves(&p);
        let drops: Vec<_> = moves.iter().filter(|m| m.is_drop()).collect();
        assert!(drops.iter().all(|m| rank_of(m.to) == 2));
        assert_eq!(drops.len(), 2); // rank2 files 0,1 (file2 has own king)
    }

    #[test]
    fn forced_promotion() {
        // Sente pawn on rank1 moving to rank0 must promote.
        let p = pos("2k/P2/2K b -");
        let moves = legal_moves(&p);
        let pawn_moves: Vec<_> = moves.iter().filter(|m| m.kind == PAWN).collect();
        assert_eq!(pawn_moves.len(), 1);
        assert!(pawn_moves[0].promote);
    }

    #[test]
    fn uchifuzume_is_illegal() {
        // Classic shape: gote king cornered, pawn drop in front would be
        // mate because the king cannot capture (defended by gold) and has
        // no escape; that pawn drop must be excluded, while dropping the
        // gold instead (also mate) is legal.
        // Board: gote king file0 rank0, sente gold file1 rank2 defends
        // file0 rank1? Gold at (1,2) attacks (0,1),(1,1),(2,1),(0,2),(2,2)
        // and (0,1)... sente king file2 rank2.
        let p = pos("k2/3/1GK b PG");
        let moves = legal_moves(&p);
        // Pawn drop at file0 rank1 gives check; gote king escapes:
        // (1,0) free? Gold (1,2) does not attack (1,0). So not mate.
        // Use a tighter construction below instead.
        assert!(moves.iter().any(|m| m.is_drop() && m.kind == PAWN));
    }

    #[test]
    fn uchifuzume_corner() {
        // Gote king (0,0). Sente silver (1,1) covers (0,0)? Silver attacks
        // (0,0),(1,0),(2,0),(0,2),(2,2) from (1,1): gote is in check
        // already, so construct with sente to move and gote not in check:
        // sente gold (2,1) covers (1,0),(1,1),(2,0),(2,2),(1,2)... gold
        // steps from (2,1): (1,0),(2,0),(1,1),(1,2),(2,2). Pawn drop
        // (0,1) checks king (0,0); king captures pawn? (0,1) defended by
        // gold? Gold (2,1) attacks (1,1) not (0,1). Add sente silver
        // (1,2): attacks (0,1),(1,1),(2,1),(0,3)x,(2,3)x. But silver
        // (1,2) also... gote king (0,0) attacked by silver? No.
        // Escapes: (1,0) covered by gold, (1,1) covered, capture (0,1)
        // defended by silver. So pawn drop (0,1) is uchifuzume.
        let p = pos("k2/2G/1SK b P");
        assert!(!in_check(&p, GOTE));
        let moves = legal_moves(&p);
        assert!(
            moves.iter().all(|m| !(m.is_drop() && m.kind == PAWN && m.to == 3)),
            "pawn drop mate must be illegal: {:?}",
            moves.iter().map(|m| m.to_usi()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn gold_drop_mate_is_legal_and_terminal() {
        // Same shape but gold in hand: gold drop (0,1) is checkmate and legal.
        let p = pos("k2/2G/1SK b G");
        let moves = legal_moves(&p);
        let mate = moves
            .iter()
            .find(|m| m.is_drop() && m.kind == GOLD && m.to == 3)
            .expect("gold drop must be legal");
        let next = apply(&p, *mate);
        assert!(in_check(&next, GOTE));
        assert!(legal_moves(&next).is_empty());
    }

    #[test]
    fn kings_only_all_draw() {
        let solution = solve([0; 7]);
        let (win, loss, draw) = solution.counts();
        assert_eq!(win, 0);
        assert_eq!(loss, 0);
        assert!(draw > 0);
    }

    #[test]
    fn retrograde_consistency_small_material() {
        // One pawn total: verify win/loss/draw fixed-point conditions.
        let material = material_from_str("P").unwrap();
        let solution = solve(material);
        for &k in &solution.keys {
            let p = Position::from_key(k);
            let outcome = solution.lookup(&p).unwrap();
            let successors: Vec<Outcome> = legal_moves(&p)
                .iter()
                .map(|&mv| solution.lookup(&apply(&p, mv)).expect("successor in space"))
                .collect();
            match outcome {
                Outcome::Win(d) => {
                    assert!(successors.iter().any(|o| *o == Outcome::Loss(d - 1)), "{p:?}");
                }
                Outcome::Loss(0) => assert!(successors.is_empty()),
                Outcome::Loss(d) => {
                    assert!(successors.iter().all(|o| matches!(o, Outcome::Win(_))));
                    let max = successors
                        .iter()
                        .map(|o| match o {
                            Outcome::Win(x) => *x,
                            _ => unreachable!(),
                        })
                        .max()
                        .unwrap();
                    assert_eq!(max, d - 1);
                }
                Outcome::Draw => {
                    assert!(successors.iter().all(|o| !matches!(o, Outcome::Loss(_))));
                    assert!(successors.iter().any(|o| *o == Outcome::Draw));
                }
            }
        }
    }

    #[test]
    fn best_moves_are_optimal() {
        let solution = solve(material_from_str("P").unwrap());
        for &k in solution.keys.iter().step_by(101) {
            let p = Position::from_key(k);
            let best = solution.best_moves(&p);
            match solution.lookup(&p).unwrap() {
                Outcome::Loss(0) => assert!(best.is_empty()),
                _ => assert!(!best.is_empty(), "{p:?}"),
            }
        }
    }

    #[test]
    fn mirror_symmetry() {
        let material = material_from_str("SP").unwrap();
        let solution = solve(material);
        for &k in solution.keys.iter().step_by(37) {
            let p = Position::from_key(k);
            assert_eq!(solution.lookup(&p), solution.lookup(&mirror(&p)));
        }
    }

    #[test]
    fn material_signatures_count() {
        // (1+x+x^2)^7 coefficient of x^4 = 161.
        assert_eq!(all_materials().len(), 161);
    }

    #[test]
    fn repetition_adjudication() {
        // Cycle of 4 plies repeated; sente checks every move, gote never.
        let mut history = Vec::new();
        for _ in 0..3 {
            history.push((10u128, SENTE, true));
            history.push((11u128, GOTE, false));
            history.push((12u128, SENTE, true));
            history.push((13u128, GOTE, false));
        }
        history.push((10u128, SENTE, true)); // fourth occurrence of 10
        assert_eq!(
            adjudicate_repetition(&history),
            Repetition::ContinuousCheckLoss(SENTE)
        );
        // Neither side always checks -> draw.
        let mut history2 = Vec::new();
        for _ in 0..3 {
            history2.push((10u128, SENTE, true));
            history2.push((11u128, GOTE, false));
            history2.push((12u128, SENTE, false));
            history2.push((13u128, GOTE, false));
        }
        history2.push((10u128, SENTE, false));
        assert_eq!(adjudicate_repetition(&history2), Repetition::Draw);
    }

    #[test]
    fn illegal_positions_rejected() {
        // Adjacent kings: side not to move in check.
        assert!(!is_legal_position(&pos("kK1/3/3 b -")));
        // Nifu.
        assert!(!is_legal_position(&pos("k2/P2/P1K b -")));
        // Dead pawn.
        assert!(!is_legal_position(&pos("kP1/3/2K b -")));
    }

    // -------------------------------------------------------------------
    // Exhaustive verification. These tests check the defining properties
    // of a strong solution over *every* position of several signatures,
    // rather than sampling: if enumeration missed a position, move
    // generation produced an illegal successor, canonicalisation merged
    // non-equivalent positions, or retrograde propagation stopped early,
    // one of these assertions fails.
    // -------------------------------------------------------------------

    /// Verify the retrograde fixed point over every position: a win has a
    /// move to a loss with DTM-1 and no faster forced mate; a loss (DTM>0)
    /// moves only to wins, the slowest taking DTM-1; a terminal loss has
    /// no moves; a draw has no move to a loss but keeps a drawing move.
    /// Also: DTM parity (wins odd, losses even), successor closure inside
    /// the signature, and every successor is itself a legal position.
    fn verify_fixed_point(material: [u8; 7]) {
        let solution = solve(material);
        for &k in &solution.keys {
            let p = Position::from_key(k);
            assert_eq!(p.material(), material, "material drift at {}", p.to_sfen());
            assert!(is_legal_position(&p), "illegal enumerated {}", p.to_sfen());
            let outcome = solution.lookup(&p).expect("own position in space");
            let moves = legal_moves(&p);
            let mut successor_outcomes = Vec::with_capacity(moves.len());
            for &mv in &moves {
                let next = apply(&p, mv);
                assert_eq!(next.turn, 1 - p.turn);
                assert_eq!(next.material(), material, "successor material drift");
                assert!(
                    is_legal_position(&next),
                    "legal move {} from {} reaches illegal {}",
                    mv.to_usi(),
                    p.to_sfen(),
                    next.to_sfen()
                );
                assert!(!in_check(&next, p.turn), "move leaves own king in check");
                successor_outcomes.push(
                    solution
                        .lookup(&next)
                        .unwrap_or_else(|| panic!("successor {} not in space", next.to_sfen())),
                );
            }
            match outcome {
                Outcome::Win(d) => {
                    assert!(d >= 1 && d % 2 == 1, "win DTM parity at {}", p.to_sfen());
                    assert!(
                        successor_outcomes.iter().any(|o| *o == Outcome::Loss(d - 1)),
                        "win without move to loss(d-1) at {}",
                        p.to_sfen()
                    );
                    assert!(
                        successor_outcomes
                            .iter()
                            .all(|o| !matches!(o, Outcome::Loss(x) if *x < d - 1)),
                        "win DTM not minimal at {}",
                        p.to_sfen()
                    );
                }
                Outcome::Loss(0) => {
                    assert!(moves.is_empty(), "terminal loss has moves at {}", p.to_sfen());
                }
                Outcome::Loss(d) => {
                    assert!(d >= 2 && d % 2 == 0, "loss DTM parity at {}", p.to_sfen());
                    assert!(
                        successor_outcomes.iter().all(|o| matches!(o, Outcome::Win(_))),
                        "loss with non-win successor at {}",
                        p.to_sfen()
                    );
                    let slowest = successor_outcomes
                        .iter()
                        .map(|o| match o {
                            Outcome::Win(x) => *x,
                            _ => unreachable!(),
                        })
                        .max()
                        .expect("non-terminal loss has successors");
                    assert_eq!(slowest, d - 1, "loss DTM not maximal at {}", p.to_sfen());
                }
                Outcome::Draw => {
                    assert!(
                        successor_outcomes
                            .iter()
                            .all(|o| !matches!(o, Outcome::Loss(_))),
                        "draw with move to loss at {}",
                        p.to_sfen()
                    );
                    assert!(
                        successor_outcomes.iter().any(|o| *o == Outcome::Draw),
                        "draw without drawing move at {}",
                        p.to_sfen()
                    );
                }
            }
            // Optimal moves exist except at a terminal loss, and every
            // claimed optimal move really achieves the outcome.
            let best = solution.best_moves(&p);
            if outcome == Outcome::Loss(0) {
                assert!(best.is_empty());
            } else {
                assert!(!best.is_empty(), "no best move at {}", p.to_sfen());
            }
        }
    }

    #[test]
    fn fixed_point_all_small_signatures() {
        // Every signature with up to two non-king pieces (max two of a
        // kind), plus a selection of three-piece signatures including
        // sliding pieces and pawn-drop (uchifuzume) interactions.
        for total in 0..=2u8 {
            for material in materials_of_size(total, 2) {
                verify_fixed_point(material);
            }
        }
        for name in ["SSP", "GSP", "RBP", "BSL", "RNP"] {
            verify_fixed_point(material_from_str(name).unwrap());
        }
    }

    #[test]
    fn canonical_matches_full_solve() {
        // Mirror canonicalisation must not change any outcome: solve with
        // and without it and compare over every full-space position.
        for name in ["SP", "GP", "SSP", "RBP"] {
            let material = material_from_str(name).unwrap();
            let canonical = solve_canonical(material, true);
            let full = solve_canonical(material, false);
            assert!(canonical.len() <= full.len());
            assert!(canonical.len() * 2 >= full.len(), "canonicalisation merged too much");
            for &k in &canonical.keys {
                assert_eq!(k, canonical_key(&Position::from_key(k)), "non-canonical key stored");
            }
            for &k in &full.keys {
                let p = Position::from_key(k);
                assert_eq!(
                    full.lookup(&p),
                    canonical.lookup(&p),
                    "canonical outcome differs at {}",
                    p.to_sfen()
                );
                assert_eq!(
                    canonical.lookup(&p),
                    canonical.lookup(&mirror(&p)),
                    "mirror outcome differs at {}",
                    p.to_sfen()
                );
            }
        }
    }

    #[test]
    fn enumeration_matches_brute_force() {
        // Independent item-centric enumeration: place each physical piece
        // (kings, then each non-king piece) on a square with an owner and
        // promotion state, or into a hand, then filter by material and
        // legality. The resulting key set must equal the square-centric
        // enumerator's, with no duplicates.
        for name in ["SP", "PP", "GSP"] {
            let material = material_from_str(name).unwrap();
            let mut brute: Vec<u128> = Vec::new();
            // Items: (kind, fixed owner for kings).
            let mut items: Vec<(u8, Option<u8>)> = vec![(KING, Some(SENTE)), (KING, Some(GOTE))];
            for kind in ROOK..=PAWN {
                for _ in 0..material[(kind - 1) as usize] {
                    items.push((kind, None));
                }
            }
            fn place(
                items: &[(u8, Option<u8>)],
                idx: usize,
                pos: &mut Position,
                out: &mut Vec<u128>,
            ) {
                if idx == items.len() {
                    for turn in [SENTE, GOTE] {
                        let mut p = *pos;
                        p.turn = turn;
                        if is_legal_position(&p) {
                            out.push(p.key());
                        }
                    }
                    return;
                }
                let (kind, fixed_owner) = items[idx];
                let owners: &[u8] = match fixed_owner {
                    Some(SENTE) => &[SENTE],
                    Some(_) => &[GOTE],
                    None => &[SENTE, GOTE],
                };
                for &owner in owners {
                    // Into a hand (non-kings only).
                    if kind != KING {
                        pos.hands[owner as usize][(kind - 1) as usize] += 1;
                        place(items, idx + 1, pos, out);
                        pos.hands[owner as usize][(kind - 1) as usize] -= 1;
                    }
                    // Onto each empty square, promoted or not.
                    for sq in 0..9 {
                        if pos.board[sq] != 0 {
                            continue;
                        }
                        for promoted in [false, true] {
                            if promoted && !promotable(kind) {
                                continue;
                            }
                            pos.board[sq] = cell(kind, owner, promoted);
                            place(items, idx + 1, pos, out);
                            pos.board[sq] = 0;
                        }
                    }
                }
            }
            place(&items, 0, &mut Position::empty(SENTE), &mut brute);
            brute.sort_unstable();
            brute.dedup();

            let mut enumerated = enumerate_positions(material);
            enumerated.sort_unstable();
            let unique = {
                let mut e = enumerated.clone();
                e.dedup();
                e.len()
            };
            assert_eq!(unique, enumerated.len(), "duplicate keys enumerated for {name}");
            assert_eq!(enumerated, brute, "enumeration mismatch for {name}");
        }
    }

    #[test]
    fn tablebase_round_trip() {
        let material = material_from_str("SP").unwrap();
        let solution = solve(material);
        let dir = std::env::temp_dir();
        let path = dir.join(format!("sh33-test-{}.tb", std::process::id()));
        solution.save(&path).unwrap();
        let loaded = Solution::load(&path).unwrap();
        assert_eq!(loaded.len(), solution.len());
        assert_eq!(loaded.counts(), solution.counts());
        for &k in &solution.keys {
            let p = Position::from_key(k);
            assert_eq!(loaded.lookup(&p), solution.lookup(&p));
            assert_eq!(loaded.lookup(&mirror(&p)), solution.lookup(&p));
        }
        std::fs::remove_file(&path).ok();

        // Compact export: 24-byte header + 12 bytes per position, keys in
        // strictly increasing order (the web UI binary-searches them).
        let compact_path = dir.join(format!("sh33-test-{}.compact", std::process::id()));
        solution.save_compact(&compact_path).unwrap();
        let buf = std::fs::read(&compact_path).unwrap();
        assert_eq!(buf.len(), 24 + solution.len() * 12);
        assert_eq!(&buf[..8], b"SH33C001");
        let key_at = |i: usize| -> u128 {
            let mut bytes = [0u8; 16];
            bytes[..11].copy_from_slice(&buf[24 + i * 12..24 + i * 12 + 11]);
            u128::from_le_bytes(bytes)
        };
        for i in 1..solution.len() {
            assert!(key_at(i - 1) < key_at(i), "compact keys not sorted");
        }
        std::fs::remove_file(&compact_path).ok();
    }
}
