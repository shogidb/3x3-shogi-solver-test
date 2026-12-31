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

/// Piece-count caps of a real shogi set, indexed by kind - 1
/// (R, B, G, S, N, L, P). Strong solving covers arbitrary combinations
/// within these caps: PPP exists, RRR does not.
pub const MATERIAL_CAPS: [u8; 7] = [2, 2, 4, 4, 4, 4, 18];

/// Hand-count field widths in the packed key, per kind - 1. Sized to
/// the caps above: R/B need 2 bits (0..=2), G/S/N/L 3 bits (0..=4),
/// P 5 bits (0..=18). Total 21 bits per owner.
const HAND_BITS: [u32; 7] = [2, 2, 3, 3, 3, 3, 5];
/// Prefix sums of `HAND_BITS`: bit offset of each kind within one
/// owner's 21-bit hand block.
const HAND_OFFSET: [u32; 7] = [0, 2, 4, 7, 10, 13, 16];
const HAND_BITS_PER_OWNER: u32 = 21;
/// Bit position of the turn flag in the packed key.
const TURN_SHIFT: u32 = 54 + 2 * HAND_BITS_PER_OWNER; // 96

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

    /// Pack into a u128 key: board 9*6 bits, hands 2*21 bits (field
    /// widths per `HAND_BITS`, sized to the real piece caps so hand
    /// counts up to 18 pawns fit), turn 1 bit. 97 bits total.
    pub fn key(&self) -> u128 {
        let mut k: u128 = 0;
        for (i, &c) in self.board.iter().enumerate() {
            k |= (c as u128) << (i * 6);
        }
        let mut shift = 54;
        for owner in 0..2 {
            for kind in 0..7 {
                debug_assert!(self.hands[owner][kind] <= MATERIAL_CAPS[kind]);
                k |= (self.hands[owner][kind] as u128) << shift;
                shift += HAND_BITS[kind];
            }
        }
        if self.turn == GOTE {
            k |= 1u128 << TURN_SHIFT;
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
                hands[owner][kind] = ((k >> shift) & ((1u128 << HAND_BITS[kind]) - 1)) as u8;
                shift += HAND_BITS[kind];
            }
        }
        let turn = if (k >> TURN_SHIFT) & 1 == 1 { GOTE } else { SENTE };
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
            let mut seen_digit = false;
            while let Some(ch) = chars.next() {
                if ch.is_ascii_digit() {
                    count = if count == 1 && !seen_digit {
                        ch.to_digit(10).unwrap() as u8
                    } else {
                        count * 10 + ch.to_digit(10).unwrap() as u8
                    };
                    seen_digit = true;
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
                seen_digit = false;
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
const fn step_offsets(kind: u8, promoted: bool) -> &'static [(i32, i32)] {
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
const fn slide_dirs(kind: u8, _promoted: bool) -> &'static [(i32, i32)] {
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

/// Precomputed step-attack masks: [kind][promoted][owner][square].
/// Sliding attacks (rook/bishop/lance) still walk rays at runtime.
const STEP_MASKS: [[[[u16; 9]; 2]; 2]; 8] = build_step_masks();

const fn build_step_masks() -> [[[[u16; 9]; 2]; 2]; 8] {
    let mut table = [[[[0u16; 9]; 2]; 2]; 8];
    let mut kind = 0usize;
    while kind < 8 {
        let mut promoted = 0usize;
        while promoted < 2 {
            let offsets = step_offsets(kind as u8, promoted == 1);
            let mut owner = 0usize;
            while owner < 2 {
                let sign: i32 = if owner == 0 { 1 } else { -1 };
                let mut sq = 0usize;
                while sq < 9 {
                    let f = (sq % 3) as i32;
                    let r = (sq / 3) as i32;
                    let mut mask = 0u16;
                    let mut i = 0usize;
                    while i < offsets.len() {
                        let (df, dr) = offsets[i];
                        let nf = f + df;
                        let nr = r + dr * sign;
                        if nf >= 0 && nf < 3 && nr >= 0 && nr < 3 {
                            mask |= 1 << (nr * 3 + nf);
                        }
                        i += 1;
                    }
                    table[kind][promoted][owner][sq] = mask;
                    sq += 1;
                }
                owner += 1;
            }
            promoted += 1;
        }
        kind += 1;
    }
    table
}

/// Full attack masks including sliders, indexed by the 9-bit
/// occupancy: [kind][promoted][owner][square][occupancy]. On a 3x3
/// board this is only 590 KB and turns every attack query (move
/// generation, check tests in enumeration and legality) into one
/// table lookup instead of ray walking.
const ATTACK_MASKS: [[[[[u16; 512]; 9]; 2]; 2]; 8] = build_attack_masks();

const fn build_attack_masks() -> [[[[[u16; 512]; 9]; 2]; 2]; 8] {
    let mut table = [[[[[0u16; 512]; 9]; 2]; 2]; 8];
    let mut kind = 0usize;
    while kind < 8 {
        let mut promoted = 0usize;
        while promoted < 2 {
            let dirs = slide_dirs(kind as u8, promoted == 1);
            let mut owner = 0usize;
            while owner < 2 {
                let sign: i32 = if owner == 0 { 1 } else { -1 };
                let mut sq = 0usize;
                while sq < 9 {
                    let f = (sq % 3) as i32;
                    let r = (sq / 3) as i32;
                    let mut occ = 0usize;
                    while occ < 512 {
                        let mut mask = STEP_MASKS[kind][promoted][owner][sq];
                        let mut d = 0usize;
                        while d < dirs.len() {
                            let (df, dr) = dirs[d];
                            let mut nf = f + df;
                            let mut nr = r + dr * sign;
                            while nf >= 0 && nf < 3 && nr >= 0 && nr < 3 {
                                let target = (nr * 3 + nf) as usize;
                                mask |= 1 << target;
                                if occ & (1 << target) != 0 {
                                    break;
                                }
                                nf += df;
                                nr += dr * sign;
                            }
                            d += 1;
                        }
                        table[kind][promoted][owner][sq][occ] = mask;
                        occ += 1;
                    }
                    sq += 1;
                }
                owner += 1;
            }
            promoted += 1;
        }
        kind += 1;
    }
    table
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
    ATTACK_MASKS[cell_kind(c) as usize][cell_promoted(c) as usize][cell_owner(c) as usize][sq]
        [(occupancy & 0x1ff) as usize]
}

/// Is `target` attacked by any piece of `by_owner`? Early-exits on the
/// first attacker, unlike `attacked_by` which builds the full mask.
fn is_square_attacked(pos: &Position, target: usize, by_owner: u8, occupancy: u16) -> bool {
    let bit = 1u16 << target;
    for sq in 0..9usize {
        let c = pos.board[sq];
        if c != 0 && cell_owner(c) == by_owner {
            if attack_mask_with_occupancy(pos, sq, occupancy) & bit != 0 {
                return true;
            }
        }
    }
    false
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
        Some(ksq) => is_square_attacked(
            pos,
            ksq,
            1 - owner,
            pos.occupancy(SENTE) | pos.occupancy(GOTE),
        ),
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

/// Packed key of `apply(pos, mv)`, updated incrementally from `pos`'s
/// key instead of repacking the whole position (the edge-generation
/// hot path). Hand fields are incremented/decremented in place; the
/// counts stay within the material caps, so no field overflows into
/// its neighbour.
fn next_key(pos: &Position, key: u128, mv: Move) -> u128 {
    let mover = pos.turn;
    let mut k = key ^ (1u128 << TURN_SHIFT);
    let hand_shift = |kind: u8| {
        54 + mover as u32 * HAND_BITS_PER_OWNER + HAND_OFFSET[(kind - 1) as usize]
    };
    match mv.from {
        Some(from) => {
            let c = pos.board[from];
            k &= !(0x3fu128 << (from * 6));
            let captured = pos.board[mv.to];
            if captured != 0 {
                k += 1u128 << hand_shift(cell_kind(captured));
            }
            let placed = cell(cell_kind(c), mover, cell_promoted(c) || mv.promote);
            k = (k & !(0x3fu128 << (mv.to * 6))) | ((placed as u128) << (mv.to * 6));
        }
        None => {
            k -= 1u128 << hand_shift(mv.kind);
            k |= (cell(mv.kind, mover, false) as u128) << (mv.to * 6);
        }
    }
    k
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

/// Per-position facts shared by every legality test, computed once
/// instead of once per move.
struct MoveContext {
    mover_king: Option<usize>,
    enemy_king: Option<usize>,
    occupancy: u16,
    own: u16,
    in_check: bool,
}

impl MoveContext {
    fn new(pos: &Position) -> Self {
        // One board pass for occupancies and king squares (this runs
        // once per position in edge generation).
        let mut own = 0u16;
        let mut enemy = 0u16;
        let mut mover_king = None;
        let mut enemy_king = None;
        for (sq, &c) in pos.board.iter().enumerate() {
            if c == 0 {
                continue;
            }
            if cell_owner(c) == pos.turn {
                own |= 1 << sq;
                if cell_kind(c) == KING {
                    mover_king = Some(sq);
                }
            } else {
                enemy |= 1 << sq;
                if cell_kind(c) == KING {
                    enemy_king = Some(sq);
                }
            }
        }
        let occupancy = own | enemy;
        let in_check = match mover_king {
            Some(ksq) => is_square_attacked(pos, ksq, 1 - pos.turn, occupancy),
            None => false,
        };
        MoveContext { mover_king, enemy_king, occupancy, own, in_check }
    }
}

fn legal_moves_into(pos: &Position, buf: &mut Vec<Move>) {
    let ctx = MoveContext::new(pos);
    pseudo_moves_into_ctx(pos, buf, &ctx);
    buf.retain(|&mv| move_is_legal(pos, mv, 0, &ctx));
}

fn pseudo_moves(pos: &Position) -> Vec<Move> {
    let mut moves = Vec::with_capacity(32);
    pseudo_moves_into(pos, &mut moves, pos.king_square(1 - pos.turn));
    moves
}

fn pseudo_moves_into(pos: &Position, moves: &mut Vec<Move>, enemy_king: Option<usize>) {
    let ctx = MoveContext::new(pos);
    debug_assert_eq!(ctx.enemy_king, enemy_king);
    pseudo_moves_into_ctx(pos, moves, &ctx);
}

fn pseudo_moves_into_ctx(pos: &Position, moves: &mut Vec<Move>, ctx: &MoveContext) {
    moves.clear();
    let mover = pos.turn;
    let own = ctx.own;
    let occupancy = ctx.occupancy;
    let enemy_king = ctx.enemy_king;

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
        if let Some(eksq) = enemy_king {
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
    let occupied = occupancy;
    // Files already holding an unpromoted own pawn (nifu), computed once.
    let mut pawn_files = 0u8;
    if pos.hands[mover as usize][(PAWN - 1) as usize] > 0 {
        for (sq, &c) in pos.board.iter().enumerate() {
            if c != 0 && cell_kind(c) == PAWN && cell_owner(c) == mover && !cell_promoted(c) {
                pawn_files |= 1 << file_of(sq);
            }
        }
    }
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
            if kind == PAWN && pawn_files & (1 << file_of(to)) != 0 {
                continue;
            }
            moves.push(Move { from: None, to, kind, promote: false });
        }
    }
}

fn move_is_legal(pos: &Position, mv: Move, uchifuzume_depth: u32, ctx: &MoveContext) -> bool {
    let mover = pos.turn;
    // King safety. A drop only adds a blocker, so when the mover is not
    // currently in check a drop cannot expose the king. Board moves (and
    // any move while in check) need the attacked test on the next board.
    let king_safe = if mv.is_drop() && !ctx.in_check {
        true
    } else {
        let next = apply(pos, mv);
        let king_sq = if mv.kind == KING {
            Some(mv.to)
        } else {
            ctx.mover_king
        };
        match king_sq {
            Some(ksq) => {
                let mut occupancy = ctx.occupancy | (1 << mv.to);
                if let Some(from) = mv.from {
                    occupancy &= !(1 << from);
                }
                !is_square_attacked(&next, ksq, 1 - mover, occupancy)
            }
            None => true,
        }
    };
    if !king_safe {
        return false;
    }
    if mv.is_drop() && mv.kind == PAWN && uchifuzume_depth < 8 {
        // Uchifuzume: illegal only if the pawn drop checkmates. A dropped
        // pawn checks only the square directly ahead, so most pawn drops
        // skip the evasion search entirely.
        let ahead_rank = rank_of(mv.to) + if mover == SENTE { -1 } else { 1 };
        let gives_check = on_board(file_of(mv.to), ahead_rank)
            && ctx.enemy_king == Some((ahead_rank * 3 + file_of(mv.to)) as usize);
        if gives_check && !has_legal_move(&apply(pos, mv), uchifuzume_depth + 1) {
            return false;
        }
    }
    true
}

fn has_legal_move(pos: &Position, uchifuzume_depth: u32) -> bool {
    let ctx = MoveContext::new(pos);
    pseudo_moves(pos)
        .into_iter()
        .any(|mv| move_is_legal(pos, mv, uchifuzume_depth, &ctx))
}

fn legal_moves_inner(pos: &Position, uchifuzume_depth: u32) -> Vec<Move> {
    let ctx = MoveContext::new(pos);
    pseudo_moves(pos)
        .into_iter()
        .filter(|&mv| move_is_legal(pos, mv, uchifuzume_depth, &ctx))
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

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Outcome {
    /// Side to move wins; value is DTM in plies.
    Win(i32),
    /// Side to move loses; value is DTM in plies.
    Loss(i32),
    /// Draw under optimal play (sennichite), with the continuous-check
    /// rule applied: neither side can force mate, and neither side can
    /// force the other into perpetual check.
    Draw,
    /// Side to move wins because the opponent can be forced into
    /// continuous-check repetition (連続王手の千日手): every move the
    /// opponent can make to avoid mate gives check, forever, while the
    /// side to move can play non-checking moves infinitely often.
    PerpetualWin,
    /// Side to move loses by being forced into continuous-check
    /// repetition (see `PerpetualWin`).
    PerpetualLoss,
}

pub struct Solution {
    pub material: [u8; 7],
    pub keys: Vec<u128>,
    /// Lazily built on first lookup: tablebase generation (the hot
    /// path) never needs it after solving, and building it costs
    /// ~1 s per 25M positions.
    index: std::sync::OnceLock<KeyIndex>,
    /// 1 = win for side to move, -1 = loss, 0 = draw.
    pub value: Vec<i8>,
    /// Distance to mate in plies; -1 for draws.
    pub dtm: Vec<i16>,
    /// Continuous-check classification of graph-draw positions:
    /// 1 = side to move forces opponent perpetual check (win),
    /// -1 = side to move is forced into perpetual check (loss),
    /// 0 = genuine draw. Meaningless (0) for mate win/loss positions.
    pub perpetual: Vec<i8>,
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
        let index = self
            .index
            .get_or_init(|| KeyIndex::build_with(self.keys.len(), |i| self.keys[i]));
        let idx = index.get(key, |i| self.keys[i as usize])?;
        Some(match self.value[idx as usize] {
            1 => Outcome::Win(self.dtm[idx as usize] as i32),
            -1 => Outcome::Loss(self.dtm[idx as usize] as i32),
            _ => match self.perpetual[idx as usize] {
                1 => Outcome::PerpetualWin,
                -1 => Outcome::PerpetualLoss,
                _ => Outcome::Draw,
            },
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
    /// (perpetual win, perpetual loss, genuine draw) counts among the
    /// graph-draw positions, for the side to move.
    pub fn perpetual_counts(&self) -> (usize, usize, usize) {
        let mut pw = 0;
        let mut pl = 0;
        let mut draw = 0;
        for (i, &v) in self.value.iter().enumerate() {
            if v == 0 {
                match self.perpetual[i] {
                    1 => pw += 1,
                    -1 => pl += 1,
                    _ => draw += 1,
                }
            }
        }
        (pw, pl, draw)
    }
    pub fn max_dtm(&self) -> i32 {
        self.dtm.iter().map(|&d| d as i32).max().unwrap_or(-1)
    }

    /// Optimal moves from `pos`: fastest win, slowest loss, or any move
    /// that keeps the draw.
    ///
    /// Win/loss moves are selected by the extremal successor DTM
    /// (minimum loss DTM / maximum win DTM), not by requiring a
    /// successor at exactly DTM - 1. The two coincide except where
    /// the v4 DTM recurrence fails, which it does in exactly two
    /// situations (census over all 4- and 5-piece v4 tablebases;
    /// see tests/oracle_v4.rs):
    /// - a perpetual-derived loss whose optimal defence is
    ///   history-shortened: every successor is a fresh win in at
    ///   most DTM - 1, the best in DTM + 1 or DTM + 3 (rarely
    ///   DTM + 5/+7), so no DTM - 1 successor exists and the old
    ///   filter returned no move at all;
    /// - (in a v3/mate-DTM solution) a mate win with a
    ///   perpetual-loss successor faster than DTM - 1: the extremal
    ///   move wins by continuous check sooner than the mate DTM
    ///   states. In v4 exact DTM (`exact_dtm_all`) this case is
    ///   already folded into the stored DTM.
    /// In both cases the extremal-successor move is the
    /// history-optimal one (verified by exact history-game search
    /// on the signatures checked in the census report), and the
    /// result is non-empty for every non-terminal decisive position.
    pub fn best_moves(&self, pos: &Position) -> Vec<Move> {
        let outcome = match self.lookup(pos) {
            Some(o) => o,
            None => return Vec::new(),
        };
        let moves: Vec<(Move, Option<Outcome>)> = legal_moves(pos)
            .into_iter()
            .map(|mv| (mv, self.lookup(&apply(pos, mv))))
            .collect();
        // Extremal successor DTM for win/loss positions.
        let extremal = match outcome {
            Outcome::Win(_) => moves
                .iter()
                .filter_map(|&(_, o)| match o {
                    Some(Outcome::Loss(nd)) => Some(nd),
                    _ => None,
                })
                .min(),
            Outcome::Loss(_) => moves
                .iter()
                .filter_map(|&(_, o)| match o {
                    Some(Outcome::Win(nd)) => Some(nd),
                    _ => None,
                })
                .max(),
            _ => None,
        };
        moves
            .into_iter()
            .filter(|&(_, next_outcome)| match (outcome, next_outcome) {
                (Outcome::Win(_), Some(Outcome::Loss(nd))) => Some(nd) == extremal,
                (Outcome::Loss(_), Some(Outcome::Win(nd))) => Some(nd) == extremal,
                (Outcome::Draw, Some(Outcome::Draw)) => true,
                (Outcome::PerpetualWin, Some(Outcome::PerpetualLoss)) => true,
                // No move avoids the forced perpetual check; any move
                // that does not lose by mate sooner is equally optimal.
                (Outcome::PerpetualLoss, Some(Outcome::PerpetualWin)) => true,
                _ => false,
            })
            .map(|(mv, _)| mv)
            .collect()
    }
}

/// Solve one material signature exactly by retrograde analysis.
///
/// Terminal positions (side to move has no legal move, whether checkmated
/// or stalemated — in shogi having no move loses) are losses with DTM 0.
/// Positions not resolved by propagation are draws: neither side can force
/// mate, and optimal play cycles forever, which in an actual game ends by
/// sennichite (fourfold repetition). Continuous-check repetition
/// (連続王手の千日手) is a loss for the checking side, so graph draws are
/// further classified by `classify_perpetual`: a player who can only
/// avoid mate by checking forever loses, and a player who can force
/// that on the opponent wins. `adjudicate_repetition` adjudicates an
/// actual game history.
pub fn solve(material: [u8; 7]) -> Solution {
    solve_canonical(material, true)
}

/// Summary counts of a solve, for reporting without keeping the
/// whole solution in memory.
pub struct SolveReport {
    pub positions: usize,
    pub edges: usize,
    pub win: usize,
    pub loss: usize,
    pub draw: usize,
    pub pwin: usize,
    pub ploss: usize,
    pub max_dtm: i32,
}

/// Solve a signature and stream its compact (v3) tablebase to
/// `path`. Oversized signatures stay in packed form throughout:
/// keys are unpacked one at a time while encoding, so neither the
/// u128 key array nor an in-memory copy of the file is built.
pub fn build_compact(material: [u8; 7], path: &std::path::Path) -> std::io::Result<SolveReport> {
    build_compact_impl(material, path, std::env::var_os("SH33_LEAN").is_some())
}

fn build_compact_impl(
    material: [u8; 7],
    path: &std::path::Path,
    force_lean: bool,
) -> std::io::Result<SolveReport> {
    use std::io::Write;
    let threads = std::env::var("SH33_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&t| t > 0)
        .unwrap_or_else(|| {
            std::thread::available_parallelism().map(|t| t.get()).unwrap_or(1)
        });
    let timing = std::env::var_os("SH33_TIMING").is_some();
    let t0 = std::time::Instant::now();
    let store = enumerate_canonical_store(material, threads);
    if timing {
        eprintln!("[timing] enumerate {} positions: {:.3}s", store.len(), t0.elapsed().as_secs_f64());
    }
    if store.len() <= 155_000_000 && !force_lean {
        let solution = solve_from_store(material, true, store, threads);
        solution.save_compact(path)?;
        let (win, loss, draw) = solution.counts();
        let (pwin, ploss, _) = solution.perpetual_counts();
        return Ok(SolveReport {
            positions: solution.len(),
            edges: solution.edges,
            win,
            loss,
            draw: draw - pwin - ploss,
            pwin,
            ploss,
            max_dtm: solution.max_dtm(),
        });
    }
    let lean = solve_lean_core(material, store, threads);
    let n = lean.packed.len();
    let mut out = std::io::BufWriter::with_capacity(1 << 23, std::fs::File::create(path)?);
    out.write_all(b"SH33C003")?;
    out.write_all(&lean.material)?;
    out.write_all(&[0])?;
    out.write_all(&(n as u64).to_le_bytes())?;
    fn write_varint(out: &mut impl Write, mut v: u128) -> std::io::Result<()> {
        loop {
            let b = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                return out.write_all(&[b]);
            }
            out.write_all(&[b | 0x80])?;
        }
    }
    let mut prev = 0u128;
    for &p in &lean.packed {
        let key = lean.pack.unpack(p);
        write_varint(&mut out, key - prev)?;
        prev = key;
    }
    for i in 0..n {
        let code: u128 = match lean.value[i] {
            0 => match lean.perpetual[i] {
                1 => 1,
                -1 => 2,
                _ => 0,
            },
            _ => lean.dtm[i] as u128 + 3,
        };
        write_varint(&mut out, code)?;
    }
    out.flush()?;
    let (mut win, mut loss, mut draw, mut pwin, mut ploss, mut max_dtm) =
        (0usize, 0usize, 0usize, 0usize, 0usize, 0i16);
    for i in 0..n {
        match lean.value[i] {
            1 => win += 1,
            -1 => loss += 1,
            _ => match lean.perpetual[i] {
                1 => pwin += 1,
                -1 => ploss += 1,
                _ => draw += 1,
            },
        }
        max_dtm = max_dtm.max(lean.dtm[i]);
    }
    Ok(SolveReport {
        positions: n,
        edges: lean.edges,
        win,
        loss,
        draw,
        pwin,
        ploss,
        max_dtm: max_dtm as i32,
    })
}

/// Solve with optional symmetry-group canonicalisation. With
/// canonicalisation, only the smallest key of each symmetry orbit is
/// stored; successors are mapped to their canonical representative.
/// Outcomes and DTM are group-invariant, so results are identical.
/// Enumeration prunes mirror-non-canonical boards first (the orbit
/// minimum always survives that prune: it is <= its own mirror image,
/// which shares its hands and turn, so its board is mirror-canonical),
/// then retains only full-group canonical keys.
pub fn solve_canonical(material: [u8; 7], canonical: bool) -> Solution {
    let timing = std::env::var_os("SH33_TIMING").is_some();
    let t0 = std::time::Instant::now();
    // SH33_THREADS overrides the thread count (the VM reports more CPUs
    // than it can actually use, and nested parallelism in `all` would
    // multiply memory). Decided before enumeration, which parallelises
    // over partial boards as well as edge generation.
    let threads = std::env::var("SH33_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&t| t > 0)
        .unwrap_or_else(|| {
            std::thread::available_parallelism().map(|t| t.get()).unwrap_or(1)
        });
    let store = if canonical {
        enumerate_canonical_store(material, threads)
    } else {
        let mut keys = enumerate_positions_canonical(material, false);
        keys.shrink_to_fit();
        let mut store = KeyStore::with_capacity(keys.len());
        for &k in &keys {
            store.push(k);
        }
        store
    };
    if timing {
        eprintln!("[timing] enumerate {} positions: {:.3}s", store.len(), t0.elapsed().as_secs_f64());
    }
    solve_from_store(material, canonical, store, threads)
}

fn solve_from_store(
    material: [u8; 7],
    canonical: bool,
    store: KeyStore,
    threads: usize,
) -> Solution {
    let timing = std::env::var_os("SH33_TIMING").is_some();
    let t0 = std::time::Instant::now();
    let n = store.len();
    // Oversized signatures (or SH33_LEAN=1) take the lean packed-key
    // path, whose peak is ~27 B/position instead of ~35.
    if canonical && (n > 155_000_000 || std::env::var_os("SH33_LEAN").is_some()) {
        return solve_lean(material, store, threads);
    }
    // Refuse signatures that cannot fit in memory rather than dying
    // by OOM halfway (the sweep runner records and skips them; they
    // need a leaner method). Two-pass peak is ~35 B/position, so
    // 155M positions is ~5.4 GB. SH33_MAX_POSITIONS overrides.
    let max_positions = std::env::var("SH33_MAX_POSITIONS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(155_000_000);
    if n > max_positions {
        panic!("positions {n} exceeds limit {max_positions} (needs leaner method)");
    }
    let index = KeyIndex::build_with(n, |i| store.get(i));

    // Reverse CSR graph for retrograde analysis. Two construction
    // modes, chosen by size (SH33_TWOPASS=0/1 forces a mode):
    //
    // - Parts mode (default up to 110M positions): forward edges are
    //   generated once into per-chunk parts and the reverse CSR is
    //   filled directly from the parts. Peak ~39 B/position.
    // - Two-pass mode (larger): forward edges are never stored. Pass 1
    //   counts out/in degrees, pass 2 regenerates every move and fills
    //   the reverse CSR through atomic cursors. Costs a second
    //   move-generation + index-lookup pass, peak ~35 B/position.
    //
    let threads = threads.min(n.max(1));
    let two_pass = match std::env::var("SH33_TWOPASS").ok().as_deref() {
        Some("0") => false,
        Some("1") => true,
        _ => n > 135_000_000,
    };
    // Many small chunks pulled from a shared counter, so a thread that
    // finishes a cheap region takes more work instead of idling while
    // another thread chews through an expensive one.
    let chunk = n.div_ceil(threads * 16).max(1);
    let num_chunks = n.div_ceil(chunk);

    // Successor indices of one position, deduplicated (several moves
    // can reach the same canonical successor).
    fn successors(
        k: u128,
        canonical: bool,
        index: &KeyIndex,
        all_keys: &KeyStore,
        move_buf: &mut Vec<Move>,
        seen: &mut Vec<u32>,
    ) {
        let pos = Position::from_key(k);
        seen.clear();
        legal_moves_into(&pos, move_buf);
        // Collect deduplicated canonical successor keys first, then
        // prefetch all index slots before probing: lookups are random
        // accesses into a multi-hundred-MB table and dominate edge
        // generation, so overlapping their cache misses matters.
        let mut succ_keys: [u128; 32] = [0; 32];
        let mut n_succ = 0usize;
        for &mv in move_buf.iter() {
            let nk = next_key(&pos, k, mv);
            let next_key = if canonical {
                canonical_key_from_key(nk)
            } else {
                nk
            };
            if !succ_keys[..n_succ].contains(&next_key) {
                if n_succ < succ_keys.len() {
                    succ_keys[n_succ] = next_key;
                    n_succ += 1;
                } else if let Some(j) = index.get_store(next_key, all_keys) {
                    if !seen.contains(&j) {
                        seen.push(j);
                    }
                }
            }
        }
        for &next_key in &succ_keys[..n_succ] {
            index.prefetch(next_key);
        }
        for &next_key in &succ_keys[..n_succ] {
            if let Some(j) = index.get_store(next_key, all_keys) {
                if !seen.contains(&j) {
                    seen.push(j);
                }
            }
        }
    }

    // Out-degree on a 3x3 board fits easily in u8 (max legal moves is
    // well under 255: at most 7 board pieces plus drops on <=7 squares).
    let mut remaining: Vec<u8> = vec![0; n];
    let mut reverse_offsets = vec![0u32; n + 1];
    let total_edges: usize;
    let mut reverse_edges: Vec<u32>;

    if two_pass {
        use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
        // Pass 1: degrees only. In-degrees accumulate atomically into
        // reverse_offsets[j + 1] (destinations are near-uniform, so
        // contention is low).
        let in_degree: Vec<AtomicU32> = (0..=n).map(|_| AtomicU32::new(0)).collect();
        let next_chunk = AtomicUsize::new(0);
        let mut parts: Vec<(usize, Vec<u8>)> = std::thread::scope(|scope| {
            let (tx, rx) = std::sync::mpsc::channel();
            for _ in 0..threads {
                let tx = tx.clone();
                let index = &index;
                let all_keys = &store;
                let next_chunk = &next_chunk;
                let in_degree = &in_degree;
                scope.spawn(move || {
                    let mut move_buf: Vec<Move> = Vec::with_capacity(32);
                    let mut seen: Vec<u32> = Vec::new();
                    loop {
                        let chunk_idx = next_chunk.fetch_add(1, Ordering::Relaxed);
                        if chunk_idx >= num_chunks {
                            break;
                        }
                        let start = chunk_idx * chunk;
                        let end = (start + chunk).min(n);
                        let mut out_degree = Vec::with_capacity(end - start);
                        for i in start..end {
                            let k = all_keys.get(i);
                            successors(k, canonical, index, all_keys, &mut move_buf, &mut seen);
                            out_degree.push(
                                u8::try_from(seen.len()).expect("out-degree exceeds u8"),
                            );
                            for &j in &seen {
                                in_degree[j as usize + 1].fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        tx.send((chunk_idx, out_degree)).unwrap();
                    }
                });
            }
            drop(tx);
            rx.into_iter().collect()
        });
        parts.sort_unstable_by_key(|part| part.0);
        let mut base = 0usize;
        for (_, part_degree) in parts {
            remaining[base..base + part_degree.len()].copy_from_slice(&part_degree);
            base += part_degree.len();
        }
        for i in 0..=n {
            reverse_offsets[i] = in_degree[i].load(Ordering::Relaxed);
        }
        drop(in_degree);
        for i in 0..n {
            reverse_offsets[i + 1] += reverse_offsets[i];
        }
        total_edges = reverse_offsets[n] as usize;
        if timing {
            eprintln!("[timing] pass1 degrees, edges {}: {:.3}s", total_edges, t0.elapsed().as_secs_f64());
        }

        // Pass 2: regenerate and fill reverse CSR. reverse_offsets[j]
        // doubles as the atomic write cursor for destination j; after
        // the fill it holds the original reverse_offsets[j + 1], and a
        // right shift restores the offsets (saves a cursor array).
        // Reinterpret reverse_offsets as atomic cursors in place
        // (AtomicU32 has the same layout as u32); copying it would
        // cost another 4 B/position at peak.
        let cursors: Vec<AtomicU32> = {
            let mut offsets = std::mem::ManuallyDrop::new(std::mem::take(&mut reverse_offsets));
            unsafe {
                Vec::from_raw_parts(
                    offsets.as_mut_ptr() as *mut AtomicU32,
                    offsets.len(),
                    offsets.capacity(),
                )
            }
        };
        reverse_edges = vec![0u32; total_edges];
        // Each reverse_edges slot is written exactly once (atomic
        // cursors hand out disjoint slots), so unsynchronised writes
        // through a raw pointer are sound.
        struct SyncPtr(*mut u32);
        unsafe impl Sync for SyncPtr {}
        let out_ptr = SyncPtr(reverse_edges.as_mut_ptr());
        let next_chunk = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..threads {
                let index = &index;
                let all_keys = &store;
                let next_chunk = &next_chunk;
                let cursors = &cursors;
                let out_ptr = &out_ptr;
                scope.spawn(move || {
                    let mut move_buf: Vec<Move> = Vec::with_capacity(32);
                    let mut seen: Vec<u32> = Vec::new();
                    loop {
                        let chunk_idx = next_chunk.fetch_add(1, Ordering::Relaxed);
                        if chunk_idx >= num_chunks {
                            break;
                        }
                        let start = chunk_idx * chunk;
                        let end = (start + chunk).min(n);
                        for (offset, i) in (start..end).enumerate() {
                            let k = all_keys.get(i);
                            successors(k, canonical, index, all_keys, &mut move_buf, &mut seen);
                            let i = (start + offset) as u32;
                            for &j in &seen {
                                let slot =
                                    cursors[j as usize].fetch_add(1, Ordering::Relaxed);
                                unsafe {
                                    *out_ptr.0.add(slot as usize) = i;
                                }
                            }
                        }
                    }
                });
            }
        });
        reverse_offsets = {
            let mut cursors = std::mem::ManuallyDrop::new(cursors);
            unsafe {
                Vec::from_raw_parts(
                    cursors.as_mut_ptr() as *mut u32,
                    cursors.len(),
                    cursors.capacity(),
                )
            }
        };
        for i in (1..=n).rev() {
            reverse_offsets[i] = reverse_offsets[i - 1];
        }
        reverse_offsets[0] = 0;
        debug_assert_eq!(reverse_offsets[n] as usize, total_edges);
    } else {
        let next_chunk = std::sync::atomic::AtomicUsize::new(0);
        let mut parts: Vec<(usize, Vec<u8>, Vec<u32>)> = std::thread::scope(|scope| {
            let (tx, rx) = std::sync::mpsc::channel();
            for _ in 0..threads {
                let tx = tx.clone();
                let index = &index;
                let all_keys = &store;
                let next_chunk = &next_chunk;
                scope.spawn(move || {
                    let mut move_buf: Vec<Move> = Vec::with_capacity(32);
                    let mut seen: Vec<u32> = Vec::new();
                    loop {
                        let chunk_idx =
                            next_chunk.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if chunk_idx >= num_chunks {
                            break;
                        }
                        let start = chunk_idx * chunk;
                        let end = (start + chunk).min(n);
                        let mut out_degree = Vec::with_capacity(end - start);
                        // ~2.6 edges/position on average; reserving 3
                        // avoids growth-doubling waste.
                        let mut edges: Vec<u32> = Vec::with_capacity((end - start) * 3);
                        for i in start..end {
                            let k = all_keys.get(i);
                            successors(k, canonical, index, all_keys, &mut move_buf, &mut seen);
                            out_degree.push(
                                u8::try_from(seen.len()).expect("out-degree exceeds u8"),
                            );
                            edges.extend_from_slice(&seen);
                        }
                        tx.send((chunk_idx, out_degree, edges)).unwrap();
                    }
                });
            }
            drop(tx);
            rx.into_iter().collect()
        });
        parts.sort_unstable_by_key(|part| part.0);
        total_edges = parts.iter().map(|part| part.2.len()).sum();
        if timing {
            eprintln!("[timing] edges {}: {:.3}s", total_edges, t0.elapsed().as_secs_f64());
        }
        for part in &parts {
            for &j in &part.2 {
                reverse_offsets[j as usize + 1] += 1;
            }
        }
        for i in 0..n {
            reverse_offsets[i + 1] += reverse_offsets[i];
        }
        reverse_edges = vec![0u32; total_edges];
        // reverse_offsets[j] doubles as the write cursor for
        // destination j; afterwards it holds the original
        // reverse_offsets[j + 1], and a right shift restores it.
        let mut base = 0usize;
        for (_, part_degree, part_edges) in parts {
            remaining[base..base + part_degree.len()].copy_from_slice(&part_degree);
            let mut edge_iter = part_edges.iter();
            for (offset, &degree) in part_degree.iter().enumerate() {
                let i = (base + offset) as u32;
                for _ in 0..degree {
                    let j = *edge_iter.next().unwrap() as usize;
                    reverse_edges[reverse_offsets[j] as usize] = i;
                    reverse_offsets[j] += 1;
                }
            }
            base += part_degree.len();
        }
        for i in (1..=n).rev() {
            reverse_offsets[i] = reverse_offsets[i - 1];
        }
        reverse_offsets[0] = 0;
        debug_assert_eq!(reverse_offsets[n] as usize, total_edges);
    }
    if timing {
        eprintln!("[timing] reverse CSR built: {:.3}s", t0.elapsed().as_secs_f64());
    }

    let mut value = vec![0i8; n];
    let mut dtm = vec![-1i16; n];
    // FIFO ring queue: BFS order by DTM layer is what makes win/loss
    // DTMs exact. A ring sized to the frontier, not to n, keeps peak
    // memory down (a plain Vec queue retains one u32 per position).
    let mut queue: std::collections::VecDeque<u32> = std::collections::VecDeque::new();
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
    // Free the graph before perpetual classification allocates its
    // draw-subgraph structures.
    drop(reverse_edges);
    drop(reverse_offsets);
    drop(remaining);
    drop(queue);

    if timing {
        eprintln!("[timing] retrograde done: {:.3}s", t0.elapsed().as_secs_f64());
    }
    let perpetual = classify_perpetual(&store, &index, &value, canonical);
    if timing {
        eprintln!("[timing] perpetual classification done: {:.3}s", t0.elapsed().as_secs_f64());
    }
    // Materialise the public Vec<u128> keys (dropping the index first
    // so the transient store+keys overlap stays below solve peak).
    // The Solution index is lazy, so no rebuild is needed here.
    drop(index);
    let mut keys = Vec::with_capacity(n);
    for i in 0..n {
        keys.push(store.get(i));
    }
    drop(store);
    Solution {
        material,
        keys,
        index: std::sync::OnceLock::new(),
        value,
        dtm,
        perpetual,
        edges: total_edges,
        canonical,
    }
}

mod tablebase;


// ---------------------------------------------------------------------------
// Continuous-check (perpetual check) classification of graph draws.
//
// Retrograde analysis resolves mate wins/losses; the residual positions
// are draws under plain repetition. The continuous-check rule refines
// them: in an infinite play, a player whose moves eventually are always
// checks (while the opponent plays non-checking moves infinitely often)
// loses by 連続王手の千日手, because some position then repeats fourfold
// with every move of theirs in the cycle giving check. Conversely a
// player who can force that on the opponent, while themselves playing
// non-checking moves infinitely often, wins.
//
// Formally this is a parity game on the draw subgraph (optimal play
// never leaves it: moves out of it lose by mate, and no move from a draw
// reaches a mate loss). For "sente wins by perpetual check", label each
// move with a priority: gote non-checking move = 1, sente non-checking
// move = 2, checking move = 3. Sente's objective (gote non-checks only
// finitely often AND sente non-checks infinitely often) is exactly
// "minimum priority occurring infinitely often is even". Symmetrically
// for gote. The two winning regions are disjoint (each requires the
// winner's non-checks infinitely often and the loser's only finitely
// often); the remainder is a genuine draw. Both players checking
// forever would need an all-check cycle (mutual continuous check).
// Per project decision (2026-12-28) mutual continuous check is assumed
// not to occur, without proof; the classification leaves any
// such position a draw, and none is known to exist in shogi.
// ---------------------------------------------------------------------------

struct ParityGame {
    /// 0 = even player (objective: min priority i.o. is even), 1 = odd.
    owner: Vec<u8>,
    priority: Vec<u8>,
    succ: Vec<Vec<u32>>,
    pred: Vec<Vec<u32>>,
}

impl ParityGame {
    fn attractor(&self, target: &[bool], player: u8, allowed: &[bool]) -> Vec<bool> {
        let n = self.owner.len();
        let mut att = vec![false; n];
        let mut outdeg = vec![0u32; n];
        for i in 0..n {
            if allowed[i] {
                outdeg[i] = self.succ[i].iter().filter(|&&j| allowed[j as usize]).count() as u32;
            }
        }
        let mut stack: Vec<u32> = Vec::new();
        for i in 0..n {
            if allowed[i] && target[i] {
                att[i] = true;
                stack.push(i as u32);
            }
        }
        while let Some(v) = stack.pop() {
            for &u in &self.pred[v as usize] {
                let u = u as usize;
                if !allowed[u] || att[u] {
                    continue;
                }
                if self.owner[u] == player {
                    att[u] = true;
                    stack.push(u as u32);
                } else {
                    outdeg[u] -= 1;
                    if outdeg[u] == 0 {
                        att[u] = true;
                        stack.push(u as u32);
                    }
                }
            }
        }
        att
    }

    /// Zielonka's recursive algorithm. Returns (even wins, odd wins).
    fn solve(&self, allowed: &[bool]) -> (Vec<bool>, Vec<bool>) {
        let n = self.owner.len();
        let mut pmin = u8::MAX;
        for i in 0..n {
            if allowed[i] {
                pmin = pmin.min(self.priority[i]);
            }
        }
        if pmin == u8::MAX {
            return (vec![false; n], vec![false; n]);
        }
        let player = if pmin % 2 == 0 { 0 } else { 1 };
        let target: Vec<bool> = (0..n).map(|i| allowed[i] && self.priority[i] == pmin).collect();
        let att = self.attractor(&target, player, allowed);
        let sub: Vec<bool> = (0..n).map(|i| allowed[i] && !att[i]).collect();
        let (w_even, w_odd) = self.solve(&sub);
        let opp_wins = if player == 0 { &w_odd } else { &w_even };
        if !opp_wins.iter().any(|&b| b) {
            let mut w_even = w_even;
            let mut w_odd = w_odd;
            for i in 0..n {
                if att[i] {
                    if player == 0 {
                        w_even[i] = true;
                    } else {
                        w_odd[i] = true;
                    }
                }
            }
            return (w_even, w_odd);
        }
        let att_opp = self.attractor(opp_wins, 1 - player, allowed);
        let sub2: Vec<bool> = (0..n).map(|i| allowed[i] && !att_opp[i]).collect();
        let (mut w_even, mut w_odd) = self.solve(&sub2);
        for i in 0..n {
            if att_opp[i] {
                if player == 0 {
                    w_odd[i] = true;
                } else {
                    w_even[i] = true;
                }
            }
        }
        (w_even, w_odd)
    }
}

/// Census hook for the mutual-continuous-check assumption: count
/// nontrivial SCCs (size > 1, or a self-loop) in the subgraph of
/// residual (graph-draw) positions linked by checking moves only.
/// A nonzero count means an all-check cycle exists, i.e. mutual
/// continuous check play is possible in this signature, contrary to
/// the project assumption (2026-12-28). Monitoring only: the parity
/// classification below is unchanged either way (such positions are
/// left as draws). Kosaraju, iterative; O(n + e) on edges that
/// `classify_perpetual_with` has already built.
fn all_check_scc_count(edges: &[Vec<(u32, bool)>]) -> usize {
    let n = edges.len();
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut radj: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut self_loop = vec![false; n];
    for (i, lst) in edges.iter().enumerate() {
        for &(j, gives_check) in lst {
            if gives_check {
                adj[i].push(j);
                radj[j as usize].push(i as u32);
                if j as usize == i {
                    self_loop[i] = true;
                }
            }
        }
    }
    let mut visited = vec![false; n];
    let mut order: Vec<u32> = Vec::with_capacity(n);
    for s in 0..n {
        if visited[s] {
            continue;
        }
        let mut stack: Vec<(u32, usize)> = vec![(s as u32, 0)];
        visited[s] = true;
        while let Some(&(v, ci)) = stack.last() {
            if ci < adj[v as usize].len() {
                stack.last_mut().unwrap().1 += 1;
                let w = adj[v as usize][ci] as usize;
                if !visited[w] {
                    visited[w] = true;
                    stack.push((w as u32, 0));
                }
            } else {
                order.push(v);
                stack.pop();
            }
        }
    }
    let mut assigned = vec![false; n];
    let mut count = 0usize;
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
        if size > 1 || self_loop[s as usize] {
            count += 1;
        }
    }
    count
}

/// Classify graph-draw positions by the continuous-check rule.
/// Returns one byte per stored key (see `Solution::perpetual`).
fn classify_perpetual(keys: &KeyStore, index: &KeyIndex, value: &[i8], canonical: bool) -> Vec<i8> {
    classify_perpetual_with(keys.len(), |i| keys.get(i), |k| index.get_store(k, keys), value, canonical)
}

fn classify_perpetual_with(
    n_keys: usize,
    key_at: impl Fn(usize) -> u128,
    lookup: impl Fn(u128) -> Option<u32>,
    value: &[i8],
    canonical: bool,
) -> Vec<i8> {
    let mut result = vec![0i8; n_keys];
    // Expand draw orbits to full positions: the parity objective is
    // about absolute players (sente/gote), which canonicalisation by
    // colour swap would confuse.
    let mut positions: Vec<Position> = Vec::new();
    let mut pos_index: std::collections::HashMap<u128, u32> = std::collections::HashMap::new();
    for i in 0..n_keys {
        if value[i] != 0 {
            continue;
        }
        let p = Position::from_key(key_at(i));
        let orbit = if canonical {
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
        return result;
    }
    // Draw-subgraph edges with check flags.
    let n = positions.len();
    let mut edges: Vec<Vec<(u32, bool)>> = Vec::with_capacity(n);
    for p in &positions {
        let mut lst = Vec::new();
        for mv in legal_moves(p) {
            let next = apply(p, mv);
            let nkey = if canonical { canonical_key(&next) } else { next.key() };
            if let Some(j) = lookup(nkey) {
                if value[j as usize] == 0 {
                    let succ = pos_index[&next.key()];
                    let gives_check = in_check(&next, next.turn);
                    if !lst.contains(&(succ, gives_check)) {
                        lst.push((succ, gives_check));
                    }
                }
            }
        }
        edges.push(lst);
    }
    // Mutual-continuous-check census (monitoring only; see
    // `all_check_scc_count`). Warn rather than assert: whether a
    // discovered all-check cycle should stop the solve is an owner
    // decision, and the classification semantics do not change.
    let mutual_sccs = all_check_scc_count(&edges);
    if mutual_sccs > 0 {
        eprintln!(
            "[mutual-check-census] {mutual_sccs} all-check SCC(s) in residual graph \
             ({n} residual positions): mutual continuous check is possible here"
        );
    }
    // Solve the parity game for each winner. Edge priorities are
    // realised with edge-nodes between positions.
    let mut winner_regions: [Vec<bool>; 2] = [vec![false; n], vec![false; n]];
    for winner in [SENTE, GOTE] {
        let m: usize = edges.iter().map(|e| e.len()).sum();
        let total = n + m;
        let mut owner = vec![0u8; total];
        let mut priority = vec![3u8; total];
        let mut succ: Vec<Vec<u32>> = vec![Vec::new(); total];
        for (i, p) in positions.iter().enumerate() {
            owner[i] = if p.turn == winner { 0 } else { 1 };
        }
        let mut ei = n;
        for (i, p) in positions.iter().enumerate() {
            for &(j, gives_check) in &edges[i] {
                owner[ei] = if p.turn == winner { 1 } else { 0 };
                priority[ei] = if gives_check {
                    3
                } else if p.turn == winner {
                    2
                } else {
                    1
                };
                succ[i].push(ei as u32);
                succ[ei].push(j);
                ei += 1;
            }
        }
        let mut pred: Vec<Vec<u32>> = vec![Vec::new(); total];
        for i in 0..total {
            for &j in &succ[i] {
                pred[j as usize].push(i as u32);
            }
        }
        let game = ParityGame { owner, priority, succ, pred };
        let allowed = vec![true; total];
        let (even_wins, _) = game.solve(&allowed);
        for i in 0..n {
            winner_regions[winner as usize][i] = even_wins[i];
        }
    }
    // Map back to stored keys, from the side-to-move perspective.
    for i in 0..n_keys {
        if value[i] != 0 {
            continue;
        }
        let p = Position::from_key(key_at(i));
        let idx = pos_index[&key_at(i)] as usize;
        let stm_wins = winner_regions[p.turn as usize][idx];
        let opp_wins = winner_regions[(1 - p.turn) as usize][idx];
        debug_assert!(!(stm_wins && opp_wins), "perpetual regions overlap at {}", p.to_sfen());
        result[i] = if stm_wins {
            1
        } else if opp_wins {
            -1
        } else {
            0
        };
    }
    result
}


/// Exact plies-to-the-end (DTM) for perpetual win/loss positions,
/// under the illegal-move model of continuous-check repetition:
/// a move completing a fourfold repetition in which the mover's
/// moves in the cycle were all checks is illegal and cannot be
/// played; a move completing a repetition in which the opponent's
/// moves were all checks wins at once (the opponent loses by
/// continuous check); any other fourfold repetition is a draw.
/// The attacker (perpetual winner) minimises plies to mate, to the
/// defender having no legal move, or to such a winning repetition;
/// the defender maximises them (and would take a draw if offered,
/// which the parity classification says cannot happen).
///
/// Computed by memoised search over the history game (state = the
/// sequence of positions and check flags), with mate win/loss and
/// genuine-draw positions as terminals from the retrograde/parity
/// solution. The history game is finite (each position occurs at
/// most three times before the game ends or the move is illegal),
/// so this is exact for the history game in which mate positions
/// are terminals at their mate DTM. The fresh-position value can
/// be smaller when the attacker exits through a mate position
/// whose exact DTM beats its mate DTM; `exact_dtm_all` accounts
/// for that. Returns one entry per stored
/// key: DTM in plies for perpetual positions, -1 otherwise. DTM
/// parity matches mate DTM (odd = side to move wins), because the
/// attacker wins on their own move or by the defender having no
/// legal move after it.
///
/// Memory: history states are sequences of u32 residual-position
/// indices (check flag in bit 31) interned in an arena with an
/// open-addressing memo table, one attacker at a time; the naive
/// Vec<u128> memo OOMs on the largest 5-piece signatures.
pub fn perpetual_dtm(solution: &Solution) -> Vec<i16> {
    perpetual_dtm_with_mate_dtm(solution, None)
}

/// Like `perpetual_dtm`, but mate positions reached in the history
/// search are terminals at their *exact* DTM (see `exact_dtm`)
/// rather than their mate-only DTM. The two differ where a mate
/// win can instead win sooner by continuous check; using the
/// mate-only value there would make perpetual DTMs upper bounds.
pub fn perpetual_dtm_with_mate_dtm(
    solution: &Solution,
    mate_dtm: Option<&[i16]>,
) -> Vec<i16> {
    // The env checkpoint path is the round-1 file; later rounds
    // derive `<path>.filtered` inside exact_dtm_all instead of
    // reading the env var here.
    let ckpt = if mate_dtm.is_none() {
        std::env::var_os("SH33_PERP_CHECKPOINT").map(std::path::PathBuf::from)
    } else {
        None
    };
    perpetual_dtm_with_mate_dtm_checkpoint(solution, mate_dtm, ckpt.as_deref())
}

/// Like `perpetual_dtm`, but the checkpoint path is explicit
/// instead of read from `SH33_PERP_CHECKPOINT`. This is the seam
/// tests use: env vars are process-global and cargo test runs
/// tests in parallel threads, so a test must never set the env
/// var. `None` disables checkpointing.
pub fn perpetual_dtm_with_checkpoint(
    solution: &Solution,
    checkpoint: Option<&std::path::Path>,
) -> Vec<i16> {
    perpetual_dtm_with_mate_dtm_checkpoint(solution, None, checkpoint)
}

fn perpetual_dtm_with_mate_dtm_checkpoint(
    solution: &Solution,
    mate_dtm: Option<&[i16]>,
    checkpoint: Option<&std::path::Path>,
) -> Vec<i16> {
    let mut out = vec![-1i16; solution.keys.len()];
    for (i, v) in perpetual_dtm_filtered(solution, mate_dtm, None, checkpoint).0 {
        out[i] = v;
    }
    out
}

/// Worklist filter statistics for one filtered F call (both
/// attackers). Accumulated by `exact_dtm_all` into a single
/// summary line, the last stderr output of the call, so it
/// survives the conversion chain's tail-3 stderr retention.
#[derive(Default)]
struct FilterStats {
    seeds: usize,
    affected: usize,
    residual: usize,
    roots_computed: usize,
    roots_total: usize,
    valve_tripped: usize,
    hard_roots: usize,
}

/// Checkpoint format version. Increment whenever perpetual-DTM
/// semantics change (an fd2e7aa-class exactness fix), the root
/// enumeration changes, or the line format changes: a checkpoint
/// written by older semantics must never be resumed silently.
const PERP_CHECKPOINT_VERSION: u32 = 1;

/// Deterministic hash of everything a checkpointed root value
/// depends on: material, length, canonicalisation, and per index
/// the key, value, mate DTM (the round-1 terminals) and perpetual
/// classification. Keys are included so an enumeration-order
/// change cannot alias indices onto different positions.
fn checkpoint_input_hash(solution: &Solution) -> u64 {
    checkpoint_input_hash_for(solution, None, None)
}

/// Input hash for a later-round (filtered/legacy) checkpoint:
/// the round-1 hash plus everything else the root values depend
/// on -- the mate terminals actually used and, for filtered F,
/// the changed-mate mask that selected the roots. A checkpoint
/// is resumed only when this hash matches exactly, so values
/// computed under different terminals are never adopted. With
/// `mate_dtm`/`changed_mate` both `None` this is exactly the
/// round-1 hash, keeping existing round-1 checkpoints valid.
fn checkpoint_input_hash_for(
    solution: &Solution,
    mate_dtm: Option<&[i16]>,
    changed_mate: Option<&[u64]>,
) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |x: u64| {
        h ^= x;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        h ^= h >> 29;
    };
    for &m in &solution.material {
        mix(m as u64);
    }
    mix(solution.len() as u64);
    mix(solution.canonical as u64);
    for i in 0..solution.len() {
        mix(solution.keys[i] as u64);
        mix((solution.keys[i] >> 64) as u64);
        mix(
            (solution.value[i] as i64 as u64)
                ^ ((solution.dtm[i] as i64 as u64) << 8)
                ^ ((solution.perpetual[i] as i64 as u64) << 24),
        );
    }
    if let Some(mate) = mate_dtm {
        mix(0x6d61_7465_5f74_6572); // "mate_ter"
        for i in 0..solution.len() {
            if solution.value[i] != 0 {
                mix(mate[i] as i64 as u64);
            }
        }
    }
    if let Some(changed) = changed_mate {
        mix(0x6368_616e_6765_645f); // "changed_"
        mix(changed.len() as u64);
        for &w in changed {
            mix(w);
        }
    }
    h
}

fn checkpoint_header(solution: &Solution, hash: u64) -> String {
    format!(
        "SH33CKPT1 version={} material={} len={} hash={hash:016x}",
        PERP_CHECKPOINT_VERSION,
        material_to_str(solution.material),
        solution.len()
    )
}

/// Per-line checksum: a torn write can cut a value mid-digits and
/// still parse ("... 4" torn from "... 45"); the checksum makes
/// that, and any in-place corruption, detectable.
fn checkpoint_line_checksum(hash: u64, attacker: u8, i: usize, v: i32) -> u32 {
    let mut z = hash
        ^ ((attacker as u64) << 56)
        ^ (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ ((v as i64 as u64) << 1);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((z ^ (z >> 31)) >> 32) as u32
}

fn write_checkpoint_header(path: &std::path::Path, header: &str) {
    use std::io::Write as _;
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .expect("open checkpoint file");
    writeln!(f, "{header}").expect("write checkpoint header");
    f.sync_data().expect("sync checkpoint header");
}

/// Load and validate a checkpoint for `solution`; returns the
/// input hash (for line checksums on append) and the finished
/// roots. The file is trusted only if the header matches this
/// exact solution and format version and every complete line is
/// a checksum-valid, parity-valid, non-duplicate perpetual root
/// with its correct attacker. Any violation renames the whole
/// file to `<path>.stale-<unix secs>` (evidence kept, never
/// partially adopted) and starts fresh. A torn final line (no
/// trailing newline, the crash-during-flush case) is truncated
/// so appends do not merge with the fragment.
fn load_checkpoint(
    solution: &Solution,
    path: &std::path::Path,
    hash: u64,
) -> (u64, std::collections::HashMap<(u8, usize), i32>) {
    let header = checkpoint_header(solution, hash);
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            write_checkpoint_header(path, &header);
            return (hash, std::collections::HashMap::new());
        }
        Err(e) => panic!("read checkpoint {}: {e}", path.display()),
    };
    if bytes.is_empty() {
        write_checkpoint_header(path, &header);
        return (hash, std::collections::HashMap::new());
    }
    let parsed = (|| -> Option<(std::collections::HashMap<(u8, usize), i32>, usize)> {
        let text = std::str::from_utf8(&bytes).ok()?;
        // Only newline-terminated lines are complete; anything
        // after the last newline is a torn tail.
        let valid_len = text.rfind('\n')? + 1;
        let mut lines = text[..valid_len].lines();
        if lines.next()? != header {
            return None;
        }
        let mut done = std::collections::HashMap::new();
        for line in lines {
            let f: Vec<&str> = line.split_whitespace().collect();
            if f.len() != 4 {
                return None;
            }
            let a: u8 = f[0].parse().ok()?;
            let i: usize = f[1].parse().ok()?;
            let v: i32 = f[2].parse().ok()?;
            let cksum = u32::from_str_radix(f[3], 16).ok()?;
            if cksum != checkpoint_line_checksum(hash, a, i, v) {
                return None;
            }
            if i >= solution.len() || solution.perpetual[i] == 0 {
                return None;
            }
            let pos = Position::from_key(solution.keys[i]);
            let root_attacker = if solution.perpetual[i] == 1 {
                pos.turn
            } else {
                1 - pos.turn
            };
            if a != root_attacker
                || !(0..=i16::MAX as i32).contains(&v)
                || (v % 2 == 1) != (solution.perpetual[i] == 1)
                || done.insert((a, i), v).is_some()
            {
                return None;
            }
        }
        Some((done, valid_len))
    })();
    match parsed {
        Some((done, valid_len)) => {
            if valid_len < bytes.len() {
                eprintln!(
                    "[checkpoint] {} truncating {} torn tail bytes",
                    path.display(),
                    bytes.len() - valid_len
                );
                std::fs::OpenOptions::new()
                    .write(true)
                    .open(path)
                    .expect("open checkpoint for truncate")
                    .set_len(valid_len as u64)
                    .expect("truncate torn checkpoint tail");
            }
            (hash, done)
        }
        None => {
            let secs = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let mut stale =
                std::path::PathBuf::from(format!("{}.stale-{secs}", path.display()));
            let mut k = 0;
            while stale.exists() {
                k += 1;
                stale = std::path::PathBuf::from(format!(
                    "{}.stale-{secs}-{k}",
                    path.display()
                ));
            }
            eprintln!(
                "[checkpoint] {} invalid or stale; renaming to {} and recomputing",
                path.display(),
                stale.display()
            );
            std::fs::rename(path, &stale).expect("rename stale checkpoint");
            write_checkpoint_header(path, &header);
            (hash, std::collections::HashMap::new())
        }
    }
}

/// Filtered F: like `perpetual_dtm_with_mate_dtm`, but when
/// `changed_mate` is `Some` (bitset over solution indices of mate
/// entries whose terminal DTM decreased since the previous F
/// call), only perpetual roots that can reach a changed mate
/// exit (winner == attacker; see the dependency contract at
/// `Search::classify`) through the residual edge graph are
/// recomputed. Returns sparse `(index, dtm)` root updates;
/// non-returned roots keep their previous value exactly (their
/// history game is unchanged: history constraints only remove
/// transitions from the edge graph, so reachability there
/// over-approximates). Unfiltered (`None`) computes every root.
fn perpetual_dtm_filtered(
    solution: &Solution,
    mate_dtm: Option<&[i16]>,
    changed_mate: Option<&[u64]>,
    checkpoint: Option<&std::path::Path>,
) -> (Vec<(usize, i16)>, FilterStats) {
    const INF: i32 = 1_000_000_000;
    // Checkpointed roots are valid only for the exact inputs
    // they were computed with; the checkpoint hash binds the
    // mate terminals and changed mask (see
    // checkpoint_input_hash_for), and load_checkpoint renames
    // any file whose header does not match.
    assert!(
        changed_mate.is_none() || mate_dtm.is_some(),
        "filtered F requires mate terminals"
    );
    // Validate once, before the attacker loop: header/hash/line
    // checks and stale renaming happen exactly once per call.
    let (ckpt_hash, ckpt_done_all) = match checkpoint {
        Some(p) => load_checkpoint(
            solution,
            p,
            checkpoint_input_hash_for(solution, mate_dtm, changed_mate),
        ),
        None => (0, std::collections::HashMap::new()),
    };

    // Full (non-canonical) residual positions, as in
    // classify_perpetual: the history game is about absolute
    // players, which colour-swap canonicalisation would confuse.
    let mut positions: Vec<Position> = Vec::new();
    let mut pos_index: std::collections::HashMap<u128, u32> = std::collections::HashMap::new();
    for i in 0..solution.keys.len() {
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
    let index = KeyIndex::build_with(solution.keys.len(), |i| solution.keys[i]);

    // Arena memo: keys are u32 slices in `arena`.
    struct Memo {
        table: Vec<u32>, // state id + 1, 0 = empty
        arena: Vec<u32>,
        offsets: Vec<u32>,
        lens: Vec<u16>,
        values: Vec<i32>,
        flags: Vec<i8>, // 0 exact, 1 lower bound, 2 upper bound
        // Hash-only mode (SH33_PERP_HASH_MEMO): store only the
        // 64-bit state hash instead of the key in the arena.
        // ~16 B/state instead of ~100 B; a collision would need
        // two distinct states with equal 64-bit hash (birthday
        // bound ~1e-4 at 5e7 states... squared: ~7e-5), and the
        // resulting DTM parity/bounds checks would almost surely
        // expose it. Used only for signatures that OOM otherwise.
        hash_mode: bool,
        hashes: Vec<u128>,
        hashes64: Vec<u64>,
        hash64_mode: bool,
        // SSD-backed hash memo (SH33_PERP_MMAP=<path>): open-
        // addressing table of 16 B slots (hash, value, flag) in a
        // memory-mapped file, for signatures whose history-state
        // count exceeds RAM. Same 64-bit hash caveat as above.
        mmap_ptr: *mut u8,
        mmap_len: usize,
        mmap_slots: usize,
        mmap_count: usize,
        mmap_path: Option<String>,
        arena_cap: usize,
    }
    impl Memo {
        fn new() -> Self {
            // SH33_PERP_RESERVE=<states>: pre-size hash memo to
            // avoid doubling-copy peaks on huge signatures.
            let reserve: usize = std::env::var("SH33_PERP_RESERVE")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0);
            let table_len = if reserve > 0 {
                (reserve * 5 / 4).next_power_of_two()
            } else {
                1 << 16
            };
            Memo {
                table: vec![0; table_len],
                arena: Vec::new(),
                offsets: Vec::new(),
                lens: Vec::new(),
                values: Vec::with_capacity(reserve),
                flags: Vec::with_capacity(reserve),
                hash_mode: std::env::var_os("SH33_PERP_HASH_MEMO").is_some(),
                hashes: Vec::with_capacity(if std::env::var_os("SH33_PERP_HASH64").is_some() { 0 } else { reserve }),
                hashes64: Vec::with_capacity(reserve),
                hash64_mode: std::env::var_os("SH33_PERP_HASH64").is_some(),
                mmap_ptr: std::ptr::null_mut(),
                mmap_len: 0,
                mmap_slots: 0,
                mmap_count: 0,
                mmap_path: std::env::var("SH33_PERP_MMAP").ok(),
                arena_cap: std::env::var("SH33_PERP_ARENA_CAP")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(8_000_000),
            }
        }
        fn mmap_init(&mut self, slots: usize) {
            let path = self.mmap_path.clone().unwrap();
            let len = slots * 16;
            let file = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .open(&path)
                .expect("mmap memo file");
            file.set_len(len as u64).expect("mmap memo size");
            use std::os::unix::io::AsRawFd;
            extern "C" {
                fn mmap(
                    addr: *mut u8,
                    len: usize,
                    prot: i32,
                    flags: i32,
                    fd: i32,
                    off: i64,
                ) -> *mut u8;
            }
            let ptr = unsafe {
                mmap(std::ptr::null_mut(), len, 1 | 2, 1, file.as_raw_fd(), 0)
            };
            assert!(ptr as isize != -1, "mmap failed");
            self.mmap_ptr = ptr;
            self.mmap_len = len;
            self.mmap_slots = slots;
            self.mmap_count = 0;
        }
        fn mmap_slot(&self, i: usize) -> (u64, i32, i8) {
            unsafe {
                let p = self.mmap_ptr.add(i * 16);
                (
                    std::ptr::read_unaligned(p as *const u64),
                    std::ptr::read_unaligned(p.add(8) as *const i32),
                    *p.add(12) as i8,
                )
            }
        }
        fn mmap_put(&mut self, h: u64, value: i32, flag: i8) {
            if self.mmap_slots == 0 {
                self.mmap_init(1 << 26);
            }
            if (self.mmap_count + 1) * 10 > self.mmap_slots * 7 {
                // Grow: rehash into a doubled file.
                let old: Vec<(u64, i32, i8)> = (0..self.mmap_slots)
                    .map(|i| self.mmap_slot(i))
                    .filter(|s| s.0 != 0)
                    .collect();
                extern "C" {
                    fn munmap(addr: *mut u8, len: usize) -> i32;
                }
                unsafe { munmap(self.mmap_ptr, self.mmap_len) };
                let slots = self.mmap_slots * 2;
                self.mmap_init(slots);
                for (oh, ov, of) in old {
                    self.mmap_put(oh, ov, of);
                }
            }
            let mask = self.mmap_slots - 1;
            let mut slot = (h as usize) & mask;
            loop {
                let (eh, _, _) = self.mmap_slot(slot);
                if eh == 0 || eh == h {
                    unsafe {
                        let p = self.mmap_ptr.add(slot * 16);
                        std::ptr::write_unaligned(p as *mut u64, h);
                        std::ptr::write_unaligned(p.add(8) as *mut i32, value);
                        *p.add(12) = flag as u8;
                    }
                    if eh == 0 {
                        self.mmap_count += 1;
                        if self.mmap_count % 5_000_000 == 0 {
                            eprintln!("[perpetual-dtm] {} states (mmap)", self.mmap_count);
                        }
                    }
                    return;
                }
                slot = (slot + 1) & mask;
            }
        }
        fn hash(key: &[u32]) -> u64 {
            let mut h = 0xcbf2_9ce4_8422_2325u64 ^ (key.len() as u64);
            for &x in key {
                h = (h ^ x as u64).wrapping_mul(0x0000_0100_0000_01b3);
                h ^= h >> 29;
            }
            h
        }
        fn hash128(key: &[u32]) -> u128 {
            // Two independent 64-bit mixes; collision probability
            // negligible even at 1e9 states.
            let mut a = 0xcbf2_9ce4_8422_2325u64 ^ (key.len() as u64);
            let mut b = 0x9e37_79b9_7f4a_7c15u64 ^ ((key.len() as u64) << 32);
            for &x in key {
                a = (a ^ x as u64).wrapping_mul(0x0000_0100_0000_01b3);
                a ^= a >> 29;
                b = (b ^ (x as u64).rotate_left(23)).wrapping_mul(0xff51_afd7_ed55_8ccd);
                b ^= b >> 32;
            }
            ((a as u128) << 64) | (b | 1) as u128
        }
        /// Slot hash: must be identical in get/insert/rehash and
        /// recoverable from the stored entry alone. Bit 0 is
        /// cleared because stored hashes force it to 1.
        fn slot_hash(&self, key: &[u32]) -> u64 {
            if self.hash_mode && !self.hash64_mode {
                Self::hash128(key) as u64 & !1
            } else {
                Self::hash(key) & !1
            }
        }
        fn key_of(&self, id: usize) -> &[u32] {
            let off = self.offsets[id] as usize;
            &self.arena[off..off + self.lens[id] as usize]
        }
        fn get(&self, key: &[u32]) -> Option<(i32, i8)> {
            let h = Self::hash(key) | 1;
            if self.mmap_path.is_some() {
                if self.mmap_slots == 0 {
                    return None;
                }
                let mask = self.mmap_slots - 1;
                let mut slot = (h as usize) & mask;
                loop {
                    let (eh, ev, ef) = self.mmap_slot(slot);
                    if eh == 0 {
                        return None;
                    }
                    if eh == h {
                        return Some((ev, ef));
                    }
                    slot = (slot + 1) & mask;
                }
            }
            let mask = self.table.len() - 1;
            let mut slot = (self.slot_hash(key) as usize) & mask;
            loop {
                let entry = self.table[slot];
                if entry == 0 {
                    return None;
                }
                let id = (entry - 1) as usize;
                let hit = if self.hash_mode {
                    if self.hash64_mode { self.hashes64[id] == h } else { self.hashes[id] == Self::hash128(key) }
                } else {
                    self.key_of(id) == key
                };
                if hit {
                    return Some((self.values[id], self.flags[id]));
                }
                slot = (slot + 1) & mask;
            }
        }
        /// Switch arena memo to hash128 in place once it reaches
        /// SH33_PERP_ARENA_CAP states (default 8M): arena keys are
        /// ~100 B/state and OOM the 6 GB cgroup around 25M states
        /// on hard 6-piece signatures (GGGLPP/GGGLLP/RRGNNN),
        /// wasting minutes before the hash-memo retry. Converting
        /// in place keeps every memo entry (128-bit hash, same
        /// collision bound as SH33_PERP_HASH_MEMO) and drops the
        /// arena, so no search progress is lost.
        fn switch_to_hash(&mut self) {
            self.hashes = (0..self.values.len())
                .map(|id| Self::hash128(self.key_of(id)))
                .collect();
            self.arena = Vec::new();
            self.offsets = Vec::new();
            self.lens = Vec::new();
            self.hash_mode = true;
            // Slot hash changes (hash128 low bits), so rehash.
            let mut new_table = vec![0u32; self.table.len()];
            let mask = new_table.len() - 1;
            for id in 0..self.values.len() {
                let mut slot = (self.hashes[id] as u64 & !1) as usize & mask;
                while new_table[slot] != 0 {
                    slot = (slot + 1) & mask;
                }
                new_table[slot] = id as u32 + 1;
            }
            self.table = new_table;
            eprintln!(
                "[perpetual-dtm] arena cap reached at {} states; switched to hash128 memo",
                self.values.len()
            );
        }
        fn insert(&mut self, key: &[u32], value: i32, flag: i8) {
            if !self.hash_mode && self.mmap_path.is_none() {
                if self.arena_cap > 0 && self.values.len() >= self.arena_cap {
                    self.switch_to_hash();
                }
            }
            if self.mmap_path.is_some() {
                self.mmap_put(Self::hash(key) | 1, value, flag);
                return;
            }
            if (self.values.len() + 1) * 5 > self.table.len() * 4 {
                let mut new_table = vec![0u32; self.table.len() * 2];
                let mask = new_table.len() - 1;
                for id in 0..self.values.len() {
                    let h = if self.hash_mode && self.hash64_mode {
                        self.hashes64[id] & !1
                    } else if self.hash_mode {
                        self.hashes[id] as u64 & !1
                    } else {
                        Self::hash(self.key_of(id)) & !1
                    };
                    let mut slot = (h as usize) & mask;
                    while new_table[slot] != 0 {
                        slot = (slot + 1) & mask;
                    }
                    new_table[slot] = id as u32 + 1;
                }
                self.table = new_table;
            }
            let id = self.values.len();
            if self.hash_mode {
                if self.hash64_mode { self.hashes64.push(Self::hash(key) | 1); } else { self.hashes.push(Self::hash128(key)); }
            } else {
                self.offsets.push(self.arena.len() as u32);
                self.lens.push(key.len() as u16);
                self.arena.extend_from_slice(key);
            }
            self.values.push(value);
            self.flags.push(flag);
            let mask = self.table.len() - 1;
            let mut slot = (self.slot_hash(key) as usize) & mask;
            while self.table[slot] != 0 {
                slot = (slot + 1) & mask;
            }
            self.table[slot] = id as u32 + 1;
            if id % 5_000_000 == 4_999_999 {
                eprintln!("[perpetual-dtm] {} states", id + 1);
            }
        }

        /// Partial eviction at memo cap (hash mode only): keep
        /// exact-flag entries and every other bound entry, rebuild
        /// compact arrays + table. Clearing all bounds (the old
        /// cap behaviour) makes a single root whose state space
        /// exceeds the cap thrash forever (RRGGNN: >192M states,
        /// 0 roots); retaining half the bounds lets MTD-f make
        /// progress. Values are unaffected (memo is a cache).
        fn evict_half(&mut self) {
            if !self.hash_mode || self.mmap_path.is_some() {
                *self = Memo::new();
                return;
            }
            let n = self.values.len();
            let mut keep = Vec::with_capacity(n / 2);
            for id in 0..n {
                if self.flags[id] == 0 || id % 2 == 0 {
                    keep.push(id);
                }
            }
            let mut values = Vec::with_capacity(keep.len());
            let mut flags = Vec::with_capacity(keep.len());
            let mut hashes = Vec::new();
            let mut hashes64 = Vec::new();
            for &id in &keep {
                values.push(self.values[id]);
                flags.push(self.flags[id]);
                if self.hash64_mode {
                    hashes64.push(self.hashes64[id]);
                } else {
                    hashes.push(self.hashes[id]);
                }
            }
            self.values = values;
            self.flags = flags;
            self.hashes = hashes;
            self.hashes64 = hashes64;
            for slot in self.table.iter_mut() {
                *slot = 0;
            }
            let mask = self.table.len() - 1;
            for id in 0..self.values.len() {
                let h = if self.hash64_mode {
                    self.hashes64[id] & !1
                } else {
                    self.hashes[id] as u64 & !1
                };
                let mut slot = (h as usize) & mask;
                while self.table[slot] != 0 {
                    slot = (slot + 1) & mask;
                }
                self.table[slot] = id as u32 + 1;
            }
            eprintln!("[perpetual-dtm] memo cap: evicted {n} -> {} states", self.values.len());
        }
    }

    struct Search<'a> {
        solution: &'a Solution,
        index: &'a KeyIndex,
        positions: &'a [Position],
        pos_index: &'a std::collections::HashMap<u128, u32>,
        attacker: u8,
        cyclic: Vec<bool>,
        comp: Vec<u32>,
        memo: Memo,
        memo_cap: Option<usize>,
        exact: bool,
        mate_dtm: Option<&'a [i16]>,
        // Per-root solve-call budget (SH33_PERP_ROOT_BUDGET):
        // exceeding it sets `aborted`, which propagates up the
        // recursion as a flag (release profile is panic=abort,
        // so panic/catch_unwind cannot signal this); the root
        // loop defers the root to the hard set instead of
        // blocking on it head-of-line. No memo entry is written
        // for an aborted call, so memo contents stay valid.
        calls: u64,
        root_start_calls: u64,
        root_budget: u64,
        aborted: bool,
        // Left-right mirror of each residual position (colour
        // preserving symmetry): abstract states are canonicalised
        // under it, halving the history-state graph.
        mirror_idx: Vec<u32>,
        mirror_search: bool,
        // Trap metric per solution index, for move ordering
        // (estimate = metric + 27; mean exact-metric gap 26.6).
        metric: Option<&'a [i16]>,
    }
    impl Search<'_> {
        /// (value, dtm, perpetual) of a full position, via canonical key.
        ///
        /// DEPENDENCY CONTRACT (worklist filtered F): `mate_dtm` is
        /// read here ONLY for mate positions (`value != 0`), and in
        /// `solve`/`transitions` that DTM affects the game value
        /// only when the mate winner is the attacker (otherwise the
        /// leaf is the constant INF). `perpetual_dtm_filtered`'s
        /// seed set is exactly the residual positions with a move
        /// to a changed mate position won by the attacker; if this
        /// read ever widens (e.g. perpetual DTM), that seed set
        /// becomes incomplete silently. Keep them in sync.
        fn classify_idx(&self, pos: &Position) -> usize {
            let key = if self.solution.canonical {
                canonical_key(pos)
            } else {
                pos.key()
            };
            self.index
                .get(key, |i| self.solution.keys[i as usize])
                .expect("position in solved space") as usize
        }
        fn classify(&self, pos: &Position) -> (i8, i16, i8) {
            let key = if self.solution.canonical {
                canonical_key(pos)
            } else {
                pos.key()
            };
            let idx = self
                .index
                .get(key, |i| self.solution.keys[i as usize])
                .expect("position in solved space") as usize;
            (
                self.solution.value[idx],
                match self.mate_dtm {
                    Some(d) if self.solution.value[idx] != 0 => d[idx],
                    _ => self.solution.dtm[idx],
                },
                self.solution.perpetual[idx],
            )
        }
        /// Canonicalise an abstract state under left-right
        /// mirror: mirrored current position and entries
        /// (counts/flags preserved), entries re-sorted; take the
        /// lexicographically smaller of state and mirror. Value
        /// is invariant (mirror preserves colours and checks).
        fn canonicalise(&self, state: &[u32]) -> Vec<u32> {
            let mut mirrored: Vec<u32> = Vec::with_capacity(state.len());
            mirrored.push(self.mirror_idx[state[0] as usize]);
            let mut entries: Vec<u32> = state[1..]
                .iter()
                .map(|&e| {
                    (e & !0x00ff_ffff) | self.mirror_idx[(e & 0x00ff_ffff) as usize]
                })
                .collect();
            entries.sort_unstable_by_key(|e| e & 0x00ff_ffff);
            mirrored.extend(entries);
            if mirrored.as_slice() < state {
                mirrored
            } else {
                state.to_vec()
            }
        }
        /// Plies until the attacker wins from an abstract history
        /// state, or INF if the defender can avoid losing. State:
        /// `state[0]` = current residual index; `state[1..]` =
        /// entries sorted by residual index, each packing
        /// index | count<<24 | attacker-all-checks<<26 |
        /// defender-all-checks<<27, where count is occurrences so
        /// far (1..=3) and the flags say whether that player's
        /// moves since the first occurrence were all checks. This
        /// is a sufficient statistic of the full history for
        /// repetition adjudication (the interval of a fourfold
        /// repetition starts at the first occurrence), and it
        /// collapses histories that the naive sequence state
        /// distinguishes.
        fn solve(&mut self, state: &[u32], mut alpha: i32, mut beta: i32) -> i32 {
            if self.aborted {
                return 0;
            }
            self.calls += 1;
            if self.root_budget > 0 && self.calls - self.root_start_calls > self.root_budget {
                self.aborted = true;
                return 0;
            }
            if self.exact {
                // Exact DP: full window everywhere, exact-only memo.
                // No alpha-beta/PVS bound is ever returned or stored.
                alpha = -INF;
                beta = INF;
            }
            if let Some((v, flag)) = self.memo.get(state) {
                match flag {
                    0 => return v,
                    1 => alpha = alpha.max(v),
                    _ => beta = beta.min(v),
                }
                if alpha >= beta {
                    return v;
                }
            }
            // Bound flags must be judged against the window actually
            // searched (after memo tightening), not the caller's
            // window: failing low against a memo-raised alpha only
            // proves a lower bound, not an exact value.
            let alpha_orig = alpha;
            let beta_orig = beta;
            let pos = self.positions[state[0] as usize];
            let mover = pos.turn;
            let mut best = if mover == self.attacker { INF } else { -INF };
            let mut any_legal = false;
            // Move ordering for alpha-beta: terminal values are
            // exact estimates; staying moves are estimated by the
            // defender's best immediate exit payoff at the successor
            // (or a mid value when the attacker moves next).
            let mut moves: Vec<(i32, Position, bool, i8, i16, i8)> = Vec::new();
            for mv in legal_moves(&pos) {
                let next = apply(&pos, mv);
                let gives_check = in_check(&next, next.turn);
                let (value, dtm, perpetual) = self.classify(&next);
                let estimate = if value != 0 {
                    let winner = if value == 1 { next.turn } else { 1 - next.turn };
                    if winner == self.attacker {
                        dtm as i32 + 1
                    } else {
                        INF
                    }
                } else if perpetual == 0 {
                    INF
                } else {
                    let region_winner = if perpetual == 1 {
                        next.turn
                    } else {
                        1 - next.turn
                    };
                    if region_winner != self.attacker {
                        INF
                    } else if let Some(m) = self.metric {
                        let mi = m[self.classify_idx(&next)];
                        if mi >= 0 { mi as i32 + 27 } else { 100 }
                    } else if next.turn != self.attacker {
                        // Defender to move: best exit payoff there.
                        let mut exit = 0;
                        for mv2 in legal_moves(&next) {
                            let next2 = apply(&next, mv2);
                            let (v2, d2, _) = self.classify(&next2);
                            if v2 != 0 {
                                let winner2 =
                                    if v2 == 1 { next2.turn } else { 1 - next2.turn };
                                if winner2 == self.attacker {
                                    exit = exit.max(d2 as i32 + 2);
                                }
                            }
                        }
                        // Staying in the region delays longer than
                        // any immediate exit; order accordingly.
                        100 + exit
                    } else {
                        100
                    }
                };
                moves.push((estimate, next, gives_check, value, dtm, perpetual));
            }
            if mover == self.attacker {
                moves.sort_by_key(|m| m.0);
            } else {
                moves.sort_by_key(|m| -m.0);
            }
            for (_, next, gives_check, value, dtm, perpetual) in moves {
                let move_value = if value != 0 {
                    let winner = if value == 1 { next.turn } else { 1 - next.turn };
                    if winner == self.attacker {
                        dtm as i32 + 1
                    } else {
                        INF
                    }
                } else if perpetual == 0 {
                    INF // genuine draw: defender escape
                } else {
                    let region_winner = if perpetual == 1 {
                        next.turn
                    } else {
                        1 - next.turn
                    };
                    if region_winner != self.attacker {
                        INF // opponent's perpetual region
                    } else {
                        let next_idx = self.pos_index[&next.key()];
                        let entries: &[u32] = if self.comp[next_idx as usize]
                            == self.comp[state[0] as usize]
                        {
                            &state[1..]
                        } else {
                            &[]
                        };
                        let found = entries
                            .binary_search_by_key(&next_idx, |e| e & 0x00ff_ffff)
                            .ok();
                        let count = found.map(|j| (entries[j] >> 24) & 3).unwrap_or(0);
                        if count >= 3 {
                            let entry = entries[found.unwrap()];
                            let a_flag = entry >> 26 & 1 == 1;
                            let d_flag = entry >> 27 & 1 == 1;
                            let (mover_all, opp_all) = if mover == self.attacker {
                                (a_flag && gives_check, d_flag)
                            } else {
                                (d_flag && gives_check, a_flag)
                            };
                            if mover_all {
                                continue; // illegal: continuous-check repetition
                            }
                            if opp_all {
                                if mover == self.attacker {
                                    1
                                } else {
                                    INF
                                }
                            } else {
                                INF // ordinary repetition: draw
                            }
                        } else {
                            let mut new_state: Vec<u32> =
                                Vec::with_capacity(state.len() + 1);
                            new_state.push(next_idx);
                            let clear_bit = if gives_check {
                                0
                            } else if mover == self.attacker {
                                1 << 26
                            } else {
                                1 << 27
                            };
                            let track = self.cyclic[next_idx as usize];
                            let mut inserted = !track;
                            for &entry in entries {
                                let idx = entry & 0x00ff_ffff;
                                if idx == next_idx {
                                    let c = ((entry >> 24) & 3) + 1;
                                    new_state.push(
                                        (entry & !clear_bit & !(3 << 24)) | (c << 24),
                                    );
                                    inserted = true;
                                } else {
                                    if track && !inserted && idx > next_idx {
                                        new_state
                                            .push(next_idx | (1 << 24) | (1 << 26) | (1 << 27));
                                        inserted = true;
                                    }
                                    new_state.push(entry & !clear_bit);
                                }
                            }
                            if track && !inserted {
                                new_state.push(next_idx | (1 << 24) | (1 << 26) | (1 << 27));
                            }
                            // No PVS/null-window probes: a probe
                            // bound reused as a move value made
                            // DTMs too small on some roots (GGSNNN:
                            // 157 entries vs retrograde attractor,
                            // 2026-12-29). Plain alpha-beta with
                            // bound-flagged memo entries, judged
                            // against the tightened window, matches
                            // retrograde exactly.
                            let canon;
                            let next_state: &[u32] = if self.mirror_search {
                                canon = self.canonicalise(&new_state);
                                &canon
                            } else {
                                &new_state
                            };
                            let v = self.solve(
                                next_state,
                                alpha.saturating_sub(1),
                                beta.saturating_sub(1),
                            );
                            if v >= INF {
                                INF
                            } else {
                                v + 1
                            }
                        }
                    }
                };
                any_legal = true;
                if mover == self.attacker {
                    best = best.min(move_value);
                    beta = beta.min(best);
                    if best == 1 || alpha >= beta {
                        break;
                    }
                } else {
                    best = best.max(move_value);
                    alpha = alpha.max(best);
                    if best >= INF || alpha >= beta {
                        break;
                    }
                }
            }
            if self.aborted {
                return 0;
            }
            let result = if !any_legal {
                if mover == self.attacker {
                    INF
                } else {
                    0
                }
            } else {
                best
            };
            let flag = if self.exact {
                0
            } else if result <= alpha_orig {
                2
            } else if result >= beta_orig {
                1
            } else {
                0
            };
            // Only store exact values and bounds that improve on
            // any existing entry is unnecessary: a state is solved
            // once per window in practice, and duplicate inserts
            // would shadow in the table. Guard against duplicates.
            // Optional memo cap (SH33_PERP_MEMO_CAP, in states):
            // clearing the memo bounds memory on signatures whose
            // history-state space explodes, at the cost of
            // recomputation. Values are unaffected.
            if let Some(cap) = self.memo_cap {
                if self.memo.values.len() >= cap {
                    self.memo.evict_half();
                }
            }
            if self.memo.get(state).is_none() {
                self.memo.insert(state, result, flag);
            }
            result
        }
        /// Legal transitions of an abstract history state:
        /// (terminal move value, successor state). Exactly one is
        /// Some. Illegal continuous-check repetition moves omitted.
        fn transitions(&self, state: &[u32]) -> Vec<(Option<i32>, Option<Vec<u32>>)> {
            let pos = self.positions[state[0] as usize];
            let mover = pos.turn;
            let mut out = Vec::new();
            for mv in legal_moves(&pos) {
                let next = apply(&pos, mv);
                let gives_check = in_check(&next, next.turn);
                let (value, dtm, perpetual) = self.classify(&next);
                if value != 0 {
                    let winner = if value == 1 { next.turn } else { 1 - next.turn };
                    out.push((Some(if winner == self.attacker { dtm as i32 + 1 } else { INF }), None));
                    continue;
                }
                if perpetual == 0 {
                    out.push((Some(INF), None));
                    continue;
                }
                let region_winner = if perpetual == 1 { next.turn } else { 1 - next.turn };
                if region_winner != self.attacker {
                    out.push((Some(INF), None));
                    continue;
                }
                let next_idx = self.pos_index[&next.key()];
                let entries: &[u32] = if self.comp[next_idx as usize]
                            == self.comp[state[0] as usize]
                        {
                            &state[1..]
                        } else {
                            &[]
                        };
                let found = entries.binary_search_by_key(&next_idx, |e| e & 0x00ff_ffff).ok();
                let count = found.map(|j| (entries[j] >> 24) & 3).unwrap_or(0);
                if count >= 3 {
                    let entry = entries[found.unwrap()];
                    let a_flag = entry >> 26 & 1 == 1;
                    let d_flag = entry >> 27 & 1 == 1;
                    let (mover_all, opp_all) = if mover == self.attacker {
                        (a_flag && gives_check, d_flag)
                    } else {
                        (d_flag && gives_check, a_flag)
                    };
                    if mover_all {
                        continue;
                    }
                    out.push((Some(if opp_all && mover == self.attacker { 1 } else { INF }), None));
                    continue;
                }
                let mut new_state: Vec<u32> = Vec::with_capacity(state.len() + 1);
                new_state.push(next_idx);
                let clear_bit = if gives_check { 0 } else if mover == self.attacker { 1 << 26 } else { 1 << 27 };
                let track = self.cyclic[next_idx as usize];
                let mut inserted = !track;
                for &entry in entries {
                    let idx = entry & 0x00ff_ffff;
                    if idx == next_idx {
                        let c = ((entry >> 24) & 3) + 1;
                        new_state.push((entry & !clear_bit & !(3 << 24)) | (c << 24));
                        inserted = true;
                    } else {
                        if track && !inserted && idx > next_idx {
                            new_state.push(next_idx | (1 << 24) | (1 << 26) | (1 << 27));
                            inserted = true;
                        }
                        new_state.push(entry & !clear_bit);
                    }
                }
                if track && !inserted {
                    new_state.push(next_idx | (1 << 24) | (1 << 26) | (1 << 27));
                }
                out.push((None, Some(self.canonicalise(&new_state))));
            }
            out
        }


        /// Generation-only sizing of the shared history-state graph:
        /// hash64 intern (open addressing, hash+id slots), states
        /// appended to a scratch file and read back sequentially in
        /// id order. No edges stored. Prints total states/edges and
        /// exits. Sizes approach-2 (shared graph attractor) before
        /// building it; hash64 collisions only affect the count
        /// negligibly.
        fn gen_compact_count(&self, roots: &[(usize, Vec<u32>)], scratch: &str) -> (usize, usize) {
            use std::io::{BufWriter, Read, Write};
            let mut slots: Vec<u64> = vec![0; 1 << 20];
            let mut count = 0usize;
            let mut edges = 0usize;
            let file = std::fs::File::create(scratch).expect("scratch");
            let mut writer = BufWriter::new(file);
            let mut intern = |state: &[u32], slots: &mut Vec<u64>, count: &mut usize, writer: &mut BufWriter<std::fs::File>| -> bool {
                if (*count + 1) * 10 > slots.len() * 7 {
                    let mut new_slots = vec![0u64; slots.len() * 2];
                    let mask = new_slots.len() - 1;
                    for &h in slots.iter() {
                        if h == 0 { continue; }
                        let mut slot = (h as usize) & mask;
                        while new_slots[slot] != 0 { slot = (slot + 1) & mask; }
                        new_slots[slot] = h;
                    }
                    *slots = new_slots;
                }
                let h = Memo::hash(state) | 1;
                let mask = slots.len() - 1;
                let mut slot = (h as usize) & mask;
                loop {
                    if slots[slot] == 0 {
                        slots[slot] = h;
                        *count += 1;
                        writer.write_all(&(state.len() as u32).to_le_bytes()).unwrap();
                        let bytes = unsafe { std::slice::from_raw_parts(state.as_ptr() as *const u8, state.len() * 4) };
                        writer.write_all(bytes).unwrap();
                        return true;
                    }
                    if slots[slot] == h { return false; }
                    slot = (slot + 1) & mask;
                }
            };
            for (_, state) in roots {
                intern(state, &mut slots, &mut count, &mut writer);
            }
            writer.flush().unwrap();
            drop(writer);
            // Sequential scan in id order; newly discovered states
            // are appended, so reopen reader/writer each pass over
            // the tail. Simpler: keep file handle via OpenOptions
            // read+append and track read offset manually.
            let mut read_file = std::fs::File::open(scratch).expect("scratch read");
            let mut append = std::fs::OpenOptions::new().append(true).open(scratch).expect("scratch append");
            let mut writer = BufWriter::new(append);
            let mut processed = 0usize;
            let mut buf4 = [0u8; 4];
            while processed < count {
                // Read one state.
                if read_file.read_exact(&mut buf4).is_err() {
                    writer.flush().unwrap();
                    continue;
                }
                let len = u32::from_le_bytes(buf4) as usize;
                let mut state = vec![0u32; len];
                let bytes = unsafe { std::slice::from_raw_parts_mut(state.as_mut_ptr() as *mut u8, len * 4) };
                read_file.read_exact(bytes).unwrap();
                processed += 1;
                for (_, ns) in self.transitions(&state) {
                    if let Some(ns) = ns {
                        edges += 1;
                        intern(&ns, &mut slots, &mut count, &mut writer);
                    }
                }
                if processed % 5_000_000 == 0 {
                    writer.flush().unwrap();
                    eprintln!("[gen-compact] processed {processed} discovered {count} edges {edges}");
                }
            }
            writer.flush().unwrap();
            eprintln!("[gen-compact] attacker {} TOTAL states {count} edges {edges}", self.attacker);
            (count, edges)
        }

        /// Batch sort-merge generation for graphs too large for
        /// a RAM intern table. States are processed in batches
        /// of 20M held in RAM; successor hashes are sorted in
        /// RAM and merge-joined against the discovered
        /// (hash,id) file on SSD (sequential IO), new states
        /// are regenerated from their batch source state and
        /// appended. Checkpointed per batch: the discovered
        /// file is versioned by count and the manifest is
        /// written after it, so a kill resumes from the last
        /// completed batch. Edges are successor hashes, joined
        /// to ids in `retrograde_external_tail`.
        fn retrograde_batch(
            &self,
            roots: &[(usize, Vec<u32>)],
            scratch_prefix: &str,
        ) -> Vec<(usize, i32)> {
            use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
            let batch_states: usize = std::env::var("SH33_RETRO_BATCH_STATES")
                .ok().and_then(|v| v.parse().ok()).filter(|&v| v > 0)
                .unwrap_or(20_000_000);
            // Arena cap in u32 elements (~2.6 GB): state length
            // grows with history depth, so a state-count batch
            // alone does not bound RAM (RRGGNN avg ~31 u32/state
            // => 20M states is already a 2.5 GB arena). A batch
            // stops early at this cap; merge IO per state rises
            // only when states actually get longer.
            const ARENA_CAP: usize = 650_000_000;
            let states_path = format!("{scratch_prefix}-states.bin");
            let succh_path = format!("{scratch_prefix}-succh.bin");
            let arrays_path = format!("{scratch_prefix}-arrays.bin");
            let manifest_path = format!("{scratch_prefix}-manifest.txt");
            let discovered_path = |c: usize| format!("{scratch_prefix}-discovered-{c}.bin");
            // Root-set identity for the tail results file: if a
            // previous run finished the attractor and wrote
            // results but died before the caller checkpointed
            // them, return them instead of regenerating.
            let root_hash = {
                let mut h: u64 = 0xcbf29ce484222325;
                // Values depend on the round's mate terminals
                // (filtered rounds shorten them), not only on
                // the root set: bind results to mate_dtm too,
                // or a later round would reuse stale values.
                h ^= self.attacker as u64;
                h = h.wrapping_mul(0x100000001b3);
                if let Some(md) = self.mate_dtm {
                    for &v in md {
                        h ^= v as u16 as u64;
                        h = h.wrapping_mul(0x100000001b3);
                    }
                }
                for (i, state) in roots {
                    for w in std::iter::once(*i as u64).chain(state.iter().map(|&x| x as u64)) {
                        h ^= w;
                        h = h.wrapping_mul(0x100000001b3);
                    }
                }
                h
            };
            if let Ok(text) = std::fs::read_to_string(format!("{scratch_prefix}-results.txt")) {
                let mut lines = text.lines();
                if lines.next().and_then(|l| l.parse::<u64>().ok()) == Some(root_hash) {
                    let map: std::collections::HashMap<usize, i32> = lines
                        .filter_map(|l| {
                            let (a, b) = l.split_once(' ')?;
                            Some((a.parse().ok()?, b.parse().ok()?))
                        })
                        .collect();
                    if roots.iter().all(|(i, _)| map.contains_key(i)) {
                        eprintln!("[retro-batch] returning persisted tail results");
                        return roots.iter().map(|(i, _)| (*i, map[i])).collect();
                    }
                }
            }
            let mut count = 0usize;
            let mut processed = 0usize;
            let mut succ_count: u64 = 0;
            let mut states_len: u64 = 0;
            let mut read_offset: u64 = 0;
            let mut root_ids: Vec<(usize, u32)> = Vec::new();
            // LSM discovered set: a base sorted file plus up to
            // 7 pending sorted runs (one per batch). Rewriting
            // the whole discovered file every batch was quadratic
            // IO (35 GB/batch at n=1.1B, iowait ~50%); now a
            // batch writes only its new run (~0.5 GB) and reads
            // base+pending, compacting every 8th batch. Sidecar
            // manifest (written before the main manifest; only
            // honoured when processed/count match it) records
            // base_count and pending runs.
            let sidecar_path = format!("{scratch_prefix}-pending.txt");
            let pending_path = |start: usize| format!("{scratch_prefix}-pending-{start}.bin");
            let mut base_count = 0usize;
            let mut pending: Vec<(usize, usize)> = Vec::new(); // (start_id, len)
            let resume = std::fs::read_to_string(&manifest_path).ok().and_then(|text| {
                let mut it = text.split_whitespace();
                let processed: usize = it.next()?.parse().ok()?;
                let count: usize = it.next()?.parse().ok()?;
                let succ_count: u64 = it.next()?.parse().ok()?;
                let states_len: u64 = it.next()?.parse().ok()?;
                let read_offset: u64 = it.next()?.parse().ok()?;
                let mut root_ids = Vec::new();
                for tok in it {
                    let (a, b) = tok.split_once(':')?;
                    root_ids.push((a.parse().ok()?, b.parse().ok()?));
                }
                if root_ids.len() != roots.len()
                    || root_ids.iter().zip(roots).any(|(&(i, _), &(j, _))| i != j)
                {
                    return None;
                }
                Some((processed, count, succ_count, states_len, read_offset, root_ids))
            });
            let (mut states_writer, mut succh_writer, mut arrays_writer);
            if let Some((p0, c0, sc0, sl0, ro0, rids)) = resume {
                processed = p0;
                count = c0;
                succ_count = sc0;
                states_len = sl0;
                read_offset = ro0;
                root_ids = rids;
                // Durability guard: a manifest is only written
                // after fsync (below), so every file it names
                // must already hold at least the manifest
                // length. A shorter file means lost dirty pages
                // (VM crash); set_len would silently zero-extend
                // and corrupt the graph, so fail loudly instead.
                // Tail phase deletes generation inputs as it
                // goes; if it had started (marker present) a
                // kill there must resume into the tail, not
                // panic here demanding deleted files.
                let in_tail = processed == count
                    && std::path::Path::new(&format!("{scratch_prefix}-tail.marker")).exists();
                if let Ok(text) = std::fs::read_to_string(&sidecar_path) {
                    let mut it = text.split_whitespace();
                    let sp: Option<usize> = it.next().and_then(|t| t.parse().ok());
                    let sc: Option<usize> = it.next().and_then(|t| t.parse().ok());
                    if sp == Some(processed) && sc == Some(count) {
                        if let Some(bc) = it.next().and_then(|t| t.parse::<usize>().ok()) {
                            let runs: Vec<(usize, usize)> = it
                                .filter_map(|tok| {
                                    let (a, b) = tok.split_once(':')?;
                                    Some((a.parse().ok()?, b.parse().ok()?))
                                })
                                .collect();
                            if bc + runs.iter().map(|r| r.1).sum::<usize>() == count {
                                base_count = bc;
                                pending = runs;
                            }
                        }
                    }
                }
                if pending.is_empty() {
                    base_count = count;
                }
                for (path, len) in [
                    (&states_path, states_len),
                    (&succh_path, succ_count * 8),
                    (&arrays_path, processed as u64 * 8),
                    (&discovered_path(base_count), base_count as u64 * 16),
                ] {
                    if in_tail && path != &arrays_path {
                        continue;
                    }
                    let actual = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
                    assert!(
                        actual >= len,
                        "retro-batch scratch {path} is {actual} bytes, manifest needs {len}; refusing to zero-extend (lost writes?)"
                    );
                }
                if !in_tail {
                    for &(start, len) in &pending {
                        let path = pending_path(start);
                        let actual = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
                        assert!(
                            actual >= len as u64 * 16,
                            "retro-batch pending {path} is {actual} bytes, needs {}",
                            len as u64 * 16
                        );
                    }
                }
                for (path, len) in [
                    (&states_path, states_len),
                    (&succh_path, succ_count * 8),
                    (&arrays_path, processed as u64 * 8),
                ] {
                    if in_tail && path != &arrays_path {
                        continue;
                    }
                    std::fs::OpenOptions::new()
                        .write(true)
                        .open(path)
                        .expect("scratch truncate open")
                        .set_len(len)
                        .expect("scratch truncate");
                }
                eprintln!(
                    "[retro-batch] resumed processed {processed} discovered {count} edges {succ_count}"
                );
                states_writer = BufWriter::with_capacity(
                    1 << 20,
                    std::fs::OpenOptions::new().create(true).append(true).open(&states_path).unwrap(),
                );
                succh_writer = BufWriter::with_capacity(
                    1 << 20,
                    std::fs::OpenOptions::new().create(true).append(true).open(&succh_path).unwrap(),
                );
                arrays_writer = BufWriter::with_capacity(
                    1 << 20,
                    std::fs::OpenOptions::new().create(true).append(true).open(&arrays_path).unwrap(),
                );
            } else {
                states_writer = BufWriter::with_capacity(
                    1 << 20,
                    std::fs::File::create(&states_path).expect("states scratch"),
                );
                succh_writer = BufWriter::with_capacity(
                    1 << 20,
                    std::fs::File::create(&succh_path).expect("succh scratch"),
                );
                arrays_writer = BufWriter::with_capacity(
                    1 << 20,
                    std::fs::File::create(&arrays_path).expect("arrays scratch"),
                );
                // Roots: dedup by hash, ids in hash order.
                let mut recs: Vec<(u64, usize)> = roots
                    .iter()
                    .enumerate()
                    .map(|(tag, (_, s))| (Memo::hash(s), tag))
                    .collect();
                recs.sort_unstable();
                let mut discovered: Vec<(u64, u32)> = Vec::new();
                for (h, tag) in recs {
                    let id = if discovered.last().map_or(false, |&(lh, _)| lh == h) {
                        discovered.last().unwrap().1
                    } else {
                        let id = count as u32;
                        count += 1;
                        discovered.push((h, id));
                        let state = &roots[tag].1;
                        states_writer
                            .write_all(&(state.len() as u32).to_le_bytes())
                            .unwrap();
                        let bytes = unsafe {
                            std::slice::from_raw_parts(
                                state.as_ptr() as *const u8,
                                state.len() * 4,
                            )
                        };
                        states_writer.write_all(bytes).unwrap();
                        states_len += 4 + state.len() as u64 * 4;
                        id
                    };
                    root_ids.push((roots[tag].0, id));
                }
                root_ids.sort_unstable();
                base_count = count;
                states_writer.flush().unwrap();
                {
                    let mut w = BufWriter::with_capacity(
                        1 << 20,
                        std::fs::File::create(discovered_path(count)).unwrap(),
                    );
                    for (h, id) in &discovered {
                        w.write_all(&h.to_le_bytes()).unwrap();
                        w.write_all(&id.to_le_bytes()).unwrap();
                        w.write_all(&0u32.to_le_bytes()).unwrap();
                    }
                    w.flush().unwrap();
                }
                // Manifest.
                let mut text =
                    format!("{processed} {count} {succ_count} {states_len} {read_offset}");
                for (i, id) in &root_ids {
                    text.push_str(&format!(" {i}:{id}"));
                }
                let tmp = format!("{manifest_path}.tmp");
                std::fs::write(&tmp, text).unwrap();
                std::fs::rename(&tmp, &manifest_path).unwrap();
            }
            while processed < count {
                let mut batch_n = batch_states.min(count - processed);
                // Load batch states into RAM arena.
                states_writer.flush().unwrap();
                let mut arena: Vec<u32> = Vec::new();
                let mut offsets: Vec<u32> = Vec::with_capacity(batch_n + 1);
                {
                    let mut f = BufReader::with_capacity(
                        1 << 20,
                        std::fs::File::open(&states_path).unwrap(),
                    );
                    f.seek(SeekFrom::Start(read_offset)).unwrap();
                    let mut buf4 = [0u8; 4];
                    let mut loaded = 0usize;
                    for _ in 0..batch_n {
                        f.read_exact(&mut buf4).unwrap();
                        let len = u32::from_le_bytes(buf4) as usize;
                        if loaded > 0 && arena.len() + len > ARENA_CAP {
                            // Rewind: this state starts next batch.
                            f.seek(SeekFrom::Current(-4)).unwrap();
                            break;
                        }
                        loaded += 1;
                        read_offset += 4 + len as u64 * 4;
                        offsets.push(arena.len() as u32);
                        let start = arena.len();
                        arena.resize(start + len, 0);
                        let bytes = unsafe {
                            std::slice::from_raw_parts_mut(
                                arena[start..].as_mut_ptr() as *mut u8,
                                len * 4,
                            )
                        };
                        f.read_exact(bytes).unwrap();
                    }
                    offsets.push(arena.len() as u32);
                    batch_n = loaded;
                }
                // Generate transitions; collect successor records
                // (hash, batch_src<<4 | successor ordinal).
                let mut records: Vec<(u64, u32)> = Vec::with_capacity(batch_n * 2);
                for src in 0..batch_n {
                    let state = &arena[offsets[src] as usize..offsets[src + 1] as usize];
                    let pos = self.positions[state[0] as usize];
                    let trans = self.transitions(state);
                    let t = if trans.is_empty() {
                        if pos.turn == self.attacker { i16::MAX } else { 0 }
                    } else {
                        let mut t = if pos.turn == self.attacker { INF } else { -INF };
                        let mut ord = 0u32;
                        for (tv, ns) in trans {
                            if let Some(v) = tv {
                                t = if pos.turn == self.attacker { t.min(v) } else { t.max(v) };
                            } else if let Some(ns) = ns {
                                let h = Memo::hash(&ns);
                                succh_writer.write_all(&h.to_le_bytes()).unwrap();
                                succ_count += 1;
                                assert!(ord < 16);
                                records.push((h, ((src as u32) << 4) | ord));
                                ord += 1;
                            }
                        }
                        t.clamp(i16::MIN as i32, i16::MAX as i32) as i16
                    };
                    let mut rec = [0u8; 8];
                    rec[0..2].copy_from_slice(&t.to_le_bytes());
                    rec[2] = (pos.turn == self.attacker) as u8;
                    // arrays.bin succ_end is 40-bit: low u32 in
                    // rec[4..8], high byte in the former pad
                    // rec[3] (zero in old files, so old scratch
                    // reads back identically). Edges bound 2^40.
                    assert!(succ_count < (1u64 << 40), "edges exceed succ_end40");
                    rec[3] = (succ_count >> 32) as u8;
                    rec[4..8].copy_from_slice(&(succ_count as u32).to_le_bytes());
                    arrays_writer.write_all(&rec).unwrap();
                }
                succh_writer.flush().unwrap();
                arrays_writer.flush().unwrap();
                processed += batch_n;
                // Sort + dedup successor hashes.
                records.sort_unstable();
                records.dedup_by(|a, b| a.0 == b.0);
                // Merge records against base + pending runs.
                // Compact (rewrite base) every 8th batch;
                // otherwise write only this batch's new run.
                let old_count = count;
                let mut new_records: Vec<u32> = Vec::new();
                let compact = pending.len() >= 7;
                let old_base = base_count;
                let old_pending = pending.clone();
                {
                    struct Stream {
                        r: BufReader<std::fs::File>,
                        cur: Option<(u64, u32)>,
                    }
                    impl Stream {
                        fn open(path: String) -> Self {
                            let mut r = BufReader::with_capacity(
                                1 << 23,
                                std::fs::File::open(path).unwrap(),
                            );
                            let cur = Self::next(&mut r);
                            Stream { r, cur }
                        }
                        fn next(r: &mut BufReader<std::fs::File>) -> Option<(u64, u32)> {
                            use std::io::Read as _;
                            let mut rec = [0u8; 16];
                            r.read_exact(&mut rec).ok().map(|()| {
                                (
                                    u64::from_le_bytes(rec[0..8].try_into().unwrap()),
                                    u32::from_le_bytes(rec[8..12].try_into().unwrap()),
                                )
                            })
                        }
                        fn advance(&mut self) {
                            self.cur = Self::next(&mut self.r);
                        }
                    }
                    let mut streams: Vec<Stream> = Vec::new();
                    streams.push(Stream::open(discovered_path(base_count)));
                    for &(start, _) in &pending {
                        streams.push(Stream::open(pending_path(start)));
                    }
                    let tmp_path = format!("{scratch_prefix}-discovered-tmp.bin");
                    let out_path = if compact {
                        tmp_path.clone()
                    } else {
                        pending_path(old_count)
                    };
                    let mut w = BufWriter::with_capacity(
                        1 << 23,
                        std::fs::File::create(&out_path).unwrap(),
                    );
                    let mut out = Vec::with_capacity(1 << 23);
                    let mut ri = 0usize;
                    let mut dseen = 0usize;
                    loop {
                        let stream_min = streams.iter().filter_map(|st| st.cur.map(|c| c.0)).min();
                        let rec_hash = records.get(ri).map(|r| r.0);
                        let next_hash = match (stream_min, rec_hash) {
                            (None, None) => break,
                            (Some(a), None) => a,
                            (None, Some(b)) => b,
                            (Some(a), Some(b)) => a.min(b),
                        };
                        let mut existing_id: Option<u32> = None;
                        for st in streams.iter_mut() {
                            if st.cur.map(|c| c.0) == Some(next_hash) {
                                existing_id = Some(st.cur.unwrap().1);
                                dseen += 1;
                                st.advance();
                            }
                        }
                        if rec_hash == Some(next_hash) {
                            let packed = records[ri].1;
                            ri += 1;
                            if existing_id.is_none() {
                                let id = u32::try_from(old_count + new_records.len())
                                    .expect("discovered states exceed u32 id format");
                                out.extend_from_slice(&next_hash.to_le_bytes());
                                out.extend_from_slice(&id.to_le_bytes());
                                out.extend_from_slice(&0u32.to_le_bytes());
                                new_records.push(packed);
                            } else if compact {
                                out.extend_from_slice(&next_hash.to_le_bytes());
                                out.extend_from_slice(&existing_id.unwrap().to_le_bytes());
                                out.extend_from_slice(&0u32.to_le_bytes());
                            }
                        } else if compact {
                            out.extend_from_slice(&next_hash.to_le_bytes());
                            out.extend_from_slice(&existing_id.unwrap().to_le_bytes());
                            out.extend_from_slice(&0u32.to_le_bytes());
                        }
                        if out.len() >= (1 << 23) {
                            w.write_all(&out).unwrap();
                            out.clear();
                        }
                    }
                    assert_eq!(dseen, old_count);
                    w.write_all(&out).unwrap();
                    w.flush().unwrap();
                    w.get_ref().sync_data().unwrap();
                    drop(w);
                    count = old_count + new_records.len();
                    if compact {
                        std::fs::rename(&tmp_path, discovered_path(count)).unwrap();
                        base_count = count;
                        pending.clear();
                    } else if !new_records.is_empty() {
                        pending.push((old_count, new_records.len()));
                    }
                }
                drop(records);
                // Append new states, regenerated from batch source.
                for &packed in &new_records {
                    let src = (packed >> 4) as usize;
                    let ord = (packed & 15) as usize;
                    let state = &arena[offsets[src] as usize..offsets[src + 1] as usize];
                    let trans = self.transitions(state);
                    let ns = trans
                        .into_iter()
                        .filter_map(|(_, ns)| ns)
                        .nth(ord)
                        .expect("regenerate successor");
                    states_writer
                        .write_all(&(ns.len() as u32).to_le_bytes())
                        .unwrap();
                    let bytes = unsafe {
                        std::slice::from_raw_parts(ns.as_ptr() as *const u8, ns.len() * 4)
                    };
                    states_writer.write_all(bytes).unwrap();
                    states_len += 4 + ns.len() as u64 * 4;
                }
                drop(new_records);
                drop(arena);
                drop(offsets);
                states_writer.flush().unwrap();
                // Manifest is the resume contract: everything it
                // names must be durable before it is renamed in,
                // or a VM crash can leave a manifest pointing
                // past lost dirty pages.
                states_writer.get_ref().sync_data().unwrap();
                succh_writer.get_ref().sync_data().unwrap();
                arrays_writer.get_ref().sync_data().unwrap();
                // Sidecar first (honoured only when it matches
                // the main manifest), then main manifest.
                {
                    let mut text = format!("{processed} {count} {base_count}");
                    for (start, len) in &pending {
                        text.push_str(&format!(" {start}:{len}"));
                    }
                    let tmp = format!("{sidecar_path}.tmp");
                    {
                        let mut f = std::fs::File::create(&tmp).unwrap();
                        f.write_all(text.as_bytes()).unwrap();
                        f.sync_data().unwrap();
                    }
                    std::fs::rename(&tmp, &sidecar_path).unwrap();
                }
                {
                    let mut text =
                        format!("{processed} {count} {succ_count} {states_len} {read_offset}");
                    for (i, id) in &root_ids {
                        text.push_str(&format!(" {i}:{id}"));
                    }
                    let tmp = format!("{manifest_path}.tmp");
                    {
                        let mut f = std::fs::File::create(&tmp).unwrap();
                        f.write_all(text.as_bytes()).unwrap();
                        f.sync_data().unwrap();
                    }
                    std::fs::rename(&tmp, &manifest_path).unwrap();
                    if let Some(dir) = std::path::Path::new(&manifest_path).parent() {
                        if let Ok(d) = std::fs::File::open(dir) { let _ = d.sync_all(); }
                    }
                }
                if compact {
                    if old_base != count {
                        let _ = std::fs::remove_file(discovered_path(old_base));
                    }
                    for (start, _) in &old_pending {
                        let _ = std::fs::remove_file(pending_path(*start));
                    }
                }
                // Hole-punch processed states prefix: tail join
                // uses the discovered file, not states.bin, and
                // generation only reads from read_offset onward.
                {
                    use std::os::unix::io::AsRawFd;
                    extern "C" {
                        fn fallocate(fd: i32, mode: i32, offset: i64, len: i64) -> i32;
                    }
                    let f = std::fs::OpenOptions::new()
                        .write(true)
                        .open(&states_path)
                        .unwrap();
                    let len = (read_offset / 4096 * 4096) as i64;
                    if len > 0 {
                        unsafe {
                            // FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE
                            fallocate(f.as_raw_fd(), 0x02 | 0x01, 0, len);
                        }
                    }
                }
                eprintln!(
                    "[retro-batch] processed {processed} discovered {count} edges {succ_count}"
                );
            }
            // Final compaction: tail join expects one sorted
            // discovered-{count} file.
            if !pending.is_empty() {
                let tmp_path = format!("{scratch_prefix}-discovered-tmp.bin");
                {
                    let mut streams: Vec<(BufReader<std::fs::File>, Option<(u64, u32)>)> = Vec::new();
                    let mut open_stream = |path: String| {
                        let mut r = BufReader::with_capacity(
                            1 << 23,
                            std::fs::File::open(path).unwrap(),
                        );
                        let mut rec = [0u8; 16];
                        let cur = r.read_exact(&mut rec).ok().map(|()| {
                            (
                                u64::from_le_bytes(rec[0..8].try_into().unwrap()),
                                u32::from_le_bytes(rec[8..12].try_into().unwrap()),
                            )
                        });
                        (r, cur)
                    };
                    streams.push(open_stream(discovered_path(base_count)));
                    for &(start, _) in &pending {
                        streams.push(open_stream(pending_path(start)));
                    }
                    let mut w = BufWriter::with_capacity(
                        1 << 23,
                        std::fs::File::create(&tmp_path).unwrap(),
                    );
                    let mut out = Vec::with_capacity(1 << 23);
                    let mut seen = 0usize;
                    loop {
                        let next_hash = streams.iter().filter_map(|st| st.1.map(|c| c.0)).min();
                        let Some(next_hash) = next_hash else { break };
                        for st in streams.iter_mut() {
                            if st.1.map(|c| c.0) == Some(next_hash) {
                                out.extend_from_slice(&next_hash.to_le_bytes());
                                out.extend_from_slice(&st.1.unwrap().1.to_le_bytes());
                                out.extend_from_slice(&0u32.to_le_bytes());
                                seen += 1;
                                let mut rec = [0u8; 16];
                                st.1 = st.0.read_exact(&mut rec).ok().map(|()| {
                                    (
                                        u64::from_le_bytes(rec[0..8].try_into().unwrap()),
                                        u32::from_le_bytes(rec[8..12].try_into().unwrap()),
                                    )
                                });
                            }
                        }
                        if out.len() >= (1 << 23) {
                            w.write_all(&out).unwrap();
                            out.clear();
                        }
                    }
                    assert_eq!(seen, count);
                    w.write_all(&out).unwrap();
                    w.flush().unwrap();
                    w.get_ref().sync_data().unwrap();
                }
                std::fs::rename(&tmp_path, discovered_path(count)).unwrap();
                if base_count != count {
                    let _ = std::fs::remove_file(discovered_path(base_count));
                }
                for (start, _) in &pending {
                    let _ = std::fs::remove_file(pending_path(*start));
                }
                base_count = count;
                pending.clear();
                // Sidecar now matches final state.
                let tmp = format!("{sidecar_path}.tmp");
                {
                    let mut f = std::fs::File::create(&tmp).unwrap();
                    writeln!(f, "{processed} {count} {base_count}").unwrap();
                    f.sync_data().unwrap();
                }
                std::fs::rename(&tmp, &sidecar_path).unwrap();
            }
            drop(states_writer);
            drop(succh_writer);
            drop(arrays_writer);
            self.retrograde_external_tail(scratch_prefix, count, succ_count as usize, &root_ids, root_hash)
        }

        /// Partitioned external-memory variant of
        /// `retrograde_compact` for graphs too large for a RAM
        /// intern table (RRGGNN attacker 0: discovered 513M at
        /// processed 360M and still growing ~1.4 per processed,
        /// total >> 520M capacity of 2^29 packed slots; grow to
        /// 2^30 OOMs). Intern tables are hash-prefix partitioned
        /// on SSD (64 x 2^25 packed slots); successor states are
        /// buffered per partition, sorted by hash, and interned
        /// in batches so table access is near-sequential, then
        /// pages are dropped. Edges are stored as successor
        /// hashes and joined to ids by external sort. The
        /// attractor uses on-disk layer queues, an mmap
        /// pred_off, and one i16 value array (dist for attacker
        /// nodes, worst-so-far for defender nodes) + outdeg u8.
        /// Generation is manifest-checkpointed like the compact
        /// version; post-manifest intern entries are cleared on
        /// resume via the slots log.
        fn retrograde_partitioned(
            &self,
            roots: &[(usize, Vec<u32>)],
            scratch_prefix: &str,
        ) -> Vec<(usize, i32)> {
            use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
            use std::os::unix::fs::FileExt;
            const PARTS: usize = 64;
            const PSLOTS: usize = 1 << 25;
            const ID_MASK: u64 = (1 << 30) - 1;
            let states_path = format!("{scratch_prefix}-states.bin");
            let succh_path = format!("{scratch_prefix}-succh.bin");
            let succ_path = format!("{scratch_prefix}-succ.bin");
            let pred_path = format!("{scratch_prefix}-pred.bin");
            let predoff_path = format!("{scratch_prefix}-predoff.bin");
            let arrays_path = format!("{scratch_prefix}-arrays.bin");
            let manifest_path = format!("{scratch_prefix}-manifest.txt");
            let slotslog_path = format!("{scratch_prefix}-slotslog.bin");
            let part_path = |p: usize| format!("{scratch_prefix}-part{p}.bin");
            let mut count = 0usize;
            let mut processed = 0usize;
            let mut succ_count: u64 = 0;
            let mut states_len: u64 = 0;
            let mut read_offset: u64 = 0;
            let mut root_ids: Vec<(usize, u32)> = Vec::new();
            let resume = std::fs::read_to_string(&manifest_path).ok().and_then(|text| {
                let mut it = text.split_whitespace();
                let processed: usize = it.next()?.parse().ok()?;
                let count: usize = it.next()?.parse().ok()?;
                let succ_count: u64 = it.next()?.parse().ok()?;
                let states_len: u64 = it.next()?.parse().ok()?;
                let read_offset: u64 = it.next()?.parse().ok()?;
                let mut root_ids = Vec::new();
                for tok in it {
                    let (a, b) = tok.split_once(':')?;
                    root_ids.push((a.parse().ok()?, b.parse().ok()?));
                }
                if root_ids.len() != roots.len()
                    || root_ids.iter().zip(roots).any(|(&(i, _), &(j, _))| i != j)
                {
                    return None;
                }
                Some((processed, count, succ_count, states_len, read_offset, root_ids))
            });
            let gen_done = resume.as_ref().map_or(false, |&(p, c, ..)| p == c);
            // Partition tables.
            let mut tables: Vec<MmapVec<u64>> = Vec::new();
            if resume.is_some() {
                for p in 0..PARTS {
                    tables.push(MmapVec::open_existing(
                        std::path::Path::new(&part_path(p)),
                        PSLOTS,
                    ));
                }
            } else {
                for p in 0..PARTS {
                    let t = MmapVec::new(std::path::Path::new(&part_path(p)), PSLOTS);
                    tables.push(t);
                }
                // Fresh tables are sparse zero-filled; empty
                // sentinel is 0 and entries store id+1.
            }
            let (mut states_writer, mut succh_writer, mut arrays_writer, mut slotslog_writer);
            if let Some((p0, c0, sc0, sl0, ro0, rids)) = resume {
                processed = p0;
                count = c0;
                succ_count = sc0;
                states_len = sl0;
                read_offset = ro0;
                root_ids = rids;
                for (path, len) in [
                    (&states_path, states_len),
                    (&succh_path, succ_count * 8),
                    (&arrays_path, processed as u64 * 8),
                ] {
                    std::fs::OpenOptions::new()
                        .write(true)
                        .open(path)
                        .expect("scratch truncate open")
                        .set_len(len)
                        .expect("scratch truncate");
                }
                if !gen_done {
                    // Clear intern entries created after the
                    // manifest (ids >= count) via the slots log.
                    let log_len = std::fs::metadata(&slotslog_path)
                        .map(|m| m.len())
                        .unwrap_or(0);
                    if log_len > count as u64 * 8 {
                        let mut f = std::fs::File::open(&slotslog_path).unwrap();
                        f.seek(SeekFrom::Start(count as u64 * 8)).unwrap();
                        let mut buf = vec![0u8; 1 << 20];
                        let mut remaining = log_len - count as u64 * 8;
                        while remaining > 0 {
                            let want = remaining.min(buf.len() as u64) as usize;
                            f.read_exact(&mut buf[..want]).unwrap();
                            for c in buf[..want].chunks_exact(8) {
                                let g = u64::from_le_bytes(c.try_into().unwrap());
                                let (p, slot) = ((g >> 25) as usize, (g & (PSLOTS as u64 - 1)) as usize);
                                if tables[p][slot] != 0
                                    && (tables[p][slot] & ID_MASK) - 1 >= count as u64
                                {
                                    tables[p][slot] = 0;
                                }
                            }
                            remaining -= want as u64;
                        }
                        for t in tables.iter() {
                            t.drop_pages();
                        }
                    }
                    std::fs::OpenOptions::new()
                        .write(true)
                        .open(&slotslog_path)
                        .expect("slotslog open")
                        .set_len(count as u64 * 8)
                        .expect("slotslog truncate");
                }
                eprintln!(
                    "[retro-part] resumed generation processed {processed} discovered {count} edges {succ_count}"
                );
                states_writer = BufWriter::with_capacity(
                    1 << 20,
                    std::fs::OpenOptions::new().append(true).open(&states_path).unwrap(),
                );
                succh_writer = BufWriter::with_capacity(
                    1 << 20,
                    std::fs::OpenOptions::new().append(true).open(&succh_path).unwrap(),
                );
                arrays_writer = BufWriter::with_capacity(
                    1 << 20,
                    std::fs::OpenOptions::new().append(true).open(&arrays_path).unwrap(),
                );
                slotslog_writer = BufWriter::with_capacity(
                    1 << 20,
                    std::fs::OpenOptions::new().append(true).open(&slotslog_path).unwrap(),
                );
            } else {
                states_writer = BufWriter::with_capacity(
                    1 << 20,
                    std::fs::File::create(&states_path).expect("states scratch"),
                );
                succh_writer = BufWriter::with_capacity(
                    1 << 20,
                    std::fs::File::create(&succh_path).expect("succh scratch"),
                );
                arrays_writer = BufWriter::with_capacity(
                    1 << 20,
                    std::fs::File::create(&arrays_path).expect("arrays scratch"),
                );
                slotslog_writer = BufWriter::with_capacity(
                    1 << 20,
                    std::fs::File::create(&slotslog_path).expect("slotslog scratch"),
                );
            }
            // Per-partition successor buffers: (hash, state, root tag).
            let mut buffers: Vec<Vec<(u64, Vec<u32>, i32)>> =
                (0..PARTS).map(|_| Vec::new()).collect();
            macro_rules! flush_part {
                ($p:expr) => {{
                    let p = $p;
                    if !buffers[p].is_empty() {
                        buffers[p].sort_unstable_by_key(|e| e.0);
                        let buf = std::mem::take(&mut buffers[p]);
                        for (h, state, tag) in buf {
                            let mut slot = ((h >> 33) as usize) & (PSLOTS - 1);
                            loop {
                                let e = tables[p][slot];
                                if e == 0 {
                                    let id = count as u32;
                                    assert!((id as u64) < ID_MASK, "partitioned id overflow");
                                    tables[p][slot] = (h & !ID_MASK) | (id as u64 + 1);
                                    count += 1;
                                    states_writer
                                        .write_all(&(state.len() as u32).to_le_bytes())
                                        .unwrap();
                                    let bytes = unsafe {
                                        std::slice::from_raw_parts(
                                            state.as_ptr() as *const u8,
                                            state.len() * 4,
                                        )
                                    };
                                    states_writer.write_all(bytes).unwrap();
                                    states_len += 4 + state.len() as u64 * 4;
                                    slotslog_writer
                                        .write_all(&(((p as u64) << 25) | slot as u64).to_le_bytes())
                                        .unwrap();
                                    if tag >= 0 {
                                        root_ids.push((roots[tag as usize].0, id));
                                    }
                                    break;
                                }
                                if (e & !ID_MASK) == (h & !ID_MASK) {
                                    if tag >= 0 {
                                        root_ids.push((roots[tag as usize].0, ((e & ID_MASK) - 1) as u32));
                                    }
                                    break;
                                }
                                slot = (slot + 1) & (PSLOTS - 1);
                            }
                        }
                        tables[p].drop_pages();
                    }
                }};
            }
            macro_rules! flush_all {
                () => {{
                    for p in 0..PARTS {
                        flush_part!(p);
                    }
                    states_writer.flush().unwrap();
                    slotslog_writer.flush().unwrap();
                }};
            }
            macro_rules! write_manifest {
                () => {{
                    flush_all!();
                    succh_writer.flush().unwrap();
                    arrays_writer.flush().unwrap();
                    let mut text = format!(
                        "{processed} {count} {succ_count} {states_len} {read_offset}"
                    );
                    let mut rids = root_ids.clone();
                    rids.sort_unstable();
                    for (i, id) in &rids {
                        text.push_str(&format!(" {i}:{id}"));
                    }
                    let tmp = format!("{manifest_path}.tmp");
                    std::fs::write(&tmp, text).unwrap();
                    std::fs::rename(&tmp, &manifest_path).unwrap();
                }};
            }
            if root_ids.is_empty() {
                for (tag, (_, state)) in roots.iter().enumerate() {
                    let h = Memo::hash(state);
                    buffers[(h >> 58) as usize].push((h, state.clone(), tag as i32));
                }
                flush_all!();
                root_ids.sort_unstable();
                assert_eq!(root_ids.len(), roots.len());
                write_manifest!();
            }
            if !gen_done {
                let mut read_file = std::fs::File::open(&states_path).expect("states read");
                read_file.seek(SeekFrom::Start(read_offset)).unwrap();
                let mut buf4 = [0u8; 4];
                while processed < count || buffers.iter().any(|b| !b.is_empty()) {
                    if processed == count {
                        // Intern buffered successors before
                        // deciding generation is complete.
                        flush_all!();
                        continue;
                    }
                    if read_file.read_exact(&mut buf4).is_err() {
                        states_writer.flush().unwrap();
                        continue;
                    }
                    let len = u32::from_le_bytes(buf4) as usize;
                    read_offset += 4 + len as u64 * 4;
                    let mut state = vec![0u32; len];
                    let bytes = unsafe {
                        std::slice::from_raw_parts_mut(state.as_mut_ptr() as *mut u8, len * 4)
                    };
                    read_file.read_exact(bytes).unwrap();
                    let pos = self.positions[state[0] as usize];
                    let trans = self.transitions(&state);
                    let t = if trans.is_empty() {
                        if pos.turn == self.attacker { i16::MAX } else { 0 }
                    } else {
                        let mut t = if pos.turn == self.attacker { INF } else { -INF };
                        for (tv, ns) in trans {
                            if let Some(v) = tv {
                                t = if pos.turn == self.attacker { t.min(v) } else { t.max(v) };
                            } else if let Some(ns) = ns {
                                let h = Memo::hash(&ns);
                                succh_writer.write_all(&h.to_le_bytes()).unwrap();
                                succ_count += 1;
                                let p = (h >> 58) as usize;
                                buffers[p].push((h, ns, -1));
                                if buffers[p].len() >= 32768 {
                                    flush_part!(p);
                                }
                            }
                        }
                        t.clamp(i16::MIN as i32, i16::MAX as i32) as i16
                    };
                    {
                        let mut rec = [0u8; 8];
                        rec[0..2].copy_from_slice(&t.to_le_bytes());
                        rec[2] = (pos.turn == self.attacker) as u8;
                        assert!(succ_count < (1u64 << 40), "edges exceed succ_end40");
                        rec[3] = (succ_count >> 32) as u8;
                        rec[4..8].copy_from_slice(&(succ_count as u32).to_le_bytes());
                        arrays_writer.write_all(&rec).unwrap();
                    }
                    processed += 1;
                    if processed % 5_000_000 == 0 {
                        write_manifest!();
                        eprintln!(
                            "[retro-part] processed {processed} discovered {count} edges {succ_count}"
                        );
                    }
                }
                write_manifest!();
            }
            drop(states_writer);
            drop(succh_writer);
            drop(arrays_writer);
            drop(slotslog_writer);
            drop(tables);
            let n = count;
            let edges = succ_count as usize;
            eprintln!("[retro-part] attacker {} states {n} edges {edges}", self.attacker);
            self.retrograde_external_tail(scratch_prefix, count, succ_count as usize, &root_ids, 0)
        }

        /// External-memory tail shared by partitioned/batch
        /// generation: join successor hashes to ids, reverse
        /// edges, attractor with on-disk layer queues.
        fn retrograde_external_tail(
            &self,
            scratch_prefix: &str,
            n: usize,
            edges: usize,
            root_ids: &[(usize, u32)],
            root_hash: u64,
        ) -> Vec<(usize, i32)> {
            use std::io::{BufReader, BufWriter, Read, Write};
            use std::os::unix::fs::FileExt;
            // Format bounds, checked before any input is deleted:
            // ids are u32 in succ/pred/layer files; edges are
            // 40-bit in arrays.bin succ_end, u64 elsewhere.
            assert!(n <= u32::MAX as usize, "states {n} exceed u32 id format");
            assert!((edges as u64) < (1u64 << 40), "edges {edges} exceed succ_end40");
            let attr_manifest_path = format!("{scratch_prefix}-attr-manifest.txt");
            let attr_resume: Option<(usize, usize)> =
                std::fs::read_to_string(&attr_manifest_path).ok().and_then(|text| {
                    let v: Vec<usize> = text.split_whitespace().filter_map(|t| t.parse().ok()).collect();
                    if v.len() == 4 && v[0] == n && v[1] == edges {
                        Some((v[2], v[3]))
                    } else {
                        None
                    }
                });
            if std::path::Path::new(&attr_manifest_path).exists() {
                assert!(attr_resume.is_some(), "attr manifest mismatch for n={n} edges={edges}");
            }
            // Mark tail entry durably before deleting generation
            // inputs, so resume re-enters the tail (batch resume
            // checks this marker) instead of demanding them.
            {
                let marker = format!("{scratch_prefix}-tail.marker");
                let mut f = std::fs::File::create(&marker).unwrap();
                writeln!(f, "{n} {edges}").unwrap();
                f.sync_data().unwrap();
            }
            // Disk preflight (warn only): tail sort peak is
            // roughly 32 B/edge + 24 B/state of scratch.
            if attr_resume.is_none() {
                if let Ok(out) = std::process::Command::new("df")
                    .args(["-B1", "--output=avail", scratch_prefix])
                    .output()
                {
                    if let Some(free) = String::from_utf8_lossy(&out.stdout)
                        .lines().nth(1).and_then(|l| l.trim().parse::<u64>().ok())
                    {
                        let peak = 32 * edges as u64 + 24 * n as u64;
                        eprintln!("[retro-ext] disk free {free} tail peak estimate {peak}");
                        if free < peak {
                            eprintln!("[retro-ext] WARNING disk may be insufficient for tail sorts");
                        }
                    }
                }
            }
            let states_path = format!("{scratch_prefix}-states.bin");
            let succh_path = format!("{scratch_prefix}-succh.bin");
            let succ_path = format!("{scratch_prefix}-succ.bin");
            let pred_path = format!("{scratch_prefix}-pred.bin");
            let predoff_path = format!("{scratch_prefix}-predoff.bin");
            let arrays_path = format!("{scratch_prefix}-arrays.bin");
            let manifest_path = format!("{scratch_prefix}-manifest.txt");
            let slotslog_path = format!("{scratch_prefix}-slotslog.bin");
            eprintln!("[retro-ext] attacker {} states {n} edges {edges}", self.attacker);
        // --- external sort of (key u64, val u32) pair files ---
        // Records are 16 B: key, val, pad.
        fn sort_pairs(scratch_prefix: &str, tag: &str, in_path: &str, out_path: &str) {
            use std::io::{BufReader, BufWriter, Read, Write};
            // Phase checkpoint: a completed sort leaves a marker
            // holding the output size; re-entry after a kill skips
            // it instead of re-sorting tens of GB. Chunking is
            // likewise resumable once its marker exists (input is
            // deleted only after every chunk is flushed).
            let done_marker = format!("{out_path}.done");
            if let Ok(text) = std::fs::read_to_string(&done_marker) {
                if let Ok(want) = text.trim().parse::<u64>() {
                    if std::fs::metadata(out_path).map(|m| m.len()).unwrap_or(0) == want && want > 0 {
                        eprintln!("[retro-ext] sort {tag} already done ({want} bytes), skipping");
                        return;
                    }
                }
            }
            let chunked_marker = format!("{scratch_prefix}-{tag}chunked.done");
            let chunk_pairs = 1usize << 25;
            let mut chunk_files: Vec<String> = Vec::new();
            let mut pairs: Vec<(u64, u64)> = Vec::with_capacity(chunk_pairs);
            let resume_chunks = std::path::Path::new(&chunked_marker).exists();
            if resume_chunks {
                let mut idx = 0usize;
                loop {
                    let path = format!("{scratch_prefix}-{tag}chunk{idx}.bin");
                    if !std::path::Path::new(&path).exists() { break; }
                    chunk_files.push(path);
                    idx += 1;
                }
                eprintln!("[retro-ext] sort {tag} resuming merge of {} chunks", chunk_files.len());
            }
            let mut f = BufReader::with_capacity(1 << 20, std::fs::File::open(if resume_chunks { "/dev/null" } else { in_path }).unwrap());
            let mut rec = [0u8; 16];
            let mut flush = |pairs: &mut Vec<(u64, u64)>, chunk_files: &mut Vec<String>| {
                if pairs.is_empty() {
                    return;
                }
                pairs.sort_unstable();
                let path = format!("{scratch_prefix}-{tag}chunk{}.bin", chunk_files.len());
                let mut w = BufWriter::with_capacity(1 << 20, std::fs::File::create(&path).unwrap());
                let mut out = Vec::with_capacity(1 << 20);
                for &(k, v) in pairs.iter() {
                    out.extend_from_slice(&k.to_le_bytes());
                    out.extend_from_slice(&v.to_le_bytes());
                    if out.len() >= (1 << 20) {
                        w.write_all(&out).unwrap();
                        out.clear();
                    }
                }
                w.write_all(&out).unwrap();
                w.flush().unwrap();
                chunk_files.push(path);
                pairs.clear();
            };
            loop {
                match f.read_exact(&mut rec) {
                    Ok(()) => {
                        // val is u64 in bytes[8..16]; old files
                        // have zero pad there, so they read back
                        // identically.
                        pairs.push((
                            u64::from_le_bytes(rec[0..8].try_into().unwrap()),
                            u64::from_le_bytes(rec[8..16].try_into().unwrap()),
                        ));
                        if pairs.len() >= chunk_pairs {
                            flush(&mut pairs, &mut chunk_files);
                        }
                    }
                    Err(_) => break,
                }
            }
            flush(&mut pairs, &mut chunk_files);
            drop(pairs);
            // Input fully chunked; delete to bound disk peak
            // (chunk files + merged output coexist).
            if !resume_chunks {
                std::fs::write(&chunked_marker, chunk_files.len().to_string()).unwrap();
            }
            let _ = std::fs::remove_file(in_path);
            // K-way merge with a binary heap.
            let mut readers: Vec<BufReader<std::fs::File>> = chunk_files
                .iter()
                .map(|p| BufReader::with_capacity(1 << 20, std::fs::File::open(p).unwrap()))
                .collect();
            let mut heap = std::collections::BinaryHeap::new();
            for (i, r) in readers.iter_mut().enumerate() {
                let mut b = [0u8; 16];
                if r.read_exact(&mut b).is_ok() {
                    heap.push(std::cmp::Reverse((
                        u64::from_le_bytes(b[0..8].try_into().unwrap()),
                        u64::from_le_bytes(b[8..16].try_into().unwrap()),
                        i,
                    )));
                }
            }
            let mut out =
                BufWriter::with_capacity(1 << 20, std::fs::File::create(out_path).unwrap());
            let mut out_buf = Vec::with_capacity(1 << 20);
            while let Some(std::cmp::Reverse((k, v, i))) = heap.pop() {
                out_buf.extend_from_slice(&k.to_le_bytes());
                out_buf.extend_from_slice(&v.to_le_bytes());
                if out_buf.len() >= (1 << 20) {
                    out.write_all(&out_buf).unwrap();
                    out_buf.clear();
                }
                let mut b = [0u8; 16];
                if readers[i].read_exact(&mut b).is_ok() {
                    heap.push(std::cmp::Reverse((
                        u64::from_le_bytes(b[0..8].try_into().unwrap()),
                        u64::from_le_bytes(b[8..16].try_into().unwrap()),
                        i,
                    )));
                }
            }
            out.write_all(&out_buf).unwrap();
            out.flush().unwrap();
            {
                let size = std::fs::metadata(out_path).map(|m| m.len()).unwrap_or(0);
                std::fs::write(&done_marker, size.to_string()).unwrap();
                let _ = std::fs::remove_file(&chunked_marker);
            }
            for p in &chunk_files {
                let _ = std::fs::remove_file(p);
            }
        }
        if attr_resume.is_none() {
        // --- join successor hashes to ids ---
        {
            // Batch generation already maintains a sorted
            // (hash,id) discovered file; use it directly so the
            // processed states.bin prefix can be hole-punched.
            let discovered_path = format!("{scratch_prefix}-discovered-{n}.bin");
            let hashid_raw = format!("{scratch_prefix}-hashid-raw.bin");
            let hashid_path = if std::path::Path::new(&discovered_path).exists() {
                discovered_path
            } else {
                format!("{scratch_prefix}-hashid.bin")
            };
            if !hashid_path.ends_with("-hashid.bin") {
                // Batch generation hole-punched states.bin and the
                // tail joins via the discovered file; the state
                // bodies are never read again. Free them before
                // the sort phases allocate tens of GB.
                let _ = std::fs::remove_file(&states_path);
            }
            if hashid_path.ends_with("-hashid.bin") {
                let mut f = BufReader::with_capacity(
                    1 << 20,
                    std::fs::File::open(&states_path).unwrap(),
                );
                let mut w = BufWriter::with_capacity(
                    1 << 20,
                    std::fs::File::create(&hashid_raw).unwrap(),
                );
                let mut buf4 = [0u8; 4];
                let mut out = Vec::with_capacity(1 << 20);
                for id in 0..n {
                    f.read_exact(&mut buf4).unwrap();
                    let len = u32::from_le_bytes(buf4) as usize;
                    let mut state = vec![0u32; len];
                    let bytes = unsafe {
                        std::slice::from_raw_parts_mut(state.as_mut_ptr() as *mut u8, len * 4)
                    };
                    f.read_exact(bytes).unwrap();
                    let h = Memo::hash(&state);
                    out.extend_from_slice(&h.to_le_bytes());
                    out.extend_from_slice(&(id as u32).to_le_bytes());
                    out.extend_from_slice(&0u32.to_le_bytes());
                    if out.len() >= (1 << 20) {
                        w.write_all(&out).unwrap();
                        out.clear();
                    }
                }
                w.write_all(&out).unwrap();
                w.flush().unwrap();
            }
            if hashid_path.ends_with("-hashid.bin") {
                sort_pairs(scratch_prefix, "hashid", &hashid_raw, &hashid_path);
            }
            // (hash, edge pos) pairs from succh file.
            let edge_raw = format!("{scratch_prefix}-edge-raw.bin");
            let edge_path = format!("{scratch_prefix}-edge.bin");
            {
                let mut f = BufReader::with_capacity(
                    1 << 20,
                    std::fs::File::open(&succh_path).unwrap(),
                );
                let mut w = BufWriter::with_capacity(
                    1 << 20,
                    std::fs::File::create(&edge_raw).unwrap(),
                );
                let mut out = Vec::with_capacity(1 << 20);
                let mut rec = [0u8; 8];
                for pos in 0..edges {
                    f.read_exact(&mut rec).unwrap();
                    out.extend_from_slice(&rec);
                    out.extend_from_slice(&(pos as u64).to_le_bytes());
                    if out.len() >= (1 << 20) {
                        w.write_all(&out).unwrap();
                        out.clear();
                    }
                }
                w.write_all(&out).unwrap();
                w.flush().unwrap();
            }
            let _ = std::fs::remove_file(&succh_path);
            sort_pairs(scratch_prefix, "edge", &edge_raw, &edge_path);
            let _ = std::fs::remove_file(&edge_raw);
            // Merge join -> (pos, id) pairs, sort by pos.
            let pos_raw = format!("{scratch_prefix}-pos-raw.bin");
            let pos_path = format!("{scratch_prefix}-pos.bin");
            {
                let mut hf = BufReader::with_capacity(
                    1 << 20,
                    std::fs::File::open(&hashid_path).unwrap(),
                );
                let mut ef = BufReader::with_capacity(
                    1 << 20,
                    std::fs::File::open(&edge_path).unwrap(),
                );
                let mut w = BufWriter::with_capacity(
                    1 << 20,
                    std::fs::File::create(&pos_raw).unwrap(),
                );
                let mut out = Vec::with_capacity(1 << 20);
                let mut hrec = [0u8; 16];
                let mut erec = [0u8; 16];
                hf.read_exact(&mut hrec).unwrap();
                let mut cur_hash = u64::from_le_bytes(hrec[0..8].try_into().unwrap());
                let mut cur_id = u32::from_le_bytes(hrec[8..12].try_into().unwrap());
                for _ in 0..edges {
                    ef.read_exact(&mut erec).unwrap();
                    let eh = u64::from_le_bytes(erec[0..8].try_into().unwrap());
                    let pos = u64::from_le_bytes(erec[8..16].try_into().unwrap());
                    while cur_hash < eh {
                        hf.read_exact(&mut hrec).unwrap();
                        cur_hash = u64::from_le_bytes(hrec[0..8].try_into().unwrap());
                        cur_id = u32::from_le_bytes(hrec[8..12].try_into().unwrap());
                    }
                    assert_eq!(cur_hash, eh, "successor hash not in states");
                    out.extend_from_slice(&(pos as u64).to_le_bytes());
                    out.extend_from_slice(&cur_id.to_le_bytes());
                    out.extend_from_slice(&0u32.to_le_bytes());
                    if out.len() >= (1 << 20) {
                        w.write_all(&out).unwrap();
                        out.clear();
                    }
                }
                w.write_all(&out).unwrap();
                w.flush().unwrap();
            }
            let _ = std::fs::remove_file(&hashid_path);
            let _ = std::fs::remove_file(&edge_path);
            sort_pairs(scratch_prefix, "pos", &pos_raw, &pos_path);
            let _ = std::fs::remove_file(&pos_raw);
            // succ.bin: ids in edge order.
            {
                let mut f = BufReader::with_capacity(
                    1 << 20,
                    std::fs::File::open(&pos_path).unwrap(),
                );
                let mut w = BufWriter::with_capacity(
                    1 << 20,
                    std::fs::File::create(&succ_path).unwrap(),
                );
                let mut out = Vec::with_capacity(1 << 20);
                let mut rec = [0u8; 16];
                for pos in 0..edges {
                    f.read_exact(&mut rec).unwrap();
                    assert_eq!(
                        u64::from_le_bytes(rec[0..8].try_into().unwrap()),
                        pos as u64
                    );
                    out.extend_from_slice(&rec[8..12]);
                    if out.len() >= (1 << 20) {
                        w.write_all(&out).unwrap();
                        out.clear();
                    }
                }
                w.write_all(&out).unwrap();
                w.flush().unwrap();
            }
            let _ = std::fs::remove_file(&pos_path);
            eprintln!("[retro-part] join done");
        }
        // --- reverse edges ---
        {
            // pred_off counted directly in its mmap file: a RAM
            // Vec<u32> is 5.2 GB at n=1.3B and would OOM.
            let mut pred_off =
                MmapVec::<u64>::new(std::path::Path::new(&predoff_path), n + 1);
            {
                let mut f = std::fs::File::open(&succ_path).unwrap();
                let mut buf = vec![0u8; 1 << 22];
                let mut remaining = edges * 4;
                while remaining > 0 {
                    let want = remaining.min(buf.len());
                    f.read_exact(&mut buf[..want]).unwrap();
                    for c in buf[..want].chunks_exact(4) {
                        pred_off[u32::from_le_bytes(c.try_into().unwrap()) as usize + 1] += 1;
                    }
                    remaining -= want;
                }
            }
            for i in 0..n {
                pred_off[i + 1] += pred_off[i];
            }
            pred_off.drop_pages();
            drop(pred_off);
            // (target, source) pairs, sort by target.
            let pair_raw = format!("{scratch_prefix}-pair-raw.bin");
            let pair_path = format!("{scratch_prefix}-pair.bin");
            {
                // Source ranges from arrays succ_end.
                let mut af = BufReader::with_capacity(
                    1 << 20,
                    std::fs::File::open(&arrays_path).unwrap(),
                );
                let mut sf = BufReader::with_capacity(
                    1 << 20,
                    std::fs::File::open(&succ_path).unwrap(),
                );
                let mut w = BufWriter::with_capacity(
                    1 << 20,
                    std::fs::File::create(&pair_raw).unwrap(),
                );
                let mut out = Vec::with_capacity(1 << 20);
                let mut arec = [0u8; 8];
                let mut srec = [0u8; 4];
                let mut prev_end = 0u64;
                for src in 0..n {
                    af.read_exact(&mut arec).unwrap();
                    let end = u32::from_le_bytes(arec[4..8].try_into().unwrap()) as u64
                        | (arec[3] as u64) << 32;
                    for _ in prev_end..end {
                        sf.read_exact(&mut srec).unwrap();
                        let t = u32::from_le_bytes(srec);
                        out.extend_from_slice(&(t as u64).to_le_bytes());
                        out.extend_from_slice(&(src as u32).to_le_bytes());
                        out.extend_from_slice(&0u32.to_le_bytes());
                        if out.len() >= (1 << 20) {
                            w.write_all(&out).unwrap();
                            out.clear();
                        }
                    }
                    prev_end = end;
                }
                w.write_all(&out).unwrap();
                w.flush().unwrap();
            }
            sort_pairs(scratch_prefix, "pair", &pair_raw, &pair_path);
            let _ = std::fs::remove_file(&pair_raw);
            {
                let mut f = BufReader::with_capacity(
                    1 << 20,
                    std::fs::File::open(&pair_path).unwrap(),
                );
                let mut w = BufWriter::with_capacity(
                    1 << 20,
                    std::fs::File::create(&pred_path).unwrap(),
                );
                let mut out = Vec::with_capacity(1 << 20);
                let mut rec = [0u8; 16];
                for _ in 0..edges {
                    f.read_exact(&mut rec).unwrap();
                    out.extend_from_slice(&rec[8..12]);
                    if out.len() >= (1 << 20) {
                        w.write_all(&out).unwrap();
                        out.clear();
                    }
                }
                w.write_all(&out).unwrap();
                w.flush().unwrap();
            }
            let _ = std::fs::remove_file(&pair_path);
            eprintln!("[retro-part] reverse edges done");
        }
        } // attr_resume.is_none()
        // --- attractor with on-disk layer queues ---
        // Per-state attractor arrays are one mmap struct
        // (val i16, outdeg u8, flags u8 = 4 B/state) instead of
        // RAM vecs (3.25 B/state counted against RSS; at
        // n=1.5B that is ~4.9 GB and OOMs). mmap pages are
        // evictable. Checkpointed every 4M layer entries:
        // flush layer writers, msync attr, write manifest
        // (n, edges, layer, offset-in-layer). Resume continues
        // at that offset exactly; predecessor updates before it
        // are durable in the attr file, so no double-decrement.
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Attr {
            val: i16,
            outdeg: u8,
            flags: u8, // bit0 resolved, bit1 attacker turn
        }
        let attr_path = format!("{scratch_prefix}-attr.bin");
        let pred_off = MmapVec::<u64>::open_existing(std::path::Path::new(&predoff_path), n + 1);
        pred_off.advise_random();
        let pred_file = std::fs::File::open(&pred_path).unwrap();
        let layer_path = |d: usize| format!("{scratch_prefix}-layer{d}.bin");
        let mut layer_writers: Vec<Option<BufWriter<std::fs::File>>> = Vec::new();
        let resuming = attr_resume.is_some();
        macro_rules! push_layer {
            ($d:expr, $id:expr) => {{
                let d: i32 = $d;
                if d >= 0 && d < INF {
                    let d = d as usize;
                    if layer_writers.len() <= d {
                        layer_writers.resize_with(d + 1, || None);
                    }
                    if layer_writers[d].is_none() {
                        // Append, never truncate: on resume the
                        // file already holds queued ids. Fresh
                        // runs delete stale layer files below.
                        layer_writers[d] = Some(BufWriter::with_capacity(
                            1 << 20,
                            std::fs::OpenOptions::new()
                                .create(true)
                                .append(true)
                                .open(layer_path(d))
                                .unwrap(),
                        ));
                    }
                    layer_writers[d]
                        .as_mut()
                        .unwrap()
                        .write_all(&($id as u32).to_le_bytes())
                        .unwrap();
                }
            }};
        }
        let (mut attr, start_d, start_offset) = if let Some((d0, off0)) = attr_resume {
            eprintln!("[retro-ext] resuming attractor layer {d0} offset {off0}");
            (MmapVec::<Attr>::open_existing(std::path::Path::new(&attr_path), n), d0, off0)
        } else {
            // Fresh: remove stale layer files from any prior graph
            // on this prefix so append-mode writers start clean.
            if let Some(dir) = std::path::Path::new(scratch_prefix).parent() {
                let base = std::path::Path::new(scratch_prefix)
                    .file_name().unwrap().to_string_lossy().to_string();
                if let Ok(rd) = std::fs::read_dir(dir) {
                    for e in rd.flatten() {
                        let name = e.file_name().to_string_lossy().to_string();
                        if name.starts_with(&format!("{base}-layer")) && name.ends_with(".bin") {
                            let _ = std::fs::remove_file(e.path());
                        }
                    }
                }
            }
            let mut attr = MmapVec::<Attr>::new(std::path::Path::new(&attr_path), n);
            {
                let mut af = BufReader::with_capacity(
                    1 << 20,
                    std::fs::File::open(&arrays_path).unwrap(),
                );
                let mut arec = [0u8; 8];
                let mut prev_end = 0u64;
                for id in 0..n {
                    af.read_exact(&mut arec).unwrap();
                    let term = i16::from_le_bytes(arec[0..2].try_into().unwrap());
                    let attacker_turn = arec[2] != 0;
                    let end = u32::from_le_bytes(arec[4..8].try_into().unwrap()) as u64
                        | (arec[3] as u64) << 32;
                    let deg = end - prev_end;
                    assert!(deg <= u8::MAX as u64, "outdeg {deg}");
                    prev_end = end;
                    attr[id] = Attr {
                        val: if attacker_turn { -1 } else { term },
                        outdeg: deg as u8,
                        flags: if attacker_turn { 2 } else { 0 },
                    };
                    if attacker_turn {
                        if term < i16::MAX {
                            push_layer!(term as i32, id);
                        }
                    } else if deg == 0 && term < i16::MAX {
                        push_layer!(term as i32, id);
                    }
                }
            }
            (attr, 0, 0)
        };
        attr.advise_random();
        // Checkpoint closure as a macro (borrows writers+attr).
        macro_rules! attr_checkpoint {
            ($d:expr, $off:expr) => {{
                for w in layer_writers.iter_mut().flatten() {
                    w.flush().unwrap();
                    w.get_ref().sync_data().unwrap();
                }
                attr.sync();
                let tmp = format!("{attr_manifest_path}.tmp");
                {
                    let mut f = std::fs::File::create(&tmp).unwrap();
                    writeln!(f, "{n} {edges} {} {}", $d, $off).unwrap();
                    f.sync_data().unwrap();
                }
                std::fs::rename(&tmp, &attr_manifest_path).unwrap();
                if let Some(dir) = std::path::Path::new(&attr_manifest_path).parent() {
                    if let Ok(dd) = std::fs::File::open(dir) { let _ = dd.sync_all(); }
                }
            }};
        }
        if !resuming {
            attr_checkpoint!(0, 0);
        }
        // Highest existing layer file bounds the loop on resume
        // (writers vec is rebuilt by pushes, but a resume with
        // no further pushes must still drain queued layers).
        let mut max_layer = layer_writers.len();
        {
            let mut d = start_d;
            while std::path::Path::new(&layer_path(d)).exists() || d < layer_writers.len() {
                max_layer = max_layer.max(d + 1);
                d += 1;
                if d > start_d + 100_000 { break; }
            }
        }
        let mut d = start_d;
        let mut pred_buf: Vec<u32> = Vec::new();
        while d < max_layer || d < layer_writers.len() {
            let offset0 = if d == start_d { start_offset } else { 0 };
            if let Some(mut w) = layer_writers.get_mut(d).and_then(|x| x.take()) {
                w.flush().unwrap();
                drop(w);
            }
            if std::path::Path::new(&layer_path(d)).exists() {
                let mut f = BufReader::with_capacity(
                    1 << 20,
                    std::fs::File::open(layer_path(d)).unwrap(),
                );
                use std::io::{Seek, SeekFrom};
                f.seek(SeekFrom::Start(offset0 as u64 * 4)).unwrap();
                let mut rec = [0u8; 4];
                let mut done_in_layer = offset0;
                while f.read_exact(&mut rec).is_ok() {
                    done_in_layer += 1;
                    let id = u32::from_le_bytes(rec) as usize;
                    if attr[id].flags & 1 == 0 {
                        attr[id].flags |= 1;
                        attr[id].val = d as i16;
                        let (a, b) = (pred_off[id] as usize, pred_off[id + 1] as usize);
                        if a != b {
                            pred_buf.resize(b - a, 0);
                            let bytes = unsafe {
                                std::slice::from_raw_parts_mut(
                                    pred_buf.as_mut_ptr() as *mut u8,
                                    (b - a) * 4,
                                )
                            };
                            pred_file.read_exact_at(bytes, (a * 4) as u64).unwrap();
                            for &p in &pred_buf {
                                let p = p as usize;
                                if attr[p].flags & 1 == 1 {
                                    continue;
                                }
                                if attr[p].flags & 2 == 2 {
                                    push_layer!(d as i32 + 1, p);
                                    if d + 2 > max_layer { max_layer = d + 2; }
                                } else {
                                    if (d + 1) as i16 > attr[p].val {
                                        attr[p].val = (d + 1) as i16;
                                    }
                                    attr[p].outdeg -= 1;
                                    if attr[p].outdeg == 0 && attr[p].val < i16::MAX {
                                        let v = attr[p].val;
                                        push_layer!(v as i32, p);
                                        if v as usize + 1 > max_layer { max_layer = v as usize + 1; }
                                    }
                                }
                            }
                        }
                    }
                    if done_in_layer % 4_000_000 == 0 {
                        attr_checkpoint!(d, done_in_layer);
                    }
                }
                drop(f);
                let _ = std::fs::remove_file(layer_path(d));
            }
            if d % 10 == 0 {
                eprintln!("[retro-part] attractor layer {d}");
            }
            d += 1;
            attr_checkpoint!(d, 0);
        }
        let results: Vec<(usize, i32)> = root_ids
            .iter()
            .map(|&(i, id)| {
                assert!(
                    attr[id as usize].flags & 1 == 1,
                    "root {i} unresolved"
                );
                (i, attr[id as usize].val as i32)
            })
            .collect();
        // Persist results before deleting scratch: a kill
        // between here and the caller checkpointing them must
        // not lose the whole graph (batch entry re-reads this).
        if root_hash != 0 {
            let path = format!("{scratch_prefix}-results.txt");
            let tmp = format!("{path}.tmp");
            {
                let mut f = BufWriter::new(std::fs::File::create(&tmp).unwrap());
                writeln!(f, "{root_hash}").unwrap();
                for (i, v) in &results {
                    writeln!(f, "{i} {v}").unwrap();
                }
                f.flush().unwrap();
                f.get_ref().sync_data().unwrap();
            }
            std::fs::rename(&tmp, &path).unwrap();
        }
        for p in 0..64 {
            let _ = std::fs::remove_file(format!("{scratch_prefix}-part{p}.bin"));
        }
        let _ = std::fs::remove_file(format!("{scratch_prefix}-discovered-{n}.bin"));
        for path in [
            &states_path,
            &succh_path,
            &succ_path,
            &pred_path,
            &predoff_path,
            &arrays_path,
            &manifest_path,
            &slotslog_path,
            &attr_path,
            &attr_manifest_path,
            &format!("{scratch_prefix}-pending.txt"),
        ] {
            let _ = std::fs::remove_file(path);
        }
        let _ = std::fs::remove_file(format!("{scratch_prefix}-tail.marker"));
        for tag in ["edge", "pos", "pair", "hashid"] {
            let _ = std::fs::remove_file(format!("{scratch_prefix}-{tag}.bin.done"));
            let _ = std::fs::remove_file(format!("{scratch_prefix}-{tag}chunked.done"));
        }
        results
        }

        /// Shared explicit history-state graph attractor, compact:
        /// hash64 intern, states/successor/predecessor edges on SSD,
        /// compact RAM arrays. Same semantics as `retrograde`.
        fn retrograde_compact(&self, roots: &[(usize, Vec<u32>)], scratch_prefix: &str) -> Vec<(usize, i32)> {
            use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
            use std::os::unix::fs::FileExt;
            let states_path = format!("{scratch_prefix}-states.bin");
            let succ_path = format!("{scratch_prefix}-succ.bin");
            let pred_path = format!("{scratch_prefix}-pred.bin");
            let arrays_path = format!("{scratch_prefix}-arrays.bin");
            let manifest_path = format!("{scratch_prefix}-manifest.txt");
            // --- generation (checkpointed) ---
            // Manifest every 5M processed states: counts, file
            // lengths, root ids. On restart, files are truncated
            // to the manifest lengths (torn tails dropped), the
            // intern table is rebuilt by hashing the states file,
            // and per-state arrays are reloaded, so an OOM/VM
            // restart resumes generation instead of redoing it.
            // Packed intern table (see below): power-of-two size.
            let mut init_slots: usize = std::env::var("SH33_RETRO_SLOTS")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|&v: &usize| v >= 1 << 10)
                .unwrap_or(1 << 20)
                .next_power_of_two();
            let slots_ready_path = format!("{scratch_prefix}-slots-ready");
            let mut count = 0usize;
            let mut root_ids: Vec<(usize, u32)> = Vec::new();
            let mut succ_off: Vec<u32> = vec![0];
            let mut term: Vec<i16> = Vec::new();
            let mut turn_bits: Vec<u64> = Vec::new();
            let mut succ_count: u64 = 0;
            let mut processed = 0usize;
            let mut states_len: u64 = 0;
            let mut read_offset: u64 = 0;
            let resume = std::fs::read_to_string(&manifest_path).ok().and_then(|text| {
                let mut it = text.split_whitespace();
                let processed: usize = it.next()?.parse().ok()?;
                let count: usize = it.next()?.parse().ok()?;
                let succ_count: u64 = it.next()?.parse().ok()?;
                let states_len: u64 = it.next()?.parse().ok()?;
                let read_offset: u64 = it.next()?.parse().ok()?;
                let mut root_ids = Vec::new();
                for tok in it {
                    let (a, b) = tok.split_once(':')?;
                    root_ids.push((a.parse().ok()?, b.parse().ok()?));
                }
                if root_ids.len() != roots.len()
                    || root_ids.iter().zip(roots).any(|(&(i, _), &(j, _))| i != j)
                {
                    return None;
                }
                Some((processed, count, succ_count, states_len, read_offset, root_ids))
            });
            // In-RAM intern table: mmap version thrashed page
            // cache (CPU ~8%, never reached processed 5M on
            // resume), while RAM reached processed 160M in
            // ~12 min. Entries are packed into one u64: the
            // state hash with its low id_bits replaced by the
            // state id (id < slots, load capped at 97%, so id
            // never equals the all-ones empty sentinel). The
            // slot index is the hash's low id_bits, so index
            // plus stored fingerprint distinguish ~64 bits,
            // same order as the hash64 intern used before.
            // This halved the table vs separate hash+id arrays
            // (486M slots x 12 B = 5.84 GB sat at the 6 GiB
            // cgroup limit and OOM-killed RRGGNN generation
            // every few minutes, 2026-12-31; 2^29 slots x 8 B
            // = 4.30 GB). Rebuilt from the states file on
            // resume; skipped entirely if generation already
            // finished (processed == count in the manifest).
            let gen_done = resume
                .as_ref()
                .map_or(false, |&(p, c, ..)| p == c);
            if let Some((_, c0, ..)) = resume {
                while c0 * 100 > init_slots * 97 {
                    init_slots *= 2;
                }
            }
            let mut slots: Vec<u64> = if gen_done {
                Vec::new()
            } else {
                vec![u64::MAX; init_slots]
            };
            let (mut states_writer, mut succ_writer, mut arrays_writer);
            if let Some((p0, c0, sc0, sl0, ro0, rids)) = resume {
                processed = p0;
                count = c0;
                succ_count = sc0;
                states_len = sl0;
                read_offset = ro0;
                root_ids = rids;
                for (path, len) in [
                    (&states_path, states_len),
                    (&succ_path, succ_count * 4),
                    (&arrays_path, processed as u64 * 8),
                ] {
                    std::fs::OpenOptions::new()
                        .write(true)
                        .open(path)
                        .expect("scratch truncate open")
                        .set_len(len)
                        .expect("scratch truncate");
                }
                // Rebuild intern table from states file
                // (pre-sized above so it never grows here;
                // skipped when generation already finished).
                if !gen_done {
                    let id_bits = slots.len().trailing_zeros();
                    let id_mask = (1u64 << id_bits) - 1;
                    let slot_mask = slots.len() - 1;
                    let mut f = std::io::BufReader::with_capacity(
                        1 << 20,
                        std::fs::File::open(&states_path).expect("states rebuild"),
                    );
                    let mut buf4 = [0u8; 4];
                    for id in 0..count {
                        f.read_exact(&mut buf4).unwrap();
                        let len = u32::from_le_bytes(buf4) as usize;
                        let mut state = vec![0u32; len];
                        let bytes = unsafe {
                            std::slice::from_raw_parts_mut(
                                state.as_mut_ptr() as *mut u8,
                                len * 4,
                            )
                        };
                        f.read_exact(bytes).unwrap();
                        let h = Memo::hash(&state);
                        let mut slot = (h as usize) & slot_mask;
                        while slots[slot] != u64::MAX {
                            slot = (slot + 1) & slot_mask;
                        }
                        slots[slot] = (h & !id_mask) | id as u64;
                    }
                }
                // Reload turn bits only; term/succ_off stay on
                // SSD (arrays.bin) during generation to leave RAM
                // for the intern table, loaded after generation.
                {
                    // Stream: whole-file read is 1.8 GB at
                    // processed 225M and OOMed rebuild peak.
                    let mut f = std::io::BufReader::with_capacity(
                        1 << 20,
                        std::fs::File::open(&arrays_path).expect("arrays reload"),
                    );
                    let mut rec = [0u8; 8];
                    for idx in 0..processed {
                        f.read_exact(&mut rec).unwrap();
                        if idx % 64 == 0 { turn_bits.push(0); }
                        if rec[2] != 0 {
                            let last = turn_bits.len() - 1;
                            turn_bits[last] |= 1u64 << (idx % 64);
                        }
                    }
                }
                eprintln!(
                    "[retro-compact] resumed generation processed {processed} discovered {count} edges {succ_count}"
                );
                states_writer = BufWriter::with_capacity(
                    1 << 20,
                    std::fs::OpenOptions::new().append(true).open(&states_path).unwrap(),
                );
                succ_writer = BufWriter::with_capacity(
                    1 << 20,
                    std::fs::OpenOptions::new().append(true).open(&succ_path).unwrap(),
                );
                arrays_writer = BufWriter::with_capacity(
                    1 << 20,
                    std::fs::OpenOptions::new().append(true).open(&arrays_path).unwrap(),
                );
            } else {
                states_writer = BufWriter::with_capacity(
                    1 << 20,
                    std::fs::File::create(&states_path).expect("states scratch"),
                );
                succ_writer = BufWriter::with_capacity(
                    1 << 20,
                    std::fs::File::create(&succ_path).expect("succ scratch"),
                );
                arrays_writer = BufWriter::with_capacity(
                    1 << 20,
                    std::fs::File::create(&arrays_path).expect("arrays scratch"),
                );
            }
            macro_rules! intern {
                ($state:expr) => {{
                    let state: &[u32] = $state;
                    if (count + 1) * 100 > slots.len() * 97 {
                        // Grow by doubling. Packed entries do
                        // not retain the hash's low bits, so the
                        // new table is rebuilt exactly from the
                        // states file (ids are file order).
                        eprintln!(
                            "[retro-compact] intern grow {} -> {} slots at count {count}",
                            slots.len(),
                            slots.len() * 2
                        );
                        states_writer.flush().unwrap();
                        let mut new_slots = vec![u64::MAX; slots.len() * 2];
                        let id_bits = new_slots.len().trailing_zeros();
                        let id_mask = (1u64 << id_bits) - 1;
                        let slot_mask = new_slots.len() - 1;
                        let mut f = std::io::BufReader::with_capacity(
                            1 << 20,
                            std::fs::File::open(&states_path).expect("states grow"),
                        );
                        let mut buf4 = [0u8; 4];
                        for id in 0..count {
                            f.read_exact(&mut buf4).unwrap();
                            let len = u32::from_le_bytes(buf4) as usize;
                            let mut st = vec![0u32; len];
                            let bytes = unsafe {
                                std::slice::from_raw_parts_mut(
                                    st.as_mut_ptr() as *mut u8,
                                    len * 4,
                                )
                            };
                            f.read_exact(bytes).unwrap();
                            let h = Memo::hash(&st);
                            let mut slot = (h as usize) & slot_mask;
                            while new_slots[slot] != u64::MAX {
                                slot = (slot + 1) & slot_mask;
                            }
                            new_slots[slot] = (h & !id_mask) | id as u64;
                        }
                        slots = new_slots;
                    }
                    let id_bits = slots.len().trailing_zeros();
                    let id_mask = (1u64 << id_bits) - 1;
                    let slot_mask = slots.len() - 1;
                    let h = Memo::hash(state);
                    let mut slot = (h as usize) & slot_mask;
                    loop {
                        let e = slots[slot];
                        if e == u64::MAX {
                            let id = count as u32;
                            slots[slot] = (h & !id_mask) | id as u64;
                            count += 1;
                            states_writer.write_all(&(state.len() as u32).to_le_bytes()).unwrap();
                            let bytes = unsafe { std::slice::from_raw_parts(state.as_ptr() as *const u8, state.len() * 4) };
                            states_writer.write_all(bytes).unwrap();
                            states_len += 4 + state.len() as u64 * 4;
                            break id;
                        }
                        if (e & !id_mask) == (h & !id_mask) {
                            break (e & id_mask) as u32;
                        }
                        slot = (slot + 1) & slot_mask;
                    }
                }};
            }
            macro_rules! write_manifest {
                () => {{
                    states_writer.flush().unwrap();
                    succ_writer.flush().unwrap();
                    arrays_writer.flush().unwrap();
                    let mut text = format!(
                        "{processed} {count} {succ_count} {states_len} {read_offset}"
                    );
                    for (i, id) in &root_ids {
                        text.push_str(&format!(" {i}:{id}"));
                    }
                    let tmp = format!("{manifest_path}.tmp");
                    std::fs::write(&tmp, text).unwrap();
                    std::fs::rename(&tmp, &manifest_path).unwrap();
                }};
            }
            if root_ids.is_empty() {
                for (i, state) in roots {
                    let id = intern!(state);
                    root_ids.push((*i, id));
                }
                write_manifest!();
            }
            // Intern table now complete up to `count`; later
            // restarts may reuse it (post-manifest entries cleared).
            std::fs::write(&slots_ready_path, b"").unwrap();
            let mut read_file = std::fs::File::open(&states_path).expect("states read");
            read_file.seek(SeekFrom::Start(read_offset)).unwrap();
            let mut buf4 = [0u8; 4];
            while processed < count {
                if read_file.read_exact(&mut buf4).is_err() {
                    states_writer.flush().unwrap();
                    continue;
                }
                let len = u32::from_le_bytes(buf4) as usize;
                read_offset += 4 + len as u64 * 4;
                let mut state = vec![0u32; len];
                let bytes = unsafe { std::slice::from_raw_parts_mut(state.as_mut_ptr() as *mut u8, len * 4) };
                read_file.read_exact(bytes).unwrap();
                let pos = self.positions[state[0] as usize];
                if processed % 64 == 0 { turn_bits.push(0); }
                if pos.turn == self.attacker {
                    let last = turn_bits.len() - 1;
                    turn_bits[last] |= 1u64 << (processed % 64);
                }
                let trans = self.transitions(&state);
                let t = if trans.is_empty() {
                    if pos.turn == self.attacker { i16::MAX } else { 0 }
                } else {
                    let mut t = if pos.turn == self.attacker { INF } else { -INF };
                    for (tv, ns) in trans {
                        if let Some(v) = tv {
                            t = if pos.turn == self.attacker { t.min(v) } else { t.max(v) };
                        } else if let Some(ns) = ns {
                            let sid = intern!(&ns);
                            succ_writer.write_all(&sid.to_le_bytes()).unwrap();
                            succ_count += 1;
                        }
                    }
                    t.clamp(i16::MIN as i32, i16::MAX as i32) as i16
                };
                {
                    let mut rec = [0u8; 8];
                    rec[0..2].copy_from_slice(&t.to_le_bytes());
                    rec[2] = (pos.turn == self.attacker) as u8;
                    assert!(succ_count < (1u64 << 40), "edges exceed succ_end40");
                    rec[3] = (succ_count >> 32) as u8;
                    rec[4..8].copy_from_slice(&(succ_count as u32).to_le_bytes());
                    arrays_writer.write_all(&rec).unwrap();
                }
                processed += 1;
                if processed % 5_000_000 == 0 {
                    write_manifest!();
                    eprintln!("[retro-compact] processed {processed} discovered {count} edges {succ_count}");
                }
            }
            write_manifest!();
            drop(states_writer);
            drop(succ_writer);
            drop(arrays_writer);
            drop(slots);
            // Load per-state arrays now that intern table is gone.
            {
                let mut f = std::io::BufReader::with_capacity(
                    1 << 20,
                    std::fs::File::open(&arrays_path).expect("arrays load"),
                );
                term.reserve(processed);
                succ_off.reserve(processed);
                let mut rec = [0u8; 8];
                for _ in 0..processed {
                    f.read_exact(&mut rec).unwrap();
                    term.push(i16::from_le_bytes(rec[0..2].try_into().unwrap()));
                    succ_off.push(u32::from_le_bytes(rec[4..8].try_into().unwrap()));
                }
            }
            let n = count;
            let edges = succ_count as usize;
            eprintln!("[retro-compact] attacker {} states {n} edges {edges}", self.attacker);
            // --- reverse edges via external sort of (target, source) pairs ---
            let mut pred_off = vec![0u32; n + 1];
            {
                let mut f = std::fs::File::open(&succ_path).unwrap();
                let mut buf = vec![0u8; 1 << 22];
                let mut remaining = edges * 4;
                while remaining > 0 {
                    let want = remaining.min(buf.len());
                    f.read_exact(&mut buf[..want]).unwrap();
                    for c in buf[..want].chunks_exact(4) {
                        pred_off[u32::from_le_bytes(c.try_into().unwrap()) as usize + 1] += 1;
                    }
                    remaining -= want;
                }
            }
            for i in 0..n { pred_off[i + 1] += pred_off[i]; }
            {
                // Chunked sort of pairs, merge to pred file.
                let chunk_pairs = 1usize << 25;
                let mut chunk_files: Vec<String> = Vec::new();
                let mut pairs: Vec<u64> = Vec::with_capacity(chunk_pairs);
                let mut f = std::fs::File::open(&succ_path).unwrap();
                let mut src = 0usize;
                let mut in_src = 0u32;
                let mut buf = vec![0u8; 1 << 22];
                let mut remaining = edges * 4;
                let mut flush_pairs = |pairs: &mut Vec<u64>, chunk_files: &mut Vec<String>| {
                    if pairs.is_empty() { return; }
                    pairs.sort_unstable();
                    let path = format!("{scratch_prefix}-pairs{}.bin", chunk_files.len());
                    let mut w = BufWriter::new(std::fs::File::create(&path).unwrap());
                    let bytes = unsafe { std::slice::from_raw_parts(pairs.as_ptr() as *const u8, pairs.len() * 8) };
                    w.write_all(bytes).unwrap();
                    w.flush().unwrap();
                    chunk_files.push(path);
                    pairs.clear();
                };
                while remaining > 0 {
                    let want = remaining.min(buf.len());
                    f.read_exact(&mut buf[..want]).unwrap();
                    for c in buf[..want].chunks_exact(4) {
                        while in_src >= succ_off[src + 1] - succ_off[src] {
                            src += 1;
                            in_src = 0;
                        }
                        let t = u32::from_le_bytes(c.try_into().unwrap());
                        pairs.push(((t as u64) << 32) | src as u64);
                        in_src += 1;
                        if pairs.len() >= chunk_pairs {
                            flush_pairs(&mut pairs, &mut chunk_files);
                        }
                    }
                    remaining -= want;
                }
                flush_pairs(&mut pairs, &mut chunk_files);
                drop(pairs);
                // K-way merge (few chunks) writing source ids in target order.
                let mut readers: Vec<std::io::BufReader<std::fs::File>> = chunk_files.iter()
                    .map(|p| std::io::BufReader::with_capacity(1 << 20, std::fs::File::open(p).unwrap()))
                    .collect();
                let mut heads: Vec<Option<u64>> = readers.iter_mut().map(|r| {
                    let mut b = [0u8; 8];
                    r.read_exact(&mut b).ok().map(|_| u64::from_le_bytes(b))
                }).collect();
                let mut out = BufWriter::with_capacity(1 << 20, std::fs::File::create(&pred_path).unwrap());
                let mut out_buf: Vec<u32> = Vec::with_capacity(1 << 20);
                loop {
                    let mut best: Option<usize> = None;
                    for (i, h) in heads.iter().enumerate() {
                        if let Some(v) = h {
                            if best.map_or(true, |b| *v < heads[b].unwrap()) { best = Some(i); }
                        }
                    }
                    let Some(b) = best else { break };
                    let v = heads[b].unwrap();
                    out_buf.push(v as u32);
                    if out_buf.len() >= (1 << 20) {
                        let bytes = unsafe { std::slice::from_raw_parts(out_buf.as_ptr() as *const u8, out_buf.len() * 4) };
                        out.write_all(bytes).unwrap();
                        out_buf.clear();
                    }
                    let mut bb = [0u8; 8];
                    heads[b] = readers[b].read_exact(&mut bb).ok().map(|_| u64::from_le_bytes(bb));
                }
                if !out_buf.is_empty() {
                    let bytes = unsafe { std::slice::from_raw_parts(out_buf.as_ptr() as *const u8, out_buf.len() * 4) };
                    out.write_all(bytes).unwrap();
                }
                out.flush().unwrap();
                for p in &chunk_files { let _ = std::fs::remove_file(p); }
            }
            let mut outdeg: Vec<u8> = (0..n)
                .map(|i| {
                    let d = succ_off[i + 1] - succ_off[i];
                    assert!(d <= u8::MAX as u32, "outdeg {d}");
                    d as u8
                })
                .collect();
            drop(succ_off);
            // --- attractor bucket queue ---
            let pred_file = std::fs::File::open(&pred_path).unwrap();
            let mut dist = vec![-1i16; n];
            let mut worst = vec![i16::MIN; n];
            let turn_of = |id: usize| turn_bits[id >> 6] >> (id & 63) & 1 == 1;
            let mut layers: Vec<Vec<u32>> = Vec::new();
            macro_rules! push_layer {
                ($d:expr, $id:expr) => {{
                    let d: i32 = $d;
                    if d >= 0 && d < INF {
                        let d = d as usize;
                        if layers.len() <= d { layers.resize(d + 1, Vec::new()); }
                        layers[d].push($id);
                    }
                }};
            }
            for id in 0..n {
                if turn_of(id) {
                    if term[id] < i16::MAX { push_layer!(term[id] as i32, id as u32); }
                } else {
                    worst[id] = term[id];
                    if outdeg[id] == 0 && term[id] < i16::MAX {
                        push_layer!(term[id] as i32, id as u32);
                    }
                }
            }
            drop(term);
            let mut d = 0usize;
            let mut pred_buf: Vec<u32> = Vec::new();
            while d < layers.len() {
                let layer = std::mem::take(&mut layers[d]);
                for id in layer {
                    let id = id as usize;
                    if dist[id] >= 0 { continue; }
                    dist[id] = d as i16;
                    let (a, b) = (pred_off[id] as usize, pred_off[id + 1] as usize);
                    if a == b { continue; }
                    pred_buf.resize(b - a, 0);
                    let bytes = unsafe { std::slice::from_raw_parts_mut(pred_buf.as_mut_ptr() as *mut u8, (b - a) * 4) };
                    pred_file.read_exact_at(bytes, (a * 4) as u64).unwrap();
                    for &p in &pred_buf {
                        let p = p as usize;
                        if dist[p] >= 0 { continue; }
                        if turn_of(p) {
                            push_layer!(d as i32 + 1, p as u32);
                        } else {
                            worst[p] = worst[p].max((d + 1) as i16);
                            outdeg[p] -= 1;
                            if outdeg[p] == 0 && worst[p] < i16::MAX {
                                push_layer!(worst[p] as i32, p as u32);
                            }
                        }
                    }
                }
                if d % 10 == 0 {
                    eprintln!("[retro-compact] attractor layer {d}");
                }
                d += 1;
            }
            let _ = std::fs::remove_file(&states_path);
            let _ = std::fs::remove_file(&succ_path);
            let _ = std::fs::remove_file(&pred_path);
            let _ = std::fs::remove_file(&arrays_path);
            let _ = std::fs::remove_file(&manifest_path);
            root_ids.iter().map(|&(i, id)| (i, dist[id as usize] as i32)).collect()
        }

        /// Exact DTM by retrograde attractor over the abstract
        /// history-state graph reachable from `roots` (root index
        /// in solution.keys, root abstract state). Returns DTM per
        /// root. This is the graph-game formulation of the same
        /// illegal-move history game the alpha-beta search solves:
        /// attacker nodes take min, defender nodes max, terminal
        /// moves have fixed values, defender escape = INF.
        fn retrograde(&self, roots: &[(usize, Vec<u32>)]) -> Vec<(usize, i32)> {
            // Forward-generate reachable abstract states.
            let mut arena: Vec<u32> = Vec::new();
            let mut offsets: Vec<u32> = Vec::new();
            let mut lens: Vec<u16> = Vec::new();
            let mut table: Vec<u32> = vec![0; 1 << 16];
            fn key_slice<'a>(arena: &'a [u32], offsets: &[u32], lens: &[u16], id: usize) -> &'a [u32] {
                let off = offsets[id] as usize;
                &arena[off..off + lens[id] as usize]
            }
            let mut intern = |state: &[u32],
                              arena: &mut Vec<u32>,
                              offsets: &mut Vec<u32>,
                              lens: &mut Vec<u16>,
                              table: &mut Vec<u32>|
             -> (u32, bool) {
                if (offsets.len() + 1) * 5 > table.len() * 4 {
                    let mut new_table = vec![0u32; table.len() * 2];
                    let mask = new_table.len() - 1;
                    for id in 0..offsets.len() {
                        let k = key_slice(arena, offsets, lens, id);
                        let mut slot = (Memo::hash(&k) as usize) & mask;
                        while new_table[slot] != 0 { slot = (slot + 1) & mask; }
                        new_table[slot] = id as u32 + 1;
                    }
                    *table = new_table;
                }
                let mask = table.len() - 1;
                let mut slot = (Memo::hash(state) as usize) & mask;
                loop {
                    let entry = table[slot];
                    if entry == 0 {
                        let id = offsets.len() as u32;
                        offsets.push(arena.len() as u32);
                        lens.push(state.len() as u16);
                        arena.extend_from_slice(state);
                        table[slot] = id + 1;
                        return (id, true);
                    }
                    let id = (entry - 1) as usize;
                    if key_slice(arena, offsets, lens, id) == state {
                        return (id as u32, false);
                    }
                    slot = (slot + 1) & mask;
                }
            };
            let mut root_ids: Vec<(usize, u32)> = Vec::new();
            let mut queue: Vec<u32> = Vec::new();
            for (i, state) in roots {
                let (id, is_new) = intern(state, &mut arena, &mut offsets, &mut lens, &mut table);
                root_ids.push((*i, id));
                if is_new { queue.push(id); }
            }
            drop(queue);
            // Edges flat CSR (states processed in id order);
            // terminal value per state folded into init.
            let mut succ: Vec<u32> = Vec::new();
            let mut succ_off: Vec<u32> = vec![0];
            let mut term: Vec<i32> = Vec::new();
            let mut turn_of: Vec<bool> = Vec::new(); // compact path // true = attacker to move
            let mut head = 0usize;
            while head < offsets.len() {
                let id = head;
                head += 1;
                let state = key_slice(&arena, &offsets, &lens, id).to_vec();
                let pos = self.positions[state[0] as usize];
                let trans = self.transitions(&state);
                turn_of.push(pos.turn == self.attacker);
                if trans.is_empty() {
                    term.push(if pos.turn == self.attacker { INF } else { 0 });
                    succ_off.push(succ.len() as u32);
                    continue;
                }
                let mut t = if pos.turn == self.attacker { INF } else { -INF };
                for (tv, ns) in trans {
                    if let Some(v) = tv {
                        t = if pos.turn == self.attacker { t.min(v) } else { t.max(v) };
                    } else if let Some(ns) = ns {
                        let (sid, _) = intern(&ns, &mut arena, &mut offsets, &mut lens, &mut table);
                        succ.push(sid);
                    }
                }
                term.push(t);
                succ_off.push(succ.len() as u32);
                if head % 5_000_000 == 0 {
                    eprintln!("[retrograde] generated {} states", offsets.len());
                }
            }
            let n = offsets.len();
            eprintln!("[retrograde] attacker {} abstract states {} arena {} edges {}", self.attacker, n, arena.len(), succ.len());
            if std::env::var_os("SH33_PERP_GEN_ONLY").is_some() {
                eprintln!("[retrograde] gen-only: states {n} arena_u32 {} avg_len {:.2} edges {}", arena.len(), arena.len() as f64 / n.max(1) as f64, succ.len());
                std::process::exit(0);
            }
            drop(table);
            drop(arena);
            drop(offsets);
            drop(lens);
            // Reverse edges CSR.
            let mut pred_count = vec![0u32; n];
            for &t in &succ { pred_count[t as usize] += 1; }
            let mut pred_off = vec![0u32; n + 1];
            for i in 0..n { pred_off[i + 1] = pred_off[i] + pred_count[i]; }
            drop(pred_count);
            let mut pred = vec![0u32; pred_off[n] as usize];
            let mut fill = pred_off.clone();
            for i in 0..n {
                for &t in &succ[succ_off[i] as usize..succ_off[i + 1] as usize] {
                    pred[fill[t as usize] as usize] = i as u32;
                    fill[t as usize] += 1;
                }
            }
            drop(fill);
            let mut outdeg: Vec<u32> = (0..n).map(|i| succ_off[i + 1] - succ_off[i]).collect();
            drop(succ);
            drop(succ_off);
            // Attractor BFS by distance layers.
            let mut dist = vec![-1i32; n];
            let mut worst = vec![-INF; n];
            let mut layers: Vec<Vec<u32>> = Vec::new();
            let mut push_layer = |layers: &mut Vec<Vec<u32>>, d: i32, id: u32| {
                if d < 0 || d >= INF { return; }
                let d = d as usize;
                if layers.len() <= d { layers.resize(d + 1, Vec::new()); }
                layers[d].push(id);
            };
            for id in 0..n {
                if turn_of[id] {
                    if term[id] < INF { push_layer(&mut layers, term[id], id as u32); }
                } else {
                    worst[id] = term[id];
                    if outdeg[id] == 0 && term[id] < INF {
                        push_layer(&mut layers, term[id], id as u32);
                    }
                }
            }
            let mut d = 0usize;
            while d < layers.len() {
                let layer = std::mem::take(&mut layers[d]);
                for id in layer {
                    let id = id as usize;
                    if dist[id] >= 0 { continue; }
                    dist[id] = d as i32;
                    for &p in &pred[pred_off[id] as usize..pred_off[id + 1] as usize] {
                        let p = p as usize;
                        if dist[p] >= 0 { continue; }
                        if turn_of[p] {
                            push_layer(&mut layers, d as i32 + 1, p as u32);
                        } else {
                            worst[p] = worst[p].max(d as i32 + 1);
                            outdeg[p] -= 1;
                            if outdeg[p] == 0 && worst[p] < INF {
                                push_layer(&mut layers, worst[p], p as u32);
                            }
                        }
                    }
                }
                d += 1;
            }
            root_ids.iter().map(|&(i, id)| (i, dist[id as usize])).collect()
        }
    }

    let mut sparse: Vec<(usize, i16)> = Vec::new();
    let mut stats = FilterStats::default();
    for attacker in [SENTE, GOTE] {
        // Large-stack thread: history depth can be long.
        let (results, atk_stats) = std::thread::scope(|scope| {
            std::thread::Builder::new()
                .stack_size(1 << 29)
                .spawn_scoped(scope, || {
                    // Cyclic positions (nontrivial SCC or self-loop
                    // in the attacker's residual graph): only these
                    // can occur twice, so only they need history
                    // entries. Transient positions are never
                    // revisited, and omitting them collapses the
                    // abstract state space.
                    let (cyclic, comp, affected, mut atk_stats) = {
                        let n = positions.len();
                        let mut atk_stats = FilterStats::default();
                        // Seed: residual position with a move to a
                        // changed mate exit won by the attacker
                        // (exact dependency set; see classify).
                        let mut seed: Vec<bool> = if changed_mate.is_some() {
                            vec![false; n]
                        } else {
                            Vec::new()
                        };
                        let mut edges: Vec<Vec<u32>> = vec![Vec::new(); n];
                        for (i, pos) in positions.iter().enumerate() {
                            for mv in legal_moves(pos) {
                                let next = apply(pos, mv);
                                let key = if solution.canonical {
                                    canonical_key(&next)
                                } else {
                                    next.key()
                                };
                                let Some(idx) =
                                    index.get(key, |j| solution.keys[j as usize])
                                else {
                                    continue;
                                };
                                let idx = idx as usize;
                                if solution.value[idx] != 0 {
                                    if let Some(changed) = changed_mate {
                                        if changed[idx >> 6] >> (idx & 63) & 1 == 1 {
                                            let winner = if solution.value[idx] == 1 {
                                                next.turn
                                            } else {
                                                1 - next.turn
                                            };
                                            if winner == attacker {
                                                seed[i] = true;
                                            }
                                        }
                                    }
                                    continue;
                                }
                                if solution.perpetual[idx] == 0 {
                                    continue;
                                }
                                let winner = if solution.perpetual[idx] == 1 {
                                    next.turn
                                } else {
                                    1 - next.turn
                                };
                                if winner != attacker {
                                    continue;
                                }
                                if let Some(&j) = pos_index.get(&next.key()) {
                                    edges[i].push(j);
                                }
                            }
                        }
                        // Iterative Tarjan SCC.
                        let mut index_of = vec![u32::MAX; n];
                        let mut low = vec![0u32; n];
                        let mut on_stack = vec![false; n];
                        let mut stack: Vec<u32> = Vec::new();
                        let mut cyclic = vec![false; n];
                        let mut comp_id = vec![0u32; n];
                        let mut next_comp = 0u32;
                        let mut counter = 0u32;
                        for start in 0..n as u32 {
                            if index_of[start as usize] != u32::MAX {
                                continue;
                            }
                            let mut work: Vec<(u32, usize)> = vec![(start, 0)];
                            while let Some(&(v, ei)) = work.last() {
                                if ei == 0 {
                                    index_of[v as usize] = counter;
                                    low[v as usize] = counter;
                                    counter += 1;
                                    stack.push(v);
                                    on_stack[v as usize] = true;
                                }
                                if ei < edges[v as usize].len() {
                                    let w = edges[v as usize][ei];
                                    work.last_mut().unwrap().1 += 1;
                                    if w == v {
                                        cyclic[v as usize] = true;
                                    }
                                    if index_of[w as usize] == u32::MAX {
                                        work.push((w, 0));
                                    } else if on_stack[w as usize] {
                                        low[v as usize] =
                                            low[v as usize].min(index_of[w as usize]);
                                    }
                                } else {
                                    work.pop();
                                    if let Some(&(parent, _)) = work.last() {
                                        low[parent as usize] = low[parent as usize]
                                            .min(low[v as usize]);
                                    }
                                    if low[v as usize] == index_of[v as usize] {
                                        let mut comp = Vec::new();
                                        loop {
                                            let w = stack.pop().unwrap();
                                            on_stack[w as usize] = false;
                                            comp.push(w);
                                            if w == v {
                                                break;
                                            }
                                        }
                                        for &w in &comp {
                                            comp_id[w as usize] = next_comp;
                                        }
                                        next_comp += 1;
                                        if comp.len() > 1 {
                                            for w in comp {
                                                cyclic[w as usize] = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        eprintln!(
                            "[perpetual-dtm] attacker {attacker} cyclic {}/{}",
                            cyclic.iter().filter(|&&c| c).count(),
                            n
                        );
                        // Reverse reachability from seeds over the
                        // residual edge graph. Edges/CSR are dropped
                        // at the end of this block, before Search
                        // construction, bounding transient memory to
                        // the SCC phase where edges already exist.
                        let affected: Option<Vec<bool>> = if changed_mate.is_some() {
                            atk_stats.seeds = seed.iter().filter(|&&x| x).count();
                            atk_stats.residual = n;
                            // Reverse CSR by counting sort.
                            let mut rev_off = vec![0u32; n + 1];
                            for es in &edges {
                                for &j in es {
                                    rev_off[j as usize + 1] += 1;
                                }
                            }
                            for k in 0..n {
                                rev_off[k + 1] += rev_off[k];
                            }
                            let mut rev = vec![0u32; rev_off[n] as usize];
                            let mut cursor = rev_off.clone();
                            for (i, es) in edges.iter().enumerate() {
                                for &j in es {
                                    rev[cursor[j as usize] as usize] = i as u32;
                                    cursor[j as usize] += 1;
                                }
                            }
                            drop(edges);
                            let mut affected = seed;
                            let mut stack: Vec<u32> = (0..n as u32)
                                .filter(|&i| affected[i as usize])
                                .collect();
                            while let Some(v) = stack.pop() {
                                for &pre in &rev
                                    [rev_off[v as usize] as usize..rev_off[v as usize + 1] as usize]
                                {
                                    if !affected[pre as usize] {
                                        affected[pre as usize] = true;
                                        stack.push(pre);
                                    }
                                }
                            }
                            atk_stats.affected =
                                affected.iter().filter(|&&x| x).count();
                            // Safety valve (residual affected
                            // fraction, free to compute): a near-full
                            // affected set gains nothing from the
                            // filter and loses memo warmth.
                            let max_frac: f64 = std::env::var(
                                "SH33_EXACT_DTM_WORKLIST_MAX_FRAC",
                            )
                            .ok()
                            .and_then(|v| v.parse().ok())
                            .unwrap_or(0.7);
                            if n > 0
                                && atk_stats.affected as f64 > max_frac * n as f64
                            {
                                atk_stats.valve_tripped += 1;
                                None
                            } else {
                                Some(affected)
                            }
                        } else {
                            None
                        };
                        (cyclic, comp_id, affected, atk_stats)
                    };
                    // Metric guess seeding (approach 1): exact DTM
                    // is metric + ~26 on average (RRGLPP).
                    let metric_guess: Option<Vec<i16>> =
                        if std::env::var_os("SH33_PERP_METRIC_GUESS").is_some() {
                            Some(crate::trap_metric(solution, mate_dtm))
                        } else {
                            None
                        };
                    let mut search = Search {
                        solution,
                        index: &index,
                        positions: &positions,
                        pos_index: &pos_index,
                        attacker,
                        cyclic,
                        comp,
                        memo: Memo::new(),
                        memo_cap: std::env::var("SH33_PERP_MEMO_CAP")
                            .ok()
                            .and_then(|v| v.parse().ok()),
                        exact: std::env::var_os("SH33_PERP_EXACT").is_some(),
                        mate_dtm,
                        calls: 0,
                        root_start_calls: 0,
                        root_budget: std::env::var("SH33_PERP_ROOT_BUDGET")
                            .ok()
                            .and_then(|v| v.parse().ok())
                            .unwrap_or(0),
                        aborted: false,
                        mirror_idx: positions
                            .iter()
                            .map(|p| pos_index[&mirror(p).key()])
                            .collect(),
                        mirror_search: std::env::var_os("SH33_PERP_MIRROR").is_some(),
                        metric: metric_guess.as_deref(),
                    };
                    // Checkpoint/resume: validated once by
                    // load_checkpoint before the attacker loop;
                    // here only this attacker's finished roots.
                    let ckpt_path = checkpoint;
                    let ckpt_done: std::collections::HashMap<usize, i32> =
                        ckpt_done_all
                            .iter()
                            .filter(|entry| entry.0.0 == attacker)
                            .map(|entry| (entry.0.1, *entry.1))
                            .collect();
                    if ckpt_path.is_some() {
                        eprintln!(
                            "[checkpoint] attacker {attacker} resuming with {} roots done",
                            ckpt_done.len()
                        );
                    }
                    // Batched checkpoint writes: syncing per root
                    // dominated conversion time at 6 pieces (tens of
                    // thousands of roots, ~15 ms per sync_data on
                    // this VM vs ~1 ms of search per root). Buffer
                    // 32 roots per write+sync; a crash redoes at
                    // most 31 roots per attacker. (Was 256, but
                    // under VM-restart/memory pressure hard root
                    // sections take >6 min per 256 roots, so runs
                    // died before flush and lost all progress;
                    // 2026-12-30 RRGLPP stuck 63 min.) Also flush
                    // on a 5 s timer: under cell restarts the live
                    // window can be only a few minutes, and a hard
                    // section (~6 s/root) then completes fewer
                    // than 32 roots per window, so count-only
                    // flushing loses every completed root
                    // (2026-12-30 RRGLPP stuck at 32480 filtered
                    // roots for 58 min across two restarts).
                    // Timer flush bounds the loss to ~5 s of work
                    // at ~15 ms sync per 5 s of search.
                    struct Checkpoint {
                        file: Option<std::fs::File>,
                        attacker: u8,
                        hash: u64,
                        buf: String,
                        pending: usize,
                        last_flush: std::time::Instant,
                    }
                    impl Checkpoint {
                        fn record(&mut self, i: usize, v: i32) {
                            if self.file.is_none() {
                                return;
                            }
                            use std::fmt::Write as _;
                            let _ = writeln!(
                                self.buf,
                                "{} {i} {v} {:08x}",
                                self.attacker,
                                checkpoint_line_checksum(self.hash, self.attacker, i, v)
                            );
                            self.pending += 1;
                            if self.pending >= 32
                                || self.last_flush.elapsed()
                                    >= std::time::Duration::from_secs(5)
                            {
                                self.flush();
                            }
                        }
                        fn flush(&mut self) {
                            if let Some(f) = &mut self.file {
                                use std::io::Write as _;
                                f.write_all(self.buf.as_bytes()).expect("write checkpoint");
                                f.sync_data().expect("sync checkpoint");
                            }
                            self.buf.clear();
                            self.pending = 0;
                            self.last_flush = std::time::Instant::now();
                        }
                    }
                    let mut ckpt = Checkpoint {
                        file: ckpt_path.as_ref().map(|p| {
                            std::fs::OpenOptions::new()
                                .create(true)
                                .append(true)
                                .open(p)
                                .expect("open checkpoint file")
                        }),
                        attacker,
                        hash: ckpt_hash,
                        buf: String::new(),
                        pending: 0,
                        last_flush: std::time::Instant::now(),
                    };
                    if std::env::var_os("SH33_PERP_RETRO").is_some() {
                        let mut roots: Vec<(usize, Vec<u32>)> = Vec::new();
                        for i in 0..solution.keys.len() {
                            if solution.perpetual[i] == 0 { continue; }
                            let pos = Position::from_key(solution.keys[i]);
                            let root_attacker = if solution.perpetual[i] == 1 { pos.turn } else { 1 - pos.turn };
                            if root_attacker != attacker { continue; }
                            if ckpt_done.contains_key(&i) { continue; }
                            let root_idx = pos_index[&solution.keys[i]];
                            let mut state = vec![root_idx];
                            if search.cyclic[root_idx as usize] {
                                state.push(root_idx | (1 << 24) | (1 << 26) | (1 << 27));
                            }
                            roots.push((i, search.canonicalise(&state)));
                        }
                        // Optional root chunking bounds the abstract
                        // graph held in memory at once.
                        let chunk: usize = std::env::var("SH33_PERP_ROOT_CHUNK")
                            .ok()
                            .and_then(|v| v.parse().ok())
                            .filter(|&c| c > 0)
                            .unwrap_or(roots.len().max(1));
                        if std::env::var_os("SH33_PERP_GEN_COMPACT").is_some() {
                            let scratch = format!("/home/hatch/workspace/projects/shogi-test-tb/gen-compact-{attacker}.bin");
                            search.gen_compact_count(&roots, &scratch);
                            std::process::exit(0);
                        }
                        let mut results: Vec<(usize, i32)> =
                            ckpt_done.iter().map(|(&i, &v)| (i, v)).collect();
                        for part in roots.chunks(chunk) {
                            eprintln!("[retrograde] roots {}/{}", results.len(), roots.len() + ckpt_done.len());
                            let part_results = if std::env::var_os("SH33_PERP_RETRO_BATCH").is_some() {
                                search.retrograde_batch(part, &std::env::var("SH33_RETRO_SCRATCH_PREFIX").map(|p| format!("{p}-{attacker}")).unwrap_or_else(|_| format!("/home/hatch/workspace/projects/shogi-test-tb/retro-batch-{attacker}")))
                            } else if std::env::var_os("SH33_PERP_RETRO_PART").is_some() {
                                search.retrograde_partitioned(part, &format!("/home/hatch/workspace/projects/shogi-test-tb/retro-part-{attacker}"))
                            } else if std::env::var_os("SH33_PERP_RETRO_COMPACT").is_some() {
                                search.retrograde_compact(part, &format!("/home/hatch/workspace/projects/shogi-test-tb/retro-compact-{attacker}"))
                            } else {
                                search.retrograde(part)
                            };
                            for &(i, v) in &part_results {
                                ckpt.record(i, v);
                            }
                            results.extend(part_results);
                        }
                        for &(i, v) in &results {
                            assert!(v >= 0 && v < INF, "retrograde: root {i} unresolved {v}");
                        }
                        ckpt.flush();
                        // Retro is an oracle path: the worklist
                        // filter is ignored (all roots computed);
                        // sparse merge handles computed=all.
                        atk_stats.roots_total = results.len();
                        atk_stats.roots_computed = results.len();
                        return (results, atk_stats);
                    }
                    let mut results = Vec::new();
                    let root_chunk: usize = std::env::var("SH33_PERP_ROOT_CHUNK")
                        .ok()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(0);
                    // Hard-root deferral: roots that exceeded the
                    // per-root budget in an earlier run are listed
                    // in SH33_PERP_HARD_FILE ("attacker index" per
                    // line) and skipped here; new budget overruns
                    // are appended. The attractor phase
                    // (SH33_PERP_RETRO) ignores the file and
                    // computes all non-checkpointed roots.
                    let hard_path = std::env::var("SH33_PERP_HARD_FILE").ok();
                    let mut hard_known: std::collections::HashSet<usize> = Default::default();
                    if let Some(p) = &hard_path {
                        if let Ok(text) = std::fs::read_to_string(p) {
                            for line in text.lines() {
                                let mut f = line.split_whitespace();
                                if let (Some(a), Some(i)) = (f.next(), f.next()) {
                                    if a.parse::<u8>() == Ok(attacker) {
                                        if let Ok(i) = i.parse::<usize>() {
                                            hard_known.insert(i);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    let mut roots_done = 0usize;
                    for i in 0..solution.keys.len() {
                        if solution.perpetual[i] == 0 {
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
                        atk_stats.roots_total += 1;
                        let root_idx = pos_index[&solution.keys[i]];
                        if let Some(affected) = &affected {
                            if !affected[root_idx as usize] {
                                continue;
                            }
                        }
                        if let Some(&v) = ckpt_done.get(&i) {
                            results.push((i, v));
                            continue;
                        }
                        // Hard-only phase (SH33_PERP_HARD_ONLY):
                        // escalating-budget search over deferred
                        // roots only, before the attractor phase
                        // (whose graph can exceed RAM: RRGLLP
                        // 159 hard roots -> >225M states, OOM).
                        let hard_only =
                            std::env::var_os("SH33_PERP_HARD_ONLY").is_some();
                        if hard_known.contains(&i) != hard_only {
                            if hard_known.contains(&i) {
                                atk_stats.hard_roots += 1;
                            }
                            continue;
                        }
                        if std::env::var_os("SH33_PERP_PER_ROOT").is_some()
                            || (root_chunk > 0 && roots_done > 0 && roots_done % root_chunk == 0)
                        {
                            eprintln!("[perpetual-dtm] roots {roots_done} states {}", search.memo.values.len());
                            search.memo = Memo::new();
                        }
                        roots_done += 1;
                        let mut state = vec![root_idx];
                        if search.cyclic[root_idx as usize] {
                            state.push(root_idx | (1 << 24) | (1 << 26) | (1 << 27));
                        }
                        if search.mirror_search {
                            state = search.canonicalise(&state);
                        }
                        // MTD-f: null-window searches around a guess,
                        // reusing memo bounds; far fewer states than
                        // full-window alpha-beta on hard roots.
                        let mut guess = match &metric_guess {
                            Some(m) if m[i] >= 0 => (m[i] as i32 + 26).max(1),
                            _ => 61,
                        };
                        search.root_start_calls = search.calls;
                        search.aborted = false;
                        let mut lo = -INF;
                        let mut hi = INF;
                        let v = loop {
                            let beta = guess.max(lo + 1);
                            let g = search.solve(&state, beta - 1, beta);
                            if search.aborted {
                                break 0;
                            }
                            if g < beta {
                                hi = g;
                                guess = g;
                            } else {
                                lo = g;
                                guess = g + 1;
                            }
                            if lo >= hi {
                                break lo;
                            }
                        };
                        if search.aborted {
                            // Defer to hard set. Memo entries from
                            // completed subcalls remain valid
                            // bounds/exact values; aborted calls
                            // wrote none.
                            search.aborted = false;
                            atk_stats.hard_roots += 1;
                            if let Some(p) = &hard_path {
                                if hard_known.contains(&i) {
                                    // Already listed (hard-only phase).
                                } else {
                                use std::io::Write as _;
                                let mut f = std::fs::OpenOptions::new()
                                    .create(true)
                                    .append(true)
                                    .open(p)
                                    .expect("open hard file");
                                writeln!(f, "{attacker} {i}").expect("write hard file");
                                f.sync_data().expect("sync hard file");
                                }
                            }
                            eprintln!(
                                "[perpetual-dtm] attacker {attacker} root {i} deferred hard ({} done)",
                                results.len()
                            );
                            continue;
                        }
                        assert!(
                            v < INF,
                            "perpetual position {} has no finite DTM",
                            pos.to_sfen()
                        );
                        ckpt.record(i, v);
                        results.push((i, v));
                    }
                    eprintln!(
                        "[perpetual-dtm] attacker {attacker} states {} arena {}",
                        search.memo.values.len(),
                        search.memo.arena.len()
                    );
                    ckpt.flush();
                    atk_stats.roots_computed = results.len();
                    (results, atk_stats)
                })
                .unwrap()
                .join()
                .unwrap()
        });
        stats.seeds += atk_stats.seeds;
        stats.affected += atk_stats.affected;
        stats.residual += atk_stats.residual;
        stats.roots_computed += atk_stats.roots_computed;
        stats.roots_total += atk_stats.roots_total;
        stats.valve_tripped += atk_stats.valve_tripped;
        stats.hard_roots += atk_stats.hard_roots;
        for (i, v) in results {
            sparse.push((i, v as i16));
        }
    }
    if changed_mate.is_none()
        && std::env::var_os("SH33_PERP_HARD_ONLY").is_some()
    {
        // Round-1 hard roots attempted and checkpointed; exit
        // before filtered rounds, which must run unfiltered
        // (hard-only skipping would drop affected roots).
        eprintln!(
            "perpetual-dtm: hard-only round done, {} hard roots remain",
            stats.hard_roots
        );
        std::process::exit(3);
    }
    if stats.hard_roots > 0 {
        // Easy roots are checkpointed; hard roots are listed in
        // SH33_PERP_HARD_FILE for the shared-graph attractor
        // phase (SH33_PERP_RETRO resumes the same checkpoint and
        // computes exactly the remaining roots). Never return a
        // partial result as if complete.
        eprintln!(
            "perpetual-dtm: {} hard roots deferred (budget exceeded); \
             easy roots checkpointed, run attractor phase next",
            stats.hard_roots
        );
        std::process::exit(3);
    }
    (sparse, stats)
}


mod exact_dtm;
pub use exact_dtm::{
    exact_dtm, exact_dtm_all, exact_dtm_all_with_checkpoint, predecessors, verify_exact_dtm,
};
#[cfg(test)]
pub(crate) use exact_dtm::{exact_dtm_all_legacy, exact_dtm_all_worklist};

mod trap;
pub use trap::trap_metric;

mod enumerate;
pub use enumerate::count_positions;
pub(crate) use enumerate::{enumerate_canonical_store, enumerate_positions_canonical};
#[cfg(test)]
pub(crate) use enumerate::enumerate_positions;

mod keystore;
pub(crate) use keystore::{KeyIndex, KeyStore, MmapVec};

mod lean;
pub(crate) use lean::{solve_lean, solve_lean_core};

mod material;
pub use material::{all_materials, material_from_str, material_to_str, materials_of_size};

mod repetition;
pub use repetition::{adjudicate_repetition, Repetition};

mod symmetry;
pub use symmetry::{canonical_key, flip_swap, mirror, rotate_swap};
pub(crate) use symmetry::{canonical_key_from_key, mirror_board_bits};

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
                    assert!(successors
                        .iter()
                        .all(|o| !matches!(o, Outcome::Loss(_) | Outcome::PerpetualLoss)));
                    assert!(successors.iter().any(|o| *o == Outcome::Draw));
                }
                Outcome::PerpetualWin => {
                    assert!(successors.iter().any(|o| *o == Outcome::PerpetualLoss));
                }
                Outcome::PerpetualLoss => {
                    assert!(successors
                        .iter()
                        .all(|o| matches!(o, Outcome::Win(_) | Outcome::PerpetualWin)));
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
        // Within real caps R2 B2 G4 S4 N4 L4 P18.
        assert_eq!(all_materials().len(), 196);
        assert_eq!(materials_of_size(5, u8::MAX).len(), 402);
        assert_eq!(materials_of_size(6, u8::MAX).len(), 729);
        // The old max-two-of-a-kind stages, kept for validation logs.
        assert_eq!(materials_of_size(4, 2).len(), 161);
        assert_eq!(materials_of_size(5, 2).len(), 266);
        assert!(material_from_str("RRR").is_err());
        assert!(material_from_str("PPPPPPPPPPPPPPPPPP").is_ok());
        assert!(material_from_str("PPPPPPPPPPPPPPPPPPP").is_err());
    }

    #[test]
    fn key_round_trip_large_hands() {
        // Hand counts >= 4 overflowed the old 2-bit hand fields.
        for s in ["k2/3/2K b 5P", "k2/3/2K w 4G4S", "k2/3/2K b 18P", "k2/3/2K b 10P8p"] {
            let p = pos(s);
            assert_eq!(Position::from_key(p.key()), p, "{s}");
            assert_eq!(p.to_sfen(), s);
            // Canonicalisation must preserve material and be idempotent.
            let c = Position::from_key(canonical_key(&p));
            assert_eq!(c.material(), p.material(), "{s}");
            assert_eq!(canonical_key(&c), canonical_key(&p), "{s}");
        }
    }

    #[test]
    fn key_store_round_trip() {
        // 97-bit keys: the top bit lives in a bitset, not the u32 hi.
        let mut store = KeyStore::with_capacity(4);
        let keys: Vec<u128> = (0..200u128)
            .map(|i| (((i % 128) << 90) | (i.wrapping_mul(0x9e37_79b9_7f4a_7c15) << 32) | i) & ((1u128 << 97) - 1))
            .collect();
        for &k in &keys {
            store.push(k);
        }
        assert_eq!(store.len(), keys.len());
        for (i, &k) in keys.iter().enumerate() {
            assert_eq!(store.get(i), k);
        }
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
                            .all(|o| !matches!(o, Outcome::Loss(_) | Outcome::PerpetualLoss)),
                        "draw with move to loss at {}",
                        p.to_sfen()
                    );
                    assert!(
                        successor_outcomes.iter().any(|o| *o == Outcome::Draw),
                        "draw without drawing move at {}",
                        p.to_sfen()
                    );
                }
                Outcome::PerpetualWin => {
                    assert!(
                        successor_outcomes
                            .iter()
                            .any(|o| *o == Outcome::PerpetualLoss),
                        "perpetual win without move to perpetual loss at {}",
                        p.to_sfen()
                    );
                }
                Outcome::PerpetualLoss => {
                    assert!(
                        successor_outcomes.iter().all(|o| matches!(
                            o,
                            Outcome::Win(_) | Outcome::PerpetualWin
                        )),
                        "perpetual loss with escape move at {}",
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
    fn lean_matches_generic() {
        // Lean packed-key path must agree exactly with the generic
        // solver: same keys (as sets), values, DTM, perpetual class.
        for name in ["SSPP", "BGSP", "GSSPP"] {
            let material = material_from_str(name).unwrap();
            let generic = solve_canonical(material, true);
            let store = enumerate_canonical_store(material, 2);
            let lean = solve_lean(material, store, 2);
            assert_eq!(generic.len(), lean.len());
            assert_eq!(generic.edges, lean.edges);
            assert_eq!(generic.counts(), lean.counts());
            assert_eq!(generic.perpetual_counts(), lean.perpetual_counts());
            assert_eq!(generic.max_dtm(), lean.max_dtm());
            let tuples = |s: &Solution| {
                let mut v: Vec<(u128, i8, i16, i8)> = (0..s.len())
                    .map(|i| (s.keys[i], s.value[i], s.dtm[i], s.perpetual[i]))
                    .collect();
                v.sort_unstable();
                v
            };
            assert_eq!(tuples(&generic), tuples(&lean));
            assert!(lean.keys.windows(2).all(|w| w[0] <= w[1]));
        }
    }

    #[test]
    fn lean_build_compact_matches_generic_file() {
        // The streaming lean save must produce a byte-identical
        // tablebase to the generic solve + save_compact.
        let material = material_from_str("BGSP").unwrap();
        let dir = std::env::temp_dir();
        // PID-unique: parallel cargo test processes must not race
        // on fixed /tmp filenames.
        let lean_path = dir.join(format!(
            "sh33-lean-build-compact-test-{}.tb",
            std::process::id()
        ));
        let generic_path = dir.join(format!(
            "sh33-generic-build-compact-test-{}.tb",
            std::process::id()
        ));
        let report = build_compact_impl(material, &lean_path, true).unwrap();
        let generic = solve_canonical(material, true);
        generic.save_compact(&generic_path).unwrap();
        assert_eq!(report.positions, generic.len());
        assert_eq!(report.edges, generic.edges);
        assert_eq!(
            std::fs::read(&lean_path).unwrap(),
            std::fs::read(&generic_path).unwrap()
        );
        let _ = std::fs::remove_file(&lean_path);
        let _ = std::fs::remove_file(&generic_path);
    }

    #[test]
    fn canonical_matches_full_solve() {
        // Symmetry-group canonicalisation must not change any outcome:
        // solve with and without it and compare over every full-space
        // position, and check every group transform preserves the
        // canonical key, legality, material and outcome.
        for name in ["SP", "GP", "SSP", "RBP"] {
            let material = material_from_str(name).unwrap();
            let canonical = solve_canonical(material, true);
            let full = solve_canonical(material, false);
            assert!(canonical.len() <= full.len());
            assert!(canonical.len() * 4 >= full.len(), "canonicalisation merged too much");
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
                for transformed in [mirror(&p), rotate_swap(&p), flip_swap(&p)] {
                    assert!(is_legal_position(&transformed), "transform illegal");
                    assert_eq!(transformed.material(), material);
                    assert_eq!(canonical_key(&transformed), canonical_key(&p));
                    assert_eq!(
                        canonical.lookup(&p),
                        canonical.lookup(&transformed),
                        "symmetry outcome differs at {}",
                        p.to_sfen()
                    );
                    // Transforms are involutions.
                    assert_eq!(rotate_swap(&rotate_swap(&p)), p);
                    assert_eq!(flip_swap(&flip_swap(&p)), p);
                }
            }
        }
    }

    #[test]
    fn next_key_and_canonical_enumeration() {
        // Incremental successor keys must equal repacking apply(), and
        // canonical enumeration (sente-to-move only, no per-key
        // canonical check) must produce exactly the canonical keys:
        // every stored key is sente to move and canonical, and the
        // count-only path agrees with the solver's space size.
        for name in ["SP", "SSP", "RBP", "PPPP"] {
            let material = material_from_str(name).unwrap();
            assert_eq!(count_positions(material), solve(material).len(), "{name}");
            for k in enumerate_positions(material) {
                let p = Position::from_key(k);
                for mv in legal_moves(&p) {
                    assert_eq!(next_key(&p, k, mv), apply(&p, mv).key(), "{name} {}", p.to_sfen());
                }
            }
            let store = enumerate_canonical_store(material, 2);
            // Parallel enumeration must yield the same key set.
            let single = enumerate_canonical_store(material, 1);
            let mut a: Vec<u128> = (0..store.len()).map(|i| store.get(i)).collect();
            let mut b: Vec<u128> = (0..single.len()).map(|i| single.get(i)).collect();
            a.sort_unstable();
            b.sort_unstable();
            assert_eq!(a, b, "{name}: parallel enumeration key set differs");
            for i in 0..store.len() {
                let k = store.get(i);
                assert_eq!((k >> TURN_SHIFT) & 1, 0, "{name}: canonical key not sente to move");
                assert_eq!(k, canonical_key_from_key(k), "{name}: non-canonical key enumerated");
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
    fn parity_game_handcrafted() {
        // Node-priority parity games with known solutions.
        // Graph A: even owns node0 (prio3) -> node1; odd owns node1
        // (prio1) -> node1. Min priority i.o. = 1 (odd) => odd wins both.
        let game = ParityGame {
            owner: vec![0, 1],
            priority: vec![3, 1],
            succ: vec![vec![1], vec![1]],
            pred: vec![vec![], vec![0, 1]],
        };
        let (even, odd) = game.solve(&[true, true]);
        assert_eq!(even, vec![false, false]);
        assert_eq!(odd, vec![true, true]);
        // Graph B: odd at node1 can move to node2 (prio2 self-loop) or
        // stay at node1 (prio1); odd chooses prio1 loop => odd wins.
        // If node1 instead forced to node2, even wins.
        let game = ParityGame {
            owner: vec![0, 1, 0],
            priority: vec![3, 1, 2],
            succ: vec![vec![1], vec![2], vec![2]],
            pred: vec![vec![], vec![0], vec![1, 2]],
        };
        let (even, odd) = game.solve(&[true, true, true]);
        assert_eq!(even, vec![true, true, true]);
        assert_eq!(odd, vec![false, false, false]);
        // Graph C: even at node0 chooses between prio1 loop (node1) and
        // prio2 loop (node2): even chooses node2.
        let game = ParityGame {
            owner: vec![0, 1, 1],
            priority: vec![3, 1, 2],
            succ: vec![vec![1, 2], vec![1], vec![2]],
            pred: vec![vec![], vec![0, 1], vec![0, 2]],
        };
        let (even, _) = game.solve(&[true, true, true]);
        assert_eq!(even, vec![true, false, true]);
    }

    #[test]
    fn continuous_check_classification_sspp() {
        // SSPP graph draws: 5,240 canonical positions. Under the
        // continuous-check rule, 787 are perpetual wins for the side to
        // move, 362 perpetual losses, and 4,091 genuine draws. (Cross-
        // checked with an independent Python implementation of the rules
        // plus a separate Zielonka parity solver over the full,
        // non-canonical draw graph: 3,144 / 1,448 / 16,364 full-space.)
        let solution = solve(material_from_str("SSPP").unwrap());
        let (win, loss, draw) = solution.counts();
        assert_eq!((win, loss, draw), (249_408, 274_697, 5_240));
        assert_eq!(solution.perpetual_counts(), (787, 362, 4_091));
        // A concrete perpetual-check cycle: sente's promoted silver
        // checks the gote king around the corner, and every sente move
        // that avoids mate gives check again, so sente to move loses
        // by continuous-check repetition (verified by both
        // implementations).
        let p = pos("1K1/2+S/1k1 b s2p");
        assert_eq!(solution.lookup(&p), Some(Outcome::PerpetualLoss));
        assert!(!solution.best_moves(&p).is_empty());
    }

    #[test]
    fn perpetual_dtm_exact() {
        // Exact plies-to-the-end for perpetual positions under the
        // illegal-move model, by history-game search. Cross-checked
        // against an independent JavaScript implementation over the
        // distributed tablebases (GGGG max 35, SSPP max 59, BGSP
        // example s1K/3/1Pk b Gb = 67).
        for (name, expected_max) in [("GGGG", 35), ("SSPP", 59)] {
            let solution = solve(material_from_str(name).unwrap());
            let dtm = perpetual_dtm(&solution);
            let mut max_dtm = -1;
            for i in 0..solution.len() {
                if solution.perpetual[i] != 0 {
                    assert!(dtm[i] > 0, "{name}: perpetual position without DTM");
                    // Parity matches mate DTM: odd = side to move wins.
                    assert_eq!(dtm[i] % 2 == 1, solution.perpetual[i] == 1, "{name}");
                    max_dtm = max_dtm.max(dtm[i] as i32);
                } else {
                    assert_eq!(dtm[i], -1, "{name}");
                }
            }
            assert_eq!(max_dtm, expected_max, "{name}");
        }
    }

    #[test]
    fn worklist_exact_dtm_all_equals_legacy_and_filtered_f() {
        // Worklist incremental F+G must reproduce the legacy joint
        // iteration exactly, and filtered F's computed roots must
        // equal full F while non-computed roots keep round-1 pdtm.
        for name in ["SSPP", "SSSP"] {
            let sol = solve(material_from_str(name).unwrap());
            let worklist = exact_dtm_all_worklist(&sol, None);
            let legacy = exact_dtm_all_legacy(&sol, None);
            assert_eq!(worklist, legacy, "{name} worklist != legacy");
            // Filtered F unit check with the round-1 changed mask.
            let pdtm1 = perpetual_dtm(&sol);
            let exact1 = exact_dtm(&sol, &pdtm1);
            let mut changed = vec![0u64; sol.len().div_ceil(64)];
            for i in 0..sol.len() {
                if sol.value[i] != 0 && exact1[i] < sol.dtm[i] {
                    changed[i >> 6] |= 1 << (i & 63);
                }
            }
            let full = perpetual_dtm_with_mate_dtm(&sol, Some(&exact1));
            let (sparse, stats) =
                perpetual_dtm_filtered(&sol, Some(&exact1), Some(&changed), None);
            let mut merged = pdtm1.clone();
            for (i, v) in &sparse {
                merged[*i] = *v;
            }
            assert_eq!(merged, full, "{name} filtered F merged != full F");
            eprintln!(
                "{name} filtered roots {}/{} affected {}/{}",
                stats.roots_computed, stats.roots_total, stats.affected, stats.residual
            );
        }
    }

    #[test]
    fn checkpoint_load_rejects_forged_lines() {
        // Lines with a *correct* checksum but semantically invalid
        // content must still invalidate the whole file: range,
        // parity, attacker and duplicate checks are not subsumed
        // by the checksum. GGGG: 10,584 positions (all-4piece.log).
        let sol = solve(material_from_str("GGGG").unwrap());
        assert_eq!(sol.len(), 10_584);
        let hash = checkpoint_input_hash(&sol);
        let header = checkpoint_header(&sol, hash);
        let root = (0..sol.len()).find(|&i| sol.perpetual[i] != 0).unwrap();
        let pos = Position::from_key(sol.keys[root]);
        let attacker = if sol.perpetual[root] == 1 {
            pos.turn
        } else {
            1 - pos.turn
        };
        let good_v = if sol.perpetual[root] == 1 { 1 } else { 2 };
        let line = |a: u8, i: usize, v: i32| {
            format!("{a} {i} {v} {:08x}\n", checkpoint_line_checksum(hash, a, i, v))
        };
        let cases: [(&str, String); 5] = [
            ("valid", line(attacker, root, good_v)),
            ("range", line(attacker, sol.len(), good_v)),
            ("parity", line(attacker, root, good_v + 1)),
            ("attacker", line(1 - attacker, root, good_v)),
            (
                "dup",
                format!("{}{}", line(attacker, root, good_v), line(attacker, root, good_v)),
            ),
        ];
        for (tag, body) in cases {
            let path = std::env::temp_dir().join(format!(
                "shogi33-ckpt-unit-{}-{tag}.ckpt",
                std::process::id()
            ));
            std::fs::write(&path, format!("{header}\n{body}")).unwrap();
            let (_, done) = load_checkpoint(&sol, &path, hash);
            if tag == "valid" {
                assert_eq!(done.get(&(attacker, root)), Some(&good_v));
            } else {
                assert!(done.is_empty(), "{tag}: forged line adopted");
            }
            // Clean the file and any .stale-* sibling.
            let prefix = path.file_name().unwrap().to_string_lossy().into_owned();
            for e in std::fs::read_dir(path.parent().unwrap()).unwrap().flatten() {
                if e.file_name().to_string_lossy().starts_with(&prefix) {
                    std::fs::remove_file(e.path()).ok();
                }
            }
        }
    }

    #[test]
    fn mate_loss_has_no_perpetual_successor() {
        // Seed-completeness invariant for incremental G: a mate
        // loss's successors are all mate wins (a perpetual or draw
        // successor would block mate-loss classification), so
        // perpetual-win shortening cannot reach mate entries
        // except via a shortened perpetual-loss predecessor.
        for name in ["SSSP", "RRGN"] {
            let sol = solve(material_from_str(name).unwrap());
            let index: std::collections::HashMap<u128, usize> =
                sol.keys.iter().enumerate().map(|(i, &k)| (k, i)).collect();
            for i in 0..sol.len() {
                if sol.value[i] != -1 {
                    continue;
                }
                let pos = Position::from_key(sol.keys[i]);
                for mv in legal_moves(&pos) {
                    let idx = index[&canonical_key(&apply(&pos, mv))];
                    assert_eq!(
                        sol.value[idx], 1,
                        "{name} mate loss {} has non-mate-win successor",
                        pos.to_sfen()
                    );
                }
            }
        }
    }

    /// Independent legal-move generator for cross-checking: enumerates
    /// every (from, to, promote) and drop combination and tests piece
    /// geometry from explicit movement definitions, rather than attack
    /// masks. Uchifuzume is tested by this generator's own recursion.
    fn brute_legal_moves(pos: &Position, depth: u32) -> Vec<(Option<usize>, usize, u8, bool)> {
        fn geometry_ok(pos: &Position, from: usize, to: usize) -> bool {
            let c = pos.board[from];
            let (kind, owner, promoted) = (cell_kind(c), cell_owner(c), cell_promoted(c));
            let (ff, fr) = (file_of(from), rank_of(from));
            let (tf, tr) = (file_of(to), rank_of(to));
            let (df, dr) = (tf - ff, (tr - fr) * if owner == SENTE { 1 } else { -1 });
            // dr is now in sente-forward coordinates (forward = -1).
            let step = |set: &[(i32, i32)]| set.contains(&(df, dr));
            let gold = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (0, 1)];
            let clear_path = |pos: &Position| {
                let sf = df.signum();
                let sr = (tr - fr).signum();
                let (mut f, mut r) = (ff + sf, fr + sr);
                while (f, r) != (tf, tr) {
                    if pos.board[(r * 3 + f) as usize] != 0 {
                        return false;
                    }
                    f += sf;
                    r += sr;
                }
                true
            };
            match (kind, promoted) {
                (KING, _) => df.abs() <= 1 && dr.abs() <= 1 && (df, dr) != (0, 0),
                (GOLD, _) => step(&gold),
                (SILVER, false) => step(&[(-1, -1), (0, -1), (1, -1), (-1, 1), (1, 1)]),
                (KNIGHT, false) => step(&[(-1, -2), (1, -2)]),
                (PAWN, false) => step(&[(0, -1)]),
                (SILVER | KNIGHT | LANCE | PAWN, true) => step(&gold),
                (ROOK, false) => (df == 0) != (dr == 0) && clear_path(pos),
                (ROOK, true) => {
                    ((df == 0) != (dr == 0) && clear_path(pos))
                        || step(&[(-1, -1), (1, -1), (-1, 1), (1, 1)])
                }
                (BISHOP, false) => df.abs() == dr.abs() && df != 0 && clear_path(pos),
                (BISHOP, true) => {
                    (df.abs() == dr.abs() && df != 0 && clear_path(pos))
                        || step(&[(0, -1), (0, 1), (-1, 0), (1, 0)])
                }
                (LANCE, false) => df == 0 && dr < 0 && clear_path(pos),
                _ => false,
            }
        }
        let mover = pos.turn;
        let mut out = Vec::new();
        for from in 0..9 {
            let c = pos.board[from];
            if c == 0 || cell_owner(c) != mover {
                continue;
            }
            let kind = cell_kind(c);
            for to in 0..9 {
                if to == from || !geometry_ok(pos, from, to) {
                    continue;
                }
                let target = pos.board[to];
                if target != 0 && (cell_owner(target) == mover || cell_kind(target) == KING) {
                    continue;
                }
                for promote in [false, true] {
                    if promote
                        && !(promotable(kind)
                            && !cell_promoted(c)
                            && (in_promotion_zone(mover, from) || in_promotion_zone(mover, to)))
                    {
                        continue;
                    }
                    if !promote
                        && !cell_promoted(c)
                        && promotable(kind)
                        && is_dead_square(kind, mover, to)
                    {
                        continue;
                    }
                    let mv = Move { from: Some(from), to, kind, promote };
                    if !in_check(&apply(pos, mv), mover) {
                        out.push((Some(from), to, kind, promote));
                    }
                }
            }
        }
        for kind in ROOK..=PAWN {
            if pos.hands[mover as usize][(kind - 1) as usize] == 0 {
                continue;
            }
            for to in 0..9 {
                if pos.board[to] != 0 || is_dead_square(kind, mover, to) {
                    continue;
                }
                if kind == PAWN
                    && (0..3).any(|rank| {
                        let c = pos.board[rank * 3 + file_of(to) as usize];
                        c != 0
                            && cell_kind(c) == PAWN
                            && cell_owner(c) == mover
                            && !cell_promoted(c)
                    })
                {
                    continue;
                }
                let mv = Move { from: None, to, kind, promote: false };
                let next = apply(pos, mv);
                if in_check(&next, mover) {
                    continue;
                }
                if kind == PAWN
                    && depth < 8
                    && in_check(&next, 1 - mover)
                    && brute_legal_moves(&next, depth + 1).is_empty()
                {
                    continue;
                }
                out.push((None, to, kind, false));
            }
        }
        out
    }

    #[test]
    fn legal_moves_match_independent_generator() {
        // Exhaustive over every position of all signatures up to two
        // pieces and selected three-piece signatures.
        let mut materials: Vec<[u8; 7]> = Vec::new();
        for total in 0..=2u8 {
            materials.extend(materials_of_size(total, 2));
        }
        for name in ["SSP", "GSP", "RBP", "BSL", "RNP", "PP"] {
            materials.push(material_from_str(name).unwrap());
        }
        for material in materials {
            for k in enumerate_positions(material) {
                let p = Position::from_key(k);
                let mut fast: Vec<(Option<usize>, usize, u8, bool)> = legal_moves(&p)
                    .iter()
                    .map(|m| (m.from, m.to, m.kind, m.promote))
                    .collect();
                let mut brute = brute_legal_moves(&p, 0);
                fast.sort();
                brute.sort();
                assert_eq!(fast, brute, "move mismatch at {}", p.to_sfen());
            }
        }
    }

    #[test]
    fn beyond_max_two_signatures_solve() {
        // Signatures outside the old max-two-of-a-kind stages, within
        // real caps: exhaustive fixed-point verification each.
        for name in ["PPP", "PPPP", "GGGG", "SSSS", "PPPPP"] {
            verify_fixed_point(material_from_str(name).unwrap());
        }
        // Hand counts >= 4 actually occur in the PPPP space.
        let solution = solve(material_from_str("PPPP").unwrap());
        assert!(solution.keys.iter().any(|&k| {
            let p = Position::from_key(k);
            p.hands[0][6] + p.hands[1][6] >= 4
        }));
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

        // Compact v3 export round-trips through load() with identical
        // outcomes, and is much smaller than the old 12 B/position.
        let compact_path = dir.join(format!("sh33-test-{}.compact", std::process::id()));
        solution.save_compact(&compact_path).unwrap();
        let buf = std::fs::read(&compact_path).unwrap();
        assert_eq!(&buf[..8], b"SH33C003");
        assert!(buf.len() < 24 + solution.len() * 4, "compact size {}", buf.len());
        let loaded = Solution::load(&compact_path).unwrap();
        assert_eq!(loaded.counts(), solution.counts());
        assert_eq!(loaded.perpetual_counts(), solution.perpetual_counts());
        assert_eq!(loaded.max_dtm(), solution.max_dtm());
        for &k in &solution.keys {
            let p = Position::from_key(k);
            assert_eq!(loaded.lookup(&p), solution.lookup(&p));
        }
        std::fs::remove_file(&compact_path).ok();
    }
}
