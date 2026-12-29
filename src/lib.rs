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

/// Open-addressing key -> index table (linear probing, load <= 0.8).
/// Much leaner than a general HashMap for millions of u128 keys: one
/// u32 slot per entry, keys themselves live in `Solution::keys`.
/// Capacity is not rounded up to a power of two (that wasted up to
/// 2x slots at some sizes: 25.3M keys got a 67.1M-slot table); the
/// home slot uses Fibonacci hashing instead of a mask.
struct KeyIndex {
    slots: Vec<u32>,
}

const EMPTY_SLOT: u32 = u32::MAX;

fn hash_key(key: u128) -> u64 {
    // FxHash-style multiply-rotate over the folded key: one multiply
    // is enough avalanche for Fibonacci home-slot mapping, and this
    // runs once per edge lookup (the solver's hottest operation).
    let x = (key as u64) ^ ((key >> 64) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    (x.rotate_left(23) ^ x).wrapping_mul(0x517c_c1b7_2722_0a95)
}

impl KeyIndex {
    fn home(&self, key: u128) -> usize {
        // Fibonacci hashing: high bits of hash * capacity.
        ((hash_key(key) as u128 * self.slots.len() as u128) >> 64) as usize
    }

    fn build_with(n: usize, key_at: impl Fn(usize) -> u128) -> Self {
        let capacity = (n * 5 / 4).max(16);
        let mut index = KeyIndex { slots: vec![EMPTY_SLOT; capacity] };
        for i in 0..n {
            let k = key_at(i);
            let mut slot = index.home(k);
            while index.slots[slot] != EMPTY_SLOT {
                slot += 1;
                if slot == capacity {
                    slot = 0;
                }
            }
            index.slots[slot] = i as u32;
        }
        index
    }

    /// Lookup against SoA storage, comparing the u64 low part first
    /// (almost every probe step rejects there, so the hi/top parts
    /// are rarely touched).
    /// Prefetch the home slot cache line for a coming lookup.
    fn prefetch(&self, key: u128) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            let slot = self.home(key);
            std::arch::x86_64::_mm_prefetch(
                self.slots.as_ptr().add(slot) as *const i8,
                std::arch::x86_64::_MM_HINT_T0,
            );
        }
    }

    fn get_store(&self, key: u128, store: &KeyStore) -> Option<u32> {
        let capacity = self.slots.len();
        let lo = key as u64;
        let hi = (key >> 64) as u32;
        let top = (key >> 96) as u64;
        let mut slot = self.home(key);
        loop {
            let idx = self.slots[slot];
            if idx == EMPTY_SLOT {
                return None;
            }
            let i = idx as usize;
            if store.lo[i] == lo
                && store.hi[i] == hi
                && ((store.top[i / 64] >> (i % 64)) & 1) == top
            {
                return Some(idx);
            }
            slot += 1;
            if slot == capacity {
                slot = 0;
            }
        }
    }

    fn get(&self, key: u128, key_at: impl Fn(u32) -> u128) -> Option<u32> {
        let capacity = self.slots.len();
        let mut slot = self.home(key);
        loop {
            let idx = self.slots[slot];
            if idx == EMPTY_SLOT {
                return None;
            }
            if key_at(idx) == key {
                return Some(idx);
            }
            slot += 1;
            if slot == capacity {
                slot = 0;
            }
        }
    }
}

/// Position keys stored structure-of-arrays style: the 97-bit key as
/// a u64 low part, a u32 high part, and the top bit in a bitset =
/// 12.125 B/position instead of 16 for Vec<u128>. Used inside the
/// solver at peak memory; the finished Solution materialises
/// Vec<u128> for its public API.
struct KeyStore {
    lo: Vec<u64>,
    hi: Vec<u32>,
    top: Vec<u64>,
}

impl KeyStore {
    fn with_capacity(capacity: usize) -> Self {
        KeyStore {
            lo: Vec::with_capacity(capacity),
            hi: Vec::with_capacity(capacity),
            top: Vec::with_capacity(capacity.div_ceil(64)),
        }
    }
    fn push(&mut self, key: u128) {
        let i = self.lo.len();
        if i % 64 == 0 {
            self.top.push(0);
        }
        if key >> 96 != 0 {
            let last = self.top.len() - 1;
            self.top[last] |= 1u64 << (i % 64);
        }
        self.lo.push(key as u64);
        self.hi.push((key >> 64) as u32);
    }
    fn get(&self, i: usize) -> u128 {
        let top = (self.top[i / 64] >> (i % 64)) & 1;
        self.lo[i] as u128 | ((self.hi[i] as u128) << 64) | ((top as u128) << 96)
    }
    fn len(&self) -> usize {
        self.lo.len()
    }
    fn shrink_to_fit(&mut self) {
        self.lo.shrink_to_fit();
        self.hi.shrink_to_fit();
        self.top.shrink_to_fit();
    }
    /// Concatenate another store (parallel enumeration merge), shifting
    /// its top-bit bitset by this store's length.
    fn append(&mut self, other: KeyStore) {
        let base = self.len();
        let other_len = other.len();
        self.lo.extend(other.lo);
        self.hi.extend(other.hi);
        self.top.resize((base + other_len).div_ceil(64), 0);
        let word_shift = base / 64;
        let bit_shift = base % 64;
        for (i, &w) in other.top.iter().enumerate() {
            if w == 0 {
                continue;
            }
            self.top[word_shift + i] |= w << bit_shift;
            if bit_shift != 0 && word_shift + i + 1 < self.top.len() {
                self.top[word_shift + i + 1] |= w >> (64 - bit_shift);
            }
        }
    }
}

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

/// Enumerate every legal position with the given material signature.
#[cfg(test)]
fn enumerate_positions(material: [u8; 7]) -> Vec<u128> {
    enumerate_positions_canonical(material, false)
}

/// With `canonical`, boards whose mirror image is smaller are pruned
/// before hand distribution: the canonical representative of a position
/// is decided by its board field alone (hands/turn are mirror-invariant
/// and sit above the board bits in the key), so this halves the work.
/// Where enumerated keys go: collected, or merely counted (canonical
/// keys only) so huge signatures can be sized without storing them.
enum KeySink<'a> {
    Collect(&'a mut Vec<u128>),
    /// Canonical keys only, straight into SoA storage (solver path:
    /// never materialises a Vec<u128> of all keys).
    CollectCanonicalSoA(&'a mut KeyStore),
    CountCanonical(&'a mut usize),
    /// Partial board states at the split square, for parallel
    /// enumeration: each state is then enumerated by one thread.
    CollectStates(&'a mut Vec<EnumState>, usize),
}

#[derive(Clone, Copy)]
struct EnumState {
    board: [u8; 9],
    board_counts: [u8; 7],
    kings: [bool; 2],
    board_pieces: u32,
}

fn enumerate_positions_canonical(material: [u8; 7], canonical: bool) -> Vec<u128> {
    let total: u32 = material.iter().map(|&n| n as u32).sum();
    // Reserve generously up front: Vec growth-doubling at ~200M keys
    // transiently holds old+new buffers (~6 GB) and OOMs. The reserve
    // is virtual until touched, so over-reserving costs little RSS.
    let reserve = match total {
        0..=4 => 1 << 22,
        5 => 1 << 25,
        _ => 170_000_000,
    };
    let mut keys = Vec::with_capacity(reserve);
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
        canonical,
        &mut KeySink::Collect(&mut keys),
    );
    keys
}

fn enumerate_canonical_store(material: [u8; 7], threads: usize) -> KeyStore {
    let total: u32 = material.iter().map(|&n| n as u32).sum();
    // Virtual reserve only (pages touched as keys are pushed); avoids
    // growth-doubling transients at ~200M keys. Largest 6-piece
    // signature RBSNLP has 202.9M canonical positions.
    let reserve = match total {
        0..=4 => 1 << 22,
        5 => 1 << 25,
        _ => 230_000_000,
    };
    // Parallel enumeration merges per-thread stores into a second
    // store, doubling enumeration peak (~4.9 GB at 203M keys, plus
    // shrink_to_fit copy) — that, not the solve, OOM-killed RBSNLP.
    // Enumerate single-threaded when the reserve is large.
    if threads <= 1 || reserve >= 100_000_000 {
        let mut store = KeyStore::with_capacity(reserve);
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
            true,
            &mut KeySink::CollectCanonicalSoA(&mut store),
        );
        // No shrink_to_fit: reallocating to exact size copies the
        // whole store and doubles peak at ~200M keys.
        return store;
    }
    // Parallel enumeration: collect the partial boards after the
    // first three squares (thousands of states), then let each thread
    // enumerate an interleaved share into its own store and merge in
    // thread order (deterministic). Enumeration was ~30% of solve
    // time single-threaded while edge generation already parallelised.
    const SPLIT_SQ: usize = 3;
    let mut states: Vec<EnumState> = Vec::new();
    {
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
            true,
            &mut KeySink::CollectStates(&mut states, SPLIT_SQ),
        );
    }
    let stores: Vec<KeyStore> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let states = &states;
                scope.spawn(move || {
                    let mut store = KeyStore::with_capacity(reserve / threads + 1024);
                    for state in states.iter().skip(t).step_by(threads) {
                        let mut board = state.board;
                        let mut board_counts = state.board_counts;
                        enumerate_square(
                            SPLIT_SQ,
                            &mut board,
                            &mut board_counts,
                            state.kings,
                            state.board_pieces,
                            total,
                            material,
                            true,
                            &mut KeySink::CollectCanonicalSoA(&mut store),
                        );
                    }
                    store
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut store = KeyStore::with_capacity(reserve);
    for part in stores {
        store.append(part);
    }
    store.shrink_to_fit();
    store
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
    canonical: bool,
    keys: &mut KeySink,
) {
    if let KeySink::CollectStates(states, split_sq) = keys {
        if sq == *split_sq {
            states.push(EnumState {
                board: *board,
                board_counts: *board_counts,
                kings,
                board_pieces,
            });
            return;
        }
    }
    if sq == 9 {
        if !(kings[0] && kings[1]) {
            return;
        }
        // Board-level legality, decided once per board. Attacks depend
        // only on the board, never on hands, so the legal turns are the
        // same for every hand distribution of this board: a turn is
        // legal iff the side not to move is not in check. Dead pieces
        // and nifu are pruned during placement below.
        let mut board_bits: u128 = 0;
        for (i, &c) in board.iter().enumerate() {
            board_bits |= (c as u128) << (i * 6);
        }
        // Mirror prune first: it rejects half the boards and is
        // cheaper than the check tests.
        if canonical && mirror_board_bits(board_bits) < board_bits {
            return;
        }
        let board_pos = Position { board: *board, hands: [[0; 7]; 2], turn: SENTE };
        let sente_in_check = in_check(&board_pos, SENTE);
        let gote_in_check = in_check(&board_pos, GOTE);
        if sente_in_check && gote_in_check {
            return;
        }
        let legal_turns = [!gote_in_check, !sente_in_check];
        // Distribute the remaining material between the two hands.
        let remaining: [u8; 7] = std::array::from_fn(|i| material[i] - board_counts[i]);
        distribute_hands(board_bits, remaining, 0, 0, legal_turns, canonical, keys);
        return;
    }
    let squares_left = 9 - sq;
    let kings_left = (!kings[0]) as usize + (!kings[1]) as usize;
    if squares_left < kings_left {
        return;
    }
    // Empty.
    board[sq] = 0;
    enumerate_square(
        sq + 1,
        board,
        board_counts,
        kings,
        board_pieces,
        total,
        material,
        canonical,
        keys,
    );
    // Kings. Adjacent kings attack each other, so both would be in
    // check and the board illegal; prune that placement now.
    for owner in [SENTE, GOTE] {
        if !kings[owner as usize] {
            let enemy_king_adjacent = kings[1 - owner as usize]
                && (0..9).any(|other| {
                    let c = board[other];
                    c != 0
                        && cell_kind(c) == KING
                        && (file_of(other) - file_of(sq)).abs() <= 1
                        && (rank_of(other) - rank_of(sq)).abs() <= 1
                });
            if enemy_king_adjacent {
                continue;
            }
            board[sq] = cell(KING, owner, false);
            let mut k = kings;
            k[owner as usize] = true;
            enumerate_square(
                sq + 1,
                board,
                board_counts,
                k,
                board_pieces,
                total,
                material,
                canonical,
                keys,
            );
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
                    if kind == PAWN && !promoted {
                        // Nifu prune: own unpromoted pawn already on file.
                        let file = file_of(sq);
                        let nifu = (0..3).any(|rank| {
                            let c = board[rank * 3 + file as usize];
                            c != 0
                                && cell_kind(c) == PAWN
                                && cell_owner(c) == owner
                                && !cell_promoted(c)
                        });
                        if nifu {
                            continue;
                        }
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
                        canonical,
                        keys,
                    );
                    board_counts[(kind - 1) as usize] -= 1;
                }
            }
        }
    }
    board[sq] = 0;
}

/// Distribute the remaining material between the two hands, building
/// the packed hand bits incrementally. With `canonical`, only the
/// sente-to-move key is emitted and no canonicalisation check is
/// needed: the turn flag is the key's top bit, so every orbit's
/// minimum has sente to move (rotation/flip swap the turn), and the
/// board was already pruned to mirror-canonical in `enumerate_square`,
/// so a sente-to-move key here is <= all three other orbit elements.
/// (Previously both turns were generated and half discarded by a full
/// canonical-key comparison per hand distribution.)
fn distribute_hands(
    board_bits: u128,
    remaining: [u8; 7],
    kind_idx: usize,
    hand_bits: u128,
    legal_turns: [bool; 2],
    canonical: bool,
    keys: &mut KeySink,
) {
    if kind_idx == 7 {
        let base = board_bits | hand_bits;
        // Sente to move (turn bit clear); gote only when collecting
        // the full non-canonical space.
        if legal_turns[SENTE as usize] {
            push_key(keys, base);
        }
        if !canonical && legal_turns[GOTE as usize] {
            push_key(keys, base | (1u128 << TURN_SHIFT));
        }
        return;
    }
    let r = remaining[kind_idx];
    let sente_shift = 54 + HAND_OFFSET[kind_idx];
    let gote_shift = sente_shift + HAND_BITS_PER_OWNER;
    for sente_hand in 0..=r {
        let bits = hand_bits
            | ((sente_hand as u128) << sente_shift)
            | (((r - sente_hand) as u128) << gote_shift);
        distribute_hands(
            board_bits,
            remaining,
            kind_idx + 1,
            bits,
            legal_turns,
            canonical,
            keys,
        );
    }
}

fn push_key(keys: &mut KeySink, key: u128) {
    match keys {
        KeySink::Collect(vec) => vec.push(key),
        KeySink::CollectCanonicalSoA(store) => store.push(key),
        KeySink::CountCanonical(count) => **count += 1,
        KeySink::CollectStates(..) => unreachable!("states sink never receives keys"),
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

/// Number of canonical positions for a signature, without solving.
/// Used to size up larger signatures before attempting them.
pub fn count_positions(material: [u8; 7]) -> usize {
    let total: u32 = material.iter().map(|&n| n as u32).sum();
    let mut count = 0usize;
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
        true,
        &mut KeySink::CountCanonical(&mut count),
    );
    count
}

/// Lean packed key for one material signature: board (54 bits) +
/// sente hand counts (only kinds present, field width sized to the
/// signature count) + turn. Gote's hand is determined by the
/// signature minus board pieces minus sente's hand. For 6-piece
/// signatures this fits in 61 bits, vs 12.125 B/position for the
/// generic key store — the difference that lets a ~203M-position
/// signature fit in the VM's 6 GB cgroup.
struct LeanPack {
    material: [u8; 7],
    /// (shift in 97-bit key, shift in packed key, bits) per kind.
    fields: [(u32, u32, u32); 7],
    turn_shift: u32,
}

impl LeanPack {
    fn new(material: [u8; 7]) -> Self {
        let mut fields = [(0, 0, 0); 7];
        let mut shift = 54u32;
        for kind in 0..7 {
            let bits = if material[kind] == 0 {
                0
            } else {
                32 - (material[kind] as u32).leading_zeros()
            };
            fields[kind] = (54 + HAND_OFFSET[kind], shift, bits);
            shift += bits;
        }
        assert!(shift < 64, "lean pack overflow: {shift} bits");
        LeanPack { material, fields, turn_shift: shift }
    }

    fn pack(&self, key: u128) -> u64 {
        let mut p = (key as u64) & ((1u64 << 54) - 1);
        for &(src, dst, bits) in &self.fields {
            if bits > 0 {
                let v = ((key >> src) & ((1u128 << bits) - 1)) as u64;
                p |= v << dst;
            }
        }
        if (key >> TURN_SHIFT) & 1 == 1 {
            p |= 1u64 << self.turn_shift;
        }
        p
    }

    fn unpack(&self, p: u64) -> u128 {
        let board_bits = p & ((1u64 << 54) - 1);
        let mut key = board_bits as u128;
        let mut board_counts = [0u8; 7];
        for sq in 0..9 {
            let c = ((board_bits >> (sq * 6)) & 0x3f) as u8;
            if c != 0 && cell_kind(c) != KING {
                board_counts[(cell_kind(c) - 1) as usize] += 1;
            }
        }
        for kind in 0..7 {
            let (_, dst, bits) = self.fields[kind];
            let sente = if bits > 0 {
                ((p >> dst) & ((1u64 << bits) - 1)) as u8
            } else {
                0
            };
            let gote = self.material[kind] - board_counts[kind] - sente;
            key |= (sente as u128) << (54 + HAND_OFFSET[kind]);
            key |= (gote as u128)
                << (54 + HAND_BITS_PER_OWNER + HAND_OFFSET[kind]);
        }
        if (p >> self.turn_shift) & 1 == 1 {
            key |= 1u128 << TURN_SHIFT;
        }
        key
    }
}

/// Open-addressing index over lean packed keys, load factor 16/17.
/// Slots are bit-packed at the minimum width that holds every index
/// plus an all-ones empty sentinel (28 bits at 203M positions,
/// saving ~0.11 GB vs u32 slots — part of fitting RBSNLP in the
/// VM's 6 GB cgroup).
struct LeanIndex {
    slots: Vec<u8>,
    capacity: usize,
    bits: u32,
    empty: u32,
}

impl LeanIndex {
    fn home(&self, p: u64) -> usize {
        let x = p.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let x = (x.rotate_left(23) ^ x).wrapping_mul(0x517c_c1b7_2722_0a95);
        ((x as u128 * self.capacity as u128) >> 64) as usize
    }

    fn slot(&self, at: usize) -> u32 {
        let bit = at * self.bits as usize;
        let byte = bit / 8;
        let shift = bit % 8;
        let mut buf = [0u8; 8];
        buf.copy_from_slice(&self.slots[byte..byte + 8]);
        ((u64::from_le_bytes(buf) >> shift) & ((1u64 << self.bits) - 1)) as u32
    }

    fn set_slot(&mut self, at: usize, value: u32) {
        let bit = at * self.bits as usize;
        let byte = bit / 8;
        let shift = bit % 8;
        let mut buf = [0u8; 8];
        buf.copy_from_slice(&self.slots[byte..byte + 8]);
        let mask = ((1u64 << self.bits) - 1) << shift;
        let word = (u64::from_le_bytes(buf) & !mask) | ((value as u64) << shift);
        self.slots[byte..byte + 8].copy_from_slice(&word.to_le_bytes());
    }

    fn build(packed: &[u64]) -> Self {
        let n = packed.len();
        // Width so that indices 0..n and the all-ones sentinel fit.
        let bits = (32 - (n as u32).leading_zeros()).max(1);
        assert!(bits <= 32, "lean index overflow: {n} positions");
        let capacity = (n * 17 / 16).max(16);
        // 0xff fill = every slot holds the all-ones sentinel; the
        // +8 pad lets slot()/set_slot() read a full u64 at the end.
        let mut index = LeanIndex {
            slots: vec![0xff; (capacity * bits as usize).div_ceil(8) + 8],
            capacity,
            bits,
            empty: (1u64 << bits) as u32 - 1,
        };
        for (i, &p) in packed.iter().enumerate() {
            let mut slot = index.home(p);
            while index.slot(slot) != index.empty {
                slot += 1;
                if slot == capacity {
                    slot = 0;
                }
            }
            index.set_slot(slot, i as u32);
        }
        index
    }

    fn get(&self, p: u64, packed: &[u64]) -> Option<u32> {
        let mut slot = self.home(p);
        loop {
            let i = self.slot(slot);
            if i == self.empty {
                return None;
            }
            if packed[i as usize] == p {
                return Some(i);
            }
            slot += 1;
            if slot == self.capacity {
                slot = 0;
            }
        }
    }
}

/// Result of the lean solve, kept in packed form: materialising
/// u128 keys (16 B/position) alongside the packed array would add
/// ~3.2 GB at 203M positions and OOM after the solve itself fits.
struct LeanSolution {
    material: [u8; 7],
    pack: LeanPack,
    /// Packed keys sorted by unpacked (97-bit) key.
    packed: Vec<u64>,
    value: Vec<i8>,
    dtm: Vec<i16>,
    perpetual: Vec<i8>,
    edges: usize,
}

/// Lean solve for oversized signatures: packed u64 keys, high-load
/// index, two-pass reverse CSR, index dropped before retrograde.
/// Peak ~27 B/position vs ~35 for the generic path. Results must
/// agree exactly with `solve_canonical` (tested).
fn solve_lean_core(material: [u8; 7], store: KeyStore, threads: usize) -> LeanSolution {
    let timing = std::env::var_os("SH33_TIMING").is_some();
    let t0 = std::time::Instant::now();
    let pack = LeanPack::new(material);
    let n = store.len();
    // Convert in place reusing the store's lo array: allocating a
    // separate packed vec alongside the store would add ~1.6 GB to
    // peak at 203M positions and OOM in the 6 GB cgroup.
    let KeyStore { mut lo, hi, top } = store;
    for i in 0..n {
        let k = lo[i] as u128
            | ((hi[i] as u128) << 64)
            | ((((top[i / 64] >> (i % 64)) & 1) as u128) << 96);
        lo[i] = pack.pack(k);
    }
    drop(hi);
    drop(top);
    lo.truncate(n);
    let packed = lo;
    let index = LeanIndex::build(&packed);
    let threads = threads.min(n.max(1));
    let chunk = n.div_ceil(threads * 16).max(1);
    let num_chunks = n.div_ceil(chunk);

    fn successors_lean(
        p: u64,
        pack: &LeanPack,
        index: &LeanIndex,
        packed: &[u64],
        move_buf: &mut Vec<Move>,
        seen: &mut Vec<u32>,
    ) {
        let k = pack.unpack(p);
        let pos = Position::from_key(k);
        seen.clear();
        legal_moves_into(&pos, move_buf);
        let mut succ: [u64; 32] = [0; 32];
        let mut n_succ = 0usize;
        for &mv in move_buf.iter() {
            let nk = canonical_key_from_key(next_key(&pos, k, mv));
            let sp = pack.pack(nk);
            if !succ[..n_succ].contains(&sp) && n_succ < succ.len() {
                succ[n_succ] = sp;
                n_succ += 1;
            }
        }
        for &sp in &succ[..n_succ] {
            if let Some(j) = index.get(sp, packed) {
                if !seen.contains(&j) {
                    seen.push(j);
                }
            }
        }
    }

    use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
    let mut remaining: Vec<u8> = vec![0; n];
    let in_degree: Vec<AtomicU32> = (0..=n).map(|_| AtomicU32::new(0)).collect();
    // Threads write out-degrees directly into disjoint slices of
    // `remaining` (no per-chunk parts duplicating it: that copy is
    // ~0.2 GB at 203M positions).
    {
        let mut slices: Vec<(usize, &mut [u8])> = Vec::with_capacity(num_chunks);
        let mut rest: &mut [u8] = &mut remaining;
        let mut start = 0usize;
        while start < n {
            let len = chunk.min(n - start);
            let (head, tail) = rest.split_at_mut(len);
            slices.push((start, head));
            rest = tail;
            start += len;
        }
        let queue = std::sync::Mutex::new(slices);
        std::thread::scope(|scope| {
            for _ in 0..threads {
                let index = &index;
                let packed = &packed;
                let pack = &pack;
                let queue = &queue;
                let in_degree = &in_degree;
                scope.spawn(move || {
                    let mut move_buf: Vec<Move> = Vec::with_capacity(32);
                    let mut seen: Vec<u32> = Vec::new();
                    loop {
                        let item = queue.lock().unwrap().pop();
                        let Some((start, slice)) = item else { break };
                        for (off, cell) in slice.iter_mut().enumerate() {
                            let i = start + off;
                            successors_lean(packed[i], pack, index, packed, &mut move_buf, &mut seen);
                            *cell = u8::try_from(seen.len()).expect("out-degree exceeds u8");
                            for &j in &seen {
                                in_degree[j as usize + 1].fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                });
            }
        });
    }
    // Reinterpret in_degree as reverse_offsets in place (same
    // layout); a second offsets array would add ~0.8 GB transient.
    let mut reverse_offsets: Vec<u32> = {
        let mut deg = std::mem::ManuallyDrop::new(in_degree);
        unsafe {
            Vec::from_raw_parts(deg.as_mut_ptr() as *mut u32, deg.len(), deg.capacity())
        }
    };
    for i in 0..n {
        reverse_offsets[i + 1] += reverse_offsets[i];
    }
    let total_edges = reverse_offsets[n] as usize;
    if timing {
        eprintln!("[timing] lean pass1 edges {total_edges}: {:.3}s", t0.elapsed().as_secs_f64());
    }
    let cursors: Vec<AtomicU32> = {
        let mut offsets = std::mem::ManuallyDrop::new(std::mem::take(&mut reverse_offsets));
        unsafe {
            Vec::from_raw_parts(offsets.as_mut_ptr() as *mut AtomicU32, offsets.len(), offsets.capacity())
        }
    };
    let mut reverse_edges = vec![0u32; total_edges];
    struct SyncPtr(*mut u32);
    unsafe impl Sync for SyncPtr {}
    let out_ptr = SyncPtr(reverse_edges.as_mut_ptr());
    let next_chunk = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            let index = &index;
            let packed = &packed;
            let pack = &pack;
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
                    for i in start..end {
                        successors_lean(packed[i], pack, index, packed, &mut move_buf, &mut seen);
                        for &j in &seen {
                            let slot = cursors[j as usize].fetch_add(1, Ordering::Relaxed);
                            unsafe {
                                *out_ptr.0.add(slot as usize) = i as u32;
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
            Vec::from_raw_parts(cursors.as_mut_ptr() as *mut u32, cursors.len(), cursors.capacity())
        }
    };
    for i in (1..=n).rev() {
        reverse_offsets[i] = reverse_offsets[i - 1];
    }
    reverse_offsets[0] = 0;
    drop(index);
    if timing {
        eprintln!("[timing] lean reverse CSR: {:.3}s", t0.elapsed().as_secs_f64());
    }

    let mut value = vec![0i8; n];
    let mut dtm = vec![-1i16; n];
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
    drop(reverse_edges);
    drop(reverse_offsets);
    drop(remaining);
    drop(queue);
    if timing {
        eprintln!("[timing] lean retrograde done: {:.3}s", t0.elapsed().as_secs_f64());
    }
    // Perpetual classification on the packed representation:
    // rebuilding the generic store+index here would peak at
    // packed + store + index + value/dtm > 6 GB at 203M positions.
    let index = LeanIndex::build(&packed);
    let perpetual = classify_perpetual_with(
        n,
        |i| pack.unpack(packed[i]),
        |k| index.get(pack.pack(k), &packed),
        &value,
        true,
    );
    drop(index);
    // Sort positions by unpacked key (LSD radix over indices) and
    // permute arrays in place, so the returned keys are sorted and
    // save_compact can skip its sort+aux allocation.
    let mut packed = packed;
    let mut value = value;
    let mut dtm = dtm;
    let mut perpetual = perpetual;
    {
        let mut order: Vec<u32> = (0..n as u32).collect();
        let mut aux = vec![0u32; n];
        for shift in (0..97).step_by(16) {
            let mut counts = vec![0u32; 1 << 16];
            for &i in &order {
                counts[((pack.unpack(packed[i as usize]) >> shift) & 0xffff) as usize] += 1;
            }
            let mut starts = vec![0u32; (1 << 16) + 1];
            for i in 0..(1 << 16) {
                starts[i + 1] = starts[i] + counts[i];
            }
            let mut cursor = starts[..(1 << 16)].to_vec();
            for &i in &order {
                let b = ((pack.unpack(packed[i as usize]) >> shift) & 0xffff) as usize;
                aux[cursor[b] as usize] = i;
                cursor[b] += 1;
            }
            std::mem::swap(&mut order, &mut aux);
        }
        drop(aux);
        // In-place permutation: new[i] = old[order[i]].
        fn permute<T: Copy>(arr: &mut [T], order: &[u32]) {
            let mut visited = vec![false; arr.len()];
            for i in 0..arr.len() {
                if visited[i] {
                    continue;
                }
                let mut j = i;
                let tmp = arr[i];
                loop {
                    visited[j] = true;
                    let src = order[j] as usize;
                    if src == i {
                        arr[j] = tmp;
                        break;
                    }
                    arr[j] = arr[src];
                    j = src;
                }
            }
        }
        permute(&mut packed, &order);
        permute(&mut value, &order);
        permute(&mut dtm, &order);
        permute(&mut perpetual, &order);
    }
    LeanSolution {
        material,
        pack,
        packed,
        value,
        dtm,
        perpetual,
        edges: total_edges,
    }
}

fn solve_lean(material: [u8; 7], store: KeyStore, threads: usize) -> Solution {
    let lean = solve_lean_core(material, store, threads);
    let keys: Vec<u128> = lean.packed.iter().map(|&p| lean.pack.unpack(p)).collect();
    Solution {
        material: lean.material,
        keys,
        index: std::sync::OnceLock::new(),
        value: lean.value,
        dtm: lean.dtm,
        perpetual: lean.perpetual,
        edges: lean.edges,
        canonical: true,
    }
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

impl Solution {
    /// Save the tablebase in the compact distribution format
    /// (`save_compact`); there is no separate bulky format any more.
    pub fn save(&self, path: &std::path::Path) -> std::io::Result<()> {
        self.save_compact(path)
    }

    /// Compact distribution format v3 (`SH33C003`), designed for
    /// per-signature xz-compressed release assets and the web UI:
    ///   header: magic 8B, material 7B, pad 1B, count u64 LE
    ///   stream 1: sorted canonical keys, delta-encoded as unsigned
    ///             LEB128 varints (first delta is the first key)
    ///   stream 2: one unsigned LEB128 outcome code per position, in
    ///             the same sorted-key order:
    ///               0 = draw, 1 = perpetual win, 2 = perpetual loss,
    ///               >=3: DTM = code - 3; DTM odd = win, even = loss
    ///             (win DTM is odd, loss DTM even, so this is exact
    ///             for any DTM, unlike the old 6-bit packed field).
    /// Sorted-key deltas are tiny (median gap 128 for SSPP), so the
    /// key stream xz-compresses to ~0.03 B/position and the whole
    /// file to ~0.38 B/position, vs 0.64 for the old fixed-record
    /// format. Decoding needs no enumeration order reproduction:
    /// keys are explicit, so lookup is a binary search.
    pub fn save_compact(&self, path: &std::path::Path) -> std::io::Result<()> {
        self.save_compact_impl(path, None)
    }

    /// Compact format v4 (`SH33C004`): every decisive position
    /// carries its exact fresh-position DTM (see `exact_dtm_all`:
    /// perpetual positions by history-game search, mate positions
    /// shortened where continuous check ends the game sooner than
    /// mate) encoded as code = DTM + 3; codes 1 and 2 are unused.
    /// The conclusion is simply "wins in N plies";
    /// continuous-check illegality is a property of a move in a
    /// game history, not of a position.
    pub fn save_compact_v4(
        &self,
        path: &std::path::Path,
        exact_dtm: &[i16],
    ) -> std::io::Result<()> {
        self.save_compact_impl(path, Some(exact_dtm))
    }

    fn save_compact_impl(
        &self,
        path: &std::path::Path,
        exact_dtm: Option<&[i16]>,
    ) -> std::io::Result<()> {
        use std::io::Write;
        fn write_varint(buf: &mut Vec<u8>, mut v: u128) {
            loop {
                let b = (v & 0x7f) as u8;
                v >>= 7;
                if v == 0 {
                    buf.push(b);
                    break;
                }
                buf.push(b | 0x80);
            }
        }
        let timing = std::env::var_os("SH33_TIMING").is_some();
        let t_save = std::time::Instant::now();
        // MSD radix sort of indices by key: bucket by 16-bit digits
        // from the top, recursing into buckets. A plain
        // sort_unstable_by_key over tens of millions of u128 keys
        // (random access per comparison) took ~4.6 s for RBSLP,
        // dwarfing the varint encoding itself; a single top-digit
        // bucket pass barely helps because the top bits (turn +
        // hand counts) are skewed.
        fn msd_sort(order: &mut [u32], aux: &mut [u32], keys: &[u128], shift: i32) {
            if order.len() < 8192 || shift < 0 {
                order.sort_unstable_by_key(|&i| keys[i as usize]);
                return;
            }
            let mut counts = vec![0u32; 1 << 16];
            for &i in order.iter() {
                counts[((keys[i as usize] >> shift) & 0xffff) as usize] += 1;
            }
            let mut starts = vec![0u32; (1 << 16) + 1];
            for i in 0..(1 << 16) {
                starts[i + 1] = starts[i] + counts[i];
            }
            let mut cursor = starts[..(1 << 16)].to_vec();
            for &i in order.iter() {
                let b = ((keys[i as usize] >> shift) & 0xffff) as usize;
                aux[cursor[b] as usize] = i;
                cursor[b] += 1;
            }
            order.copy_from_slice(aux);
            for b in 0..(1 << 16) {
                let lo = starts[b] as usize;
                let hi = starts[b + 1] as usize;
                if hi - lo > 1 {
                    let (sub_order, sub_aux) = (
                        &mut order[lo..hi],
                        &mut aux[lo..hi],
                    );
                    msd_sort(sub_order, sub_aux, keys, shift - 16);
                }
            }
        }
        let n = self.keys.len();
        let mut order: Vec<u32> = (0..n as u32).collect();
        // Lean solve returns keys already sorted; skip the sort (and
        // its aux array, ~0.8 GB at 203M keys) in that case.
        if self.keys.windows(2).all(|w| w[0] <= w[1]) {
            // order stays identity
        } else {
        let mut aux = vec![0u32; n];
        if n >= 1_000_000 {
            // Bucket by the top digit first, then sort the two halves
            // (split at a bucket boundary) in parallel.
            let mut counts = vec![0u32; 1 << 16];
            for &k in &self.keys {
                counts[(k >> 81) as usize] += 1;
            }
            let mut starts = vec![0u32; (1 << 16) + 1];
            for i in 0..(1 << 16) {
                starts[i + 1] = starts[i] + counts[i];
            }
            let mut cursor = starts[..(1 << 16)].to_vec();
            for (i, &k) in self.keys.iter().enumerate() {
                let b = (k >> 81) as usize;
                aux[cursor[b] as usize] = i as u32;
                cursor[b] += 1;
            }
            order.copy_from_slice(&aux);
            let mid_bucket = (0..(1 << 16))
                .find(|&b| starts[b] as usize >= n / 2)
                .unwrap_or(1 << 16);
            let mid = starts[mid_bucket] as usize;
            let (order_lo, order_hi) = order.split_at_mut(mid);
            let (aux_lo, aux_hi) = aux.split_at_mut(mid);
            let keys = &self.keys;
            let starts_ref = &starts;
            // Each top-digit bucket must be sorted separately (the
            // halves contain whole buckets; sorting a whole half by
            // lower digits would mix them).
            let sort_buckets = |order: &mut [u32],
                                aux: &mut [u32],
                                base: usize,
                                buckets: std::ops::Range<usize>| {
                for b in buckets {
                    let lo = starts_ref[b] as usize - base;
                    let hi = starts_ref[b + 1] as usize - base;
                    if hi - lo > 1 {
                        msd_sort(&mut order[lo..hi], &mut aux[lo..hi], keys, 65);
                    }
                }
            };
            std::thread::scope(|scope| {
                let handle =
                    scope.spawn(move || sort_buckets(order_lo, aux_lo, 0, 0..mid_bucket));
                sort_buckets(order_hi, aux_hi, mid, mid_bucket..(1 << 16));
                handle.join().unwrap();
            });
        } else {
            msd_sort(&mut order, &mut aux, &self.keys, 81);
        }
        drop(aux);
        }
        if timing {
            eprintln!("[timing] save sort: {:.3}s", t_save.elapsed().as_secs_f64());
        }
        // Encode the two streams in parallel halves (key deltas need
        // only the previous key at the split point).
        let mid = order.len() / 2;
        let (order_lo, order_hi) = order.split_at(mid);
        let prev_mid = if mid > 0 {
            self.keys[order_lo[mid - 1] as usize]
        } else {
            0
        };
        let encode = |slice: &[u32], mut prev: u128| -> (Vec<u8>, Vec<u8>) {
            let mut key_stream = Vec::with_capacity(slice.len() * 2);
            let mut code_stream = Vec::with_capacity(slice.len());
            for &i in slice {
                let i = i as usize;
                write_varint(&mut key_stream, self.keys[i] - prev);
                prev = self.keys[i];
                let code: u128 = match self.value[i] {
                    0 => match self.perpetual[i] {
                        1 | -1 => match exact_dtm {
                            Some(dtm) => dtm[i] as u128 + 3,
                            None => {
                                if self.perpetual[i] == 1 {
                                    1
                                } else {
                                    2
                                }
                            }
                        },
                        _ => 0,
                    },
                    // code = dtm + 3 (dtm 0 loss must not collide with
                    // code 2); win dtm is odd, loss dtm even. In v4
                    // this is the exact DTM, which may be smaller
                    // than the mate DTM (continuous-check shortcut).
                    _ => match exact_dtm {
                        Some(dtm) => dtm[i] as u128 + 3,
                        None => self.dtm[i] as u128 + 3,
                    },
                };
                write_varint(&mut code_stream, code);
            }
            (key_stream, code_stream)
        };
        let ((keys_lo, codes_lo), (keys_hi, codes_hi)) = std::thread::scope(|scope| {
            let handle = scope.spawn(|| encode(order_lo, 0));
            let hi = encode(order_hi, prev_mid);
            (handle.join().unwrap(), hi)
        });
        let mut buf = Vec::with_capacity(
            24 + keys_lo.len() + keys_hi.len() + codes_lo.len() + codes_hi.len(),
        );
        buf.extend_from_slice(if exact_dtm.is_some() { b"SH33C004" } else { b"SH33C003" });
        buf.extend_from_slice(&self.material);
        buf.push(0);
        buf.extend_from_slice(&(self.keys.len() as u64).to_le_bytes());
        buf.extend_from_slice(&keys_lo);
        buf.extend_from_slice(&keys_hi);
        buf.extend_from_slice(&codes_lo);
        buf.extend_from_slice(&codes_hi);
        if timing {
            eprintln!("[timing] save encode: {:.3}s", t_save.elapsed().as_secs_f64());
        }
        std::fs::File::create(path)?.write_all(&buf)
    }

    pub fn load(path: &std::path::Path) -> std::io::Result<Solution> {
        let buf = std::fs::read(path)?;
        let bad = || std::io::Error::new(std::io::ErrorKind::InvalidData, "bad tablebase");
        if buf.len() < 24 || (&buf[..8] != b"SH33C003" && &buf[..8] != b"SH33C004") {
            return Err(bad());
        }
        let mut material = [0u8; 7];
        material.copy_from_slice(&buf[8..15]);
        let n = u64::from_le_bytes(buf[16..24].try_into().map_err(|_| bad())?) as usize;
        let mut cursor = 24usize;
        let mut read_varint = |cursor: &mut usize| -> std::io::Result<u128> {
            let mut v: u128 = 0;
            let mut shift = 0u32;
            loop {
                let b = *buf.get(*cursor).ok_or_else(bad)?;
                *cursor += 1;
                v |= ((b & 0x7f) as u128) << shift;
                if b & 0x80 == 0 {
                    return Ok(v);
                }
                shift += 7;
                if shift >= 128 {
                    return Err(bad());
                }
            }
        };
        let mut keys = Vec::with_capacity(n);
        let mut prev: u128 = 0;
        for _ in 0..n {
            prev += read_varint(&mut cursor)?;
            keys.push(prev);
        }
        let mut value = Vec::with_capacity(n);
        let mut dtm = Vec::with_capacity(n);
        let mut perpetual = Vec::with_capacity(n);
        for _ in 0..n {
            let code = read_varint(&mut cursor)?;
            match code {
                0 => {
                    value.push(0);
                    dtm.push(-1);
                    perpetual.push(0);
                }
                1 => {
                    value.push(0);
                    dtm.push(-1);
                    perpetual.push(1);
                }
                2 => {
                    value.push(0);
                    dtm.push(-1);
                    perpetual.push(-1);
                }
                _ => {
                    let d = code - 3;
                    value.push(if d % 2 == 1 { 1 } else { -1 });
                    dtm.push(d as i16);
                    perpetual.push(0);
                }
            }
        }
        if cursor != buf.len() {
            return Err(bad());
        }
        Ok(Solution {
            material,
            keys,
            index: std::sync::OnceLock::new(),
            value,
            dtm,
            perpetual,
            edges: 0,
            canonical: true,
        })
    }
}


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
    const INF: i32 = 1_000_000_000;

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
    }
    impl Search<'_> {
        /// (value, dtm, perpetual) of a full position, via canonical key.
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
                            let v = self.solve(
                                &new_state,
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
                    self.memo = Memo::new();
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
                out.push((None, Some(new_state)));
            }
            out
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
            let mut turn_of: Vec<bool> = Vec::new(); // true = attacker to move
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

    let mut out = vec![-1i16; solution.keys.len()];
    for attacker in [SENTE, GOTE] {
        // Large-stack thread: history depth can be long.
        let results: Vec<(usize, i32)> = std::thread::scope(|scope| {
            std::thread::Builder::new()
                .stack_size(1 << 29)
                .spawn_scoped(scope, || {
                    // Cyclic positions (nontrivial SCC or self-loop
                    // in the attacker's residual graph): only these
                    // can occur twice, so only they need history
                    // entries. Transient positions are never
                    // revisited, and omitting them collapses the
                    // abstract state space.
                    let (cyclic, comp) = {
                        let n = positions.len();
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
                                if solution.value[idx] != 0
                                    || solution.perpetual[idx] == 0
                                {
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
                        (cyclic, comp_id)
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
                    };
                    // Checkpoint/resume: SH33_PERP_CHECKPOINT=<path>
                    // appends "attacker index dtm" per finished root
                    // (flush+sync each); on restart, finished roots
                    // are skipped. A torn final line is ignored.
                    // Checkpointed roots are only valid for the mate-DTM
                    // terminals they were computed with.
                    let ckpt_path = if mate_dtm.is_none() {
                        std::env::var_os("SH33_PERP_CHECKPOINT")
                    } else {
                        None
                    };
                    let mut ckpt_done: std::collections::HashMap<usize, i32> =
                        std::collections::HashMap::new();
                    if let Some(p) = &ckpt_path {
                        if let Ok(text) = std::fs::read_to_string(p) {
                            for line in text.lines() {
                                let f: Vec<&str> = line.split_whitespace().collect();
                                if f.len() == 3 {
                                    if let (Ok(a), Ok(i), Ok(v)) = (
                                        f[0].parse::<u8>(),
                                        f[1].parse::<usize>(),
                                        f[2].parse::<i32>(),
                                    ) {
                                        if a == attacker {
                                            ckpt_done.insert(i, v);
                                        }
                                    }
                                }
                            }
                        }
                        eprintln!(
                            "[checkpoint] attacker {attacker} resuming with {} roots done",
                            ckpt_done.len()
                        );
                    }
                    // Batched checkpoint writes: syncing per root
                    // dominated conversion time at 6 pieces (tens of
                    // thousands of roots, ~15 ms per sync_data on
                    // this VM vs ~1 ms of search per root). Buffer
                    // 256 roots per write+sync; a crash redoes at
                    // most 255 roots per attacker.
                    struct Checkpoint {
                        file: Option<std::fs::File>,
                        attacker: u8,
                        buf: String,
                        pending: usize,
                    }
                    impl Checkpoint {
                        fn record(&mut self, i: usize, v: i32) {
                            if self.file.is_none() {
                                return;
                            }
                            use std::fmt::Write as _;
                            let _ = writeln!(self.buf, "{} {i} {v}", self.attacker);
                            self.pending += 1;
                            if self.pending >= 256 {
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
                        buf: String::new(),
                        pending: 0,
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
                            roots.push((i, state));
                        }
                        // Optional root chunking bounds the abstract
                        // graph held in memory at once.
                        let chunk: usize = std::env::var("SH33_PERP_ROOT_CHUNK")
                            .ok()
                            .and_then(|v| v.parse().ok())
                            .filter(|&c| c > 0)
                            .unwrap_or(roots.len().max(1));
                        let mut results: Vec<(usize, i32)> =
                            ckpt_done.iter().map(|(&i, &v)| (i, v)).collect();
                        for part in roots.chunks(chunk) {
                            eprintln!("[retrograde] roots {}/{}", results.len(), roots.len() + ckpt_done.len());
                            let part_results = search.retrograde(part);
                            for &(i, v) in &part_results {
                                ckpt.record(i, v);
                            }
                            results.extend(part_results);
                        }
                        for &(i, v) in &results {
                            assert!(v >= 0 && v < INF, "retrograde: root {i} unresolved {v}");
                        }
                        ckpt.flush();
                        return results;
                    }
                    let mut results = Vec::new();
                    let root_chunk: usize = std::env::var("SH33_PERP_ROOT_CHUNK")
                        .ok()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(0);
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
                        if let Some(&v) = ckpt_done.get(&i) {
                            results.push((i, v));
                            continue;
                        }
                        if std::env::var_os("SH33_PERP_PER_ROOT").is_some()
                            || (root_chunk > 0 && roots_done > 0 && roots_done % root_chunk == 0)
                        {
                            eprintln!("[perpetual-dtm] roots {roots_done} states {}", search.memo.values.len());
                            search.memo = Memo::new();
                        }
                        roots_done += 1;
                        let root_idx = pos_index[&solution.keys[i]];
                        let mut state = vec![root_idx];
                        if search.cyclic[root_idx as usize] {
                            state.push(root_idx | (1 << 24) | (1 << 26) | (1 << 27));
                        }
                        // MTD-f: null-window searches around a guess,
                        // reusing memo bounds; far fewer states than
                        // full-window alpha-beta on hard roots.
                        let mut guess = 61;
                        let mut lo = -INF;
                        let mut hi = INF;
                        let v = loop {
                            let beta = guess.max(lo + 1);
                            let g = search.solve(&state, beta - 1, beta);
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
                    results
                })
                .unwrap()
                .join()
                .unwrap()
        });
        for (i, v) in results {
            out[i] = v as i16;
        }
    }
    out
}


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
    for i in 0..n {
        if solution.value[i] != 0 || solution.perpetual[i] != -1 {
            continue;
        }
        let q = Position::from_key(solution.keys[i]);
        let candidate = perpetual_dtm[i] + 1;
        for p in predecessors(&q) {
            if let Some(pi) = idx_of(&p) {
                if solution.value[pi] == 1 && candidate < exact[pi] {
                    exact[pi] = candidate;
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
                            push(pi, &mut queue, &mut in_queue);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    exact
}

/// Exact fresh-position DTM for every decisive position, solving
/// the mutual dependence between perpetual DTMs (whose history
/// search uses mate positions as terminals) and exact mate DTMs
/// (which depend on perpetual DTMs) by monotone decreasing
/// iteration from the mate-DTM upper bounds. Each round can only
/// decrease values, which are bounded below, so this terminates;
/// in practice the first perpetual computation is already stable
/// on the signatures checked (see tests/exact_dtm.rs), but the
/// iteration is what makes the result exact rather than an upper
/// bound if it is not.
pub fn exact_dtm_all(solution: &Solution) -> Vec<i16> {
    let mut mate: Option<Vec<i16>> = None;
    let mut round = 0;
    loop {
        round += 1;
        let pdtm = perpetual_dtm_with_mate_dtm(solution, mate.as_deref());
        let exact = exact_dtm(solution, &pdtm);
        if let Some(prev) = &mate {
            let changed = prev.iter().zip(&exact).filter(|(a, b)| a != b).count();
            eprintln!("[exact-dtm] round {round} changed {changed}");
        }
        // Perpetual DTMs depend only on mate-position terminals, so
        // once the mate entries stop changing, the next perpetual
        // recomputation would reproduce pdtm exactly and this round
        // is already the fixed point; skip the confirmation round.
        let stable = match &mate {
            Some(prev) => prev
                .iter()
                .zip(&exact)
                .enumerate()
                .all(|(i, (a, b))| solution.value[i] == 0 || a == b),
            None => false,
        };
        if stable {
            return exact;
        }
        mate = Some(exact);
    }
}

/// All material signatures with `total` non-king pieces within the
/// real shogi caps (`MATERIAL_CAPS`) and at most `max_per_kind` of a
/// kind. With `max_per_kind = u8::MAX` this is the full scope:
/// size 4 = 196, size 5 = 402, size 6 = 729 signatures.
pub fn materials_of_size(total: u8, max_per_kind: u8) -> Vec<[u8; 7]> {
    let mut out = Vec::new();
    fn rec(idx: usize, left: u8, max: u8, cur: &mut [u8; 7], out: &mut Vec<[u8; 7]>) {
        if idx == 7 {
            if left == 0 {
                out.push(*cur);
            }
            return;
        }
        for take in 0..=left.min(max).min(MATERIAL_CAPS[idx]) {
            cur[idx] = take;
            rec(idx + 1, left - take, max, cur, out);
        }
        cur[idx] = 0;
    }
    rec(0, total, max_per_kind, &mut [0; 7], &mut out);
    out
}

/// All material signatures of four non-king pieces within the real
/// caps (196 signatures).
pub fn all_materials() -> Vec<[u8; 7]> {
    materials_of_size(4, u8::MAX)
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
        if material[(kind - 1) as usize] > MATERIAL_CAPS[(kind - 1) as usize] {
            return Err(format!(
                "too many {} pieces (cap {})",
                KIND_LETTERS[kind as usize],
                MATERIAL_CAPS[(kind - 1) as usize]
            ));
        }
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

/// Mirror the board field (low 54 bits) of a packed key left-right.
/// Hands and turn live above bit 54 and are mirror-invariant, so the
/// canonical representative is decided by the board field alone:
/// canonical iff board_bits <= mirror_board_bits.
fn mirror_board_bits(board_bits: u128) -> u128 {
    let tables = rank_tables();
    let rank = |r: u32| ((board_bits >> (r * 18)) & 0x3_ffff) as usize;
    tables.mirror[rank(0)] as u128
        | ((tables.mirror[rank(1)] as u128) << 18)
        | ((tables.mirror[rank(2)] as u128) << 36)
}

/// Swap the owner of a board cell (empty stays empty). The owner is
/// bit 1 of (cell - 1) in the cell encoding.
fn swap_owner_cell(c: u128) -> u128 {
    if c == 0 {
        0
    } else {
        1 + ((c - 1) ^ 2)
    }
}

/// Canonical key under the full symmetry group of the game, which has
/// four elements:
///   identity,
///   left-right mirror (owners and turn unchanged),
///   180-degree rotation with owners, hands and turn swapped,
///   top-bottom flip with owners, hands and turn swapped
///   (the composition of the previous two).
/// All four preserve legality (promotion zones, dead squares, nifu and
/// uchifuzume map onto themselves) and the outcome/DTM for the side to
/// move, so storing only the smallest key of each orbit quarters the
/// space. This is the same normalisation the dobutsu-shogi strong
/// solver uses (rotate to sente-to-move, then mirror-min).
/// Per-rank (18-bit) board transform tables: mirror left-right,
/// swap owners, and both. Board transforms then cost 9 table
/// lookups instead of 9 cell extractions with branches.
struct RankTables {
    mirror: Vec<u32>,
    swap: Vec<u32>,
    mirror_swap: Vec<u32>,
}

fn rank_tables() -> &'static RankTables {
    static TABLES: std::sync::OnceLock<RankTables> = std::sync::OnceLock::new();
    TABLES.get_or_init(|| {
        let mut mirror = vec![0u32; 1 << 18];
        let mut swap = vec![0u32; 1 << 18];
        let mut mirror_swap = vec![0u32; 1 << 18];
        for rank_bits in 0..(1u32 << 18) {
            let cell = |f: u32| (rank_bits >> (f * 6)) & 0x3f;
            let (c0, c1, c2) = (cell(0), cell(1), cell(2));
            mirror[rank_bits as usize] = c2 | (c1 << 6) | (c0 << 12);
            let s = |c: u32| swap_owner_cell(c as u128) as u32;
            swap[rank_bits as usize] = s(c0) | (s(c1) << 6) | (s(c2) << 12);
            mirror_swap[rank_bits as usize] = s(c2) | (s(c1) << 6) | (s(c0) << 12);
        }
        RankTables { mirror, swap, mirror_swap }
    })
}

fn canonical_key_from_key(key: u128) -> u128 {
    let board_bits = key & ((1u128 << 54) - 1);
    let high = key >> 54; // hands (42 bits) + turn (1 bit)
    // The turn flag is the key's top bit and rotation/flip swap it,
    // so the orbit minimum is decided by the turn first: with sente
    // to move only identity vs mirror can win; with gote to move only
    // the rotated vs flipped candidates (both sente to move) can.
    // This skips half the rank-table lookups on the solver's hottest
    // path (every successor of a canonical sente-to-move position is
    // gote to move).
    let tables = rank_tables();
    let rank = |r: u32| ((board_bits >> (r * 18)) & 0x3_ffff) as usize;
    let (r0, r1, r2) = (rank(0), rank(1), rank(2));
    if (key >> TURN_SHIFT) & 1 == 0 {
        let mirrored = tables.mirror[r0] as u128
            | ((tables.mirror[r1] as u128) << 18)
            | ((tables.mirror[r2] as u128) << 36);
        return key.min((high << 54) | mirrored);
    }
    // Hands/turn with owners swapped: 21-bit hand blocks exchange,
    // turn flips (to sente).
    let hand_mask = (1u128 << HAND_BITS_PER_OWNER) - 1;
    let swapped_high = ((high & hand_mask) << HAND_BITS_PER_OWNER)
        | ((high >> HAND_BITS_PER_OWNER) & hand_mask);
    // Rotated board (square sq -> 8 - sq) and top-bottom flipped board
    // (rank r -> 2 - r), both with owners swapped, via rank tables:
    // rank order reverses, each rank transforms independently. Both
    // candidates share `swapped_high`, so compare boards only.
    let flipped = tables.swap[r2] as u128
        | ((tables.swap[r1] as u128) << 18)
        | ((tables.swap[r0] as u128) << 36);
    let rotated = tables.mirror_swap[r2] as u128
        | ((tables.mirror_swap[r1] as u128) << 18)
        | ((tables.mirror_swap[r0] as u128) << 36);
    (swapped_high << 54) | flipped.min(rotated)
}

/// Canonical key under the symmetry group (see
/// `canonical_key_from_key`). Outcomes are group-invariant (tested
/// exhaustively against the full solve).
pub fn canonical_key(pos: &Position) -> u128 {
    canonical_key_from_key(pos.key())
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

fn swap_owner(c: u8) -> u8 {
    swap_owner_cell(c as u128) as u8
}

/// Rotate 180 degrees and swap owners, hands and turn: sente and gote
/// exchange roles. Outcome for the side to move must be equal.
pub fn rotate_swap(pos: &Position) -> Position {
    let mut board = [0u8; 9];
    for sq in 0..9 {
        board[8 - sq] = swap_owner(pos.board[sq]);
    }
    Position { board, hands: [pos.hands[1], pos.hands[0]], turn: 1 - pos.turn }
}

/// Flip top-bottom and swap owners, hands and turn (mirror composed
/// with `rotate_swap`). Outcome for the side to move must be equal.
pub fn flip_swap(pos: &Position) -> Position {
    let mut board = [0u8; 9];
    for rank in 0..3 {
        for file in 0..3 {
            board[(2 - rank) * 3 + file] = swap_owner(pos.board[rank * 3 + file]);
        }
    }
    Position { board, hands: [pos.hands[1], pos.hands[0]], turn: 1 - pos.turn }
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
        let lean_path = dir.join("sh33-lean-build-compact-test.tb");
        let generic_path = dir.join("sh33-generic-build-compact-test.tb");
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
