use crate::{Position, HAND_BITS_PER_OWNER, TURN_SHIFT};

/// Mirror the board field (low 54 bits) of a packed key left-right.
/// Hands and turn live above bit 54 and are mirror-invariant, so the
/// canonical representative is decided by the board field alone:
/// canonical iff board_bits <= mirror_board_bits.
pub(crate) fn mirror_board_bits(board_bits: u128) -> u128 {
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

pub(crate) fn canonical_key_from_key(key: u128) -> u128 {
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
