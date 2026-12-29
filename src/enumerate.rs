use crate::{
    cell, cell_kind, cell_owner, cell_promoted, file_of, in_check, is_dead_square,
    mirror_board_bits, promotable, rank_of, KeyStore, Position, GOTE, HAND_BITS_PER_OWNER,
    HAND_OFFSET, KING, PAWN, ROOK, SENTE, TURN_SHIFT,
};

/// Enumerate every legal position with the given material signature.
#[cfg(test)]
pub(crate) fn enumerate_positions(material: [u8; 7]) -> Vec<u128> {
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

pub(crate) fn enumerate_positions_canonical(material: [u8; 7], canonical: bool) -> Vec<u128> {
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

pub(crate) fn enumerate_canonical_store(material: [u8; 7], threads: usize) -> KeyStore {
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
