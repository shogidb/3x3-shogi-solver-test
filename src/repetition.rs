use crate::{GOTE, SENTE};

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
