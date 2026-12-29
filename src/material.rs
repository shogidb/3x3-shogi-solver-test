use crate::{KING, KIND_LETTERS, MATERIAL_CAPS, PAWN, ROOK};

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
