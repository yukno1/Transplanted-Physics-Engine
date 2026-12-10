//! Cell keying and the radix sort over `(cell, body index)` entries.

/// A body spanning more cells than this is handled by an O(n) fallback instead
/// of exploding the grid (matches the SDK's "large object" concern).
pub(super) const MAX_CELLS_PER_BODY: usize = 4096;

/// Sign-bias an `i32` cell coordinate so unsigned radix order matches `i32`
/// order (`u32::MAX` bias flips the sign bit).
pub(super) fn sign_bias(value: i32) -> u32 {
    (value as u32) ^ 0x8000_0000
}

/// Grid cell of a world coordinate.
pub(super) fn cell_coordinate(point: glam::Vec3A, cell_size: f32) -> (i32, i32, i32) {
    let coordinate = |value: f32| {
        let scaled = (value / cell_size).floor();
        scaled.clamp(i32::MIN as f32, i32::MAX as f32) as i32
    };
    (
        coordinate(point.x),
        coordinate(point.y),
        coordinate(point.z),
    )
}

/// Sort `entries` by their sign-biased `[u32; 3]` cell keys with an LSD radix:
/// components z' → y' → x' (most significant last), each 32-bit component in
/// four 8-bit stable counting-sort passes. Stable passes preserve lower-digit
/// order, so the result is exactly lexicographic tuple order and the candidate
/// pair set matches a comparison sort.
pub(super) fn radix_sort_entries(
    entries: &mut [([u32; 3], u32)],
    temp: &mut Vec<([u32; 3], u32)>,
    counts: &mut [usize; 256],
) {
    temp.clear();
    temp.resize(entries.len(), ([0; 3], 0));
    for component in [2, 1, 0] {
        for byte_shift in [0, 8, 16, 24] {
            *counts = [0; 256];
            for (key, _) in entries.iter() {
                counts[((key[component] >> byte_shift) & 0xFF) as usize] += 1;
            }
            let mut total = 0usize;
            for count in counts.iter_mut() {
                let bucket = *count;
                *count = total;
                total += bucket;
            }
            for (key, index) in entries.iter().copied() {
                let digit = ((key[component] >> byte_shift) & 0xFF) as usize;
                temp[counts[digit]] = (key, index);
                counts[digit] += 1;
            }
            entries.copy_from_slice(temp);
        }
    }
}
