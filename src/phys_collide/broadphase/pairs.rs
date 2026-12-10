//! Per-cell pair generation and sorted pair merging.

use super::types::{BodyAabb, BodyPair};

pub(super) fn add_pair(pairs: &mut Vec<BodyPair>, bodies: &[BodyAabb], first: u32, second: u32) {
    if first == second {
        return;
    }
    let first = &bodies[first as usize];
    let second = &bodies[second as usize];
    if first.body == second.body {
        return;
    }
    if first.aabb.overlaps(&second.aabb) {
        pairs.push(BodyPair::new(first.body, second.body));
    }
}

/// Generate the overlapping pairs inside one contiguous cell run.
///
/// Shared by the full build, the cached per-cell rebuild, and the uncached
/// direct path so all three produce byte-identical pair lists.
pub(super) fn generate_run_pairs(
    bodies: &[BodyAabb],
    run: &[([u32; 3], u32)],
    pairs: &mut Vec<BodyPair>,
) {
    for (offset, &(_, first)) in run.iter().enumerate() {
        for &(_, second) in &run[offset + 1..] {
            add_pair(pairs, bodies, first, second);
        }
    }
}

/// Merge two sorted, internally deduplicated pair lists into `out`, skipping
/// duplicates across the inputs. `BodyPair`'s derived order is identical to
/// `(a.value(), b.value())`, so the result matches a full sort + dedup.
pub(super) fn merge_pair_lists(left: &[BodyPair], right: &[BodyPair], out: &mut Vec<BodyPair>) {
    out.clear();
    let (mut i, mut j) = (0, 0);
    while i < left.len() && j < right.len() {
        match left[i].cmp(&right[j]) {
            std::cmp::Ordering::Less => {
                out.push(left[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                out.push(right[j]);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                out.push(left[i]);
                i += 1;
                j += 1;
            }
        }
    }
    out.extend_from_slice(&left[i..]);
    out.extend_from_slice(&right[j..]);
}
