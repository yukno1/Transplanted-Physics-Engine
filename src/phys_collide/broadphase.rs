//! Deterministic grid broad phase.
//!
//! Port of the grid layer of `hknpBroadPhase` (CsGrid / SIMD tree in the SDK).
//! Bodies are inserted into uniform grid cells derived from their world AABBs;
//! candidate pairs are produced per cell and deduplicated, so the result only
//! depends on the input order and the cell size.

use crate::base_math::Aabb;
use crate::phys_types::BodyId;

/// One body and its current world AABB (the broad phase input).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyAabb {
    /// Body identifier.
    pub body: BodyId,
    /// World-space AABB (typically `hknpBody::m_aabb`).
    pub aabb: Aabb,
}

impl BodyAabb {
    /// Construct a broad-phase entry.
    pub fn new(body: BodyId, aabb: Aabb) -> Self {
        Self { body, aabb }
    }
}

/// A candidate overlapping pair, ordered by id so `(a, b)` is canonical.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BodyPair {
    /// Lower id.
    pub a: BodyId,
    /// Higher id.
    pub b: BodyId,
}

impl BodyPair {
    /// Construct a canonical pair (`a <= b`).
    pub fn new(a: BodyId, b: BodyId) -> Self {
        if a <= b {
            Self { a, b }
        } else {
            Self { a: b, b: a }
        }
    }
}

/// Grid broad-phase configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BroadPhaseConfig {
    /// Uniform cell edge length in world units.
    pub cell_size: f32,
}

impl Default for BroadPhaseConfig {
    fn default() -> Self {
        Self { cell_size: 2.0 }
    }
}

impl BroadPhaseConfig {
    /// Construct a config with the given cell size.
    ///
    /// # Panics
    ///
    /// Panics in debug builds for a non-positive/non-finite cell size.
    pub fn with_cell_size(cell_size: f32) -> Self {
        debug_assert!(
            cell_size > 0.0 && cell_size.is_finite(),
            "invalid broad-phase cell size"
        );
        Self { cell_size }
    }
}

/// Uniform-grid broad phase (`hknpBroadPhase` grid subset).
#[derive(Clone, Debug, Default)]
pub struct BroadPhase {
    config: BroadPhaseConfig,
}

/// A body spanning more cells than this is handled by an O(n) fallback instead
/// of exploding the grid (matches the SDK's "large object" concern).
const MAX_CELLS_PER_BODY: usize = 4096;

/// Flat buffers reused between broad-phase runs so repeated steps (e.g. every
/// `World::step`) do not re-allocate per grid cell. Kept outside [`BroadPhase`]
/// so the phase itself stays stateless and cloneable.
///
/// The scratch also caches the result of the last run: when called again with
/// the same cell size and per-slot `(BodyId, Aabb)` inputs, the cached pair
/// list is returned without rebuilding. This makes a `World::step` over a
/// fully settled (sleeping) scene pay only an O(n) input comparison.
#[derive(Clone, Debug)]
pub struct BroadPhaseScratch {
    /// Flat `(cell, body index)` entries, radix-sorted per run. Cell
    /// components are stored sign-biased (`i32 as u32 ^ 0x8000_0000`), which
    /// preserves `i32` order so unsigned radix passes match tuple ordering.
    entries: Vec<([u32; 3], u32)>,
    /// Swap buffer for the stable counting-sort passes.
    temp: Vec<([u32; 3], u32)>,
    /// Histogram for the current counting-sort pass.
    counts: [usize; 256],
    /// Oversized bodies handled by the linear-scan fallback.
    large: Vec<u32>,
    /// Candidate pairs, canonically sorted at the end of the run.
    pairs: Vec<BodyPair>,
    /// Cell size the cached state was built with (`0.0` = nothing cached).
    /// A different cell size invalidates the cache.
    cached_cell_size: f32,
    /// Per-slot snapshot of the last run's inputs. A slot matches when both
    /// the `BodyId` and the `Aabb` are bit-identical; any difference (including
    /// a different body occupying the same slot) triggers a rebuild.
    cached_inputs: Vec<(BodyId, Aabb)>,
}

impl Default for BroadPhaseScratch {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            temp: Vec::new(),
            counts: [0; 256],
            large: Vec::new(),
            pairs: Vec::new(),
            cached_cell_size: 0.0,
            cached_inputs: Vec::new(),
        }
    }
}

/// Sign-bias an `i32` cell coordinate so unsigned radix order matches `i32`
/// order (`u32::MAX` bias flips the sign bit).
fn sign_bias(value: i32) -> u32 {
    (value as u32) ^ 0x8000_0000
}

/// Sort `entries` by their sign-biased `[u32; 3]` cell keys with an LSD radix:
/// components z' → y' → x' (most significant last), each 32-bit component in
/// four 8-bit stable counting-sort passes. Stable passes preserve lower-digit
/// order, so the result is exactly lexicographic tuple order and the candidate
/// pair set matches a comparison sort.
fn radix_sort_entries(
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

impl BroadPhase {
    /// Construct a broad phase with the given config.
    pub fn new(config: BroadPhaseConfig) -> Self {
        Self { config }
    }

    /// Current config.
    pub fn config(&self) -> BroadPhaseConfig {
        self.config
    }

    /// Find all AABB-overlapping candidate pairs.
    ///
    /// The output is sorted by `(a, b)` and deduplicated, making the result
    /// deterministic for a given input ordering. Bodies with empty AABBs are
    /// ignored. `DONT_COLLIDE` filtering belongs to the collision filter layer
    /// (not yet ported) and is intentionally left to the caller.
    pub fn find_pairs(&self, bodies: &[BodyAabb]) -> Vec<BodyPair> {
        let mut scratch = BroadPhaseScratch::default();
        self.find_pairs_scratch(bodies, &mut scratch).to_vec()
    }

    /// [`BroadPhase::find_pairs`] writing through reusable buffers.
    ///
    /// The returned slice borrows the scratch and is invalidated by the next
    /// call with the same scratch. The output is identical to `find_pairs`.
    ///
    /// Incremental fast path: when the call repeats the previous run's inputs
    /// exactly (same cell size, same per-slot `BodyId` and bit-identical
    /// `Aabb` values), the previous pair list is returned as-is and only an
    /// O(n) input comparison is paid. Any difference rebuilds from scratch;
    /// a rebuilt result is always identical to a fresh `find_pairs`, so the
    /// cache only affects cost, never output.
    pub fn find_pairs_scratch<'s>(
        &self,
        bodies: &[BodyAabb],
        scratch: &'s mut BroadPhaseScratch,
    ) -> &'s [BodyPair] {
        let cell_size = self.config.cell_size;

        if scratch.cached_cell_size == cell_size && inputs_match(&scratch.cached_inputs, bodies) {
            return &scratch.pairs;
        }

        let BroadPhaseScratch {
            entries,
            temp,
            counts,
            large: large_bodies,
            pairs,
            cached_cell_size,
            cached_inputs,
        } = scratch;

        entries.clear();
        large_bodies.clear();

        for (index, entry) in bodies.iter().enumerate() {
            if entry.aabb.is_empty() || !entry.aabb.is_valid() {
                continue;
            }
            let min = cell_coordinate(entry.aabb.min, cell_size);
            let max = cell_coordinate(entry.aabb.max, cell_size);
            let span_x = (max.0 - min.0 + 1) as usize;
            let span_y = (max.1 - min.1 + 1) as usize;
            let span_z = (max.2 - min.2 + 1) as usize;
            let cell_count = span_x.saturating_mul(span_y).saturating_mul(span_z);
            if cell_count > MAX_CELLS_PER_BODY {
                large_bodies.push(index as u32);
                continue;
            }
            for x in min.0..=max.0 {
                for y in min.1..=max.1 {
                    for z in min.2..=max.2 {
                        let key = [sign_bias(x), sign_bias(y), sign_bias(z)];
                        entries.push((key, index as u32));
                    }
                }
            }
        }

        // Radix sorting the sign-biased keys groups each cell's bodies into one
        // contiguous run; the run order is deterministic for a given input.
        radix_sort_entries(entries, temp, counts);

        pairs.clear();
        let mut run_start = 0;
        while run_start < entries.len() {
            let cell = entries[run_start].0;
            let mut run_end = run_start + 1;
            while run_end < entries.len() && entries[run_end].0 == cell {
                run_end += 1;
            }
            for offset in run_start..run_end {
                let first = entries[offset].1;
                for second in &entries[offset + 1..run_end] {
                    add_pair(pairs, bodies, first, second.1);
                }
            }
            run_start = run_end;
        }

        // Bodies too large for the grid are paired against every other body.
        for &large in large_bodies.iter() {
            for (index, _) in bodies.iter().enumerate() {
                if index as u32 != large {
                    add_pair(pairs, bodies, large, index as u32);
                }
            }
        }

        pairs.sort_unstable_by_key(|pair| (pair.a.value(), pair.b.value()));
        pairs.dedup();

        // Snapshot the inputs so a repeat call can take the fast path. The
        // buffer is resized once and updated in place to keep the steady state
        // allocation-free.
        *cached_cell_size = cell_size;
        cached_inputs.clear();
        cached_inputs.extend(bodies.iter().map(|entry| (entry.body, entry.aabb)));

        pairs
    }
}

/// Whether every slot of `bodies` matches the cached snapshot bit-for-bit.
fn inputs_match(cached: &[(BodyId, Aabb)], bodies: &[BodyAabb]) -> bool {
    if cached.len() != bodies.len() {
        return false;
    }
    cached
        .iter()
        .zip(bodies.iter())
        .all(|(cache, entry)| cache.0 == entry.body && cache.1 == entry.aabb)
}

/// Grid cell of a world coordinate.
fn cell_coordinate(point: glam::Vec3A, cell_size: f32) -> (i32, i32, i32) {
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

fn add_pair(pairs: &mut Vec<BodyPair>, bodies: &[BodyAabb], first: u32, second: u32) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base_math::{Vec4, Vec4Ext};

    fn aabb(min: f32, max: f32) -> Aabb {
        Aabb::new(Vec4::from_xyz(min, min, min), Vec4::from_xyz(max, max, max))
    }

    #[test]
    fn finds_overlapping_pair() {
        let broadphase = BroadPhase::new(BroadPhaseConfig::default());
        let bodies = vec![
            BodyAabb::new(BodyId::new(1), aabb(0.0, 1.0)),
            BodyAabb::new(BodyId::new(2), aabb(0.5, 1.5)),
            BodyAabb::new(BodyId::new(3), aabb(10.0, 11.0)),
        ];
        let pairs = broadphase.find_pairs(&bodies);
        assert_eq!(pairs, vec![BodyPair::new(BodyId::new(1), BodyId::new(2))]);
    }

    #[test]
    fn pair_order_is_canonical_regardless_of_input_order() {
        let broadphase = BroadPhase::new(BroadPhaseConfig::default());
        let bodies = vec![
            BodyAabb::new(BodyId::new(9), aabb(0.0, 1.0)),
            BodyAabb::new(BodyId::new(4), aabb(0.2, 1.2)),
            BodyAabb::new(BodyId::new(7), aabb(0.4, 1.4)),
        ];
        let pairs = broadphase.find_pairs(&bodies);
        assert_eq!(
            pairs,
            vec![
                BodyPair::new(BodyId::new(4), BodyId::new(7)),
                BodyPair::new(BodyId::new(4), BodyId::new(9)),
                BodyPair::new(BodyId::new(7), BodyId::new(9)),
            ]
        );
        for pair in &pairs {
            assert!(pair.a < pair.b);
        }
    }

    #[test]
    fn empty_and_separated_aabbs_are_ignored() {
        let broadphase = BroadPhase::new(BroadPhaseConfig::default());
        let bodies = vec![
            BodyAabb::new(BodyId::new(1), Aabb::EMPTY),
            BodyAabb::new(BodyId::new(2), aabb(0.0, 1.0)),
            BodyAabb::new(BodyId::new(3), aabb(5.0, 6.0)),
        ];
        assert!(broadphase.find_pairs(&bodies).is_empty());
    }

    #[test]
    fn bodies_spanning_multiple_cells_are_still_pair_deduped() {
        let broadphase = BroadPhase::new(BroadPhaseConfig::with_cell_size(1.0));
        let bodies = vec![
            BodyAabb::new(BodyId::new(1), aabb(-2.0, 2.0)),
            BodyAabb::new(BodyId::new(2), aabb(-1.0, 1.0)),
        ];
        let pairs = broadphase.find_pairs(&bodies);
        assert_eq!(pairs.len(), 1, "pair must appear once despite shared cells");
        assert_eq!(pairs[0], BodyPair::new(BodyId::new(1), BodyId::new(2)));
    }

    #[test]
    fn large_body_falls_back_to_linear_scan() {
        let broadphase = BroadPhase::new(BroadPhaseConfig::with_cell_size(0.01));
        let bodies = vec![
            BodyAabb::new(BodyId::new(1), aabb(-100.0, 100.0)),
            BodyAabb::new(BodyId::new(2), aabb(-1.0, 1.0)),
            BodyAabb::new(BodyId::new(3), aabb(10.0, 12.0)),
        ];
        let pairs = broadphase.find_pairs(&bodies);
        assert_eq!(pairs.len(), 2);
        assert_eq!(pairs[0], BodyPair::new(BodyId::new(1), BodyId::new(2)));
        assert_eq!(pairs[1], BodyPair::new(BodyId::new(1), BodyId::new(3)));
    }

    #[test]
    fn scratch_path_matches_allocating_path_and_is_reusable() {
        let broadphase = BroadPhase::new(BroadPhaseConfig::with_cell_size(1.0));
        let bodies = vec![
            BodyAabb::new(BodyId::new(1), aabb(-2.0, 2.0)),
            BodyAabb::new(BodyId::new(2), aabb(-1.0, 1.0)),
            BodyAabb::new(BodyId::new(3), aabb(10.0, 11.0)),
            BodyAabb::new(BodyId::new(4), Aabb::EMPTY),
        ];
        let expected = broadphase.find_pairs(&bodies);
        let mut scratch = BroadPhaseScratch::default();
        let first = broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec();
        assert_eq!(first, expected);
        // Reuse must produce the same output and not accumulate stale pairs.
        let second = broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec();
        assert_eq!(second, expected);
        // A smaller follow-up input must not leak pairs from the previous run.
        let reduced = &bodies[2..];
        assert!(
            broadphase
                .find_pairs_scratch(reduced, &mut scratch)
                .is_empty()
        );
    }

    #[test]
    fn incremental_fast_path_matches_rebuild_on_every_invalidation() {
        let broadphase = BroadPhase::new(BroadPhaseConfig::with_cell_size(1.0));
        let mut bodies = vec![
            BodyAabb::new(BodyId::new(1), aabb(0.0, 1.0)),
            BodyAabb::new(BodyId::new(2), aabb(0.5, 1.5)),
            BodyAabb::new(BodyId::new(3), aabb(10.0, 11.0)),
        ];
        let mut scratch = BroadPhaseScratch::default();
        let first = broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec();

        // Repeat call with identical inputs hits the fast path and must
        // return the same pairs.
        let repeated = broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec();
        assert_eq!(repeated, first);

        // Moving one body's AABB invalidates the cache; the result matches a
        // fresh rebuild.
        bodies[2] = BodyAabb::new(BodyId::new(3), aabb(0.9, 1.4));
        let moved = broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec();
        let mut fresh = BroadPhaseScratch::default();
        assert_eq!(moved, broadphase.find_pairs(&bodies));
        assert_eq!(
            moved,
            broadphase.find_pairs_scratch(&bodies, &mut fresh).to_vec()
        );

        // Swapping in a different body id at the same slot (slot reuse) also
        // invalidates.
        bodies[0] = BodyAabb::new(BodyId::new(7), aabb(0.0, 1.0));
        let swapped = broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec();
        assert_eq!(swapped, broadphase.find_pairs(&bodies));

        // A different cell size sharing the same scratch invalidates too.
        let coarse = BroadPhase::new(BroadPhaseConfig::with_cell_size(50.0));
        let coarse_pairs = coarse.find_pairs_scratch(&bodies, &mut scratch).to_vec();
        assert_eq!(coarse_pairs, coarse.find_pairs(&bodies));

        // Empty -> non-empty transitions stay consistent.
        let empty: Vec<BodyAabb> = Vec::new();
        assert!(
            broadphase
                .find_pairs_scratch(&empty, &mut scratch)
                .is_empty()
        );
        let again = broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec();
        assert_eq!(again, broadphase.find_pairs(&bodies));
    }

    #[test]
    fn radix_sort_matches_tuple_order_and_is_stable() {
        // Deterministic LCG keys including the i32 clamp extremes.
        let mut state = 0x2545_F491_4F6C_DD1D_u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as i32
        };
        let mut entries: Vec<([u32; 3], u32)> = (0..2048)
            .map(|i| {
                let pick = |slot: usize, default: i32| {
                    if i == slot {
                        i32::MIN
                    } else if i == slot + 1 {
                        i32::MAX
                    } else {
                        default
                    }
                };
                let key = [
                    sign_bias(pick(0, next())),
                    sign_bias(pick(2, next())),
                    sign_bias(pick(4, next())),
                ];
                (key, i as u32)
            })
            .collect();

        let mut expected = entries.clone();
        expected.sort_unstable_by_key(|&(key, index)| (key, index));

        let mut temp = Vec::new();
        let mut counts = [0usize; 256];
        radix_sort_entries(&mut entries, &mut temp, &mut counts);
        assert_eq!(entries, expected);

        // Sign bias must preserve i32 order under unsigned comparison.
        assert!(sign_bias(i32::MIN) < sign_bias(-1));
        assert!(sign_bias(-1) < sign_bias(0));
        assert!(sign_bias(0) < sign_bias(i32::MAX));
    }
}
