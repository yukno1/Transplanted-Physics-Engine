use crate::base_math::{Aabb, Vec4, Vec4Ext};
use crate::phys_types::BodyId;

use super::cell::{radix_sort_entries, sign_bias};
use super::scratch::BroadPhaseScratch;
use super::types::{BodyAabb, BodyPair, BroadPhase, BroadPhaseConfig};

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
fn partial_rebuild_matches_fresh_rebuild() {
    let broadphase = BroadPhase::new(BroadPhaseConfig::with_cell_size(1.0));
    let mut bodies = vec![
        BodyAabb::new(BodyId::new(1), aabb(0.0, 1.0)),
        BodyAabb::new(BodyId::new(2), aabb(0.5, 1.5)),
        BodyAabb::new(BodyId::new(3), aabb(2.0, 3.0)),
        BodyAabb::new(BodyId::new(4), Aabb::EMPTY),
    ];
    let mut scratch = BroadPhaseScratch::default();
    assert_eq!(
        broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec(),
        broadphase.find_pairs(&bodies)
    );

    // Moving one body across cells takes the partial path.
    bodies[2] = BodyAabb::new(BodyId::new(3), aabb(0.9, 1.9));
    let moved = broadphase
        .find_pairs_scratch(&bodies, &mut scratch)
        .to_vec();
    assert_eq!(scratch.changed_slots, vec![2]);
    assert_eq!(moved, broadphase.find_pairs(&bodies));
    assert_eq!(
        broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec(),
        moved
    );

    // Empty/non-empty transitions and the large-body fallback.
    bodies[1] = BodyAabb::new(BodyId::new(2), Aabb::EMPTY);
    assert_eq!(
        broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec(),
        broadphase.find_pairs(&bodies)
    );
    bodies[0] = BodyAabb::new(BodyId::new(1), aabb(-20.0, 20.0));
    assert_eq!(
        broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec(),
        broadphase.find_pairs(&bodies)
    );

    // Adding a slot changes the length and forces a full rebuild.
    bodies.push(BodyAabb::new(BodyId::new(5), aabb(0.2, 0.8)));
    assert_eq!(
        broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec(),
        broadphase.find_pairs(&bodies)
    );

    // Reusing a slot with a different id is a change, not a stale entry.
    bodies[0] = BodyAabb::new(BodyId::new(9), aabb(0.0, 1.0));
    assert_eq!(
        broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec(),
        broadphase.find_pairs(&bodies)
    );

    // More than max(8, n/8) changed slots fall back to a full rebuild.
    let many: Vec<BodyAabb> = (0..32)
        .map(|index| {
            BodyAabb::new(
                BodyId::new(100 + index),
                aabb(index as f32, index as f32 + 0.5),
            )
        })
        .collect();
    let mut many_scratch = BroadPhaseScratch::default();
    assert_eq!(
        broadphase
            .find_pairs_scratch(&many, &mut many_scratch)
            .to_vec(),
        broadphase.find_pairs(&many)
    );
    let mut shifted = many.clone();
    for index in 0..9 {
        shifted[index as usize] = BodyAabb::new(
            BodyId::new(100 + index),
            aabb(index as f32 + 0.25, index as f32 + 0.75),
        );
    }
    assert_eq!(
        broadphase
            .find_pairs_scratch(&shifted, &mut many_scratch)
            .to_vec(),
        broadphase.find_pairs(&shifted)
    );
    assert_eq!(many_scratch.changed_slots.len(), 9);

    // A mid-list removal with a replacement at the end shifts every slot
    // and must not reuse stale indexed entries.
    let mut shifted = many.clone();
    shifted.remove(0);
    shifted.push(BodyAabb::new(BodyId::new(200), aabb(40.0, 41.0)));
    assert_eq!(
        broadphase
            .find_pairs_scratch(&shifted, &mut many_scratch)
            .to_vec(),
        broadphase.find_pairs(&shifted)
    );
}

#[test]
fn cell_pair_cache_matches_fresh_rebuild() {
    let broadphase = BroadPhase::new(BroadPhaseConfig::with_cell_size(1.0));
    let mut bodies: Vec<BodyAabb> = (0..16)
        .map(|index| {
            BodyAabb::new(
                BodyId::new(index + 1),
                aabb(index as f32, index as f32 + 0.6),
            )
        })
        .collect();
    let mut scratch = BroadPhaseScratch::default();

    // A fresh scratch skips the per-cell setup; a persistent one builds
    // the cache on its second run.
    assert_eq!(
        broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec(),
        broadphase.find_pairs(&bodies)
    );
    assert!(!scratch.cell_pairs_built);
    bodies[0] = BodyAabb::new(
        BodyId::new(1),
        Aabb::new(
            Vec4::from_xyz(0.1, -2.0, -2.0),
            Vec4::from_xyz(0.9, -1.9, -1.9),
        ),
    );
    assert_eq!(
        broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec(),
        broadphase.find_pairs(&bodies)
    );
    assert!(scratch.cell_pairs_built);

    // Crossing a cell boundary must invalidate both the old and new cell.
    bodies[0] = BodyAabb::new(
        BodyId::new(1),
        Aabb::new(
            Vec4::from_xyz(0.2, -2.0, -2.0),
            Vec4::from_xyz(1.1, -1.9, -1.9),
        ),
    );
    assert_eq!(
        broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec(),
        broadphase.find_pairs(&bodies)
    );
    assert!(scratch.affected_cells.len() <= 4);

    // Overlap changes within unchanged cells, a vanishing cell, the large
    // body fallback and slot reuse all keep the cached lists in sync.
    bodies[1] = BodyAabb::new(BodyId::new(2), aabb(1.0, 1.4));
    assert_eq!(
        broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec(),
        broadphase.find_pairs(&bodies)
    );
    bodies[2] = BodyAabb::new(BodyId::new(3), aabb(1.2, 1.8));
    assert_eq!(
        broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec(),
        broadphase.find_pairs(&bodies)
    );
    bodies[2] = BodyAabb::new(BodyId::new(3), aabb(1.6, 1.9));
    assert_eq!(
        broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec(),
        broadphase.find_pairs(&bodies)
    );
    bodies[4] = BodyAabb::new(BodyId::new(5), Aabb::EMPTY);
    assert_eq!(
        broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec(),
        broadphase.find_pairs(&bodies)
    );
    bodies[3] = BodyAabb::new(BodyId::new(4), aabb(-20.0, 20.0));
    assert_eq!(
        broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec(),
        broadphase.find_pairs(&bodies)
    );
    bodies[5] = BodyAabb::new(BodyId::new(100), aabb(5.0, 5.6));
    assert_eq!(
        broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec(),
        broadphase.find_pairs(&bodies)
    );

    // More than max(8, n/8) changes rebuild from scratch and leave a
    // complete cell cache for the next incremental run.
    for index in 6..15 {
        bodies[index as usize] = BodyAabb::new(
            BodyId::new(index + 1),
            aabb(index as f32 + 0.3, index as f32 + 0.8),
        );
    }
    assert_eq!(
        broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec(),
        broadphase.find_pairs(&bodies)
    );
    assert!(scratch.cell_pairs_built);
    bodies[6] = BodyAabb::new(BodyId::new(7), aabb(6.4, 6.9));
    assert_eq!(
        broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec(),
        broadphase.find_pairs(&bodies)
    );
    assert!(scratch.affected_cells.len() <= 4);
}

#[test]
fn incremental_pair_assembly_matches_fresh_rebuild() {
    let broadphase = BroadPhase::new(BroadPhaseConfig::with_cell_size(1.0));
    let mut bodies: Vec<BodyAabb> = (0..32)
        .map(|index| {
            BodyAabb::new(
                BodyId::new(index + 1),
                aabb(index as f32 * 0.5, index as f32 * 0.5 + 0.4),
            )
        })
        .collect();
    let mut scratch = BroadPhaseScratch::default();

    // The per-cell cache is built on a persistent scratch's second run;
    // an unchanged second input would take the fast path instead.
    assert_eq!(
        broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec(),
        broadphase.find_pairs(&bodies)
    );
    bodies[0] = BodyAabb::new(BodyId::new(1), aabb(0.1, 0.6));
    assert_eq!(
        broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec(),
        broadphase.find_pairs(&bodies)
    );
    assert!(scratch.cell_pairs_built);

    // From now on a single changed slot takes the incremental assembly
    // path: check that every output is still byte-identical to the fresh
    // alloc-free result.
    bodies[0] = BodyAabb::new(BodyId::new(1), aabb(0.2, 0.9));
    assert_eq!(
        broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec(),
        broadphase.find_pairs(&bodies)
    );
    assert_eq!(scratch.changed_slots.len(), 1);

    // Redundant pairs also arise from unaffected bodies sharing an
    // affected cell; the merge must deduplicate across both inputs.
    bodies[1] = BodyAabb::new(BodyId::new(2), aabb(0.6, 1.1));
    assert_eq!(
        broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec(),
        broadphase.find_pairs(&bodies)
    );

    // Crossing cells, disappearing pairs, large-body fallback and slot
    // ID reuse all invalidate pairs by the changed slot's old ID.
    bodies[0] = BodyAabb::new(BodyId::new(1), aabb(2.2, 2.9));
    assert_eq!(
        broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec(),
        broadphase.find_pairs(&bodies)
    );
    bodies[0] = BodyAabb::new(BodyId::new(1), Aabb::EMPTY);
    assert_eq!(
        broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec(),
        broadphase.find_pairs(&bodies)
    );
    bodies[3] = BodyAabb::new(BodyId::new(4), aabb(-50.0, 50.0));
    assert_eq!(
        broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec(),
        broadphase.find_pairs(&bodies)
    );
    bodies[5] = BodyAabb::new(BodyId::new(500), aabb(2.5, 3.0));
    assert_eq!(
        broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec(),
        broadphase.find_pairs(&bodies)
    );

    // Exceeding the change threshold rebuilds globally; a following
    // single-body change must return to the incremental path with a
    // complete and still-correct pair list.
    for (index, body) in bodies.iter_mut().enumerate().take(18).skip(6) {
        *body = BodyAabb::new(
            BodyId::new(index as u64 + 1),
            aabb(index as f32 * 0.5 + 0.2, index as f32 * 0.5 + 0.6),
        );
    }
    assert_eq!(
        broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec(),
        broadphase.find_pairs(&bodies)
    );
    bodies[7] = BodyAabb::new(BodyId::new(8), aabb(3.6, 4.1));
    assert_eq!(
        broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec(),
        broadphase.find_pairs(&bodies)
    );
    assert_eq!(scratch.changed_slots.len(), 1);
}

#[test]
fn run_stats_track_fast_partial_and_full_paths() {
    let broadphase = BroadPhase::new(BroadPhaseConfig::with_cell_size(1.0));
    let mut bodies: Vec<BodyAabb> = (0..16)
        .map(|index| {
            BodyAabb::new(
                BodyId::new(index as u64 + 1),
                aabb(index as f32 * 3.0, index as f32 * 3.0 + 0.5),
            )
        })
        .collect();
    let mut scratch = BroadPhaseScratch::default();

    // First run has no snapshot to compare against: full rebuild.
    assert_eq!(
        broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec(),
        broadphase.find_pairs(&bodies)
    );
    assert_eq!(
        scratch.stats(),
        super::BroadPhaseRunStats {
            runs: 1,
            full_runs: 1,
            last_changed_slots: 16,
            max_changed_slots: 16,
            ..super::BroadPhaseRunStats::default()
        }
    );

    // Identical inputs take the cached fast path.
    broadphase.find_pairs_scratch(&bodies, &mut scratch);
    assert_eq!(
        scratch.stats(),
        super::BroadPhaseRunStats {
            runs: 2,
            unchanged_runs: 1,
            full_runs: 1,
            last_changed_slots: 0,
            max_changed_slots: 16,
            ..super::BroadPhaseRunStats::default()
        }
    );

    // One body moving within its cell is a partial rebuild.
    bodies[0] = BodyAabb::new(BodyId::new(1), aabb(0.1, 0.4));
    assert_eq!(
        broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec(),
        broadphase.find_pairs(&bodies)
    );
    assert_eq!(
        scratch.stats(),
        super::BroadPhaseRunStats {
            runs: 3,
            unchanged_runs: 1,
            partial_runs: 1,
            full_runs: 1,
            envelope_runs: 0,
            slide_runs: 0,
            last_envelope_hit: false,
            last_changed_slots: 1,
            max_changed_slots: 16,
        }
    );

    // Ten of sixteen slots exceed the max(8, n/8) threshold: full rebuild.
    for (index, body) in bodies.iter_mut().enumerate().skip(1).take(10) {
        *body = BodyAabb::new(
            BodyId::new(index as u64 + 1),
            aabb(index as f32 * 3.0 + 0.1, index as f32 * 3.0 + 0.4),
        );
    }
    assert_eq!(
        broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec(),
        broadphase.find_pairs(&bodies)
    );
    assert_eq!(
        scratch.stats(),
        super::BroadPhaseRunStats {
            runs: 4,
            unchanged_runs: 1,
            partial_runs: 1,
            full_runs: 2,
            envelope_runs: 0,
            slide_runs: 0,
            last_envelope_hit: false,
            last_changed_slots: 10,
            max_changed_slots: 16,
        }
    );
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

#[test]
fn envelope_path_matches_full_rebuild_while_drifting() {
    let broadphase =
        BroadPhase::new(BroadPhaseConfig::with_cell_size(1.0).with_envelope_margin_cells(1.0));
    let mut bodies: Vec<BodyAabb> = (0..16)
        .map(|index| {
            let base = index as f32 * 0.3;
            BodyAabb::new(BodyId::new(index as u64 + 1), aabb(base, base + 0.4))
        })
        .collect();
    let mut scratch = BroadPhaseScratch::default();

    assert_eq!(
        broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec(),
        broadphase.find_pairs(&bodies)
    );
    assert_eq!(scratch.stats().full_runs, 1);
    assert_eq!(scratch.stats().envelope_runs, 0);

    for step in 1..=20 {
        for (index, body) in bodies.iter_mut().enumerate() {
            let base = index as f32 * 0.3 + step as f32 * 0.04;
            *body = BodyAabb::new(BodyId::new(index as u64 + 1), aabb(base, base + 0.4));
        }
        assert_eq!(
            broadphase
                .find_pairs_scratch(&bodies, &mut scratch)
                .to_vec(),
            broadphase.find_pairs(&bodies),
            "step {step}"
        );
        assert!(scratch.stats().last_envelope_hit, "step {step}");
        assert_eq!(scratch.stats().envelope_runs, step as u64);
    }
    assert_eq!(scratch.stats().full_runs, 1);
    assert_eq!(scratch.stats().partial_runs, 0);

    // The exact snapshot advanced with each envelope hit, so a repeat
    // call takes the exact-match fast path.
    assert_eq!(
        broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec(),
        broadphase.find_pairs(&bodies)
    );
    assert_eq!(scratch.stats().unchanged_runs, 1);
    assert_eq!(scratch.stats().envelope_runs, 20);
}

#[test]
fn envelope_slides_when_inputs_leave_the_envelope() {
    let broadphase =
        BroadPhase::new(BroadPhaseConfig::with_cell_size(1.0).with_envelope_margin_cells(1.0));
    let mut bodies: Vec<BodyAabb> = (0..16)
        .map(|index| {
            let base = index as f32 * 0.3;
            BodyAabb::new(BodyId::new(index as u64 + 1), aabb(base, base + 0.4))
        })
        .collect();
    let mut scratch = BroadPhaseScratch::default();
    broadphase.find_pairs_scratch(&bodies, &mut scratch);

    // One body leaves its envelope: the slide path re-covers it without
    // a full rebuild and the output stays exact.
    let first = bodies[0];
    bodies[0] = BodyAabb::new(first.body, aabb(50.0, 51.0));
    assert_eq!(
        broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec(),
        broadphase.find_pairs(&bodies)
    );
    assert!(!scratch.stats().last_envelope_hit);
    assert_eq!(scratch.stats().envelope_runs, 0);
    assert_eq!(scratch.stats().slide_runs, 1);
    assert_eq!(scratch.stats().full_runs, 1);

    // A different `BodyId` in the same slot still invalidates the
    // envelope and takes the full rebuild.
    bodies[0] = BodyAabb::new(BodyId::new(1000), aabb(50.0, 51.0));
    assert_eq!(
        broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec(),
        broadphase.find_pairs(&bodies)
    );
    assert!(!scratch.stats().last_envelope_hit);
    assert_eq!(scratch.stats().slide_runs, 1);
    assert_eq!(scratch.stats().full_runs, 2);
}

#[test]
fn envelope_slide_tracks_long_unidirectional_drift() {
    // All bodies drift past the envelope repeatedly (uniform drift makes
    // every slot escape at once, which must slide, not rebuild).
    let broadphase =
        BroadPhase::new(BroadPhaseConfig::with_cell_size(1.0).with_envelope_margin_cells(1.0));
    let mut bodies: Vec<BodyAabb> = (0..16)
        .map(|index| {
            let base = index as f32 * 0.3;
            BodyAabb::new(BodyId::new(index as u64 + 1), aabb(base, base + 0.4))
        })
        .collect();
    let mut scratch = BroadPhaseScratch::default();
    assert_eq!(
        broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec(),
        broadphase.find_pairs(&bodies)
    );

    for step in 1..=40 {
        for (index, body) in bodies.iter_mut().enumerate() {
            let base = index as f32 * 0.3 + step as f32 * 0.1;
            *body = BodyAabb::new(BodyId::new(index as u64 + 1), aabb(base, base + 0.4));
        }
        assert_eq!(
            broadphase
                .find_pairs_scratch(&bodies, &mut scratch)
                .to_vec(),
            broadphase.find_pairs(&bodies),
            "step {step}"
        );
    }
    let stats = scratch.stats();
    assert_eq!(stats.full_runs, 1, "only the initial build may rebuild");
    assert_eq!(stats.partial_runs, 0);
    // Per-body f32 rounding of the drifting base makes slots escape in
    // two batches per ~10-step margin cycle (3 + 3 + 3 slides here).
    assert_eq!(stats.slide_runs, 6);
    assert_eq!(stats.envelope_runs, 34);
    assert_eq!(stats.max_changed_slots, 16);
    assert_eq!(stats.last_changed_slots, 16);
}

#[test]
fn envelope_slide_survives_oscillating_inputs() {
    // Reversing drift re-covers ranges the entries already know, which
    // exercises the duplicate-skipping merge; stale candidates must stay
    // harmless because every run re-filters with the current AABBs.
    let broadphase =
        BroadPhase::new(BroadPhaseConfig::with_cell_size(1.0).with_envelope_margin_cells(1.0));
    let mut bodies: Vec<BodyAabb> = (0..8)
        .map(|index| {
            let base = index as f32 * 0.3;
            BodyAabb::new(BodyId::new(index as u64 + 1), aabb(base, base + 0.4))
        })
        .collect();
    let mut scratch = BroadPhaseScratch::default();
    assert_eq!(
        broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec(),
        broadphase.find_pairs(&bodies)
    );

    for step in 1..=24 {
        let offset = if step % 2 == 1 { 5.0 } else { 0.0 };
        for (index, body) in bodies.iter_mut().enumerate() {
            let base = index as f32 * 0.3 + offset;
            *body = BodyAabb::new(BodyId::new(index as u64 + 1), aabb(base, base + 0.4));
        }
        assert_eq!(
            broadphase
                .find_pairs_scratch(&bodies, &mut scratch)
                .to_vec(),
            broadphase.find_pairs(&bodies),
            "step {step}"
        );
        assert_eq!(scratch.stats().full_runs, 1, "step {step}");
        assert_eq!(scratch.stats().partial_runs, 0, "step {step}");
    }
    assert_eq!(scratch.stats().slide_runs, 24);
    assert_eq!(scratch.stats().envelope_runs, 0);
}

#[test]
fn envelope_slide_handles_large_body_classes() {
    // A large body that stays large slides without touching entries or
    // candidates; a small body growing past the large threshold refuses
    // the slide and falls back to a full rebuild. (At cell_size 1.0 the
    // large threshold is ~16 cells per axis, i.e. cubed to 4096 cells.)
    let broadphase =
        BroadPhase::new(BroadPhaseConfig::with_cell_size(1.0).with_envelope_margin_cells(1.0));
    let mut bodies = vec![
        BodyAabb::new(BodyId::new(1), aabb(-50.0, 50.0)),
        BodyAabb::new(BodyId::new(2), aabb(-2.0, 2.0)),
    ];
    let mut scratch = BroadPhaseScratch::default();
    broadphase.find_pairs_scratch(&bodies, &mut scratch);

    // The large body drifts past its one-cell margin: still large, still
    // pair-with-everyone, so the slide only updates its envelope.
    bodies[0] = BodyAabb::new(BodyId::new(1), aabb(-48.9, 51.1));
    assert_eq!(
        broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec(),
        broadphase.find_pairs(&bodies)
    );
    assert_eq!(scratch.stats().slide_runs, 1);
    assert_eq!(scratch.stats().full_runs, 1);

    // A second drift past the fresh envelope slides again.
    bodies[0] = BodyAabb::new(BodyId::new(1), aabb(-47.8, 52.2));
    assert_eq!(
        broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec(),
        broadphase.find_pairs(&bodies)
    );
    assert_eq!(scratch.stats().slide_runs, 2, "slide re-covers the drift");
    assert_eq!(scratch.stats().full_runs, 1);

    // The small body grows beyond the large-body threshold: the slide is
    // refused and the full rebuild takes over.
    bodies[1] = BodyAabb::new(BodyId::new(2), aabb(-9.0, 9.0));
    assert_eq!(
        broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec(),
        broadphase.find_pairs(&bodies)
    );
    assert_eq!(scratch.stats().slide_runs, 2);
    assert_eq!(scratch.stats().full_runs, 2);
}

#[test]
fn envelope_cache_handles_large_bodies_empty_and_non_finite_aabbs() {
    let broadphase =
        BroadPhase::new(BroadPhaseConfig::with_cell_size(0.01).with_envelope_margin_cells(1.0));
    let mut bodies = vec![
        BodyAabb::new(BodyId::new(1), aabb(-100.0, 100.0)),
        BodyAabb::new(BodyId::new(2), aabb(-0.5, 0.5)),
        BodyAabb::new(BodyId::new(3), Aabb::empty()),
    ];
    let mut scratch = BroadPhaseScratch::default();
    broadphase.find_pairs_scratch(&bodies, &mut scratch);

    // An empty slot cannot satisfy envelope coverage, but output stays exact.
    bodies[1] = BodyAabb::new(BodyId::new(2), aabb(-0.4, 0.6));
    assert_eq!(
        broadphase
            .find_pairs_scratch(&bodies, &mut scratch)
            .to_vec(),
        broadphase.find_pairs(&bodies)
    );
    assert!(!scratch.stats().last_envelope_hit);

    // Drop the empty slot; a small drift now uses the envelope path even
    // though the first body still takes the large-object fallback.
    bodies.pop();
    let mut fresh = BroadPhaseScratch::default();
    broadphase.find_pairs_scratch(&bodies, &mut fresh);
    // The snapshot AABB is now -0.4..0.6; one cell of margin at
    // cell_size 0.01 covers this small drift.
    bodies[1] = BodyAabb::new(BodyId::new(2), aabb(-0.39, 0.6));
    assert_eq!(
        broadphase.find_pairs_scratch(&bodies, &mut fresh).to_vec(),
        broadphase.find_pairs(&bodies)
    );
    assert!(fresh.stats().last_envelope_hit);

    // NaN coordinates must fall back rather than trusting the envelope.
    let nan = Aabb::from_corners(glam::Vec3A::splat(f32::NAN), glam::Vec3A::splat(f32::NAN));
    bodies.push(BodyAabb::new(BodyId::new(4), nan));
    assert_eq!(
        broadphase.find_pairs_scratch(&bodies, &mut fresh).to_vec(),
        broadphase.find_pairs(&bodies)
    );
    assert!(!fresh.stats().last_envelope_hit);
}
