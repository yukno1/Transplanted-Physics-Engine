//! `find_pairs` / `find_pairs_scratch`: the exact-match, envelope, partial and
//! full rebuild paths.

use crate::base_math::Aabb;
use crate::phys_types::BodyId;

use super::cell::{MAX_CELLS_PER_BODY, cell_coordinate, radix_sort_entries, sign_bias};
use super::envelope::{EnvelopeBuffers, build_envelope_cache};
use super::pairs::{add_pair, generate_run_pairs, merge_pair_lists};
use super::scratch::{BroadPhaseScratch, EnvelopeCoverage};
use super::types::{BodyAabb, BodyPair, BroadPhase};

impl BroadPhase {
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
    /// O(n) input comparison is paid. When only a few slots changed, their
    /// entries are rebuilt and merged into the previously sorted entries
    /// instead of rebuilding the whole grid. Any other difference takes the
    /// full path; every path produces the same canonically sorted pair set.
    pub fn find_pairs_scratch<'s>(
        &self,
        bodies: &[BodyAabb],
        scratch: &'s mut BroadPhaseScratch,
    ) -> &'s [BodyPair] {
        let cell_size = self.config.cell_size;

        if scratch.cached_cell_size == cell_size && inputs_match(&scratch.cached_inputs, bodies) {
            scratch.stats.runs += 1;
            scratch.stats.unchanged_runs += 1;
            scratch.stats.last_envelope_hit = false;
            scratch.stats.last_changed_slots = 0;
            return &scratch.pairs;
        }

        // Envelope fast path: every current AABB still fits the widened box
        // cached by the last full rebuild, so its cell-sharing candidate set
        // is a superset of the current overlapping pairs. Re-filter with the
        // current AABBs; the candidate list is already canonical.
        //
        // Slots that escaped their envelope are slid first: the new cells are
        // added to the cached entries and their candidate pairs to the
        // candidate list (additive, duplicates skipped), which keeps the list
        // a superset, so the re-filter below stays exact.
        let envelope_margin = self.config.envelope_margin_cells;
        if envelope_margin.is_some() {
            match scratch.envelope_coverage(cell_size, bodies) {
                EnvelopeCoverage::Hit(changed) => {
                    scratch.stats.runs += 1;
                    scratch.stats.envelope_runs += 1;
                    scratch.stats.last_envelope_hit = true;
                    scratch.stats.last_changed_slots = changed;
                    scratch.pairs.clear();
                    for &(first, second) in scratch.candidate_pairs.iter() {
                        let (first, second) = (first as usize, second as usize);
                        if bodies[first].aabb.overlaps(&bodies[second].aabb) {
                            scratch
                                .pairs
                                .push(BodyPair::new(bodies[first].body, bodies[second].body));
                        }
                    }
                    // Advance the exact snapshot so the envelope coverage test
                    // is relative to the previous step rather than the last
                    // full rebuild. The partial path is disabled while the
                    // envelope is enabled, so the grid snapshot it would
                    // otherwise depend on stays consistent.
                    scratch.cached_inputs.clear();
                    scratch
                        .cached_inputs
                        .extend(bodies.iter().map(|entry| (entry.body, entry.aabb)));
                    return &scratch.pairs;
                }
                EnvelopeCoverage::Escaped => {
                    // No count threshold: the slide cost is an O(entries)
                    // merge plus the shell of newly covered cells, which is
                    // far below a full rebuild (radix passes + pair
                    // generation) even when every slot escapes at once (the
                    // common uniform-drift case). Only a slide refusal
                    // (large-body class change) falls back to the rebuild.
                    let margin_cells = envelope_margin.unwrap_or(0.0);
                    // Move the slot list out so the scratch can be mutated
                    // while iterating it; restored below for the stats.
                    let missed = std::mem::take(&mut scratch.missed_slots);
                    let slid = scratch.slide_envelopes(
                        bodies,
                        cell_size,
                        margin_cells * cell_size,
                        &missed,
                    );
                    let slid_count = missed.len();
                    scratch.missed_slots = missed;
                    if slid {
                        scratch.stats.runs += 1;
                        scratch.stats.slide_runs += 1;
                        scratch.stats.last_envelope_hit = false;
                        scratch.stats.last_changed_slots = slid_count;
                        scratch.stats.max_changed_slots =
                            scratch.stats.max_changed_slots.max(slid_count);
                        scratch.pairs.clear();
                        for &(first, second) in scratch.candidate_pairs.iter() {
                            let (first, second) = (first as usize, second as usize);
                            if bodies[first].aabb.overlaps(&bodies[second].aabb) {
                                scratch
                                    .pairs
                                    .push(BodyPair::new(bodies[first].body, bodies[second].body));
                            }
                        }
                        // Advance the exact snapshot exactly like a hit so
                        // coverage is measured against the previous step.
                        scratch.cached_inputs.clear();
                        scratch
                            .cached_inputs
                            .extend(bodies.iter().map(|entry| (entry.body, entry.aabb)));
                        return &scratch.pairs;
                    }
                    // The slide refused (large-body class change); fall
                    // through to the full rebuild below.
                }
                EnvelopeCoverage::Invalid => {}
            }
        }
        scratch.stats.last_envelope_hit = false;

        let BroadPhaseScratch {
            entries,
            temp,
            counts,
            large: large_bodies,
            pairs,
            cached_cell_size,
            cached_inputs,
            changed_slots,
            partial_entries,
            cell_pairs,
            affected_cells,
            cell_pairs_built,
            changed_ids,
            kept_pairs,
            new_pairs,
            envelopes,
            candidate_pairs,
            envelope_entries,
            envelope_large,
            envelope_valid,
            stats,
            ..
        } = scratch;

        // A partial rebuild is only valid when the slot layout is unchanged
        // (same cell size and length) and few slots differ. A changed `BodyId`
        // counts as a change, so shifted slots after a mid-list removal are
        // detected; once they exceed the threshold the full path takes over.
        let mut partial = false;
        let mut changed_count = bodies.len();
        // With the envelope enabled the envelope hit already handles small
        // changes, and it advances `cached_inputs` without touching the grid.
        // A partial run would then mix a newer input snapshot with the older
        // entry layout, so full rebuilds are the only non-envelope fallback.
        if self.config.envelope_margin_cells.is_none()
            && *cached_cell_size == cell_size
            && cached_inputs.len() == bodies.len()
        {
            changed_slots.clear();
            for (index, entry) in bodies.iter().enumerate() {
                let cached = &cached_inputs[index];
                if cached.0 != entry.body || cached.1 != entry.aabb {
                    changed_slots.push(index as u32);
                }
            }
            changed_count = changed_slots.len();
            partial = !changed_slots.is_empty() && changed_slots.len() <= (bodies.len() / 8).max(8);
        }

        stats.runs += 1;
        if partial {
            stats.partial_runs += 1;
            // The envelope candidates describe the last full-rebuild snapshot;
            // after this partial run the live grid snapshot has advanced, so
            // the candidates must be rebuilt by a later full run before reuse.
            *envelope_valid = false;
        } else {
            stats.full_runs += 1;
        }
        stats.last_changed_slots = changed_count;
        stats.max_changed_slots = stats.max_changed_slots.max(changed_count);

        // The cell pair cache is only useful for a persistent scratch; a
        // fresh one (the stateless `find_pairs` API) skips its build cost.
        let use_cell_cache = partial && *cell_pairs_built;
        if partial {
            // Collect the cells of the changed bodies before dropping their
            // entries: both old and new cells need their pair lists recomputed
            // because a move within a cell can change overlap results too.
            if use_cell_cache {
                affected_cells.clear();
            }
            let is_changed = |index: u32| changed_slots.binary_search(&index).is_ok();
            if use_cell_cache {
                for &(key, index) in entries.iter() {
                    if is_changed(index) {
                        affected_cells.push(key);
                    }
                }
            }
            // Drop the stale entries of the changed bodies from the cached
            // sorted arrays, then insert their freshly computed entries.
            entries.retain(|&(_, index)| !is_changed(index));
            large_bodies.retain(|&index| !is_changed(index));
            partial_entries.clear();

            for &index in changed_slots.iter() {
                let entry = &bodies[index as usize];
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
                    large_bodies.push(index);
                    continue;
                }
                for x in min.0..=max.0 {
                    for y in min.1..=max.1 {
                        for z in min.2..=max.2 {
                            let key = [sign_bias(x), sign_bias(y), sign_bias(z)];
                            partial_entries.push((key, index));
                        }
                    }
                }
            }
            partial_entries.sort_unstable_by_key(|&(key, index)| (key, index));
            if use_cell_cache {
                affected_cells.extend(partial_entries.iter().map(|&(key, _)| key));
                affected_cells.sort_unstable();
                affected_cells.dedup();
            }

            // Merge the two sorted runs into the radix swap buffer, then make
            // the merged buffer the live entry list.
            temp.clear();
            temp.resize(entries.len() + partial_entries.len(), ([0; 3], 0));
            let (mut left, mut right, mut out) = (0, 0, 0);
            while left < entries.len() && right < partial_entries.len() {
                if entries[left] <= partial_entries[right] {
                    temp[out] = entries[left];
                    left += 1;
                } else {
                    temp[out] = partial_entries[right];
                    right += 1;
                }
                out += 1;
            }
            while left < entries.len() {
                temp[out] = entries[left];
                left += 1;
                out += 1;
            }
            while right < partial_entries.len() {
                temp[out] = partial_entries[right];
                right += 1;
                out += 1;
            }
            std::mem::swap(entries, temp);
        } else {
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

            // Radix sorting the sign-biased keys groups each cell's bodies
            // into one contiguous run; the run order is deterministic.
            radix_sort_entries(entries, temp, counts);

            // Rebuild the optional envelope cache from this full snapshot.
            *envelope_valid = match self.config.envelope_margin_cells {
                Some(margin_cells) => build_envelope_cache(
                    bodies,
                    cell_size,
                    margin_cells * cell_size,
                    &mut EnvelopeBuffers {
                        envelopes,
                        candidate_pairs,
                        entries: envelope_entries,
                        large: envelope_large,
                        temp,
                        counts,
                    },
                ),
                None => false,
            };
        }

        // Pair generation depends only on the current entries and bodies; the
        // canonical sort below removes any difference in generation order.
        if use_cell_cache {
            // Pairs involving an old ID of a changed slot are stale. Every
            // cell containing a changed body (before or after the move) is in
            // `affected_cells`, so no unaffected cell can reference it.
            changed_ids.clear();
            changed_ids.extend(
                changed_slots
                    .iter()
                    .map(|&index| cached_inputs[index as usize].0),
            );
            changed_ids.sort_unstable();
            changed_ids.dedup();
            let is_stale = |pair: &BodyPair| {
                changed_ids.binary_search(&pair.a).is_ok()
                    || changed_ids.binary_search(&pair.b).is_ok()
            };
            kept_pairs.clear();
            kept_pairs.extend(pairs.iter().copied().filter(|pair| !is_stale(pair)));

            new_pairs.clear();
            // Recompute only the affected cells' lists in place, reusing each
            // list's allocation. All other cells keep their previous pairs.
            for &key in affected_cells.iter() {
                let start = entries.partition_point(|&(cell, _)| cell < key);
                let end = entries.partition_point(|&(cell, _)| cell <= key);
                let slot = cell_pairs.binary_search_by_key(&key, |&(cell, _)| cell);
                if start == end {
                    if let Ok(index) = slot {
                        cell_pairs.remove(index);
                    }
                    continue;
                }
                let mut cell_list = match slot {
                    Ok(index) => std::mem::take(&mut cell_pairs[index].1),
                    Err(_) => Vec::new(),
                };
                cell_list.clear();
                generate_run_pairs(bodies, &entries[start..end], &mut cell_list);
                new_pairs.extend_from_slice(&cell_list);
                match slot {
                    Ok(index) => cell_pairs[index] = (key, cell_list),
                    Err(index) => cell_pairs.insert(index, (key, cell_list)),
                }
            }
        } else {
            pairs.clear();
            // Build the cache only after a prior run (persistent scratch), so
            // the stateless `find_pairs` path never pays the per-cell setup.
            let build_cache = !cached_inputs.is_empty();
            if build_cache {
                cell_pairs.clear();
            }
            let mut run_start = 0;
            while run_start < entries.len() {
                let cell = entries[run_start].0;
                let mut run_end = run_start + 1;
                while run_end < entries.len() && entries[run_end].0 == cell {
                    run_end += 1;
                }
                if build_cache {
                    let mut cell_list = Vec::new();
                    generate_run_pairs(bodies, &entries[run_start..run_end], &mut cell_list);
                    cell_pairs.push((cell, cell_list));
                } else {
                    generate_run_pairs(bodies, &entries[run_start..run_end], pairs);
                }
                run_start = run_end;
            }
            if build_cache {
                *cell_pairs_built = true;
            }
            if *cell_pairs_built {
                for (_, cell_list) in cell_pairs.iter() {
                    pairs.extend_from_slice(cell_list);
                }
            }
        }

        // Bodies too large for the grid are paired against every other body.
        let large_target = if use_cell_cache {
            &mut *new_pairs
        } else {
            &mut *pairs
        };
        for &large in large_bodies.iter() {
            for (index, _) in bodies.iter().enumerate() {
                if index as u32 != large {
                    add_pair(large_target, bodies, large, index as u32);
                }
            }
        }

        if use_cell_cache {
            // Only the freshly generated slice is small enough to sort; the
            // retained pairs are already canonical. The merge is linear and
            // yields the same output as a full sort + dedup.
            new_pairs.sort_unstable();
            new_pairs.dedup();
            merge_pair_lists(kept_pairs, new_pairs, pairs);
        } else {
            pairs.sort_unstable_by_key(|pair| (pair.a.value(), pair.b.value()));
            pairs.dedup();
        }

        // Snapshot the inputs so a repeat call can take the fast path. The
        // buffers are resized once and updated in place to keep the steady
        // state allocation-free.
        if partial {
            for &index in changed_slots.iter() {
                let entry = &bodies[index as usize];
                cached_inputs[index as usize] = (entry.body, entry.aabb);
            }
        } else {
            *cached_cell_size = cell_size;
            cached_inputs.clear();
            cached_inputs.extend(bodies.iter().map(|entry| (entry.body, entry.aabb)));
        }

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
