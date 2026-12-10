//! Reusable run buffers, input snapshots, incremental state and diagnostics.
//!
//! [`BroadPhaseScratch`] is kept outside [`super::types::BroadPhase`] so the
//! phase itself stays stateless and cloneable.

use crate::base_math::Aabb;
use crate::phys_types::BodyId;

use super::cell::{MAX_CELLS_PER_BODY, cell_coordinate, sign_bias};
use super::envelope::push_candidate_pair;
use super::types::{BodyAabb, BodyPair};

/// Snapshot of which rebuild path the last runs of a [`BroadPhaseScratch`]
/// took. Counters are cumulative and are ignored by `find_pairs`, so they only
/// affect diagnostics, never the generated pair set or its order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BroadPhaseRunStats {
    /// Total number of `find_pairs_scratch` calls on this scratch.
    pub runs: u64,
    /// Calls that reused the cached pair list without rebuilding.
    pub unchanged_runs: u64,
    /// Calls that rebuilt only the changed slots' entries and pairs.
    pub partial_runs: u64,
    /// Calls that rebuilt the whole grid and pair list.
    pub full_runs: u64,
    /// Calls that reused the envelope candidate list and re-filtered it with
    /// the current AABBs.
    pub envelope_runs: u64,
    /// Calls where at least one input escaped its envelope and the envelope
    /// was slid (new cells/entries/candidates added) instead of a full
    /// rebuild.
    pub slide_runs: u64,
    /// Whether the most recent call took the envelope path.
    pub last_envelope_hit: bool,
    /// Number of changed slots detected on the most recent call.
    pub last_changed_slots: usize,
    /// Largest number of changed slots detected on this scratch.
    pub max_changed_slots: usize,
}

/// Flat buffers reused between broad-phase runs so repeated steps (e.g. every
/// `World::step`) do not re-allocate per grid cell.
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
    pub(super) entries: Vec<([u32; 3], u32)>,
    /// Swap buffer for the stable counting-sort passes.
    pub(super) temp: Vec<([u32; 3], u32)>,
    /// Histogram for the current counting-sort pass.
    pub(super) counts: [usize; 256],
    /// Oversized bodies handled by the linear-scan fallback.
    pub(super) large: Vec<u32>,
    /// Candidate pairs, canonically sorted at the end of the run.
    pub(super) pairs: Vec<BodyPair>,
    /// Cell size the cached state was built with (`0.0` = nothing cached).
    /// A different cell size invalidates the cache.
    pub(super) cached_cell_size: f32,
    /// Per-slot snapshot of the last run's inputs. A slot matches when both
    /// the `BodyId` and the `Aabb` are bit-identical; any difference (including
    /// a different body occupying the same slot) triggers a rebuild.
    pub(super) cached_inputs: Vec<(BodyId, Aabb)>,
    /// Sorted slot indices whose inputs changed since the cached run. Used by
    /// the partial rebuild path; empty when a full rebuild is required.
    pub(super) changed_slots: Vec<u32>,
    /// Newly computed cell entries for the changed slots, sorted before being
    /// merged into `entries`.
    pub(super) partial_entries: Vec<([u32; 3], u32)>,
    /// Per-cell pair lists, keyed by the sign-biased cell key in ascending
    /// order. Unaffected cells reuse their list across partial rebuilds.
    pub(super) cell_pairs: Vec<([u32; 3], Vec<BodyPair>)>,
    /// Keys whose pair lists must be recomputed on the current partial run.
    pub(super) affected_cells: Vec<[u32; 3]>,
    /// Whether `cell_pairs` holds a complete snapshot of the current entries.
    /// Built lazily so a fresh scratch (e.g. `find_pairs`) never pays for it.
    pub(super) cell_pairs_built: bool,
    /// Old `BodyId`s of the changed slots, sorted and deduplicated. Pairs
    /// involving any of them are stale and removed on an incremental run.
    pub(super) changed_ids: Vec<BodyId>,
    /// Pairs from the previous run that are still valid, kept in sorted order.
    pub(super) kept_pairs: Vec<BodyPair>,
    /// Freshly generated pairs (affected cells + large-body fallback) before
    /// they are merged into `pairs`.
    pub(super) new_pairs: Vec<BodyPair>,
    /// Widened AABBs the cached candidate list was built for. `Aabb::empty()`
    /// marks a slot that can never satisfy the envelope coverage test.
    pub(super) envelopes: Vec<Aabb>,
    /// Slots whose current AABB escaped their envelope on the most recent
    /// probe, in ascending order. Reused between runs to avoid per-run
    /// allocation.
    pub(super) missed_slots: Vec<u32>,
    /// Candidate pairs freshly generated by an envelope slide, before they
    /// are merged into `candidate_pairs`.
    pub(super) slide_candidates: Vec<(u32, u32)>,
    /// Swap buffer for the sorted merge of slide candidates.
    pub(super) candidate_merge: Vec<(u32, u32)>,
    /// Cell-sharing candidate pairs from the envelope grid, stored as slot
    /// index pairs ordered canonically by the `BodyId`s of the rebuild
    /// snapshot, then sorted/deduped by those ids. Re-filtered with the
    /// current AABBs on a hit.
    pub(super) candidate_pairs: Vec<(u32, u32)>,
    /// Entries of the envelope grid. Kept separate from `entries` so a later
    /// partial rebuild still sees the current-grid layout.
    pub(super) envelope_entries: Vec<([u32; 3], u32)>,
    /// Oversized envelope bodies, separate from `large`.
    pub(super) envelope_large: Vec<u32>,
    /// Whether `envelopes` / `candidate_pairs` describe a completed full run.
    pub(super) envelope_valid: bool,
    /// Cumulative path counters; see [`BroadPhaseRunStats`].
    pub(super) stats: BroadPhaseRunStats,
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
            changed_slots: Vec::new(),
            partial_entries: Vec::new(),
            cell_pairs: Vec::new(),
            affected_cells: Vec::new(),
            cell_pairs_built: false,
            changed_ids: Vec::new(),
            kept_pairs: Vec::new(),
            new_pairs: Vec::new(),
            envelopes: Vec::new(),
            missed_slots: Vec::new(),
            slide_candidates: Vec::new(),
            candidate_merge: Vec::new(),
            candidate_pairs: Vec::new(),
            envelope_entries: Vec::new(),
            envelope_large: Vec::new(),
            envelope_valid: false,
            stats: BroadPhaseRunStats::default(),
        }
    }
}

/// Outcome of the envelope coverage probe. Escaped slots are collected in
/// [`BroadPhaseScratch::missed_slots`].
pub(super) enum EnvelopeCoverage {
    /// Every slot's current AABB is inside its cached envelope; the payload
    /// is the number of slots whose exact AABB changed.
    Hit(usize),
    /// At least one slot escaped its envelope (ids, slot count and cell size
    /// still match); the envelope may be slid to recover.
    Escaped,
    /// Structural mismatch: invalid envelope state, changed cell size, changed
    /// slot count, changed `BodyId`, or an empty/invalid current AABB.
    Invalid,
}

impl BroadPhaseScratch {
    /// Snapshot of the rebuild paths taken so far on this scratch.
    pub fn stats(&self) -> BroadPhaseRunStats {
        self.stats
    }

    /// Classify the current input against the cached envelope state. On
    /// [`EnvelopeCoverage::Escaped`] the escaping slots are stored in
    /// `missed_slots` in ascending order.
    pub(super) fn envelope_coverage(
        &mut self,
        cell_size: f32,
        bodies: &[BodyAabb],
    ) -> EnvelopeCoverage {
        if !self.envelope_valid
            || self.cached_cell_size != cell_size
            || self.envelopes.len() != bodies.len()
            || self.cached_inputs.len() != bodies.len()
        {
            return EnvelopeCoverage::Invalid;
        }
        let mut changed = 0usize;
        self.missed_slots.clear();
        for (index, entry) in bodies.iter().enumerate() {
            let (cached_id, cached_aabb) = self.cached_inputs[index];
            if cached_id != entry.body {
                return EnvelopeCoverage::Invalid;
            }
            if !self.envelopes[index].contains(&entry.aabb) {
                // An empty/invalid current AABB can never be covered (the
                // pre-slide behavior fell back to a full rebuild for it).
                if entry.aabb.is_empty() || !entry.aabb.is_valid() {
                    return EnvelopeCoverage::Invalid;
                }
                self.missed_slots.push(index as u32);
            }
            if cached_aabb != entry.aabb {
                changed += 1;
            }
        }
        if self.missed_slots.is_empty() {
            EnvelopeCoverage::Hit(changed)
        } else {
            EnvelopeCoverage::Escaped
        }
    }

    /// Slide the envelopes of `slots` (ascending, from
    /// `missed_slots`) onto their current AABBs and grow the cached
    /// entries/candidates additively so the candidate list stays a superset.
    ///
    /// Returns `false` when a slide is not possible without a full rebuild:
    /// a slot crosses the large-body threshold in either direction. Stale
    /// entries and candidates are harmless supersets; the caller re-filters
    /// all candidates with the current AABBs, so the output stays identical
    /// to a full rebuild.
    pub(super) fn slide_envelopes(
        &mut self,
        bodies: &[BodyAabb],
        cell_size: f32,
        margin: f32,
        slots: &[u32],
    ) -> bool {
        self.partial_entries.clear();
        self.affected_cells.clear();
        let is_slid = |slot: u32| slots.binary_search(&slot).is_ok();

        for &slot in slots {
            let index = slot as usize;
            let mut widened = bodies[index].aabb;
            widened.expand_by(margin);
            let new_min = cell_coordinate(widened.min, cell_size);
            let new_max = cell_coordinate(widened.max, cell_size);
            let span_x = (new_max.0 - new_min.0 + 1) as usize;
            let span_y = (new_max.1 - new_min.1 + 1) as usize;
            let span_z = (new_max.2 - new_min.2 + 1) as usize;
            let cell_count = span_x.saturating_mul(span_y).saturating_mul(span_z);
            let is_large = self.envelope_large.binary_search(&slot).is_ok();
            if cell_count > MAX_CELLS_PER_BODY {
                // A large slot keeps its pair-with-everyone candidates; a
                // small slot crossing into the large class needs a full
                // rebuild to refresh its candidate set.
                if !is_large {
                    return false;
                }
            } else if is_large {
                return false;
            } else {
                // Add only the cells the previous envelope did not already
                // cover; the merge below also skips duplicates left by older
                // slides.
                let old = self.envelopes[index];
                let old_covered = |x: i32, y: i32, z: i32| -> bool {
                    if old.is_empty() || !old.is_valid() {
                        return false;
                    }
                    let (min, max) = (
                        cell_coordinate(old.min, cell_size),
                        cell_coordinate(old.max, cell_size),
                    );
                    x >= min.0 && x <= max.0 && y >= min.1 && y <= max.1 && z >= min.2 && z <= max.2
                };
                for x in new_min.0..=new_max.0 {
                    for y in new_min.1..=new_max.1 {
                        for z in new_min.2..=new_max.2 {
                            if old_covered(x, y, z) {
                                continue;
                            }
                            let key = [sign_bias(x), sign_bias(y), sign_bias(z)];
                            self.partial_entries.push((key, slot));
                            self.affected_cells.push(key);
                        }
                    }
                }
            }
            self.envelopes[index] = widened;
        }

        if !self.partial_entries.is_empty() {
            self.partial_entries
                .sort_unstable_by_key(|&(key, index)| (key, index));
            self.affected_cells.sort_unstable();
            self.affected_cells.dedup();

            // Merge the two sorted runs into the swap buffer, dropping
            // duplicates (a cell/slot pair already present from an older
            // slide or the original build), then swap back.
            self.temp.clear();
            self.temp.resize(
                self.envelope_entries.len() + self.partial_entries.len(),
                ([0; 3], 0),
            );
            let (mut left, mut right, mut out) = (0, 0, 0);
            while left < self.envelope_entries.len() && right < self.partial_entries.len() {
                if self.envelope_entries[left] < self.partial_entries[right] {
                    self.temp[out] = self.envelope_entries[left];
                    left += 1;
                } else if self.envelope_entries[left] == self.partial_entries[right] {
                    self.temp[out] = self.partial_entries[right];
                    left += 1;
                    right += 1;
                } else {
                    self.temp[out] = self.partial_entries[right];
                    right += 1;
                }
                out += 1;
            }
            while left < self.envelope_entries.len() {
                self.temp[out] = self.envelope_entries[left];
                left += 1;
                out += 1;
            }
            while right < self.partial_entries.len() {
                self.temp[out] = self.partial_entries[right];
                right += 1;
                out += 1;
            }
            std::mem::swap(&mut self.envelope_entries, &mut self.temp);

            // For every newly covered cell, pair each slid slot against all
            // other slots sharing the cell; duplicate pairs are removed by
            // the sorted merge below.
            self.slide_candidates.clear();
            for &key in self.affected_cells.iter() {
                let start = self
                    .envelope_entries
                    .partition_point(|&(cell, _)| cell < key);
                let end = self
                    .envelope_entries
                    .partition_point(|&(cell, _)| cell <= key);
                for offset in start..end {
                    let (cell, slot) = self.envelope_entries[offset];
                    debug_assert_eq!(cell, key);
                    if !is_slid(slot) {
                        continue;
                    }
                    for other in start..end {
                        let (_, other_slot) = self.envelope_entries[other];
                        if other_slot != slot {
                            push_candidate_pair(
                                bodies,
                                slot,
                                other_slot,
                                &mut self.slide_candidates,
                            );
                        }
                    }
                }
            }
            if !self.slide_candidates.is_empty() {
                self.slide_candidates
                    .sort_unstable_by_key(|&(first, second)| {
                        (bodies[first as usize].body, bodies[second as usize].body)
                    });
                // One pair can be generated once per shared cell; adjacent
                // duplicates collapse here before the merge below.
                self.slide_candidates.dedup_by_key(|pair| {
                    let (first, second) = *pair;
                    (bodies[first as usize].body, bodies[second as usize].body)
                });
                // Linear merge of two sorted lists, keeping one copy of
                // pairs present in both.
                self.candidate_merge.clear();
                self.candidate_merge
                    .reserve(self.candidate_pairs.len() + self.slide_candidates.len());
                let (mut i, mut j) = (0, 0);
                let candidate_key = |pair: (u32, u32), bodies: &[BodyAabb]| {
                    (bodies[pair.0 as usize].body, bodies[pair.1 as usize].body)
                };
                while i < self.candidate_pairs.len() && j < self.slide_candidates.len() {
                    let existing = self.candidate_pairs[i];
                    let fresh = self.slide_candidates[j];
                    let (existing_key, fresh_key) = (
                        candidate_key(existing, bodies),
                        candidate_key(fresh, bodies),
                    );
                    let order = existing_key.cmp(&fresh_key);
                    match order {
                        std::cmp::Ordering::Less => {
                            self.candidate_merge.push(existing);
                            i += 1;
                        }
                        std::cmp::Ordering::Greater => {
                            self.candidate_merge.push(fresh);
                            j += 1;
                        }
                        std::cmp::Ordering::Equal => {
                            self.candidate_merge.push(existing);
                            i += 1;
                            j += 1;
                        }
                    }
                }
                self.candidate_merge
                    .extend_from_slice(&self.candidate_pairs[i..]);
                self.candidate_merge
                    .extend_from_slice(&self.slide_candidates[j..]);
                std::mem::swap(&mut self.candidate_pairs, &mut self.candidate_merge);
            }
        }
        true
    }
}
