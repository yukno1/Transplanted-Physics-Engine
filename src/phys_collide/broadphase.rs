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
    /// Optional AABB envelope margin, expressed in cells. When set, the
    /// scratch caches a widened AABB per slot and the cell-sharing candidate
    /// pairs of that envelope; a run whose inputs still fit the envelope can
    /// reuse those candidates instead of rebuilding the grid. `None` keeps
    /// the original exact-match / partial / full paths only.
    pub envelope_margin_cells: Option<f32>,
}

impl Default for BroadPhaseConfig {
    fn default() -> Self {
        Self {
            cell_size: 2.0,
            envelope_margin_cells: None,
        }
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
        Self {
            cell_size,
            envelope_margin_cells: None,
        }
    }

    /// Enable the envelope fast path with a margin of `margin_cells` cells.
    ///
    /// # Panics
    ///
    /// Panics in debug builds for a negative or non-finite margin.
    pub fn with_envelope_margin_cells(mut self, margin_cells: f32) -> Self {
        debug_assert!(
            margin_cells >= 0.0 && margin_cells.is_finite(),
            "invalid broad-phase envelope margin"
        );
        self.envelope_margin_cells = Some(margin_cells);
        self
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
    /// Sorted slot indices whose inputs changed since the cached run. Used by
    /// the partial rebuild path; empty when a full rebuild is required.
    changed_slots: Vec<u32>,
    /// Newly computed cell entries for the changed slots, sorted before being
    /// merged into `entries`.
    partial_entries: Vec<([u32; 3], u32)>,
    /// Per-cell pair lists, keyed by the sign-biased cell key in ascending
    /// order. Unaffected cells reuse their list across partial rebuilds.
    cell_pairs: Vec<([u32; 3], Vec<BodyPair>)>,
    /// Keys whose pair lists must be recomputed on the current partial run.
    affected_cells: Vec<[u32; 3]>,
    /// Whether `cell_pairs` holds a complete snapshot of the current entries.
    /// Built lazily so a fresh scratch (e.g. `find_pairs`) never pays for it.
    cell_pairs_built: bool,
    /// Old `BodyId`s of the changed slots, sorted and deduplicated. Pairs
    /// involving any of them are stale and removed on an incremental run.
    changed_ids: Vec<BodyId>,
    /// Pairs from the previous run that are still valid, kept in sorted order.
    kept_pairs: Vec<BodyPair>,
    /// Freshly generated pairs (affected cells + large-body fallback) before
    /// they are merged into `pairs`.
    new_pairs: Vec<BodyPair>,
    /// Widened AABBs the cached candidate list was built for. `Aabb::empty()`
    /// marks a slot that can never satisfy the envelope coverage test.
    envelopes: Vec<Aabb>,
    /// Slots whose current AABB escaped their envelope on the most recent
    /// probe, in ascending order. Reused between runs to avoid per-run
    /// allocation.
    missed_slots: Vec<u32>,
    /// Candidate pairs freshly generated by an envelope slide, before they
    /// are merged into `candidate_pairs`.
    slide_candidates: Vec<(u32, u32)>,
    /// Swap buffer for the sorted merge of slide candidates.
    candidate_merge: Vec<(u32, u32)>,
    /// Cell-sharing candidate pairs from the envelope grid, stored as slot
    /// index pairs ordered canonically by the `BodyId`s of the rebuild
    /// snapshot, then sorted/deduped by those ids. Re-filtered with the
    /// current AABBs on a hit.
    candidate_pairs: Vec<(u32, u32)>,
    /// Entries of the envelope grid. Kept separate from `entries` so a later
    /// partial rebuild still sees the current-grid layout.
    envelope_entries: Vec<([u32; 3], u32)>,
    /// Oversized envelope bodies, separate from `large`.
    envelope_large: Vec<u32>,
    /// Whether `envelopes` / `candidate_pairs` describe a completed full run.
    envelope_valid: bool,
    /// Cumulative path counters; see [`BroadPhaseRunStats`].
    stats: BroadPhaseRunStats,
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
enum EnvelopeCoverage {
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
    fn envelope_coverage(&mut self, cell_size: f32, bodies: &[BodyAabb]) -> EnvelopeCoverage {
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
    fn slide_envelopes(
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

/// Reusable buffers for an envelope rebuild, grouped to keep the helper's
/// argument list small.
struct EnvelopeBuffers<'a> {
    envelopes: &'a mut Vec<Aabb>,
    candidate_pairs: &'a mut Vec<(u32, u32)>,
    entries: &'a mut Vec<([u32; 3], u32)>,
    large: &'a mut Vec<u32>,
    temp: &'a mut Vec<([u32; 3], u32)>,
    counts: &'a mut [usize; 256],
}

/// Append a slot-index pair ordered canonically by the current `BodyId`s.
fn push_candidate_pair(bodies: &[BodyAabb], first: u32, second: u32, out: &mut Vec<(u32, u32)>) {
    let a = bodies[first as usize].body;
    let b = bodies[second as usize].body;
    if a <= b {
        out.push((first, second));
    } else {
        out.push((second, first));
    }
}

/// Rebuild the widened AABBs and the cell-sharing candidate set from a full
/// run. Candidates are a superset of every pair that can overlap while the
/// current AABBs stay inside their envelopes, so a later run only has to
/// re-filter them with the current AABBs to reproduce the full pair set.
fn build_envelope_cache(
    bodies: &[BodyAabb],
    cell_size: f32,
    margin: f32,
    buffers: &mut EnvelopeBuffers<'_>,
) -> bool {
    let EnvelopeBuffers {
        envelopes,
        candidate_pairs,
        entries: envelope_entries,
        large: envelope_large,
        temp,
        counts,
    } = buffers;
    envelopes.clear();
    for entry in bodies.iter() {
        if entry.aabb.is_empty() || !entry.aabb.is_valid() {
            envelopes.push(Aabb::empty());
        } else {
            let mut widened = entry.aabb;
            widened.expand_by(margin);
            envelopes.push(widened);
        }
    }

    envelope_entries.clear();
    envelope_large.clear();
    for (index, aabb) in envelopes.iter().enumerate() {
        if aabb.is_empty() || !aabb.is_valid() {
            continue;
        }
        let min = cell_coordinate(aabb.min, cell_size);
        let max = cell_coordinate(aabb.max, cell_size);
        let span_x = (max.0 - min.0 + 1) as usize;
        let span_y = (max.1 - min.1 + 1) as usize;
        let span_z = (max.2 - min.2 + 1) as usize;
        let cell_count = span_x.saturating_mul(span_y).saturating_mul(span_z);
        if cell_count > MAX_CELLS_PER_BODY {
            envelope_large.push(index as u32);
            continue;
        }
        for x in min.0..=max.0 {
            for y in min.1..=max.1 {
                for z in min.2..=max.2 {
                    let key = [sign_bias(x), sign_bias(y), sign_bias(z)];
                    envelope_entries.push((key, index as u32));
                }
            }
        }
    }
    radix_sort_entries(envelope_entries, temp, counts);

    candidate_pairs.clear();
    let mut run_start = 0;
    while run_start < envelope_entries.len() {
        let cell = envelope_entries[run_start].0;
        let mut run_end = run_start + 1;
        while run_end < envelope_entries.len() && envelope_entries[run_end].0 == cell {
            run_end += 1;
        }
        for offset in run_start..run_end {
            for other in (offset + 1)..run_end {
                push_candidate_pair(
                    bodies,
                    envelope_entries[offset].1,
                    envelope_entries[other].1,
                    candidate_pairs,
                );
            }
        }
        run_start = run_end;
    }
    for &large in envelope_large.iter() {
        for index in 0..bodies.len() {
            if index as u32 != large {
                push_candidate_pair(bodies, large, index as u32, candidate_pairs);
            }
        }
    }
    candidate_pairs.sort_unstable_by_key(|&(first, second)| {
        (bodies[first as usize].body, bodies[second as usize].body)
    });
    candidate_pairs
        .dedup_by_key(|pair| (bodies[pair.0 as usize].body, bodies[pair.1 as usize].body));
    true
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

/// Generate the overlapping pairs inside one contiguous cell run.
///
/// Shared by the full build, the cached per-cell rebuild, and the uncached
/// direct path so all three produce byte-identical pair lists.
fn generate_run_pairs(bodies: &[BodyAabb], run: &[([u32; 3], u32)], pairs: &mut Vec<BodyPair>) {
    for (offset, &(_, first)) in run.iter().enumerate() {
        for &(_, second) in &run[offset + 1..] {
            add_pair(pairs, bodies, first, second);
        }
    }
}

/// Merge two sorted, internally deduplicated pair lists into `out`, skipping
/// duplicates across the inputs. `BodyPair`'s derived order is identical to
/// `(a.value(), b.value())`, so the result matches a full sort + dedup.
fn merge_pair_lists(left: &[BodyPair], right: &[BodyPair], out: &mut Vec<BodyPair>) {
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
            BroadPhaseRunStats {
                runs: 1,
                full_runs: 1,
                last_changed_slots: 16,
                max_changed_slots: 16,
                ..BroadPhaseRunStats::default()
            }
        );

        // Identical inputs take the cached fast path.
        broadphase.find_pairs_scratch(&bodies, &mut scratch);
        assert_eq!(
            scratch.stats(),
            BroadPhaseRunStats {
                runs: 2,
                unchanged_runs: 1,
                full_runs: 1,
                last_changed_slots: 0,
                max_changed_slots: 16,
                ..BroadPhaseRunStats::default()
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
            BroadPhaseRunStats {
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
            BroadPhaseRunStats {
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
}
