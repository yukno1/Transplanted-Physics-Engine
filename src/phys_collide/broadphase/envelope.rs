//! Envelope candidate cache: widened AABBs and their cell-sharing pairs.

use crate::base_math::Aabb;

use super::cell::{MAX_CELLS_PER_BODY, cell_coordinate, radix_sort_entries, sign_bias};
use super::types::BodyAabb;

/// Reusable buffers for an envelope rebuild, grouped to keep the helper's
/// argument list small.
pub(super) struct EnvelopeBuffers<'a> {
    pub(super) envelopes: &'a mut Vec<Aabb>,
    pub(super) candidate_pairs: &'a mut Vec<(u32, u32)>,
    pub(super) entries: &'a mut Vec<([u32; 3], u32)>,
    pub(super) large: &'a mut Vec<u32>,
    pub(super) temp: &'a mut Vec<([u32; 3], u32)>,
    pub(super) counts: &'a mut [usize; 256],
}

/// Append a slot-index pair ordered canonically by the current `BodyId`s.
pub(super) fn push_candidate_pair(
    bodies: &[BodyAabb],
    first: u32,
    second: u32,
    out: &mut Vec<(u32, u32)>,
) {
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
pub(super) fn build_envelope_cache(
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
