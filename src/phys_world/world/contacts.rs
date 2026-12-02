//! Broad-phase candidate generation and narrow-phase contact collection.

use std::sync::Arc;

use crate::phys_collide::{BodyAabb, BodyPair, collide_with_tolerance};
use crate::phys_types::{BodyId, CollisionFlags};
use crate::phys_world::ContactManifold;
use crate::phys_world::tasks::{
    ParallelDispatch, collect_contacts as collect_contacts_with_dispatch,
};

use super::{ContactCandidate, World};

impl World {
    pub fn collect_contacts(&self) -> Vec<ContactManifold> {
        contacts_from_candidates(&self.contact_candidates(), self.cinfo.collision_tolerance)
    }

    /// Parallel narrow-phase variant of [`World::collect_contacts`].
    ///
    /// Work is partitioned into deterministic contiguous chunks with
    /// `proton::thread::parallel_for_chunks`; chunk results are sorted back into
    /// broad-phase pair order before returning.
    pub fn collect_contacts_parallel(&self, threads: usize) -> Vec<ContactManifold> {
        let candidates = self.contact_candidates();
        collect_contacts_with_dispatch(
            &candidates,
            self.cinfo.collision_tolerance,
            ParallelDispatch::Scoped(threads),
        )
    }

    /// Leaf keys for one narrow-phase trigger pair.
    ///
    /// Witness points are resolved through the shared `phys-collide` helper so
    /// world-level events and query-side diagnostics use the same leaf key
    /// encoding. Convex hulls, meshes, height fields and compounds can produce

    fn contact_candidates(&self) -> Vec<ContactCandidate> {
        let entries: Vec<BodyAabb> = self
            .bodies
            .iter()
            .map(|body| BodyAabb::new(body.id, body.aabb))
            .collect();
        let pairs = self.broad_phase.find_pairs(&entries);
        self.contact_candidates_from_pairs(&pairs)
    }

    /// Step-path variant of [`World::contact_candidates`] reusing the
    /// world-owned broad-phase scratch buffers to avoid per-step allocation.
    pub(super) fn contact_candidates_scratch(&mut self) -> Vec<ContactCandidate> {
        self.broad_phase_entries.clear();
        self.broad_phase_entries.extend(
            self.bodies
                .iter()
                .map(|body| BodyAabb::new(body.id, body.aabb)),
        );
        let pairs = self
            .broad_phase
            .find_pairs_scratch(&self.broad_phase_entries, &mut self.broad_phase_scratch)
            .to_vec();
        self.contact_candidates_from_pairs(&pairs)
    }

    fn contact_candidates_from_pairs(&self, pairs: &[BodyPair]) -> Vec<ContactCandidate> {
        // Constraints with `DISABLE_COLLISIONS` suppress contact generation
        // between their two bodies (the SDK's constraint-pair filter).
        let blocked: std::collections::HashSet<(BodyId, BodyId)> = self
            .joints
            .iter()
            .flatten()
            .filter(|slot| slot.enabled && !slot.collisions_enabled)
            .map(|slot| {
                let (body_a, body_b) = slot.joint.bodies();
                if body_a < body_b {
                    (body_a, body_b)
                } else {
                    (body_b, body_a)
                }
            })
            .collect();

        let mut candidates = Vec::new();
        for pair in pairs {
            let key = if pair.a < pair.b {
                (pair.a, pair.b)
            } else {
                (pair.b, pair.a)
            };
            if blocked.contains(&key) {
                continue;
            }
            let (Some(body_a), Some(body_b)) = (self.bodies.get(pair.a), self.bodies.get(pair.b))
            else {
                continue;
            };
            if !body_a.is_dynamic() && !body_b.is_dynamic() {
                continue;
            }
            // Sleeping bodies skip narrow phase against each other and against
            // static geometry; an active or keyframed partner still wakes them.
            let sleep_a = self.is_sleeping(pair.a);
            let sleep_b = self.is_sleeping(pair.b);
            if (sleep_a && sleep_b)
                || (sleep_a && body_b.is_static())
                || (sleep_b && body_a.is_static())
            {
                continue;
            }
            if body_a.flags.contains(CollisionFlags::DONT_COLLIDE)
                || body_b.flags.contains(CollisionFlags::DONT_COLLIDE)
            {
                continue;
            }
            // `hknpCollisionFilter::isCollisionEnabled` body-pair overload.
            if let Some(filter) = &self.collision_filter {
                if !filter.is_body_pair_enabled(
                    pair.a,
                    body_a.collision_filter_info,
                    pair.b,
                    body_b.collision_filter_info,
                ) {
                    continue;
                }
            }
            candidates.push(ContactCandidate {
                body_a: pair.a,
                body_b: pair.b,
                shape_a: Arc::clone(&body_a.shape),
                transform_a: body_a.transform,
                shape_b: Arc::clone(&body_b.shape),
                transform_b: body_b.transform,
            });
        }
        candidates
    }
}

pub(crate) fn contacts_from_candidates(
    candidates: &[ContactCandidate],
    tolerance: f32,
) -> Vec<ContactManifold> {
    candidates
        .iter()
        .filter_map(|candidate| collide_candidate(candidate, tolerance))
        .collect()
}

pub(crate) fn collide_candidate(
    candidate: &ContactCandidate,
    tolerance: f32,
) -> Option<ContactManifold> {
    collide_with_tolerance(
        candidate.shape_a.as_ref(),
        &candidate.transform_a,
        candidate.shape_b.as_ref(),
        &candidate.transform_b,
        tolerance,
    )
    .map(|manifold| ContactManifold {
        body_a: candidate.body_a,
        body_b: candidate.body_b,
        manifold,
    })
}
