//! Contact impulse cache used for warm starting.
//!
//! The solver's [`proton::solver::ContactImpulse`] values are only useful if the
//! same contact row is found again next step. Rows are matched by body pair and
//! by the contact point expressed in body B's local space, so a moving body's
//! local feature survives the step. Entries are rebuilt every step from the
//! contacts that were actually solved, which prunes contacts that disappeared.
//!
//! A whole step is matched as one session: each cached row can feed at most
//! one current row, so a multi-point manifold cannot replay the same impulse
//! into several of its points. Matching stays geometric (local point + normal),
//! not SDK vertex-id based.

use std::sync::Arc;

use crate::base_math::{Vec4, Vec4Ext};
use crate::phys_collide::support::GskFeatures;
use crate::phys_solver::{ContactImpulse, FrictionFeedback};
use crate::phys_types::BodyId;

/// Maximum distance (in metres) between the current contact point and a cached
/// point for the two to be treated as the same feature.
pub(crate) const MATCH_DISTANCE: f32 = 0.05;

/// Minimum dot product between the current and cached normal for a match.
pub(crate) const MATCH_NORMAL_DOT: f32 = 0.9;

/// Identity of a contact row across steps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ContactKey {
    /// Body A (lower broad-phase pair id).
    pub body_a: BodyId,
    /// Body B (manifold normal points from B to A).
    pub body_b: BodyId,
    /// Contact point on B in B's local space.
    pub local_point_b: Vec4,
    /// Contact normal (B → A) in world space.
    pub normal: Vec4,
}

#[derive(Clone, Copy, Debug)]
struct CachedContact {
    key: ContactKey,
    impulse: ContactImpulse,
    /// Last step's continuous `m_frictionRhsMultiplier` subset in `[0, 1]`
    /// (0 = no effective friction, 1 = unsaturated).
    friction_fraction: f32,
    /// Velocity RHS of the friction Jacobian for the next step.
    friction_rhs: FrictionFeedback,
}

/// Warm-start state returned for one matched contact row.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct CachedContactState {
    pub(crate) impulse: ContactImpulse,
    pub(crate) friction_fraction: f32,
    pub(crate) friction_rhs: FrictionFeedback,
}

/// Per-world contact impulse cache (`hknpContactCache` subset).
#[derive(Clone, Debug, Default)]
pub(crate) struct ContactImpulseCache {
    entries: Vec<CachedContact>,
}

impl ContactImpulseCache {
    /// Match a step's contact rows in one deterministic pass.
    ///
    /// Rows are resolved in input order (the final solver-row order). For each
    /// row the nearest still-unused cached entry of the same body pair with a
    /// similar normal and a point within [`MATCH_DISTANCE`] wins; ties keep the
    /// entry inserted first. A cached entry is consumed by the row it matched,
    /// so two nearby points of one manifold cannot both replay the same
    /// impulse. Unmatched rows get a zeroed state.
    pub(crate) fn match_session(&self, keys: &[ContactKey]) -> Vec<CachedContactState> {
        let mut used = vec![false; self.entries.len()];
        let mut results = Vec::with_capacity(keys.len());
        for key in keys {
            let mut best: Option<(f32, usize)> = None;
            for (index, entry) in self.entries.iter().enumerate() {
                if used[index] || entry.key.body_a != key.body_a || entry.key.body_b != key.body_b {
                    continue;
                }
                if entry.key.normal.dot3(key.normal) < MATCH_NORMAL_DOT {
                    continue;
                }
                let distance = (entry.key.local_point_b - key.local_point_b).length3();
                if distance > MATCH_DISTANCE {
                    continue;
                }
                if best.is_none_or(|(best_distance, _)| distance < best_distance) {
                    best = Some((distance, index));
                }
            }
            match best {
                Some((_, index)) => {
                    used[index] = true;
                    results.push(CachedContactState {
                        impulse: self.entries[index].impulse,
                        friction_fraction: self.entries[index].friction_fraction,
                        friction_rhs: self.entries[index].friction_rhs,
                    });
                }
                None => results.push(CachedContactState::default()),
            }
        }
        results
    }

    /// Find the cached warm-start state for `key`, or a zeroed state.
    ///
    /// Single-row form of [`Self::match_session`], kept for isolated lookups.
    #[cfg(test)]
    pub(crate) fn match_state(&self, key: ContactKey) -> CachedContactState {
        self.match_session(&[key])[0]
    }

    /// Find the cached impulse for `key`, or a zero impulse.
    #[cfg(test)]
    pub(crate) fn match_impulse(&self, key: ContactKey) -> ContactImpulse {
        self.match_state(key).impulse
    }

    /// Replace the cache with this step's solved rows.
    #[cfg(test)]
    pub(crate) fn replace(
        &mut self,
        entries: impl Iterator<Item = (ContactKey, ContactImpulse, f32)>,
    ) {
        self.replace_with_rhs(
            entries.map(|(key, impulse, fraction)| {
                (key, impulse, fraction, FrictionFeedback::default())
            }),
        );
    }

    /// Replace the cache with solved rows including velocity RHS feedback.
    pub(crate) fn replace_with_rhs(
        &mut self,
        entries: impl Iterator<Item = (ContactKey, ContactImpulse, f32, FrictionFeedback)>,
    ) {
        self.entries.clear();
        self.entries.extend(
            entries.map(
                |(key, impulse, friction_fraction, friction_rhs)| CachedContact {
                    key,
                    impulse,
                    friction_fraction,
                    friction_rhs,
                },
            ),
        );
    }

    /// Drop all cached impulses.
    pub(crate) fn clear(&mut self) {
        self.entries.clear();
    }

    /// Number of cached contact rows.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }
}

/// Previous-step velocity property of one body pair
/// (`hknpRestitutionModifier::Property` subset).
///
/// The restitution modifier stores the pair's motion velocities each step and
/// recomputes per-point velocities against the current manifold geometry, so
/// only these three vectors need to persist.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct RestitutionVelocities {
    /// `motionA.getLinearVelocity() - motionB.getLinearVelocity()`.
    pub(crate) relative_linear: Vec4,
    /// `motionA.getAngularVelocityLocal()` (world space in this port).
    pub(crate) angular_a: Vec4,
    /// `motionB.getAngularVelocityLocal()` (world space in this port).
    pub(crate) angular_b: Vec4,
}

/// Per-world restitution velocity cache, keyed by the manifold body pair.
///
/// Entries only exist for pairs whose combined material restitution is
/// non-zero (the SDK modifier early-returns and never updates the property
/// otherwise). The cache is rebuilt every step from the manifolds that ran
/// the restitution check, which prunes vanished pairs.
#[derive(Clone, Debug, Default)]
pub(crate) struct RestitutionCache {
    entries: Vec<((BodyId, BodyId), RestitutionVelocities)>,
}

impl RestitutionCache {
    /// Get the stored velocities for `pair`, or zeros for a new pair
    /// (`allocateProperty` + `memZeroOne` semantics).
    pub(crate) fn get(&self, pair: (BodyId, BodyId)) -> RestitutionVelocities {
        self.entries
            .iter()
            .find(|entry| entry.0 == pair)
            .map(|entry| entry.1)
            .unwrap_or_default()
    }

    /// Replace the cache with this step's restitution pairs.
    pub(crate) fn replace(
        &mut self,
        entries: impl Iterator<Item = ((BodyId, BodyId), RestitutionVelocities)>,
    ) {
        self.entries.clear();
        self.entries.extend(entries);
    }

    /// Drop all cached velocities.
    pub(crate) fn clear(&mut self) {
        self.entries.clear();
    }

    /// Number of cached pairs.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }
}

/// Identity of one persisted GSK warm-start simplex.
///
/// Body ids are normalized before construction so the two broad-phase pair
/// orders share one entry. Shape pointers and body versions invalidate the
/// entry when a body's shape or mass/shape configuration changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GskCacheKey {
    pub(crate) body_a: BodyId,
    pub(crate) body_b: BodyId,
    shape_a: usize,
    shape_b: usize,
    version_a: u64,
    version_b: u64,
}

impl GskCacheKey {
    pub(crate) fn new(
        body_a: BodyId,
        shape_a: &Arc<dyn crate::phys_shape::Shape>,
        version_a: u64,
        body_b: BodyId,
        shape_b: &Arc<dyn crate::phys_shape::Shape>,
        version_b: u64,
    ) -> Self {
        let ptr_a = Arc::as_ptr(shape_a) as *const () as usize;
        let ptr_b = Arc::as_ptr(shape_b) as *const () as usize;
        if body_a < body_b {
            Self {
                body_a,
                body_b,
                shape_a: ptr_a,
                shape_b: ptr_b,
                version_a,
                version_b,
            }
        } else {
            Self {
                body_a: body_b,
                body_b: body_a,
                shape_a: ptr_b,
                shape_b: ptr_a,
                version_a: version_b,
                version_b: version_a,
            }
        }
    }
}

/// Read-only snapshot of cached GSK witnesses for one step.
pub(crate) type GskSnapshot = Vec<(GskCacheKey, GskFeatures)>;

/// Per-world GSK feature cache (`hknpGskCollisionCache` subset).
///
/// Entries are rebuilt from the contacts that actually produced GJK results;
/// vanished pairs disappear naturally. The cache is opt-in and never changes
/// the manifold formulas — it only supplies a starting simplex.
#[derive(Clone, Debug, Default)]
pub(crate) struct GskCache {
    entries: GskSnapshot,
}

impl GskCache {
    pub(crate) fn snapshot(&self) -> GskSnapshot {
        self.entries.clone()
    }

    #[cfg(test)]
    pub(crate) fn contains(&self, key: &GskCacheKey) -> bool {
        self.entries.iter().any(|(entry, _)| entry == key)
    }

    pub(crate) fn replace(&mut self, entries: impl Iterator<Item = (GskCacheKey, GskFeatures)>) {
        self.entries.clear();
        self.entries.extend(entries);
    }

    pub(crate) fn clear(&mut self) {
        self.entries.clear();
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::phys_shape::{BoxShape, Shape};

    fn key(body_a: u64, local_x: f32, normal: Vec4) -> ContactKey {
        ContactKey {
            body_a: BodyId::new(body_a),
            body_b: BodyId::new(body_a + 1),
            local_point_b: Vec4::from_xyz(local_x, 0.0, 0.0),
            normal,
        }
    }

    fn impulse(normal: f32) -> ContactImpulse {
        ContactImpulse {
            normal,
            tangent_1: 0.0,
            tangent_2: 0.0,
        }
    }

    #[test]
    fn gsk_cache_key_normalizes_pair_and_invalidates_shape() {
        let a: Arc<dyn Shape> = Arc::new(BoxShape::with_convex_radius(Vec4::splat(1.0), 0.0));
        let b: Arc<dyn Shape> = Arc::new(BoxShape::with_convex_radius(Vec4::splat(0.5), 0.0));
        let id_a = BodyId::new(7);
        let id_b = BodyId::new(3);
        let forward = GskCacheKey::new(id_a, &a, 1, id_b, &b, 2);
        let reversed = GskCacheKey::new(id_b, &b, 2, id_a, &a, 1);
        assert_eq!(forward, reversed);

        let mut cache = GskCache::default();
        let features: GskFeatures = Vec::new();
        cache.replace([(forward, features)].into_iter());
        assert!(cache.contains(&reversed));
        assert_eq!(cache.len(), 1);

        let changed_version = GskCacheKey::new(id_a, &a, 2, id_b, &b, 2);
        assert!(!cache.contains(&changed_version));
        cache.clear();
        assert!(cache.snapshot().is_empty());
    }

    #[test]
    fn matching_row_returns_cached_impulse() {
        let mut cache = ContactImpulseCache::default();
        cache.replace([(key(1, 0.0, Vec4::Y), impulse(2.0), 1.0)].into_iter());
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.match_impulse(key(1, 0.0, Vec4::Y)).normal, 2.0);
        // Slightly displaced point still matches (within MATCH_DISTANCE).
        assert_eq!(cache.match_impulse(key(1, 0.02, Vec4::Y)).normal, 2.0);
    }

    #[test]
    fn distant_point_or_flipped_normal_does_not_match() {
        let mut cache = ContactImpulseCache::default();
        cache.replace([(key(1, 0.0, Vec4::Y), impulse(2.0), 1.0)].into_iter());
        assert_eq!(
            cache.match_impulse(key(1, MATCH_DISTANCE * 2.0, Vec4::Y)),
            ContactImpulse::default()
        );
        assert_eq!(
            cache.match_impulse(key(1, 0.0, Vec4::X)),
            ContactImpulse::default()
        );
    }

    #[test]
    fn different_body_pair_does_not_match() {
        let mut cache = ContactImpulseCache::default();
        cache.replace([(key(1, 0.0, Vec4::Y), impulse(2.0), 1.0)].into_iter());
        assert_eq!(
            cache.match_impulse(key(3, 0.0, Vec4::Y)),
            ContactImpulse::default()
        );
    }

    #[test]
    fn nearest_of_two_rows_wins() {
        let mut cache = ContactImpulseCache::default();
        cache.replace(
            [
                (key(1, 0.0, Vec4::Y), impulse(1.0), 0.0),
                (key(1, 0.03, Vec4::Y), impulse(3.0), 1.0),
            ]
            .into_iter(),
        );
        assert_eq!(cache.match_impulse(key(1, 0.025, Vec4::Y)).normal, 3.0);
        assert_eq!(
            cache.match_state(key(1, 0.025, Vec4::Y)).friction_fraction,
            1.0
        );
        assert_eq!(
            cache.match_state(key(1, 0.0, Vec4::Y)).friction_fraction,
            0.0
        );
    }

    #[test]
    fn session_replays_each_cached_row_only_once() {
        let mut cache = ContactImpulseCache::default();
        cache.replace(
            [
                (key(1, 0.0, Vec4::Y), impulse(1.0), 0.0),
                (key(1, 0.03, Vec4::Y), impulse(3.0), 1.0),
            ]
            .into_iter(),
        );
        let states = cache.match_session(&[key(1, 0.0, Vec4::Y), key(1, 0.0, Vec4::Y)]);
        assert_eq!(states[0].impulse.normal, 1.0);
        assert_eq!(states[1].impulse.normal, 3.0);
    }

    #[test]
    fn session_matches_reordered_multi_point_rows() {
        let mut cache = ContactImpulseCache::default();
        cache.replace(
            [
                (key(1, 0.0, Vec4::Y), impulse(1.0), 0.25),
                (key(1, 0.03, Vec4::Y), impulse(3.0), 0.75),
            ]
            .into_iter(),
        );
        let states = cache.match_session(&[key(1, 0.03, Vec4::Y), key(1, 0.0, Vec4::Y)]);
        assert_eq!(states[0].impulse.normal, 3.0);
        assert_eq!(states[0].friction_fraction, 0.75);
        assert_eq!(states[1].impulse.normal, 1.0);
        assert_eq!(states[1].friction_fraction, 0.25);
    }

    #[test]
    fn session_ties_keep_insertion_order() {
        let mut cache = ContactImpulseCache::default();
        cache.replace(
            [
                (key(1, 0.0, Vec4::Y), impulse(1.0), 0.0),
                (key(1, 0.0, Vec4::Y), impulse(2.0), 1.0),
            ]
            .into_iter(),
        );
        let states = cache.match_session(&[key(1, 0.0, Vec4::Y), key(1, 0.0, Vec4::Y)]);
        assert_eq!(states[0].impulse.normal, 1.0);
        assert_eq!(states[1].impulse.normal, 2.0);
    }

    #[test]
    fn session_rejects_other_pairs_and_flipped_normals() {
        let mut cache = ContactImpulseCache::default();
        cache.replace([(key(1, 0.0, Vec4::Y), impulse(2.0), 1.0)].into_iter());
        let states = cache.match_session(&[key(1, 0.0, Vec4::X), key(5, 0.0, Vec4::Y)]);
        assert_eq!(states[0], CachedContactState::default());
        assert_eq!(states[1], CachedContactState::default());
    }

    #[test]
    fn session_leaves_unmatched_rows_at_zero() {
        let mut cache = ContactImpulseCache::default();
        cache.replace([(key(1, 0.0, Vec4::Y), impulse(2.0), 1.0)].into_iter());
        let states =
            cache.match_session(&[key(1, MATCH_DISTANCE * 2.0, Vec4::Y), key(1, 0.0, Vec4::Y)]);
        assert_eq!(states[0], CachedContactState::default());
        assert_eq!(states[1].impulse.normal, 2.0);
    }

    #[test]
    fn missing_row_returns_zero_impulse_and_zero_fraction() {
        let cache = ContactImpulseCache::default();
        assert_eq!(
            cache.match_state(key(1, 0.0, Vec4::Y)),
            CachedContactState {
                impulse: ContactImpulse::default(),
                friction_fraction: 0.0,
                friction_rhs: FrictionFeedback::default(),
            }
        );
    }

    #[test]
    fn replace_prunes_stale_rows() {
        let mut cache = ContactImpulseCache::default();
        cache.replace([(key(1, 0.0, Vec4::Y), impulse(2.0), 1.0)].into_iter());
        cache.replace([(key(7, 0.0, Vec4::Y), impulse(1.0), 0.0)].into_iter());
        assert_eq!(cache.len(), 1);
        assert_eq!(
            cache.match_impulse(key(1, 0.0, Vec4::Y)),
            ContactImpulse::default()
        );
        cache.clear();
        assert_eq!(cache.len(), 0);
    }

    #[test]
    fn restitution_cache_defaults_to_zero_and_prunes() {
        let pair = (BodyId::new(1), BodyId::new(2));
        let other = (BodyId::new(3), BodyId::new(4));
        let mut cache = RestitutionCache::default();
        assert_eq!(cache.get(pair), RestitutionVelocities::default());
        cache.replace([other].into_iter().map(|p| {
            (
                p,
                RestitutionVelocities {
                    relative_linear: Vec4::from_xyz(0.0, -2.0, 0.0),
                    angular_a: Vec4::ZERO,
                    angular_b: Vec4::ZERO,
                },
            )
        }));
        assert_eq!(cache.len(), 1);
        assert_eq!(
            cache.get(other).relative_linear,
            Vec4::from_xyz(0.0, -2.0, 0.0)
        );
        // A pair that skips the restitution check loses its property.
        cache.replace(std::iter::empty());
        assert_eq!(cache.get(other), RestitutionVelocities::default());
    }

    #[test]
    fn friction_rhs_is_carried_by_match_and_replace() {
        let mut cache = ContactImpulseCache::default();
        let key = key(1, 0.0, Vec4::Y);
        let feedback = FrictionFeedback {
            tangent_1: 0.25,
            tangent_2: -0.5,
            angular: 0.125,
        };
        cache.replace_with_rhs([(key, impulse(2.0), 1.0, feedback)].into_iter());
        assert_eq!(cache.match_state(key).friction_rhs, feedback);
        cache.replace([(key, impulse(2.0), 1.0)].into_iter());
        assert_eq!(
            cache.match_state(key).friction_rhs,
            FrictionFeedback::default()
        );
    }
}
