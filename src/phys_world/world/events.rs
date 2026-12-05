//! World signals, contact modifiers, solver-data hooks and trigger events.

use std::collections::BTreeSet;
use std::sync::Arc;

use crate::base_math::Vec4;
use crate::phys_collide::{BodyAabb, closest_points, leaf_key_at_local_point_with_layout};
use crate::phys_types::{BodyId, CollisionFlags, ShapeKey};
use crate::phys_world::contact_modifier::{ContactModifier, ContactModifierId};
use crate::phys_world::events::TriggerEvent;
use crate::phys_world::signals::{PostSolveConnectionId, PostSolveSignal, TriggerConnectionId};
use crate::phys_world::solver_data::{SolverDataHook, SolverDataHookId};
use crate::phys_world::{
    PostCollideConnectionId, PostCollideSignal, PostSolveEvent, TriggerSignal,
};

use super::{TriggerPairKey, World};

impl World {
    /// Subscribe to the world's post-solve signal (`hknpWorld::m_postSolve`).
    ///
    /// The listener receives a copyable [`PostSolveEvent`] after integration;
    /// it cannot borrow the world mutably. Callbacks run at the end of every
    /// [`Self::step`] / [`Self::step_with_threads`] in subscription order.
    pub fn subscribe_post_solve<F>(&self, listener: F) -> PostSolveConnectionId
    where
        F: Fn(&PostSolveEvent) + Send + Sync + 'static,
    {
        self.post_solve_signal.subscribe(listener)
    }

    /// Remove a previously registered post-solve subscription.
    pub fn unsubscribe_post_solve(&self, id: PostSolveConnectionId) -> bool {
        self.post_solve_signal.unsubscribe(id)
    }

    /// Read-only view of the world's post-solve signal.
    pub fn post_solve_signal(&self) -> &PostSolveSignal {
        &self.post_solve_signal
    }

    pub fn set_body_trigger(&mut self, body_id: BodyId, enabled: bool) -> bool {
        if self.bodies.get(body_id).is_none() {
            return false;
        }
        if enabled {
            self.trigger_bodies.insert(body_id);
        } else {
            self.trigger_bodies.remove(&body_id);
            self.active_trigger_pairs
                .retain(|&(a, b, _, _)| a != body_id && b != body_id);
        }
        true
    }

    /// Whether a body is currently marked as a trigger.
    pub fn is_body_trigger(&self, body_id: BodyId) -> bool {
        self.trigger_bodies.contains(&body_id)
    }

    /// Iterate live trigger bodies in ascending id order.
    pub fn trigger_bodies(&self) -> impl Iterator<Item = BodyId> + '_ {
        self.trigger_bodies.iter().copied()
    }

    /// Queue an explicit trigger enter/exit transition for the current step.
    ///
    /// Automatic AABB diffs already feed the same per-step merger; this API
    /// lets a narrower collision source (or a test) merge multiple transitions
    /// for one pair. An enter followed by an exit in the same step produces
    /// `TriggerStatus::Updated` when the world cinfo enables it.
    pub fn record_trigger_transition(&mut self, a: BodyId, b: BodyId, entered: bool) -> bool {
        if self.bodies.get(a).is_none() || self.bodies.get(b).is_none() {
            return false;
        }
        let (body_a, body_b) = if a < b { (a, b) } else { (b, a) };
        if entered {
            self.trigger_merge
                .enter(body_a, body_b, ShapeKey::INVALID, ShapeKey::INVALID);
        } else {
            self.trigger_merge
                .exit(body_a, body_b, ShapeKey::INVALID, ShapeKey::INVALID);
        }
        true
    }

    /// Record a trigger transition with explicit leaf shape keys.
    ///
    /// Body ids are canonicalized together with their keys, so callers may pass
    /// either ordering. Returns `false` if either body is not live.
    pub fn record_trigger_transition_with_keys(
        &mut self,
        a: BodyId,
        b: BodyId,
        key_a: ShapeKey,
        key_b: ShapeKey,
        entered: bool,
    ) -> bool {
        if self.bodies.get(a).is_none() || self.bodies.get(b).is_none() {
            return false;
        }
        let (body_a, body_b, first_key, second_key) = if a < b {
            (a, b, key_a, key_b)
        } else {
            (b, a, key_b, key_a)
        };
        if entered {
            self.trigger_merge
                .enter(body_a, body_b, first_key, second_key);
        } else {
            self.trigger_merge
                .exit(body_a, body_b, first_key, second_key);
        }
        true
    }

    /// Subscribe to world-level trigger events.
    ///
    /// Events are emitted once per step after contact generation and before the
    /// solver runs, in canonical `(body_a, body_b, shape key)` order.
    pub fn subscribe_trigger_events<F>(&self, listener: F) -> TriggerConnectionId
    where
        F: Fn(&TriggerEvent) + Send + Sync + 'static,
    {
        self.trigger_signal.subscribe(listener)
    }

    /// Remove a previously registered trigger subscription.
    pub fn unsubscribe_trigger_event(&self, id: TriggerConnectionId) -> bool {
        self.trigger_signal.unsubscribe(id)
    }

    /// Read-only view of the world's trigger signal.
    pub fn trigger_signal(&self) -> &TriggerSignal {
        &self.trigger_signal
    }

    /// Subscribe to pre-solve contact snapshots for a body pair.
    ///
    /// These callbacks observe the contacts *after* [`crate::phys_world::ContactModifier`]
    /// hooks ran and before islands and solving; they cannot mutate the world.
    pub fn subscribe_post_collide<F>(&self, listener: F) -> PostCollideConnectionId
    where
        F: Fn(&crate::phys_world::events::PostCollideEvent) + Send + Sync + 'static,
    {
        self.post_collide_signal.subscribe(listener)
    }

    /// Remove a previously registered post-collide subscription.
    pub fn unsubscribe_post_collide(&self, id: PostCollideConnectionId) -> bool {
        self.post_collide_signal.unsubscribe(id)
    }

    /// Read-only view of the world's post-collide signal.
    pub fn post_collide_signal(&self) -> &PostCollideSignal {
        &self.post_collide_signal
    }

    /// Register a contact modifier used by both single- and multi-threaded steps.
    pub fn register_contact_modifier(
        &self,
        modifier: Arc<dyn ContactModifier>,
    ) -> ContactModifierId {
        self.contact_modifiers.register(modifier)
    }

    /// Remove a registered contact modifier.
    pub fn unregister_contact_modifier(&self, id: ContactModifierId) -> bool {
        self.contact_modifiers.unregister(id)
    }

    /// Remove all registered contact modifiers.
    pub fn clear_contact_modifiers(&self) {
        self.contact_modifiers.clear();
    }

    /// Number of registered contact modifiers.
    pub fn contact_modifier_count(&self) -> usize {
        self.contact_modifiers.len()
    }

    /// Register a pre-solve Jacobian-like row hook.
    ///
    /// Hooks run after all [`ContactModifier`] callbacks and before islands are
    /// built, in registration order. They observe the row's cached impulse and
    /// can edit the normal, tangent basis, penetration, friction or impulse.
    pub fn register_solver_data_hook(&self, hook: Arc<dyn SolverDataHook>) -> SolverDataHookId {
        self.solver_data_hooks.register(hook)
    }

    /// Remove a registered solver-data hook.
    pub fn unregister_solver_data_hook(&self, id: SolverDataHookId) -> bool {
        self.solver_data_hooks.unregister(id)
    }

    /// Remove all registered solver-data hooks.
    pub fn clear_solver_data_hooks(&self) {
        self.solver_data_hooks.clear();
    }

    /// Number of registered solver-data hooks.
    pub fn solver_data_hook_count(&self) -> usize {
        self.solver_data_hooks.len()
    }

    /// Leaf keys for one narrow-phase trigger pair.
    ///
    /// Witness points are resolved through the shared `phys-collide` helper so
    /// world-level events and query-side diagnostics use the same leaf key
    /// encoding. Convex hulls, meshes, height fields and compounds can produce
    /// leaf keys; shapes without ported subdivision fall back to `INVALID`.
    fn trigger_pair_keys(&self, a: BodyId, b: BodyId) -> (ShapeKey, ShapeKey) {
        let (Some(body_a), Some(body_b)) = (self.bodies.get(a), self.bodies.get(b)) else {
            return (ShapeKey::INVALID, ShapeKey::INVALID);
        };
        if let Some(result) = closest_points(
            body_a.shape.as_ref(),
            &body_a.transform,
            body_b.shape.as_ref(),
            &body_b.transform,
        ) {
            return (
                leaf_key_at_local_point_with_layout(
                    body_a.shape.as_ref(),
                    body_a.transform.inverse_transform_point(result.point_a),
                    self.cinfo.shape_key_layout,
                ),
                leaf_key_at_local_point_with_layout(
                    body_b.shape.as_ref(),
                    body_b.transform.inverse_transform_point(result.point_b),
                    self.cinfo.shape_key_layout,
                ),
            );
        }

        // Non-convex shapes have no GJK witness. Their centres still give a
        // deterministic local point from which the shared resolver can choose
        // the nearest leaf for diagnostic trigger events.
        let centre_a = body_a.transform.transform_point(Vec4::ZERO);
        let centre_b = body_b.transform.transform_point(Vec4::ZERO);
        (
            leaf_key_at_local_point_with_layout(
                body_a.shape.as_ref(),
                body_a.transform.inverse_transform_point(centre_b),
                self.cinfo.shape_key_layout,
            ),
            leaf_key_at_local_point_with_layout(
                body_b.shape.as_ref(),
                body_b.transform.inverse_transform_point(centre_a),
                self.cinfo.shape_key_layout,
            ),
        )
    }

    /// Refresh trigger overlaps and dispatch merged events for this step.
    ///
    /// The detector uses broad-phase AABB pairs (canonical `(low, high)` order)
    /// so static, sleeping and non-convex trigger bodies all participate.
    /// `DONT_COLLIDE` and the world collision filter are honoured. Narrow-phase
    /// witnesses are resolved via [`crate::phys_collide::leaf_key_at_local_point`],
    /// so hull faces,
    /// mesh triangles, height-field cells and compound children can produce
    /// leaf keys; other shapes fall back to `ShapeKey::INVALID`. Non-convex
    /// shapes have no GJK witness, so their body centre is projected into the
    /// other shape's local space as a deterministic diagnostic fallback.
    pub(super) fn update_trigger_events(&mut self) {
        if self.trigger_bodies.is_empty() {
            self.active_trigger_pairs.clear();
        } else {
            self.broad_phase_entries.clear();
            self.broad_phase_entries.extend(
                self.bodies
                    .iter()
                    .map(|body| BodyAabb::new(body.id, body.aabb)),
            );
            let mut current = BTreeSet::new();
            let pairs = self
                .broad_phase
                .find_pairs_scratch(&self.broad_phase_entries, &mut self.broad_phase_scratch)
                .to_vec();
            for pair in &pairs {
                let (low, high) = if pair.a < pair.b {
                    (pair.a, pair.b)
                } else {
                    (pair.b, pair.a)
                };
                if !self.trigger_bodies.contains(&low) && !self.trigger_bodies.contains(&high) {
                    continue;
                }
                let (Some(body_a), Some(body_b)) =
                    (self.bodies.get(pair.a), self.bodies.get(pair.b))
                else {
                    continue;
                };
                if body_a.flags.contains(CollisionFlags::DONT_COLLIDE)
                    || body_b.flags.contains(CollisionFlags::DONT_COLLIDE)
                {
                    continue;
                }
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
                let (mut key_low, mut key_high) = self.trigger_pair_keys(pair.a, pair.b);
                if pair.a != low {
                    core::mem::swap(&mut key_low, &mut key_high);
                }
                current.insert((low, high, key_low, key_high));
            }

            let enters: Vec<TriggerPairKey> = current
                .iter()
                .copied()
                .filter(|pair| !self.active_trigger_pairs.contains(pair))
                .collect();
            let exits: Vec<TriggerPairKey> = self
                .active_trigger_pairs
                .iter()
                .copied()
                .filter(|pair| !current.contains(pair))
                .collect();
            for (body_a, body_b, key_a, key_b) in enters {
                self.trigger_merge.enter(body_a, body_b, key_a, key_b);
            }
            for (body_a, body_b, key_a, key_b) in exits {
                self.trigger_merge.exit(body_a, body_b, key_a, key_b);
            }
            self.active_trigger_pairs = current;
        }

        let events = self
            .trigger_merge
            .flush(self.cinfo.raise_trigger_updated_events);
        for event in events {
            self.trigger_signal.emit(&event);
        }
    }
}
