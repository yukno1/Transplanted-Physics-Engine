//! Step scheduling and the deterministic collide → solve → integrate pipeline.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use crate::base_math::{Mat3, Vec4, Vec4Ext};
use crate::phys_body::Material;
use crate::phys_body::Motion;
use crate::phys_body::material::{
    combined_clipped_impulse_fraction, combined_dynamic_friction, combined_max_contact_impulse,
    combined_restitution, combined_welding_tolerance, static_friction_extra,
};
use crate::phys_collide::BroadPhaseRunStats;
use crate::phys_collide::welding::{
    WeldCandidate, apply_modified_normal as weld_apply_normal, weld_group,
};
use crate::phys_shape::convex_radius_of;
use crate::phys_solver::{
    ContactConstraint, ContactImpulse, FrictionFeedback, JointConstraint, JointImpulse,
    SolveOptions, SolverBody, contact_tangents,
};
use crate::phys_types::{BodyId, MaterialId, MotionId};
use crate::phys_world::cache::{CachedContactState, ContactKey, RestitutionVelocities};
use crate::phys_world::contact_modifier::{ContactEditAction, ContactModifier, EditableContact};
use crate::phys_world::island::build_islands;
use crate::phys_world::signals::PostSolveEvent;
use crate::phys_world::solver_data::{
    SolverBlockContext, SolverBlockStream, SolverDataHook, SolverDataView,
};
use crate::phys_world::tasks::{
    ParallelDispatch, PreparedContactPoint, PreparedContactRowGroup, PreparedRestitution,
    build_contact_rows as build_contact_rows_stage,
    collect_contacts as collect_contacts_with_dispatch, collect_contacts_seeded,
    compute_writeback as compute_writeback_candidates,
    solve_islands as solve_islands_with_dispatch,
};
use crate::phys_world::{ContactManifold, IslandInfo};

use super::{World, inverse_transform_point_glam};

/// `hknpRestitutionModifier` friction scaling when restitution was applied
/// (`scaleFriction(jac, effMassFactor = 0.25, rhsFactor = 0.0)`).
const RESTITUTION_FRICTION_EFF_MASS_FACTOR: f32 = 0.25;

/// `hknpRestitutionModifier::s_contactRestingVelocityFactor`.
const CONTACT_RESTING_VELOCITY_FACTOR: f32 = 1.0;

impl World {
    /// Manifolds generated during the most recent step.
    pub fn last_manifold_count(&self) -> usize {
        self.last_manifold_count
    }

    /// Contact points generated during the most recent step.
    pub fn last_contact_count(&self) -> usize {
        self.last_contact_count
    }

    /// Manifolds whose normals were unified by neighbour welding during the
    /// most recent step (always 0 unless contact welding is enabled).
    pub fn last_welded_manifold_count(&self) -> usize {
        self.last_welded_manifold_count
    }

    /// Cached GSK witnesses consumed during the most recent step (always 0
    /// unless `WorldCinfo::enable_gsk_warm_start` is enabled).
    pub fn last_gsk_cache_hit_count(&self) -> usize {
        self.last_gsk_cache_hit_count
    }

    /// Distinct shapes whose faces were reused during the most recent step
    /// (always 0 unless `WorldCinfo::enable_shape_face_cache` is enabled).
    pub fn last_shape_face_cache_entry_count(&self) -> usize {
        self.last_shape_face_cache_entry_count
    }

    /// Rows exposed to block-stream hooks during the most recent step (always
    /// 0 unless `WorldCinfo::enable_solver_block_stream` is enabled).
    pub fn last_solver_block_row_count(&self) -> usize {
        self.last_solver_block_row_count
    }

    /// Immediate-contact rows appended during the most recent step (always 0
    /// unless block streams are enabled).
    pub fn last_immediate_contact_row_count(&self) -> usize {
        self.last_immediate_contact_row_count
    }

    /// Cumulative broad-phase rebuild path counters for the shared scratch.
    pub fn broad_phase_stats(&self) -> BroadPhaseRunStats {
        self.broad_phase_scratch.stats()
    }

    /// Constraint islands solved during the most recent step.
    pub fn islands(&self) -> &[IslandInfo] {
        &self.last_islands
    }

    /// Number of constraint islands in the most recent step.
    pub fn last_island_count(&self) -> usize {
        self.last_islands.len()
    }

    /// Drop the cached contact impulses used for warm starting and the
    /// restitution velocity properties.
    pub fn clear_contact_cache(&mut self) {
        self.contact_cache.clear();
        self.gsk_cache.clear();
        self.restitution_cache.clear();
        self.last_gsk_cache_hit_count = 0;
        self.last_shape_face_cache_entry_count = 0;
    }

    /// Apply the opt-in neighbour-contact welding pass.
    ///
    /// Manifolds sharing the lower pair id `body_a` form one SDK-style master
    /// group. The master's face normal is approximated by the manifold normal
    /// of the deepest contact (no composite leaves / shape keys exist here),
    /// and the weld tolerance is the pair's combined material tolerance
    /// clamped to the collision tolerance (a stand-in for the SDK's cached
    /// half-precision `maximumPenetration`). Disabled by default; no work is
    /// done and no manifold is touched when the flag is off.
    fn weld_contact_manifolds(&self, contacts: &mut [ContactManifold]) -> usize {
        if !self.cinfo.enable_contact_welding {
            return 0;
        }
        let mut groups: HashMap<BodyId, Vec<usize>> = HashMap::new();
        for (index, contact) in contacts.iter().enumerate() {
            if contact.manifold.points.is_empty() {
                continue;
            }
            groups.entry(contact.body_a).or_default().push(index);
        }
        // Deterministic group order: sort master ids instead of relying on
        // HashMap iteration order.
        let mut masters: Vec<BodyId> = groups.keys().copied().collect();
        masters.sort();

        let mut welded_total = 0usize;
        for master in masters {
            let indices = &groups[&master];
            if indices.len() < 2 {
                continue;
            }
            // Master face normal: the normal of the deepest contact, matching
            // the SDK's preference for surface manifolds as masters.
            let master_normal = indices
                .iter()
                .copied()
                .min_by(|&a, &b| {
                    contacts[a]
                        .manifold
                        .minimum_distance()
                        .total_cmp(&contacts[b].manifold.minimum_distance())
                        .then_with(|| a.cmp(&b))
                })
                .map(|index| contacts[index].manifold.normal)
                .unwrap_or(Vec4::Y);
            let master_radius = self
                .bodies
                .get(master)
                .map(|body| convex_radius_of(body.shape.as_ref()))
                .unwrap_or(0.0);

            let mut candidates = Vec::with_capacity(indices.len());
            let mut tolerance = self.cinfo.collision_tolerance;
            for &index in indices {
                let contact = &contacts[index];
                let material_a = self
                    .bodies
                    .get(contact.body_a)
                    .map(|body| self.material_library.get(body.material_id))
                    .unwrap_or(Material::DEFAULT);
                let material_b = self
                    .bodies
                    .get(contact.body_b)
                    .map(|body| self.material_library.get(body.material_id))
                    .unwrap_or(Material::DEFAULT);
                tolerance = tolerance.min(combined_welding_tolerance(&material_a, &material_b));
                // The SDK uses the GSK position; the deepest contact point is
                // the closest available stand-in in this manifold format.
                let anchor = contact
                    .manifold
                    .points
                    .iter()
                    .min_by(|a, b| a.distance.total_cmp(&b.distance))
                    .map(|point| point.position)
                    .unwrap_or(Vec4::ZERO);
                candidates.push(WeldCandidate {
                    manifold_index: index,
                    body_a: contact.body_a,
                    body_b: contact.body_b,
                    normal: contact.manifold.normal,
                    anchor,
                    triangle_normal: master_normal,
                    radius_a: master_radius,
                    welded: false,
                    welded_normal: contact.manifold.normal,
                });
            }

            welded_total += weld_group(&mut candidates, tolerance.max(0.0));
            for candidate in &candidates {
                if candidate.welded {
                    weld_apply_normal(
                        &mut contacts[candidate.manifold_index].manifold,
                        candidate.welded_normal,
                        candidate.radius_a,
                    );
                }
            }
        }
        welded_total
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_contact_rows(
        &self,
        contacts: &[ContactManifold],
        index_map: &HashMap<BodyId, usize>,
        modifiers: &[Arc<dyn ContactModifier>],
        hooks: &[Arc<dyn SolverDataHook>],
        step_number: u64,
        delta_time: f32,
        solver_bodies: &[SolverBody],
    ) -> Vec<PreparedContactRowGroup> {
        let mut groups = Vec::with_capacity(contacts.len());
        let mut restitution_checks: Vec<Option<RestitutionCheck>> =
            Vec::with_capacity(contacts.len());
        let mut pending: Vec<PendingContactPoint> = Vec::new();
        for contact in contacts {
            let (Some(&solver_a), Some(&solver_b)) = (
                index_map.get(&contact.body_a),
                index_map.get(&contact.body_b),
            ) else {
                continue;
            };
            let Some(transform_b) = self.bodies.get(contact.body_b).map(|body| body.transform)
            else {
                continue;
            };

            // Material resolution (`hknpMaterialLibrary` + combine rules); the
            // combined values are per manifold, like the SDK's collision cache.
            let material_a = self
                .bodies
                .get(contact.body_a)
                .map(|body| body.material_id)
                .unwrap_or(MaterialId::PRESET_DEFAULT);
            let material_b = self
                .bodies
                .get(contact.body_b)
                .map(|body| body.material_id)
                .unwrap_or(MaterialId::PRESET_DEFAULT);
            let combined_friction = combined_dynamic_friction(
                &self.material_library.get(material_a),
                &self.material_library.get(material_b),
            );
            let extra_friction = static_friction_extra(
                &self.material_library.get(material_a),
                &self.material_library.get(material_b),
            );
            let restitution = combined_restitution(
                &self.material_library.get(material_a),
                &self.material_library.get(material_b),
            );
            let (max_contact_impulse, fraction_of_clipped_impulse_to_apply) =
                if self.cinfo.enable_impulse_clipping {
                    let material_a = self.material_library.get(material_a);
                    let material_b = self.material_library.get(material_b);
                    (
                        combined_max_contact_impulse(&material_a, &material_b),
                        combined_clipped_impulse_fraction(&material_a, &material_b),
                    )
                } else {
                    (f32::MAX, 1.0)
                };

            // Restitution check state (`checkContactsForRestitution`). A pair
            // with zero combined restitution skips everything, including the
            // property store, exactly like the SDK's early return.
            let restitution_state = if restitution > 0.0 {
                let body_a = &solver_bodies[solver_a];
                let body_b = &solver_bodies[solver_b];
                let old = self.restitution_cache.get((contact.body_a, contact.body_b));
                let neg_contact_resting_velocity =
                    -CONTACT_RESTING_VELOCITY_FACTOR * self.gravity.length3() * delta_time;
                let applied_last_step = self.restitution_applied_bodies.contains(&contact.body_a)
                    || self.restitution_applied_bodies.contains(&contact.body_b);
                let previous_a = self
                    .bodies
                    .get(contact.body_a)
                    .and_then(|body| self.motions.get(body.motion_id))
                    .map(|motion| {
                        (
                            motion.previous_linear_velocity,
                            motion.previous_angular_velocity,
                        )
                    })
                    .unwrap_or((Vec4::ZERO, Vec4::ZERO));
                let previous_b = self
                    .bodies
                    .get(contact.body_b)
                    .and_then(|body| self.motions.get(body.motion_id))
                    .map(|motion| {
                        (
                            motion.previous_linear_velocity,
                            motion.previous_angular_velocity,
                        )
                    })
                    .unwrap_or((Vec4::ZERO, Vec4::ZERO));
                Some(RestitutionCheck {
                    relative_linear: body_a.linear_velocity - body_b.linear_velocity,
                    angular_a: body_a.angular_velocity,
                    angular_b: body_b.angular_velocity,
                    position_a: body_a.position,
                    position_b: body_b.position,
                    restitution,
                    old,
                    neg_contact_resting_velocity,
                    applied_last_step,
                    previous_a,
                    previous_b,
                    previous_step_delta_time: self.last_delta_time,
                })
            } else {
                None
            };

            let mut points = Vec::with_capacity(contact.manifold.points.len());
            let mut dropped = 0usize;
            let group_index = groups.len();
            for point in &contact.manifold.points {
                let initial_normal = contact.manifold.normal;
                let (initial_tangent_1, initial_tangent_2) = contact_tangents(initial_normal);
                let mut editable = EditableContact {
                    body_a: contact.body_a,
                    body_b: contact.body_b,
                    normal: initial_normal,
                    position: point.position,
                    penetration: (-point.distance).max(0.0),
                    friction: combined_friction,
                    tangent_1: initial_tangent_1,
                    tangent_2: initial_tangent_2,
                    normal_impulse: 0.0,
                    tangent_impulse_1: 0.0,
                    tangent_impulse_2: 0.0,
                };
                let mut keep = true;
                for modifier in modifiers {
                    if modifier.modify(&mut editable) == ContactEditAction::Drop {
                        keep = false;
                        break;
                    }
                }
                if !keep {
                    dropped += 1;
                    continue;
                }

                pending.push(PendingContactPoint {
                    group: group_index,
                    point: points.len(),
                    key: ContactKey {
                        body_a: contact.body_a,
                        body_b: contact.body_b,
                        local_point_b: inverse_transform_point_glam(
                            &transform_b,
                            editable.position,
                        ),
                        normal: editable.normal,
                    },
                    distance: point.distance,
                    tangent_1: editable.tangent_1,
                    tangent_2: editable.tangent_2,
                });
                points.push(PreparedContactPoint {
                    position: editable.position,
                    normal: editable.normal,
                    penetration: editable.penetration,
                    friction: editable.friction,
                    static_friction_extra: extra_friction,
                    friction_fraction: 0.0,
                    normal_impulse: 0.0,
                    tangent_impulse_1: 0.0,
                    tangent_impulse_2: 0.0,
                    restitution_velocity: 0.0,
                    friction_scale: 1.0,
                    max_contact_impulse,
                    fraction_of_clipped_impulse_to_apply,
                    friction_rhs: FrictionFeedback::default(),
                });
            }

            restitution_checks.push(restitution_state);
            groups.push(PreparedContactRowGroup {
                body_a: contact.body_a,
                body_b: contact.body_b,
                solver_a,
                solver_b,
                transform_b,
                step_number,
                delta_time,
                dropped,
                points,
                restitution: PreparedRestitution::default(),
            });
        }

        // Warm starting is resolved as one session so a multi-point manifold
        // cannot replay the same cached impulse into two of its rows. The
        // caller already ran modifiers; hooks still observe the replayed
        // impulses and run before the restitution check, as before.
        let keys: Vec<ContactKey> = pending.iter().map(|entry| entry.key).collect();
        let states = if self.cinfo.enable_warm_starting {
            self.contact_cache.match_session(&keys)
        } else {
            vec![CachedContactState::default(); keys.len()]
        };
        let mut restitution_applied = vec![false; groups.len()];
        for (entry, cached) in pending.iter().zip(states) {
            let group = &mut groups[entry.group];
            let (body_a, body_b) = (group.body_a, group.body_b);
            let point = &mut group.points[entry.point];
            point.normal_impulse = cached.impulse.normal;
            point.tangent_impulse_1 = cached.impulse.tangent_1;
            point.tangent_impulse_2 = cached.impulse.tangent_2;
            point.friction_fraction = cached.friction_fraction;
            point.friction_rhs = if self.cinfo.enable_velocity_friction_switch {
                cached.friction_rhs
            } else {
                FrictionFeedback::default()
            };

            if !hooks.is_empty() {
                let mut tangent_1 = entry.tangent_1;
                let mut tangent_2 = entry.tangent_2;
                let mut view = SolverDataView {
                    body_a,
                    body_b,
                    normal: &mut point.normal,
                    tangent_1: &mut tangent_1,
                    tangent_2: &mut tangent_2,
                    penetration: &mut point.penetration,
                    friction: &mut point.friction,
                    normal_impulse: &mut point.normal_impulse,
                    tangent_impulse_1: &mut point.tangent_impulse_1,
                    tangent_impulse_2: &mut point.tangent_impulse_2,
                    max_contact_impulse: &mut point.max_contact_impulse,
                    fraction_of_clipped_impulse_to_apply: &mut point
                        .fraction_of_clipped_impulse_to_apply,
                };
                for hook in hooks {
                    hook.modify(&mut view);
                }
            }

            let (restitution_velocity, applied) = match &restitution_checks[entry.group] {
                Some(state) => {
                    state.check_point(point.position, point.normal, entry.distance, delta_time)
                }
                None => (0.0, false),
            };
            point.restitution_velocity = restitution_velocity;
            restitution_applied[entry.group] |= applied;
        }

        // `scaleFriction(jac, 0.25, 0.0)` runs manifold-wide when any point
        // applied restitution.
        for (index, group) in groups.iter_mut().enumerate() {
            let friction_scale = if restitution_applied[index] {
                RESTITUTION_FRICTION_EFF_MASS_FACTOR
            } else {
                1.0
            };
            for point in &mut group.points {
                point.friction_scale = friction_scale;
            }
            group.restitution = PreparedRestitution {
                applied: restitution_applied[index],
                store: restitution_checks[index]
                    .as_ref()
                    .map(|state| state.store()),
            };
        }

        groups
    }

    /// Advance the world by `delta_time` using one thread.
    ///
    /// Shortcut for [`World::step_with_threads(delta_time, 1)`].
    pub fn step(&mut self, delta_time: f32) {
        self.step_with_threads(delta_time, 1);
    }

    /// Advance the world by `delta_time`, parallelizing narrow-phase contact
    /// generation and per-island solving over `threads` workers.
    ///
    /// The pipeline remains gravity → broad phase → narrow phase → solve →
    /// integrate. Broad phase and the sequential-impulse solver are unchanged;
    /// independent compute stages are submitted as deterministic task-graph
    /// chunks to a reusable worker pool and their results are re-sorted by
    /// candidate / island index. Gravity, events, warm-start write-back,
    /// sleeping and integration stay on the calling thread in the original
    /// order, so the contact/manifold order and `hvk-trace v1` are identical to
    /// the single-threaded path.
    pub fn step_with_threads(&mut self, delta_time: f32, threads: usize) {
        if threads > 1 {
            let pool = self.ensure_thread_pool(threads);
            self.step_with_dispatch(
                delta_time,
                ParallelDispatch::Pooled(pool.as_ref(), threads, false),
                false,
                false,
            );
        } else {
            self.step_with_dispatch(delta_time, ParallelDispatch::Scoped(threads), false, false);
        }
    }

    /// Advance the world using the configured [`crate::phys_world::SchedulerConfig`].
    ///
    /// This selects between the FIFO pool and the optional work-stealing pool,
    /// and optionally orders same-level task submissions by priority. Physics
    /// stages and result order are identical to [`World::step_with_threads`].
    pub fn step_with_scheduler(&mut self, delta_time: f32, threads: usize) {
        let parallel_contact_rows = self.scheduler.parallel_contact_rows;
        let parallel_writeback = self.scheduler.parallel_writeback;
        if threads <= 1 {
            self.step_with_dispatch(
                delta_time,
                ParallelDispatch::Scoped(threads),
                parallel_contact_rows,
                parallel_writeback,
            );
            return;
        }
        let respect_priority = self.scheduler.respect_priority;
        let executor = self.ensure_scheduler_executor(threads);
        self.step_with_dispatch(
            delta_time,
            ParallelDispatch::Pooled(executor.as_ref(), threads, respect_priority),
            parallel_contact_rows,
            parallel_writeback,
        );
    }

    fn step_with_dispatch(
        &mut self,
        delta_time: f32,
        dispatch: ParallelDispatch<'_>,
        parallel_contact_rows: bool,
        parallel_writeback: bool,
    ) {
        debug_assert!(
            delta_time >= 0.0 && delta_time.is_finite(),
            "invalid step delta time"
        );
        self.last_solver_block_row_count = 0;
        self.last_immediate_contact_row_count = 0;
        // SDK `syncSpeedLimits`: template updates propagate at step entry; a
        // no-op on the default path.
        self.sync_motion_speed_limits();
        let speed_limits = self.cinfo.enable_motion_speed_limit;

        let candidates = self.contact_candidates_scratch();
        let face_snapshot = self
            .cinfo
            .enable_shape_face_cache
            .then(|| World::build_face_snapshot(&candidates));
        let gsk_enabled = self.cinfo.enable_gsk_warm_start;
        let mut contacts = if gsk_enabled || face_snapshot.is_some() {
            let gsk_snapshot = gsk_enabled.then(|| self.gsk_cache.snapshot());
            let collected = collect_contacts_seeded(
                &candidates,
                self.cinfo.collision_tolerance,
                gsk_snapshot.as_ref(),
                face_snapshot.as_ref(),
                dispatch,
            );
            if gsk_enabled {
                self.gsk_cache.replace(collected.gsk.into_iter());
                self.last_gsk_cache_hit_count = collected.hits;
            } else {
                self.gsk_cache.clear();
                self.last_gsk_cache_hit_count = 0;
            }
            self.last_shape_face_cache_entry_count =
                face_snapshot.as_ref().map_or(0, |snapshot| snapshot.len());
            collected.manifolds
        } else {
            self.gsk_cache.clear();
            self.last_gsk_cache_hit_count = 0;
            self.last_shape_face_cache_entry_count = 0;
            collect_contacts_with_dispatch(&candidates, self.cinfo.collision_tolerance, dispatch)
        };
        // Opt-in welding runs before modifiers/hooks so every downstream
        // stage observes the welded normals and reprojected contact points.
        self.last_welded_manifold_count = self.weld_contact_manifolds(&mut contacts);
        // Trigger overlap transitions are collected from broad-phase AABBs and
        // emitted before contact rows are built; subscribers cannot mutate the
        // world, so ordering relative to the solver is stable.
        self.update_trigger_events();

        let gravity = self.gravity;
        if delta_time > 0.0 {
            // Sleeping bodies do not accumulate gravity; they keep zero velocity.
            let dynamic_motions: Vec<MotionId> = self
                .bodies
                .iter()
                .filter(|body| body.is_dynamic() && !self.is_sleeping(body.id))
                .map(|body| body.motion_id)
                .collect();
            for motion_id in dynamic_motions {
                if let Some(motion) = self.motions.get_mut(motion_id) {
                    motion.linear_velocity += gravity * delta_time;
                }
            }
        }

        // Solver bodies are ordered like the body manager; contacts reference
        // these indices.
        let body_ids: Vec<BodyId> = self.bodies.iter().map(|body| body.id).collect();
        let index_map: HashMap<BodyId, usize> = body_ids
            .iter()
            .enumerate()
            .map(|(index, body_id)| (*body_id, index))
            .collect();
        let mut solver_bodies: Vec<SolverBody> = Vec::with_capacity(body_ids.len());
        for body in self.bodies.iter() {
            let motion = self.motions.get(body.motion_id);
            let (inverse_mass, inverse_inertia_world) = if body.is_dynamic() {
                let matrix = motion
                    .map(Self::motion_inverse_inertia_world)
                    .unwrap_or(Mat3::ZERO);
                (motion.map(Motion::inverse_mass).unwrap_or(0.0), matrix)
            } else {
                (0.0, Mat3::ZERO)
            };
            let linear_velocity = motion
                .map(|motion| motion.linear_velocity)
                .unwrap_or(Vec4::ZERO);
            let angular_velocity = motion
                .map(|motion| motion.angular_velocity)
                .unwrap_or(Vec4::ZERO);
            solver_bodies.push(SolverBody::new_with_inertia_matrix(
                inverse_mass,
                inverse_inertia_world,
                body.transform.translation,
                linear_velocity,
                angular_velocity,
            ));
        }

        // Contact rows are shared by both step paths; modifiers run once per
        // step over a snapshot so parallel workers cannot see partial edits.
        let modifier_snapshot = self.contact_modifiers.snapshot();
        let hook_snapshot = self.solver_data_hooks.snapshot();
        let step_number = self.step_count + 1;
        let mut prepared = self.prepare_contact_rows(
            &contacts,
            &index_map,
            &modifier_snapshot,
            &hook_snapshot,
            step_number,
            delta_time,
            &solver_bodies,
        );
        if self.cinfo.enable_solver_block_stream {
            let mut stream;
            {
                let transform_of =
                    |body: BodyId| self.bodies.get(body).map(|entry| entry.transform);
                let friction_of = |body_a: BodyId, body_b: BodyId| {
                    let material_a = self
                        .bodies
                        .get(body_a)
                        .map(|body| body.material_id)
                        .unwrap_or(MaterialId::PRESET_DEFAULT);
                    let material_b = self
                        .bodies
                        .get(body_b)
                        .map(|body| body.material_id)
                        .unwrap_or(MaterialId::PRESET_DEFAULT);
                    combined_dynamic_friction(
                        &self.material_library.get(material_a),
                        &self.material_library.get(material_b),
                    )
                };
                let ctx = SolverBlockContext::new(
                    &index_map,
                    &transform_of,
                    &friction_of,
                    step_number,
                    delta_time,
                );
                stream = SolverBlockStream::from_prepared(&prepared);
                for hook in &hook_snapshot {
                    hook.modify_block(&mut stream, &ctx);
                }
            }
            self.last_solver_block_row_count = stream.len();
            self.last_immediate_contact_row_count = stream.immediate_row_count();
            stream.write_back(&mut prepared);
        }
        let circular_cone = self.cinfo.enable_circular_friction_cone;
        let solve_options = SolveOptions {
            circular_cone,
            angular_friction: self.cinfo.enable_angular_friction,
            velocity_friction_switch: self.cinfo.enable_velocity_friction_switch,
            impulse_clipping: self.cinfo.enable_impulse_clipping,
        };
        let (constraints, contact_keys, mut contact_impulses, post_collide_events) =
            if parallel_contact_rows {
                build_contact_rows_stage(&prepared, dispatch, circular_cone)
            } else {
                build_contact_rows_stage(&prepared, ParallelDispatch::Scoped(1), circular_cone)
            };
        self.last_manifold_count = post_collide_events.len();
        self.last_contact_count = constraints.len();

        // Restitution bookkeeping: rebuild the applied-restitution body set and
        // the per-pair velocity property for the next step's check.
        let mut applied_bodies = BTreeSet::new();
        for group in &prepared {
            if group.restitution.applied {
                applied_bodies.insert(group.body_a);
                applied_bodies.insert(group.body_b);
            }
        }
        self.restitution_applied_bodies = applied_bodies;
        self.restitution_cache
            .replace(prepared.iter().filter_map(|group| {
                group
                    .restitution
                    .store
                    .map(|store| ((group.body_a, group.body_b), store))
            }));

        for event in &post_collide_events {
            self.post_collide_signal.emit(event);
        }

        let solver_joints = self.build_solver_joints(&index_map);
        // Joint warm start state lives in the constraint slots; the pair list
        // keeps the slot index of every solver joint.
        let (joint_slots, solver_joints): (Vec<usize>, Vec<JointConstraint>) = {
            let mut slots = Vec::with_capacity(solver_joints.len());
            let mut joints = Vec::with_capacity(solver_joints.len());
            for (slot, joint) in solver_joints {
                slots.push(slot);
                joints.push(joint);
            }
            (slots, joints)
        };
        let mut joint_impulses: Vec<JointImpulse> = joint_slots
            .iter()
            .map(|&slot| {
                self.joints[slot]
                    .as_ref()
                    .map(|entry| entry.impulses)
                    .unwrap_or_default()
            })
            .collect();

        // Partition dynamic bodies into constraint islands and solve each one
        // (contacts then joints) with its previous impulses as warm start.
        let is_dynamic: Vec<bool> = solver_bodies.iter().map(SolverBody::is_dynamic).collect();
        let contact_pairs: Vec<(usize, usize)> = constraints
            .iter()
            .map(|constraint| (constraint.body_a, constraint.body_b))
            .collect();
        let joint_pairs: Vec<(usize, usize)> =
            solver_joints.iter().map(JointConstraint::bodies).collect();
        let islands = build_islands(&body_ids, &is_dynamic, &contact_pairs, &joint_pairs);

        self.last_islands = islands
            .iter()
            .map(|island| IslandInfo {
                bodies: island
                    .bodies
                    .iter()
                    .filter_map(|&index| body_ids.get(index).copied())
                    .collect(),
                dynamic_bodies: island.dynamic_bodies,
                contacts: island.contacts.len(),
                joints: island.joints.len(),
            })
            .collect();

        // Wake propagation: an island holding an awake dynamic body or touching
        // a keyframed body wakes all of its sleeping members (a sleeping body
        // only ends up in an island via an active partner or keyframed body).
        if self.cinfo.enable_sleeping {
            let keyframed_members: Vec<bool> = islands
                .iter()
                .map(|island| {
                    island.bodies.iter().any(|&index| {
                        !is_dynamic[index]
                            && self
                                .bodies
                                .get(body_ids[index])
                                .map(|body| body.is_keyframed())
                                .unwrap_or(false)
                    })
                })
                .collect();
            for (island_index, island) in islands.iter().enumerate() {
                let has_awake = island
                    .bodies
                    .iter()
                    .any(|&index| is_dynamic[index] && !self.is_sleeping(body_ids[index]));
                if !has_awake && !keyframed_members[island_index] {
                    continue;
                }
                for &index in &island.bodies {
                    if !is_dynamic[index] {
                        continue;
                    }
                    let body_id = body_ids[index];
                    if let Some(state) = self.sleep_states.get_mut(&body_id) {
                        if state.sleeping {
                            state.sleeping = false;
                            state.timer = 0.0;
                        }
                    }
                }
            }
        }

        // Islands are disjoint in solver-body space (static/keyframed members
        // never change), so solving island chunks and merging by island index
        // yields exactly the sequential impulses. Small island counts fall back
        // to the serial sweep inside the scheduler.
        let results = solve_islands_with_dispatch(
            &self.solver,
            &IslandSolveBuffers {
                solver_bodies: &solver_bodies,
                constraints: &constraints,
                contact_impulses: &contact_impulses,
                solver_joints: &solver_joints,
                joint_impulses: &joint_impulses,
            },
            &islands,
            delta_time,
            dispatch,
            solve_options,
        );
        let mut friction_fractions = vec![0.0f32; constraints.len()];
        let mut friction_feedbacks = vec![FrictionFeedback::default(); constraints.len()];
        for result in results {
            for (index, body) in result.bodies {
                solver_bodies[index] = body;
            }
            for (index, impulse) in result.contacts {
                contact_impulses[index] = impulse;
            }
            for (index, fraction) in result.friction_fractions {
                friction_fractions[index] = fraction;
            }
            for (index, feedback) in result.friction_feedbacks {
                friction_feedbacks[index] = feedback;
            }
            for (index, impulse) in result.joints {
                joint_impulses[index] = impulse;
            }
        }

        // Store the solved joint rows back into the slots for the next step's
        // warm start (a cold start when warm starting is disabled).
        if self.cinfo.enable_warm_starting {
            for (slot, impulse) in joint_slots.iter().zip(&joint_impulses) {
                if let Some(Some(entry)) = self.joints.get_mut(*slot) {
                    entry.impulses = *impulse;
                }
            }
        } else {
            for entry in self.joints.iter_mut().flatten() {
                entry.impulses = JointImpulse::default();
            }
        }

        // Static friction feedback is the continuous `m_frictionRhsMultiplier`
        // subset exported by the solver: 1 for an unsaturated row, 0 for a row
        // with no effective friction, and the clipping ratio in between.
        if self.cinfo.enable_warm_starting {
            self.contact_cache.replace_with_rhs(
                contact_keys
                    .iter()
                    .copied()
                    .zip(contact_impulses.iter().copied())
                    .zip(friction_fractions)
                    .zip(friction_feedbacks)
                    .map(|(((key, impulse), fraction), feedback)| {
                        (key, impulse, fraction, feedback)
                    }),
            );
        } else {
            self.contact_cache.clear();
        }

        // Write solved velocities back to dynamic motions. The parallel path
        // computes candidates from immutable snapshots but applies them in body
        // slot order so shared motions keep the original last-write semantics.
        let collect_sleep_timers = self.cinfo.enable_sleeping && delta_time > 0.0;
        let (velocity_writes, timer_updates) = if parallel_writeback {
            let motion_ids: Vec<Option<MotionId>> = body_ids
                .iter()
                .map(|&body_id| self.bodies.get(body_id).map(|body| body.motion_id))
                .collect();
            let sleeping: Vec<bool> = body_ids
                .iter()
                .map(|&body_id| {
                    self.sleep_states
                        .get(&body_id)
                        .map(|state| state.sleeping)
                        .unwrap_or(false)
                })
                .collect();
            compute_writeback_candidates(
                &solver_bodies,
                &body_ids,
                &motion_ids,
                &is_dynamic,
                &sleeping,
                self.cinfo.sleeping_linear_threshold,
                self.cinfo.sleeping_angular_threshold,
                collect_sleep_timers,
                dispatch,
            )
        } else {
            (Vec::new(), Vec::new())
        };

        if parallel_writeback {
            for candidate in velocity_writes {
                if let Some(motion) = self.motions.get_mut(candidate.motion_id) {
                    // SDK integrator routes solver velocities through the
                    // clipping setters; with the opt-in off this is the old
                    // unchecked assignment.
                    motion.set_linear_velocity_limited(candidate.linear_velocity, speed_limits);
                    motion.set_angular_velocity_limited(candidate.angular_velocity, speed_limits);
                }
            }
        } else {
            for (index, body_id) in body_ids.iter().enumerate() {
                let Some(body) = self.bodies.get(*body_id) else {
                    continue;
                };
                let solved = solver_bodies[index];
                if solved.inverse_mass > 0.0 {
                    if let Some(motion) = self.motions.get_mut(body.motion_id) {
                        motion.set_linear_velocity_limited(solved.linear_velocity, speed_limits);
                        motion.set_angular_velocity_limited(solved.angular_velocity, speed_limits);
                    }
                }
            }
        }

        // Update deactivation timers and put fully low-energy islands to sleep.
        if collect_sleep_timers {
            if parallel_writeback {
                for candidate in timer_updates {
                    let state = self.sleep_states.entry(candidate.body_id).or_default();
                    if candidate.low_energy {
                        state.timer += delta_time;
                    } else {
                        state.timer = 0.0;
                    }
                }
            } else {
                for (index, &body_id) in body_ids.iter().enumerate() {
                    if !is_dynamic[index] {
                        continue;
                    }
                    let state = self.sleep_states.entry(body_id).or_default();
                    if state.sleeping {
                        continue;
                    }
                    let solved = solver_bodies[index];
                    let low_energy = solved.linear_velocity.dot3(solved.linear_velocity)
                        < self.cinfo.sleeping_linear_threshold
                            * self.cinfo.sleeping_linear_threshold
                        && solved.angular_velocity.dot3(solved.angular_velocity)
                            < self.cinfo.sleeping_angular_threshold
                                * self.cinfo.sleeping_angular_threshold;
                    if low_energy {
                        state.timer += delta_time;
                    } else {
                        state.timer = 0.0;
                    }
                }
            }

            // An island sleeps only when every dynamic member is low-energy and
            // no keyframed body keeps it active.
            let mut newly_sleeping: Vec<BodyId> = Vec::new();
            let mut sleep_joint_slots: Vec<usize> = Vec::new();
            for island in &islands {
                let ready = island.bodies.iter().all(|&index| {
                    if !is_dynamic[index] {
                        // Keyframed members count as active; statics do not.
                        return self
                            .bodies
                            .get(body_ids[index])
                            .map(|body| !body.is_keyframed())
                            .unwrap_or(true);
                    }
                    self.sleep_states
                        .get(&body_ids[index])
                        .map(|state| state.timer >= self.cinfo.time_to_sleep)
                        .unwrap_or(false)
                });
                if !ready {
                    continue;
                }
                for &index in &island.bodies {
                    if !is_dynamic[index] {
                        continue;
                    }
                    let body_id = body_ids[index];
                    if let Some(state) = self.sleep_states.get_mut(&body_id) {
                        if !state.sleeping {
                            state.sleeping = true;
                            newly_sleeping.push(body_id);
                        }
                    }
                }
                for &joint_index in &island.joints {
                    if let Some(&slot) = joint_slots.get(joint_index) {
                        sleep_joint_slots.push(slot);
                    }
                }
            }
            for body_id in newly_sleeping {
                if let Some(motion_id) = self.bodies.get(body_id).map(|body| body.motion_id) {
                    if let Some(motion) = self.motions.get_mut(motion_id) {
                        motion.linear_velocity = Vec4::ZERO;
                        motion.angular_velocity = Vec4::ZERO;
                    }
                }
            }
            // Sleeping islands lose their contact rows anyway (the narrow phase
            // skips them); stale joint warm-start impulses are cleared too.
            for slot in sleep_joint_slots {
                if let Some(Some(entry)) = self.joints.get_mut(slot) {
                    entry.impulses = JointImpulse::default();
                }
            }
        }

        // Integrate and refresh body transforms/AABBs for the next step.
        // Sleeping bodies keep their frozen pose.
        let dynamic_bodies: Vec<(BodyId, MotionId)> = self
            .bodies
            .iter()
            .filter(|body| body.is_dynamic() && !self.is_sleeping(body.id))
            .map(|body| (body.id, body.motion_id))
            .collect();
        // A shared motion must be integrated once even when several bodies
        // reference it; all members then get the same refreshed transform.
        let mut integrated: Vec<MotionId> = Vec::new();
        for (_, motion_id) in &dynamic_bodies {
            if integrated.contains(motion_id) {
                continue;
            }
            integrated.push(*motion_id);
            let Some(motion) = self.motions.get_mut(*motion_id) else {
                continue;
            };
            motion.integrate(delta_time);
            let transform = motion.transform();
            for body in self.bodies.iter_mut() {
                if body.motion_id == *motion_id {
                    body.set_transform(transform);
                }
            }
        }

        self.step_count += 1;
        self.last_delta_time = delta_time;

        // `hknpWorldEx::postSolve`: notify after the step's state is stable.
        let event = PostSolveEvent {
            step_count: self.step_count,
            delta_time,
            manifold_count: self.last_manifold_count,
            contact_count: self.last_contact_count,
            island_count: self.last_islands.len(),
        };
        self.post_solve_signal.emit(&event);
    }
}

pub(crate) struct IslandSolveResult {
    /// Stable island index used to restore deterministic merge order.
    pub(crate) index: usize,
    pub(crate) bodies: Vec<(usize, SolverBody)>,
    pub(crate) contacts: Vec<(usize, ContactImpulse)>,
    /// Continuous `m_frictionRhsMultiplier` feedback, indexed like `contacts`.
    pub(crate) friction_fractions: Vec<(usize, f32)>,
    /// Next-step velocity RHS feedback, indexed like `contacts`.
    pub(crate) friction_feedbacks: Vec<(usize, FrictionFeedback)>,
    pub(crate) joints: Vec<(usize, JointImpulse)>,
}

/// One kept contact point awaiting one-to-one warm-start matching.
struct PendingContactPoint {
    group: usize,
    point: usize,
    key: ContactKey,
    /// Original signed distance, needed by the post-hook restitution check.
    distance: f32,
    /// Post-modifier tangent basis exposed to solver-data hooks. Rebuilt from
    /// the final normal downstream, so edits here are hook-local.
    tangent_1: Vec4,
    tangent_2: Vec4,
}

/// Per-manifold restitution check inputs (`hknpRestitutionModifier::
/// checkContactsForRestitution` inputs captured once per manifold).
struct RestitutionCheck {
    /// Current (post-gravity) solver velocities of the pair.
    relative_linear: Vec4,
    angular_a: Vec4,
    angular_b: Vec4,
    position_a: Vec4,
    position_b: Vec4,
    /// Combined material restitution of the pair (always `> 0` here).
    restitution: f32,
    /// Previous-step velocities stored in the pair's property.
    old: RestitutionVelocities,
    /// `negContactRestingVelocity = -factor * nominalGravityLength * dt`.
    neg_contact_resting_velocity: f32,
    /// `(bodyA.control | bodyB.control) & APPLIED_RESTITUTION` subset.
    applied_last_step: bool,
    /// Previous-step integration velocities of the two motions
    /// (`getPreviousStepVelocity` subset).
    previous_a: (Vec4, Vec4),
    previous_b: (Vec4, Vec4),
    /// `solverInfo.m_prevStepIntegrationDeltaTime` subset.
    previous_step_delta_time: f32,
}

impl RestitutionCheck {
    /// Per-point velocity from arbitrary velocity inputs against the current
    /// manifold geometry (`hknpStreamContactJacobianUtil::getContactVelocities`
    /// subset).
    fn point_velocity(
        &self,
        relative_linear: Vec4,
        angular_a: Vec4,
        angular_b: Vec4,
        position: Vec4,
        normal: Vec4,
    ) -> f32 {
        let arm_a = angular_a.cross3(position - self.position_a);
        let arm_b = angular_b.cross3(position - self.position_b);
        normal.dot3(relative_linear + arm_a - arm_b)
    }

    /// Evaluate the per-point restitution criteria and return the velocity
    /// offset (`<= 0`) plus whether restitution applies.
    fn check_point(
        &self,
        position: Vec4,
        normal: Vec4,
        distance: f32,
        delta_time: f32,
    ) -> (f32, bool) {
        let new_velocity = self.point_velocity(
            self.relative_linear,
            self.angular_a,
            self.angular_b,
            position,
            normal,
        );
        let old_velocity = self.point_velocity(
            self.old.relative_linear,
            self.old.angular_a,
            self.old.angular_b,
            position,
            normal,
        );
        // Criteria: the previous normal velocity exceeded one step's gravity
        // acceleration; the current velocity slowed by at least 10%; the
        // distance closes within one substep at the previous velocity.
        let mut apply = old_velocity < self.neg_contact_resting_velocity
            && new_velocity > old_velocity * 0.9
            && distance < -old_velocity * delta_time;
        let impact_velocity = if self.applied_last_step {
            // Conservative TOI estimate using the previous step's integration
            // velocities, so repeated restitution does not gain energy.
            let integration_velocity = self.point_velocity(
                self.previous_a.0 - self.previous_b.0,
                self.previous_a.1,
                self.previous_b.1,
                position,
                normal,
            );
            let old_distance = distance - integration_velocity * self.previous_step_delta_time;
            let old_movement = old_velocity * self.previous_step_delta_time;
            let toi = (old_distance / -old_movement).min(1.0);
            apply &= old_distance > 0.0 && old_movement < 0.0;
            let blended = old_velocity * (1.0 - toi) + new_velocity * toi;
            apply &= blended < self.neg_contact_resting_velocity;
            blended
        } else {
            old_velocity
        };
        let restitution_velocity = if apply {
            (impact_velocity - self.neg_contact_resting_velocity) * self.restitution
        } else {
            0.0
        };
        (restitution_velocity, apply)
    }

    /// Current pair velocities to persist for the next step (`Property` store).
    fn store(&self) -> RestitutionVelocities {
        RestitutionVelocities {
            relative_linear: self.relative_linear,
            angular_a: self.angular_a,
            angular_b: self.angular_b,
        }
    }
}

/// Immutable solver inputs snapshot for one step's island schedule.
pub(crate) struct IslandSolveBuffers<'a> {
    pub(crate) solver_bodies: &'a [SolverBody],
    pub(crate) constraints: &'a [ContactConstraint],
    pub(crate) contact_impulses: &'a [ContactImpulse],
    pub(crate) solver_joints: &'a [JointConstraint],
    pub(crate) joint_impulses: &'a [JointImpulse],
}
