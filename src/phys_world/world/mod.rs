//! `hknpWorld` — world assembly and single-threaded step pipeline.

/// glam `Vec4` 进出 legacy `Transform` 的逐位复制边界（`Transform` 签名链
/// 保持 legacy，见 docs/refactor-glam-plan.md Phase 3 惯例①）。
use std::collections::{BTreeSet, HashMap};
use std::fmt;
use std::sync::Arc;

use crate::base_math::{DVec4, Mat3Ext, Transform, Vec4};
use crate::base_thread::{TaskExecutor, ThreadPool, WorkStealingPool};
use crate::phys_body::{
    Body, BodyManager, MaterialLibrary, Motion, MotionManager, MotionProperties,
    MotionPropertiesLibrary,
};
use crate::phys_collide::{
    BodyAabb, BroadPhase, BroadPhaseConfig, BroadPhaseScratch, CollisionFilter,
};
use crate::phys_shape::{Shape, ShapeMassCache};
use crate::phys_solver::{Solver, SolverSettings};
use crate::phys_types::{BodyId, MotionId, MotionPropertiesId, ShapeKey};

use crate::phys_world::cache::{ContactImpulseCache, GskCache, RestitutionCache};
use crate::phys_world::constraint::JointSlot;
use crate::phys_world::contact_modifier::ContactModifierRegistry;
use crate::phys_world::events::TriggerEventMerger;
use crate::phys_world::signals::{MassSignal, PostSolveSignal};
use crate::phys_world::solver_data::SolverDataHookRegistry;
use crate::phys_world::{
    BodySnapshot, ExecutorKind, IslandInfo, PostCollideSignal, SchedulerConfig, TriggerSignal,
    WorldCinfo, WorldSnapshot, WorldStats,
};

mod body;
mod constraints;
mod contacts;
mod events;
mod mass;
mod step;
#[cfg(test)]
mod tests;

fn transform_point_glam(transform: &Transform, point: Vec4) -> Vec4 {
    transform.transform_point(point)
}

/// [`transform_point_glam`] 的逆变换版本。
#[inline]
fn inverse_transform_point_glam(transform: &Transform, point: Vec4) -> Vec4 {
    transform.inverse_transform_point(point)
}

/// legacy `Mat3::rotate` 的 glam 包装（列乘分量顺序逐位不变）。
#[inline]
fn rotate_glam(rotation: &crate::base_math::Mat3, v: Vec4) -> Vec4 {
    rotation.rotate_sdk(v)
}

/// Per-body deactivation state (the world's deactivation-manager subset).
#[derive(Clone, Copy, Debug, Default)]
struct SleepState {
    /// Seconds the body has continuously stayed below the sleeping thresholds.
    timer: f32,
    /// Whether the body is currently asleep (velocity zero, no narrow phase).
    sleeping: bool,
}

/// How `attachBodies`/`detachBodies` update the shared motion's mass
/// properties (`hknpWorld::UpdateMotionMode` subset).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MotionMassUpdateMode {
    /// Leave the motion's mass properties untouched (SDK default).
    Keep,
    /// Incrementally update the compound mass properties. This subset uses
    /// the same deterministic rebuild as [`Self::Rebuild`].
    Update,
    /// Recompute mass, center of mass and diagonal inertia from all members.
    Rebuild,
}

/// A group of bodies sharing one non-static motion (`hknpMotion` attachment
/// list subset). Members are stored in insertion order so all iteration that
/// affects simulation state is deterministic.
#[derive(Clone, Debug)]
struct MotionGroup {
    motion_id: MotionId,
    members: Vec<BodyId>,
}

type TriggerPairKey = (BodyId, BodyId, ShapeKey, ShapeKey);

/// Immutable narrow-phase candidate (body pair plus shape/transform copies).
#[derive(Clone)]
pub(crate) struct ContactCandidate {
    body_a: BodyId,
    body_b: BodyId,
    shape_a: Arc<dyn Shape>,
    transform_a: Transform,
    shape_b: Arc<dyn Shape>,
    transform_b: Transform,
    /// Body version used to invalidate cached GSK witnesses on shape changes.
    shape_version_a: u64,
    shape_version_b: u64,
}

/// Physics world (`hknpWorld`).
///
/// Integrates dynamic bodies over convex shapes using a deterministic
/// single-threaded pipeline.
pub struct World {
    cinfo: WorldCinfo,
    gravity: Vec4,
    /// f64 world origin for large-world coordinates; body/motion transforms stay
    /// small f32 values relative to it.
    world_origin: DVec4,
    bodies: BodyManager,
    motions: MotionManager,
    /// `hknpMotionPropertiesLibrary` speed-limit templates.
    motion_properties: MotionPropertiesLibrary,
    broad_phase: BroadPhase,
    /// Reusable broad-phase buffers, so each step does not re-allocate the
    /// grid entries and candidate pair list.
    broad_phase_scratch: BroadPhaseScratch,
    /// Reusable broad-phase input buffer (`BodyAabb` per body, rebuilt each
    /// step without allocation).
    broad_phase_entries: Vec<BodyAabb>,
    joints: Vec<Option<JointSlot>>,
    joint_count: usize,
    solver: Solver,
    /// Reusable worker pool for pooled `step_with_threads`, created lazily.
    thread_pool: Option<Arc<ThreadPool>>,
    /// Opt-in backend selection for `step_with_scheduler`.
    scheduler: SchedulerConfig,
    /// Executor used by `step_with_scheduler` (explicit or lazily created).
    dynamic_executor: Option<Arc<dyn TaskExecutor>>,
    /// Whether `dynamic_executor` was provided by the caller.
    executor_is_explicit: bool,
    contact_cache: ContactImpulseCache,
    /// Opt-in persisted GJK witness cache (`hknpGskCollisionCache` subset).
    gsk_cache: GskCache,
    /// `hknpWorld::m_materialLibrary` subset — materials resolved by body
    /// `material_id` during contact-row construction.
    material_library: MaterialLibrary,
    /// Restitution velocity property per body pair (`hknpRestitutionModifier`
    /// collision-cache property subset); rebuilt every step.
    restitution_cache: RestitutionCache,
    /// Bodies whose contacts applied restitution in the previous step
    /// (`hknpCollisionControl::APPLIED_RESTITUTION` subset).
    restitution_applied_bodies: BTreeSet<BodyId>,
    sleep_states: HashMap<BodyId, SleepState>,
    last_islands: Vec<IslandInfo>,
    /// `hknpWorld::m_collisionFilter` — optional collision filter consulted
    /// during contact generation and queries.
    collision_filter: Option<Arc<dyn CollisionFilter>>,
    /// Shared-motion groups; indices are stable and never reused.
    motion_groups: Vec<MotionGroup>,
    /// Body → shared-motion group lookup (never iterated).
    group_of_body: HashMap<BodyId, usize>,
    /// Insertion-ordered shape mass-property cache.
    mass_cache: ShapeMassCache,
    /// Mass-property change notifications (post-rebuild dispatch).
    mass_signal: MassSignal,
    /// Post-solve notifications (`hknpWorld::m_signals.m_postSolve` subset).
    post_solve_signal: PostSolveSignal,
    /// Bodies flagged as trigger volumes (`hknpCollisionFlags::IS_TRIGGER` subset).
    trigger_bodies: BTreeSet<BodyId>,
    /// Trigger pairs that overlapped at the end of the previous step.
    active_trigger_pairs: BTreeSet<TriggerPairKey>,
    /// Per-step trigger enter/exit accumulator (`hknpEventMergeAndDispatcher`).
    trigger_merge: TriggerEventMerger,
    /// World trigger event dispatch.
    trigger_signal: TriggerSignal,
    /// Pre-solve contact snapshots for character rigid-body listeners.
    post_collide_signal: PostCollideSignal,
    /// Deterministic contact-row editors applied before islands are built.
    contact_modifiers: ContactModifierRegistry,
    /// Deterministic Jacobian-like row viewers applied after contact editors.
    solver_data_hooks: SolverDataHookRegistry,
    step_count: u64,
    last_delta_time: f32,
    last_manifold_count: usize,
    last_contact_count: usize,
    /// Manifolds whose normals were unified by the opt-in neighbour welding
    /// pass during the most recent step (0 when welding is disabled).
    last_welded_manifold_count: usize,
    /// Cached GSK witnesses consumed during the most recent step (0 when the
    /// warm-start cache is disabled).
    last_gsk_cache_hit_count: usize,
    /// Distinct shapes whose faces were cached in the most recent step (0
    /// unless `WorldCinfo::enable_shape_face_cache` is enabled).
    last_shape_face_cache_entry_count: usize,
    /// Rows exposed to block-stream hooks during the most recent step.
    last_solver_block_row_count: usize,
    /// Immediate-contact rows appended during the most recent step.
    last_immediate_contact_row_count: usize,
}

impl fmt::Debug for World {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("World")
            .field("cinfo", &self.cinfo)
            .field("gravity", &self.gravity)
            .field("bodies", &self.bodies)
            .field("motions", &self.motions)
            .field("motion_properties", &self.motion_properties)
            .field("broad_phase", &self.broad_phase)
            .field("joints", &self.joints)
            .field("joint_count", &self.joint_count)
            .field("solver", &self.solver)
            .field(
                "thread_pool",
                &self.thread_pool.as_ref().map(|pool| pool.num_threads()),
            )
            .field("scheduler", &self.scheduler)
            .field(
                "executor",
                &self
                    .dynamic_executor
                    .as_ref()
                    .map(|executor| executor.name()),
            )
            .field("contact_cache", &self.contact_cache)
            .field("gsk_cache", &self.gsk_cache)
            .field("material_library", &self.material_library)
            .field("restitution_cache", &self.restitution_cache)
            .field(
                "restitution_applied_bodies",
                &self.restitution_applied_bodies.len(),
            )
            .field("sleep_states", &self.sleep_states)
            .field("last_islands", &self.last_islands)
            .field("collision_filter", &self.collision_filter.is_some())
            .field("mass_cache", &self.mass_cache)
            .field("mass_signal", &self.mass_signal)
            .field("post_solve_signal", &self.post_solve_signal)
            .field("trigger_bodies", &self.trigger_bodies.len())
            .field("active_trigger_pairs", &self.active_trigger_pairs.len())
            .field("trigger_signal", &self.trigger_signal)
            .field("post_collide_signal", &self.post_collide_signal)
            .field("contact_modifiers", &self.contact_modifiers)
            .field("solver_data_hooks", &self.solver_data_hooks)
            .field("step_count", &self.step_count)
            .field("last_delta_time", &self.last_delta_time)
            .field("last_manifold_count", &self.last_manifold_count)
            .field("last_contact_count", &self.last_contact_count)
            .field(
                "last_welded_manifold_count",
                &self.last_welded_manifold_count,
            )
            .field("last_gsk_cache_hit_count", &self.last_gsk_cache_hit_count)
            .field(
                "last_shape_face_cache_entry_count",
                &self.last_shape_face_cache_entry_count,
            )
            .field(
                "last_solver_block_row_count",
                &self.last_solver_block_row_count,
            )
            .field(
                "last_immediate_contact_row_count",
                &self.last_immediate_contact_row_count,
            )
            .finish()
    }
}

impl World {
    /// Create a world from construction info.
    pub fn new(cinfo: WorldCinfo) -> Self {
        let gravity = cinfo.gravity;
        let solver_settings = SolverSettings {
            iterations: cinfo.solver_iterations,
            warm_starting: cinfo.enable_warm_starting,
            ..SolverSettings::default()
        };
        Self {
            bodies: BodyManager::with_capacity(cinfo.body_buffer_capacity),
            motions: MotionManager::with_capacity(cinfo.motion_buffer_capacity),
            motion_properties: MotionPropertiesLibrary::new(),
            broad_phase: BroadPhase::new(
                BroadPhaseConfig::default().with_envelope_margin_cells(8.0),
            ),
            broad_phase_scratch: BroadPhaseScratch::default(),
            broad_phase_entries: Vec::new(),
            joints: Vec::new(),
            joint_count: 0,
            solver: Solver::new(solver_settings),
            thread_pool: None,
            scheduler: SchedulerConfig::default(),
            dynamic_executor: None,
            executor_is_explicit: false,
            contact_cache: ContactImpulseCache::default(),
            gsk_cache: GskCache::default(),
            material_library: MaterialLibrary::new(),
            restitution_cache: RestitutionCache::default(),
            restitution_applied_bodies: BTreeSet::new(),
            sleep_states: HashMap::new(),
            last_islands: Vec::new(),
            collision_filter: None,
            motion_groups: Vec::new(),
            group_of_body: HashMap::new(),
            mass_cache: ShapeMassCache::new(),
            mass_signal: MassSignal::default(),
            post_solve_signal: PostSolveSignal::default(),
            trigger_bodies: BTreeSet::new(),
            active_trigger_pairs: BTreeSet::new(),
            trigger_merge: TriggerEventMerger::default(),
            trigger_signal: TriggerSignal::default(),
            post_collide_signal: PostCollideSignal::default(),
            contact_modifiers: ContactModifierRegistry::default(),
            solver_data_hooks: SolverDataHookRegistry::default(),
            cinfo,
            gravity,
            world_origin: DVec4::ZERO,
            step_count: 0,
            last_delta_time: 0.0,
            last_manifold_count: 0,
            last_contact_count: 0,
            last_welded_manifold_count: 0,
            last_gsk_cache_hit_count: 0,
            last_shape_face_cache_entry_count: 0,
            last_solver_block_row_count: 0,
            last_immediate_contact_row_count: 0,
        }
    }

    /// The construction info used to create this world.
    pub fn cinfo(&self) -> &WorldCinfo {
        &self.cinfo
    }

    /// Resolve the motion driven by a body, following shared-motion groups.
    fn motion_of_body(&self, body_id: BodyId) -> Option<MotionId> {
        let body = self.bodies.get(body_id)?;
        if body.motion_id == MotionId::PRESET_STATIC {
            return None;
        }
        if let Some(index) = self.group_of_body.get(&body_id).copied() {
            return Some(self.motion_groups[index].motion_id);
        }
        Some(body.motion_id)
    }

    /// The motion-property template library (`hknpMotionPropertiesLibrary` subset).
    pub fn motion_properties_library(&self) -> &MotionPropertiesLibrary {
        &self.motion_properties
    }

    /// Mutable access to the template library.
    ///
    /// SDK callers are warned that limit changes propagate at the next step;
    /// [`World::step`] re-applies changed limits to all live motions then.
    pub fn motion_properties_library_mut(&mut self) -> &mut MotionPropertiesLibrary {
        &mut self.motion_properties
    }

    /// Resolve one template, returning `None` for unknown IDs.
    pub fn motion_properties(&self, id: MotionPropertiesId) -> Option<MotionProperties> {
        self.motion_properties
            .contains(id)
            .then(|| self.motion_properties.get(id))
    }

    /// Register a motion-property template and return its ID.
    pub fn add_motion_properties(
        &mut self,
        properties: MotionProperties,
    ) -> Option<MotionPropertiesId> {
        self.motion_properties.add_entry(properties)
    }

    /// Update a template; changed limits take effect on the next step.
    pub fn update_motion_properties(
        &mut self,
        id: MotionPropertiesId,
        properties: MotionProperties,
    ) -> bool {
        self.motion_properties.update_entry(id, properties)
    }

    /// Apply a template's speed limits to one motion, if the opt-in is on.
    fn apply_motion_properties_to_motion(
        &mut self,
        motion_id: MotionId,
        id: MotionPropertiesId,
    ) -> bool {
        let properties = self.motion_properties.get(id);
        if let Some(motion) = self.motions.get_mut(motion_id) {
            motion.apply_motion_properties(id, properties, self.cinfo.enable_motion_speed_limit);
            true
        } else {
            false
        }
    }

    /// Re-apply templates to every live motion at step entry (`syncSpeedLimits`).
    ///
    /// This is a no-op when the opt-in is off or no template changed, so the
    /// default pipeline remains bit-identical.
    fn sync_motion_speed_limits(&mut self) {
        if !self.cinfo.enable_motion_speed_limit {
            return;
        }
        let pending: Vec<(MotionId, MotionPropertiesId)> = self
            .motions
            .iter()
            .map(|(id, motion)| (id, motion.motion_properties_id))
            .collect();
        for (motion_id, id) in pending {
            self.apply_motion_properties_to_motion(motion_id, id);
        }
    }

    /// Assign a template to a body's motion (`hknpWorld::setBodyMotionProperties`).
    ///
    /// Shared-motion members all use the group's single motion. The ID is
    /// recorded even when the opt-in is off, so enabling it later syncs on the
    /// next step.
    pub fn set_body_motion_properties(&mut self, body_id: BodyId, id: MotionPropertiesId) -> bool {
        if !self.motion_properties.contains(id) {
            return false;
        }
        let Some(motion_id) = self.motion_of_body(body_id) else {
            return false;
        };
        self.apply_motion_properties_to_motion(motion_id, id)
    }

    /// The template ID currently assigned to a body's motion.
    pub fn body_motion_properties_id(&self, body_id: BodyId) -> Option<MotionPropertiesId> {
        let motion_id = self.motion_of_body(body_id)?;
        self.motions
            .get(motion_id)
            .map(|motion| motion.motion_properties_id)
    }

    /// Attach a reusable worker pool for [`World::step_with_threads`].
    ///
    /// The world stays `Send + Sync`: the pool is shared through `Arc` and only
    /// submits `'static` task-graph jobs. Passing a pool avoids creating scoped
    /// workers on every step; [`World::step`] never uses it.
    pub fn set_thread_pool(&mut self, pool: Arc<ThreadPool>) {
        self.thread_pool = Some(pool);
    }

    /// Detach the reusable pool. Later multi-threaded steps create a new one.
    pub fn clear_thread_pool(&mut self) {
        self.thread_pool = None;
    }

    /// The attached reusable pool, if any.
    pub fn thread_pool(&self) -> Option<&ThreadPool> {
        self.thread_pool.as_deref()
    }

    /// Return a pool with at least `threads` workers, creating or replacing the
    /// attached pool when necessary. Existing larger pools are reused as-is;
    /// chunk counts remain caller-controlled so smaller requests only occupy a
    /// subset of the workers.
    fn ensure_thread_pool(&mut self, threads: usize) -> Arc<ThreadPool> {
        if let Some(pool) = &self.thread_pool {
            if pool.num_threads() >= threads {
                return Arc::clone(pool);
            }
        }
        let pool = Arc::new(ThreadPool::with_name("hk-step", threads));
        self.thread_pool = Some(Arc::clone(&pool));
        pool
    }

    /// Configure the backend used by [`World::step_with_scheduler`].
    ///
    /// Changing the backend discards an automatically created executor; an
    /// executor supplied through [`World::set_executor`] is preserved.
    pub fn set_scheduler_config(&mut self, config: SchedulerConfig) {
        self.scheduler = config;
        if !self.executor_is_explicit {
            self.dynamic_executor = None;
        }
    }

    /// Current scheduling configuration.
    pub fn scheduler_config(&self) -> &SchedulerConfig {
        &self.scheduler
    }

    /// Use a caller-owned executor for [`World::step_with_scheduler`].
    ///
    /// This overrides [`SchedulerConfig::executor`] while leaving
    /// [`SchedulerConfig::respect_priority`] in effect.
    pub fn set_executor(&mut self, executor: Arc<dyn TaskExecutor>) {
        self.dynamic_executor = Some(executor);
        self.executor_is_explicit = true;
    }

    /// Remove a caller-owned executor and fall back to scheduler config.
    pub fn clear_executor(&mut self) {
        self.dynamic_executor = None;
        self.executor_is_explicit = false;
    }

    fn ensure_scheduler_executor(&mut self, threads: usize) -> Arc<dyn TaskExecutor> {
        if let Some(executor) = &self.dynamic_executor {
            if executor.num_threads() >= threads {
                return Arc::clone(executor);
            }
        }
        let executor: Arc<dyn TaskExecutor> = match self.scheduler.executor {
            ExecutorKind::Pool => self.ensure_thread_pool(threads),
            ExecutorKind::WorkStealing => Arc::new(WorkStealingPool::new(threads)),
        };
        self.dynamic_executor = Some(Arc::clone(&executor));
        executor
    }

    /// Current gravity (`getGravity`).
    pub fn gravity(&self) -> Vec4 {
        self.gravity
    }

    /// Set gravity (`setGravity`).
    pub fn set_gravity(&mut self, gravity: Vec4) {
        self.gravity = gravity;
    }

    /// Set the collision filter (`setCollisionFilter`); `None` removes it.
    ///
    /// The filter is consulted for every broad-phase candidate pair during
    /// contact generation and for world queries (through
    /// [`crate::phys_world::QueryFilter::filter_info`]).
    pub fn set_collision_filter(&mut self, filter: Option<Arc<dyn CollisionFilter>>) {
        self.collision_filter = filter;
    }

    /// The current collision filter, if any (`getCollisionFilter`).
    pub fn collision_filter(&self) -> Option<&Arc<dyn CollisionFilter>> {
        self.collision_filter.as_ref()
    }

    /// Replace the material library (`hknpWorld::setMaterialLibrary` subset).
    ///
    /// The library is resolved by [`crate::phys_types::MaterialId`]
    /// during contact-row construction; invalid or out-of-range ids fall back
    /// to the default preset. The default library reproduces the SDK presets,
    /// so replacing it is the only way friction/restitution values change.
    pub fn set_material_library(&mut self, library: MaterialLibrary) {
        self.material_library = library;
    }

    /// The current material library (`hknpWorld::getMaterialLibrary` subset).
    pub fn material_library(&self) -> &MaterialLibrary {
        &self.material_library
    }

    /// Number of live bodies.
    pub fn body_count(&self) -> usize {
        self.bodies.len()
    }

    /// Number of solver steps taken (`getStepCount`).
    pub fn step_count(&self) -> u64 {
        self.step_count
    }

    /// Delta time of the most recent step.
    pub fn last_delta_time(&self) -> f32 {
        self.last_delta_time
    }

    /// Resolve a body (`getBody`).
    pub fn body(&self, body_id: BodyId) -> Option<&Body> {
        self.bodies.get(body_id)
    }

    /// Resolve a body mutably.
    pub fn body_mut(&mut self, body_id: BodyId) -> Option<&mut Body> {
        self.bodies.get_mut(body_id)
    }

    /// Iterate over live bodies in slot order.
    pub fn bodies(&self) -> impl Iterator<Item = &Body> + '_ {
        self.bodies.iter()
    }

    /// Resolve a motion (`getMotion`).
    pub fn motion(&self, motion_id: MotionId) -> Option<&Motion> {
        self.motions.get(motion_id)
    }

    /// Resolve a motion mutably.
    pub fn motion_mut(&mut self, motion_id: MotionId) -> Option<&mut Motion> {
        self.motions.get_mut(motion_id)
    }

    pub fn stats(&self) -> WorldStats {
        WorldStats {
            body_count: self.bodies.len(),
            motion_count: self.motions.len(),
            step_count: self.step_count,
            last_manifold_count: self.last_manifold_count,
            last_contact_count: self.last_contact_count,
            last_island_count: self.last_islands.len(),
            sleeping_body_count: self
                .sleep_states
                .values()
                .filter(|state| state.sleeping)
                .count(),
        }
    }

    /// Capture a deterministic snapshot of all bodies in slot order.
    ///
    /// This is the Rust-side input for `hvk-trace v1` golden traces and for
    /// bitwise determinism checks.
    pub fn snapshot(&self) -> WorldSnapshot {
        let bodies = self
            .bodies
            .iter()
            .map(|body| {
                let motion = self.motions.get(body.motion_id);
                BodySnapshot {
                    body: body.id,
                    position: body.transform.translation,
                    orientation: motion
                        .map(|motion| motion.orientation)
                        .unwrap_or_else(|| body.transform.rotation_quaternion()),
                    linear_velocity: motion
                        .map(|motion| motion.linear_velocity)
                        .unwrap_or(Vec4::ZERO),
                    angular_velocity: motion
                        .map(|motion| motion.angular_velocity)
                        .unwrap_or(Vec4::ZERO),
                }
            })
            .collect();
        WorldSnapshot {
            step_count: self.step_count,
            bodies,
        }
    }
}

pub(crate) use contacts::{collide_candidate, collide_candidate_seeded, contacts_from_candidates};
pub(crate) use step::{IslandSolveBuffers, IslandSolveResult};
