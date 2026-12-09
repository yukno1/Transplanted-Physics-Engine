//! Pre-solve Jacobian-like row view (`hknpSolverData` subset).
//!
//! The SDK lets `hknpCharacterRigidBody::onPostCollideSignal` read and edit
//! solver data before the solve. This module exposes the deterministic part:
//! a contact row's normal, tangent basis, penetration, friction and warm-start
//! impulses. It intentionally does **not** reproduce `hknpSolverData`'s
//! block-stream memory layout or raw `hknpContactJacobian` pointers.
//!
//! Hooks run after [`crate::phys_world::ContactModifier`] callbacks and before islands and
//! the solver are built, in registration order over a per-step snapshot.

use std::collections::HashMap;
use std::fmt;
use std::ops::Range;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::base_math::{Transform, Vec4, Vec4Ext};
use crate::phys_solver::FrictionFeedback;
use crate::phys_types::BodyId;
use crate::phys_world::tasks::{
    PreparedContactPoint, PreparedContactRowGroup, PreparedRestitution,
};

/// Listener handle returned by [`SolverDataHookRegistry::register`].
pub type SolverDataHookId = u64;

/// Rows in each deterministic block of a [`SolverBlockStream`].
pub const SOLVER_BLOCK_ROWS: usize = 16;

/// Semantic flags of one solver row (not SDK byte-layout flags).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SolverRowFlags(u16);

impl SolverRowFlags {
    /// Row was appended as a single-step immediate contact.
    pub const IMMEDIATE: Self = Self(1 << 0);
    /// Body A has no dynamic solver velocity.
    pub const STATIC_A: Self = Self(1 << 1);
    /// Body B has no dynamic solver velocity.
    pub const STATIC_B: Self = Self(1 << 2);

    #[inline]
    pub const fn bits(self) -> u16 {
        self.0
    }

    #[inline]
    pub const fn contains(self, flag: Self) -> bool {
        self.0 & flag.0 == flag.0
    }

    #[inline]
    pub fn insert(&mut self, flag: Self) {
        self.0 |= flag.0;
    }

    #[inline]
    pub fn remove(&mut self, flag: Self) {
        self.0 &= !flag.0;
    }
}

/// One contact point of an immediate contact, in world space.
#[derive(Clone, Debug, PartialEq)]
pub struct ImmediateContactPoint {
    /// World-space contact position.
    pub position: Vec4,
    /// World-space contact normal (B → A); normalized by row construction.
    pub normal: Vec4,
    /// Non-negative penetration depth.
    pub penetration: f32,
}

/// Single-step contact descriptor appended to a [`SolverBlockStream`].
#[derive(Clone, Debug, PartialEq)]
pub struct ImmediateContactDesc {
    pub body_a: BodyId,
    pub body_b: BodyId,
    pub points: Vec<ImmediateContactPoint>,
    pub friction: f32,
    pub static_friction_extra: f32,
    pub friction_fraction: f32,
    pub normal_impulse: f32,
    pub tangent_impulse_1: f32,
    pub tangent_impulse_2: f32,
    pub restitution_velocity: f32,
    pub friction_scale: f32,
}

impl Default for ImmediateContactDesc {
    fn default() -> Self {
        Self {
            body_a: BodyId::INVALID,
            body_b: BodyId::INVALID,
            points: Vec::new(),
            friction: 0.0,
            static_friction_extra: 0.0,
            friction_fraction: 0.0,
            normal_impulse: 0.0,
            tangent_impulse_1: 0.0,
            tangent_impulse_2: 0.0,
            restitution_velocity: 0.0,
            friction_scale: 1.0,
        }
    }
}

/// Read-only context supplied to [`SolverDataHook::modify_block`].
pub struct SolverBlockContext<'a> {
    solver_indices: &'a HashMap<BodyId, usize>,
    transforms: &'a dyn Fn(BodyId) -> Option<Transform>,
    friction: &'a dyn Fn(BodyId, BodyId) -> f32,
    step_number: u64,
    delta_time: f32,
}

impl<'a> SolverBlockContext<'a> {
    pub(crate) fn new(
        solver_indices: &'a HashMap<BodyId, usize>,
        transforms: &'a dyn Fn(BodyId) -> Option<Transform>,
        friction: &'a dyn Fn(BodyId, BodyId) -> f32,
        step_number: u64,
        delta_time: f32,
    ) -> Self {
        Self {
            solver_indices,
            transforms,
            friction,
            step_number,
            delta_time,
        }
    }

    /// Solver slot of a body registered for this step.
    pub fn solver_index(&self, body: BodyId) -> Option<usize> {
        self.solver_indices.get(&body).copied()
    }

    /// Current world transform of a body.
    pub fn transform(&self, body: BodyId) -> Option<Transform> {
        (self.transforms)(body)
    }

    /// Combined dynamic friction of a body pair from the world material library.
    pub fn friction_for_pair(&self, body_a: BodyId, body_b: BodyId) -> f32 {
        (self.friction)(body_a, body_b)
    }

    /// Step number that owns this block stream.
    pub fn step_number(&self) -> u64 {
        self.step_number
    }

    /// Delta time of this step.
    pub fn delta_time(&self) -> f32 {
        self.delta_time
    }
}

/// One Jacobian-like contact row exposed by [`SolverBlockStream`].
#[derive(Clone, Debug, PartialEq)]
pub struct SolverBlockRow {
    pub body_a: BodyId,
    pub body_b: BodyId,
    pub solver_a: usize,
    pub solver_b: usize,
    pub normal: Vec4,
    pub position: Vec4,
    pub penetration: f32,
    pub friction: f32,
    pub static_friction_extra: f32,
    pub friction_fraction: f32,
    pub normal_impulse: f32,
    pub tangent_impulse_1: f32,
    pub tangent_impulse_2: f32,
    pub restitution_velocity: f32,
    pub friction_scale: f32,
    /// Per-iteration normal impulse increment cap; `f32::MAX` disables it.
    pub max_contact_impulse: f32,
    /// Applied fraction of the cap once an increment is clipped.
    pub fraction_of_clipped_impulse_to_apply: f32,
    pub flags: SolverRowFlags,
    pub group: usize,
    pub point: usize,
}

/// Origin of one row in the step's prepared contact groups.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolverRowBinding {
    /// Row maps back to a prepared manifold point.
    Existing { group: usize, point: usize },
    /// Row was appended as an immediate contact.
    Immediate { group: usize },
}

#[derive(Clone)]
struct SolverBlock {
    rows: [Option<SolverBlockRow>; SOLVER_BLOCK_ROWS],
}

impl Default for SolverBlock {
    fn default() -> Self {
        Self {
            rows: std::array::from_fn(|_| None),
        }
    }
}

/// Deterministic, block-partitioned row buffer for pre-solve contact editing.
///
/// This is a Rust row view, not a byte-compatible `hkBlockStream`: rows are
/// stored in fixed-size blocks and addressed by stable index, with manifold
/// offsets and bindings back to the prepared contact groups.
pub struct SolverBlockStream {
    blocks: Vec<SolverBlock>,
    len: usize,
    group_offsets: Vec<usize>,
    bindings: Vec<SolverRowBinding>,
    immediate_groups: Vec<PreparedContactRowGroup>,
}

impl fmt::Debug for SolverBlockStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SolverBlockStream")
            .field("len", &self.len)
            .field("blocks", &self.blocks.len())
            .field("groups", &self.group_count())
            .field("immediate_rows", &self.immediate_row_count())
            .finish()
    }
}

impl SolverBlockStream {
    pub(crate) fn from_prepared(groups: &[PreparedContactRowGroup]) -> Self {
        let mut stream = Self {
            blocks: Vec::new(),
            len: 0,
            group_offsets: Vec::with_capacity(groups.len() + 1),
            bindings: Vec::new(),
            immediate_groups: Vec::new(),
        };
        stream.group_offsets.push(0);
        for (group_index, group) in groups.iter().enumerate() {
            for (point_index, point) in group.points.iter().enumerate() {
                stream.push_row(
                    SolverBlockRow {
                        body_a: group.body_a,
                        body_b: group.body_b,
                        solver_a: group.solver_a,
                        solver_b: group.solver_b,
                        normal: point.normal,
                        position: point.position,
                        penetration: point.penetration,
                        friction: point.friction,
                        static_friction_extra: point.static_friction_extra,
                        friction_fraction: point.friction_fraction,
                        normal_impulse: point.normal_impulse,
                        tangent_impulse_1: point.tangent_impulse_1,
                        tangent_impulse_2: point.tangent_impulse_2,
                        restitution_velocity: point.restitution_velocity,
                        friction_scale: point.friction_scale,
                        max_contact_impulse: point.max_contact_impulse,
                        fraction_of_clipped_impulse_to_apply: point
                            .fraction_of_clipped_impulse_to_apply,
                        flags: SolverRowFlags::default(),
                        group: group_index,
                        point: point_index,
                    },
                    SolverRowBinding::Existing {
                        group: group_index,
                        point: point_index,
                    },
                );
            }
            stream.group_offsets.push(stream.len);
        }
        stream
    }

    fn push_row(&mut self, row: SolverBlockRow, binding: SolverRowBinding) {
        let block = self.len / SOLVER_BLOCK_ROWS;
        let slot = self.len % SOLVER_BLOCK_ROWS;
        if slot == 0 {
            self.blocks.push(SolverBlock::default());
        }
        self.blocks[block].rows[slot] = Some(row);
        self.bindings.push(binding);
        self.len += 1;
    }

    /// Number of addressable rows.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the stream has no rows.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Number of allocated blocks.
    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    /// Number of manifold groups, including appended immediate contacts.
    pub fn group_count(&self) -> usize {
        self.group_offsets.len().saturating_sub(1)
    }

    /// Row range of one manifold group.
    pub fn group_range(&self, group: usize) -> Option<Range<usize>> {
        let start = *self.group_offsets.get(group)?;
        let end = *self.group_offsets.get(group + 1)?;
        Some(start..end)
    }

    /// Where a row came from.
    pub fn row_binding(&self, index: usize) -> Option<SolverRowBinding> {
        self.bindings.get(index).copied()
    }

    /// Read one row by stable index.
    pub fn row(&self, index: usize) -> Option<&SolverBlockRow> {
        self.blocks
            .get(index / SOLVER_BLOCK_ROWS)?
            .rows
            .get(index % SOLVER_BLOCK_ROWS)?
            .as_ref()
    }

    /// Mutate one row by stable index.
    pub fn row_mut(&mut self, index: usize) -> Option<&mut SolverBlockRow> {
        self.blocks
            .get_mut(index / SOLVER_BLOCK_ROWS)?
            .rows
            .get_mut(index % SOLVER_BLOCK_ROWS)?
            .as_mut()
    }

    /// Number of rows appended as immediate contacts.
    pub fn immediate_row_count(&self) -> usize {
        self.bindings
            .iter()
            .filter(|binding| matches!(binding, SolverRowBinding::Immediate { .. }))
            .count()
    }

    /// Append a single-step contact manifold to the stream.
    pub fn add_immediate_contact(
        &mut self,
        desc: &ImmediateContactDesc,
        ctx: &SolverBlockContext<'_>,
    ) -> Option<(usize, Range<usize>)> {
        if desc.points.is_empty() {
            return None;
        }
        let solver_a = ctx.solver_index(desc.body_a)?;
        let solver_b = ctx.solver_index(desc.body_b)?;
        let transform_b = ctx.transform(desc.body_b)?;
        let scalars = [
            desc.friction,
            desc.static_friction_extra,
            desc.friction_fraction,
            desc.normal_impulse,
            desc.tangent_impulse_1,
            desc.tangent_impulse_2,
            desc.restitution_velocity,
            desc.friction_scale,
        ];
        if !scalars.iter().all(|value| value.is_finite()) {
            return None;
        }
        for point in &desc.points {
            if !vec4_is_finite(point.position)
                || !vec4_is_finite(point.normal)
                || point.normal.length3() <= 1e-10
                || !point.penetration.is_finite()
            {
                return None;
            }
        }

        let group = self.group_count();
        let start = self.len;
        self.group_offsets.push(start);
        let mut points = Vec::with_capacity(desc.points.len());
        for (point_index, point) in desc.points.iter().enumerate() {
            self.push_row(
                SolverBlockRow {
                    body_a: desc.body_a,
                    body_b: desc.body_b,
                    solver_a,
                    solver_b,
                    normal: point.normal,
                    position: point.position,
                    penetration: point.penetration,
                    friction: desc.friction,
                    static_friction_extra: desc.static_friction_extra,
                    friction_fraction: desc.friction_fraction,
                    normal_impulse: desc.normal_impulse,
                    tangent_impulse_1: desc.tangent_impulse_1,
                    tangent_impulse_2: desc.tangent_impulse_2,
                    restitution_velocity: desc.restitution_velocity,
                    friction_scale: desc.friction_scale,
                    max_contact_impulse: f32::MAX,
                    fraction_of_clipped_impulse_to_apply: 1.0,
                    flags: SolverRowFlags::IMMEDIATE,
                    group,
                    point: point_index,
                },
                SolverRowBinding::Immediate { group },
            );
            points.push(PreparedContactPoint {
                position: point.position,
                normal: point.normal,
                penetration: point.penetration,
                friction: desc.friction,
                static_friction_extra: desc.static_friction_extra,
                friction_fraction: desc.friction_fraction,
                normal_impulse: desc.normal_impulse,
                tangent_impulse_1: desc.tangent_impulse_1,
                tangent_impulse_2: desc.tangent_impulse_2,
                restitution_velocity: desc.restitution_velocity,
                friction_scale: desc.friction_scale,
                max_contact_impulse: f32::MAX,
                fraction_of_clipped_impulse_to_apply: 1.0,
                friction_rhs: FrictionFeedback::default(),
            });
        }
        self.group_offsets.push(self.len);
        self.immediate_groups.push(PreparedContactRowGroup {
            body_a: desc.body_a,
            body_b: desc.body_b,
            solver_a,
            solver_b,
            transform_b,
            step_number: ctx.step_number(),
            delta_time: ctx.delta_time(),
            dropped: 0,
            points,
            restitution: PreparedRestitution::default(),
        });
        Some((group, start..self.len))
    }

    /// Write all row edits back and append immediate manifold groups.
    pub(crate) fn write_back(&self, prepared: &mut Vec<PreparedContactRowGroup>) {
        for (index, binding) in self.bindings.iter().enumerate() {
            let Some(row) = self.row(index) else {
                continue;
            };
            if let SolverRowBinding::Existing { group, point } = *binding {
                let Some(target) = prepared
                    .get_mut(group)
                    .and_then(|group| group.points.get_mut(point))
                else {
                    continue;
                };
                target.normal = row.normal;
                target.position = row.position;
                target.penetration = row.penetration;
                target.friction = row.friction;
                target.static_friction_extra = row.static_friction_extra;
                target.friction_fraction = row.friction_fraction;
                target.normal_impulse = row.normal_impulse;
                target.tangent_impulse_1 = row.tangent_impulse_1;
                target.tangent_impulse_2 = row.tangent_impulse_2;
                target.restitution_velocity = row.restitution_velocity;
                target.friction_scale = row.friction_scale;
                target.max_contact_impulse = row.max_contact_impulse;
                target.fraction_of_clipped_impulse_to_apply =
                    row.fraction_of_clipped_impulse_to_apply;
            }
        }
        for group in &self.immediate_groups {
            prepared.push(group.clone());
        }
    }
}

fn vec4_is_finite(value: Vec4) -> bool {
    value.x.is_finite() && value.y.is_finite() && value.z.is_finite() && value.w.is_finite()
}

/// Mutable view of one Jacobian-like contact row.
pub struct SolverDataView<'a> {
    /// First body of the pair.
    pub body_a: BodyId,
    /// Second body of the pair.
    pub body_b: BodyId,
    /// Unit contact normal (B → A).
    pub normal: &'a mut Vec4,
    /// Deterministic first tangent from [`proton::solver::contact_tangents`].
    pub tangent_1: &'a mut Vec4,
    /// Deterministic second tangent from [`proton::solver::contact_tangents`].
    pub tangent_2: &'a mut Vec4,
    /// Non-negative penetration depth.
    pub penetration: &'a mut f32,
    /// Coulomb friction coefficient.
    pub friction: &'a mut f32,
    /// Cached normal impulse used for warm starting.
    pub normal_impulse: &'a mut f32,
    /// Cached first tangent impulse.
    pub tangent_impulse_1: &'a mut f32,
    /// Cached second tangent impulse.
    pub tangent_impulse_2: &'a mut f32,
    /// Per-iteration normal impulse increment cap (solver-side only).
    pub max_contact_impulse: &'a mut f32,
    /// Applied fraction of the cap once an increment is clipped.
    pub fraction_of_clipped_impulse_to_apply: &'a mut f32,
}

impl SolverDataView<'_> {
    /// Clamp cached impulses to the box approximation of the friction cone.
    ///
    /// The normal impulse is non-negative and each tangential component is
    /// bounded by `friction * normal_impulse`, matching the solver's box clamp.
    pub fn clamp_impulses(&mut self) {
        *self.normal_impulse = self.normal_impulse.max(0.0);
        let limit = self.friction.max(0.0) * *self.normal_impulse;
        *self.tangent_impulse_1 = self.tangent_impulse_1.clamp(-limit, limit);
        *self.tangent_impulse_2 = self.tangent_impulse_2.clamp(-limit, limit);
    }
}

/// Deterministic pre-solve row editor.
pub trait SolverDataHook: Send + Sync {
    /// Inspect and optionally edit one row. Must be side-effect free.
    fn modify(&self, data: &mut SolverDataView<'_>);

    /// Inspect and optionally edit the whole block stream before final row
    /// construction. Only called when solver block streams are enabled.
    fn modify_block(&self, _stream: &mut SolverBlockStream, _ctx: &SolverBlockContext<'_>) {}
}

type StoredHook = (SolverDataHookId, Arc<dyn SolverDataHook>);

/// Thread-safe ordered registry of solver-data hooks.
#[derive(Clone, Default)]
pub struct SolverDataHookRegistry {
    hooks: Arc<Mutex<Vec<StoredHook>>>,
    next_id: Arc<AtomicU64>,
}

impl fmt::Debug for SolverDataHookRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SolverDataHookRegistry")
            .field("hooks", &self.len())
            .finish()
    }
}

impl SolverDataHookRegistry {
    /// Register a hook; callbacks run in ascending id (registration) order.
    pub fn register(&self, hook: Arc<dyn SolverDataHook>) -> SolverDataHookId {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        self.hooks
            .lock()
            .expect("solver data hook registry poisoned")
            .push((id, hook));
        id
    }

    /// Remove a hook by id.
    pub fn unregister(&self, id: SolverDataHookId) -> bool {
        let mut hooks = self
            .hooks
            .lock()
            .expect("solver data hook registry poisoned");
        if let Some(index) = hooks.iter().position(|entry| entry.0 == id) {
            hooks.remove(index);
            true
        } else {
            false
        }
    }

    /// Remove every hook.
    pub fn clear(&self) {
        self.hooks
            .lock()
            .expect("solver data hook registry poisoned")
            .clear();
    }

    /// Number of registered hooks.
    pub fn len(&self) -> usize {
        self.hooks
            .lock()
            .expect("solver data hook registry poisoned")
            .len()
    }

    /// Whether no hooks are registered.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Snapshot used by one step so registration changes cannot split a solve.
    pub fn snapshot(&self) -> Vec<Arc<dyn SolverDataHook>> {
        self.hooks
            .lock()
            .expect("solver data hook registry poisoned")
            .iter()
            .map(|(_, hook)| Arc::clone(hook))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct ScaleImpulse(f32);
    impl SolverDataHook for ScaleImpulse {
        fn modify(&self, view: &mut SolverDataView<'_>) {
            *view.normal_impulse *= self.0;
            view.clamp_impulses();
        }
    }

    struct SetImpulseClip(f32, f32);
    impl SolverDataHook for SetImpulseClip {
        fn modify(&self, view: &mut SolverDataView<'_>) {
            *view.max_contact_impulse = self.0;
            *view.fraction_of_clipped_impulse_to_apply = self.1;
        }
    }

    #[test]
    fn registry_applies_in_order_and_clamps() {
        let registry = SolverDataHookRegistry::default();
        let id = registry.register(Arc::new(ScaleImpulse(2.0)));
        let hooks = registry.snapshot();
        let mut normal = Vec4::Y;
        let mut tangent_1 = Vec4::X;
        let mut tangent_2 = Vec4::Z;
        let mut penetration = 0.1;
        let mut friction = 0.5;
        let mut normal_impulse = 2.0f32;
        let mut tangent_impulse_1 = 4.0f32;
        let mut tangent_impulse_2 = -4.0f32;
        let mut max_contact_impulse = f32::MAX;
        let mut fraction_of_clipped_impulse_to_apply = 1.0f32;
        let mut view = SolverDataView {
            body_a: BodyId::new(1),
            body_b: BodyId::new(2),
            normal: &mut normal,
            tangent_1: &mut tangent_1,
            tangent_2: &mut tangent_2,
            penetration: &mut penetration,
            friction: &mut friction,
            normal_impulse: &mut normal_impulse,
            tangent_impulse_1: &mut tangent_impulse_1,
            tangent_impulse_2: &mut tangent_impulse_2,
            max_contact_impulse: &mut max_contact_impulse,
            fraction_of_clipped_impulse_to_apply: &mut fraction_of_clipped_impulse_to_apply,
        };
        hooks[0].modify(&mut view);
        assert_eq!(normal_impulse, 4.0);
        assert_eq!(tangent_impulse_1, 2.0);
        assert_eq!(tangent_impulse_2, -2.0);
        assert!(registry.unregister(id));
        assert!(registry.is_empty());
    }

    #[test]
    fn solver_view_exposes_impulse_clipping_fields() {
        let registry = SolverDataHookRegistry::default();
        registry.register(Arc::new(SetImpulseClip(0.5, 0.25)));
        let hooks = registry.snapshot();
        let mut normal = Vec4::Y;
        let mut tangent_1 = Vec4::X;
        let mut tangent_2 = Vec4::Z;
        let mut penetration = 0.1;
        let mut friction = 0.5;
        let mut normal_impulse = 1.0f32;
        let mut tangent_impulse_1 = 0.0f32;
        let mut tangent_impulse_2 = 0.0f32;
        let mut max_contact_impulse = f32::MAX;
        let mut fraction_of_clipped_impulse_to_apply = 1.0f32;
        let mut view = SolverDataView {
            body_a: BodyId::new(1),
            body_b: BodyId::new(2),
            normal: &mut normal,
            tangent_1: &mut tangent_1,
            tangent_2: &mut tangent_2,
            penetration: &mut penetration,
            friction: &mut friction,
            normal_impulse: &mut normal_impulse,
            tangent_impulse_1: &mut tangent_impulse_1,
            tangent_impulse_2: &mut tangent_impulse_2,
            max_contact_impulse: &mut max_contact_impulse,
            fraction_of_clipped_impulse_to_apply: &mut fraction_of_clipped_impulse_to_apply,
        };
        hooks[0].modify(&mut view);
        assert_eq!(max_contact_impulse, 0.5);
        assert_eq!(fraction_of_clipped_impulse_to_apply, 0.25);
    }

    fn prepared_group(body_id: u64, points: usize) -> PreparedContactRowGroup {
        let points = (0..points)
            .map(|index| PreparedContactPoint {
                position: Vec4::from_xyz(index as f32, 0.0, 0.0),
                normal: Vec4::Y,
                penetration: 0.1,
                friction: 0.5,
                static_friction_extra: 0.0,
                friction_fraction: 0.0,
                normal_impulse: 1.0,
                tangent_impulse_1: 0.0,
                tangent_impulse_2: 0.0,
                restitution_velocity: 0.0,
                friction_scale: 1.0,
                max_contact_impulse: f32::MAX,
                fraction_of_clipped_impulse_to_apply: 1.0,
                friction_rhs: FrictionFeedback::default(),
            })
            .collect();
        PreparedContactRowGroup {
            body_a: BodyId::new(body_id),
            body_b: BodyId::new(body_id + 1),
            solver_a: 1,
            solver_b: 2,
            transform_b: Transform::IDENTITY,
            step_number: 7,
            delta_time: 1.0 / 60.0,
            dropped: 0,
            points,
            restitution: PreparedRestitution::default(),
        }
    }

    fn context(indices: &HashMap<BodyId, usize>) -> SolverBlockContext<'_> {
        SolverBlockContext::new(
            indices,
            &|_body| Some(Transform::IDENTITY),
            &|_a, _b| 0.5,
            7,
            1.0 / 60.0,
        )
    }

    #[test]
    fn block_stream_partitions_rows_and_tracks_group_offsets() {
        let groups = vec![prepared_group(1, 10), prepared_group(3, 8)];
        let stream = SolverBlockStream::from_prepared(&groups);

        assert_eq!(stream.len(), 18);
        assert_eq!(stream.block_count(), 2);
        assert_eq!(stream.group_count(), 2);
        assert_eq!(stream.group_range(0), Some(0..10));
        assert_eq!(stream.group_range(1), Some(10..18));
        assert_eq!(
            stream.row_binding(16),
            Some(SolverRowBinding::Existing { group: 1, point: 6 })
        );
    }

    #[test]
    fn row_edits_write_back_to_prepared_points() {
        let mut prepared = vec![prepared_group(1, 2)];
        let mut stream = SolverBlockStream::from_prepared(&prepared);
        if let Some(row) = stream.row_mut(1) {
            row.friction = 0.9;
            row.normal_impulse = 3.0;
            row.tangent_impulse_1 = 1.5;
            row.max_contact_impulse = 0.25;
            row.fraction_of_clipped_impulse_to_apply = 0.5;
        }

        stream.write_back(&mut prepared);
        assert_eq!(prepared[0].points[1].friction, 0.9);
        assert_eq!(prepared[0].points[1].normal_impulse, 3.0);
        assert_eq!(prepared[0].points[1].tangent_impulse_1, 1.5);
        assert_eq!(prepared[0].points[1].max_contact_impulse, 0.25);
        assert_eq!(
            prepared[0].points[1].fraction_of_clipped_impulse_to_apply,
            0.5
        );
        assert_eq!(prepared[0].points[0].friction, 0.5);
        assert_eq!(prepared[0].points[0].max_contact_impulse, f32::MAX);
    }

    #[test]
    fn immediate_contact_appends_and_rejects_invalid_input() {
        let indices = HashMap::from([(BodyId::new(10), 1usize), (BodyId::new(11), 2usize)]);
        let ctx = context(&indices);
        let desc = ImmediateContactDesc {
            body_a: BodyId::new(10),
            body_b: BodyId::new(11),
            points: vec![ImmediateContactPoint {
                position: Vec4::ZERO,
                normal: Vec4::Y,
                penetration: 0.2,
            }],
            ..ImmediateContactDesc::default()
        };

        let mut stream = SolverBlockStream::from_prepared(&[]);
        let (group, range) = stream.add_immediate_contact(&desc, &ctx).unwrap();
        assert_eq!((group, range), (0, 0..1));
        assert_eq!(stream.immediate_row_count(), 1);
        assert!(
            stream
                .row(0)
                .is_some_and(|row| row.flags.contains(SolverRowFlags::IMMEDIATE))
        );

        let mut prepared = Vec::new();
        stream.write_back(&mut prepared);
        assert_eq!(prepared.len(), 1);
        assert_eq!(prepared[0].body_a, BodyId::new(10));
        assert_eq!(prepared[0].solver_a, 1);
        assert_eq!(prepared[0].points.len(), 1);

        let mut empty = desc.clone();
        empty.points.clear();
        assert!(stream.add_immediate_contact(&empty, &ctx).is_none());

        let mut non_finite = desc.clone();
        non_finite.points[0].normal = Vec4::new(f32::NAN, 0.0, 0.0, 0.0);
        assert!(stream.add_immediate_contact(&non_finite, &ctx).is_none());

        let mut missing = desc;
        missing.body_a = BodyId::new(99);
        assert!(stream.add_immediate_contact(&missing, &ctx).is_none());
        assert_eq!(stream.immediate_row_count(), 1);
    }

    struct Nudge(f32);
    impl SolverDataHook for Nudge {
        fn modify(&self, _view: &mut SolverDataView<'_>) {}

        fn modify_block(&self, stream: &mut SolverBlockStream, _ctx: &SolverBlockContext<'_>) {
            if let Some(row) = stream.row_mut(0) {
                row.friction += self.0;
            }
        }
    }

    struct NoBlockEdit;
    impl SolverDataHook for NoBlockEdit {
        fn modify(&self, _view: &mut SolverDataView<'_>) {}
    }

    #[test]
    fn block_hooks_run_in_registration_order_and_default_is_noop() {
        let indices = HashMap::from([(BodyId::new(1), 1usize), (BodyId::new(2), 2usize)]);
        let ctx = context(&indices);
        let hooks: Vec<Arc<dyn SolverDataHook>> = vec![
            Arc::new(NoBlockEdit),
            Arc::new(Nudge(0.1)),
            Arc::new(Nudge(0.2)),
        ];
        let mut stream = SolverBlockStream::from_prepared(&[prepared_group(1, 1)]);
        for hook in &hooks {
            hook.modify_block(&mut stream, &ctx);
        }
        assert_eq!(stream.row(0).unwrap().friction, 0.8);
    }
}
