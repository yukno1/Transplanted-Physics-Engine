//! Mass properties, inertia and post-rebuild change notifications.

use std::sync::Arc;

use crate::base_math::{Mat3, Mat3Ext, Quat, Transform, Vec3, Vec4, Vec4Ext};
use crate::phys_body::{
    Body, Motion, inverse_inertia_is_diagonal, world_inverse_inertia_from_mass_properties,
};
use crate::phys_shape::{MassConfig, MassDistribution, MassProperties, Shape};
use crate::phys_types::{BodyId, MotionId};
use crate::phys_world::signals::{
    MassChangeEvent, MassChangeReason, MassConnectionId, MassSignal, MassSummary,
};

use super::World;

impl World {
    /// World-space mass properties of one body for shared-motion aggregation.
    fn body_world_mass_properties(body: &Body) -> Option<MassProperties> {
        if body.mass <= 0.0 || !body.mass.is_finite() {
            return None;
        }
        if let Some(properties) = body.mass_properties {
            return Some(properties.transformed(&body.transform));
        }
        let inverse_world = Self::body_inverse_inertia_world(body);
        let (inertia_tensor, _) = inverse_world.inverse_sdk();
        Some(MassProperties {
            volume: 0.0,
            mass: body.mass,
            // 过渡期边界：`Body::transform` 仍为 legacy（Phase 3 后续步骤迁移）。
            center_of_mass: body.transform.translation,
            inertia_tensor,
            major_axis_space: Quat::IDENTITY,
        })
    }

    /// Recompute a shared dynamic motion's mass, center of mass and full world
    /// inverse inertia from the given members (`rebuildMotionMassProperties`).
    /// Non-diagonal inertia terms are preserved through the parallel-axis theorem.
    pub(super) fn recompute_motion_properties(&mut self, motion_id: MotionId, members: &[BodyId]) {
        let Some(motion) = self.motions.get(motion_id).copied() else {
            return;
        };
        if !motion.motion_type.is_dynamic() {
            return;
        }
        let combined = MassProperties::combine_all(
            members
                .iter()
                .filter_map(|&member| self.bodies.get(member))
                .filter_map(Self::body_world_mass_properties),
        );
        if combined.mass <= 0.0 || !combined.mass.is_finite() {
            return;
        }
        let old_position = motion.position;
        let (inverse_world, _) = combined.inertia_tensor.inverse_sdk();
        if let Some(motion) = self.motions.get_mut(motion_id) {
            motion.mass = combined.mass;
            motion.position = combined.center_of_mass;
            motion.set_inverse_inertia_world(inverse_world);
            motion.linear_velocity += motion
                .angular_velocity
                .cross3(combined.center_of_mass - old_position);
        }
    }

    /// A body's effective world inverse inertia: the full matrix when present,
    /// otherwise the diagonal rebuilt from the scalar view.
    fn body_inverse_inertia_world(body: &Body) -> Mat3 {
        if body.inverse_inertia_world != Mat3::ZERO
            && (!inverse_inertia_is_diagonal(body.inverse_inertia_world, 1e-8)
                || body.inverse_inertia == Vec4::ZERO)
        {
            body.inverse_inertia_world
        } else {
            Mat3::from_diagonal(Vec3::new(
                body.inverse_inertia.x,
                body.inverse_inertia.y,
                body.inverse_inertia.z,
            ))
        }
    }

    /// A motion's effective world inverse inertia: the full matrix when present,
    /// otherwise the diagonal rebuilt from the scalar view.
    pub(super) fn motion_inverse_inertia_world(motion: &Motion) -> Mat3 {
        if motion.inverse_inertia_world != Mat3::ZERO
            && (!inverse_inertia_is_diagonal(motion.inverse_inertia_world, 1e-8)
                || motion.inverse_inertia == Vec4::ZERO)
        {
            motion.inverse_inertia_world
        } else {
            Mat3::from_diagonal(Vec3::new(
                motion.inverse_inertia.x,
                motion.inverse_inertia.y,
                motion.inverse_inertia.z,
            ))
        }
    }

    /// Set a body's local inverse inertia, keeping the stored mass-merge
    /// source in sync with its motion.
    pub fn set_body_inverse_inertia(&mut self, body_id: BodyId, inverse: Vec4) -> bool {
        let old = self.body_mass_summary(body_id);
        let Some(body) = self.bodies.get(body_id) else {
            return false;
        };
        let motion_id = body.motion_id;
        if let Some(motion) = self.motions.get_mut(motion_id) {
            motion.set_inverse_inertia_diagonal(inverse);
        }
        if let Some(body) = self.bodies.get_mut(body_id) {
            body.inverse_inertia = inverse;
            body.inverse_inertia_world =
                Mat3::from_diagonal(Vec3::new(inverse.x, inverse.y, inverse.z));
            body.mass_version = body.mass_version.wrapping_add(1);
        }
        self.emit_mass_change(body_id, MassChangeReason::InverseInertiaSet, old);
        true
    }

    /// Set a body's full world-space inverse inertia matrix, keeping the
    /// legacy diagonal view in sync.
    pub fn set_body_inverse_inertia_world(&mut self, body_id: BodyId, matrix: Mat3) -> bool {
        let old = self.body_mass_summary(body_id);
        let Some(body) = self.bodies.get(body_id) else {
            return false;
        };
        let motion_id = body.motion_id;
        let diagonal = Vec4::from_xyz(
            matrix.element_sdk(0, 0),
            matrix.element_sdk(1, 1),
            matrix.element_sdk(2, 2),
        );
        if let Some(motion) = self.motions.get_mut(motion_id) {
            motion.set_inverse_inertia_world(matrix);
        }
        if let Some(body) = self.bodies.get_mut(body_id) {
            body.inverse_inertia = diagonal;
            body.inverse_inertia_world = matrix;
            body.mass_version = body.mass_version.wrapping_add(1);
        }
        self.emit_mass_change(body_id, MassChangeReason::InverseInertiaSet, old);
        true
    }

    fn body_mass_summary(&self, body_id: BodyId) -> Option<MassSummary> {
        let body = self.bodies.get(body_id)?;
        let mut summary = MassSummary::from_properties(body.mass_properties.as_ref())?;
        summary.inverse_inertia_world = body.inverse_inertia_world;
        Some(summary)
    }

    fn emit_mass_change(
        &self,
        body_id: BodyId,
        reason: MassChangeReason,
        old: Option<MassSummary>,
    ) {
        let event = MassChangeEvent {
            body: body_id,
            reason,
            old,
            new: self.body_mass_summary(body_id),
        };
        self.mass_signal.emit(&event);
    }

    fn rebuild_body_mass_properties_inner(
        &mut self,
        body_id: BodyId,
        reason: MassChangeReason,
    ) -> bool {
        let old = self.body_mass_summary(body_id);
        let (motion_id, transform, derive_from_shape, mass_config, shape, existing_properties) = {
            let Some(body) = self.bodies.get(body_id) else {
                return false;
            };
            (
                body.motion_id,
                body.transform,
                body.derive_mass_from_shape,
                body.mass_config,
                body.shape.clone(),
                body.mass_properties,
            )
        };
        let properties = if derive_from_shape {
            self.mass_cache.compute(&shape, mass_config).ok()
        } else {
            existing_properties
        };

        if let Some(motion) = self.motions.get_mut(motion_id) {
            if motion.motion_type.is_dynamic() {
                let matrix = properties.map(|properties| {
                    world_inverse_inertia_from_mass_properties(&properties, &transform)
                });
                if let Some(matrix) = matrix {
                    motion.mass = properties.map_or(motion.mass, |p| p.mass);
                    motion.set_inverse_inertia_world(matrix);
                }
            }
        }

        if let Some(body) = self.bodies.get_mut(body_id) {
            body.mass_properties = properties;
            if motion_id != MotionId::PRESET_STATIC {
                if let Some(motion) = self.motions.get(motion_id) {
                    body.mass = motion.mass;
                    body.inverse_inertia = motion.inverse_inertia;
                    body.inverse_inertia_world = motion.inverse_inertia_world;
                }
            }
            body.mass_version = body.mass_version.wrapping_add(1);
        }

        if let Some(&group_index) = self.group_of_body.get(&body_id) {
            let members = self.motion_groups[group_index].members.clone();
            self.recompute_motion_properties(motion_id, &members);
        }
        self.emit_mass_change(body_id, reason, old);
        true
    }

    /// Replace a body's shape and rebuild cached mass properties
    /// (`hknpWorld` shape-mutation subset).
    pub fn set_body_shape(&mut self, body_id: BodyId, shape: Arc<dyn Shape>) -> bool {
        let old_shape = {
            let Some(body) = self.bodies.get(body_id) else {
                return false;
            };
            body.shape.clone()
        };
        self.mass_cache.invalidate(&old_shape);
        self.bodies.get_mut(body_id).unwrap().set_shape(shape);
        self.rebuild_body_mass_properties_inner(body_id, MassChangeReason::ShapeReplaced)
    }

    /// Replace a body's mass configuration and rebuild derived mass properties.
    pub fn set_body_mass_config(&mut self, body_id: BodyId, config: MassConfig) -> bool {
        let Some(body) = self.bodies.get_mut(body_id) else {
            return false;
        };
        body.set_mass_config(config);
        self.rebuild_body_mass_properties_inner(body_id, MassChangeReason::MassConfigChanged)
    }

    /// Replace a body's explicit mass. Negative values switch back to
    /// shape-derived mass properties.
    pub fn set_body_mass(&mut self, body_id: BodyId, mass: f32) -> bool {
        if !mass.is_finite() {
            return false;
        }
        let old = self.body_mass_summary(body_id);
        let explicit = mass >= 0.0;
        {
            let Some(body) = self.bodies.get_mut(body_id) else {
                return false;
            };
            let motion_id = body.motion_id;
            body.mass = mass;
            body.derive_mass_from_shape = !explicit;
            body.mass_version = body.mass_version.wrapping_add(1);
            if explicit {
                body.mass_properties = body
                    .mass_properties
                    .and_then(|properties| properties.with_mass(mass).ok());
                if let Some(motion) = self.motions.get_mut(motion_id) {
                    motion.mass = mass;
                    if mass == 0.0 {
                        motion.set_inverse_inertia_diagonal(Vec4::ZERO);
                    }
                }
                if let Some(motion) = self.motions.get(motion_id) {
                    body.inverse_inertia = motion.inverse_inertia;
                    body.inverse_inertia_world = motion.inverse_inertia_world;
                }
            }
        };
        if explicit {
            self.emit_mass_change(body_id, MassChangeReason::MassConfigChanged, old);
        } else {
            self.rebuild_body_mass_properties_inner(body_id, MassChangeReason::MassConfigChanged);
        }
        true
    }

    /// Rebuild one body's mass properties from its current shape/config.
    pub fn rebuild_body_mass_properties(&mut self, body_id: BodyId) -> bool {
        self.rebuild_body_mass_properties_inner(body_id, MassChangeReason::MotionRebuilt)
    }

    /// Cached mass properties of one body, when available.
    pub fn body_mass_properties(&self, body_id: BodyId) -> Option<MassProperties> {
        self.bodies.get(body_id)?.mass_properties
    }

    /// Mass distribution of one body (`hknpMassDistribution` diagnostic API).
    pub fn body_mass_distribution(&self, body_id: BodyId) -> Option<MassDistribution> {
        let body = self.bodies.get(body_id)?;
        if let Some(properties) = body.mass_properties.as_ref() {
            return MassDistribution::from_mass_properties(properties).ok();
        }
        MassDistribution::from_shape(&body.shape, body.mass_config).ok()
    }

    /// Build a unit-mass distribution from transformed shapes (`setFromShapes`).
    pub fn mass_distribution_from_shapes(
        &self,
        shapes: &[(Transform, Arc<dyn Shape>)],
        config: MassConfig,
    ) -> Result<MassDistribution, crate::phys_shape::MassError> {
        MassDistribution::from_shapes(shapes, config)
    }

    /// Apply a mass distribution to a body (`hknpBodyManager` distribution path).
    ///
    /// A negative `configured_mass` derives the mass from the body's current
    /// shape-derived properties, matching the SDK's `m_mass < 0` rule. The
    /// resulting inertia is scaled by `mass / 1.0` and pushed into the motion
    /// for dynamic bodies.
    pub fn set_body_mass_distribution(
        &mut self,
        body_id: BodyId,
        distribution: MassDistribution,
        configured_mass: f32,
    ) -> bool {
        let fallback = self.bodies.get(body_id).and_then(|body| {
            body.mass_properties
                .or_else(|| body.shape.mass_properties(body.mass_config).ok())
        });
        let Ok(properties) = distribution.apply_with_mass(configured_mass, fallback) else {
            return false;
        };
        let old = self.body_mass_summary(body_id);
        let motion_id = {
            let Some(body) = self.bodies.get(body_id) else {
                return false;
            };
            body.motion_id
        };
        let dynamic = self
            .motions
            .get(motion_id)
            .is_some_and(|motion| motion.motion_type.is_dynamic());
        if dynamic {
            let matrix = world_inverse_inertia_from_mass_properties(
                &properties,
                &self.bodies.get(body_id).unwrap().transform,
            );
            if let Some(motion) = self.motions.get_mut(motion_id) {
                motion.mass = properties.mass;
                motion.set_inverse_inertia_world(matrix);
            }
        }
        if let Some(body) = self.bodies.get_mut(body_id) {
            body.mass_properties = Some(properties);
            body.mass = properties.mass;
            body.derive_mass_from_shape = false;
            if let Some(motion) = self.motions.get(motion_id) {
                body.inverse_inertia = motion.inverse_inertia;
                body.inverse_inertia_world = motion.inverse_inertia_world;
            }
            body.mass_version = body.mass_version.wrapping_add(1);
        }
        self.emit_mass_change(body_id, MassChangeReason::MassConfigChanged, old);
        true
    }

    /// Subscribe to post-rebuild mass-property change notifications.
    pub fn subscribe_mass_changes<F>(&self, listener: F) -> MassConnectionId
    where
        F: Fn(&MassChangeEvent) + Send + Sync + 'static,
    {
        self.mass_signal.subscribe(listener)
    }

    /// Remove a mass-change subscription.
    pub fn unsubscribe_mass_change(&self, id: MassConnectionId) -> bool {
        self.mass_signal.unsubscribe(id)
    }

    /// Read-only view of the world's mass-change signal.
    pub fn mass_signal(&self) -> &MassSignal {
        &self.mass_signal
    }
}
