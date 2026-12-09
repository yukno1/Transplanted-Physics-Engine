//! Body lifecycle, shared motions and state mutation.

use std::collections::HashSet;

use crate::base_math::{DVec4, Mat3, PreciseTransform, Quat, QuatExt, Transform, Vec4, Vec4Ext};
use crate::phys_body::{Body, BodyCinfo, Motion, world_inverse_inertia_from_mass_properties};
use crate::phys_types::{BodyId, CollisionFlags, MotionId, MotionPropertiesId, MotionType};

use super::{MotionGroup, MotionMassUpdateMode, World};

impl World {
    pub fn create_body(&mut self, cinfo: &BodyCinfo) -> BodyId {
        let shape_properties = if cinfo.mass < 0.0 {
            self.mass_cache
                .compute(&cinfo.shape, cinfo.mass_config)
                .ok()
        } else {
            None
        };
        let resolved_mass = shape_properties
            .map(|properties| properties.mass)
            .unwrap_or(cinfo.mass);
        let transform = cinfo.transform();

        let (motion_id, motion_flags) = match cinfo.motion_type {
            MotionType::Static => (MotionId::PRESET_STATIC, CollisionFlags::IS_STATIC),
            MotionType::Keyframed => {
                let motion = Motion::new(
                    MotionType::Keyframed,
                    cinfo.position,
                    cinfo.orientation,
                    cinfo.linear_velocity,
                    cinfo.angular_velocity,
                    resolved_mass,
                );
                (self.motions.allocate(motion), CollisionFlags::IS_KEYFRAMED)
            }
            MotionType::Dynamic => {
                let motion = Motion::new(
                    MotionType::Dynamic,
                    cinfo.position,
                    cinfo.orientation,
                    cinfo.linear_velocity,
                    cinfo.angular_velocity,
                    resolved_mass,
                );
                (
                    self.motions.allocate(motion),
                    CollisionFlags::IS_DYNAMIC | CollisionFlags::IS_ACTIVE,
                )
            }
        };

        // The SDK finalizes a motion with `syncSpeedLimits` when a body is
        // added. Do the same only when the opt-in is on, so default worlds keep
        // their unlimited (`HK_REAL_HIGH`) velocities bit-for-bit.
        if self.cinfo.enable_motion_speed_limit && motion_id != MotionId::PRESET_STATIC {
            let id = if self.motion_properties.contains(cinfo.motion_properties_id) {
                cinfo.motion_properties_id
            } else {
                MotionPropertiesId::PRESET_DYNAMIC
            };
            self.apply_motion_properties_to_motion(motion_id, id);
        }

        if let Some(properties) = shape_properties {
            if motion_id != MotionId::PRESET_STATIC && cinfo.motion_type.is_dynamic() {
                let inertia_world =
                    world_inverse_inertia_from_mass_properties(&properties, &transform);
                if let Some(motion) = self.motions.get_mut(motion_id) {
                    motion.set_inverse_inertia_world(inertia_world);
                }
            }
        }

        let mut body = Body::new(cinfo.shape.clone(), transform, motion_id);
        if let Some(motion) = self.motions.get(motion_id) {
            body.mass = motion.mass;
            body.inverse_inertia = motion.inverse_inertia;
            body.inverse_inertia_world = motion.inverse_inertia_world;
        }
        body.mass_properties = shape_properties;
        body.mass_config = cinfo.mass_config;
        body.derive_mass_from_shape = cinfo.mass < 0.0;
        body.flags = cinfo.flags | motion_flags;
        body.material_id = cinfo.material_id;
        body.quality_id = cinfo.quality_id;
        body.collision_filter_info = cinfo.collision_filter_info;
        body.user_data = cinfo.user_data;
        body.max_depenetration_speed = cinfo.max_depenetration_speed;
        body.collision_look_ahead_distance = cinfo.collision_look_ahead_distance;
        body.name = cinfo.name.clone();
        body.refresh_aabb();
        self.bodies.allocate(body)
    }

    /// Create a body that shares an existing body's motion
    /// (`hknpWorld::allocateAttachedBody` subset).
    ///
    /// The target must be non-static. The created body gets the target's
    /// motion type and motion slot; the temporarily allocated motion is
    /// released. Cinfo mass/velocity settings are therefore ignored, matching
    /// the SDK's attached-body rule.
    pub fn create_attached_body(&mut self, target: BodyId, cinfo: &BodyCinfo) -> Option<BodyId> {
        let target_motion = self.bodies.get(target)?.motion_id;
        if target_motion == MotionId::PRESET_STATIC || self.motions.get(target_motion).is_none() {
            return None;
        }
        let motion_type = self.motions.get(target_motion)?.motion_type;
        let mut cinfo = cinfo.clone();
        cinfo.motion_type = motion_type;
        let body = self.create_body(&cinfo);
        let created_motion = self.bodies.get(body)?.motion_id;
        if created_motion != MotionId::PRESET_STATIC {
            self.motions.destroy(created_motion);
        }
        self.bodies.get_mut(body)?.motion_id = target_motion;
        let index = self.ensure_motion_group(target)?;
        self.motion_groups[index].members.push(body);
        self.group_of_body.insert(body, index);
        Some(body)
    }

    /// Attach existing bodies to `target`'s shared motion (`attachBodies`
    /// subset). Bodies already using the target's motion are skipped.
    ///
    /// Mass properties are retained by default (`KEEP_MASS_PROPERTIES`);
    /// [`Self::attach_bodies_with_mode`] can rebuild them from all members.
    pub fn attach_bodies(&mut self, target: BodyId, bodies: &[BodyId]) -> bool {
        self.attach_bodies_with_mode(target, bodies, MotionMassUpdateMode::Keep)
    }

    /// [`Self::attach_bodies`] with an explicit mass-property update mode.
    pub fn attach_bodies_with_mode(
        &mut self,
        target: BodyId,
        bodies: &[BodyId],
        mode: MotionMassUpdateMode,
    ) -> bool {
        let Some(target_motion) = self.bodies.get(target).map(|body| body.motion_id) else {
            return false;
        };
        if target_motion == MotionId::PRESET_STATIC || self.motions.get(target_motion).is_none() {
            return false;
        }
        for &body in bodies {
            let Some(entry) = self.bodies.get(body) else {
                return false;
            };
            if entry.motion_id == MotionId::PRESET_STATIC {
                return false;
            }
        }
        let Some(group_index) = self.ensure_motion_group(target) else {
            return false;
        };
        for &body in bodies {
            let Some(entry) = self.bodies.get(body) else {
                continue;
            };
            if entry.motion_id == target_motion {
                continue;
            }
            self.detach_motion_membership(body);
            let Some(motion_type) = self
                .motions
                .get(target_motion)
                .map(|motion| motion.motion_type)
            else {
                continue;
            };
            if let Some(body) = self.bodies.get_mut(body) {
                body.motion_id = target_motion;
                body.flags
                    .set(CollisionFlags::IS_DYNAMIC, motion_type.is_dynamic());
                body.flags
                    .set(CollisionFlags::IS_KEYFRAMED, !motion_type.is_dynamic());
                body.flags
                    .set(CollisionFlags::IS_ACTIVE, motion_type.is_dynamic());
            }
            self.sleep_states.remove(&body);
            self.motion_groups[group_index].members.push(body);
            self.group_of_body.insert(body, group_index);
        }
        if mode != MotionMassUpdateMode::Keep {
            let members = self.motion_groups[group_index].members.clone();
            self.recompute_motion_properties(target_motion, &members);
        }
        true
    }

    /// Detach bodies from their shared motion, allocating a fresh motion for
    /// each (`detachBodies` subset). The new motion keeps the group's motion
    /// type, mass and inverse inertia, and translates the linear velocity to
    /// the body's center (`v + ω × r`).
    pub fn detach_bodies(&mut self, bodies: &[BodyId]) -> bool {
        self.detach_bodies_with_mode(bodies, MotionMassUpdateMode::Keep)
    }

    /// [`Self::detach_bodies`] with an explicit mass-property update mode.
    pub fn detach_bodies_with_mode(
        &mut self,
        bodies: &[BodyId],
        mode: MotionMassUpdateMode,
    ) -> bool {
        let mut affected: Vec<(MotionId, Vec<BodyId>)> = Vec::new();
        for &body in bodies {
            let Some(group_index) = self.group_of_body.get(&body).copied() else {
                continue;
            };
            let group = &self.motion_groups[group_index];
            if !affected.iter().any(|(id, _)| *id == group.motion_id) {
                let remaining: Vec<_> = group
                    .members
                    .iter()
                    .copied()
                    .filter(|member| !bodies.contains(member))
                    .collect();
                affected.push((group.motion_id, remaining));
            }
        }
        for &body in bodies {
            let Some(group_index) = self.group_of_body.get(&body).copied() else {
                continue;
            };
            let motion_id = self.motion_groups[group_index].motion_id;
            let Some(motion) = self.motions.get(motion_id).copied() else {
                continue;
            };
            let Some(body_properties) = self.bodies.get(body).map(|entry| {
                (
                    entry.transform,
                    entry.mass,
                    entry.inverse_inertia,
                    entry.inverse_inertia_world,
                )
            }) else {
                continue;
            };
            let transform = body_properties.0;
            let new_position = transform.translation;
            let mut detached = Motion::new(
                motion.motion_type,
                new_position,
                Quat::from_matrix_sdk(transform.rotation),
                motion.linear_velocity
                    + motion
                        .angular_velocity
                        .cross3(new_position - motion.position),
                motion.angular_velocity,
                if body_properties.1 > 0.0 {
                    body_properties.1
                } else {
                    motion.mass
                },
            );
            if body_properties.3 != Mat3::ZERO {
                detached.set_inverse_inertia_world(body_properties.3);
            } else {
                detached.set_inverse_inertia_diagonal(body_properties.2);
            }
            let new_id = self.motions.allocate(detached);
            self.detach_motion_membership(body);
            if let Some(entry) = self.bodies.get_mut(body) {
                entry.motion_id = new_id;
            }
        }
        if mode != MotionMassUpdateMode::Keep {
            for (motion_id, members) in affected {
                self.recompute_motion_properties(motion_id, &members);
            }
        }
        true
    }

    /// Bodies sharing `motion_id`, in attachment order. Empty for standalone
    /// bodies (including the shared static motion).
    pub fn bodies_sharing_motion(&self, motion_id: MotionId) -> &[BodyId] {
        self.motion_groups
            .iter()
            .find(|group| group.motion_id == motion_id)
            .map(|group| group.members.as_slice())
            .unwrap_or_default()
    }

    /// The motion slot of a body.
    pub fn body_motion_id(&self, body_id: BodyId) -> Option<MotionId> {
        self.bodies.get(body_id).map(|body| body.motion_id)
    }

    /// Start (or reuse) the shared-motion group anchored at `target`.
    fn ensure_motion_group(&mut self, target: BodyId) -> Option<usize> {
        if let Some(index) = self.group_of_body.get(&target).copied() {
            return Some(index);
        }
        let motion_id = self.bodies.get(target)?.motion_id;
        if motion_id == MotionId::PRESET_STATIC || self.motions.get(motion_id).is_none() {
            return None;
        }
        let index = self.motion_groups.len();
        self.motion_groups.push(MotionGroup {
            motion_id,
            members: vec![target],
        });
        self.group_of_body.insert(target, index);
        Some(index)
    }

    /// Remove a body from its motion group. Groups collapse at one member:
    /// the remaining body keeps the motion slot, so no slot is freed here.
    fn detach_motion_membership(&mut self, body: BodyId) -> Option<MotionId> {
        let index = self.group_of_body.remove(&body)?;
        let group = &mut self.motion_groups[index];
        group.members.retain(|&member| member != body);
        if group.members.len() < 2 {
            group.members.clear();
        }
        Some(group.motion_id)
    }

    pub fn destroy_body(&mut self, body_id: BodyId) -> bool {
        let Some(body) = self.bodies.get(body_id) else {
            return false;
        };
        let motion_id = body.motion_id;
        if self.group_of_body.contains_key(&body_id) {
            // Shared motion: remaining members keep the slot; the group
            // collapses when only one member is left.
            self.detach_motion_membership(body_id);
        } else if motion_id != MotionId::PRESET_STATIC {
            self.motions.destroy(motion_id);
        }
        let destroyed = self.bodies.destroy(body_id);
        if destroyed {
            self.remove_joints_of(body_id);
            self.sleep_states.remove(&body_id);
            self.trigger_bodies.remove(&body_id);
            self.active_trigger_pairs
                .retain(|&(a, b, _, _)| a != body_id && b != body_id);
        }
        destroyed
    }

    /// Whether a dynamic body is currently asleep (deactivation subset).
    ///
    /// Static and keyframed bodies are never asleep. Bodies are awake unless
    /// [`crate::phys_world::WorldCinfo::enable_sleeping`] put their island to sleep.
    pub fn body_is_sleeping(&self, body_id: BodyId) -> Option<bool> {
        let body = self.bodies.get(body_id)?;
        Some(body.is_dynamic() && self.is_sleeping(body_id))
    }

    /// Wake a body and every body transitively connected to it through live
    /// joint constraints (contacts propagate the wake one step later).
    ///
    /// Returns `false` when the body does not exist or is not dynamic.
    pub fn wake_body(&mut self, body_id: BodyId) -> bool {
        let Some(body) = self.bodies.get(body_id) else {
            return false;
        };
        if !body.is_dynamic() {
            return false;
        }

        // Breadth-first traversal of the joint graph, in slot order.
        let mut queue = vec![body_id];
        let mut visited = HashSet::new();
        while let Some(current) = queue.pop() {
            if !visited.insert(current) {
                continue;
            }
            if let Some(state) = self.sleep_states.get_mut(&current) {
                state.sleeping = false;
                state.timer = 0.0;
            }
            for (_, joint) in self.constraints_of_body(current) {
                let (body_a, body_b) = joint.bodies();
                for neighbour in [body_a, body_b] {
                    if neighbour != current
                        && !visited.contains(&neighbour)
                        && self
                            .bodies
                            .get(neighbour)
                            .map(|body| body.is_dynamic())
                            .unwrap_or(false)
                    {
                        queue.push(neighbour);
                    }
                }
            }
        }
        true
    }

    /// Internal sleeping check (bodies absent from the map are awake).
    pub(super) fn is_sleeping(&self, body_id: BodyId) -> bool {
        self.cinfo.enable_sleeping
            && self
                .sleep_states
                .get(&body_id)
                .map(|state| state.sleeping)
                .unwrap_or(false)
    }

    /// Clear a dynamic body's sleep state after user-driven state changes.
    fn wake_if_dynamic(&mut self, body_id: BodyId) {
        if self
            .bodies
            .get(body_id)
            .map(|body| body.is_dynamic())
            .unwrap_or(false)
        {
            if let Some(state) = self.sleep_states.get_mut(&body_id) {
                state.sleeping = false;
                state.timer = 0.0;
            }
        }
    }

    pub fn set_body_transform(&mut self, body_id: BodyId, transform: Transform) -> bool {
        let Some(body) = self.bodies.get(body_id) else {
            return false;
        };
        let motion_id = body.motion_id;
        if body.is_static() {
            return self
                .bodies
                .get_mut(body_id)
                .map(|body| body.set_transform(transform))
                .is_some();
        }
        if let Some(index) = self.group_of_body.get(&body_id).copied() {
            let members = self.motion_groups[index].members.clone();
            if members.len() >= 2 {
                if let Some(motion) = self.motions.get_mut(motion_id) {
                    motion.set_transform(transform);
                }
                for member in &members {
                    if let Some(entry) = self.bodies.get_mut(*member) {
                        entry.set_transform(transform);
                    }
                }
                for member in members {
                    self.wake_if_dynamic(member);
                }
                return true;
            }
        }
        if let Some(motion) = self.motions.get_mut(motion_id) {
            motion.set_transform(transform);
        }
        self.wake_if_dynamic(body_id);
        self.bodies
            .get_mut(body_id)
            .map(|body| body.set_transform(transform))
            .is_some()
    }

    /// Set a body's world position, preserving its orientation.
    pub fn set_body_position(&mut self, body_id: BodyId, position: Vec4) -> bool {
        let Some(body) = self.bodies.get(body_id) else {
            return false;
        };
        let rotation = body.transform.rotation_quaternion();
        self.set_body_transform(body_id, Transform::from_quat(rotation, position))
    }

    /// Current f64 world origin (`hkWorldShiftUtil` origin subset).
    #[inline]
    pub fn world_origin(&self) -> DVec4 {
        self.world_origin
    }

    /// Precise world transform of a body (origin + small f32 local transform).
    pub fn body_precise_transform(&self, body_id: BodyId) -> Option<PreciseTransform> {
        let body = self.bodies.get(body_id)?;
        let local = DVec4::new(
            body.transform.translation.x as f64,
            body.transform.translation.y as f64,
            body.transform.translation.z as f64,
            1.0,
        );
        Some(PreciseTransform::from_translation_d(
            body.transform.rotation,
            self.world_origin + local,
        ))
    }

    /// Set a body's precise world position, converting to a small local f32
    /// offset relative to [`Self::world_origin`].
    pub fn set_body_precise_position(&mut self, body_id: BodyId, position: DVec4) -> bool {
        if !position.x.is_finite() || !position.y.is_finite() || !position.z.is_finite() {
            return false;
        }
        let Some(body) = self.bodies.get(body_id) else {
            return false;
        };
        let rotation = body.transform.rotation_quaternion();
        let local = Vec4::from_xyz(
            (position.x - self.world_origin.x) as f32,
            (position.y - self.world_origin.y) as f32,
            (position.z - self.world_origin.z) as f32,
        );
        self.set_body_transform(body_id, Transform::from_quat(rotation, local))
    }

    /// Move the world origin by `offset`, keeping body/motion transforms small.
    ///
    /// The offset is applied to the f64 origin and subtracted from every f32
    /// body/motion translation. Offsets exactly representable in f32 preserve
    /// precise world positions; sub-f32 remainders stay in `world_origin`.
    pub fn shift_origin(&mut self, offset: DVec4) -> bool {
        if !offset.x.is_finite() || !offset.y.is_finite() || !offset.z.is_finite() {
            return false;
        }
        let shift = Vec4::from_xyz(-(offset.x as f32), -(offset.y as f32), -(offset.z as f32));
        self.world_origin += offset;
        let motion_ids: Vec<_> = self.motions.iter().map(|(id, _)| id).collect();
        for id in motion_ids {
            if let Some(motion) = self.motions.get_mut(id) {
                motion.position += shift;
            }
        }
        for body in self.bodies.iter_mut() {
            body.transform.translation += shift;
            body.refresh_aabb();
        }
        true
    }

    /// Set a body's linear velocity (dynamic/keyframed motions only).
    pub fn set_body_linear_velocity(&mut self, body_id: BodyId, velocity: Vec4) -> bool {
        let Some(body) = self.bodies.get(body_id) else {
            return false;
        };
        if body.is_static() {
            return false;
        }
        let Some(motion_id) = self.motion_of_body(body_id) else {
            return false;
        };
        self.wake_if_dynamic(body_id);
        let limits = self.cinfo.enable_motion_speed_limit;
        self.motions
            .get_mut(motion_id)
            .map(|motion| motion.set_linear_velocity_limited(velocity, limits))
            .unwrap_or(false)
    }

    /// Set a body's angular velocity (dynamic/keyframed motions only, world space).
    pub fn set_body_angular_velocity(&mut self, body_id: BodyId, velocity: Vec4) -> bool {
        let Some(body) = self.bodies.get(body_id) else {
            return false;
        };
        if body.is_static() {
            return false;
        }
        let Some(motion_id) = self.motion_of_body(body_id) else {
            return false;
        };
        self.wake_if_dynamic(body_id);
        let limits = self.cinfo.enable_motion_speed_limit;
        self.motions
            .get_mut(motion_id)
            .map(|motion| motion.set_angular_velocity_limited(velocity, limits))
            .unwrap_or(false)
    }

    /// Switch a non-static body between `Dynamic` and `Keyframed` motion.
    ///
    /// Mirrors the `setBodyMotionType` calls made by
    /// `hknpRagdollStateManager::makeDynamic` / `makeKeyframed`. No motion slot
    /// is reallocated: static transitions and unknown ids return `false`.
    pub fn set_body_motion_type(&mut self, body_id: BodyId, motion_type: MotionType) -> bool {
        let Some(body) = self.bodies.get(body_id) else {
            return false;
        };
        if body.is_static() || motion_type.is_static() {
            return false;
        }
        let motion_id = body.motion_id;
        if motion_id == MotionId::PRESET_STATIC || self.motions.get(motion_id).is_none() {
            return false;
        }
        if let Some(index) = self.group_of_body.get(&body_id).copied() {
            let members = self.motion_groups[index].members.clone();
            if members.len() >= 2 {
                // One motion is shared, so the type change applies to the
                // whole group rather than mutating one body's flags.
                if let Some(motion) = self.motions.get_mut(motion_id) {
                    if motion.motion_type == motion_type {
                        return true;
                    }
                    motion.motion_type = motion_type;
                }
                for member in members {
                    if let Some(body) = self.bodies.get_mut(member) {
                        body.flags
                            .set(CollisionFlags::IS_DYNAMIC, motion_type.is_dynamic());
                        body.flags
                            .set(CollisionFlags::IS_KEYFRAMED, !motion_type.is_dynamic());
                        body.flags
                            .set(CollisionFlags::IS_ACTIVE, motion_type.is_dynamic());
                    }
                    self.sleep_states.remove(&member);
                    if motion_type.is_dynamic() {
                        self.wake_if_dynamic(member);
                    }
                }
                return true;
            }
        }
        if let Some(motion) = self.motions.get_mut(motion_id) {
            if motion.motion_type == motion_type {
                return true;
            }
            motion.motion_type = motion_type;
        }
        if let Some(body) = self.bodies.get_mut(body_id) {
            body.flags
                .set(CollisionFlags::IS_DYNAMIC, motion_type.is_dynamic());
            body.flags
                .set(CollisionFlags::IS_KEYFRAMED, !motion_type.is_dynamic());
            body.flags
                .set(CollisionFlags::IS_ACTIVE, motion_type.is_dynamic());
        }
        // A keyframed body has no sleep state; dropping it prevents a stale
        // sleeping flag when the body is later made dynamic again.
        self.sleep_states.remove(&body_id);
        if motion_type.is_dynamic() {
            self.wake_if_dynamic(body_id);
        }
        true
    }

    /// A body's linear velocity.
    pub fn body_linear_velocity(&self, body_id: BodyId) -> Option<Vec4> {
        let body = self.bodies.get(body_id)?;
        self.motions
            .get(body.motion_id)
            .map(|motion| motion.linear_velocity)
    }

    /// A body's angular velocity.
    pub fn body_angular_velocity(&self, body_id: BodyId) -> Option<Vec4> {
        let body = self.bodies.get(body_id)?;
        self.motions
            .get(body.motion_id)
            .map(|motion| motion.angular_velocity)
    }

    /// A body's world position.
    pub fn body_position(&self, body_id: BodyId) -> Option<Vec4> {
        self.bodies
            .get(body_id)
            .map(|body| body.transform.translation)
    }

    /// A body's cached world AABB.
    pub fn body_aabb(&self, body_id: BodyId) -> Option<crate::base_math::Aabb> {
        self.bodies.get(body_id).map(|body| body.aabb)
    }
}
