//! Joint creation, mutation, lookup and solver-joint transformation.

use std::collections::HashMap;

use crate::base_math::{Quat, QuatExt, Vec4, Vec4Ext};
use glam::Vec3;

use crate::phys_solver::{
    BallAndSocketJoint, FixedJoint, HingeJoint, HingeLimits, HingeMotor, JointConstraint,
    JointImpulse, PointToPlaneJoint, PrismaticJoint, PrismaticMotor, RagdollJoint, SixDofJoint,
    SpringJoint, WheelDrive, WheelJoint, WheelSuspension,
};
use crate::phys_types::{BodyId, ConstraintId};
use crate::phys_world::constraint::{
    BallAndSocketCinfo, FixedCinfo, HingeCinfo, HingeLimitsCinfo, HingeMotorCinfo, JointSlot,
    LimitedHingeCinfo, PointToPlaneCinfo, PrismaticCinfo, PrismaticMotorCinfo, RagdollCinfo,
    SixDofAxisMode, SixDofCinfo, SixDofLimitsCinfo, SpringCinfo, WheelCinfo, WheelDriveCinfo,
    WheelSuspensionCinfo, WorldJoint, six_dof_constraint_frame_axes,
};

use super::{World, rotate_glam, transform_point_glam};

impl World {
    /// Add a ball-and-socket joint (`addConstraint`).
    ///
    /// Returns [`ConstraintId::INVALID`] when either body does not exist.
    pub fn create_ball_socket_constraint(&mut self, info: &BallAndSocketCinfo) -> ConstraintId {
        self.push_joint(WorldJoint::BallAndSocket(*info))
    }

    /// Add a hinge joint (`addConstraint`).
    ///
    /// Returns [`ConstraintId::INVALID`] when either body does not exist.
    pub fn create_hinge_constraint(&mut self, info: &HingeCinfo) -> ConstraintId {
        self.push_joint(WorldJoint::Hinge(*info))
    }

    /// Add a limited-hinge joint (`hknpLimitedHingeConstraintData` subset).
    ///
    /// Shares the hinge geometry and angular limits; the joint is solved with
    /// the hinge rows and has no motor.
    pub fn create_limited_hinge_constraint(&mut self, info: &LimitedHingeCinfo) -> ConstraintId {
        self.push_joint(WorldJoint::LimitedHinge(*info))
    }

    /// Add a fixed joint (`addConstraint`).
    ///
    /// Returns [`ConstraintId::INVALID`] when either body does not exist.
    pub fn create_fixed_constraint(&mut self, info: &FixedCinfo) -> ConstraintId {
        self.push_joint(WorldJoint::Fixed(*info))
    }

    /// Add a ragdoll joint (`addConstraint`).
    ///
    /// Returns [`ConstraintId::INVALID`] when either body does not exist.
    pub fn create_ragdoll_constraint(&mut self, info: &RagdollCinfo) -> ConstraintId {
        self.push_joint(WorldJoint::Ragdoll(*info))
    }

    /// Add a 6DOF joint (`hknp6DofConstraintData` limits subset).
    pub fn create_6dof_constraint(&mut self, info: &SixDofCinfo) -> ConstraintId {
        self.push_joint(WorldJoint::SixDof(*info))
    }

    /// Add a prismatic joint (`addConstraint`).
    ///
    /// Returns [`ConstraintId::INVALID`] when either body does not exist.
    pub fn create_prismatic_constraint(&mut self, info: &PrismaticCinfo) -> ConstraintId {
        self.push_joint(WorldJoint::Prismatic(*info))
    }

    /// Add a stiff-spring joint (`addConstraint`).
    ///
    /// Returns [`ConstraintId::INVALID`] when either body does not exist.
    pub fn create_spring_constraint(&mut self, info: &SpringCinfo) -> ConstraintId {
        self.push_joint(WorldJoint::Spring(*info))
    }

    /// Add a point-to-plane joint (`addConstraint`).
    ///
    /// Returns [`ConstraintId::INVALID`] when either body does not exist.
    pub fn create_point_to_plane_constraint(&mut self, info: &PointToPlaneCinfo) -> ConstraintId {
        self.push_joint(WorldJoint::PointToPlane(*info))
    }

    /// Add a wheel joint (`addConstraint`).
    ///
    /// Returns [`ConstraintId::INVALID`] when either body does not exist.
    pub fn create_wheel_constraint(&mut self, info: &WheelCinfo) -> ConstraintId {
        self.push_joint(WorldJoint::Wheel(*info))
    }

    /// Set the steering angle of a wheel joint (radians; rotates the
    /// chassis-side axle about the steering axis).
    ///
    /// Fails for IDs that do not resolve to a live wheel joint.
    pub fn set_steering_angle(&mut self, id: ConstraintId, angle: f32) -> bool {
        match self.joint_slot_mut(id) {
            Some(slot) => match &mut slot.joint {
                WorldJoint::Wheel(info) => {
                    info.steering_angle = angle;
                    true
                }
                _ => false,
            },
            None => false,
        }
    }

    /// Set or clear the suspension spring-damper of a wheel joint.
    ///
    /// Fails for IDs that do not resolve to a live wheel joint.
    pub fn set_wheel_suspension(
        &mut self,
        id: ConstraintId,
        suspension: Option<WheelSuspensionCinfo>,
    ) -> bool {
        match self.joint_slot_mut(id) {
            Some(slot) => match &mut slot.joint {
                WorldJoint::Wheel(info) => {
                    info.suspension = suspension;
                    true
                }
                _ => false,
            },
            None => false,
        }
    }

    /// Set or clear the drive motor of a wheel joint (`None` is frictionless).
    ///
    /// Fails for IDs that do not resolve to a live wheel joint.
    pub fn set_wheel_drive(&mut self, id: ConstraintId, drive: Option<WheelDriveCinfo>) -> bool {
        match self.joint_slot_mut(id) {
            Some(slot) => match &mut slot.joint {
                WorldJoint::Wheel(info) => {
                    info.drive = drive;
                    true
                }
                _ => false,
            },
            None => false,
        }
    }

    /// Resolve the joint slot of a live constraint.
    fn live_joint_slot(&self, id: ConstraintId) -> Option<&JointSlot> {
        if !id.is_valid() || !id.is_constraint_index() {
            return None;
        }
        let slot = id.as_constraint_index().value() as usize;
        self.joints.get(slot)?.as_ref()
    }

    /// Destroy a joint constraint (`removeConstraint`).
    ///
    /// Slots are never reused, so the ID cannot alias a later constraint.
    pub fn destroy_constraint(&mut self, id: ConstraintId) -> bool {
        if !id.is_valid() || !id.is_constraint_index() {
            return false;
        }
        let slot = id.as_constraint_index().value() as usize;
        if slot >= self.joints.len() || self.joints[slot].is_none() {
            return false;
        }
        self.joints[slot] = None;
        self.joint_count -= 1;
        true
    }

    /// Resolve a joint constraint (`getConstraint`).
    pub fn constraint(&self, id: ConstraintId) -> Option<&WorldJoint> {
        if !id.is_valid() || !id.is_constraint_index() {
            return None;
        }
        let slot = id.as_constraint_index().value() as usize;
        self.joints.get(slot)?.as_ref().map(|slot| &slot.joint)
    }

    /// Number of live joint constraints.
    pub fn constraint_count(&self) -> usize {
        self.joint_count
    }

    /// Enable or disable a joint constraint; disabled joints are skipped by
    /// the solver but keep their ID. Disabling also clears the joint's cached
    /// warm-start impulses.
    pub fn set_constraint_enabled(&mut self, id: ConstraintId, enabled: bool) -> bool {
        if !id.is_valid() || !id.is_constraint_index() {
            return false;
        }
        let slot = id.as_constraint_index().value() as usize;
        match self.joints.get_mut(slot) {
            Some(Some(entry)) => {
                entry.enabled = enabled;
                if !enabled {
                    entry.impulses = JointImpulse::default();
                }
                true
            }
            _ => false,
        }
    }

    /// Enable or disable contact generation between the joint's two bodies
    /// (`hknpConstraint::DISABLE_COLLISIONS`).
    ///
    /// When disabled, the broad-phase pair is skipped for this constraint's
    /// body pair during [`World::collect_contacts`] and stepping. Returns
    /// `false` for IDs that do not resolve to a live joint.
    pub fn set_constraint_collisions_enabled(&mut self, id: ConstraintId, enabled: bool) -> bool {
        match self.joint_slot_mut(id) {
            Some(slot) => {
                slot.collisions_enabled = enabled;
                true
            }
            None => false,
        }
    }

    /// Whether a live constraint currently allows collisions between its two
    /// bodies (default `true`).
    pub fn constraint_collisions_enabled(&self, id: ConstraintId) -> Option<bool> {
        self.live_joint_slot(id).map(|slot| slot.collisions_enabled)
    }

    /// Iterate the live constraints attached to `body_id`, in slot order
    /// (`hknpBodyToConstraintsMap` subset).
    pub fn constraints_of_body(
        &self,
        body_id: BodyId,
    ) -> impl Iterator<Item = (ConstraintId, &WorldJoint)> + '_ {
        self.joints
            .iter()
            .enumerate()
            .filter_map(move |(slot, entry)| {
                let entry = entry.as_ref()?;
                let (body_a, body_b) = entry.joint.bodies();
                if body_a == body_id || body_b == body_id {
                    Some((
                        crate::phys_world::constraint::constraint_id(slot),
                        &entry.joint,
                    ))
                } else {
                    None
                }
            })
    }

    /// Iterate every live joint constraint in slot order (`getConstraints`).
    pub fn constraints(&self) -> impl Iterator<Item = (ConstraintId, &WorldJoint)> + '_ {
        self.joints.iter().enumerate().filter_map(|(slot, entry)| {
            let entry = entry.as_ref()?;
            Some((
                crate::phys_world::constraint::constraint_id(slot),
                &entry.joint,
            ))
        })
    }

    /// Set or clear the cone/twist limits of a ragdoll joint.
    ///
    /// Fails for IDs that do not resolve to a live ragdoll joint.
    pub fn set_ragdoll_limits(
        &mut self,
        id: ConstraintId,
        cone_angle: f32,
        twist_min: f32,
        twist_max: f32,
    ) -> bool {
        match self.joint_slot_mut(id) {
            Some(slot) => match &mut slot.joint {
                WorldJoint::Ragdoll(info) => {
                    info.cone_angle = cone_angle.max(0.0);
                    info.twist_min = twist_min;
                    info.twist_max = twist_max.max(twist_min);
                    true
                }
                _ => false,
            },
            None => false,
        }
    }

    /// Set the travel limits of a prismatic joint.
    ///
    /// Fails for IDs that do not resolve to a live prismatic joint.
    pub fn set_prismatic_limits(
        &mut self,
        id: ConstraintId,
        min_translation: f32,
        max_translation: f32,
    ) -> bool {
        match self.joint_slot_mut(id) {
            Some(slot) => match &mut slot.joint {
                WorldJoint::Prismatic(info) => {
                    info.min_translation = min_translation.min(max_translation);
                    info.max_translation = max_translation;
                    true
                }
                _ => false,
            },
            None => false,
        }
    }

    /// Set or clear the angle limits of a hinge joint (`None` clears them).
    ///
    /// Fails for IDs that do not resolve to a live hinge joint.
    pub fn set_hinge_limits(&mut self, id: ConstraintId, limits: Option<HingeLimitsCinfo>) -> bool {
        match self.joint_slot_mut(id) {
            Some(slot) => match &mut slot.joint {
                WorldJoint::Hinge(info) => {
                    info.limits = limits;
                    true
                }
                _ => false,
            },
            None => false,
        }
    }

    /// Set or clear the angular limits of a limited-hinge joint.
    pub fn set_limited_hinge_limits(
        &mut self,
        id: ConstraintId,
        limits: Option<HingeLimitsCinfo>,
    ) -> bool {
        match self.joint_slot_mut(id) {
            Some(slot) => match &mut slot.joint {
                WorldJoint::LimitedHinge(info) => {
                    info.limits = limits;
                    true
                }
                _ => false,
            },
            None => false,
        }
    }

    /// Set the twist/swing/linear limits of a 6DOF joint.
    /// Enable, update or disable a ragdoll's plane-angle limits (deviation
    /// from 90°, in radians).
    pub fn set_ragdoll_plane_limits(
        &mut self,
        id: ConstraintId,
        plane_limits: Option<(f32, f32)>,
    ) -> bool {
        if let Some((min, max)) = plane_limits {
            if !min.is_finite() || !max.is_finite() || min > max {
                return false;
            }
        }
        match self.joint_slot_mut(id) {
            Some(slot) => match &mut slot.joint {
                WorldJoint::Ragdoll(info) => {
                    info.plane_limits = plane_limits;
                    true
                }
                _ => false,
            },
            None => false,
        }
    }

    pub fn set_6dof_limits(&mut self, id: ConstraintId, limits: SixDofLimitsCinfo) -> bool {
        match self.joint_slot_mut(id) {
            Some(slot) => match &mut slot.joint {
                WorldJoint::SixDof(info) => {
                    info.limits = SixDofLimitsCinfo {
                        twist_min: limits.twist_min,
                        twist_max: limits.twist_max.max(limits.twist_min),
                        swing0_max: limits.swing0_max.max(0.0),
                        swing1_max: limits.swing1_max.max(0.0),
                        linear_limit: limits.linear_limit.max(0.0),
                        linear_axes: limits.linear_axes,
                        linear_min: limits.linear_min,
                        linear_max: [
                            limits.linear_max[0].max(limits.linear_min[0]),
                            limits.linear_max[1].max(limits.linear_min[1]),
                            limits.linear_max[2].max(limits.linear_min[2]),
                        ],
                    };
                    true
                }
                _ => false,
            },
            None => false,
        }
    }

    /// Set or clear the velocity motor of a hinge joint (`None` clears it).
    ///
    /// Fails for IDs that do not resolve to a live hinge joint.
    pub fn set_hinge_motor(&mut self, id: ConstraintId, motor: Option<HingeMotorCinfo>) -> bool {
        match self.joint_slot_mut(id) {
            Some(slot) => match &mut slot.joint {
                WorldJoint::Hinge(info) => {
                    info.motor = motor;
                    true
                }
                _ => false,
            },
            None => false,
        }
    }

    /// Set or clear the motor of a prismatic joint (`None` clears it).
    ///
    /// Fails for IDs that do not resolve to a live prismatic joint.
    pub fn set_prismatic_motor(
        &mut self,
        id: ConstraintId,
        motor: Option<PrismaticMotorCinfo>,
    ) -> bool {
        match self.joint_slot_mut(id) {
            Some(slot) => match &mut slot.joint {
                WorldJoint::Prismatic(info) => {
                    info.motor = motor;
                    true
                }
                _ => false,
            },
            None => false,
        }
    }

    fn joint_slot_mut(&mut self, id: ConstraintId) -> Option<&mut JointSlot> {
        if !id.is_valid() || !id.is_constraint_index() {
            return None;
        }
        let slot = id.as_constraint_index().value() as usize;
        self.joints.get_mut(slot)?.as_mut()
    }

    fn push_joint(&mut self, joint: WorldJoint) -> ConstraintId {
        let (body_a, body_b) = joint.bodies();
        if self.bodies.get(body_a).is_none() || self.bodies.get(body_b).is_none() {
            return ConstraintId::INVALID;
        }
        let slot = self.joints.len();
        self.joints.push(Some(JointSlot {
            joint,
            enabled: true,
            collisions_enabled: true,
            impulses: JointImpulse::default(),
        }));
        self.joint_count += 1;
        crate::phys_world::constraint::constraint_id(slot)
    }

    pub(super) fn remove_joints_of(&mut self, body_id: BodyId) {
        for slot in self.joints.iter_mut() {
            let Some(joint_slot) = slot.as_ref() else {
                continue;
            };
            let (body_a, body_b) = joint_slot.joint.bodies();
            if body_a == body_id || body_b == body_id {
                // Slots are never reused; drop the joint with its body.
                *slot = None;
            }
        }
        self.joint_count = self.joints.iter().filter(|slot| slot.is_some()).count();
    }

    /// Transform the stored local-space joints into solver joints for the
    /// current body poses, in slot order.
    ///
    /// Returns `(slot index, solver joint)` pairs so the step can route the
    /// solver's per-joint impulse rows back into the joint slots for warm
    /// starting.
    pub(super) fn build_solver_joints(
        &self,
        index_map: &HashMap<BodyId, usize>,
    ) -> Vec<(usize, JointConstraint)> {
        let mut result = Vec::new();
        for (slot_index, slot) in self.joints.iter().enumerate() {
            let Some(slot) = slot else {
                continue;
            };
            if !slot.enabled {
                continue;
            }
            let (body_a, body_b) = slot.joint.bodies();
            let (Some(&index_a), Some(&index_b)) = (index_map.get(&body_a), index_map.get(&body_b))
            else {
                continue;
            };
            let (Some(body_a), Some(body_b)) = (self.bodies.get(body_a), self.bodies.get(body_b))
            else {
                continue;
            };
            let transform_a = body_a.transform;
            let transform_b = body_b.transform;
            match slot.joint {
                WorldJoint::BallAndSocket(info) => {
                    result.push((
                        slot_index,
                        JointConstraint::BallAndSocket(BallAndSocketJoint {
                            body_a: index_a,
                            body_b: index_b,
                            pivot_a: transform_point_glam(&transform_a, info.pivot_a),
                            pivot_b: transform_point_glam(&transform_b, info.pivot_b),
                        }),
                    ));
                }
                WorldJoint::Hinge(info) | WorldJoint::LimitedHinge(info) => {
                    let axis_a = rotate_glam(&transform_a.rotation, info.axis_a);
                    let axis_b = rotate_glam(&transform_b.rotation, info.axis_b);
                    // The hinge angle is measured against the reference axes
                    // whether or not limits are attached (motors need it too);
                    // degenerate references fall back to a deterministic
                    // perpendicular of the LOCAL hinge axis (computed in local
                    // space so the fallback rotates with the body).
                    let reference_a = rotate_glam(
                        &transform_a.rotation,
                        perpendicular_reference(info.axis_a, info.reference_axis_a),
                    );
                    let reference_b = rotate_glam(
                        &transform_b.rotation,
                        perpendicular_reference(info.axis_b, info.reference_axis_b),
                    );
                    let angle = hinge_angle(axis_a, axis_b, reference_a, reference_b);
                    let limits = info.limits.map(|limits| HingeLimits {
                        min_angle: limits.min_angle,
                        max_angle: limits.max_angle,
                    });
                    // A limited hinge carries no motor even when the shared
                    // construction-info type has one configured.
                    let motor = if matches!(slot.joint, WorldJoint::LimitedHinge(_)) {
                        None
                    } else {
                        info.motor.map(|motor| match motor {
                            crate::phys_world::constraint::HingeMotorCinfo::Velocity(motor) => {
                                HingeMotor::Velocity {
                                    target_velocity: motor.target_velocity,
                                    max_impulse: motor.max_impulse,
                                }
                            }
                            crate::phys_world::constraint::HingeMotorCinfo::Position(motor) => {
                                HingeMotor::Position {
                                    target_angle: motor.target_angle,
                                    tau: motor.tau,
                                    max_impulse: motor.max_impulse,
                                }
                            }
                            crate::phys_world::constraint::HingeMotorCinfo::Spring(motor) => {
                                HingeMotor::Spring {
                                    target_angle: motor.target_angle,
                                    stiffness: motor.stiffness,
                                    damping: motor.damping,
                                    max_impulse: motor.max_impulse,
                                }
                            }
                        })
                    };
                    result.push((
                        slot_index,
                        JointConstraint::Hinge(HingeJoint {
                            body_a: index_a,
                            body_b: index_b,
                            pivot_a: transform_point_glam(&transform_a, info.pivot_a),
                            pivot_b: transform_point_glam(&transform_b, info.pivot_b),
                            axis_a,
                            axis_b,
                            angle,
                            limits,
                            motor,
                        }),
                    ));
                }
                WorldJoint::Fixed(info) => {
                    let q_a = transform_a.rotation_quaternion();
                    let q_b = transform_b.rotation_quaternion();
                    // Rotation of B in A's frame, and the error rotation that
                    // applied to A would restore the bound orientation.
                    let relative = q_a.inverse_mul_sdk(q_b);
                    let error = relative.mul_inverse_sdk(info.relative_orientation);
                    result.push((
                        slot_index,
                        JointConstraint::Fixed(FixedJoint {
                            body_a: index_a,
                            body_b: index_b,
                            pivot_a: transform_point_glam(&transform_a, info.pivot_a),
                            pivot_b: transform_point_glam(&transform_b, info.pivot_b),
                            orientation_error: orientation_error_vector(error),
                        }),
                    ));
                }
                WorldJoint::Ragdoll(info) => {
                    let twist_a =
                        unit_vector(rotate_glam(&transform_a.rotation, info.twist_axis_a));
                    let twist_b =
                        unit_vector(rotate_glam(&transform_b.rotation, info.twist_axis_b));
                    let swing_angle = twist_a.dot3(twist_b).clamp(-1.0, 1.0).acos();
                    // Reference axes perpendicular to the twist axis define the
                    // twist zero; degenerate reference axes fall back to a
                    // deterministic perpendicular basis.
                    let plane_a = perpendicular_reference(
                        twist_a,
                        rotate_glam(&transform_a.rotation, info.plane_axis_a),
                    );
                    let plane_b = perpendicular_reference(
                        twist_a,
                        rotate_glam(&transform_b.rotation, info.plane_axis_b),
                    );
                    let twist_angle = twist_a
                        .dot3(plane_a.cross3(plane_b))
                        .atan2(plane_a.dot3(plane_b));
                    let plane_axis_b =
                        unit_vector(rotate_glam(&transform_b.rotation, info.plane_axis_b));
                    let (plane_enabled, plane_angle, plane_min, plane_max) = match info.plane_limits
                    {
                        Some((sdk_min, sdk_max)) => (
                            true,
                            twist_a.dot3(plane_axis_b).clamp(-1.0, 1.0).acos()
                                - core::f32::consts::FRAC_PI_2,
                            -sdk_max,
                            -sdk_min,
                        ),
                        None => (false, 0.0, f32::NEG_INFINITY, f32::INFINITY),
                    };
                    result.push((
                        slot_index,
                        JointConstraint::Ragdoll(RagdollJoint {
                            body_a: index_a,
                            body_b: index_b,
                            pivot_a: transform_point_glam(&transform_a, info.pivot_a),
                            pivot_b: transform_point_glam(&transform_b, info.pivot_b),
                            twist_axis_a: twist_a,
                            twist_axis_b: twist_b,
                            plane_axis_b,
                            swing_angle,
                            cone_angle: info.cone_angle,
                            twist_angle,
                            twist_min: info.twist_min,
                            twist_max: info.twist_max,
                            plane_enabled,
                            plane_angle,
                            plane_min,
                            plane_max,
                        }),
                    ));
                }
                WorldJoint::SixDof(info) => {
                    let twist_a =
                        unit_vector(rotate_glam(&transform_a.rotation, info.twist_axis_a));
                    let twist_b =
                        unit_vector(rotate_glam(&transform_b.rotation, info.twist_axis_b));
                    let pivot_a = transform_point_glam(&transform_a, info.pivot_a);
                    let pivot_b = transform_point_glam(&transform_b, info.pivot_b);
                    // Constraint-frame columns are `[twist, plane, twist×plane]`,
                    // matching `hknp6DofConstraintData::getConstraintFrameA/B`.
                    let frame_axes = six_dof_constraint_frame_axes(
                        twist_a,
                        rotate_glam(&transform_a.rotation, info.plane_axis_a),
                    );
                    let u = frame_axes[1];
                    let v = frame_axes[2];
                    let error = twist_a.cross3(twist_b);
                    let plane_a = frame_axes[1];
                    let plane_b = perpendicular_reference(
                        twist_a,
                        rotate_glam(&transform_b.rotation, info.plane_axis_b),
                    );
                    let twist_angle = twist_a
                        .dot3(plane_a.cross3(plane_b))
                        .atan2(plane_a.dot3(plane_b));
                    let axis_vectors = frame_axes;
                    let mut linear_axis_enabled = [false; 3];
                    let mut linear_axis_translation = [0.0; 3];
                    let mut linear_axis_min = [f32::NEG_INFINITY; 3];
                    let mut linear_axis_max = [f32::INFINITY; 3];
                    for index in 0..3 {
                        match info.limits.linear_axes[index] {
                            SixDofAxisMode::Unlimited => {}
                            SixDofAxisMode::Limited => {
                                linear_axis_enabled[index] = true;
                                linear_axis_translation[index] =
                                    (pivot_a - pivot_b).dot3(axis_vectors[index]);
                                linear_axis_min[index] = info.limits.linear_min[index];
                                linear_axis_max[index] = info.limits.linear_max[index];
                            }
                            SixDofAxisMode::Fixed => {
                                linear_axis_enabled[index] = true;
                                linear_axis_translation[index] =
                                    (pivot_a - pivot_b).dot3(axis_vectors[index]);
                                linear_axis_min[index] = 0.0;
                                linear_axis_max[index] = 0.0;
                            }
                        }
                    }
                    result.push((
                        slot_index,
                        JointConstraint::SixDof(SixDofJoint {
                            body_a: index_a,
                            body_b: index_b,
                            pivot_a,
                            pivot_b,
                            twist_axis_a: twist_a,
                            twist_axis_b: twist_b,
                            twist_angle,
                            twist_min: info.limits.twist_min,
                            twist_max: info.limits.twist_max,
                            swing0_angle: error.dot3(u),
                            swing0_max: info.limits.swing0_max,
                            swing1_angle: error.dot3(v),
                            swing1_max: info.limits.swing1_max,
                            distance: (pivot_a - pivot_b).length3(),
                            max_distance: info.limits.linear_limit,
                            linear_axis_enabled,
                            linear_axis_translation,
                            linear_axis_min,
                            linear_axis_max,
                            linear_axes: frame_axes,
                        }),
                    ));
                }
                WorldJoint::Prismatic(info) => {
                    let q_a = transform_a.rotation_quaternion();
                    let q_b = transform_b.rotation_quaternion();
                    let relative = q_a.inverse_mul_sdk(q_b);
                    let error = relative.mul_inverse_sdk(info.relative_orientation);
                    let axis_a = unit_vector(rotate_glam(&transform_a.rotation, info.axis_a));
                    let pivot_a = transform_point_glam(&transform_a, info.pivot_a);
                    let pivot_b = transform_point_glam(&transform_b, info.pivot_b);
                    let motor = info.motor.map(|motor| match motor {
                        PrismaticMotorCinfo::Position(motor) => PrismaticMotor::Position {
                            target_translation: motor.target_translation,
                            tau: motor.tau,
                            max_impulse: motor.max_impulse,
                        },
                        PrismaticMotorCinfo::Spring(motor) => PrismaticMotor::Spring {
                            target_translation: motor.target_translation,
                            stiffness: motor.stiffness,
                            damping: motor.damping,
                            max_impulse: motor.max_impulse,
                        },
                    });
                    result.push((
                        slot_index,
                        JointConstraint::Prismatic(PrismaticJoint {
                            body_a: index_a,
                            body_b: index_b,
                            pivot_a,
                            pivot_b,
                            axis_a,
                            axis_b: unit_vector(rotate_glam(&transform_b.rotation, info.axis_b)),
                            orientation_error: orientation_error_vector(error),
                            translation: (pivot_a - pivot_b).dot3(axis_a),
                            min_translation: info.min_translation,
                            max_translation: info.max_translation,
                            motor,
                        }),
                    ));
                }
                WorldJoint::Spring(info) => {
                    result.push((
                        slot_index,
                        JointConstraint::Spring(SpringJoint {
                            body_a: index_a,
                            body_b: index_b,
                            pivot_a: transform_point_glam(&transform_a, info.pivot_a),
                            pivot_b: transform_point_glam(&transform_b, info.pivot_b),
                            rest_length: info.rest_length,
                        }),
                    ));
                }
                WorldJoint::PointToPlane(info) => {
                    result.push((
                        slot_index,
                        JointConstraint::PointToPlane(PointToPlaneJoint {
                            body_a: index_a,
                            body_b: index_b,
                            pivot_a: transform_point_glam(&transform_a, info.pivot_a),
                            pivot_b: transform_point_glam(&transform_b, info.pivot_b),
                            plane_normal: unit_vector(rotate_glam(
                                &transform_b.rotation,
                                info.plane_normal_b,
                            )),
                            min_distance: info.min_distance,
                            max_distance: info.max_distance,
                        }),
                    ));
                }
                WorldJoint::Wheel(info) => {
                    // Steering rotates the chassis-side axle about the
                    // steering axis (in chassis-local space), matching
                    // `hknpWheelConstraintData::setSteeringAngle`.
                    let steering_axis = unit_vector(info.steering_axis_b);
                    let steering = Quat::from_axis_angle(
                        Vec3::new(steering_axis.x, steering_axis.y, steering_axis.z),
                        info.steering_angle,
                    );
                    let axle_b = unit_vector(rotate_glam(
                        &transform_b.rotation,
                        steering.rotate_sdk(unit_vector(info.axle_b)),
                    ));
                    let axle_a = unit_vector(rotate_glam(&transform_a.rotation, info.axle_a));
                    let suspension_axis =
                        unit_vector(rotate_glam(&transform_b.rotation, info.suspension_axis_b));
                    let pivot_a = transform_point_glam(&transform_a, info.pivot_a);
                    let pivot_b = transform_point_glam(&transform_b, info.pivot_b);
                    let suspension = info.suspension.map(|suspension| WheelSuspension {
                        stiffness: suspension.stiffness,
                        damping: suspension.damping,
                        max_impulse: suspension.max_impulse,
                    });
                    let drive = info.drive.map(|drive| WheelDrive {
                        target_spin_velocity: drive.target_spin_velocity,
                        max_impulse: drive.max_impulse,
                    });
                    result.push((
                        slot_index,
                        JointConstraint::Wheel(WheelJoint {
                            body_a: index_a,
                            body_b: index_b,
                            pivot_a,
                            pivot_b,
                            suspension_axis,
                            suspension_length: (pivot_a - pivot_b).dot3(suspension_axis),
                            rest_length: info
                                .suspension
                                .map(|suspension| suspension.rest_length)
                                .unwrap_or((pivot_a - pivot_b).dot3(suspension_axis)),
                            min_length: info.min_length,
                            max_length: info.max_length,
                            suspension,
                            axle_a,
                            axle_b,
                            drive,
                        }),
                    ));
                }
            }
        }
        result
    }
}

/// Signed angle between the reference (twist) axes about the hinge axis.
///
/// Both twist axes are projected onto the plane perpendicular to their hinge
/// axis; the angle is measured from A to B in the sense of `axis_a`, wrapped
/// to `(-pi, pi]`.
pub(super) fn hinge_angle(axis_a: Vec4, axis_b: Vec4, twist_a: Vec4, twist_b: Vec4) -> f32 {
    let tangential = |twist: Vec4, axis: Vec4| {
        let component = twist - axis * twist.dot3(axis);
        let length = component.length3();
        if length > 1e-10 {
            component * (1.0 / length)
        } else {
            Vec4::ZERO
        }
    };
    let projected_a = tangential(twist_a, axis_a);
    let projected_b = tangential(twist_b, axis_b);
    let sin = projected_a.cross3(projected_b).dot3(axis_a);
    let cos = projected_a.dot3(projected_b);
    sin.atan2(cos)
}

/// World-space axis-angle rotation-error vector of a quaternion: rotating a
/// body by this vector restores the bound orientation. Zero when aligned.
///
/// 接收 legacy `Quat`（`rotation_quaternion()`/`mul_inverse` 链路），
/// 返回 glam `Vec4`；内部保持 SDK 标量运算顺序。
fn orientation_error_vector(error: crate::base_math::Quat) -> Vec4 {
    let imag = error.imag_sdk();
    let sin_half = imag.length3();
    if sin_half <= 1e-8 {
        return Vec4::ZERO;
    }
    let axis = Vec4::from_xyz(imag.x / sin_half, imag.y / sin_half, imag.z / sin_half);
    axis * error.angle_sdk()
}

/// Normalize a direction, falling back to `+X` for a degenerate input.
fn unit_vector(direction: Vec4) -> Vec4 {
    let length = direction.length3();
    if length > 1e-10 {
        direction * (1.0 / length)
    } else {
        Vec4::X
    }
}

/// Project `reference` onto the plane perpendicular to `axis` and normalize;
/// fall back to a deterministic perpendicular basis when degenerate.
fn perpendicular_reference(axis: Vec4, reference: Vec4) -> Vec4 {
    let component = reference - axis * reference.dot3(axis);
    if component.length3() > 1e-10 {
        return unit_vector(component);
    }
    let helper = if axis.x.abs() < 0.9 { Vec4::X } else { Vec4::Y };
    unit_vector(axis.cross3(helper))
}
