//! Wheel joint: lateral lock, suspension travel limit, axle alignment,
//! suspension spring-damper and drive motor.

use crate::base_math::Vec4Ext;
use crate::phys_solver::solver::SolverBody;

use super::math::{
    angular_effective_mass, apply_angular_impulse, body_index, linear_effective_mass, normalized,
    perpendicular_axes,
};
use super::rows::{solve_angular_rows, solve_linear_rows, solve_unilateral_linear_row};
use super::types::{WheelDrive, WheelJoint};

/// Wheel joint: two lateral lock rows, the suspension travel limit and the
/// two axle-alignment rows.
pub(super) fn solve_wheel_rows(
    bodies: &mut [SolverBody],
    joint: &WheelJoint,
    rows: &mut [f32],
    bias_scale: f32,
    max_bias: f32,
) {
    let axis = normalized(joint.suspension_axis);
    let [u, v] = perpendicular_axes(axis);
    solve_linear_rows(
        bodies,
        joint.body_a,
        joint.body_b,
        joint.pivot_a,
        joint.pivot_b,
        &[u, v],
        &mut rows[0..2],
        bias_scale,
        max_bias,
    );
    solve_unilateral_linear_row(
        bodies,
        joint.body_a,
        joint.body_b,
        joint.pivot_a,
        joint.pivot_b,
        axis,
        joint.suspension_length,
        joint.min_length,
        joint.max_length,
        &mut rows[2],
        bias_scale,
        max_bias,
    );
    let axle_a = normalized(joint.axle_a);
    let axle_b = normalized(joint.axle_b);
    // Misalignment error: rotating A about this vector brings axle_a onto
    // axle_b (this is what steers the wheel when the chassis axle rotates).
    let error = axle_a.cross3(axle_b);
    let [au, av] = perpendicular_axes(axle_a);
    solve_angular_rows(
        bodies,
        joint.body_a,
        joint.body_b,
        error,
        &[au, av],
        &mut rows[3..5],
        bias_scale,
        max_bias,
    );
}

/// Wheel suspension spring-damper along the suspension axis, applied once per
/// solve as a clamped impulse (like the motors; not cached for warm starting).
pub(super) fn solve_wheel_suspension(
    bodies: &mut [SolverBody],
    joint: &WheelJoint,
    delta_time: f32,
) {
    let Some(suspension) = joint.suspension else {
        return;
    };
    if suspension.max_impulse <= 0.0 || (suspension.stiffness <= 0.0 && suspension.damping <= 0.0) {
        return;
    }
    let (Ok(a), Ok(b)) = (
        body_index(bodies.len(), joint.body_a),
        body_index(bodies.len(), joint.body_b),
    ) else {
        return;
    };
    if a == b {
        return;
    }
    let axis = normalized(joint.suspension_axis);
    let mass = linear_effective_mass(bodies, a, b, axis, joint.pivot_a, joint.pivot_b);
    if mass <= 1e-12 {
        return;
    }
    // The suspension length grows with the relative velocity of the wheel
    // center w.r.t. the hardpoint along the axis.
    let relative =
        (bodies[a].velocity_at(joint.pivot_a) - bodies[b].velocity_at(joint.pivot_b)).dot3(axis);
    let error = joint.suspension_length - joint.rest_length;
    let lambda = -(suspension.stiffness.max(0.0) * error + suspension.damping.max(0.0) * relative)
        * delta_time;
    let lambda = lambda.clamp(-suspension.max_impulse, suspension.max_impulse);
    if lambda != 0.0 {
        let impulse = axis * lambda;
        bodies[a].apply_impulse_at(joint.pivot_a, impulse);
        bodies[b].apply_impulse_at(joint.pivot_b, -impulse);
    }
}

/// Wheel drive: one clamped spin impulse about the axle, applied once per
/// solve (velocity motor; mirrors `solve_hinge_motor` for the wheel side).
pub(super) fn solve_wheel_drive(bodies: &mut [SolverBody], joint: &WheelJoint, drive: WheelDrive) {
    if drive.max_impulse <= 0.0 {
        return;
    }
    let (Ok(a), Ok(b)) = (
        body_index(bodies.len(), joint.body_a),
        body_index(bodies.len(), joint.body_b),
    ) else {
        return;
    };
    if a == b {
        return;
    }
    let axis = normalized(joint.axle_a);
    let mass = angular_effective_mass(bodies, a, b, axis);
    if mass <= 1e-12 {
        return;
    }
    // Spin velocity of the wheel relative to the chassis about the axle.
    let relative = (bodies[a].angular_velocity - bodies[b].angular_velocity).dot3(axis);
    let lambda = ((drive.target_spin_velocity - relative) / mass)
        .clamp(-drive.max_impulse, drive.max_impulse);
    if lambda != 0.0 {
        apply_angular_impulse(bodies, a, b, axis, lambda);
    }
}
