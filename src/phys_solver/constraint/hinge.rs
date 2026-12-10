//! Hinge joint: row builder, angle limit and motors.

use crate::base_math::Vec4Ext;
use crate::phys_solver::solver::SolverBody;

use super::math::{
    angular_effective_mass, apply_angular_impulse, body_index, normalized, perpendicular_axes,
    wrap_angle,
};
use super::rows::{
    solve_angular_rows, solve_linear_rows, solve_unilateral_angular_row, LINEAR_AXES,
};
use super::types::{HingeJoint, HingeMotor};

/// Hinge joint: three linear rows, two axis-alignment rows and the optional
/// angle-limit row.
pub(super) fn solve_hinge_rows(
    bodies: &mut [SolverBody],
    joint: &HingeJoint,
    rows: &mut [f32],
    bias_scale: f32,
    max_bias: f32,
) {
    solve_linear_rows(
        bodies,
        joint.body_a,
        joint.body_b,
        joint.pivot_a,
        joint.pivot_b,
        &LINEAR_AXES,
        &mut rows[0..3],
        bias_scale,
        max_bias,
    );
    let axis_a = normalized(joint.axis_a);
    let axis_b = normalized(joint.axis_b);
    // Misalignment error: rotating A about this vector (axis * sin(angle))
    // brings axis_a onto axis_b.
    let error = axis_a.cross3(axis_b);
    let [u, v] = perpendicular_axes(axis_a);
    solve_angular_rows(
        bodies,
        joint.body_a,
        joint.body_b,
        error,
        &[u, v],
        &mut rows[3..5],
        bias_scale,
        max_bias,
    );
    match joint.limits {
        Some(limits) => solve_unilateral_angular_row(
            bodies,
            joint.body_a,
            joint.body_b,
            axis_a,
            joint.angle,
            limits.min_angle,
            limits.max_angle,
            &mut rows[5],
            bias_scale,
            max_bias,
        ),
        None => rows[5] = 0.0,
    }
}

/// Drive the hinge toward the motor target with one clamped impulse.
///
/// The SDK's motors are force-based and integrated over the step; this subset
/// applies a single impulse per solve (before the constraint sweeps) clamped
/// to `±max_impulse`, which keeps the result deterministic and iteration
/// count independent. The spring variant is force-based and multiplies its
/// force by `delta_time`.
pub(super) fn solve_hinge_motor(
    bodies: &mut [SolverBody],
    joint: &HingeJoint,
    motor: HingeMotor,
    delta_time: f32,
) {
    let (Ok(a), Ok(b)) = (
        body_index(bodies.len(), joint.body_a),
        body_index(bodies.len(), joint.body_b),
    ) else {
        return;
    };
    if a == b || motor.max_impulse() <= 0.0 {
        return;
    }
    let axis = normalized(joint.axis_a);
    let mass = angular_effective_mass(bodies, a, b, axis);
    if mass <= 1e-12 {
        return;
    }
    // Relative velocity of B with respect to A along the hinge axis.
    let relative = (bodies[b].angular_velocity - bodies[a].angular_velocity).dot3(axis);
    let lambda = match motor {
        HingeMotor::Velocity {
            target_velocity, ..
        } => (target_velocity - relative) / mass,
        HingeMotor::Position {
            target_angle, tau, ..
        } => {
            if tau <= 1e-4 {
                return;
            }
            let desired = wrap_angle(target_angle - joint.angle) / tau;
            (desired - relative) / mass
        }
        HingeMotor::Spring {
            target_angle,
            stiffness,
            damping,
            ..
        } => {
            let error = wrap_angle(target_angle - joint.angle);
            (stiffness.max(0.0) * error - damping.max(0.0) * relative) * delta_time
        }
    };
    let lambda = lambda.clamp(-motor.max_impulse(), motor.max_impulse());
    apply_angular_impulse(bodies, b, a, axis, lambda);
}
