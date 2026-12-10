//! Prismatic joint: row builder, travel limit and slider motors.

use crate::base_math::Vec4Ext;
use crate::phys_solver::solver::SolverBody;

use super::math::{body_index, linear_effective_mass, normalized, perpendicular_axes};
use super::rows::{
    solve_angular_rows, solve_linear_rows, solve_unilateral_linear_row, LINEAR_AXES,
};
use super::types::{PrismaticJoint, PrismaticMotor};

/// Prismatic joint: lock rotation and two translation directions, and limit
/// travel along the slider axis.
pub(super) fn solve_prismatic_rows(
    bodies: &mut [SolverBody],
    joint: &PrismaticJoint,
    rows: &mut [f32],
    bias_scale: f32,
    max_bias: f32,
) {
    let axis = normalized(joint.axis_a);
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
    solve_angular_rows(
        bodies,
        joint.body_a,
        joint.body_b,
        joint.orientation_error,
        &LINEAR_AXES,
        &mut rows[2..5],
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
        joint.translation,
        joint.min_translation,
        joint.max_translation,
        &mut rows[5],
        bias_scale,
        max_bias,
    );
}

/// Drive the slider toward the motor target with one clamped impulse.
pub(super) fn solve_prismatic_motor(
    bodies: &mut [SolverBody],
    joint: &PrismaticJoint,
    motor: PrismaticMotor,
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
    let mass = linear_effective_mass(bodies, a, b, axis, joint.pivot_a, joint.pivot_b);
    if mass <= 1e-12 {
        return;
    }
    // Translation grows with the relative velocity of A w.r.t. B along the axis.
    let relative =
        (bodies[a].velocity_at(joint.pivot_a) - bodies[b].velocity_at(joint.pivot_b)).dot3(axis);
    let lambda = match motor {
        PrismaticMotor::Position {
            target_translation,
            tau,
            ..
        } => {
            if tau <= 1e-4 {
                return;
            }
            let desired = (target_translation - joint.translation) / tau;
            (desired - relative) / mass
        }
        PrismaticMotor::Spring {
            target_translation,
            stiffness,
            damping,
            ..
        } => {
            let error = joint.translation - target_translation;
            -(stiffness.max(0.0) * error + damping.max(0.0) * relative) * delta_time
        }
    };
    let lambda = lambda.clamp(-motor.max_impulse(), motor.max_impulse());
    let impulse = axis * lambda;
    bodies[a].apply_impulse_at(joint.pivot_a, impulse);
    bodies[b].apply_impulse_at(joint.pivot_b, -impulse);
}
