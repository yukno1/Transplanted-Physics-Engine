//! 6DOF limits subset: distance, twist, swing and per-axis translations.

use crate::phys_solver::solver::SolverBody;

use super::math::normalized;
use super::rows::{solve_unilateral_angular_row, solve_unilateral_linear_row};
use super::types::SixDofJoint;

/// 6DOF limits subset: one maximum-distance row plus twist/swing limits.
pub(super) fn solve_six_dof_rows(
    bodies: &mut [SolverBody],
    joint: &SixDofJoint,
    rows: &mut [f32],
    bias_scale: f32,
    max_bias: f32,
) {
    // Axis points B→A so A's relative velocity along it is the rate at which
    // the pivot distance grows, matching solve_unilateral_linear_row's sign.
    let axis = normalized(joint.pivot_a - joint.pivot_b);
    solve_unilateral_linear_row(
        bodies,
        joint.body_a,
        joint.body_b,
        joint.pivot_a,
        joint.pivot_b,
        axis,
        joint.distance,
        f32::NEG_INFINITY,
        joint.max_distance,
        &mut rows[0],
        bias_scale,
        max_bias,
    );
    solve_unilateral_angular_row(
        bodies,
        joint.body_a,
        joint.body_b,
        normalized(joint.twist_axis_a),
        joint.twist_angle,
        joint.twist_min,
        joint.twist_max,
        &mut rows[1],
        bias_scale,
        max_bias,
    );
    let u = joint.linear_axes[1];
    let v = joint.linear_axes[2];
    solve_unilateral_angular_row(
        bodies,
        joint.body_a,
        joint.body_b,
        u,
        joint.swing0_angle,
        -joint.swing0_max,
        joint.swing0_max,
        &mut rows[2],
        bias_scale,
        max_bias,
    );
    solve_unilateral_angular_row(
        bodies,
        joint.body_a,
        joint.body_b,
        v,
        joint.swing1_angle,
        -joint.swing1_max,
        joint.swing1_max,
        &mut rows[3],
        bias_scale,
        max_bias,
    );
    // Per-axis translations use the explicit world-space constraint frame.
    let axes = joint.linear_axes;
    for index in 0..3 {
        if !joint.linear_axis_enabled[index] {
            rows[4 + index] = 0.0;
            continue;
        }
        solve_unilateral_linear_row(
            bodies,
            joint.body_a,
            joint.body_b,
            joint.pivot_a,
            joint.pivot_b,
            axes[index],
            joint.linear_axis_translation[index],
            joint.linear_axis_min[index],
            joint.linear_axis_max[index],
            &mut rows[4 + index],
            bias_scale,
            max_bias,
        );
    }
}
