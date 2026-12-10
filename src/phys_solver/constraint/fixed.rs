//! Fixed joint: linear pull plus the angular lock rows.

use crate::phys_solver::solver::SolverBody;

use super::rows::{solve_angular_rows, solve_linear_rows, LINEAR_AXES};
use super::types::FixedJoint;

/// Fixed joint: three linear rows plus the angular lock rows.
pub(super) fn solve_fixed_rows(
    bodies: &mut [SolverBody],
    joint: &FixedJoint,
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
    solve_angular_rows(
        bodies,
        joint.body_a,
        joint.body_b,
        joint.orientation_error,
        &LINEAR_AXES,
        &mut rows[3..6],
        bias_scale,
        max_bias,
    );
}
