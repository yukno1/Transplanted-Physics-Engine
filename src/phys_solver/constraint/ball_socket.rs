//! Ball-and-socket joint: three bilateral linear rows along the world axes.

use crate::phys_solver::solver::SolverBody;

use super::rows::{solve_linear_rows, LINEAR_AXES};
use super::types::BallAndSocketJoint;

/// Ball-and-socket: three bilateral linear rows along the world axes.
pub(super) fn solve_ball_socket_rows(
    bodies: &mut [SolverBody],
    joint: &BallAndSocketJoint,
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
}
