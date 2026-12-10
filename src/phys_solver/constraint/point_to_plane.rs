//! Point-to-plane joint: one signed-distance row along the plane normal.

use crate::base_math::Vec4Ext;
use crate::phys_solver::solver::SolverBody;

use super::math::{body_index, linear_effective_mass, normalized};
use super::rows::solve_unilateral_linear_row;
use super::types::PointToPlaneJoint;

/// Point-to-plane: keep A's pivot within the signed distance range along the
/// plane normal. An equal min/max is solved as a bilateral row (row 0).
pub(super) fn solve_point_to_plane_rows(
    bodies: &mut [SolverBody],
    joint: &PointToPlaneJoint,
    rows: &mut [f32],
    bias_scale: f32,
    max_bias: f32,
) {
    let (Ok(a), Ok(b)) = (
        body_index(bodies.len(), joint.body_a),
        body_index(bodies.len(), joint.body_b),
    ) else {
        return;
    };
    if a == b {
        return;
    }
    let normal = normalized(joint.plane_normal);
    let distance = (joint.pivot_a - joint.pivot_b).dot3(normal);
    if (joint.min_distance - joint.max_distance).abs() <= 1e-8 {
        // Bilateral: drive the distance to the single target value.
        let relative = bodies[a].velocity_at(joint.pivot_a) - bodies[b].velocity_at(joint.pivot_b);
        let mass = linear_effective_mass(bodies, a, b, normal, joint.pivot_a, joint.pivot_b);
        if mass <= 1e-12 {
            return;
        }
        let bias = ((distance - joint.min_distance) * bias_scale).clamp(-max_bias, max_bias);
        let lambda = (-bias - relative.dot3(normal)) / mass;
        let next = rows[0] + lambda;
        let delta = next - rows[0];
        rows[0] = next;
        if delta != 0.0 {
            let impulse = normal * delta;
            bodies[a].apply_impulse_at(joint.pivot_a, impulse);
            bodies[b].apply_impulse_at(joint.pivot_b, -impulse);
        }
        return;
    }
    solve_unilateral_linear_row(
        bodies,
        joint.body_a,
        joint.body_b,
        joint.pivot_a,
        joint.pivot_b,
        normal,
        distance,
        joint.min_distance,
        joint.max_distance,
        &mut rows[0],
        bias_scale,
        max_bias,
    );
}
