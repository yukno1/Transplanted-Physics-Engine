//! Ragdoll joint: cone, twist and optional plane limits.

use crate::base_math::Vec4Ext;
use crate::phys_solver::solver::SolverBody;

use super::math::{angular_effective_mass, apply_angular_impulse, body_index, normalized};
use super::rows::{solve_linear_rows, solve_unilateral_angular_row, LINEAR_AXES};
use super::types::RagdollJoint;

/// Ragdoll joint: three linear rows, the cone row and the twist row.
pub(super) fn solve_ragdoll_rows(
    bodies: &mut [SolverBody],
    joint: &RagdollJoint,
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
    solve_cone_row(bodies, joint, &mut rows[3], bias_scale, max_bias);
    solve_unilateral_angular_row(
        bodies,
        joint.body_a,
        joint.body_b,
        normalized(joint.twist_axis_a),
        joint.twist_angle,
        joint.twist_min,
        joint.twist_max,
        &mut rows[4],
        bias_scale,
        max_bias,
    );
    if joint.plane_enabled {
        // `plane_angle = φ - π/2` grows with B's angular velocity along
        // `twist_a × plane_b`, matching solve_unilateral_angular_row.
        let axis =
            normalized(normalized(joint.twist_axis_a).cross3(normalized(joint.plane_axis_b)));
        solve_unilateral_angular_row(
            bodies,
            joint.body_a,
            joint.body_b,
            axis,
            joint.plane_angle,
            f32::NEG_INFINITY,
            joint.plane_max,
            &mut rows[5],
            bias_scale,
            max_bias,
        );
        solve_unilateral_angular_row(
            bodies,
            joint.body_a,
            joint.body_b,
            axis,
            joint.plane_angle,
            joint.plane_min,
            f32::INFINITY,
            &mut rows[6],
            bias_scale,
            max_bias,
        );
    } else {
        rows[5] = 0.0;
        rows[6] = 0.0;
    }
}

/// Ragdoll cone limit: keep the swing angle between the twist axes at or below
/// `cone_angle` (row 3).
///
/// The correction axis is `twist_a × twist_b`; a positive rotation of A about
/// it swings A's twist axis toward B's, so the row has the same unilateral
/// shape as an upper angular limit.
pub(super) fn solve_cone_row(
    bodies: &mut [SolverBody],
    joint: &RagdollJoint,
    row: &mut f32,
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
    let violation = joint.swing_angle - joint.cone_angle;
    if violation <= 0.0 {
        *row = 0.0;
        return;
    }
    let twist_a = normalized(joint.twist_axis_a);
    let twist_b = normalized(joint.twist_axis_b);
    let axis = normalized(twist_a.cross3(twist_b));
    let mass = angular_effective_mass(bodies, a, b, axis);
    if mass <= 1e-12 {
        *row = 0.0;
        return;
    }
    let rel = (bodies[b].angular_velocity - bodies[a].angular_velocity).dot3(axis);
    let target = -(violation * bias_scale).clamp(0.0, max_bias);
    let lambda = (target - rel) / mass;
    // The accumulated impulse stays <= 0 (restoring half-space), so a
    // warm-started overshooting impulse is pulled back.
    let next = (*row + lambda).min(0.0);
    let delta = next - *row;
    *row = next;
    if delta != 0.0 {
        apply_angular_impulse(bodies, b, a, axis, delta);
    }
}
