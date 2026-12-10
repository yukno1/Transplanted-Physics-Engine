//! Joint warm starting: replay of cached row impulses before the first sweep.

use crate::base_math::Vec4Ext;
use crate::phys_solver::solver::SolverBody;

use super::math::{body_index, normalized, perpendicular_axes};
use super::rows::{
    warm_start_angular_rows, warm_start_linear_rows, warm_start_unilateral_angular_row,
    warm_start_unilateral_linear_row, LINEAR_AXES,
};
use super::types::JointConstraint;

/// Replay the cached impulses of one joint before the sweeps.
///
/// Bilateral rows are replayed unconditionally along their (recomputed) row
/// axes. Unilateral rows (limits, cones, twists) are replayed only while they
/// are violated — their accumulated impulse is clamped to the restoring
/// half-space during the sweeps, so a replayed overshoot is pulled back
/// instead of injecting energy — and are otherwise zeroed.
pub(super) fn apply_joint_warm_start(
    bodies: &mut [SolverBody],
    joint: &JointConstraint,
    rows: &[f32],
) {
    match joint {
        JointConstraint::BallAndSocket(joint) => {
            warm_start_linear_rows(
                bodies,
                joint.body_a,
                joint.body_b,
                joint.pivot_a,
                joint.pivot_b,
                &LINEAR_AXES,
                &rows[0..3],
            );
        }
        JointConstraint::Hinge(joint) => {
            warm_start_linear_rows(
                bodies,
                joint.body_a,
                joint.body_b,
                joint.pivot_a,
                joint.pivot_b,
                &LINEAR_AXES,
                &rows[0..3],
            );
            let axis_a = normalized(joint.axis_a);
            let [u, v] = perpendicular_axes(axis_a);
            warm_start_angular_rows(bodies, joint.body_a, joint.body_b, &[u, v], &rows[3..5]);
            if let Some(limits) = joint.limits {
                if joint.angle > limits.max_angle || joint.angle < limits.min_angle {
                    warm_start_unilateral_angular_row(
                        bodies,
                        joint.body_a,
                        joint.body_b,
                        axis_a,
                        rows[5],
                    );
                }
            }
        }
        JointConstraint::Fixed(joint) => {
            warm_start_linear_rows(
                bodies,
                joint.body_a,
                joint.body_b,
                joint.pivot_a,
                joint.pivot_b,
                &LINEAR_AXES,
                &rows[0..3],
            );
            warm_start_angular_rows(
                bodies,
                joint.body_a,
                joint.body_b,
                &LINEAR_AXES,
                &rows[3..6],
            );
        }
        JointConstraint::Ragdoll(joint) => {
            warm_start_linear_rows(
                bodies,
                joint.body_a,
                joint.body_b,
                joint.pivot_a,
                joint.pivot_b,
                &LINEAR_AXES,
                &rows[0..3],
            );
            if joint.swing_angle > joint.cone_angle {
                let axis = normalized(
                    normalized(joint.twist_axis_a).cross3(normalized(joint.twist_axis_b)),
                );
                warm_start_unilateral_angular_row(
                    bodies,
                    joint.body_a,
                    joint.body_b,
                    axis,
                    rows[3],
                );
            }
            if joint.twist_angle < joint.twist_min || joint.twist_angle > joint.twist_max {
                warm_start_unilateral_angular_row(
                    bodies,
                    joint.body_a,
                    joint.body_b,
                    normalized(joint.twist_axis_a),
                    rows[4],
                );
            }
            if joint.plane_enabled {
                let axis = normalized(
                    normalized(joint.twist_axis_a).cross3(normalized(joint.plane_axis_b)),
                );
                if joint.plane_angle > joint.plane_max {
                    warm_start_unilateral_angular_row(
                        bodies,
                        joint.body_a,
                        joint.body_b,
                        axis,
                        rows[5],
                    );
                }
                if joint.plane_angle < joint.plane_min {
                    warm_start_unilateral_angular_row(
                        bodies,
                        joint.body_a,
                        joint.body_b,
                        axis,
                        rows[6],
                    );
                }
            }
        }
        JointConstraint::SixDof(joint) => {
            let axis = normalized(joint.pivot_a - joint.pivot_b);
            if joint.distance > joint.max_distance {
                warm_start_unilateral_linear_row(
                    bodies,
                    joint.body_a,
                    joint.body_b,
                    joint.pivot_a,
                    joint.pivot_b,
                    axis,
                    rows[0],
                );
            }
            let twist = normalized(joint.twist_axis_a);
            if joint.twist_angle < joint.twist_min || joint.twist_angle > joint.twist_max {
                warm_start_unilateral_angular_row(
                    bodies,
                    joint.body_a,
                    joint.body_b,
                    twist,
                    rows[1],
                );
            }
            let u = joint.linear_axes[1];
            let v = joint.linear_axes[2];
            if joint.swing0_angle.abs() > joint.swing0_max {
                warm_start_unilateral_angular_row(bodies, joint.body_a, joint.body_b, u, rows[2]);
            }
            if joint.swing1_angle.abs() > joint.swing1_max {
                warm_start_unilateral_angular_row(bodies, joint.body_a, joint.body_b, v, rows[3]);
            }
            let axes = joint.linear_axes;
            for index in 0..3 {
                if !joint.linear_axis_enabled[index] {
                    continue;
                }
                let translation = joint.linear_axis_translation[index];
                if translation > joint.linear_axis_max[index]
                    || translation < joint.linear_axis_min[index]
                {
                    warm_start_unilateral_linear_row(
                        bodies,
                        joint.body_a,
                        joint.body_b,
                        joint.pivot_a,
                        joint.pivot_b,
                        axes[index],
                        rows[4 + index],
                    );
                }
            }
        }
        JointConstraint::Prismatic(joint) => {
            let axis = normalized(joint.axis_a);
            let [u, v] = perpendicular_axes(axis);
            warm_start_linear_rows(
                bodies,
                joint.body_a,
                joint.body_b,
                joint.pivot_a,
                joint.pivot_b,
                &[u, v],
                &rows[0..2],
            );
            warm_start_angular_rows(
                bodies,
                joint.body_a,
                joint.body_b,
                &LINEAR_AXES,
                &rows[2..5],
            );
            if joint.translation > joint.max_translation
                || joint.translation < joint.min_translation
            {
                warm_start_unilateral_linear_row(
                    bodies,
                    joint.body_a,
                    joint.body_b,
                    joint.pivot_a,
                    joint.pivot_b,
                    axis,
                    rows[5],
                );
            }
        }
        JointConstraint::Spring(joint) => {
            let delta = joint.pivot_b - joint.pivot_a;
            let distance = delta.length3();
            if distance <= 1e-8 || rows[0] == 0.0 {
                return;
            }
            let direction = delta / distance;
            let vector = direction * rows[0];
            let (Ok(a), Ok(b)) = (
                body_index(bodies.len(), joint.body_a),
                body_index(bodies.len(), joint.body_b),
            ) else {
                return;
            };
            if a == b {
                return;
            }
            bodies[b].apply_impulse_at(joint.pivot_b, vector);
            bodies[a].apply_impulse_at(joint.pivot_a, -vector);
        }
        JointConstraint::PointToPlane(joint) => {
            let normal = normalized(joint.plane_normal);
            let distance = (joint.pivot_a - joint.pivot_b).dot3(normal);
            if (joint.min_distance - joint.max_distance).abs() <= 1e-8 {
                warm_start_linear_rows(
                    bodies,
                    joint.body_a,
                    joint.body_b,
                    joint.pivot_a,
                    joint.pivot_b,
                    &[normal],
                    &rows[0..1],
                );
            } else if distance < joint.min_distance || distance > joint.max_distance {
                warm_start_unilateral_linear_row(
                    bodies,
                    joint.body_a,
                    joint.body_b,
                    joint.pivot_a,
                    joint.pivot_b,
                    normal,
                    rows[0],
                );
            }
        }
        JointConstraint::Wheel(joint) => {
            let axis = normalized(joint.suspension_axis);
            let [u, v] = perpendicular_axes(axis);
            warm_start_linear_rows(
                bodies,
                joint.body_a,
                joint.body_b,
                joint.pivot_a,
                joint.pivot_b,
                &[u, v],
                &rows[0..2],
            );
            if joint.suspension_length > joint.max_length
                || joint.suspension_length < joint.min_length
            {
                warm_start_unilateral_linear_row(
                    bodies,
                    joint.body_a,
                    joint.body_b,
                    joint.pivot_a,
                    joint.pivot_b,
                    axis,
                    rows[2],
                );
            }
            let axle_a = normalized(joint.axle_a);
            let [au, av] = perpendicular_axes(axle_a);
            warm_start_angular_rows(bodies, joint.body_a, joint.body_b, &[au, av], &rows[3..5]);
        }
    }
}
