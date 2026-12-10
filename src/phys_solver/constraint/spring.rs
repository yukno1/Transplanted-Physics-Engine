//! Stiff spring joint: a single distance row toward the rest length.

use crate::base_math::{Vec4, Vec4Ext};
use crate::phys_solver::solver::SolverBody;

use super::math::{body_index, linear_effective_mass};
use super::types::SpringJoint;

/// Stiff spring: drive the pivot distance toward `rest_length` (row 0).
pub(super) fn solve_spring_rows(
    bodies: &mut [SolverBody],
    joint: &SpringJoint,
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
    let delta = joint.pivot_b - joint.pivot_a;
    let distance = delta.length3();
    let direction = if distance > 1e-8 {
        delta / distance
    } else {
        // Degenerate distance: use the body centers to pick a stable axis.
        let centers = bodies[b].position - bodies[a].position;
        let length = centers.length3();
        if length > 1e-8 {
            centers / length
        } else {
            Vec4::X
        }
    };
    let mass = linear_effective_mass(bodies, a, b, direction, joint.pivot_a, joint.pivot_b);
    if mass <= 1e-12 {
        return;
    }
    // Rate of distance change: (vB(pB) - vA(pA)) * direction.
    let relative = (bodies[b].velocity_at(joint.pivot_b) - bodies[a].velocity_at(joint.pivot_a))
        .dot3(direction);
    let error = distance - joint.rest_length;
    let bias = (error * bias_scale).clamp(-max_bias, max_bias);
    let lambda = -(bias + relative) / mass;
    let next = rows[0] + lambda;
    let impulse_delta = next - rows[0];
    rows[0] = next;
    if impulse_delta != 0.0 {
        let impulse = direction * impulse_delta;
        // +delta on B pulls it toward A when the spring is stretched.
        bodies[b].apply_impulse_at(joint.pivot_b, impulse);
        bodies[a].apply_impulse_at(joint.pivot_a, -impulse);
    }
}
