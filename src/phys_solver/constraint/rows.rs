//! Generic bilateral and unilateral linear/angular row kernels shared by every
//! joint. Row sign conventions and the warm-start half-space clamps are
//! documented on each kernel.

use crate::base_math::{Vec4, Vec4Ext};
use crate::phys_solver::solver::SolverBody;

use super::math::{
    angular_effective_mass, apply_angular_impulse, body_index, linear_effective_mass,
};

/// The world-axis basis used by bilateral linear rows (stable across steps,
/// which is what makes their cached impulses reusable).
pub(super) const LINEAR_AXES: [Vec4; 3] = [Vec4::X, Vec4::Y, Vec4::Z];

/// Pull the two world pivots together along each of `axes`, accumulating the
/// impulses into `rows` (one row per axis, applied as `+impulse` on A).
#[allow(clippy::too_many_arguments)]
pub(super) fn solve_linear_rows(
    bodies: &mut [SolverBody],
    body_a: usize,
    body_b: usize,
    pivot_a: Vec4,
    pivot_b: Vec4,
    axes: &[Vec4],
    rows: &mut [f32],
    bias_scale: f32,
    max_bias: f32,
) {
    let (Ok(a), Ok(b)) = (
        body_index(bodies.len(), body_a),
        body_index(bodies.len(), body_b),
    ) else {
        return;
    };
    if a == b {
        return;
    }
    let separation = pivot_a - pivot_b;
    for (axis, row) in axes.iter().zip(rows.iter_mut()) {
        let relative = bodies[a].velocity_at(pivot_a) - bodies[b].velocity_at(pivot_b);
        let mass = linear_effective_mass(bodies, a, b, *axis, pivot_a, pivot_b);
        if mass <= 1e-12 {
            continue;
        }
        // Constraint: relative velocity along the axis must equal
        // -(separation * bias_scale) so the pivots converge.
        let bias = (separation.dot3(*axis) * bias_scale).clamp(-max_bias, max_bias);
        let lambda = (-bias - relative.dot3(*axis)) / mass;
        let next = *row + lambda;
        let delta = next - *row;
        *row = next;
        if delta != 0.0 {
            let impulse = *axis * delta;
            bodies[a].apply_impulse_at(pivot_a, impulse);
            bodies[b].apply_impulse_at(pivot_b, -impulse);
        }
    }
}

/// Replay cached linear-row impulses (`+impulse` on A per row).
pub(super) fn warm_start_linear_rows(
    bodies: &mut [SolverBody],
    body_a: usize,
    body_b: usize,
    pivot_a: Vec4,
    pivot_b: Vec4,
    axes: &[Vec4],
    rows: &[f32],
) {
    let (Ok(a), Ok(b)) = (
        body_index(bodies.len(), body_a),
        body_index(bodies.len(), body_b),
    ) else {
        return;
    };
    if a == b {
        return;
    }
    for (axis, &impulse) in axes.iter().zip(rows.iter()) {
        if impulse != 0.0 {
            let vector = *axis * impulse;
            bodies[a].apply_impulse_at(pivot_a, vector);
            bodies[b].apply_impulse_at(pivot_b, -vector);
        }
    }
}

/// Unilateral linear limit along `axis`, accumulating into `row`.
///
/// `translation` grows with the relative velocity of A's pivot with respect to
/// B's pivot along the axis; a restoring impulse is applied only when the
/// translation is outside `[min_translation, max_translation]`, and never in
/// the direction that would increase the violation. Like a contact normal row
/// the accumulated impulse is clamped to the restoring half-space (`<= 0` past
/// the upper bound, `>= 0` past the lower bound), so a warm-started
/// overshooting impulse is pulled back instead of injecting energy. When the
/// range is respected the row is zeroed.
#[allow(clippy::too_many_arguments)]
pub(super) fn solve_unilateral_linear_row(
    bodies: &mut [SolverBody],
    body_a: usize,
    body_b: usize,
    pivot_a: Vec4,
    pivot_b: Vec4,
    axis: Vec4,
    translation: f32,
    min_translation: f32,
    max_translation: f32,
    row: &mut f32,
    bias_scale: f32,
    max_bias: f32,
) {
    let (Ok(a), Ok(b)) = (
        body_index(bodies.len(), body_a),
        body_index(bodies.len(), body_b),
    ) else {
        return;
    };
    if a == b {
        return;
    }
    let mass = linear_effective_mass(bodies, a, b, axis, pivot_a, pivot_b);
    if mass <= 1e-12 {
        *row = 0.0;
        return;
    }
    let relative = bodies[a].velocity_at(pivot_a) - bodies[b].velocity_at(pivot_b);
    let upper_violation = translation - max_translation;
    let lower_violation = min_translation - translation;
    let (target, clamp): (f32, fn(f32, f32) -> f32) = if upper_violation > 0.0 {
        // Restoring impulses are negative; the accumulated impulse stays <= 0.
        (
            -(upper_violation * bias_scale).clamp(0.0, max_bias),
            f32::min,
        )
    } else if lower_violation > 0.0 {
        (
            (lower_violation * bias_scale).clamp(0.0, max_bias),
            f32::max,
        )
    } else {
        *row = 0.0;
        return;
    };
    let lambda = (target - relative.dot3(axis)) / mass;
    let next = clamp(*row + lambda, 0.0);
    let delta = next - *row;
    *row = next;
    if delta != 0.0 {
        let impulse = axis * delta;
        bodies[a].apply_impulse_at(pivot_a, impulse);
        bodies[b].apply_impulse_at(pivot_b, -impulse);
    }
}

/// Replay a cached unilateral linear-row impulse (`+impulse` on A).
pub(super) fn warm_start_unilateral_linear_row(
    bodies: &mut [SolverBody],
    body_a: usize,
    body_b: usize,
    pivot_a: Vec4,
    pivot_b: Vec4,
    axis: Vec4,
    impulse: f32,
) {
    if impulse == 0.0 {
        return;
    }
    let (Ok(a), Ok(b)) = (
        body_index(bodies.len(), body_a),
        body_index(bodies.len(), body_b),
    ) else {
        return;
    };
    if a == b {
        return;
    }
    let vector = axis * impulse;
    bodies[a].apply_impulse_at(pivot_a, vector);
    bodies[b].apply_impulse_at(pivot_b, -vector);
}

/// Bilateral angular rows along `axes`: drive the relative angular velocity
/// of A w.r.t. B toward the axis-wise bias, accumulating into `rows`
/// (`+impulse` on A per row).
#[allow(clippy::too_many_arguments)]
pub(super) fn solve_angular_rows(
    bodies: &mut [SolverBody],
    body_a: usize,
    body_b: usize,
    error: Vec4,
    axes: &[Vec4],
    rows: &mut [f32],
    bias_scale: f32,
    max_bias: f32,
) {
    let (Ok(a), Ok(b)) = (
        body_index(bodies.len(), body_a),
        body_index(bodies.len(), body_b),
    ) else {
        return;
    };
    if a == b {
        return;
    }
    for (axis, row) in axes.iter().zip(rows.iter_mut()) {
        let relative = bodies[a].angular_velocity - bodies[b].angular_velocity;
        let mass = angular_effective_mass(bodies, a, b, *axis);
        if mass <= 1e-12 {
            continue;
        }
        let bias = (error.dot3(*axis) * bias_scale).clamp(-max_bias, max_bias);
        let lambda = (bias - relative.dot3(*axis)) / mass;
        let next = *row + lambda;
        let delta = next - *row;
        *row = next;
        if delta != 0.0 {
            apply_angular_impulse(bodies, a, b, *axis, delta);
        }
    }
}

/// Replay cached bilateral angular-row impulses (`+impulse` on A per row).
pub(super) fn warm_start_angular_rows(
    bodies: &mut [SolverBody],
    body_a: usize,
    body_b: usize,
    axes: &[Vec4],
    rows: &[f32],
) {
    let (Ok(a), Ok(b)) = (
        body_index(bodies.len(), body_a),
        body_index(bodies.len(), body_b),
    ) else {
        return;
    };
    if a == b {
        return;
    }
    for (axis, &impulse) in axes.iter().zip(rows.iter()) {
        if impulse != 0.0 {
            apply_angular_impulse(bodies, a, b, *axis, impulse);
        }
    }
}

/// Unilateral angular limit about `axis`, accumulating into `row` (applied as
/// `+impulse` on B): only push back when `angle` is outside
/// `[min_angle, max_angle]`.
///
/// The angle grows with the relative angular velocity of B about A along the
/// axis, so the upper bound drives that velocity negative and the lower bound
/// positive. Like a contact normal row the accumulated impulse is clamped to
/// the restoring half-space (`<= 0` past the upper bound, `>= 0` past the
/// lower bound), so a warm-started overshooting impulse is pulled back instead
/// of injecting energy. Inside the dead zone the row is zeroed.
#[allow(clippy::too_many_arguments)]
pub(super) fn solve_unilateral_angular_row(
    bodies: &mut [SolverBody],
    body_a: usize,
    body_b: usize,
    axis: Vec4,
    angle: f32,
    min_angle: f32,
    max_angle: f32,
    row: &mut f32,
    bias_scale: f32,
    max_bias: f32,
) {
    let (Ok(a), Ok(b)) = (
        body_index(bodies.len(), body_a),
        body_index(bodies.len(), body_b),
    ) else {
        return;
    };
    if a == b {
        return;
    }
    let mass = angular_effective_mass(bodies, a, b, axis);
    if mass <= 1e-12 {
        *row = 0.0;
        return;
    }
    // Relative velocity of B with respect to A along the axis: the angle grows
    // at this rate.
    let relative = (bodies[b].angular_velocity - bodies[a].angular_velocity).dot3(axis);

    let upper_violation = angle - max_angle;
    let lower_violation = min_angle - angle;
    let (target, clamp): (f32, fn(f32, f32) -> f32) = if upper_violation > 0.0 {
        // Past the upper bound: the restoring relative velocity is negative and
        // the accumulated impulse stays <= 0.
        (
            -(upper_violation * bias_scale).clamp(0.0, max_bias),
            f32::min,
        )
    } else if lower_violation > 0.0 {
        (
            (lower_violation * bias_scale).clamp(0.0, max_bias),
            f32::max,
        )
    } else {
        *row = 0.0;
        return;
    };

    let lambda = (target - relative) / mass;
    let next = clamp(*row + lambda, 0.0);
    let delta = next - *row;
    *row = next;
    if delta != 0.0 {
        apply_angular_impulse(bodies, b, a, axis, delta);
    }
}

/// Replay a cached unilateral angular-row impulse (`+impulse` on B).
pub(super) fn warm_start_unilateral_angular_row(
    bodies: &mut [SolverBody],
    body_a: usize,
    body_b: usize,
    axis: Vec4,
    impulse: f32,
) {
    if impulse == 0.0 {
        return;
    }
    let (Ok(a), Ok(b)) = (
        body_index(bodies.len(), body_a),
        body_index(bodies.len(), body_b),
    ) else {
        return;
    };
    if a == b {
        return;
    }
    apply_angular_impulse(bodies, b, a, axis, impulse);
}
