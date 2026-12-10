//! Row-axis helpers: index validation, normalization, deterministic
//! perpendicular bases, effective masses, angular impulse application and
//! angle wrapping.

use crate::base_math::{Vec4, Vec4Ext};
use crate::phys_solver::solver::{
    angular_impulse_vector, angular_mass, inertia_scalar, SolverBody,
};

pub(super) fn body_index(length: usize, index: usize) -> Result<usize, ()> {
    if index < length {
        Ok(index)
    } else {
        Err(())
    }
}

pub(super) fn normalized(direction: Vec4) -> Vec4 {
    let length = direction.length3();
    if length > 1e-10 {
        Vec4::from_xyz(
            direction.x / length,
            direction.y / length,
            direction.z / length,
        )
    } else {
        Vec4::X
    }
}

/// Two deterministic unit axes perpendicular to `axis`.
pub(super) fn perpendicular_axes(axis: Vec4) -> [Vec4; 2] {
    let helper = if axis.x.abs() < 0.9 { Vec4::X } else { Vec4::Y };
    let u = normalized(axis.cross3(helper));
    let v = axis.cross3(u);
    [u, v]
}

/// Inverse effective mass for a linear impulse pair at two pivot points:
/// each body contributes its inverse mass plus the angular term at its own
/// pivot arm.
pub(super) fn linear_effective_mass(
    bodies: &[SolverBody],
    body_a: usize,
    body_b: usize,
    axis: Vec4,
    pivot_a: Vec4,
    pivot_b: Vec4,
) -> f32 {
    bodies[body_a].inverse_mass
        + bodies[body_b].inverse_mass
        + angular_mass(&bodies[body_a], axis, pivot_a)
        + angular_mass(&bodies[body_b], axis, pivot_b)
}

/// Inverse effective mass for a pure angular impulse pair along `axis`.
pub(super) fn angular_effective_mass(
    bodies: &[SolverBody],
    body_a: usize,
    body_b: usize,
    axis: Vec4,
) -> f32 {
    inertia_term(&bodies[body_a], axis) + inertia_term(&bodies[body_b], axis)
}

pub(super) fn inertia_term(body: &SolverBody, axis: Vec4) -> f32 {
    inertia_scalar(body, axis)
}

/// Apply opposing angular impulses `axis * lambda` to the two bodies.
pub(super) fn apply_angular_impulse(
    bodies: &mut [SolverBody],
    body_a: usize,
    body_b: usize,
    axis: Vec4,
    lambda: f32,
) {
    bodies[body_a].apply_angular_impulse_scaled(axis, lambda);
    bodies[body_b].apply_angular_impulse_scaled(axis, -lambda);
}

impl SolverBody {
    /// Apply a pure angular impulse `direction * scale`.
    pub(crate) fn apply_angular_impulse_scaled(&mut self, direction: Vec4, scale: f32) {
        self.angular_velocity += angular_impulse_vector(self, direction) * scale;
    }
}

/// Wrap an angle into `(-pi, pi]`.
pub(super) fn wrap_angle(angle: f32) -> f32 {
    const TAU: f32 = core::f32::consts::TAU;
    let wrapped = angle.rem_euclid(TAU);
    if wrapped > core::f32::consts::PI {
        wrapped - TAU
    } else {
        wrapped
    }
}
