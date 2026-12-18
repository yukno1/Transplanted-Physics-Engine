//! Angular schema build (`hknpBuildJacobianFromAtoms.hxx` angular builders).
//!
//! P3c covers the angular atoms: `2dAng`, `Ang`, `3dAng`, `AngLimit`,
//! `TwistLimit` and `AngFriction`, emitting schemas 11/12/13/14/23.

use crate::base_math::{Mat3, Quat, QuatExt, Vec3, quat_normalize};
use crate::phys_solver::constraint_atom::atom::{
    AngAtom, AngFrictionAtom, AngLimitAtom, AtomStiffness, BodySpaceIndex, ConstraintAtom,
    Quaternion, REAL_PI, RotationMatrix3, ThreeDAngularAtom, Transform, TwistLimitAtom,
    TwoDAngularAtom, Vector4, to_range,
};
use crate::phys_solver::constraint_atom::info::{SchemaTotals, schema};
use crate::phys_solver::constraint_atom::schema::{
    Angular1DSchema, AngularFriction1DSchema, AngularLimits1DSchema, AngularUserTau1DSchema,
    SchemaStream, StableAngular3DSchema, TwoAngJacobian, build_angular_jacobian,
};

use super::dispatch::{BuildInput, column, skip_solver_results};

/// `hknp1dAngularBilateralConstraintUserTauBuildJacobian` — one angular row,
/// selecting `Angular1D` when either tau/damping factor is negative.
#[allow(clippy::too_many_arguments)]
fn build_angular_user_tau(
    input: &BuildInput,
    zero_error_axis_a: Vector4,
    perp_zero_error_axis_b: Vector4,
    constrained_dof: Vector4,
    tau: f32,
    damping: f32,
    out: &mut SchemaStream,
) {
    let mut jac = TwoAngJacobian::ZERO;
    build_angular_jacobian(
        input.body_a,
        input.body_b,
        constrained_dof,
        input.settings.damping,
        &mut jac,
    );
    let rhs = dot3(&zero_error_axis_a, &perp_zero_error_axis_b);
    jac.set_angular_rhs(-rhs * input.settings.rhs_factor);

    if tau < 0.0 || damping < 0.0 {
        let mut schema = Angular1DSchema::default();
        schema.init(jac);
        out.push(&schema);
    } else {
        let mut schema = AngularUserTau1DSchema::default();
        schema.init_1d_angular_user_tau(jac, tau, damping);
        out.push(&schema);
    }
}

/// `buildJacobianFrom2dAngAtom` — two rows that together lock all rotation
/// except around `free_rotation_axis`.
pub(crate) fn build_jacobian_from_2d_ang_atom(
    atom: &TwoDAngularAtom,
    base_a: &Transform,
    base_b: &Transform,
    input: &BuildInput,
    out: &mut SchemaStream,
) {
    let free = atom.free_rotation_axis;
    let perp1 = (free + 1) % 3;
    let perp2 = (free + 2) % 3;

    // SDK swaps which base rotation is "A" when the atom lives in body A's space.
    let (a_rot, b_rot) = if atom.body_space_index == BodySpaceIndex::BodyB {
        (&base_a.rotation, &base_b.rotation)
    } else {
        (&base_b.rotation, &base_a.rotation)
    };

    let zero = column(a_rot, free);
    let p1 = column(b_rot, perp1);
    let p2 = column(b_rot, perp2);
    let tau = input.settings.tau * atom.tau_factor;
    let damping = input.settings.damping * atom.damping_factor;

    build_angular_user_tau(input, zero, p1, p2, tau, damping, out);
    build_angular_user_tau(input, zero, p2, neg(p1), tau, damping, out);
}

/// `buildJacobianFromAngAtom` — 1/2/3 constrained axes.
pub(crate) fn build_jacobian_from_ang_atom(
    atom: &AngAtom,
    base_a: &Transform,
    base_b: &Transform,
    input: &BuildInput,
    out: &mut SchemaStream,
) {
    match atom.num_constrained_axes {
        1 => {
            let zero = column(&base_a.rotation, atom.constrained_axes[1]);
            let perp = column(&base_b.rotation, atom.constrained_axes[2]);
            let dof = cross3(&zero, &perp);
            build_angular_user_tau(
                input,
                zero,
                perp,
                dof,
                input.settings.tau * atom.tau_factor,
                input.settings.damping * atom.damping_factor,
                out,
            );
        }
        2 => {
            let tmp = TwoDAngularAtom {
                free_rotation_axis: atom.constrained_axes[2],
                tau_factor: atom.tau_factor,
                damping_factor: atom.damping_factor,
                ..TwoDAngularAtom::default()
            };
            build_jacobian_from_2d_ang_atom(&tmp, base_a, base_b, input, out);
        }
        _ => {
            // SDK quirk: this branch stores the factors directly, without
            // multiplying by the solver tau/damping.
            let tau = atom.tau_factor;
            let damping = atom.damping_factor;
            for &axis in atom
                .constrained_axes
                .iter()
                .take(atom.num_constrained_axes as usize)
            {
                let i = axis % 3;
                let dof = column(&base_a.rotation, i);
                let zero = column(&base_a.rotation, (i + 1) % 3);
                let perp = column(&base_b.rotation, (i + 2) % 3);
                build_angular_user_tau(input, zero, perp, dof, tau, damping, out);
            }
        }
    }
}

/// `buildJacobianFrom3dAngularAtom` — schema 23 (`hknpStableAngularSchema3d`).
pub(crate) fn build_jacobian_from_3d_angular_atom(
    atom: &ThreeDAngularAtom,
    base_a: &Transform,
    base_b: &Transform,
    input: &BuildInput,
    max_angular_impulse: f32,
    out: &mut SchemaStream,
) {
    let body_a = input.body_a;
    let body_b = input.body_b;

    let pivot_local_rot_a = body_a.core_from_world * mat3_from_rotation(&base_a.rotation);
    let pivot_local_rot_b = body_b.core_from_world * mat3_from_rotation(&base_b.rotation);
    let q_piv_a = quat_normalize(Quat::from_mat3(&pivot_local_rot_a));
    let q_piv_b = quat_normalize(Quat::from_mat3(&pivot_local_rot_b));

    let erp = input.settings.sub_step_inv_delta_time * (atom.tau_factor * input.settings.tau);
    let damping = atom.damping_factor * input.settings.damping;

    let core_q_world_a = to_glam_quat(body_a.core_q_world);
    let core_q_world_b = to_glam_quat(body_b.core_q_world);
    let p_a_old = core_q_world_a.inverse_mul_sdk(q_piv_a);
    let p_b_old = core_q_world_b.inverse_mul_sdk(q_piv_b);
    let old_pab = p_a_old.inverse_mul_sdk(p_b_old);

    let mut schema = StableAngular3DSchema::default();
    schema.set_pivots(from_glam_quat(q_piv_a), from_glam_quat(q_piv_b));
    schema.set_data(erp, max_angular_impulse, damping);
    schema.core_from_world_a = body_a.core_q_world;
    schema.core_from_world_b = body_b.core_q_world;
    schema.initial_ang_error = Vector4 {
        x: old_pab.x,
        y: old_pab.y,
        z: old_pab.z,
        w: old_pab.w,
    };
    schema.init_stable_angular_3d();
    out.push(&schema);
}

/// `_hk1dAngularLimitBuildJacobian` — shared by `AngLimit` and `TwistLimit`.
#[allow(clippy::too_many_arguments)]
fn build_angular_limit_row(
    input: &BuildInput,
    constrained_dof: Vector4,
    min: f32,
    max: f32,
    computed_angle: f32,
    stiffness: AtomStiffness,
    out: &mut SchemaStream,
) {
    let mut jac = TwoAngJacobian::ZERO;
    build_angular_jacobian(input.body_a, input.body_b, constrained_dof, 1.0, &mut jac);

    let f = -input.settings.sub_step_inv_delta_time;
    let min_rhs = min * f;
    let max_rhs = max * f;
    let rhs = computed_angle * f;
    jac.set_angular_rhs(rhs);

    let (tau, damping) = stiffness.converted_tau_damping_values(
        input.settings.tau,
        input.settings.damping,
        jac.eff_mass(),
        input.settings.sub_step_delta_time,
    );

    let mut schema = AngularLimits1DSchema::default();
    schema.init_1d_angular_limits(jac, min_rhs, max_rhs, tau, damping);
    out.push(&schema);
}

/// `buildJacobianFromAngLimitAtom` — schema 13, or a skipped solver result.
pub(crate) fn build_jacobian_from_ang_limit_atom(
    atom: &AngLimitAtom,
    base_a: &Transform,
    base_b: &Transform,
    input: &BuildInput,
    runtime_cursor: usize,
    out: &mut SchemaStream,
) {
    if atom.is_enabled == 0 {
        skip_solver_results(1, out);
        return;
    }

    // SDK quirk: `useDefaultBodySpace` selects between two identical
    // `baseBWfromC` branches; copy it verbatim.
    let constrained_dof = column(&base_b.rotation, atom.limit_axis);
    let cos_axis_b = column(&base_b.rotation, atom.cosine_axis);
    let sin_axis_a = column(&base_a.rotation, atom.cosine_axis);

    let sin_axis_b = cross3(&constrained_dof, &cos_axis_b);
    let sinx = dot3(&sin_axis_b, &sin_axis_a);
    let cosx = dot3(&cos_axis_b, &sin_axis_a);
    let mut angle = sinx.atan2(cosx);

    if let Some(runtime) = input.runtime {
        let last_angle = -runtime
            .get(runtime_cursor)
            .expect("runtime slice too short for AngLimit")
            .internal_solver_data;
        compute_screw_angle(last_angle, &mut angle);
    }

    build_angular_limit_row(
        input,
        constrained_dof,
        atom.min_angle,
        atom.max_angle,
        angle,
        atom.stiffness,
        out,
    );
}

/// `buildJacobianFromTwistLimitAtom` — schema 13, or a skipped solver result.
pub(crate) fn build_jacobian_from_twist_limit_atom(
    atom: &TwistLimitAtom,
    base_a: &Transform,
    base_b: &Transform,
    input: &BuildInput,
    out: &mut SchemaStream,
) {
    if atom.is_enabled == 0 {
        skip_solver_results(1, out);
        return;
    }

    let twist_a = column(&base_a.rotation, atom.twist_axis);
    let twist_b = column(&base_b.rotation, atom.twist_axis);
    let ref_a = column(&base_a.rotation, atom.ref_axis);
    let ref_b = column(&base_b.rotation, atom.ref_axis);

    let (axis, mut angle) = calc_relative_angle(twist_a, twist_b, ref_a, ref_b);
    let min = atom.get_min_limit();
    let max = atom.get_max_limit();
    angle = normalize_relative_angle(angle, min, max);

    build_angular_limit_row(input, axis, min, max, angle, atom.stiffness, out);
}

/// `buildJacobianFromAngFrictionAtom` — schema 14 per friction axis, or a
/// skipped solver-results block when disabled or un-torqued.
pub(crate) fn build_jacobian_from_ang_friction_atom(
    atom: &AngFrictionAtom,
    base_a: &Transform,
    _base_b: &Transform,
    input: &BuildInput,
    runtime_cursor: usize,
    out: &mut SchemaStream,
) {
    if atom.is_enabled == 0 || atom.max_friction_torque == 0.0 {
        debug_assert!(atom.num_solver_results() <= u8::MAX as i32);
        skip_solver_results(atom.num_solver_results() as u8, out);
        return;
    }

    debug_assert!(atom.first_friction_axis as usize + atom.num_friction_axes as usize <= 3);
    let results_per_row = schema::AngularFriction1D::RESULTS as usize;
    for i in 0..atom.num_friction_axes as usize {
        let dof = column(&base_a.rotation, atom.first_friction_axis + i as u8);
        let mut jac = TwoAngJacobian::ZERO;
        build_angular_jacobian(input.body_a, input.body_b, dof, 1.0, &mut jac);

        let internal = input
            .runtime
            .map(|runtime| {
                runtime
                    .get(runtime_cursor + i * results_per_row)
                    .expect("runtime slice too short for AngFriction")
                    .internal_solver_data
            })
            .unwrap_or(0.0);
        jac.set_angular_rhs(internal * input.settings.rhs_factor);

        let max_impulse = atom.max_friction_torque * input.settings.micro_step_delta_time;
        let mut schema = AngularFriction1DSchema::default();
        schema.init_1d_angular_friction(jac, max_impulse);
        schema.friction_index = i as u32;
        out.push(&schema);
    }
}

/// `computeScrewAngle` — unwrap the current angle so it stays within pi of the
/// previous step's angle (including whole turns).
fn compute_screw_angle(last_angle: f32, current_angle: &mut f32) {
    let max_limit = 10000.0 * REAL_PI;
    let clamped_last_angle = last_angle.clamp(-max_limit, max_limit);
    let diff = *current_angle - clamped_last_angle;
    let mut k = 0.0;
    let _ = to_range(diff, REAL_PI, &mut k);
    *current_angle -= k * (REAL_PI + REAL_PI);
}

/// `hknpInternalConstraintUtils_inlineCalcRelativeAngle` — returns the twist
/// axis (possibly average of A/B) and the relative angle.
fn calc_relative_angle(
    twist_a: Vector4,
    twist_b: Vector4,
    plane_a: Vector4,
    plane_b: Vector4,
) -> (Vector4, f32) {
    let mut twist_ws = Vector4 {
        x: twist_b.x + twist_a.x,
        y: twist_b.y + twist_a.y,
        z: twist_b.z + twist_a.z,
        w: twist_b.w + twist_a.w,
    };
    let len = (twist_ws.x * twist_ws.x + twist_ws.y * twist_ws.y + twist_ws.z * twist_ws.z).sqrt();
    if len > 1e-16 {
        let inv_len = 1.0 / len;
        // SDK divides all four lanes; rotation columns carry w = 0.
        twist_ws = Vector4 {
            x: twist_ws.x * inv_len,
            y: twist_ws.y * inv_len,
            z: twist_ws.z * inv_len,
            w: twist_ws.w * inv_len,
        };
    } else {
        twist_ws = twist_b;
    }

    let c0 = twist_ws;
    let c1 = cross3(&twist_ws, &plane_b);
    let c2 = cross3(&c1, &c0);
    let d1 = dot3(&c1, &plane_a);
    let d2 = dot3(&c2, &plane_a);
    let angle = d1.atan2(d2);
    (twist_ws, angle)
}

/// `hknpInternalConstraintUtils_inlineNormalizeRelativeAngle`.
fn normalize_relative_angle(angle_in: f32, min_angle: f32, max_angle: f32) -> f32 {
    let center = (min_angle + max_angle) * 0.5;
    let two_pi = REAL_PI + REAL_PI;
    let mut angle = angle_in;
    let above = angle > center + REAL_PI;
    let below = angle < center - REAL_PI;
    if above {
        angle -= two_pi;
    }
    if below {
        angle += two_pi;
    }
    angle
}

fn xyz(v: &Vector4) -> Vec3 {
    Vec3::new(v.x, v.y, v.z)
}

fn dot3(a: &Vector4, b: &Vector4) -> f32 {
    a.x * b.x + a.y * b.y + a.z * b.z
}

fn cross3(a: &Vector4, b: &Vector4) -> Vector4 {
    Vector4 {
        x: a.y * b.z - a.z * b.y,
        y: a.z * b.x - a.x * b.z,
        z: a.x * b.y - a.y * b.x,
        w: 0.0,
    }
}

fn neg(v: Vector4) -> Vector4 {
    Vector4 {
        x: -v.x,
        y: -v.y,
        z: -v.z,
        w: -v.w,
    }
}

fn mat3_from_rotation(rotation: &RotationMatrix3) -> Mat3 {
    Mat3::from_cols(
        xyz(&rotation.col0),
        xyz(&rotation.col1),
        xyz(&rotation.col2),
    )
}

fn to_glam_quat(q: Quaternion) -> Quat {
    Quat::from_xyzw(q.x, q.y, q.z, q.w)
}

fn from_glam_quat(q: Quat) -> Quaternion {
    Quaternion {
        x: q.x,
        y: q.y,
        z: q.z,
        w: q.w,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn screw_angle_unwraps_toward_the_last_angle() {
        let mut current = 0.1;
        compute_screw_angle(-(REAL_PI + 0.1), &mut current);
        assert!((current - (0.1 - 2.0 * REAL_PI)).abs() < 1e-5);
    }

    #[test]
    fn calc_relative_angle_falls_back_to_twist_b_for_opposite_axes() {
        let x = Vector4 {
            x: 1.0,
            y: 0.0,
            z: 0.0,
            w: 0.0,
        };
        let neg_x = Vector4 {
            x: -1.0,
            y: 0.0,
            z: 0.0,
            w: 0.0,
        };
        let y = Vector4 {
            x: 0.0,
            y: 1.0,
            z: 0.0,
            w: 0.0,
        };
        let (axis, angle) = calc_relative_angle(x, neg_x, y, y);
        assert!((axis.x + 1.0).abs() < 1e-6);
        assert!(axis.y.abs() < 1e-6 && axis.z.abs() < 1e-6);
        assert!(angle.abs() < 1e-6);
    }
}
