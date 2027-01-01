//! The single-constraint direct-solver tail build (schema 31).
//!
//! Ports `hknpSingleConstraintDirectSolverSchemaSetup` and its helpers from
//! `original/Physics/Source/Physics/Physics/Dynamics/Solver/ConstraintAtom/
//! hknpBuildSingleConstraintJacobian.cpp:22-541`.
//!
//! When the dispatch walk stops at the instance's atom-count limit
//! (`hknpConstraint::getNumNonDirectSolverAtoms`), the remaining atoms are
//! packed into ONE [`SingleConstraintDirectSolverSchema`] with up to six
//! lambdas instead of one row-schema per DOF. The `data::direct` support check
//! guarantees only the nine atom types handled below can reach the tail; every
//! other atom type panics (the C++ `HK_ASSERT(0xad45de87)` default case).
//!
//! # Determinism
//!
//! The tail math (atan2 / acos / sqrt / divisions, the `hkHalf16` truncating
//! stores) follows the C++ statement order exactly; no reassociation, no FMA
//! contraction. The lambda loop keeps the SDK's per-case write order so the
//! produced schema bytes are reproducible bit-for-bit.
//!
//! # Runtime capacity (plan decision #18 / R2, deferred to P7)
//!
//! The tail reserves six solver-result slots, which can exceed a small family
//! runtime (ball-and-socket 24 B, hinge 40 B, rotational 24 B). P4e does NOT
//! grow the runtime: the build only *advances* the returned cursor by six
//! slots and never writes tail result memory. An `ANG_LIMIT` last-angle read
//! whose slot lies beyond the runtime falls back to the C++
//! null-`m_constraintRuntime` branch (no screw unwrap) instead of panicking.

use crate::base_math::{Quat, QuatExt, Vec4, quat_normalize};
use crate::phys_solver::constraint_atom::atom::{
    Atom, AtomStiffness, BodySpaceIndex, Quaternion, REAL_HIGH, REAL_MAX, REAL_PI, StiffnessKind,
    Transform, Vector4,
};
use crate::phys_solver::constraint_atom::schema::{
    LambdaType, OneLinTwoAngJacobian, SchemaStream, SingleConstraintDirectSolverSchema,
    TwoAngJacobian, rotate_quat,
};

use super::angular::{calc_relative_angle, compute_screw_angle};
use super::dispatch::{BuildInput, add, column};
use super::stable::Stabilization;
use super::{cross3, dot3, from_glam_quat, mat3_from_rotation, neg, scale4, sub, to_glam_quat};

/// `hknpJacobianSchemaInfo::SingleConstraintDirectSolver::Results` — the six
/// lambda / solver-result slots of schema 31.
pub(crate) const DIRECT_SOLVER_RESULTS: usize = 6;

/// `hkReal(2.0) * HK_REAL_PI` (the `ANG_LIMIT` error clamp).
const TWO_PI: f32 = 2.0 * REAL_PI;

/// `hkMath::min2(a, b)` — `a < b ? a : b` (NaN propagates like the C++).
fn min2(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}

/// `hkVector4::_setRotatedDir(q, v)` — rotate `v` by `q` (`q·v·q⁻¹`).
fn rotated_dir(q: Quaternion, v: Vector4) -> Vector4 {
    rotate_quat(q, v)
}

/// `hkVector4::_setRotatedInverseDir(q, v)` — rotate by the conjugate (the
/// `stable.rs` ball-socket convention for `m_coreQworld`).
fn rotated_inverse_dir(q: Quaternion, v: Vector4) -> Vector4 {
    rotate_quat(
        Quaternion {
            x: -q.x,
            y: -q.y,
            z: -q.z,
            w: q.w,
        },
        v,
    )
}

/// `hkVector4::normalize<3>()` — divide xyz by the length (the C++ `setDiv<3>`
/// keeps the raw IEEE quotient; a zero length yields inf/NaN exactly as SSE).
fn normalize3(v: Vector4) -> Vector4 {
    let len = (v.x * v.x + v.y * v.y + v.z * v.z).sqrt();
    Vector4 {
        x: v.x / len,
        y: v.y / len,
        z: v.z / len,
        w: v.w,
    }
}

/// `base_math::Vec4` (a body COM) as an atom `Vector4`.
fn vec4_of(v: &Vec4) -> Vector4 {
    Vector4 {
        x: v.x,
        y: v.y,
        z: v.z,
        w: v.w,
    }
}

/// `setTauAndDamping` (`hknpBuildSingleConstraintJacobian.cpp:23-38`) —
/// negative factors keep the raw solver tau/damping (clamped to 1), otherwise
/// the factors scale them. Both paths write through the truncating `hkHalf16`
/// setters (T2).
fn set_tau_and_damping(
    schema: &mut SingleConstraintDirectSolverSchema,
    lambda_index: usize,
    in_tau: f32,
    in_damping: f32,
    tau_factor: f32,
    damp_factor: f32,
) {
    if tau_factor < 0.0 || damp_factor < 0.0 {
        schema.set_tau(lambda_index, min2(1.0, in_tau));
        schema.set_damp(lambda_index, min2(1.0, in_damping));
    } else {
        let new_tau = tau_factor * in_tau;
        let new_damping = damp_factor * in_damping;
        schema.set_tau(lambda_index, min2(1.0, new_tau));
        schema.set_damp(lambda_index, min2(1.0, new_damping));
    }
}

/// `processAngularHolonomics` (`hknpBuildSingleConstraintJacobian.cpp:41-63`) —
/// `nr_axis` `ANG_HOLONOMIC` lambdas whose axis indices were already packed by
/// `setAngularLambda`; the error is `-(zeroErrorAxisAinW · perpAxisToZeroAAxisBinW)`
/// read back through the compressed-info getters. (The C++ also computes an
/// unused `constrainedAxisBinW` here; it is dead and elided.)
#[allow(clippy::too_many_arguments)]
fn process_angular_holonomics(
    schema: &mut SingleConstraintDirectSolverSchema,
    lambda_index: &mut usize,
    nr_axis: usize,
    tau: f32,
    damping: f32,
    tau_factor: f32,
    damping_factor: f32,
    body_space: BodySpaceIndex,
) {
    let use_default_body_space = body_space == BodySpaceIndex::BodyB;
    for ii in 0..nr_axis {
        let li = *lambda_index + ii;
        schema.set_lambda_type(li, LambdaType::AngHolonomic);
        let zero_error_axis_a_in_l_index = schema.get_angular_axis_p1_index(li);
        let perp_axis_to_zero_a_axis_b_in_l_index = schema.get_angular_axis_p2_index(li);
        let zero_error_axis_a_in_w = column(
            if use_default_body_space {
                &schema.base_a_diff_com_a.rotation
            } else {
                &schema.base_b_diff_com_a.rotation
            },
            zero_error_axis_a_in_l_index,
        );
        let perp_axis_to_zero_a_axis_b_in_w = column(
            if use_default_body_space {
                &schema.base_b_diff_com_a.rotation
            } else {
                &schema.base_a_diff_com_a.rotation
            },
            perp_axis_to_zero_a_axis_b_in_l_index,
        );
        let error = -dot3(&zero_error_axis_a_in_w, &perp_axis_to_zero_a_axis_b_in_w);
        schema.set_error(li, error);
        set_tau_and_damping(schema, li, tau, damping, tau_factor, damping_factor);
    }
    *lambda_index += nr_axis;
}

/// `computeAngularTauDampingFromSpringStrengthDamping`
/// (`hknpBuildSingleConstraintJacobian.cpp:66-95`) — a spring/damper pair is
/// re-expressed as tau/damping *factors* through the pure-angular Jacobian
/// diagonal; tau/damping-factor stiffness passes the factors through.
fn compute_angular_tau_damping_factors(
    constrained_dof: Vector4,
    schema: &SingleConstraintDirectSolverSchema,
    input: &BuildInput,
    spring_params: AtomStiffness,
) -> (f32, f32) {
    if spring_params.kind == StiffnessKind::SpringDamper {
        let neg_dir_in_w = neg(&constrained_dof);
        let mut jac = TwoAngJacobian::ZERO;
        jac.angular[0] = rotated_inverse_dir(schema.core_q_world_a, constrained_dof);
        jac.angular[1] = rotated_inverse_dir(schema.core_q_world_b, neg_dir_in_w);
        let a = jac.angular_diag(input.body_a, input.body_b);
        // C++: `effectiveMass = 1; effectiveMass.div(a)` — the plain IEEE
        // quotient, followed by the stiffness' own reciprocal (HK_DIV_SET_ZERO).
        let effective_mass = 1.0 / a;
        let (tau_out, damping_out) = spring_params.converted_tau_damping_values(
            input.settings.tau,
            input.settings.damping,
            effective_mass,
            input.settings.sub_step_delta_time,
        );
        (
            tau_out / input.settings.tau,
            damping_out / input.settings.damping,
        )
    } else {
        spring_params.tau_and_damping_factors()
    }
}

/// `computeLinearAngularTauDampingFromSpringStrengthDamping`
/// (`hknpBuildSingleConstraintJacobian.cpp:98-140`) — the 1-linear-2-angular
/// variant used by `LIN_LIMIT`; the Jacobian is assembled by hand exactly as
/// the C++ does (including its `baseADiffComA.translation - comBdiffAinWorld`
/// body-B arm, copied verbatim).
fn compute_linear_angular_tau_damping_factors(
    constrained_dof: Vector4,
    schema: &SingleConstraintDirectSolverSchema,
    input: &BuildInput,
    spring_params: AtomStiffness,
) -> (f32, f32) {
    if spring_params.kind == StiffnessKind::SpringDamper {
        let mass_center_relative_a_in_w = schema.base_a_diff_com_a.translation;
        let mass_center_relative_b_in_w = sub(
            &schema.base_a_diff_com_a.translation,
            &schema.com_b_diff_a_in_world,
        );
        let cross0 = cross3(&mass_center_relative_a_in_w, &constrained_dof);
        let cross1 = cross3(&constrained_dof, &mass_center_relative_b_in_w);
        let mut jac = OneLinTwoAngJacobian::ZERO;
        jac.linear = constrained_dof;
        jac.angular[0] = rotated_dir(schema.core_q_world_a, cross0);
        jac.angular[1] = rotated_dir(schema.core_q_world_b, cross1);
        let a = jac.diag(input.body_a, input.body_b);
        let effective_mass = 1.0 / a;
        let (tau_out, damping_out) = spring_params.converted_tau_damping_values(
            input.settings.tau,
            input.settings.damping,
            effective_mass,
            input.settings.sub_step_delta_time,
        );
        (
            tau_out / input.settings.tau,
            damping_out / input.settings.damping,
        )
    } else {
        spring_params.tau_and_damping_factors()
    }
}

/// `hknpSingleConstraintDirectSolverSchemaSetup`
/// (`hknpBuildSingleConstraintJacobian.cpp:142-541`).
///
/// Builds the schema-31 tail for `tail_atoms` (the atoms the dispatch walk's
/// `atomCountLimit` left over), appends it to `out` and returns the advanced
/// runtime cursor (`out.m_constraintRuntime` after the C++'s
/// `Results * sizeof(hknpSolverResults)` bump — cursor only, no memory is
/// written; see the R2 module docs).
///
/// `base_a` / `base_b` are the *running* base transforms at the truncation
/// point, `arms` the stabilization state (`vLocalArmA/B`), and
/// `max_linear_impulse` / `max_angular_impulse` the dispatch's cached impulse
/// limits. `runtime_cursor` is the first solver-result slot the tail owns
/// (`out.m_constraintRuntime` at entry) — the `ANG_LIMIT` screw read indexes
/// `runtime_cursor + lambda_index` (R8).
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_single_constraint_direct_solver_schema(
    tail_atoms: &[Atom],
    base_a: &Transform,
    base_b: &Transform,
    input: &BuildInput,
    arms: &Stabilization,
    max_linear_impulse: f32,
    max_angular_impulse: f32,
    runtime_cursor: usize,
    out: &mut SchemaStream,
) -> usize {
    let mut schema = SingleConstraintDirectSolverSchema::default();
    schema.initialize_lambdas();

    // `setArms(vLocalArmA, vLocalArmB)` — the stabilization arms.
    schema.set_arms(arms.arm_a, arms.arm_b);

    let body_a = input.body_a;
    let body_b = input.body_b;

    // Pivot error `pivotB - pivotA` (four-lane subtract, as the C++).
    let diff_pivot_b_diff_pivot_a = sub(&base_b.translation, &base_a.translation);

    schema.base_a_diff_com_a = *base_a;
    schema.base_b_diff_com_a = *base_b;

    // `velB->getCenterOfMassDiffComA()` (velA's is zero by the shifted-world
    // convention) — the shifted body-B COM.
    schema.com_b_diff_a_in_world = vec4_of(&body_b.com);

    schema.core_q_world_a = body_a.core_q_world;
    schema.core_q_world_b = body_b.core_q_world;

    // Default upper limit for the applied impulses.
    schema.max_linear_impulse = min2(max_linear_impulse, REAL_HIGH);
    schema.max_angular_impulse = min2(max_angular_impulse, REAL_HIGH);

    let tau = input.settings.tau;
    let damping = input.settings.damping;

    let mut lambda_index = 0usize;
    for atom in tail_atoms {
        match atom {
            Atom::BallSocket(atom) => {
                schema.set_lambda_type(lambda_index, LambdaType::BallAndSocket);
                schema.set_lambda_type(lambda_index + 1, LambdaType::BallAndSocket);
                schema.set_lambda_type(lambda_index + 2, LambdaType::BallAndSocket);

                // Current error (C++: "copied from ball socket :-(") —
                // armB − armA + comB, same formula as the stable build.
                let d_a = rotated_inverse_dir(schema.core_q_world_a, schema.arm_vec_a);
                let d_b = rotated_inverse_dir(schema.core_q_world_b, schema.arm_vec_b);
                let arm_len_a = schema.get_arm_length_a();
                let arm_len_b = schema.get_arm_length_b();
                let v_arm_a = scale4(d_a, arm_len_a);
                let v_arm_b = scale4(d_b, arm_len_b);
                let new_error = add(&sub(&v_arm_b, &v_arm_a), &schema.com_b_diff_a_in_world);

                schema.set_error(lambda_index, new_error.x);
                schema.set_error(lambda_index + 1, new_error.y);
                schema.set_error(lambda_index + 2, new_error.z);

                for ii in 0..3 {
                    set_tau_and_damping(
                        &mut schema,
                        lambda_index + ii,
                        tau,
                        damping,
                        atom.tau_factor,
                        atom.damping_factor,
                    );
                }

                lambda_index += 3;
            }

            Atom::Lin(atom) => {
                let use_default_body_space = atom.body_space_index == BodySpaceIndex::BodyB;
                schema.set_lambda_type(lambda_index, LambdaType::LinHolonomic);
                schema.set_angular_lambda(
                    lambda_index,
                    atom.axis_index,
                    0,
                    if use_default_body_space { 0 } else { 1 },
                    0,
                );

                let constrained_dof = column(
                    if use_default_body_space {
                        &base_b.rotation
                    } else {
                        &base_a.rotation
                    },
                    atom.axis_index,
                );

                schema.set_error(
                    lambda_index,
                    dot3(&diff_pivot_b_diff_pivot_a, &constrained_dof),
                );
                set_tau_and_damping(
                    &mut schema,
                    lambda_index,
                    tau,
                    damping,
                    atom.tau_factor,
                    atom.damping_factor,
                );

                lambda_index += 1;
            }

            Atom::LinLimit(atom) => {
                let limits = [atom.min, atom.max];
                let use_default_body_space = atom.body_space_index == BodySpaceIndex::BodyB;
                let mut ii = 0usize;
                let mut error = 0.0f32;
                let mut generated = false;
                while ii < 2 {
                    // Only if the limit is not REAL_MAX.
                    if limits[ii].abs() < REAL_MAX {
                        schema.set_angular_lambda(
                            lambda_index,
                            atom.axis_index,
                            (atom.axis_index + 1) % 3,
                            if use_default_body_space { 0 } else { 1 },
                            ii as u8,
                        );
                        schema.set_lambda_type(lambda_index, LambdaType::LinLimit);
                        // Recompute the tau/damping factors with the Jacobian,
                        // if required.
                        let constrained_axis_in_w = column(
                            if use_default_body_space {
                                &schema.base_b_diff_com_a.rotation
                            } else {
                                &schema.base_a_diff_com_a.rotation
                            },
                            atom.axis_index,
                        );
                        let (tau_f_out, damping_f_out) = compute_linear_angular_tau_damping_factors(
                            constrained_axis_in_w,
                            &schema,
                            input,
                            atom.stiffness,
                        );
                        set_tau_and_damping(
                            &mut schema,
                            lambda_index,
                            tau,
                            damping,
                            tau_f_out,
                            damping_f_out,
                        );
                        error = -dot3(&diff_pivot_b_diff_pivot_a, &constrained_axis_in_w);
                        let error_s = limits[ii] - error;
                        schema.set_error(lambda_index, error_s);
                        lambda_index += 1;
                        generated = true;
                        break;
                    }
                    ii += 1;
                }
                // Add the second component if present (C++: loop-exit `ii`,
                // then `ii++`; `ii == 1` means the *min* limit generated the
                // lambda and the max limit is finite too).
                if !generated {
                    ii = 2;
                }
                ii += 1;
                if ii == 1 && limits[ii].abs() < REAL_MAX {
                    let error_s = limits[1] - error;
                    schema.set_second_error(lambda_index - 1, error_s);
                    schema.set_has_second_rhs(lambda_index - 1);
                }
            }

            Atom::TwoDAngular(atom) => {
                let use_default_body_space = atom.body_space_index == BodySpaceIndex::BodyB;
                let free = atom.free_rotation_axis;
                let flip = if use_default_body_space { 0 } else { 1 };
                schema.set_angular_lambda(lambda_index, (free + 1) % 3, free, (free + 2) % 3, flip);
                schema.set_angular_lambda(
                    lambda_index + 1,
                    (free + 2) % 3,
                    free,
                    (free + 1) % 3,
                    flip,
                );
                // Compute the current angular errors.
                process_angular_holonomics(
                    &mut schema,
                    &mut lambda_index,
                    2,
                    tau,
                    damping,
                    atom.tau_factor,
                    atom.damping_factor,
                    atom.body_space_index,
                );
                // Need to flip the error here, for stable axis.
                let first = lambda_index - 2;
                schema.set_error(first, -schema.get_error(first));
            }

            Atom::Ang(atom) => {
                let nr_axis = atom.num_constrained_axes;
                if nr_axis == 1 {
                    let c = atom.constrained_axes;
                    schema.set_angular_lambda(lambda_index, c[0], c[2], c[1], 0);
                    set_tau_and_damping(
                        &mut schema,
                        lambda_index,
                        tau,
                        damping,
                        atom.tau_factor,
                        atom.damping_factor,
                    );
                    // (The C++ also computes an unused `constrainedAxisBinW`
                    // cross product here; it is dead and elided.)
                    let zero_error_axis_a_in_w = column(&schema.base_a_diff_com_a.rotation, c[1]);
                    let perp_axis_to_zero_a_axis_b_in_w =
                        column(&schema.base_b_diff_com_a.rotation, c[2]);
                    let error = -dot3(&zero_error_axis_a_in_w, &perp_axis_to_zero_a_axis_b_in_w);
                    schema.set_error(lambda_index, error);
                    schema.set_lambda_type(lambda_index, LambdaType::AngHolonomic);
                    lambda_index += 1;
                } else if nr_axis == 2 {
                    let c2 = atom.constrained_axes[2];
                    schema.set_angular_lambda(lambda_index, (c2 + 1) % 3, c2, (c2 + 2) % 3, 0);
                    schema.set_angular_lambda(lambda_index + 1, (c2 + 2) % 3, c2, (c2 + 1) % 3, 0);
                    process_angular_holonomics(
                        &mut schema,
                        &mut lambda_index,
                        nr_axis as usize,
                        tau,
                        damping,
                        atom.tau_factor,
                        atom.damping_factor,
                        BodySpaceIndex::BodyB,
                    );
                    // Need to flip the error here, for stable axis.
                    let first = lambda_index - 2;
                    schema.set_error(first, -schema.get_error(first));
                } else if nr_axis > 2 {
                    // Fixed angular.
                    for (i, &c) in atom.constrained_axes.iter().enumerate() {
                        schema.set_angular_lambda(lambda_index + i, c, (c + 1) % 3, (c + 2) % 3, 0);
                    }
                    // Compute the current angular errors.
                    process_angular_holonomics(
                        &mut schema,
                        &mut lambda_index,
                        nr_axis as usize,
                        tau,
                        damping,
                        atom.tau_factor,
                        atom.damping_factor,
                        BodySpaceIndex::BodyB,
                    );
                }
                // nr_axis == 0: the C++ `if (nrAxis > 0)` guard emits nothing.
            }

            Atom::ThreeDAngular(atom) => {
                schema.set_lambda_type(lambda_index, LambdaType::Ang3DHolonomic);
                schema.set_lambda_type(lambda_index + 1, LambdaType::Ang3DHolonomic);
                schema.set_lambda_type(lambda_index + 2, LambdaType::Ang3DHolonomic);

                let core_from_world_a = body_a.core_from_world;
                let core_from_world_b = body_b.core_from_world;

                // Compute the constraint operator.
                let pivot_local_rot_a = core_from_world_a * mat3_from_rotation(&base_a.rotation);
                let pivot_local_rot_b = core_from_world_b * mat3_from_rotation(&base_b.rotation);

                let q_piv_a = quat_normalize(Quat::from_mat3(&pivot_local_rot_a));
                let q_piv_b = quat_normalize(Quat::from_mat3(&pivot_local_rot_b));
                schema.set_pivot_orientations(from_glam_quat(q_piv_a), from_glam_quat(q_piv_b));

                let p_a_old = to_glam_quat(schema.core_q_world_a).inverse_mul_sdk(q_piv_a);
                let p_b_old = to_glam_quat(schema.core_q_world_b).inverse_mul_sdk(q_piv_b);
                let old_pab = p_a_old.inverse_mul_sdk(p_b_old);

                schema.set_error(lambda_index, old_pab.x);
                schema.set_error(lambda_index + 1, old_pab.y);
                schema.set_error(lambda_index + 2, old_pab.z);

                for i in 0..3 {
                    set_tau_and_damping(
                        &mut schema,
                        lambda_index + i,
                        tau,
                        damping,
                        atom.tau_factor,
                        atom.damping_factor,
                    );
                }
                lambda_index += 3;
            }

            Atom::AngLimit(atom) => {
                // Only if the atom is enabled.
                if atom.is_enabled != 0 {
                    let limits = [atom.min_angle, atom.max_angle];
                    let use_default_body_space = atom.body_space_index == BodySpaceIndex::BodyB;

                    let mut current_angle = 0.0f32;
                    let mut ii = 0usize;
                    let mut generated = false;
                    while ii < 2 {
                        // Only if the limit is less than HK_REAL_HIGH.
                        let abs_limit = limits[ii].abs();
                        if abs_limit < REAL_HIGH {
                            schema.set_angular_lambda(
                                lambda_index,
                                atom.limit_axis,
                                atom.cosine_axis,
                                if use_default_body_space { 0 } else { 1 },
                                ii as u8,
                            );
                            schema.set_lambda_type(lambda_index, LambdaType::AngLimit);

                            // Recompute the tau/damping factors with the
                            // Jacobian, if required.
                            let constrained_axis_in_w = column(
                                if use_default_body_space {
                                    &schema.base_b_diff_com_a.rotation
                                } else {
                                    &schema.base_a_diff_com_a.rotation
                                },
                                atom.limit_axis,
                            );
                            let (tau_f_out, damping_f_out) = compute_angular_tau_damping_factors(
                                constrained_axis_in_w,
                                &schema,
                                input,
                                atom.stiffness,
                            );
                            set_tau_and_damping(
                                &mut schema,
                                lambda_index,
                                tau,
                                damping,
                                tau_f_out,
                                damping_f_out,
                            );

                            let cos_axis = schema.get_angular_axis_p1_index(lambda_index);
                            let sin_axis_a_in_w =
                                column(&schema.base_a_diff_com_a.rotation, cos_axis);
                            let cos_axis_b_in_w =
                                column(&schema.base_b_diff_com_a.rotation, cos_axis);
                            // The third axis needs a cross product: the sign of
                            // the last column is unknown.
                            let sin_axis_b_in_w = cross3(&constrained_axis_in_w, &cos_axis_b_in_w);
                            let sinx = dot3(&sin_axis_b_in_w, &sin_axis_a_in_w);
                            let cosx = dot3(&cos_axis_b_in_w, &sin_axis_a_in_w);
                            current_angle = sinx.atan2(cosx);

                            // Screw functionality (R8): the previous frame's
                            // angle lives at `runtime[cursor + lambdaIndex]`.
                            // R2 (plan decision #18): a slot beyond a small
                            // family runtime (or no runtime at all) falls back
                            // to the C++ null-`m_constraintRuntime` branch —
                            // no unwrap, no panic; the runtime is not grown
                            // until P7.
                            if let Some(runtime) = input.runtime {
                                if let Some(last) =
                                    runtime.solver_results(runtime_cursor + lambda_index)
                                {
                                    // C++: `-1.0f * ...m_internalSolverData`.
                                    let last_angle_in_runtime = -last.internal_solver_data;
                                    compute_screw_angle(last_angle_in_runtime, &mut current_angle);
                                }
                            }

                            // Store the current angle for the screw
                            // functionality (`m_internalSolverData` is
                            // updated in `exportImpl`).
                            schema.set_current_rhs(lambda_index, current_angle);
                            let mut error = limits[ii] - current_angle;
                            // Assumption: in one frame a limit higher than 2*pi
                            // cannot be violated; clamp to avoid numerical
                            // problems.
                            error = error.clamp(-TWO_PI, TWO_PI);
                            schema.set_error(lambda_index, error);
                            lambda_index += 1;
                            generated = true;
                            break;
                        }
                        ii += 1;
                    }
                    // Add the second component if present.
                    if !generated {
                        ii = 2;
                    }
                    ii += 1;
                    if ii == 1 {
                        let abs_limit = limits[1].abs();
                        if abs_limit < REAL_HIGH {
                            let error = limits[1] - current_angle;
                            // Assumption: in one frame a limit higher than
                            // 2*pi cannot be violated.
                            if error.abs() < TWO_PI {
                                schema.set_second_error(lambda_index - 1, error);
                                schema.set_has_second_rhs(lambda_index - 1);
                            }
                        }
                    }
                }
            }

            Atom::TwistLimit(atom) => {
                // Only when this is enabled.
                if atom.is_enabled != 0 {
                    let limits = [atom.get_min_limit(), atom.get_max_limit()];
                    // "this value will not be used just if it is reset before"
                    let mut computed_angle = 0.0f32;
                    let mut ii = 0usize;
                    let mut generated = false;
                    while ii < 2 {
                        // Only if the limit is less than PI.
                        if limits[ii].abs() < REAL_PI {
                            schema.set_angular_lambda(
                                lambda_index,
                                atom.twist_axis,
                                atom.ref_axis,
                                0,
                                ii as u8,
                            );
                            schema.set_lambda_type(lambda_index, LambdaType::TwistLimit);
                            // Here we call the same function as from the
                            // iterative solver (the C++ `tauMax` out-parameter
                            // is unused here).
                            let (constrained_dof, angle) = calc_relative_angle(
                                column(&schema.base_a_diff_com_a.rotation, atom.twist_axis),
                                column(&schema.base_b_diff_com_a.rotation, atom.twist_axis),
                                column(&schema.base_a_diff_com_a.rotation, atom.ref_axis),
                                column(&schema.base_b_diff_com_a.rotation, atom.ref_axis),
                            );
                            computed_angle = angle;
                            // Recompute the tau/damping factors with the
                            // Jacobian, if required.
                            let (tau_f_out, damping_f_out) = compute_angular_tau_damping_factors(
                                constrained_dof,
                                &schema,
                                input,
                                atom.stiffness,
                            );
                            set_tau_and_damping(
                                &mut schema,
                                lambda_index,
                                tau,
                                damping,
                                tau_f_out,
                                damping_f_out,
                            );
                            let error = limits[ii] - computed_angle;
                            schema.set_error(lambda_index, error);
                            lambda_index += 1;
                            generated = true;
                            break;
                        }
                        ii += 1;
                    }
                    // Add the second component if present.
                    if !generated {
                        ii = 2;
                    }
                    ii += 1;
                    if ii == 1 && limits[ii].abs() < REAL_PI {
                        let error = limits[1] - computed_angle;
                        schema.set_second_error(lambda_index - 1, error);
                        schema.set_has_second_rhs(lambda_index - 1);
                    }
                }
            }

            Atom::ConeLimit(atom) => {
                if atom.is_enabled != 0 {
                    let limits = [atom.get_min_angle(), atom.get_max_angle()];
                    // "this value will not be used just if it is reset before"
                    let mut computed_angle = 0.0f32;
                    let mut ii = 0usize;
                    let mut generated = false;
                    while ii < 2 {
                        // Only if the limit is less or equal PI (the first
                        // limit must be positive; a negative one disables it).
                        if limits[ii].abs() <= REAL_PI && (ii == 1 || limits[ii] >= 0.0) {
                            schema.set_angular_lambda(
                                lambda_index,
                                atom.twist_axis_in_a,
                                atom.ref_axis_in_b,
                                0,
                                ii as u8,
                            );
                            schema.set_lambda_type(lambda_index, LambdaType::ConeLimit);

                            let ref_axis_b_in_w =
                                column(&schema.base_b_diff_com_a.rotation, atom.ref_axis_in_b);
                            // (The C++ also computes `refPerpAxisBinW`, used
                            // only by a commented-out angle variant; elided.)
                            let twist_a_in_w =
                                column(&schema.base_a_diff_com_a.rotation, atom.twist_axis_in_a);
                            let cos_angle = dot3(&twist_a_in_w, &ref_axis_b_in_w);
                            // `hkVector4Util::aCos` (the `quadAcos` SIMD
                            // polynomial); the repo-wide convention for the
                            // cone angle is the clamped `f32::acos` (see the
                            // world-space cone code), kept here.
                            computed_angle = cos_angle.clamp(-1.0, 1.0).acos();
                            let (tau_f_out, damping_f_out) = {
                                let constraint_axis_b_in_w =
                                    normalize3(cross3(&ref_axis_b_in_w, &twist_a_in_w));
                                // Recompute the tau/damping factors with the
                                // Jacobian, if required.
                                compute_angular_tau_damping_factors(
                                    constraint_axis_b_in_w,
                                    &schema,
                                    input,
                                    atom.stiffness,
                                )
                            };
                            set_tau_and_damping(
                                &mut schema,
                                lambda_index,
                                tau,
                                damping,
                                tau_f_out,
                                damping_f_out,
                            );
                            let error = limits[ii] - computed_angle;
                            schema.set_error(lambda_index, error);
                            lambda_index += 1;
                            generated = true;
                            break;
                        }
                        ii += 1;
                    }
                    // Add the second component if present.
                    if !generated {
                        ii = 2;
                    }
                    ii += 1;
                    if ii == 1 && limits[ii].abs() <= REAL_PI {
                        let error = limits[1] - computed_angle;
                        schema.set_second_error(lambda_index - 1, error);
                        schema.set_has_second_rhs(lambda_index - 1);
                    }
                }
            }

            // The C++ default case: `HK_ASSERT(0xad45de87, "Illegal atom type
            // in the direct constraint solver")`. Unreachable through the
            // public pipeline: `data::direct::is_supported_by_direct_solver`
            // rejects every other atom type before a skip count is ever set.
            other => panic!(
                "illegal atom type {:?} in the direct constraint solver tail",
                other.atom_type()
            ),
        }
    }

    // `HK_ASSERT(0xf033ad44)` — at most the six lambda slots.
    assert!(
        lambda_index <= DIRECT_SOLVER_RESULTS,
        "the direct solver tail generated {lambda_index} lambdas, exceeding the {} slots",
        DIRECT_SOLVER_RESULTS
    );

    // The schema type is written LAST (the C++ `initSingleConstraintSolverSchema`
    // runs after the stream pointer already advanced past the schema).
    schema.init_single_constraint_solver();
    out.push(&schema);

    // `out.m_constraintRuntime += Results * sizeof(hknpSolverResults)` — the
    // cursor advances unconditionally by the six reserved slots; no tail
    // result memory is written during build (R2 / plan decision #18).
    runtime_cursor + DIRECT_SOLVER_RESULTS
}

#[cfg(test)]
mod tests {
    #![allow(clippy::arc_with_non_send_sync)] // families are single-threaded here

    use super::*;
    use crate::base_math::{Mat3, Vec4};
    use crate::phys_solver::constraint_atom::atom::{
        AngLimitAtom, Atom, BallSocketAtom, BodySpaceIndex, LinAtom, LinLimitAtom, Quaternion,
        REAL_HIGH, REAL_MAX, REAL_PI, SetLocalTranslationsAtom, SetupStabilizationAtom,
        ThreeDAngularAtom, Transform, Vector4,
    };
    use crate::phys_solver::constraint_atom::build::angular::compute_screw_angle;
    use crate::phys_solver::constraint_atom::build::dispatch::{
        BoundMotors, BuildInput, InstanceRuntime, build_jacobian_from_atoms,
    };
    use crate::phys_solver::constraint_atom::build::stable::Stabilization;
    use crate::phys_solver::constraint_atom::data::ball_and_socket::BallAndSocketConstraintData;
    use crate::phys_solver::constraint_atom::data::clearance::LinearClearanceConstraintData;
    use crate::phys_solver::constraint_atom::data::fixed::FixedConstraintData;
    use crate::phys_solver::constraint_atom::data::hinge::HingeConstraintData;
    use crate::phys_solver::constraint_atom::data::limited_hinge::LimitedHingeConstraintData;
    use crate::phys_solver::constraint_atom::data::prismatic::PrismaticConstraintData;
    use crate::phys_solver::constraint_atom::data::ragdoll::RagdollConstraintData;
    use crate::phys_solver::constraint_atom::data::rotational::RotationalConstraintData;
    use crate::phys_solver::constraint_atom::data::six_dof::{
        AxisIdentifier, AxisMode, SixDofConstraintData,
    };
    use crate::phys_solver::constraint_atom::data::{
        CloneMode, ConstraintData, ConstraintInfo, SolverResults,
    };
    use crate::phys_solver::constraint_atom::instance::ConstraintInstance;
    use crate::phys_solver::constraint_atom::schema::{
        HEADER_BLOCK_SIZE, JacobianHeaderSchema, JacobianSchema, LambdaType, SchemaStream,
        SchemaType, SingleConstraintDirectSolverSchema, schema_size,
    };
    use crate::phys_solver::constraint_atom::solver::body::{
        AtomSolverBody, AtomSolverBodyType, SolverBodyState,
    };
    use crate::phys_solver::constraint_atom::solver::iterate::{SolverStep, iterate_constraint};
    use crate::phys_solver::constraint_atom::solver::setup::setup_constraint;
    use crate::phys_solver::constraint_atom::solver_info::AtomSolverSettings;
    use core::cell::Cell;
    use std::sync::Arc;

    const DIRECT: SchemaType = SchemaType::SingleConstraintDirectSolver;
    const DIRECT_SIZE: usize = 320;

    fn settings() -> AtomSolverSettings {
        AtomSolverSettings {
            sub_step_delta_time: 1.0 / 60.0,
            micro_step_delta_time: 1.0 / 240.0,
            sub_step_inv_delta_time: 60.0,
            frame_delta_time: 1.0 / 30.0,
            frame_inv_delta_time: 30.0,
            inv_num_steps: 0.5,
            inv_num_steps_times_micro_steps: 0.125,
            tau: 0.8,
            damping: 0.9,
            rhs_factor: 1.0,
            friction_rhs_factor: 1.0,
        }
    }

    fn body(inv: [f32; 4], com: [f32; 3]) -> AtomSolverBody {
        AtomSolverBody {
            body_type: AtomSolverBodyType::RigidBody,
            gravity_factor: 1.0,
            inverse_inertia_mass: Vec4::new(inv[0], inv[1], inv[2], inv[3]),
            linear_velocity: Vec4::ZERO,
            angular_velocity: Vec4::ZERO,
            com: Vec4::new(com[0], com[1], com[2], 0.0),
            core_from_world: Mat3::IDENTITY,
            core_q_world: Quaternion::IDENTITY,
        }
    }

    fn input<'a>(
        settings: &'a AtomSolverSettings,
        a: &'a AtomSolverBody,
        b: &'a AtomSolverBody,
    ) -> BuildInput<'a> {
        BuildInput {
            settings,
            body_a: a,
            body_b: b,
            base_a_diff_com_a: Transform::IDENTITY,
            base_b_diff_com_a: Transform::IDENTITY,
            runtime: None,
            motors: BoundMotors::default(),
            com_a_in_world: Vector4::ZERO,
            bridge: None,
        }
    }

    fn cells(n: usize) -> Vec<Cell<u8>> {
        (0..n).map(|_| Cell::new(0)).collect()
    }

    // ---- direct tail builder unit tests -----------------------------------

    /// Build only the tail (limit 0 → every atom goes direct) over `atoms`.
    fn build_tail(
        atoms: &[Atom],
        input: &BuildInput,
        arms: &Stabilization,
        max_lin: f32,
        max_ang: f32,
        cursor: usize,
        out: &mut SchemaStream,
    ) -> usize {
        build_single_constraint_direct_solver_schema(
            atoms,
            &input.base_a_diff_com_a,
            &input.base_b_diff_com_a,
            input,
            arms,
            max_lin,
            max_ang,
            cursor,
            out,
        )
    }

    #[test]
    fn ball_socket_tail_error_and_uninitialized_lambdas() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 1.0, 0.0]);
        let inp = input(&s, &a, &b);
        let mut out = SchemaStream::new();
        let arms = Stabilization::default();
        let cursor = build_tail(
            &[Atom::BallSocket(BallSocketAtom::default())],
            &inp,
            &arms,
            REAL_MAX,
            REAL_MAX,
            0,
            &mut out,
        );

        assert_eq!(cursor, DIRECT_SOLVER_RESULTS, "cursor +6 slots");
        assert_eq!(out.len(), DIRECT_SIZE);
        let sc = out.get::<SingleConstraintDirectSolverSchema>(0);
        assert_eq!(sc.get_type(), DIRECT);
        // error = armB − armA + comB, arms zero ⇒ comB = (0,1,0).
        assert!((sc.get_error(0) - 0.0).abs() < 1e-6);
        assert!((sc.get_error(1) - 1.0).abs() < 1e-6);
        assert!((sc.get_error(2) - 0.0).abs() < 1e-6);
        for i in 0..3 {
            assert_eq!(sc.get_lambda_type(i), LambdaType::BallAndSocket);
        }
        // maxImpulse clamps to HK_REAL_HIGH.
        assert_eq!(sc.max_linear_impulse, REAL_HIGH);
        assert_eq!(sc.max_angular_impulse, REAL_HIGH);
        // Unused slots keep the initializeLambdas sentinel tau = bf16(-1).
        for i in 3..6 {
            assert_eq!(sc.get_lambda_type(i), LambdaType::NotInitialized);
            assert_eq!(sc.lambda_infos[i].tau, 0xBF80);
            assert_eq!(sc.lambda_infos[i].damping, 0xBF80);
        }
    }

    #[test]
    fn max_impulse_below_high_is_preserved() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let inp = input(&s, &a, &b);
        let mut out = SchemaStream::new();
        build_tail(
            &[Atom::BallSocket(BallSocketAtom::default())],
            &inp,
            &Stabilization::default(),
            12.5,
            7.25,
            0,
            &mut out,
        );
        let sc = out.get::<SingleConstraintDirectSolverSchema>(0);
        assert_eq!(sc.max_linear_impulse, 12.5);
        assert_eq!(sc.max_angular_impulse, 7.25);
    }

    #[test]
    fn set_tau_and_damping_negative_vs_positive_factor() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let inp = input(&s, &a, &b);

        // Negative tau factor ⇒ raw solver tau/damping (min2 with 1).
        let mut out = SchemaStream::new();
        build_tail(
            &[Atom::BallSocket(BallSocketAtom {
                tau_factor: -1.0,
                damping_factor: 1.0,
                ..BallSocketAtom::default()
            })],
            &inp,
            &Stabilization::default(),
            REAL_MAX,
            REAL_MAX,
            0,
            &mut out,
        );
        let sc = out.get::<SingleConstraintDirectSolverSchema>(0);
        assert!((sc.get_tau(0) - 0.8).abs() < 0.01, "neg-factor tau");
        assert!((sc.get_damp(0) - 0.9).abs() < 0.01, "neg-factor damp");

        // Positive factor 0.5 ⇒ factor * solver tau, then min2 with 1.
        let mut out = SchemaStream::new();
        build_tail(
            &[Atom::BallSocket(BallSocketAtom {
                tau_factor: 0.5,
                damping_factor: 0.5,
                ..BallSocketAtom::default()
            })],
            &inp,
            &Stabilization::default(),
            REAL_MAX,
            REAL_MAX,
            0,
            &mut out,
        );
        let sc = out.get::<SingleConstraintDirectSolverSchema>(0);
        assert!((sc.get_tau(0) - 0.4).abs() < 0.01, "pos-factor tau");
        assert!((sc.get_damp(0) - 0.45).abs() < 0.01, "pos-factor damp");
    }

    #[test]
    fn lin_body_space_index_selects_the_flip_bit() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let inp = input(&s, &a, &b);
        let mut out = SchemaStream::new();
        build_tail(
            &[
                Atom::Lin(LinAtom {
                    axis_index: 0,
                    body_space_index: BodySpaceIndex::BodyB,
                    ..LinAtom::default()
                }),
                Atom::Lin(LinAtom {
                    axis_index: 1,
                    body_space_index: BodySpaceIndex::BodyA,
                    ..LinAtom::default()
                }),
            ],
            &inp,
            &Stabilization::default(),
            REAL_MAX,
            REAL_MAX,
            0,
            &mut out,
        );
        let sc = out.get::<SingleConstraintDirectSolverSchema>(0);
        assert_eq!(sc.get_lambda_type(0), LambdaType::LinHolonomic);
        assert_eq!(sc.get_lambda_type(1), LambdaType::LinHolonomic);
        // The C++ LIN case packs the body-space choice into axisP2 (the flip
        // sign is always 0 here): BODY_B_SPACE ⇒ axisP2 0, BODY_A_SPACE ⇒ 1.
        assert_eq!(sc.get_angular_is_sign_flipped(0), 0);
        assert_eq!(sc.get_angular_is_sign_flipped(1), 0);
        assert_eq!(sc.get_angular_axis_index(0), 0);
        assert_eq!(sc.get_angular_axis_index(1), 1);
        assert_eq!(sc.get_angular_axis_p2_index(0), 0);
        assert_eq!(sc.get_angular_axis_p2_index(1), 1);
    }

    #[test]
    fn lin_limit_second_rhs_and_infinite_limit_skip() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let inp = input(&s, &a, &b);

        // Finite min and max ⇒ one lambda with a second RHS.
        let mut out = SchemaStream::new();
        build_tail(
            &[Atom::LinLimit(LinLimitAtom {
                axis_index: 0,
                min: -0.5,
                max: 0.25,
                ..LinLimitAtom::default()
            })],
            &inp,
            &Stabilization::default(),
            REAL_MAX,
            REAL_MAX,
            0,
            &mut out,
        );
        let sc = out.get::<SingleConstraintDirectSolverSchema>(0);
        assert_eq!(sc.get_lambda_type(0), LambdaType::LinLimit);
        assert_eq!(sc.get_has_second_rhs(0), 1);
        assert!(sc.is_limit_lambda(0));

        // Both limits REAL_MAX ⇒ no lambda (the direct solver skips them).
        let mut out = SchemaStream::new();
        let cursor = build_tail(
            &[Atom::LinLimit(LinLimitAtom {
                axis_index: 0,
                min: -REAL_MAX,
                max: REAL_MAX,
                ..LinLimitAtom::default()
            })],
            &inp,
            &Stabilization::default(),
            REAL_MAX,
            REAL_MAX,
            3,
            &mut out,
        );
        let sc = out.get::<SingleConstraintDirectSolverSchema>(0);
        assert_eq!(sc.get_lambda_type(0), LambdaType::NotInitialized);
        assert_eq!(cursor, 3 + DIRECT_SOLVER_RESULTS);
    }

    #[test]
    fn three_d_ang_packs_pivot_quaternions_into_w() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let inp = input(&s, &a, &b);
        let mut out = SchemaStream::new();
        build_tail(
            &[Atom::ThreeDAngular(ThreeDAngularAtom::default())],
            &inp,
            &Stabilization::default(),
            REAL_MAX,
            REAL_MAX,
            0,
            &mut out,
        );
        let sc = out.get::<SingleConstraintDirectSolverSchema>(0);
        for i in 0..3 {
            assert_eq!(sc.get_lambda_type(i), LambdaType::Ang3DHolonomic);
        }
        // Identity transforms ⇒ identity pivots packed into the .w lanes.
        let (q_a, q_b) = sc.get_pivot_orientations();
        assert!((q_a.w - 1.0).abs() < 1e-5);
        assert!(q_a.x.abs() < 1e-5 && q_a.y.abs() < 1e-5 && q_a.z.abs() < 1e-5);
        assert!((q_b.w - 1.0).abs() < 1e-5);
    }

    #[test]
    fn ang_limit_unwraps_from_the_runtime_cursor_slot() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let mut inp = input(&s, &a, &b);
        let atom = AngLimitAtom {
            is_enabled: 1,
            limit_axis: 0,
            cosine_axis: 1,
            min_angle: -REAL_PI,
            max_angle: REAL_PI,
            ..AngLimitAtom::default()
        };

        // Raw angle with no runtime (identity bases ⇒ atan2(0,1) = 0).
        let mut out = SchemaStream::new();
        build_tail(
            &[Atom::AngLimit(atom)],
            &inp,
            &Stabilization::default(),
            REAL_MAX,
            REAL_MAX,
            0,
            &mut out,
        );
        let raw = out
            .get::<SingleConstraintDirectSolverSchema>(0)
            .get_current_rhs(0);
        assert!(raw.abs() < 1e-4, "raw angle {raw}");

        // Seed runtime[cursor] so last_angle = -(-2PI) = 2PI ⇒ a whole-turn
        // unwrap adds 2PI to the raw angle. cursor=2 proves the read is at
        // `runtime_cursor + lambdaIndex` (R8), not slot 0.
        let buf = cells(6 * 8);
        {
            let rt = InstanceRuntime::new(&buf);
            rt.set_solver_results(
                2,
                SolverResults {
                    impulse_applied: 0.0,
                    internal_solver_data: -2.0 * REAL_PI,
                },
            );
            // Slot 0 holds a value that would unwrap differently, to prove the
            // cursor offset is honored.
            rt.set_solver_results(
                0,
                SolverResults {
                    impulse_applied: 0.0,
                    internal_solver_data: 0.0,
                },
            );
        }
        inp.runtime = Some(InstanceRuntime::new(&buf));
        let mut out = SchemaStream::new();
        build_tail(
            &[Atom::AngLimit(atom)],
            &inp,
            &Stabilization::default(),
            REAL_MAX,
            REAL_MAX,
            2,
            &mut out,
        );
        let sc = out.get::<SingleConstraintDirectSolverSchema>(0);
        let mut expected = raw;
        compute_screw_angle(2.0 * REAL_PI, &mut expected);
        assert!(
            (sc.get_current_rhs(0) - expected).abs() < 1e-2,
            "unwrapped {} vs expected {}",
            sc.get_current_rhs(0),
            expected
        );
        assert!(expected.abs() > 1.0, "expected a whole-turn unwrap");
    }

    #[test]
    fn ang_limit_out_of_range_runtime_falls_back_without_panic() {
        // R2 / plan decision #18: a slot beyond a small runtime (or no runtime)
        // takes the C++ null-`m_constraintRuntime` branch — no screw unwrap, no
        // panic — and the runtime is never grown during build.
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let mut inp = input(&s, &a, &b);
        let atom = AngLimitAtom {
            is_enabled: 1,
            limit_axis: 0,
            cosine_axis: 1,
            min_angle: -REAL_PI,
            max_angle: REAL_PI,
            ..AngLimitAtom::default()
        };

        // cursor beyond a 1-slot runtime ⇒ solver_results returns None.
        let buf = cells(8);
        inp.runtime = Some(InstanceRuntime::new(&buf));
        let mut out = SchemaStream::new();
        build_tail(
            &[Atom::AngLimit(atom)],
            &inp,
            &Stabilization::default(),
            REAL_MAX,
            REAL_MAX,
            5,
            &mut out,
        );
        let sc = out.get::<SingleConstraintDirectSolverSchema>(0);
        assert_eq!(sc.get_lambda_type(0), LambdaType::AngLimit);
        assert!(sc.get_current_rhs(0).abs() < 1e-4, "no unwrap ⇒ raw angle");
    }

    #[test]
    fn tail_build_does_not_write_runtime_and_advances_cursor() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let mut inp = input(&s, &a, &b);
        let buf = cells(6 * 8);
        for (i, c) in buf.iter().enumerate() {
            c.set((i % 7) as u8 + 1);
        }
        let before: Vec<u8> = buf.iter().map(Cell::get).collect();
        inp.runtime = Some(InstanceRuntime::new(&buf));
        let mut out = SchemaStream::new();
        let cursor = build_tail(
            &[Atom::BallSocket(BallSocketAtom::default())],
            &inp,
            &Stabilization::default(),
            REAL_MAX,
            REAL_MAX,
            0,
            &mut out,
        );
        assert_eq!(cursor, DIRECT_SOLVER_RESULTS);
        let after: Vec<u8> = buf.iter().map(Cell::get).collect();
        assert_eq!(before, after, "the tail must not touch runtime bytes");
    }

    #[test]
    #[should_panic(expected = "index out of bounds")]
    fn lambda_overflow_panics() {
        // 3 + 3 + 3 = 9 lambdas > the six slots. In safe Rust the seventh
        // lambda's write into `lambda_infos[6]` trips the array bounds check
        // (the effective guard); the post-loop `lambda_index <= 6` assert in
        // the builder is the C++ `HK_ASSERT(0xf033ad44)` backstop behind it.
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let inp = input(&s, &a, &b);
        let mut out = SchemaStream::new();
        build_tail(
            &[
                Atom::BallSocket(BallSocketAtom::default()),
                Atom::BallSocket(BallSocketAtom::default()),
                Atom::BallSocket(BallSocketAtom::default()),
            ],
            &inp,
            &Stabilization::default(),
            REAL_MAX,
            REAL_MAX,
            0,
            &mut out,
        );
    }

    #[test]
    #[should_panic(expected = "illegal atom type")]
    fn unsupported_tail_atom_panics() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let inp = input(&s, &a, &b);
        let mut out = SchemaStream::new();
        build_tail(
            &[Atom::Pulley(
                crate::phys_solver::constraint_atom::atom::PulleyAtom::default(),
            )],
            &inp,
            &Stabilization::default(),
            REAL_MAX,
            REAL_MAX,
            0,
            &mut out,
        );
    }

    // ---- dispatch truncation ------------------------------------------------

    #[test]
    fn dispatch_limit_splits_prefix_and_tail() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 1.0, 0.0]);
        let atoms = [
            Atom::SetLocalTranslations(SetLocalTranslationsAtom::default()),
            Atom::SetupStabilization(SetupStabilizationAtom::default()),
            Atom::BallSocket(BallSocketAtom::default()),
        ];

        // No runtime ⇒ no limit ⇒ the whole slice builds as a stable schema.
        let mut full = SchemaStream::new();
        build_jacobian_from_atoms(&atoms, &input(&s, &a, &b), &mut full);
        assert_eq!(full.schema_type_at(0), SchemaType::StableBallSocket);

        // Limit 2 ⇒ the two prefix atoms (no schema) then the direct tail.
        let buf = cells(24);
        let mut inp = input(&s, &a, &b);
        inp.runtime = Some(InstanceRuntime::new(&buf).with_num_non_direct_atoms(2));
        let mut limited = SchemaStream::new();
        build_jacobian_from_atoms(&atoms, &inp, &mut limited);
        assert_eq!(limited.len(), DIRECT_SIZE);
        assert_eq!(limited.schema_type_at(0), DIRECT);
    }

    // ---- end-to-end setup_constraint matrix --------------------------------

    fn test_bodies() -> Vec<SolverBodyState> {
        vec![
            SolverBodyState::new(body([1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0])),
            SolverBodyState::new(body([1.0, 1.0, 1.0, 1.0], [0.0, 1.0, 0.0])),
        ]
    }

    fn setup_instance(data: Arc<dyn ConstraintData>) -> ConstraintInstance {
        let mut instance = ConstraintInstance::new(data, 0, 1);
        let bodies = test_bodies();
        setup_constraint(&mut instance, &bodies, &settings());
        instance
    }

    fn type_sequence(stream: &SchemaStream) -> Vec<SchemaType> {
        let mut seq = Vec::new();
        let mut off = HEADER_BLOCK_SIZE;
        while off < stream.len() {
            let ty = stream.schema_type_at(off);
            seq.push(ty);
            off += schema_size(ty);
        }
        seq
    }

    fn assert_direct_family(
        plain: Arc<dyn ConstraintData>,
        direct: Arc<dyn ConstraintData>,
        expected_tail: [LambdaType; 6],
    ) {
        let plain_inst = setup_instance(Arc::clone(&plain));
        let direct_inst = setup_instance(Arc::clone(&direct));

        let plain_types = type_sequence(&plain_inst.schema);
        let direct_types = type_sequence(&direct_inst.schema);
        assert_eq!(
            *direct_types.last().expect("non-empty direct stream"),
            DIRECT,
            "type sequence must end with schema 31"
        );
        let prefix = &direct_types[..direct_types.len() - 1];
        assert_eq!(
            prefix,
            &plain_types[..prefix.len()],
            "prefix schemas must match the non-direct build"
        );

        let len = direct_inst.schema.len();
        assert_eq!(len % 16, 0);
        let tail_offset = len - DIRECT_SIZE;
        assert_eq!(direct_inst.schema.schema_type_at(tail_offset), DIRECT);

        // header.schema_size_div16 and the capacity guard.
        let header = direct_inst.schema.get::<JacobianHeaderSchema>(0);
        assert_eq!(header.schema_size_div16 as usize, len / 16);
        assert!(len <= direct_inst.schema_capacity_bytes());

        // temps reflect the direct info (+6 tail temps), and the header agrees.
        let mut info = ConstraintInfo::default();
        direct.get_constraint_info(&mut info);
        assert_eq!(
            direct_inst.num_temps as i32,
            info.info.num_solver_elem_temps
        );
        assert_eq!(header.num_temps, direct_inst.num_temps);

        // per-lambda types.
        let tail = direct_inst
            .schema
            .get::<SingleConstraintDirectSolverSchema>(tail_offset);
        for (i, &expected) in expected_tail.iter().enumerate() {
            assert_eq!(tail.get_lambda_type(i), expected, "lambda {i}");
        }
    }

    fn plain_and_direct<D>(data: D) -> (Arc<dyn ConstraintData>, Arc<dyn ConstraintData>)
    where
        D: ConstraintData + Clone + 'static,
    {
        let plain: Arc<dyn ConstraintData> = Arc::new(data.clone());
        let mut direct_data = data;
        direct_data
            .enable_direct_solver(true)
            .expect("family must support the direct solver");
        (plain, Arc::new(direct_data))
    }

    use LambdaType as L;

    #[test]
    fn ball_and_socket_direct_tail() {
        let (plain, direct) = plain_and_direct(BallAndSocketConstraintData::default());
        assert_direct_family(
            plain,
            direct,
            [
                L::BallAndSocket,
                L::BallAndSocket,
                L::BallAndSocket,
                L::NotInitialized,
                L::NotInitialized,
                L::NotInitialized,
            ],
        );
    }

    #[test]
    fn hinge_direct_tail() {
        let (plain, direct) = plain_and_direct(HingeConstraintData::default());
        assert_direct_family(
            plain,
            direct,
            [
                L::AngHolonomic,
                L::AngHolonomic,
                L::BallAndSocket,
                L::BallAndSocket,
                L::BallAndSocket,
                L::NotInitialized,
            ],
        );
    }

    #[test]
    fn limited_hinge_direct_tail() {
        let (plain, direct) = plain_and_direct(LimitedHingeConstraintData::default());
        assert_direct_family(
            plain,
            direct,
            [
                L::AngLimit,
                L::AngHolonomic,
                L::AngHolonomic,
                L::BallAndSocket,
                L::BallAndSocket,
                L::BallAndSocket,
            ],
        );
    }

    #[test]
    fn fixed_direct_tail() {
        let (plain, direct) = plain_and_direct(FixedConstraintData::default());
        assert_direct_family(
            plain,
            direct,
            [
                L::BallAndSocket,
                L::BallAndSocket,
                L::BallAndSocket,
                L::Ang3DHolonomic,
                L::Ang3DHolonomic,
                L::Ang3DHolonomic,
            ],
        );
    }

    #[test]
    fn prismatic_direct_tail() {
        let (plain, direct) = plain_and_direct(PrismaticConstraintData::default());
        assert_direct_family(
            plain,
            direct,
            [
                L::AngHolonomic,
                L::AngHolonomic,
                L::AngHolonomic,
                L::LinHolonomic,
                L::LinHolonomic,
                L::NotInitialized,
            ],
        );
    }

    #[test]
    fn ragdoll_direct_tail() {
        let (plain, direct) = plain_and_direct(RagdollConstraintData::default());
        assert_direct_family(
            plain,
            direct,
            [
                L::TwistLimit,
                L::ConeLimit,
                L::ConeLimit,
                L::BallAndSocket,
                L::BallAndSocket,
                L::BallAndSocket,
            ],
        );
    }

    #[test]
    fn rotational_direct_tail() {
        let (plain, direct) = plain_and_direct(RotationalConstraintData::default());
        assert_direct_family(
            plain,
            direct,
            [
                L::AngHolonomic,
                L::AngHolonomic,
                L::AngHolonomic,
                L::NotInitialized,
                L::NotInitialized,
                L::NotInitialized,
            ],
        );
    }

    #[test]
    fn clearance_direct_tail() {
        let (plain, direct) = plain_and_direct(LinearClearanceConstraintData::default());
        assert_direct_family(
            plain,
            direct,
            [
                L::AngHolonomic,
                L::AngHolonomic,
                L::AngHolonomic,
                L::LinLimit,
                L::LinLimit,
                L::LinLimit,
            ],
        );
    }

    fn six_dof_all_fixed() -> SixDofConstraintData {
        let mut data = SixDofConstraintData::default();
        for axis in [
            AxisIdentifier::LinearX,
            AxisIdentifier::LinearY,
            AxisIdentifier::LinearZ,
            AxisIdentifier::AngularX,
            AxisIdentifier::AngularY,
            AxisIdentifier::AngularZ,
        ] {
            data.set_axis_mode(axis, AxisMode::Fixed);
        }
        data.update_dirty_atoms();
        data
    }

    #[test]
    fn six_dof_all_fixed_direct_tail() {
        let (plain, direct) = plain_and_direct(six_dof_all_fixed());
        assert_direct_family(
            plain,
            direct,
            [
                L::Ang3DHolonomic,
                L::Ang3DHolonomic,
                L::Ang3DHolonomic,
                L::BallAndSocket,
                L::BallAndSocket,
                L::BallAndSocket,
            ],
        );
    }

    #[test]
    fn ball_socket_small_runtime_builds_without_panic() {
        // R2: the ball-and-socket runtime is 24 bytes (3 slots) but the tail
        // reserves 6 — enabling + building must not panic or grow the runtime.
        let mut data = BallAndSocketConstraintData::default();
        data.enable_direct_solver(true).unwrap();
        let instance = setup_instance(Arc::new(data));
        assert_eq!(instance.runtime.len(), 24);
        assert_eq!(
            instance
                .schema
                .schema_type_at(instance.schema.len() - DIRECT_SIZE),
            DIRECT
        );
    }

    // ---- iterate end-to-end failure (plan decision #18) --------------------

    #[test]
    #[should_panic(expected = "runtime direct solver solve is P7")]
    fn direct_enabled_instance_iterate_panics() {
        let mut data = BallAndSocketConstraintData::default();
        data.enable_direct_solver(true).unwrap();
        let mut instance = ConstraintInstance::new(Arc::new(data), 0, 1);
        let mut bodies = test_bodies();
        setup_constraint(&mut instance, &bodies, &settings());
        let step = SolverStep {
            current_step: 0,
            is_last_iteration: true,
        };
        let (low, high) = bodies.split_at_mut(1);
        iterate_constraint(&mut instance, &mut low[0], &mut high[0], &settings(), step);
    }

    // ---- clone keeps the plain/direct distinction --------------------------

    #[test]
    fn plain_clone_is_not_direct() {
        let data = BallAndSocketConstraintData::default();
        let plain = data.make_clone(CloneMode::default(), None);
        assert!(!plain.is_direct_solver_enabled());
        assert_eq!(plain.num_non_directly_solved_atoms(), 0);
    }
}
