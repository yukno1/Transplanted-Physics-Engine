//! In-place ("stable") schema build — ball-and-socket and stiff spring.
//!
//! Ports `setupStabilizationFromAtom`, `buildSchemaFromBallSocketAtomNewPhysics`
//! and `buildJacobianFromStiffSpringAtom` from
//! `hknpBuildJacobianFromAtoms.hxx`, plus
//! `hknpInternalConstraintUtils_computeInertiaScaleFactors`.
//!
//! These are the "stabilized" atoms: a `SetupStabilization` atom runs first and
//! caches the arms (in principle-axis space) and the per-step impulse limits
//! that the ball-socket / stiff-spring atom then reads.

use crate::base_math::Vec4;
use crate::phys_solver::constraint_atom::atom::{
    BallSocketAtom, Quaternion, REAL_MAX, SetupStabilizationAtom, StiffSpringAtom, Transform,
    Vector4,
};
use crate::phys_solver::constraint_atom::schema::{
    SchemaStream, ShiftSolverResultsPointerSchema, StableBallSocketSchema, StableStiffSpringSchema,
    rotate_quat,
};

use super::dispatch::BuildInput;

/// `HK_QUADREAL_EPS` (2⁻²³).
const EPS: f32 = f32::EPSILON;

/// The state one `SetupStabilization` atom hands to the stabilized atoms.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Stabilization {
    /// Arm A in principle-axis space (`vLocalArmA`).
    pub arm_a: Vector4,
    /// Arm B in principle-axis space (`vLocalArmB`).
    pub arm_b: Vector4,
    pub max_angular_impulse: f32,
    pub max_linear_impulse: f32,
}

/// `setupStabilizationFromAtom` — arms in principal-axis space plus the
/// `L = angle / (dt · maxᵤ uᵀ·invI·u)` impulse estimates.
pub(crate) fn setup_stabilization_from_atom(
    atom: &SetupStabilizationAtom,
    base_a: &Transform,
    base_b: &Transform,
    input: &BuildInput,
) -> Stabilization {
    let body_a = input.body_a;
    let body_b = input.body_b;

    // Arms in world space, then in principal-axis space.
    let arm_a_world = base_a.translation;
    let arm_b_world = sub(&base_b.translation, &base_to_atom(&body_b.com));
    let arm_a = rotate_world_to_core(&body_a.core_from_world, &arm_a_world);
    let arm_b = rotate_world_to_core(&body_b.core_from_world, &arm_b_world);

    // Maximize uᵀ·invI·u over unit u => take the largest diagonal element.
    let max_inv_inertia_a = max3(base_to_atom(&body_a.inverse_inertia_mass));
    let max_inv_inertia_b = max3(base_to_atom(&body_b.inverse_inertia_mass));
    let mut max_inv_inertia_ab = max_inv_inertia_a.max(max_inv_inertia_b);

    let inv_arm_times_inertia_a = length_inverse(&arm_a) * max_inv_inertia_a;
    let inv_arm_times_inertia_b = length_inverse(&arm_b) * max_inv_inertia_b;
    let mut max_inv_arm_times_inertia = inv_arm_times_inertia_a.max(inv_arm_times_inertia_b);

    // Keep the divisions below finite (also prevents fpu exceptions).
    max_inv_inertia_ab = max_inv_inertia_ab.max(EPS);
    max_inv_arm_times_inertia = max_inv_arm_times_inertia.max(EPS);

    let max_omega = atom.max_angle * input.settings.sub_step_inv_delta_time;
    Stabilization {
        arm_a,
        arm_b,
        max_angular_impulse: (max_omega / max_inv_inertia_ab).min(atom.max_ang_impulse),
        max_linear_impulse: (max_omega / max_inv_arm_times_inertia).min(atom.max_lin_impulse),
    }
}

/// `buildSchemaFromBallSocketAtomNewPhysics` — schema 17.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_schema_from_ball_socket_atom(
    atom: &BallSocketAtom,
    base_a: &Transform,
    base_b: &Transform,
    input: &BuildInput,
    arms: &Stabilization,
    max_angular_impulse: f32,
    max_linear_impulse: f32,
    out: &mut SchemaStream,
) {
    let _ = (base_a, base_b); // the arms already carry the pivots
    let body_a = input.body_a;
    let body_b = input.body_b;

    let mut schema = StableBallSocketSchema {
        com_b_diff_a_in_world: base_to_atom(&body_b.com),
        core_q_world_a: body_a.core_q_world,
        core_q_world_b: body_b.core_q_world,
        ..StableBallSocketSchema::default()
    };
    schema.set_arms(arms.arm_a, arms.arm_b);

    // Arms back in world space; the current error is armB − armA + comB.
    let arm_a_world = rotate_core_to_world(&schema.core_q_world_a, &schema.arm_vec_a);
    let arm_b_world = rotate_core_to_world(&schema.core_q_world_b, &schema.arm_vec_b);
    let v_arm_a = scale(&arm_a_world, schema.arm_length_a());
    let v_arm_b = scale(&arm_b_world, schema.arm_length_b());
    let new_error = add(&sub(&v_arm_b, &v_arm_a), &schema.com_b_diff_a_in_world);
    schema.set_current_error(new_error);

    let (f_a, f_b) = compute_inertia_scale_factors(
        &base_to_atom(&body_a.inverse_inertia_mass),
        &base_to_atom(&body_b.inverse_inertia_mass),
        schema.arm_length_a(),
        schema.arm_length_b(),
        atom.inertia_stabilization_factor,
    );

    let erp = input.settings.sub_step_inv_delta_time * (input.settings.tau * atom.tau_factor);
    let max_lin_impulse = if atom.enable_linear_impulse_limit != 0 {
        max_linear_impulse
    } else {
        REAL_MAX
    };

    schema.set_data(erp, max_lin_impulse, max_angular_impulse, f_a, f_b);
    schema.set_damping(input.settings.damping * atom.damping_factor);
    schema.init_stable_ball_socket();
    out.push(&schema);
}

/// `buildJacobianFromStiffSpringAtom` — schema 18, or a skipped solver result
/// when the atom is disabled.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_jacobian_from_stiff_spring_atom(
    atom: &StiffSpringAtom,
    base_a: &Transform,
    _base_b: &Transform,
    input: &BuildInput,
    arms: &Stabilization,
    _max_angular_impulse: f32,
    _max_linear_impulse: f32,
    out: &mut SchemaStream,
) {
    if atom.is_enabled == 0 {
        let mut skip = ShiftSolverResultsPointerSchema::default();
        skip.init_shift_solver_results_pointer(1);
        out.push(&skip);
        return;
    }

    let body_a = input.body_a;
    let body_b = input.body_b;

    let projection_axis = atom.get_projection_axis();
    let pivot_axis = if projection_axis >= 0 {
        super::dispatch::column(&base_a.rotation, projection_axis as u8)
    } else {
        Vector4::ZERO
    };

    let mut schema = StableStiffSpringSchema {
        com_b_diff_a_in_world: base_to_atom(&body_b.com),
        core_q_world_a: body_a.core_q_world,
        core_q_world_b: body_b.core_q_world,
        valid_pivot_axis_for_cylinder_in_a: (projection_axis >= 0) as u8,
        pivot_axis_in_a_for_cylinder_limit: pivot_axis,
        ..StableStiffSpringSchema::default()
    };

    // Original error, in world space.
    let arm_a = rotate_core_to_world(&schema.core_q_world_a, &arms.arm_a);
    let arm_b = rotate_core_to_world(&schema.core_q_world_b, &arms.arm_b);
    let pivot_a = arm_a;
    let pivot_b = add(&schema.com_b_diff_a_in_world, &arm_b);
    let mut spring_vec = sub(&pivot_a, &pivot_b);
    if schema.valid_pivot_axis_for_cylinder_in_a != 0 {
        // comA is zero, so the returned armA (in world) is the corrected pivotA.
        let (new_spring_vec, _pivot_a) = schema.compute_new_pivot_a_and_vector_if_axis_given(
            schema.core_q_world_a,
            Vector4::ZERO,
            pivot_b,
            pivot_a,
            schema.pivot_axis_in_a_for_cylinder_limit,
            spring_vec,
        );
        spring_vec = new_spring_vec;
    }

    // `setNormalizedEnsureUnitLength<3>` — the old length comes back
    // (0 when degenerate); the normalized vector itself is not stored.
    let (spring_len, _) = normalized_ensure_unit_length(&spring_vec);

    let min_len = atom.length;
    let max_len = atom.max_length;
    let mut rest_len = spring_len;
    if spring_len > max_len {
        rest_len = max_len;
    }
    if spring_len < min_len {
        rest_len = min_len;
    }
    schema.com_b_diff_a_in_world.w = rest_len - spring_len;

    schema.damping = input.settings.damping * atom.damping_factor;
    schema.set_arms(arms.arm_a, arms.arm_b);
    schema.set_erp(input.settings.sub_step_inv_delta_time * input.settings.tau * atom.tau_factor);
    schema.set_rest_lengths(atom.length, atom.max_length);
    schema.soft_limits_enabled = (atom.spring_damping >= 0.0) as u8;
    schema.spring_constant = atom.spring_constant;
    schema.spring_damping = atom.spring_damping;
    schema.init_stable_stiff_spring();
    out.push(&schema);
}

/// `hknpInternalConstraintUtils_computeInertiaScaleFactors` — per-body inertia
/// scale, sub-unitary, multiplied back by the arm length.
fn compute_inertia_scale_factors(
    inv_inertia_a: &Vector4,
    inv_inertia_b: &Vector4,
    arm_len_a: f32,
    arm_len_b: f32,
    scale_factor: f32,
) -> (f32, f32) {
    let max_a = max3(*inv_inertia_a);
    let max_b = max3(*inv_inertia_b);

    let f_a_raw = max_a * arm_len_a * scale_factor;
    let f_b_raw = max_b * arm_len_b * scale_factor;

    let f_a = if f_a_raw > EPS {
        inv_inertia_a.w / f_a_raw
    } else {
        1.0
    };
    let f_b = if f_b_raw > EPS {
        inv_inertia_b.w / f_b_raw
    } else {
        1.0
    };

    (f_a.min(1.0) * arm_len_a, f_b.min(1.0) * arm_len_b)
}

/// `hkVector4::horizontalMax<3>`.
fn max3(v: Vector4) -> f32 {
    v.x.max(v.y).max(v.z)
}

/// `hkVector4::lengthInverse<3>()` — zero for a zero-length vector
/// (`HK_SQRT_SET_ZERO`).
fn length_inverse(v: &Vector4) -> f32 {
    let len_sq = v.x * v.x + v.y * v.y + v.z * v.z;
    if len_sq > 0.0 {
        1.0 / len_sq.sqrt()
    } else {
        0.0
    }
}

/// `setNormalizedEnsureUnitLength<3>(v, (1000,1000,1000))` — returns the old
/// length (0 when degenerate) and the normalized direction.
fn normalized_ensure_unit_length(v: &Vector4) -> (f32, Vector4) {
    const BACKUP: f32 = 1000.0;
    let len_sq = v.x * v.x + v.y * v.y + v.z * v.z;
    if len_sq > EPS * EPS {
        let inv_len = 1.0 / len_sq.sqrt();
        (
            len_sq * inv_len,
            Vector4 {
                x: v.x * inv_len,
                y: v.y * inv_len,
                z: v.z * inv_len,
                w: v.w,
            },
        )
    } else {
        (
            0.0,
            Vector4 {
                x: BACKUP,
                y: BACKUP,
                z: BACKUP,
                w: v.w,
            },
        )
    }
}

/// `_setRotatedDir(coreFromWorld, v)` — world → principle-axis.
fn rotate_world_to_core(core_from_world: &crate::base_math::Mat3, v: &Vector4) -> Vector4 {
    let out = core_from_world * crate::base_math::Vec3::new(v.x, v.y, v.z);
    Vector4 {
        x: out.x,
        y: out.y,
        z: out.z,
        w: v.w,
    }
}

/// `_setRotatedInverseDir(coreQworld, v)` — principle-axis → world.
fn rotate_core_to_world(core_q_world: &Quaternion, v: &Vector4) -> Vector4 {
    rotate_quat(
        Quaternion {
            x: -core_q_world.x,
            y: -core_q_world.y,
            z: -core_q_world.z,
            w: core_q_world.w,
        },
        *v,
    )
}

/// `base_math::Vec4` (body COM / inverse inertia) as an atom `Vector4`.
fn base_to_atom(v: &Vec4) -> Vector4 {
    Vector4 {
        x: v.x,
        y: v.y,
        z: v.z,
        w: v.w,
    }
}

fn add(a: &Vector4, b: &Vector4) -> Vector4 {
    Vector4 {
        x: a.x + b.x,
        y: a.y + b.y,
        z: a.z + b.z,
        w: a.w + b.w,
    }
}

fn sub(a: &Vector4, b: &Vector4) -> Vector4 {
    Vector4 {
        x: a.x - b.x,
        y: a.y - b.y,
        z: a.z - b.z,
        w: a.w - b.w,
    }
}

fn scale(v: &Vector4, s: f32) -> Vector4 {
    Vector4 {
        x: v.x * s,
        y: v.y * s,
        z: v.z * s,
        w: v.w,
    }
}
