//! Motor schema build: linear, angular and ragdoll motors.
//!
//! Ports `buildJacobianFromLinMotorAtom`, `buildJacobianFromAngMotorAtom`,
//! `buildJacobianFromRagdollMotorAtom` and the `_hk1d*VelocityMotor*`
//! helpers from `hknpBuildJacobianFromAtoms.hxx`, plus the begin/commit
//! builders from `hknpMotorBuildJacobian.cpp`.
//!
//! The motor objects themselves come from [`BuildInput::motors`] (the atoms'
//! `PtrSlot`s stay layout-only), and the per-instance motor caches
//! (`m_initialized`, `m_previousTarget*`) live in the byte buffer
//! [`InstanceRuntime`](super::dispatch::InstanceRuntime) at the atom offsets.

use crate::base_math::{Mat3, Quat, QuatExt, quat_normalize};
use crate::phys_solver::constraint_atom::atom::{
    AngMotorAtom, ConstraintAtom, LinMotorAtom, REAL_MAX, REAL_PI, RagdollMotorAtom, Transform,
    Vector4,
};
use crate::phys_solver::constraint_atom::data::SolverResults;
use crate::phys_solver::constraint_atom::info::{SchemaTotals, schema};
use crate::phys_solver::constraint_atom::motor::{
    MotorInput, MotorOutput, MotorType, calc_motor_data,
};
use crate::phys_solver::constraint_atom::schema::{
    AngularMotor1DSchema, AngularMotor3DSchema, LinearMotor1DSchema, OneDMotorSolverInfo,
    OneLinTwoAngJacobian, SchemaStream, TwoAngJacobian, build_angular_jacobian,
    build_linear_jacobian, rotate_quat,
};

use super::angular::{calc_relative_angle, compute_screw_angle};
use super::dispatch::{BuildInput, base_to_atom, column, skip_solver_results};
use super::{cross3, dot3, from_glam_quat, from_xyz, mat3_from_rotation, neg, sub, to_glam_quat};

/// A signed atom offset as a buffer index; the C++ asserts offsets are set by
/// the data's finishing constructor (never `-1`).
fn byte_offset(offset: i16, field: &str) -> usize {
    assert!(offset >= 0, "invalid {field} offset {offset}");
    offset as usize
}

/// `*out.m_constraintRuntime` — the solver results at `index`; a missing
/// runtime (`None`) reads as all-zero, and a short one panics.
fn last_results(input: &BuildInput, index: usize, what: &str) -> SolverResults {
    match input.runtime {
        Some(runtime) => runtime
            .solver_results(index)
            .unwrap_or_else(|| panic!("instance runtime too short for {what}")),
        None => SolverResults::default(),
    }
}

/// Column `index` of a `Mat3` as an atom `Vector4` (w = 0).
fn mat_col(mat: &Mat3, index: u8) -> Vector4 {
    let col = match index {
        0 => mat.x_axis,
        1 => mat.y_axis,
        _ => mat.z_axis,
    };
    from_xyz(col, 0.0)
}

/// `_hk1dAngularVelocityMotorCommitJacobian` — writes the angular RHS and
/// appends the `AngularMotor1D` schema.
fn commit_angular_motor(
    input: &BuildInput,
    mut jac: TwoAngJacobian,
    motor_out: &MotorOutput,
    motor_index: u32,
    out: &mut SchemaStream,
) {
    jac.set_angular_rhs(motor_out.target_position * input.settings.sub_step_inv_delta_time);

    let mut schema = AngularMotor1DSchema::default();
    {
        let info = schema.init_1d_angular_motor(jac);
        info.max_impulse_per_substep = motor_out.max_force * input.settings.micro_step_delta_time;
        info.min_impulse_per_substep = motor_out.min_force * input.settings.micro_step_delta_time;
        info.velocity = motor_out.target_velocity;
        info.target_velocity_factor = motor_out.target_velocity_factor;
        info.tau = motor_out.tau;
        info.damping = motor_out.damping;
    }
    schema.motor_index = motor_index;
    out.push(&schema);
}

/// `hknp1dLinearVelocityMotorCommitJacobian` — writes the linear RHS and
/// appends the `LinearMotor1D` schema.
fn commit_linear_motor(
    input: &BuildInput,
    mut jac: OneLinTwoAngJacobian,
    motor_out: &MotorOutput,
    out: &mut SchemaStream,
) {
    jac.set_rhs(motor_out.target_position * input.settings.sub_step_inv_delta_time);

    let mut schema = LinearMotor1DSchema::default();
    {
        let info = schema.init_1d_linear_motor(jac);
        info.max_impulse_per_substep = motor_out.max_force * input.settings.micro_step_delta_time;
        info.min_impulse_per_substep = motor_out.min_force * input.settings.micro_step_delta_time;
        info.velocity = motor_out.target_velocity;
        info.target_velocity_factor = motor_out.target_velocity_factor;
        info.tau = motor_out.tau;
        info.damping = motor_out.damping;
    }
    out.push(&schema);
}

/// `buildJacobianFromLinMotorAtom` — schema 9, or a skipped solver-result
/// pair when disabled / unbound.
pub(crate) fn build_jacobian_from_lin_motor_atom(
    atom: &LinMotorAtom,
    base_a: &Transform,
    base_b: &Transform,
    input: &BuildInput,
    runtime_cursor: usize,
    out: &mut SchemaStream,
) {
    debug_assert!((atom.motor_axis as usize) < 3);
    let motor = input.motors.lin[atom.motor_axis as usize];
    let Some(motor) = motor else {
        skip_solver_results(atom.num_solver_results() as u8, out);
        return;
    };
    if atom.is_enabled == 0 {
        skip_solver_results(atom.num_solver_results() as u8, out);
        return;
    }

    // `hknp1dLinearVelocityMotorBeginJacobian`: the pivot is body A's base
    // translation, shifted from body A's COM.
    let direction = column(&base_b.rotation, atom.motor_axis);
    let pivot_diff_com_a = sub(&base_a.translation, &base_to_atom(&input.body_a.com));
    let mut jac = OneLinTwoAngJacobian::ZERO;
    build_linear_jacobian(
        input.body_a,
        input.body_b,
        pivot_diff_com_a,
        direction,
        1.0,
        &mut jac,
    );
    let eff_mass = jac.eff_mass();

    let runtime = input.runtime;
    let prev_off = runtime.map(|_| {
        byte_offset(
            atom.previous_target_position_offset,
            "LinMotor previous_target_position_offset",
        )
    });
    let init_off =
        runtime.map(|_| byte_offset(atom.initialized_offset, "LinMotor initialized_offset"));
    let mut previous_target_position = match (runtime, prev_off) {
        (Some(rt), Some(offset)) => rt.read_f32(offset),
        _ => 0.0,
    };
    let initialized = match (runtime, init_off) {
        (Some(rt), Some(offset)) => rt.read_u8(offset) != 0,
        _ => false,
    };
    if !initialized {
        previous_target_position = atom.target_position;
        if let (Some(rt), Some(offset)) = (runtime, init_off) {
            rt.write_u8(offset, 1);
        }
    }

    let pivot_diff = sub(&base_a.translation, &base_b.translation);
    let motor_in = MotorInput {
        eff_mass,
        step_info: *input.settings,
        last_results: last_results(input, runtime_cursor, "LinMotor"),
        delta_target: atom.target_position - previous_target_position,
        position_error: previous_target_position - dot3(&pivot_diff, &direction),
    };
    let mut motor_out = MotorOutput::default();
    calc_motor_data(motor, &motor_in, &mut motor_out);

    commit_linear_motor(input, jac, &motor_out, out);
    if let (Some(rt), Some(offset)) = (runtime, prev_off) {
        rt.write_f32(offset, atom.target_position);
    }
}

/// `buildJacobianFromAngMotorAtom` — schema 15, or a skipped solver-result
/// pair when disabled / unbound.
pub(crate) fn build_jacobian_from_ang_motor_atom(
    atom: &AngMotorAtom,
    base_a: &Transform,
    base_b: &Transform,
    input: &BuildInput,
    runtime_cursor: usize,
    out: &mut SchemaStream,
) {
    let Some(motor) = input.motors.ang else {
        skip_solver_results(atom.num_solver_results() as u8, out);
        return;
    };
    if atom.is_enabled == 0 {
        skip_solver_results(atom.num_solver_results() as u8, out);
        return;
    }

    debug_assert!((atom.motor_axis as usize) < 3);
    let axis = atom.motor_axis % 3;
    let perp1 = (axis + 1) % 3;
    let perp2 = (axis + 2) % 3;

    let zero_error_axis_in_w = column(&base_a.rotation, perp1);
    let neg_zero_error_axis_bin_w = column(&base_b.rotation, perp2);
    let sinx = dot3(&neg_zero_error_axis_bin_w, &zero_error_axis_in_w);
    let cos_check = cross3(&neg_zero_error_axis_bin_w, &column(&base_b.rotation, axis));
    let cosx = dot3(&cos_check, &zero_error_axis_in_w);
    let mut current_angle = sinx.atan2(cosx);

    // Screw-like angle unwrap: the optional reference is a byte offset to the
    // angular limit's solver result. The Rust atom default `-1` disables it.
    if let Some(runtime) = input.runtime {
        let offset = atom.corresponding_ang_limit_solver_result_offset;
        if offset > 0 {
            let last_angle = -runtime.read_f32(offset as usize + 4);
            compute_screw_angle(last_angle, &mut current_angle);
        }
    }

    let runtime = input.runtime;
    let prev_off = runtime.map(|_| {
        byte_offset(
            atom.previous_target_angle_offset,
            "AngMotor previous_target_angle_offset",
        )
    });
    let init_off =
        runtime.map(|_| byte_offset(atom.initialized_offset, "AngMotor initialized_offset"));
    let mut previous_target_angle = match (runtime, prev_off) {
        (Some(rt), Some(offset)) => rt.read_f32(offset),
        _ => 0.0,
    };
    let initialized = match (runtime, init_off) {
        (Some(rt), Some(offset)) => rt.read_u8(offset) != 0,
        _ => false,
    };
    if !initialized {
        previous_target_angle = current_angle;
        if let (Some(rt), Some(offset)) = (runtime, prev_off) {
            rt.write_f32(offset, previous_target_angle);
        }
        if let (Some(rt), Some(offset)) = (runtime, init_off) {
            rt.write_u8(offset, 1);
        }
    }

    // `_hk1dAngularVelocityMotorBeginJacobian`.
    let direction = column(&base_a.rotation, axis);
    let mut jac = TwoAngJacobian::ZERO;
    build_angular_jacobian(input.body_a, input.body_b, direction, 1.0, &mut jac);
    let eff_mass = jac.eff_mass();

    let motor_in = MotorInput {
        eff_mass,
        step_info: *input.settings,
        last_results: last_results(input, runtime_cursor, "AngMotor"),
        delta_target: atom.target_angle - previous_target_angle,
        position_error: previous_target_angle - current_angle,
    };
    let mut motor_out = MotorOutput::default();
    calc_motor_data(motor, &motor_in, &mut motor_out);

    commit_angular_motor(input, jac, &motor_out, 0, out);
    if let (Some(rt), Some(offset)) = (runtime, prev_off) {
        rt.write_f32(offset, atom.target_angle);
    }
}

/// `oldPAB.m_vec.setNormalizedEnsureUnitLength<3, HK_ACC_FULL>` — normalize
/// the xyz lanes (scaling w too); a near-zero imaginary part selects the SDK
/// default `(1, 0, 0, 0)`.
fn normalized_error_vector(q: Quat) -> Vector4 {
    let length_sq = q.x * q.x + q.y * q.y + q.z * q.z;
    if length_sq < f32::EPSILON * f32::EPSILON {
        Vector4 {
            x: 1.0,
            y: 0.0,
            z: 0.0,
            w: 0.0,
        }
    } else {
        let inv_length = 1.0 / length_sq.sqrt();
        Vector4 {
            x: q.x * inv_length,
            y: q.y * inv_length,
            z: q.z * inv_length,
            w: q.w * inv_length,
        }
    }
}

/// `hkQuaternion::hasValidAxis()` — imaginary length² above `EPS²`.
fn has_valid_axis(q: Quat) -> bool {
    q.x * q.x + q.y * q.y + q.z * q.z > f32::EPSILON * f32::EPSILON
}

/// `hkQuaternion::getAxis(axisOut)` — the normalized imaginary part, flipped
/// when `w < 0` so axis and positive angle agree.
fn quat_axis(q: Quat) -> Vector4 {
    debug_assert!(has_valid_axis(q));
    let inv_length = 1.0 / (q.x * q.x + q.y * q.y + q.z * q.z).sqrt();
    let axis = Vector4 {
        x: q.x * inv_length,
        y: q.y * inv_length,
        z: q.z * inv_length,
        w: 0.0,
    };
    if q.w < 0.0 { neg(&axis) } else { axis }
}

/// `buildJacobianFromRagdollMotorAtom`.
pub(crate) fn build_jacobian_from_ragdoll_motor_atom(
    atom: &RagdollMotorAtom,
    base_a: &Transform,
    base_b: &Transform,
    input: &BuildInput,
    runtime_cursor: usize,
    out: &mut SchemaStream,
) {
    if atom.is_enabled == 0 {
        skip_solver_results(atom.num_solver_results() as u8, out);
        return;
    }

    // wTca = wTb * bRca, using the input body B transform (not the base).
    let target_frame_w = mat3_from_rotation(&input.base_b_diff_com_a.rotation)
        * mat3_from_rotation(&atom.target_b_rca);

    if atom.is_slerp_mode_enabled() {
        build_slerp_motor(
            atom,
            base_a,
            base_b,
            &target_frame_w,
            input,
            runtime_cursor,
            out,
        );
    } else {
        build_orthogonal_motors(
            atom,
            base_a,
            base_b,
            &target_frame_w,
            input,
            runtime_cursor,
            out,
        );
    }
}

/// The SLERP branch of `buildJacobianFromRagdollMotorAtom` — one 3D angular
/// motor (schema 16) driven by motor slot 0.
fn build_slerp_motor(
    atom: &RagdollMotorAtom,
    base_a: &Transform,
    _base_b: &Transform,
    target_frame_w: &Mat3,
    input: &BuildInput,
    runtime_cursor: usize,
    out: &mut SchemaStream,
) {
    let Some(motor) = input.motors.ragdoll[0] else {
        skip_solver_results(atom.num_solver_results() as u8, out);
        return;
    };

    let target_angle = 0.0f32; // overlap, hence zero
    let mut current_angle = 0.0f32;

    let runtime = input.runtime;
    let init_offset =
        runtime.map(|_| byte_offset(atom.initialized_offset, "RagdollMotor initialized_offset"));
    let prev_offset = runtime.map(|_| {
        byte_offset(
            atom.previous_target_angles_offset,
            "RagdollMotor previous_target_angles_offset",
        )
    });
    let initialized = match (runtime, init_offset) {
        (Some(rt), Some(offset)) => rt.read_u8(offset) != 0,
        _ => false,
    };
    if !initialized {
        if let (Some(rt), Some(offset)) = (runtime, prev_offset) {
            rt.write_f32(offset, current_angle);
        }
        if let (Some(rt), Some(offset)) = (runtime, init_offset) {
            rt.write_u8(offset, 1);
        }
    }

    let core_from_world_a = input.body_a.core_from_world;
    let core_from_world_b = input.body_b.core_from_world;

    // Constraint operator: pivots in the bodies' principal-axis spaces.
    let pivot_local_rot_a = core_from_world_a * mat3_from_rotation(&base_a.rotation);
    let pivot_local_rot_b = core_from_world_b * *target_frame_w;
    let q_piv_a = quat_normalize(Quat::from_mat3(&pivot_local_rot_a));
    let q_piv_b = quat_normalize(Quat::from_mat3(&pivot_local_rot_b));

    let core_q_world_a = to_glam_quat(input.body_a.core_q_world);
    let core_q_world_b = to_glam_quat(input.body_b.core_q_world);
    let p_a_old = core_q_world_a.inverse_mul_sdk(q_piv_a);
    let p_b_old = core_q_world_b.inverse_mul_sdk(q_piv_b);
    let old_pab = p_a_old.inverse_mul_sdk(p_b_old);
    let normalized_error = normalized_error_vector(old_pab);

    // Shortest angle between the two orientations.
    current_angle = old_pab.angle_sdk();

    // Average of the three 3D solver results.
    let mut sr_average = SolverResults::default();
    for i in 0..3 {
        let sr = last_results(input, runtime_cursor + i, "Ragdoll SLERP motor");
        sr_average.impulse_applied += sr.impulse_applied.abs();
        sr_average.internal_solver_data += sr.internal_solver_data.abs();
    }

    // Effective mass for the spring-damper / callback models (HNP-4600).
    let mut eff_mass = 0.0f32;
    if matches!(
        motor.motor_type(),
        MotorType::Callback | MotorType::SpringDamper
    ) {
        if has_valid_axis(old_pab) {
            let main_rotation_axis = quat_axis(old_pab);
            let mut jac = TwoAngJacobian::ZERO;
            jac.angular[0] = rotate_quat(input.body_a.core_q_world, main_rotation_axis);
            jac.angular[1] = rotate_quat(input.body_b.core_q_world, neg(&main_rotation_axis));
            eff_mass = 1.0 / jac.angular_diag(input.body_a, input.body_b);
        } else {
            // Large value so the resulting tau and damping are zero.
            eff_mass = REAL_MAX;
        }
    }

    let previous_target_angle = match (runtime, prev_offset) {
        (Some(rt), Some(offset)) => rt.read_f32(offset),
        _ => 0.0,
    };
    let motor_in = MotorInput {
        eff_mass,
        step_info: *input.settings,
        last_results: sr_average,
        delta_target: target_angle - previous_target_angle,
        position_error: previous_target_angle - current_angle,
    };
    let mut motor_out = MotorOutput::default();
    calc_motor_data(motor, &motor_in, &mut motor_out);

    let mut schema = AngularMotor3DSchema {
        data: Vector4 {
            x: 0.0,
            y: motor_out.tau * input.settings.sub_step_inv_delta_time,
            // Always rotate towards the 0 target; positive would mean moving away.
            z: -motor_out.target_position.abs(),
            w: input.settings.sub_step_inv_delta_time,
        },
        pivot_a: from_glam_quat(q_piv_a),
        pivot_b: from_glam_quat(q_piv_b),
        core_from_world_a: input.body_a.core_q_world,
        core_from_world_b: input.body_b.core_q_world,
        normalized_error_vector: normalized_error,
        motor_solver_info: OneDMotorSolverInfo {
            max_impulse_per_substep: (motor_out.max_force * input.settings.micro_step_delta_time)
                .abs(),
            min_impulse_per_substep: (motor_out.min_force * input.settings.micro_step_delta_time)
                .abs(),
            velocity: motor_out.target_velocity.abs(),
            target_velocity_factor: motor_out.target_velocity_factor,
            tau: motor_out.tau,
            damping: motor_out.damping,
        },
    };
    schema.init_3d_angular_motor();
    out.push(&schema);

    if let (Some(rt), Some(offset)) = (runtime, prev_offset) {
        // `previousTargetAngles[0] = (prev != 0) ? 0 : prev` — always 0 here.
        rt.write_f32(offset, target_angle);
    }
}

/// The original ragdoll motor: up to three independent 1D angular motors
/// (twist, plane, cross product).
fn build_orthogonal_motors(
    atom: &RagdollMotorAtom,
    base_a: &Transform,
    base_b: &Transform,
    target_frame_w: &Mat3,
    input: &BuildInput,
    runtime_cursor: usize,
    out: &mut SchemaStream,
) {
    // Motors are, in order: twistMotor, planeMotor, coneMotor.
    const TWIST_AXIS_INDEX: [u8; 3] = [0, 1, 2];
    const PLANE_AXIS_INDEX: [u8; 3] = [1, 0, 0];

    let runtime = input.runtime;
    let init_offset =
        runtime.map(|_| byte_offset(atom.initialized_offset, "RagdollMotor initialized_offset"));
    let prev_offset = runtime.map(|_| {
        byte_offset(
            atom.previous_target_angles_offset,
            "RagdollMotor previous_target_angles_offset",
        )
    });
    let results_per_motor = schema::AngularMotor1D::RESULTS as usize;

    for m in 0..3usize {
        let Some(motor) = input.motors.ragdoll[m] else {
            skip_solver_results((atom.num_solver_results() / 3) as u8, out);
            continue;
        };

        let twist = TWIST_AXIS_INDEX[m];
        let plane = PLANE_AXIS_INDEX[m];
        let (_, mut current_angle) = calc_relative_angle(
            column(&base_a.rotation, twist),
            column(&base_b.rotation, twist),
            column(&base_a.rotation, plane),
            column(&base_b.rotation, plane),
        );
        // The SDK overwrites `axis` with the second call's result; the
        // jacobian below uses the target-frame axis.
        let (axis, target_angle) = calc_relative_angle(
            mat_col(target_frame_w, twist),
            column(&base_b.rotation, twist),
            mat_col(target_frame_w, plane),
            column(&base_b.rotation, plane),
        );

        let slot_init_offset = init_offset.map(|base| base + m);
        let slot_prev_offset = prev_offset.map(|base| base + m * 4usize);
        let mut previous_target_angle = match (runtime, slot_prev_offset) {
            (Some(rt), Some(offset)) => rt.read_f32(offset),
            _ => 0.0,
        };
        let initialized = match (runtime, slot_init_offset) {
            (Some(rt), Some(offset)) => rt.read_u8(offset) != 0,
            _ => false,
        };

        // Fix wrapping around the gimbal lock (HNP-1972).
        let delta = target_angle - current_angle;
        if delta.abs() > REAL_PI {
            let fix_up = 2.0 * REAL_PI * if delta > 0.0 { 1.0 } else { -1.0 };
            current_angle += fix_up;
            previous_target_angle += fix_up;
            if let (Some(rt), Some(offset)) = (runtime, slot_prev_offset) {
                rt.write_f32(offset, previous_target_angle);
            }
        }

        if !initialized {
            previous_target_angle = current_angle;
            if let (Some(rt), Some(offset)) = (runtime, slot_prev_offset) {
                rt.write_f32(offset, previous_target_angle);
            }
            if let (Some(rt), Some(offset)) = (runtime, slot_init_offset) {
                rt.write_u8(offset, 1);
            }
        }

        // `_hk1dAngularVelocityMotorBeginJacobian`.
        let mut jac = TwoAngJacobian::ZERO;
        build_angular_jacobian(input.body_a, input.body_b, axis, 1.0, &mut jac);
        let eff_mass = jac.eff_mass();

        let motor_in = MotorInput {
            eff_mass,
            step_info: *input.settings,
            last_results: last_results(
                input,
                runtime_cursor + m * results_per_motor,
                "Ragdoll motor",
            ),
            delta_target: target_angle - previous_target_angle,
            position_error: previous_target_angle - current_angle,
        };
        let mut motor_out = MotorOutput::default();
        calc_motor_data(motor, &motor_in, &mut motor_out);

        commit_angular_motor(input, jac, &motor_out, m as u32, out);

        if let (Some(rt), Some(offset)) = (runtime, slot_prev_offset) {
            if previous_target_angle != target_angle {
                rt.write_f32(offset, target_angle);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base_math::Vec4;
    use crate::phys_solver::constraint_atom::atom::{
        Atom, Quaternion, RotationMatrix3, SetLocalTranslationsAtom,
    };
    use crate::phys_solver::constraint_atom::motor::{
        PositionConstraintMotor, SpringDamperConstraintMotor, VelocityConstraintMotor,
    };
    use crate::phys_solver::constraint_atom::schema::{
        JacobianSchema, SchemaType, ShiftSolverResultsPointerSchema,
    };
    use crate::phys_solver::constraint_atom::solver::body::{AtomSolverBody, AtomSolverBodyType};
    use crate::phys_solver::constraint_atom::solver_info::AtomSolverSettings;
    use crate::phys_solver::constraint_atom::{
        BoundMotors, InstanceRuntime, build_jacobian_from_atoms,
    };
    use core::cell::Cell;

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

    fn cells(size: usize) -> Vec<Cell<u8>> {
        (0..size).map(|_| Cell::new(0)).collect()
    }

    fn build(atom: Atom, input: &BuildInput) -> SchemaStream {
        let mut stream = SchemaStream::new();
        build_jacobian_from_atoms(&[atom], input, &mut stream);
        stream
    }

    fn assert_close(got: f32, want: f32) {
        assert!((got - want).abs() < 1e-4, "got {got}, want {want}");
    }

    fn assert_xyz_close(v: &Vector4, want: [f32; 3]) {
        let got = [v.x, v.y, v.z];
        for i in 0..3 {
            assert!(
                (got[i] - want[i]).abs() < 1e-5,
                "lane {i}: got {got:?}, want {want:?}"
            );
        }
    }

    fn rx90_rotation() -> RotationMatrix3 {
        // R_x(90°): X → X, Y → Z, Z → −Y.
        RotationMatrix3 {
            col0: Vector4 {
                x: 1.0,
                y: 0.0,
                z: 0.0,
                w: 0.0,
            },
            col1: Vector4 {
                x: 0.0,
                y: 0.0,
                z: 1.0,
                w: 0.0,
            },
            col2: Vector4 {
                x: 0.0,
                y: -1.0,
                z: 0.0,
                w: 0.0,
            },
        }
    }

    fn vector(x: f32, y: f32, z: f32) -> Vector4 {
        Vector4 { x, y, z, w: 0.0 }
    }

    #[test]
    fn lin_motor_uses_com_shifted_pivot_and_writes_the_previous_target() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 2.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let motor = PositionConstraintMotor::default();
        let atom = LinMotorAtom {
            is_enabled: 1,
            motor_axis: 0,
            initialized_offset: 80,
            previous_target_position_offset: 84,
            target_position: 0.75,
            ..LinMotorAtom::default()
        };
        let cells = cells(88);
        let runtime = InstanceRuntime::new(&cells);
        runtime.set_solver_results(
            0,
            SolverResults {
                impulse_applied: 0.5,
                internal_solver_data: 0.25,
            },
        );
        runtime.write_u8(80, 1);
        runtime.write_f32(84, 0.5);

        let inp = BuildInput {
            runtime: Some(runtime),
            motors: BoundMotors {
                lin: [Some(&motor), None, None],
                ..BoundMotors::default()
            },
            ..input(&s, &a, &b)
        };
        let atoms = [
            Atom::SetLocalTranslations(SetLocalTranslationsAtom {
                translation_a: vector(0.0, 1.0, 0.0),
                translation_b: Vector4::ZERO,
                ..SetLocalTranslationsAtom::default()
            }),
            Atom::LinMotor(atom),
        ];
        let mut stream = SchemaStream::new();
        build_jacobian_from_atoms(&atoms, &inp, &mut stream);

        assert_eq!(stream.len(), 80);
        let sc = stream.get::<LinearMotor1DSchema>(0);
        assert_eq!(sc.get_type(), SchemaType::LinearMotor1D);
        // direction = base B x; pivotDiffComA = base A (0,3,0) − com A (0,2,0).
        assert_xyz_close(&sc.jac.linear, [1.0, 0.0, 0.0]);
        assert_xyz_close(&sc.jac.angular[0], [0.0, 0.0, -1.0]);
        assert_xyz_close(&sc.jac.angular[1], [0.0, 0.0, 1.0]);
        // diag = (0*0)+(2+5) = 7 → effMass = 1/7.
        assert_close(sc.jac.eff_mass(), 1.0 / 7.0);

        // Position motor: delta = 0.75 − 0.5 = 0.25, error = 0.5 − 0 = 0.5,
        // recovery = 0.5*2/30 + 1/30 = 0.06666..., targetVelocity = 9.5.
        assert_close(sc.motor_solver_info.velocity, 9.5);
        assert_close(
            sc.motor_solver_info.max_impulse_per_substep,
            1.0e6 * (1.0 / 240.0),
        );
        assert_close(
            sc.motor_solver_info.min_impulse_per_substep,
            -1.0e6 * (1.0 / 240.0),
        );
        assert_eq!(sc.motor_solver_info.target_velocity_factor, 0.8);
        assert_eq!(sc.motor_solver_info.tau, 0.8);
        assert_eq!(sc.motor_solver_info.damping, 1.0);
        // rhs = targetPosition (last internal = 0.25) * 60.
        assert_close(sc.jac.rhs(), 15.0);

        assert_eq!(runtime.read_u8(80), 1);
        assert_eq!(runtime.read_f32(84), 0.75);
    }

    #[test]
    fn lin_motor_initializes_the_previous_target_on_the_first_build() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let motor = PositionConstraintMotor::default();
        let atom = LinMotorAtom {
            is_enabled: 1,
            motor_axis: 0,
            initialized_offset: 80,
            previous_target_position_offset: 84,
            target_position: 0.75,
            ..LinMotorAtom::default()
        };
        let cells = cells(88);
        let runtime = InstanceRuntime::new(&cells);
        runtime.set_solver_results(
            0,
            SolverResults {
                impulse_applied: 0.0,
                internal_solver_data: 0.25,
            },
        );
        runtime.write_f32(84, 9.0); // stale value: `initialized` is 0

        let inp = BuildInput {
            runtime: Some(runtime),
            motors: BoundMotors {
                lin: [Some(&motor), None, None],
                ..BoundMotors::default()
            },
            ..input(&s, &a, &b)
        };
        let stream = build(Atom::LinMotor(atom), &inp);
        let sc = stream.get::<LinearMotor1DSchema>(0);
        // previous = target = 0.75; error = 0.75; recovery = 0.75*2/30 + 1/30.
        assert_close(sc.motor_solver_info.velocity, 2.5);
        assert_eq!(runtime.read_u8(80), 1);
        assert_eq!(runtime.read_f32(84), 0.75);
    }

    #[test]
    fn ang_motor_builds_one_row_and_unwraps_the_screw_angle() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let motor = VelocityConstraintMotor {
            use_velocity_target_from_constraint_targets: true,
            ..VelocityConstraintMotor::default()
        };
        let atom = AngMotorAtom {
            is_enabled: 1,
            motor_axis: 0,
            initialized_offset: 80,
            previous_target_angle_offset: 84,
            corresponding_ang_limit_solver_result_offset: 32,
            target_angle: 1.0,
            ..AngMotorAtom::default()
        };
        let cells = cells(96);
        let runtime = InstanceRuntime::new(&cells);
        runtime.set_solver_results(
            0,
            SolverResults {
                impulse_applied: 0.0,
                internal_solver_data: 0.25,
            },
        );
        // The screw reference is the angular limit's result (slot 4 = byte 32).
        runtime.set_solver_results(
            4,
            SolverResults {
                impulse_applied: 0.0,
                internal_solver_data: REAL_PI + 0.1,
            },
        );
        runtime.write_u8(80, 1);
        runtime.write_f32(84, 0.0);

        let inp = BuildInput {
            runtime: Some(runtime),
            motors: BoundMotors {
                ang: Some(&motor),
                ..BoundMotors::default()
            },
            ..input(&s, &a, &b)
        };
        let stream = build(Atom::AngMotor(atom), &inp);
        assert_eq!(stream.len(), 64);
        let sc = stream.get::<AngularMotor1DSchema>(0);
        assert_eq!(sc.get_type(), SchemaType::AngularMotor1D);
        assert_xyz_close(&sc.jac.angular[0], [1.0, 0.0, 0.0]);
        assert_xyz_close(&sc.jac.angular[1], [-1.0, 0.0, 0.0]);
        // diag = 1²·1 + 1²·1 + eps → effMass = damping / diag.
        assert_close(sc.jac.eff_mass(), 1.0 / (2.0 + f32::EPSILON));
        // Unwrapped angle = −2π; delta = 1 − 0, error = 0 − (−2π).
        assert_close(sc.motor_solver_info.velocity, (1.0 + 2.0 * REAL_PI) * 30.0);
        assert_close(sc.jac.angular[1].w, 15.0); // targetPosition 0.25 * 60
        assert_eq!(sc.motor_solver_info.tau, 0.8);
        assert_eq!(sc.motor_solver_info.damping, 0.8);
        assert_eq!(sc.motor_solver_info.target_velocity_factor, 0.8);
        // The previous target is updated to the atom's target angle.
        assert_eq!(runtime.read_u8(80), 1);
        assert_eq!(runtime.read_f32(84), 1.0);
    }

    #[test]
    fn ang_motor_measures_the_angle_from_the_rotated_base() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let motor = VelocityConstraintMotor {
            use_velocity_target_from_constraint_targets: true,
            ..VelocityConstraintMotor::default()
        };
        let atom = AngMotorAtom {
            is_enabled: 1,
            motor_axis: 0,
            target_angle: 0.0,
            ..AngMotorAtom::default()
        };
        let inp = BuildInput {
            base_b_diff_com_a: Transform {
                rotation: rx90_rotation(),
                translation: Vector4::ZERO,
            },
            motors: BoundMotors {
                ang: Some(&motor),
                ..BoundMotors::default()
            },
            ..input(&s, &a, &b)
        };
        let stream = build(Atom::AngMotor(atom), &inp);
        let sc = stream.get::<AngularMotor1DSchema>(0);
        // Base B is rotated +90° about X, so the measured angle is −π/2;
        // the fresh previous target takes that value: delta = +π/2.
        assert_close(sc.motor_solver_info.velocity, 0.5 * REAL_PI * 30.0);
        // No runtime: the last result reads as zero.
        assert_eq!(sc.jac.angular[1].w, 0.0);
    }

    #[test]
    fn ang_motor_first_build_overwrites_the_previous_target_with_the_angle() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let motor = VelocityConstraintMotor::default();
        // The measured angle (−π/2) equals the target, so the end-of-build
        // "previous != target" write is a no-op; only the init write can
        // replace the stale runtime slot.
        let atom = AngMotorAtom {
            is_enabled: 1,
            motor_axis: 0,
            initialized_offset: 80,
            previous_target_angle_offset: 84,
            target_angle: -0.5 * REAL_PI,
            ..AngMotorAtom::default()
        };
        let cells = cells(96);
        let runtime = InstanceRuntime::new(&cells);
        runtime.write_f32(84, 0.777);
        let inp = BuildInput {
            base_b_diff_com_a: Transform {
                rotation: rx90_rotation(),
                translation: Vector4::ZERO,
            },
            runtime: Some(runtime),
            motors: BoundMotors {
                ang: Some(&motor),
                ..BoundMotors::default()
            },
            ..input(&s, &a, &b)
        };
        let stream = build(Atom::AngMotor(atom), &inp);
        let sc = stream.get::<AngularMotor1DSchema>(0);
        assert_close(sc.motor_solver_info.velocity, 1.0);
        assert_eq!(runtime.read_u8(80), 1);
        assert_eq!(runtime.read_f32(84), -0.5 * REAL_PI);
    }

    #[test]
    fn motors_skip_two_results_when_disabled_or_unbound() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let motor = VelocityConstraintMotor::default();

        // Unbound LinMotor.
        let lin = LinMotorAtom {
            is_enabled: 1,
            ..LinMotorAtom::default()
        };
        let stream = build(Atom::LinMotor(lin), &input(&s, &a, &b));
        assert_eq!(stream.len(), 16);
        let skip = stream.get::<ShiftSolverResultsPointerSchema>(0);
        assert_eq!(skip.num_solver_results_to_skip, 2);

        // Bound but disabled AngMotor.
        let ang = AngMotorAtom {
            is_enabled: 0,
            ..AngMotorAtom::default()
        };
        let inp = BuildInput {
            motors: BoundMotors {
                ang: Some(&motor),
                ..BoundMotors::default()
            },
            ..input(&s, &a, &b)
        };
        let stream = build(Atom::AngMotor(ang), &inp);
        assert_eq!(stream.len(), 16);
        let skip = stream.get::<ShiftSolverResultsPointerSchema>(0);
        assert_eq!(skip.num_solver_results_to_skip, 2);
    }

    #[test]
    fn ragdoll_orthogonal_builds_three_motors_from_their_own_results() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let m0 = VelocityConstraintMotor {
            velocity_target: 0.1,
            ..VelocityConstraintMotor::default()
        };
        let m1 = VelocityConstraintMotor {
            velocity_target: 0.2,
            ..VelocityConstraintMotor::default()
        };
        let m2 = VelocityConstraintMotor {
            velocity_target: 0.3,
            ..VelocityConstraintMotor::default()
        };
        let atom = RagdollMotorAtom {
            is_enabled: 1,
            initialized_offset: 144,
            previous_target_angles_offset: 148,
            target_b_rca: RotationMatrix3::IDENTITY,
            ..RagdollMotorAtom::default()
        };
        let cells = cells(160);
        let runtime = InstanceRuntime::new(&cells);
        for (index, internal) in [0.5_f32, 0.25, 0.125].into_iter().enumerate() {
            runtime.set_solver_results(
                index * 2,
                SolverResults {
                    impulse_applied: 0.0,
                    internal_solver_data: internal,
                },
            );
        }
        runtime.write_u8(144, 1);
        runtime.write_f32(148, 0.25);
        // Stale slot for m1 (initialized[1] is 0): the first build must
        // overwrite it with the computed angle instead of keeping it.
        runtime.write_f32(152, 0.777);

        let inp = BuildInput {
            runtime: Some(runtime),
            motors: BoundMotors {
                ragdoll: [Some(&m0), Some(&m1), Some(&m2)],
                ..BoundMotors::default()
            },
            ..input(&s, &a, &b)
        };
        let stream = build(Atom::RagdollMotor(atom), &inp);
        assert_eq!(stream.len(), 3 * 64);
        let expected_rhs = [0.5 * 60.0, 0.25 * 60.0, 0.125 * 60.0];
        let expected_axis = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let expected_velocity = [0.1_f32, 0.2, 0.3];
        for m in 0..3 {
            let sc = stream.get::<AngularMotor1DSchema>(m * 64);
            assert_eq!(sc.get_type(), SchemaType::AngularMotor1D);
            assert_eq!(sc.motor_index, m as u32);
            assert_xyz_close(&sc.jac.angular[0], expected_axis[m]);
            assert_close(sc.jac.angular[1].w, expected_rhs[m]);
            assert_eq!(sc.motor_solver_info.velocity, expected_velocity[m]);
        }
        // m0 started initialized with a previous target of 0.25, which is
        // replaced by the computed target (0); m1/m2 get initialized.
        assert_eq!(runtime.read_f32(148), 0.0);
        assert_eq!(runtime.read_f32(152), 0.0);
        assert_eq!(runtime.read_u8(145), 1);
        assert_eq!(runtime.read_u8(146), 1);
    }

    #[test]
    fn ragdoll_orthogonal_motor_uses_the_target_frame_and_skips_missing_ones() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let mut motor = VelocityConstraintMotor {
            use_velocity_target_from_constraint_targets: true,
            ..VelocityConstraintMotor::default()
        };
        motor.limited_force.set_max_force(240.0);
        let atom = RagdollMotorAtom {
            is_enabled: 1,
            target_b_rca: rx90_rotation(),
            ..RagdollMotorAtom::default()
        };
        let inp = BuildInput {
            motors: BoundMotors {
                ragdoll: [Some(&motor), None, None],
                ..BoundMotors::default()
            },
            ..input(&s, &a, &b)
        };
        let stream = build(Atom::RagdollMotor(atom), &inp);
        assert_eq!(stream.len(), 64 + 16 + 16);
        let sc = stream.get::<AngularMotor1DSchema>(0);
        assert_eq!(sc.get_type(), SchemaType::AngularMotor1D);
        assert_xyz_close(&sc.jac.angular[0], [1.0, 0.0, 0.0]);
        // Target frame is R_x(90°): the twist motor's target angle is +π/2,
        // the current angle is 0 → target velocity = (π/2)·30.
        assert_close(sc.motor_solver_info.velocity, 0.5 * REAL_PI * 30.0);
        assert_close(sc.motor_solver_info.max_impulse_per_substep, 1.0);
        assert_close(sc.motor_solver_info.min_impulse_per_substep, -1.0);
        for offset in [64, 80] {
            let skip = stream.get::<ShiftSolverResultsPointerSchema>(offset);
            assert_eq!(skip.num_solver_results_to_skip, 2);
        }
    }

    #[test]
    fn ragdoll_slerp_builds_the_3d_motor_from_averaged_results() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let motor = PositionConstraintMotor::default();
        let mut atom = RagdollMotorAtom {
            is_enabled: 1,
            initialized_offset: 144,
            previous_target_angles_offset: 148,
            target_b_rca: RotationMatrix3::IDENTITY,
            ..RagdollMotorAtom::default()
        };
        atom.enable_slerp_mode(true);

        let cells = cells(160);
        let runtime = InstanceRuntime::new(&cells);
        for (index, results) in [
            SolverResults {
                impulse_applied: 1.0,
                internal_solver_data: -0.5,
            },
            SolverResults {
                impulse_applied: -2.0,
                internal_solver_data: 0.5,
            },
            SolverResults {
                impulse_applied: 0.5,
                internal_solver_data: 0.0,
            },
        ]
        .into_iter()
        .enumerate()
        {
            runtime.set_solver_results(index, results);
        }

        let inp = BuildInput {
            runtime: Some(runtime),
            motors: BoundMotors {
                ragdoll: [Some(&motor), None, None],
                ..BoundMotors::default()
            },
            ..input(&s, &a, &b)
        };
        let stream = build(Atom::RagdollMotor(atom), &inp);
        assert_eq!(stream.len(), 128);
        let sc = stream.get::<AngularMotor3DSchema>(0);
        assert_eq!(sc.get_type(), SchemaType::AngularMotor3D);
        // Identity relative rotation: zero error, default normalized error,
        // averaged internal result = |−0.5| + |0.5| + 0 = 1.
        assert_eq!(sc.pivot_a, Quaternion::IDENTITY);
        assert_eq!(sc.pivot_b, Quaternion::IDENTITY);
        assert_eq!(sc.core_from_world_a, Quaternion::IDENTITY);
        assert_eq!(sc.core_from_world_b, Quaternion::IDENTITY);
        assert_eq!(sc.normalized_error_vector.x, 1.0);
        assert_eq!(sc.normalized_error_vector.w, 0.0);
        assert_close(sc.data.y, 0.8 * 60.0);
        assert_close(sc.data.z, -1.0); // −|last internal|
        assert_close(sc.data.w, 60.0);
        assert_close(
            sc.motor_solver_info.max_impulse_per_substep,
            1.0e6 * (1.0 / 240.0),
        );
        assert_close(
            sc.motor_solver_info.min_impulse_per_substep,
            1.0e6 * (1.0 / 240.0),
        );
        assert_close(sc.motor_solver_info.velocity, 30.0);
        assert_eq!(sc.motor_solver_info.target_velocity_factor, 0.8);
        assert_eq!(sc.motor_solver_info.tau, 0.8);
        assert_eq!(sc.motor_solver_info.damping, 1.0);
        assert_eq!(runtime.read_u8(144), 1);
        assert_eq!(runtime.read_f32(148), 0.0);
    }

    #[test]
    fn ragdoll_slerp_rotated_target_feeds_spring_damper_effective_mass() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let motor = SpringDamperConstraintMotor::with_max_force(100.0, 10.0, 240.0);
        let mut atom = RagdollMotorAtom {
            is_enabled: 1,
            target_b_rca: RotationMatrix3::IDENTITY,
            ..RagdollMotorAtom::default()
        };
        atom.enable_slerp_mode(true);
        let inp = BuildInput {
            base_b_diff_com_a: Transform {
                rotation: rx90_rotation(),
                translation: Vector4::ZERO,
            },
            motors: BoundMotors {
                ragdoll: [Some(&motor), None, None],
                ..BoundMotors::default()
            },
            ..input(&s, &a, &b)
        };
        let stream = build(Atom::RagdollMotor(atom), &inp);
        let sc = stream.get::<AngularMotor3DSchema>(0);
        let half_sqrt2 = core::f32::consts::FRAC_1_SQRT_2;
        assert!(sc.pivot_a == Quaternion::IDENTITY);
        assert!((sc.pivot_b.x - half_sqrt2).abs() < 1e-6);
        assert!((sc.pivot_b.w - half_sqrt2).abs() < 1e-6);
        assert!((sc.normalized_error_vector.x - 1.0).abs() < 1e-6);
        assert!((sc.normalized_error_vector.w - 1.0).abs() < 1e-6);

        // main axis = X; angular diag = 1·invA.x + 1·invB.x + eps = 2 + eps.
        let diag = 2.0 + f32::EPSILON;
        let dt = 1.0 / 60.0;
        let expected_tau = (100.0 * dt * dt * diag).clamp(0.0, 1.0);
        let expected_damping = (10.0 * dt * diag).clamp(0.0, 1.0);
        assert_close(sc.motor_solver_info.tau, expected_tau);
        assert_close(sc.motor_solver_info.damping, expected_damping);
        assert_close(
            sc.motor_solver_info.target_velocity_factor,
            expected_damping,
        );
        assert_close(sc.data.y, expected_tau * 60.0);
        // target position = delta (0) + error (0 − π/2) = −π/2.
        assert_close(sc.data.z, -0.5 * REAL_PI);
        assert_close(sc.motor_solver_info.velocity, 0.0);
        assert_close(sc.motor_solver_info.max_impulse_per_substep, 1.0);
        assert_close(sc.motor_solver_info.min_impulse_per_substep, 1.0);
    }

    #[test]
    fn ragdoll_slerp_skips_six_results_when_unbound_or_disabled() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let motor = VelocityConstraintMotor::default();
        let mut atom = RagdollMotorAtom::default();
        atom.enable_slerp_mode(true);

        // Unbound.
        let stream = build(Atom::RagdollMotor(atom), &input(&s, &a, &b));
        assert_eq!(stream.len(), 16);
        let skip = stream.get::<ShiftSolverResultsPointerSchema>(0);
        assert_eq!(skip.num_solver_results_to_skip, 6);

        // Bound but disabled.
        let atom = RagdollMotorAtom {
            is_enabled: 0,
            ..atom
        };
        let inp = BuildInput {
            motors: BoundMotors {
                ragdoll: [Some(&motor), None, None],
                ..BoundMotors::default()
            },
            ..input(&s, &a, &b)
        };
        let stream = build(Atom::RagdollMotor(atom), &inp);
        assert_eq!(stream.len(), 16);
        let skip = stream.get::<ShiftSolverResultsPointerSchema>(0);
        assert_eq!(skip.num_solver_results_to_skip, 6);
    }
}
