//! Constraint Jacobian export (`hknpConstraintAtomSolver::exportImpl`, P4d).
//!
//! After the last iterate sweep, the solver writes each row's accumulated
//! impulse (`temps[0]`, `m_impulseApplied`) and its integrated error/RHS
//! (`m_internalSolverData`) into the constraint's owned
//! [`AtomRuntime`](crate::phys_solver::constraint_atom::runtime::AtomRuntime).
//! The C++ passes a raw `hknpSolverResults*` through the header; in Rust the
//! header field is a layout placeholder and results are addressed from index 0
//! of the instance runtime using the same `Results` cursor arithmetic.
//!
//! Schemas that need the accumulated velocities (`AngularLimits1D`, friction,
//! motors) call `ExportAccumulators::use()`, which lazily reproduces the SDK's
//! final integration (`hknpVelocityAccumulator::simpleLastIntegrate`) from the
//! body's `sumVel` stream. The per-schema RHS integration formulas come from
//! `hknpSolverExport.h`.

use crate::base_math::Vec4;

use crate::phys_solver::constraint_atom::atom::Vector4;
use crate::phys_solver::constraint_atom::data::SolverResults;
use crate::phys_solver::constraint_atom::instance::ConstraintInstance;
use crate::phys_solver::constraint_atom::schema::{
    AngularFriction1DSchema, AngularLimits1DSchema, AngularMotor1DSchema, AngularMotor3DSchema,
    Friction1DSchema, HEADER_BLOCK_SIZE, JacobianHeaderSchema, JacobianSchema, LambdaType,
    LinearMotor1DSchema, SchemaType, ShiftSolverResultsPointerSchema,
    SingleConstraintDirectSolverSchema, TwoAngJacobian, schema_num_solver_elem_temps, schema_size,
};
use crate::phys_solver::constraint_atom::solver::body::{SolverBodyState, VelocityAccumulator};
use crate::phys_solver::constraint_atom::solver_info::{AtomSolverSettings, SolverStepInfo};

use super::internal::{
    estimate_future_orientations, generate_jacobian_matrices, quat_conjugate, rotate_by_matrix,
    rotate_inv_vec, to_quat, to_vec4,
};
use super::iterate::schema_num_solver_results;

/// What one constraint's export consumed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[allow(dead_code)] // consumed by the island solver in P5.
pub(crate) struct ExportStats {
    /// `hknpSolverResults` slots the cursor advanced over.
    pub results_advanced: usize,
    /// Slots actually written (less than `results_advanced` when a schema
    /// reserves unused trailing slots, as `AngularMotor3D` does).
    pub results_written: usize,
    /// Scalar temps consumed (`hknpSolverElemTemp` slots).
    pub temps_used: usize,
}

/// Lazy `ExportAccumulators` from `hknpConstraintAtomSolver.cpp`.
struct ExportAccumulators {
    loaded: Option<[VelocityAccumulator; 2]>,
}

impl ExportAccumulators {
    fn new() -> Self {
        Self { loaded: None }
    }

    /// `ExportAccumulators::use(npInfo, lastIntegFactor)`.
    fn use_accums(
        &mut self,
        body_a: &SolverBodyState,
        body_b: &SolverBodyState,
        info: &SolverStepInfo,
        last_integ_factor: f32,
    ) -> &[VelocityAccumulator; 2] {
        self.loaded.get_or_insert_with(|| {
            let mut acc = [VelocityAccumulator {
                linear_vel: Vec4::ZERO,
                angular_vel: Vec4::ZERO,
                inverse_inertia_mass: Vec4::ZERO,
                sum_linear_vel: Vec4::ZERO,
                sum_angular_vel: Vec4::ZERO,
            }; 2];
            body_a.load_accumulator(&mut acc[0]);
            body_b.load_accumulator(&mut acc[1]);
            // `hknpSolverInfo::m_integrateVelocityFactor` is a broadcast of
            // tau/damping with its w lane zeroed.
            let factor = Vec4::new(
                info.integrate_velocity_factor,
                info.integrate_velocity_factor,
                info.integrate_velocity_factor,
                0.0,
            );
            acc[0].simple_last_integrate(factor, last_integ_factor);
            acc[1].simple_last_integrate(factor, last_integ_factor);
            acc
        })
    }
}

/// Exports one constraint's results into its owned runtime bytes.
///
/// A header with `m_solverResult == 0` (non-exportable constraint) skips the
/// whole stream without touching the runtime, matching the C++ `case 0`.
#[allow(dead_code)] // wired into the island solver in P5.
pub(crate) fn export_constraint(
    instance: &mut ConstraintInstance,
    body_a: &SolverBodyState,
    body_b: &SolverBodyState,
    settings: &AtomSolverSettings,
) -> ExportStats {
    let schema_len = instance.schema.len();
    assert!(
        schema_len >= HEADER_BLOCK_SIZE,
        "constraint {} has no header schema (stream is {schema_len} bytes)",
        instance.constraint_index
    );

    let header = *instance.schema.get::<JacobianHeaderSchema>(0);
    assert_eq!(
        header.get_type(),
        SchemaType::Header,
        "constraint {} stream does not start with a Header schema",
        instance.constraint_index
    );
    let schemas_end = header.schema_size_div16 as usize * 16;
    assert!(
        schemas_end >= HEADER_BLOCK_SIZE && schemas_end <= schema_len,
        "constraint {} header declares {schemas_end} schema bytes but the stream is {schema_len}",
        instance.constraint_index
    );

    // `m_solverResult == 0` selects `com = schemasEnd` in the SDK.
    if header.solver_result == Default::default() {
        return ExportStats::default();
    }

    let stride = header.solver_result_striding as usize;
    assert_eq!(
        stride,
        core::mem::size_of::<SolverResults>(),
        "unexpected solver-result striding {stride}"
    );
    let result_capacity = instance.runtime.len() / stride;
    let temps_budget = header.num_temps as usize;
    assert!(
        temps_budget <= instance.temps.len(),
        "constraint {} header reserves {temps_budget} temps but the buffer holds {}",
        instance.constraint_index,
        instance.temps.len()
    );

    let info = SolverStepInfo::from_settings(settings);
    // `lastIntegFactor = npInfo.m_invNumSteps * npInfo.m_invIntegrateVelocityFactor.getComponent<0>()`.
    let last_integ_factor = info.inv_num_steps * info.inv_integrate_velocity_factor;
    let mut accums = ExportAccumulators::new();

    let mut result_cursor = 0usize;
    let mut temps_cursor = 0usize;
    let mut results_written = 0usize;
    let mut com = HEADER_BLOCK_SIZE;

    while com < schemas_end {
        let ty = instance.schema.schema_type_at(com);
        let needed = schema_num_solver_elem_temps(ty).unwrap_or(0) as usize;
        assert!(
            temps_cursor + needed <= temps_budget,
            "export {ty:?} needs {needed} temps but only {} of the constraint's {temps_budget} remain",
            temps_budget.saturating_sub(temps_cursor)
        );
        let results = schema_num_solver_results(ty);
        assert!(
            result_cursor + results <= result_capacity,
            "export {ty:?} advances {results} results but only {} of the runtime's {result_capacity} remain",
            result_capacity.saturating_sub(result_cursor)
        );

        let temps_slice = &instance.temps[temps_cursor..temps_cursor + needed];
        // `(slot_offset, impulse_applied, internal_solver_data)`; the offset
        // preserves holes in schemas that reserve more result slots than they
        // write (`AngularMotor3D`).
        let mut written: [(usize, f32, f32); 6] = [(0, 0.0, 0.0); 6];
        let mut written_len = 0usize;
        // Normally the schema advances `results` slots (`SCHEMA_NUM_SOLVER_RESULTS`).
        // Schema 31 overrides this with the count of initialized lambdas it wrote.
        let mut result_advance = results;

        match ty {
            SchemaType::End => {}

            SchemaType::ShiftSolverResultsPointer => {
                let sc = instance.schema.get::<ShiftSolverResultsPointerSchema>(com);
                let skip = sc.num_solver_results_to_skip as usize;
                assert!(
                    result_cursor + skip <= result_capacity,
                    "export ShiftSolverResultsPointer skips {skip} results from {result_cursor} but the runtime has only {result_capacity}"
                );
                result_cursor += skip;
                com += schema_size(ty);
                continue;
            }

            SchemaType::SetMass | SchemaType::TimerVolumeBegin | SchemaType::TimerVolumeEnd => {}

            // export1: write (impulseApplied, 0).
            SchemaType::Bilateral1D
            | SchemaType::BilateralWithImpulseLimit
            | SchemaType::BilateralUserTau1D
            | SchemaType::LinearLimits1D
            | SchemaType::StableStiffSpring
            | SchemaType::StablePulley
            | SchemaType::Angular1D
            | SchemaType::AngularUserTau1D
            | SchemaType::ConeLimit => {
                written[0] = (0, temps_slice[0], 0.0);
                written_len = 1;
            }

            // export2: write (impulse0, 0), (impulse1, 0).
            SchemaType::EllipticalLimit => {
                written[0] = (0, temps_slice[0], 0.0);
                written[1] = (1, temps_slice[1], 0.0);
                written_len = 2;
            }

            // export3: write three (impulse, 0) results.
            SchemaType::StableBallSocket
            | SchemaType::Angular3D
            | SchemaType::DeformableLin3D
            | SchemaType::DeformableAng3D => {
                for (i, slot) in written.iter_mut().enumerate().take(3) {
                    *slot = (i, temps_slice[i], 0.0);
                }
                written_len = 3;
            }

            SchemaType::AngularLimits1D => {
                let sc = instance.schema.get::<AngularLimits1DSchema>(com);
                let acc = accums.use_accums(body_a, body_b, &info, last_integ_factor);
                let last_angle = integrate_angular_rhs(
                    &acc[0],
                    &acc[1],
                    &sc.jac,
                    info.delta_time,
                    info.sub_step_delta_time * sc.jac.angular[1].w,
                );
                written[0] = (0, temps_slice[0], last_angle);
                written_len = 1;
            }

            SchemaType::AngularMotor1D => {
                let sc = instance.schema.get::<AngularMotor1DSchema>(com);
                let acc = accums.use_accums(body_a, body_b, &info, last_integ_factor);
                let rhs = sc.jac.angular[1].w + info.num_steps * sc.motor_solver_info.velocity;
                let rhsa = temps_slice[1]
                    * integrate_angular_rhs(
                        &acc[0],
                        &acc[1],
                        &sc.jac,
                        info.delta_time,
                        info.sub_step_delta_time * rhs,
                    );
                written[0] = (0, temps_slice[0], rhsa);
                written_len = 1;
            }

            SchemaType::AngularFriction1D => {
                let sc = instance.schema.get::<AngularFriction1DSchema>(com);
                let acc = accums.use_accums(body_a, body_b, &info, last_integ_factor);
                let rhs = sc.jac.angular[1].w;
                let rhsa = temps_slice[1]
                    * integrate_angular_rhs(
                        &acc[0],
                        &acc[1],
                        &sc.jac,
                        info.delta_time,
                        info.rhs_factor_inv * rhs,
                    );
                written[0] = (0, temps_slice[0], rhsa);
                written_len = 1;
            }

            SchemaType::Friction1D => {
                let sc = instance.schema.get::<Friction1DSchema>(com);
                let acc = accums.use_accums(body_a, body_b, &info, last_integ_factor);
                let rhs = sc.jac.rhs();
                let rhs0 = temps_slice[1]
                    * integrate_rhs(
                        &acc[0],
                        &acc[1],
                        &sc.jac,
                        info.delta_time,
                        info.rhs_factor_inv * rhs,
                    );
                written[0] = (0, temps_slice[0], rhs0);
                written_len = 1;
            }

            SchemaType::LinearMotor1D => {
                let sc = instance.schema.get::<LinearMotor1DSchema>(com);
                let acc = accums.use_accums(body_a, body_b, &info, last_integ_factor);
                let rhs = sc.jac.rhs() + info.num_steps * sc.motor_solver_info.velocity;
                let rhs0 = temps_slice[1]
                    * integrate_rhs(
                        &acc[0],
                        &acc[1],
                        &sc.jac,
                        info.delta_time,
                        info.sub_step_delta_time * rhs,
                    );
                written[0] = (0, temps_slice[0], rhs0);
                written_len = 1;
            }

            SchemaType::AngularMotor3D => {
                let sc = instance.schema.get::<AngularMotor3DSchema>(com);
                let acc = accums.use_accums(body_a, body_b, &info, last_integ_factor);

                let pivot_a = to_quat(sc.pivot_a);
                let pivot_b = to_quat(sc.pivot_b);
                let (rot_a, rot_b, _, _) = estimate_future_orientations(
                    &info,
                    1.0,
                    &acc[0],
                    to_quat(sc.core_from_world_a),
                    &acc[1],
                    to_quat(sc.core_from_world_b),
                );
                let p_a = rot_a * pivot_a;
                let p_b = rot_b * pivot_b;
                let p_ab = quat_conjugate(p_a) * p_b;
                let velocity = sc.motor_solver_info.velocity * info.num_steps;
                let dir = to_vec4(sc.normalized_error_vector);

                let rhs = (dir * sc.data.y) * sc.data.z - dir * velocity;
                let (_, _, ua, ub) = generate_jacobian_matrices(p_ab, pivot_a, pivot_b, true);
                // C++ does not subtract `angVelocityComp` from `rhs`: it is
                // subtracted only once inside `rhsa`, with `deltaTime`.
                let ang_velocity_comp = rotate_by_matrix(&ua, acc[0].sum_angular_vel)
                    + rotate_by_matrix(&ub, acc[1].sum_angular_vel);

                // `hkSolverExportWriteOneResult(..., solverOut)` / `+ 2` / `+ 4`:
                // three results with two reserved holes between them.
                written[0] = (
                    0,
                    temps_slice[0],
                    temps_slice[1]
                        * (info.sub_step_delta_time * rhs.x
                            - info.delta_time * ang_velocity_comp.x),
                );
                written[1] = (
                    2,
                    temps_slice[2],
                    temps_slice[3]
                        * (info.sub_step_delta_time * rhs.y
                            - info.delta_time * ang_velocity_comp.y),
                );
                written[2] = (
                    4,
                    temps_slice[4],
                    temps_slice[5]
                        * (info.sub_step_delta_time * rhs.z
                            - info.delta_time * ang_velocity_comp.z),
                );
                written_len = 3;
            }

            SchemaType::SingleConstraintDirectSolver => {
                let sc = instance
                    .schema
                    .get::<SingleConstraintDirectSolverSchema>(com);
                let mut number_solver_result = 0usize;
                for i in 0..6 {
                    let lambda = &sc.lambda_infos[i];
                    if lambda.lambda_type == LambdaType::NotInitialized {
                        continue;
                    }
                    if lambda.lambda_type == LambdaType::AngLimit {
                        // `m_lambdaCompressedInfo`: bit0 isSignFlipped,
                        // bit1 hasSecondRHS, bits2..3 axisIndex.
                        let axis_index = ((lambda.lambda_compressed_info >> 2) & 0x03) as usize;
                        let rotation = &sc.base_b_diff_com_a.rotation;
                        let axis = match axis_index {
                            0 => to_vec4(rotation.col0),
                            1 => to_vec4(rotation.col1),
                            2 => to_vec4(rotation.col2),
                            _ => Vec4::ZERO,
                        };
                        let jac = TwoAngJacobian {
                            angular: [
                                to_atom_vec(rotate_inv_vec(to_quat(sc.core_q_world_a), axis)),
                                to_atom_vec(rotate_inv_vec(to_quat(sc.core_q_world_b), -axis)),
                            ],
                        };
                        let old_angle = -half_to_f32(lambda.current_rhs);
                        let acc = accums.use_accums(body_a, body_b, &info, last_integ_factor);
                        let last_angle = integrate_angular_rhs(
                            &acc[0],
                            &acc[1],
                            &jac,
                            info.delta_time,
                            old_angle,
                        );
                        // C++ writes `solverOut + i` (lambda index), leaving holes
                        // for uninitialized lambdas, and advances by
                        // `numberSolverResult * srStride` (hknpConstraintAtomSolver.cpp:858,862,868).
                        written[number_solver_result] = (i, temps_slice[i], last_angle);
                    } else {
                        written[number_solver_result] = (i, temps_slice[i], 0.0);
                    }
                    number_solver_result += 1;
                }
                written_len = number_solver_result;
                // Iterate side keeps `SCHEMA_NUM_SOLVER_RESULTS[31] = 6` (C++
                // `SOLVE_AND_ADVANCE` fixes `Results`), but export advances only
                // by the initialized lambda count.
                result_advance = number_solver_result;
            }

            // No export path in the SDK (and no builder emits them).
            SchemaType::Goto
            | SchemaType::Pulley1D
            | SchemaType::Friction2D
            | SchemaType::Friction3D
            | SchemaType::SetCenterOfMass
            | SchemaType::Header
            | SchemaType::Max => {
                panic!("exporting schema {ty:?} is not implemented in P4d")
            }
            SchemaType::WheelFriction => {
                unimplemented!("WheelFriction has no build/export path (see plan §4.6)")
            }
        }

        for &(slot_offset, impulse, rhs) in written.iter().take(written_len) {
            instance.runtime.set_solver_results(
                result_cursor + slot_offset,
                SolverResults {
                    impulse_applied: impulse,
                    internal_solver_data: rhs,
                },
            );
        }
        results_written += written_len;
        result_cursor += result_advance;
        temps_cursor += needed;
        com += schema_size(ty);
    }

    assert!(
        temps_cursor <= temps_budget,
        "export {} consumed {temps_cursor} of {temps_budget} reserved temps",
        instance.constraint_index
    );
    ExportStats {
        results_advanced: result_cursor,
        results_written,
        temps_used: temps_cursor,
    }
}

/// Exports every constraint in slice order (the serial path).
#[allow(dead_code)] // wired into the island solver in P5.
pub(crate) fn export_constraints(
    instances: &mut [ConstraintInstance],
    bodies: &[SolverBodyState],
    settings: &AtomSolverSettings,
) {
    for instance in instances {
        export_constraint(
            instance,
            &bodies[instance.body_a],
            &bodies[instance.body_b],
            settings,
        );
    }
}

/// `hknpSolverExport::integrateRhs` (`hknpSolverExport.h:15`).
fn integrate_rhs(
    ma: &VelocityAccumulator,
    mb: &VelocityAccumulator,
    jac: &crate::phys_solver::constraint_atom::schema::OneLinTwoAngJacobian,
    sum_velocities_factor: f32,
    old_rhs: f32,
) -> f32 {
    let a = ma.sum_angular_vel * to_vec4(jac.angular[0])
        + mb.sum_angular_vel * to_vec4(jac.angular[1])
        + (ma.sum_linear_vel - mb.sum_linear_vel) * to_vec4(jac.linear);
    let vel = a.x + a.y + a.z;
    old_rhs - vel * sum_velocities_factor
}

/// `hknpSolverExport::integrateAngularRhs` (`hknpSolverExport.h:38`).
fn integrate_angular_rhs(
    ma: &VelocityAccumulator,
    mb: &VelocityAccumulator,
    jac: &TwoAngJacobian,
    sum_velocities_factor: f32,
    old_rhs: f32,
) -> f32 {
    let a =
        ma.sum_angular_vel * to_vec4(jac.angular[0]) + mb.sum_angular_vel * to_vec4(jac.angular[1]);
    let vel = a.x + a.y + a.z;
    old_rhs - vel * sum_velocities_factor
}

#[inline]
fn to_atom_vec(v: Vec4) -> Vector4 {
    Vector4 {
        x: v.x,
        y: v.y,
        z: v.z,
        w: v.w,
    }
}

/// IEEE-754 binary16 (`hkHalf16`) → `f32` conversion, used by
/// `hknpSingleConstraintSolverSchema::getCurrentRHS`.
fn half_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x3ff) as u32;
    match exp {
        0 => {
            if mant == 0 {
                sign * 0.0
            } else {
                // Subnormal half: 2^-14 * (mant / 1024).
                sign * (mant as f32) * (2.0f32.powi(-24))
            }
        }
        31 => {
            if mant == 0 {
                sign * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => sign * (1.0 + (mant as f32) / 1024.0) * (2.0f32.powi(exp as i32 - 15)),
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::arc_with_non_send_sync)]
    use super::*;
    use crate::base_math::Mat3;
    use crate::phys_solver::constraint_atom::atom::{PtrSlot, Quaternion, REAL_MAX, Vector4};
    use crate::phys_solver::constraint_atom::data::angular_friction::AngularFrictionConstraintData;
    use crate::phys_solver::constraint_atom::data::ball_and_socket::BallAndSocketConstraintData;
    use crate::phys_solver::constraint_atom::data::point_to_plane::PointToPlaneConstraintData;
    use crate::phys_solver::constraint_atom::data::prismatic::PrismaticConstraintData;
    use crate::phys_solver::constraint_atom::data::ragdoll::RagdollConstraintData;
    use crate::phys_solver::constraint_atom::data::{ConstraintData, SolverResults};
    use crate::phys_solver::constraint_atom::schema::{
        AngularFriction1DSchema, AngularLimits1DSchema, AngularMotor1DSchema, AngularMotor3DSchema,
        Bilateral1DSchema, EllipticalLimitSchema, Friction1DSchema, JacobianHeaderSchema,
        LambdaType, LinearMotor1DSchema, OneLinTwoAngJacobian, SchemaStream,
        ShiftSolverResultsPointerSchema, SingleConstraintDirectSolverSchema,
        StableBallSocketSchema, TwoAngJacobian,
    };
    use crate::phys_solver::constraint_atom::solver::body::{AtomSolverBody, AtomSolverBodyType};
    use crate::phys_solver::constraint_atom::solver::setup::setup_constraint;
    use core::mem::size_of;
    use std::sync::Arc;

    fn settings() -> AtomSolverSettings {
        AtomSolverSettings {
            sub_step_delta_time: 1.0 / 120.0,
            micro_step_delta_time: 1.0 / 480.0,
            sub_step_inv_delta_time: 120.0,
            frame_delta_time: 1.0 / 30.0,
            frame_inv_delta_time: 30.0,
            inv_num_steps: 0.25,
            inv_num_steps_times_micro_steps: 0.0625,
            tau: 0.5,
            damping: 0.9,
            rhs_factor: (0.5 / 0.9) * 120.0,
            friction_rhs_factor: (0.25 / 0.9) * 120.0,
        }
    }

    fn body(pos: [f32; 3], vel: [f32; 3], ang: [f32; 3]) -> SolverBodyState {
        SolverBodyState::new(AtomSolverBody {
            body_type: AtomSolverBodyType::RigidBody,
            gravity_factor: 1.0,
            inverse_inertia_mass: Vec4::new(1.0, 1.0, 1.0, 1.0),
            linear_velocity: Vec4::new(vel[0], vel[1], vel[2], 0.0),
            angular_velocity: Vec4::new(ang[0], ang[1], ang[2], 0.0),
            com: Vec4::new(pos[0], pos[1], pos[2], 0.0),
            core_from_world: Mat3::IDENTITY,
            core_q_world: Quaternion::IDENTITY,
        })
    }

    fn bodies() -> [SolverBodyState; 2] {
        [
            body([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
            body([0.0, 2.0, 0.0], [1.0, -2.0, 3.0], [0.5, -1.0, 2.0]),
        ]
    }

    /// Crafts an instance with `header + schemas` and explicitly-sized runtime.
    fn craft(
        data: Arc<dyn ConstraintData>,
        runtime_results: usize,
        num_temps: usize,
        push: impl FnOnce(&mut SchemaStream),
    ) -> ConstraintInstance {
        let mut instance = ConstraintInstance::new(data, 0, 1);
        instance.temps = vec![0.0; num_temps];
        instance.num_temps = num_temps as u8;
        instance
            .runtime
            .resize_zeroed(runtime_results * size_of::<SolverResults>());
        let mut header = JacobianHeaderSchema::default();
        header.init_header(
            0,
            1,
            0,
            0,
            num_temps as u8,
            0,
            PtrSlot(1),
            size_of::<SolverResults>() as u8,
            0,
        );
        header.schema_size_div16 = 1;
        instance.schema.clear();
        let header_offset = instance.schema.push(&header);
        push(&mut instance.schema);
        let end = instance.schema.len();
        assert_eq!(end % 16, 0);
        instance
            .schema
            .get_mut::<JacobianHeaderSchema>(header_offset)
            .schema_size_div16 = (end / 16) as u8;
        instance
    }

    fn close(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() < 1e-5,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn half_decode_matches_ieee_binary16() {
        close(half_to_f32(0x0000), 0.0);
        close(half_to_f32(0x3c00), 1.0);
        close(half_to_f32(0xbc00), -1.0);
        close(half_to_f32(0x4000), 2.0);
        close(half_to_f32(0x3e00), 1.5);
        close(half_to_f32(0x0001), 2.0f32.powi(-24));
        assert!(half_to_f32(0x7c00).is_infinite());
        assert!(half_to_f32(0x7e00).is_nan());
    }

    #[test]
    fn export1_writes_impulse_and_zero_rhs() {
        let mut instance = craft(
            Arc::new(PointToPlaneConstraintData::default()),
            1,
            1,
            |schema| {
                let mut row = Bilateral1DSchema::default();
                row.init_1d_bilateral(OneLinTwoAngJacobian::ZERO, REAL_MAX);
                schema.push(&row);
            },
        );
        instance.temps[0] = 2.75;
        let bodies = bodies();
        let stats = export_constraint(&mut instance, &bodies[0], &bodies[1], &settings());
        assert_eq!(stats.results_written, 1);
        assert_eq!(stats.results_advanced, 1);
        assert_eq!(stats.temps_used, 1);
        assert_eq!(
            instance.runtime.solver_results(0),
            Some(SolverResults {
                impulse_applied: 2.75,
                internal_solver_data: 0.0,
            })
        );
        // Export must not mutate body velocities.
        assert_eq!(bodies[0].body.linear_velocity, Vec4::ZERO);
        assert_eq!(
            bodies[1].body.linear_velocity,
            Vec4::new(1.0, -2.0, 3.0, 0.0)
        );
    }

    #[test]
    fn export2_and_export3_write_all_impulses() {
        let mut instance = craft(
            Arc::new(BallAndSocketConstraintData::default()),
            6,
            5,
            |schema| {
                let mut stable = StableBallSocketSchema::default();
                stable.init_stable_ball_socket();
                schema.push(&stable);
                // Shift past slot 3 and re-use slots 4/5 with an EllipticalLimit.
                let mut skip = ShiftSolverResultsPointerSchema::default();
                skip.init_shift_solver_results_pointer(1);
                schema.push(&skip);
                let mut ellip = EllipticalLimitSchema::default();
                ellip.init_elliptical_limit();
                schema.push(&ellip);
            },
        );
        instance.temps[..3].copy_from_slice(&[1.0, 2.0, 3.0]);
        instance.temps[3..5].copy_from_slice(&[4.0, 5.0]);

        let bodies = bodies();
        let stats = export_constraint(&mut instance, &bodies[0], &bodies[1], &settings());
        assert_eq!(stats.results_written, 5);
        assert_eq!(stats.results_advanced, 6);
        assert_eq!(stats.temps_used, 5);
        // Slot 3 is the hole introduced by ShiftSolverResultsPointer(1).
        assert_eq!(
            instance.runtime.solver_results(3),
            Some(SolverResults::default())
        );
        for (slot, impulse) in [(0, 1.0), (1, 2.0), (2, 3.0), (4, 4.0), (5, 5.0)] {
            assert_eq!(
                instance
                    .runtime
                    .solver_results(slot)
                    .unwrap()
                    .impulse_applied,
                impulse
            );
            assert_eq!(
                instance
                    .runtime
                    .solver_results(slot)
                    .unwrap()
                    .internal_solver_data,
                0.0
            );
        }
    }

    #[test]
    fn shift_pointer_advances_result_cursor() {
        let mut instance = craft(
            Arc::new(PointToPlaneConstraintData::default()),
            3,
            1,
            |schema| {
                let mut skip = ShiftSolverResultsPointerSchema::default();
                skip.init_shift_solver_results_pointer(2);
                schema.push(&skip);
                let mut row = Bilateral1DSchema::default();
                row.init_1d_bilateral(OneLinTwoAngJacobian::ZERO, REAL_MAX);
                schema.push(&row);
            },
        );
        instance.temps[0] = 9.0;
        let bodies = bodies();
        let stats = export_constraint(&mut instance, &bodies[0], &bodies[1], &settings());
        assert_eq!(stats.results_advanced, 3);
        assert_eq!(
            instance.runtime.solver_results(0),
            Some(SolverResults::default())
        );
        assert_eq!(
            instance.runtime.solver_results(2),
            Some(SolverResults {
                impulse_applied: 9.0,
                internal_solver_data: 0.0,
            })
        );
    }

    #[test]
    fn non_exportable_header_skips_results() {
        let mut instance = craft(
            Arc::new(BallAndSocketConstraintData::default()),
            3,
            3,
            |schema| {
                let mut stable = StableBallSocketSchema::default();
                stable.init_stable_ball_socket();
                schema.push(&stable);
            },
        );
        instance.temps.copy_from_slice(&[1.0, 2.0, 3.0]);
        instance
            .schema
            .get_mut::<JacobianHeaderSchema>(0)
            .solver_result = PtrSlot(0);

        let bodies = bodies();
        let stats = export_constraint(&mut instance, &bodies[0], &bodies[1], &settings());
        assert_eq!(stats, ExportStats::default());
        assert!(instance.runtime.snapshot().iter().all(|&b| b == 0));
    }

    #[test]
    fn angular_limit_exports_integrated_last_angle() {
        let mut jac = TwoAngJacobian::ZERO;
        jac.angular[0] = Vector4 {
            x: 1.0,
            y: 0.0,
            z: 0.0,
            w: 1.0,
        };
        jac.angular[1] = Vector4 {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            w: 0.5,
        };
        let mut instance = craft(
            Arc::new(AngularFrictionConstraintData::default()),
            1,
            1,
            |schema| {
                let mut row = AngularLimits1DSchema::default();
                row.init_1d_angular_limits(jac, -1.0, 1.0, 0.5, 0.9);
                schema.push(&row);
            },
        );
        instance.temps[0] = 3.5;
        let mut bodies = bodies();
        bodies[0].sum_angular_velocity = Vec4::new(2.0, 0.0, 0.0, 0.0);
        bodies[1].sum_angular_velocity = Vec4::new(-1.0, 0.0, 0.0, 0.0);
        let info = SolverStepInfo::from_settings(&settings());
        let last_factor = info.inv_num_steps * info.inv_integrate_velocity_factor;
        let mut expected_a = VelocityAccumulator {
            linear_vel: Vec4::ZERO,
            angular_vel: Vec4::ZERO,
            inverse_inertia_mass: Vec4::ZERO,
            sum_linear_vel: Vec4::ZERO,
            sum_angular_vel: Vec4::ZERO,
        };
        let mut expected_b = expected_a;
        bodies[0].load_accumulator(&mut expected_a);
        bodies[1].load_accumulator(&mut expected_b);
        let factor = Vec4::new(
            info.integrate_velocity_factor,
            info.integrate_velocity_factor,
            info.integrate_velocity_factor,
            0.0,
        );
        expected_a.simple_last_integrate(factor, last_factor);
        expected_b.simple_last_integrate(factor, last_factor);
        let expected_last_angle = integrate_angular_rhs(
            &expected_a,
            &expected_b,
            &jac,
            info.delta_time,
            info.sub_step_delta_time * jac.angular[1].w,
        );

        let stats = export_constraint(&mut instance, &bodies[0], &bodies[1], &settings());
        assert_eq!(stats.results_written, 1);
        let result = instance.runtime.solver_results(0).unwrap();
        close(result.impulse_applied, 3.5);
        close(result.internal_solver_data, expected_last_angle);
        assert!(result.internal_solver_data != 0.0);
    }

    #[test]
    fn motors_export_used_impulse_factor() {
        let mut jac = OneLinTwoAngJacobian::ZERO;
        jac.linear = Vector4 {
            x: 1.0,
            y: 0.0,
            z: 0.0,
            w: 0.4,
        };
        let mut instance = craft(
            Arc::new(PrismaticConstraintData::default()),
            2,
            2,
            |schema| {
                let mut row = LinearMotor1DSchema::default();
                let motor = row.init_1d_linear_motor(jac);
                motor.velocity = 2.0;
                schema.push(&row);
            },
        );
        instance.temps.copy_from_slice(&[1.25, 0.5]);
        let mut bodies = bodies();
        bodies[0].sum_linear_velocity = Vec4::new(0.5, 0.0, 0.0, 0.0);
        bodies[1].sum_linear_velocity = Vec4::new(-0.5, 0.0, 0.0, 0.0);

        // Hand-computed from hknpConstraintAtomSolver.cpp:791-794:
        // rhs = jac.rhs() + numSteps*velocity = 0.4 + 4*2.0 = 8.4,
        // oldRhs = (1/120)*8.4 = 7/100.
        // simpleLastIntegrate: sum'_a.x = 0.1, sum'_b = (0.15, -0.5, 0.75),
        // so (sum'_a - sum'_b) . jac.linear = -0.05 -> vel = -0.05.
        // rhs0 = 0.5 * (7/100 - (-0.05)/30) = 43/1200.
        let stats = export_constraint(&mut instance, &bodies[0], &bodies[1], &settings());
        assert_eq!(stats.results_written, 1);
        let result = instance.runtime.solver_results(0).unwrap();
        close(result.impulse_applied, 1.25);
        close(result.internal_solver_data, 43.0 / 1200.0);
        assert!(result.internal_solver_data != 0.0);

        // 1D angular motor and angular friction use the same factor semantics.
        let mut ang_jac = TwoAngJacobian::ZERO;
        ang_jac.angular[1].w = 0.25;
        let mut ang_instance = craft(
            Arc::new(AngularFrictionConstraintData::default()),
            2,
            2,
            |schema| {
                let mut row = AngularMotor1DSchema::default();
                let motor = row.init_1d_angular_motor(ang_jac);
                motor.velocity = 3.0;
                schema.push(&row);
            },
        );
        ang_instance.temps.copy_from_slice(&[0.75, 0.25]);
        let stats = export_constraint(&mut ang_instance, &bodies[0], &bodies[1], &settings());
        assert_eq!(stats.results_written, 1);
        let result = ang_instance.runtime.solver_results(0).unwrap();
        close(result.impulse_applied, 0.75);
        // jac.angular[1] = (0,0,0,0.25) has zero xyz lanes, so vel = 0;
        // oldRhs = (1/120) * (0.25 + 4 * 3.0) = 49/480;
        // rhsa = 0.25 * (49/480 - 0) = 49/1920.
        close(result.internal_solver_data, 49.0 / 1920.0);
    }

    #[test]
    fn friction_exports_used_impulse_factor() {
        let mut jac = OneLinTwoAngJacobian::ZERO;
        jac.linear = Vector4 {
            x: 0.0,
            y: 1.0,
            z: 0.0,
            w: 0.3,
        };
        let mut instance = craft(
            Arc::new(PointToPlaneConstraintData::default()),
            2,
            2,
            |schema| {
                let mut row = Friction1DSchema::default();
                row.init_1d_friction(jac, 10.0);
                schema.push(&row);
            },
        );
        instance.temps.copy_from_slice(&[1.5, 0.4]);
        let bodies = bodies();
        let stats = export_constraint(&mut instance, &bodies[0], &bodies[1], &settings());
        assert_eq!(stats.results_written, 1);
        assert_eq!(stats.results_advanced, 2);
        let result = instance.runtime.solver_results(0).unwrap();
        close(result.impulse_applied, 1.5);
        // sum'_lin_b.y = 0.25 * (-2.0) = -0.5 -> vel = 0.5;
        // oldRhs = ((0.9/0.5)/120) * 0.3 = 0.0045;
        // rhs0 = 0.4 * (0.0045 - 0.5/30) = -73/15000.
        close(result.internal_solver_data, -73.0 / 15000.0);

        // AngularFriction1D uses integrateAngularRhs with rhs = jac.angular[1].w.
        let mut ang_jac = TwoAngJacobian::ZERO;
        ang_jac.angular[0] = Vector4 {
            x: 1.0,
            y: 0.0,
            z: 0.0,
            w: 0.0,
        };
        ang_jac.angular[1] = Vector4 {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            w: 0.25,
        };
        let mut ang_instance = craft(
            Arc::new(AngularFrictionConstraintData::default()),
            2,
            2,
            |schema| {
                let mut row = AngularFriction1DSchema::default();
                row.init_1d_angular_friction(ang_jac, 10.0);
                schema.push(&row);
            },
        );
        ang_instance.temps.copy_from_slice(&[0.75, 0.5]);
        let stats = export_constraint(&mut ang_instance, &bodies[0], &bodies[1], &settings());
        assert_eq!(stats.results_written, 1);
        assert_eq!(stats.results_advanced, 2);
        let result = ang_instance.runtime.solver_results(0).unwrap();
        close(result.impulse_applied, 0.75);
        // angular[0] = (1,0,0,0), angular[1] = (0,0,0,0.25) -> vel = sum'_a.x = 0;
        // oldRhs = ((0.9/0.5)/120) * 0.25 = 0.00375;
        // rhsa = 0.5 * 0.00375 = 3/1600.
        close(result.internal_solver_data, 3.0 / 1600.0);
    }

    #[test]
    fn three_d_angular_motor_exports_three_results_and_six_slot_stride() {
        // tau=0.5, damping=1.0 -> integrateFactor=0.5, lastIntegFactor=0.5,
        // vFactor=1.0, so sum' = 0.25*(w + sum) and integrated angular = w + sum'.
        let mut cfg = settings();
        cfg.tau = 0.5;
        cfg.damping = 1.0;
        let mut instance = craft(Arc::new(RagdollConstraintData::default()), 7, 7, |schema| {
            let mut row = AngularMotor3DSchema::default();
            row.init_3d_angular_motor();
            row.data.y = 1.0;
            row.data.z = 0.5;
            row.normalized_error_vector = Vector4 {
                x: 1.0,
                y: -0.5,
                z: 0.25,
                w: 0.0,
            };
            row.motor_solver_info.velocity = 1.5;
            schema.push(&row);
            let mut tail = Bilateral1DSchema::default();
            tail.init_1d_bilateral(OneLinTwoAngJacobian::ZERO, REAL_MAX);
            schema.push(&tail);
        });
        instance
            .temps
            .copy_from_slice(&[1.0, 0.8, 2.0, 0.5, 3.0, 0.25, 4.0]);
        let mut bodies = bodies();
        bodies[0].body.angular_velocity = Vec4::new(1.0, 1.0, 1.0, 0.0);
        bodies[0].sum_angular_velocity = Vec4::new(1.0, 0.0, -0.5, 0.0);
        bodies[1].body.angular_velocity = Vec4::new(0.25, 1.5, 0.75, 0.0);
        bodies[1].sum_angular_velocity = Vec4::new(4.75, -2.5, 0.75, 0.0);
        let stats = export_constraint(&mut instance, &bodies[0], &bodies[1], &cfg);
        assert_eq!(stats.results_written, 4);
        assert_eq!(stats.results_advanced, 7);
        assert_eq!(stats.temps_used, 7);
        close(
            instance.runtime.solver_results(0).unwrap().impulse_applied,
            1.0,
        );
        close(
            instance.runtime.solver_results(2).unwrap().impulse_applied,
            2.0,
        );
        close(
            instance.runtime.solver_results(4).unwrap().impulse_applied,
            3.0,
        );
        close(
            instance.runtime.solver_results(6).unwrap().impulse_applied,
            4.0,
        );

        // Hand-computed from hknpConstraintAtomSolver.cpp:696-725:
        // sum'_a = (0.5, 0.25, 0.125), sum'_b = (1.25, -0.25, 0.375); both
        // bodies' integrated angular velocity is (1.5, 1.25, 1.125), so
        // rot_a == rot_b -> p_ab = I -> UA = -I, UB = I ->
        // angVelocityComp = sum'_b - sum'_a = (0.75, -0.5, 0.25).
        // rhs = dir*(data.y*data.z) - dir*(velocity*numSteps)
        //     = dir*(0.5 - 6.0) = (-5.5, 2.75, -1.375).
        // rhsa_i = usedImpulseFactor_i * ((1/120)*rhs_i - (1/30)*angVelocityComp_i).
        // Subtracting angVelocityComp from rhs too would shift each value by
        // -usedImpulseFactor_i * (1/120)*angVelocityComp_i (~5e-3 / 2.08e-3 / 5.2e-4).
        close(
            instance
                .runtime
                .solver_results(0)
                .unwrap()
                .internal_solver_data,
            -17.0 / 300.0,
        );
        close(
            instance
                .runtime
                .solver_results(2)
                .unwrap()
                .internal_solver_data,
            19.0 / 960.0,
        );
        close(
            instance
                .runtime
                .solver_results(4)
                .unwrap()
                .internal_solver_data,
            -19.0 / 3840.0,
        );
    }

    #[test]
    fn direct_solver_export_writes_initialized_lambdas_and_ang_limit() {
        let mut instance = craft(
            Arc::new(BallAndSocketConstraintData::default()),
            6,
            6,
            |schema| {
                let mut row = SingleConstraintDirectSolverSchema::default();
                row.init_single_constraint_solver();
                row.lambda_infos[0].lambda_type = LambdaType::BallAndSocket;
                row.lambda_infos[1].lambda_type = LambdaType::AngLimit;
                row.lambda_infos[1].current_rhs = 0x3c00; // half(1.0)
                row.lambda_infos[1].lambda_compressed_info = 0x04; // axis Y (bits2..3)
                schema.push(&row);
            },
        );
        instance.temps[..2].copy_from_slice(&[2.0, 3.0]);
        let bodies = bodies();
        let stats = export_constraint(&mut instance, &bodies[0], &bodies[1], &settings());
        assert_eq!(stats.results_written, 2);
        assert_eq!(stats.results_advanced, 2);
        assert_eq!(stats.temps_used, 6);
        assert_eq!(
            instance.runtime.solver_results(0),
            Some(SolverResults {
                impulse_applied: 2.0,
                internal_solver_data: 0.0,
            })
        );
        assert_eq!(
            instance.runtime.solver_results(1).unwrap().impulse_applied,
            3.0
        );
        // With settings(): sum' = (tau/damping) * 0.45 * w = 0.25 * w, so
        // sum'_b = (0.125, -0.25, 0.5). Axis Y -> vel = -sum'_b.y = 0.25,
        // oldAngle = -1.0, lastAngle = -1.0 - 0.25 / 30 = -121/120.
        close(
            instance
                .runtime
                .solver_results(1)
                .unwrap()
                .internal_solver_data,
            -121.0 / 120.0,
        );
        for slot in 2..6 {
            assert_eq!(
                instance.runtime.solver_results(slot),
                Some(SolverResults::default())
            );
        }
    }

    #[test]
    fn direct_solver_ang_limit_axis_index_uses_bit2_to_bit3() {
        let mut cfg = settings();
        cfg.tau = 0.5;
        cfg.damping = 1.0;
        let mut bodies = bodies();
        bodies[0].body.angular_velocity = Vec4::ZERO;
        bodies[0].sum_angular_velocity = Vec4::new(2.0, 4.0, 6.0, 0.0);
        bodies[1].body.angular_velocity = Vec4::ZERO;
        bodies[1].sum_angular_velocity = Vec4::new(0.0, 1.0, 2.0, 0.0);

        // bit0 = isSignFlipped, bit1 = hasSecondRHS, bits2..3 = axisIndex.
        let run = |bits: u8| {
            let mut instance = craft(
                Arc::new(BallAndSocketConstraintData::default()),
                6,
                6,
                |schema| {
                    let mut row = SingleConstraintDirectSolverSchema::default();
                    row.init_single_constraint_solver();
                    row.lambda_infos[0].lambda_type = LambdaType::AngLimit;
                    row.lambda_infos[0].current_rhs = 0x3c00; // half(1.0) -> oldAngle = -1.0
                    row.lambda_infos[0].lambda_compressed_info = bits;
                    schema.push(&row);
                },
            );
            instance.temps[0] = 1.25;
            let stats = export_constraint(&mut instance, &bodies[0], &bodies[1], &cfg);
            assert_eq!(stats.results_written, 1);
            assert_eq!(stats.results_advanced, 1);
            let result = instance.runtime.solver_results(0).unwrap();
            assert_eq!(result.impulse_applied, 1.25);
            result.internal_solver_data
        };

        // sum' = 0.25 * sum -> diff = sum'_a - sum'_b = (0.5, 0.75, 1.0);
        // lastAngle = -1.0 - (diff . axis) * (1/30).
        let expected_x = -61.0 / 60.0;
        let expected_y = -41.0 / 40.0;
        let expected_z = -31.0 / 30.0;
        assert_ne!(expected_y, expected_x);
        assert_ne!(expected_z, expected_x);
        for bits in 0x00..=0x03 {
            close(run(bits), expected_x);
        }
        for bits in 0x04..=0x07 {
            close(run(bits), expected_y);
        }
        for bits in 0x08..=0x0b {
            close(run(bits), expected_z);
        }
    }

    #[test]
    fn direct_solver_export_leaves_holes_for_uninitialized_lambdas() {
        let mut cfg = settings();
        cfg.tau = 0.5;
        cfg.damping = 1.0;
        let mut instance = craft(
            Arc::new(BallAndSocketConstraintData::default()),
            6,
            6,
            |schema| {
                let mut row = SingleConstraintDirectSolverSchema::default();
                row.init_single_constraint_solver();
                row.lambda_infos[0].lambda_type = LambdaType::BallAndSocket;
                row.lambda_infos[3].lambda_type = LambdaType::AngLimit;
                row.lambda_infos[3].current_rhs = 0x3c00; // half(1.0) -> oldAngle = -1.0
                row.lambda_infos[3].lambda_compressed_info = 0x04; // axis Y
                schema.push(&row);
            },
        );
        instance
            .temps
            .copy_from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let mut bodies = bodies();
        bodies[0].body.angular_velocity = Vec4::ZERO;
        bodies[0].sum_angular_velocity = Vec4::ZERO;
        bodies[1].body.angular_velocity = Vec4::ZERO;
        bodies[1].sum_angular_velocity = Vec4::ZERO;

        let stats = export_constraint(&mut instance, &bodies[0], &bodies[1], &cfg);
        assert_eq!(stats.results_written, 2);
        assert_eq!(stats.results_advanced, 2);
        assert_eq!(stats.temps_used, 6);
        assert_eq!(
            instance.runtime.solver_results(0),
            Some(SolverResults {
                impulse_applied: 1.0,
                internal_solver_data: 0.0,
            })
        );
        assert_eq!(
            instance.runtime.solver_results(3),
            Some(SolverResults {
                impulse_applied: 4.0,
                internal_solver_data: -1.0,
            })
        );
        for hole in [1, 2, 4, 5] {
            assert_eq!(
                instance.runtime.solver_results(hole),
                Some(SolverResults::default()),
                "uninitialized lambda hole {hole} must stay untouched"
            );
        }
    }

    #[test]
    fn setup_iterate_export_keeps_runtime_budget_and_is_deterministic() {
        let data: Arc<dyn ConstraintData> = Arc::new(RagdollConstraintData::default());
        let mut instance = ConstraintInstance::new(data, 0, 1);
        let bodies = bodies();
        setup_constraint(&mut instance, &bodies, &settings());
        for (i, temp) in instance.temps.iter_mut().enumerate().take(4) {
            *temp = (i + 1) as f32 * 0.25;
        }
        let stats = export_constraint(&mut instance, &bodies[0], &bodies[1], &settings());
        assert!(stats.results_advanced > 0);
        assert!(
            stats.results_advanced <= instance.info.info.num_solver_results as usize,
            "{:?} exported {} results, runtime reserves {}",
            instance.data.constraint_type(),
            stats.results_advanced,
            instance.info.info.num_solver_results
        );
        assert!(stats.temps_used <= instance.num_temps as usize);
        let snapshot = instance.runtime.snapshot();

        let stats2 = export_constraint(&mut instance, &bodies[0], &bodies[1], &settings());
        assert_eq!(stats, stats2);
        assert_eq!(instance.runtime.snapshot(), snapshot);
    }

    #[test]
    fn batch_export_matches_per_constraint_export() {
        let data: Arc<dyn ConstraintData> = Arc::new(RagdollConstraintData::default());
        let bodies = bodies();
        let mut batch = vec![
            ConstraintInstance::new(Arc::clone(&data), 0, 1),
            ConstraintInstance::new(Arc::clone(&data), 1, 0),
        ];
        for instance in &mut batch {
            setup_constraint(instance, &bodies, &settings());
            instance.temps.fill(0.375);
        }
        export_constraints(&mut batch, &bodies, &settings());

        for instance in &mut batch {
            let mut single =
                ConstraintInstance::new(Arc::clone(&data), instance.body_a, instance.body_b);
            setup_constraint(&mut single, &bodies, &settings());
            single.temps.fill(0.375);
            export_constraint(
                &mut single,
                &bodies[instance.body_a],
                &bodies[instance.body_b],
                &settings(),
            );
            assert_eq!(single.runtime.snapshot(), instance.runtime.snapshot());
        }
    }

    #[test]
    #[should_panic(expected = "exporting schema Goto is not implemented")]
    fn unimplemented_export_schema_panics_explicitly() {
        let mut instance = craft(
            Arc::new(PointToPlaneConstraintData::default()),
            1,
            0,
            |schema| {
                let mut goto = crate::phys_solver::constraint_atom::schema::GotoSchema::default();
                goto.init_goto(0);
                schema.push(&goto);
            },
        );
        let bodies = bodies();
        export_constraint(&mut instance, &bodies[0], &bodies[1], &settings());
    }
}
