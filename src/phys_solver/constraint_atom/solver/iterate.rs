//! Per-constraint Jacobian stream iteration
//! (`hknpConstraintAtomSolver::solveJacobiansImpl`).
//!
//! One constraint's built schema stream is walked schema by schema, mutating a
//! pair of [`VelocityAccumulator`]s. The scalars each solve row needs
//! (`hknpSolverElemTemp`) live in the instance's own `temps` buffer: the SDK
//! advances the pointer by the header's full `num_temps` to skip a constraint
//! during export, which a per-instance buffer makes implicit here.
//!
//! # Link flipping
//!
//! The SDK picks its accumulator streams with
//! `solverVel[flipped] + bodyASolverIndex` / `solverVel[1 - flipped] + ...`;
//! the flip selects a velocity-stream **base**, not the physical body identity
//! (the two `hknpSolverVelocity` arrays are per-cell copies of the same bodies).
//! With the single-buffer model here both bodies arrive as the header's A/B
//! indices, so the flag is a no-op and every schema's A side stays on
//! `body_a`. P5's per-cell streams should apply it as an index offset, never as
//! a reference swap.
//!
//! # Solver results
//!
//! The C++ advances a raw `hknpSolverResults*`. In Rust that pointer is a
//! layout placeholder resolved through the instance runtime during export
//! (P4d). P4b/P4c reproduce the cursor arithmetic: every solved schema
//! advances by its `Results` slot count and
//! [`ShiftSolverResultsPointerSchema`] advances by its skip count.

use crate::base_math::Vec4;

use crate::phys_solver::constraint_atom::instance::ConstraintInstance;
use crate::phys_solver::constraint_atom::schema::{
    Angular1DSchema, AngularFriction1DSchema, AngularLimits1DSchema, AngularMotor1DSchema,
    AngularMotor3DSchema, AngularUserTau1DSchema, Bilateral1DSchema, BilateralUserTau1DSchema,
    ConeLimitSchema, DeformableAng3DSchema, DeformableLin3DSchema, EllipticalLimitSchema,
    Friction1DSchema, HEADER_BLOCK_SIZE, JacobianHeaderSchema, JacobianSchema,
    LinearLimits1DSchema, LinearMotor1DSchema, SchemaType, SetCenterOfMassSchema, SetMassSchema,
    ShiftSolverResultsPointerSchema, StableAngular3DSchema, StableBallSocketSchema,
    StablePulleySchema, StableStiffSpringSchema, schema_num_solver_elem_temps, schema_size,
};
use crate::phys_solver::constraint_atom::solver::body::{SolverBodyState, VelocityAccumulator};
use crate::phys_solver::constraint_atom::solver_info::{AtomSolverSettings, SolverStepInfo};

use super::angular::{
    solve_1d_angular, solve_1d_angular_friction, solve_1d_angular_limits, solve_1d_angular_motor,
    solve_1d_angular_user_tau, solve_3d_angular_motor, solve_stable_angular_3d,
};
use super::internal::rotate_matrix;
use super::limits::{
    solve_cone_limit, solve_deformable_ang_3d, solve_deformable_lin_3d, solve_elliptical_limit,
};
use super::linear::{
    solve_1d_bilateral, solve_1d_bilateral_user_tau, solve_1d_bilateral_with_limit,
    solve_1d_friction, solve_1d_linear_limits, solve_1d_linear_motor,
};
use super::stable::{solve_stable_ball_socket, solve_stable_pulley, solve_stable_stiff_spring};

/// One solver iteration's position in the sub-step sequence.
///
/// `current_step` is consumed by the motor rows (P4c); `is_last_iteration` by
/// export (P4d).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)] // wired into the island solver in P4d/P5.
pub(crate) struct SolverStep {
    pub current_step: i32,
    pub is_last_iteration: bool,
}

/// What one constraint iteration consumed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[allow(dead_code)] // fields are consumed by the island solver in P4d/P5.
pub(crate) struct IterationStats {
    /// Scalar temps consumed (`hknpSolverElemTemp` slots).
    pub temps_used: usize,
    /// Solver-result slots the stream advanced over.
    pub results_advanced: usize,
}

/// Solver-result slots each schema advances (`hknpJacobianSchemaInfo::*::Results`).
/// The control schemas and modifiers report zero; `ShiftSolverResultsPointer`
/// advances by its own skip count instead (handled in the walker).
#[allow(dead_code)] // wired into the island solver in P4d/P5.
const SCHEMA_NUM_SOLVER_RESULTS: [u8; SchemaType::Max as usize] = [
    0, // End
    0, // Header
    0, // Goto
    0, // ShiftSolverResultsPointer (dynamic skip)
    1, // Bilateral1D
    1, // BilateralWithImpulseLimit
    1, // BilateralUserTau1D
    1, // LinearLimits1D
    2, // Friction1D
    2, // LinearMotor1D
    1, // Pulley1D
    1, // Angular1D
    1, // AngularUserTau1D
    1, // AngularLimits1D
    2, // AngularFriction1D
    2, // AngularMotor1D
    6, // AngularMotor3D
    3, // StableBallSocket
    1, // StableStiffSpring
    0, // Friction2D
    0, // Friction3D
    0, // SetMass
    0, // SetCenterOfMass
    3, // Angular3D
    3, // DeformableLin3D
    3, // DeformableAng3D
    2, // EllipticalLimit
    0, // TimerVolumeBegin
    0, // TimerVolumeEnd
    0, // WheelFriction
    1, // ConeLimit
    6, // SingleConstraintDirectSolver
    1, // StablePulley
];

#[allow(dead_code)] // wired into the island solver in P4d/P5.
fn schema_num_solver_results(ty: SchemaType) -> usize {
    SCHEMA_NUM_SOLVER_RESULTS[ty as usize] as usize
}

/// The five all-zero accumulator lanes.
#[allow(dead_code)] // wired into the island solver in P4d/P5.
fn zero_accumulator() -> VelocityAccumulator {
    VelocityAccumulator {
        linear_vel: Vec4::ZERO,
        angular_vel: Vec4::ZERO,
        inverse_inertia_mass: Vec4::ZERO,
        sum_linear_vel: Vec4::ZERO,
        sum_angular_vel: Vec4::ZERO,
    }
}

/// Walks one constraint's schema stream, solving its rows in place.
///
/// Accumulators are loaded from `body_a`/`body_b` and only the linear/angular
/// velocities are stored back (`hknpVelocityAccumulator::store`); the summed
/// velocities are per-iteration arena data, not body state.
#[allow(dead_code)] // wired into the island solver in P4d/P5.
pub(crate) fn iterate_constraint(
    instance: &mut ConstraintInstance,
    body_a: &mut SolverBodyState,
    body_b: &mut SolverBodyState,
    settings: &AtomSolverSettings,
    step: SolverStep,
) -> IterationStats {
    let info = SolverStepInfo::from_settings(settings);

    // P4d reads `is_last_iteration`; P4c consumes `current_step` in the motors.
    let _ = step.is_last_iteration;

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

    // `schemasEnd = header + (m_schemaSizeDiv16 << 4)`.
    let schemas_end = header.schema_size_div16 as usize * 16;
    assert!(
        schemas_end >= HEADER_BLOCK_SIZE,
        "constraint {} header declares {schemas_end} schema bytes, below the header",
        instance.constraint_index
    );
    assert!(
        schemas_end <= schema_len,
        "constraint {} header declares {schemas_end} schema bytes but the stream is {schema_len}",
        instance.constraint_index
    );

    // `is_link_flipped` selects the SDK velocity-stream base; the single-buffer
    // model already hands us the header's A/B bodies, so no swap is needed.
    let mut ma = zero_accumulator();
    let mut mb = zero_accumulator();
    body_a.load_accumulator(&mut ma);
    body_b.load_accumulator(&mut mb);

    let schema = &instance.schema;
    let temps = &mut instance.temps;
    let temps_budget = header.num_temps as usize;
    let mut temps_cursor = 0usize;
    let mut results_advanced = 0usize;

    let mut com = HEADER_BLOCK_SIZE;
    while com < schemas_end {
        let ty = schema.schema_type_at(com);
        let needed = schema_num_solver_elem_temps(ty).unwrap_or(0) as usize;
        assert!(
            temps_cursor + needed <= temps_budget,
            "schema {ty:?} needs {needed} solver temps but only {} of the constraint's {temps_budget} remain",
            temps_budget.saturating_sub(temps_cursor)
        );
        assert!(
            temps_cursor + needed <= temps.len(),
            "schema {ty:?} needs {needed} solver temps but the buffer holds {}",
            temps.len()
        );

        match ty {
            // Dummy terminator used to help the SDK compiler; no work.
            SchemaType::End => {}

            SchemaType::ShiftSolverResultsPointer => {
                let sc = schema.get::<ShiftSolverResultsPointerSchema>(com);
                results_advanced += sc.num_solver_results_to_skip as usize;
            }

            SchemaType::SetMass => {
                let sc = schema.get::<SetMassSchema>(com);
                ma.inverse_inertia_mass = Vec4::new(
                    sc.inv_mass0.x,
                    sc.inv_mass0.y,
                    sc.inv_mass0.z,
                    sc.inv_mass0.w,
                );
                mb.inverse_inertia_mass = Vec4::new(
                    sc.inv_mass1.x,
                    sc.inv_mass1.y,
                    sc.inv_mass1.z,
                    sc.inv_mass1.w,
                );
            }

            SchemaType::SetCenterOfMass => {
                let sc = schema.get::<SetCenterOfMassSchema>(com);
                let delta_vel_a = rotate_matrix(&sc.ang_to_lin_vel_a, ma.angular_vel);
                let delta_vel_b = rotate_matrix(&sc.ang_to_lin_vel_b, mb.angular_vel);
                let delta_sum_vel_a = rotate_matrix(&sc.ang_to_lin_vel_a, ma.sum_angular_vel);
                let delta_sum_vel_b = rotate_matrix(&sc.ang_to_lin_vel_b, mb.sum_angular_vel);

                ma.linear_vel += delta_vel_a;
                ma.sum_linear_vel += delta_sum_vel_a;

                mb.linear_vel += delta_vel_b;
                // The SDK adds B's angular delta to `m_sumAngularVel` (the
                // linear slot is unused here); mirrored verbatim.
                mb.sum_angular_vel += delta_sum_vel_b;
            }

            // No monitor stream in Rust; the timer schemas have no solve work.
            SchemaType::TimerVolumeBegin | SchemaType::TimerVolumeEnd => {}

            SchemaType::Bilateral1D => {
                let sc = schema.get::<Bilateral1DSchema>(com);
                solve_1d_bilateral(sc, &mut ma, &mut mb, &mut temps[temps_cursor..]);
                results_advanced += schema_num_solver_results(ty);
            }
            SchemaType::BilateralWithImpulseLimit => {
                // Shares `hknpJacobian1dBilateralSchema`'s layout.
                let sc = schema.get::<Bilateral1DSchema>(com);
                solve_1d_bilateral_with_limit(sc, &mut ma, &mut mb, &mut temps[temps_cursor..]);
                results_advanced += schema_num_solver_results(ty);
            }
            SchemaType::BilateralUserTau1D => {
                let sc = schema.get::<BilateralUserTau1DSchema>(com);
                solve_1d_bilateral_user_tau(
                    sc,
                    &info,
                    &mut ma,
                    &mut mb,
                    &mut temps[temps_cursor..],
                );
                results_advanced += schema_num_solver_results(ty);
            }
            SchemaType::LinearLimits1D => {
                let sc = schema.get::<LinearLimits1DSchema>(com);
                solve_1d_linear_limits(sc, &info, &mut ma, &mut mb, &mut temps[temps_cursor..]);
                results_advanced += schema_num_solver_results(ty);
            }
            SchemaType::Friction1D => {
                let sc = schema.get::<Friction1DSchema>(com);
                solve_1d_friction(sc, &mut ma, &mut mb, &mut temps[temps_cursor..]);
                results_advanced += schema_num_solver_results(ty);
            }
            SchemaType::LinearMotor1D => {
                let sc = schema.get::<LinearMotor1DSchema>(com);
                solve_1d_linear_motor(
                    sc,
                    &info,
                    step.current_step,
                    &mut ma,
                    &mut mb,
                    &mut temps[temps_cursor..],
                );
                results_advanced += schema_num_solver_results(ty);
            }

            SchemaType::Angular1D => {
                let sc = schema.get::<Angular1DSchema>(com);
                solve_1d_angular(sc, &mut ma, &mut mb, &mut temps[temps_cursor..]);
                results_advanced += schema_num_solver_results(ty);
            }
            SchemaType::AngularUserTau1D => {
                let sc = schema.get::<AngularUserTau1DSchema>(com);
                solve_1d_angular_user_tau(sc, &info, &mut ma, &mut mb, &mut temps[temps_cursor..]);
                results_advanced += schema_num_solver_results(ty);
            }
            SchemaType::AngularLimits1D => {
                let sc = schema.get::<AngularLimits1DSchema>(com);
                solve_1d_angular_limits(sc, &info, &mut ma, &mut mb, &mut temps[temps_cursor..]);
                results_advanced += schema_num_solver_results(ty);
            }
            SchemaType::AngularFriction1D => {
                let sc = schema.get::<AngularFriction1DSchema>(com);
                solve_1d_angular_friction(sc, &mut ma, &mut mb, &mut temps[temps_cursor..]);
                results_advanced += schema_num_solver_results(ty);
            }
            SchemaType::AngularMotor1D => {
                let sc = schema.get::<AngularMotor1DSchema>(com);
                solve_1d_angular_motor(
                    sc,
                    &info,
                    step.current_step,
                    &mut ma,
                    &mut mb,
                    &mut temps[temps_cursor..],
                );
                results_advanced += schema_num_solver_results(ty);
            }
            SchemaType::AngularMotor3D => {
                let sc = schema.get::<AngularMotor3DSchema>(com);
                solve_3d_angular_motor(
                    sc,
                    &info,
                    step.current_step,
                    &mut ma,
                    &mut mb,
                    &mut temps[temps_cursor..],
                );
                results_advanced += schema_num_solver_results(ty);
            }

            SchemaType::StableBallSocket => {
                let sc = schema.get::<StableBallSocketSchema>(com);
                solve_stable_ball_socket(sc, &info, &mut ma, &mut mb, &mut temps[temps_cursor..]);
                results_advanced += schema_num_solver_results(ty);
            }
            SchemaType::StableStiffSpring => {
                let sc = schema.get::<StableStiffSpringSchema>(com);
                solve_stable_stiff_spring(sc, &info, &mut ma, &mut mb, &mut temps[temps_cursor..]);
                results_advanced += schema_num_solver_results(ty);
            }
            SchemaType::Angular3D => {
                let sc = schema.get::<StableAngular3DSchema>(com);
                solve_stable_angular_3d(sc, &info, &mut ma, &mut mb, &mut temps[temps_cursor..]);
                results_advanced += schema_num_solver_results(ty);
            }
            SchemaType::DeformableLin3D => {
                let sc = schema.get::<DeformableLin3DSchema>(com);
                solve_deformable_lin_3d(sc, &info, &mut ma, &mut mb, &mut temps[temps_cursor..]);
                results_advanced += schema_num_solver_results(ty);
            }
            SchemaType::DeformableAng3D => {
                let sc = schema.get::<DeformableAng3DSchema>(com);
                solve_deformable_ang_3d(sc, &info, &mut ma, &mut mb, &mut temps[temps_cursor..]);
                results_advanced += schema_num_solver_results(ty);
            }
            SchemaType::EllipticalLimit => {
                let sc = schema.get::<EllipticalLimitSchema>(com);
                solve_elliptical_limit(sc, &info, &mut ma, &mut mb, &mut temps[temps_cursor..]);
                results_advanced += schema_num_solver_results(ty);
            }
            SchemaType::ConeLimit => {
                let sc = schema.get::<ConeLimitSchema>(com);
                solve_cone_limit(sc, &info, &mut ma, &mut mb, &mut temps[temps_cursor..]);
                results_advanced += schema_num_solver_results(ty);
            }
            SchemaType::SingleConstraintDirectSolver => {
                unimplemented!("runtime direct solver solve is P7");
            }
            SchemaType::StablePulley => {
                let sc = schema.get::<StablePulleySchema>(com);
                solve_stable_pulley(sc, &info, &mut ma, &mut mb, &mut temps[temps_cursor..]);
                results_advanced += schema_num_solver_results(ty);
            }

            // Contact friction and 1D pulley have no iterate switch row in the
            // SDK; Goto is still compiler-only. Never skip silently.
            SchemaType::Friction2D
            | SchemaType::Friction3D
            | SchemaType::WheelFriction
            | SchemaType::Pulley1D => {
                unimplemented!("schema {ty:?} has no SDK iterate row");
            }
            other => unimplemented!("schema {other:?} has no solver row in P4c"),
        }

        temps_cursor += needed;
        com += schema_size(ty);
    }

    body_a.store_accumulator(&ma);
    body_b.store_accumulator(&mb);

    assert!(
        results_advanced <= instance.info.info.num_solver_results.max(0) as usize,
        "constraint {} advanced {results_advanced} solver results but only {} were allocated",
        instance.constraint_index,
        instance.info.info.num_solver_results.max(0)
    );

    IterationStats {
        temps_used: temps_cursor,
        results_advanced,
    }
}

/// Iterates every constraint in slice order (the serial path).
///
/// Resolves each instance's body indices into `bodies`; the two indices must be
/// in bounds and distinct.
#[allow(dead_code)] // wired into the island solver in P4d/P5.
pub(crate) fn iterate_constraints(
    instances: &mut [ConstraintInstance],
    bodies: &mut [SolverBodyState],
    settings: &AtomSolverSettings,
    step: SolverStep,
) {
    for instance in instances {
        let (body_a, body_b) = body_pair(bodies, instance.body_a, instance.body_b);
        iterate_constraint(instance, body_a, body_b, settings, step);
    }
}

/// Splits `bodies` into the two distinct mutable states the constraint names.
#[allow(dead_code)] // wired into the island solver in P4d/P5.
fn body_pair(
    bodies: &mut [SolverBodyState],
    index_a: usize,
    index_b: usize,
) -> (&mut SolverBodyState, &mut SolverBodyState) {
    assert!(
        index_a < bodies.len() && index_b < bodies.len(),
        "constraint body indices ({index_a}, {index_b}) exceed the {} solver bodies",
        bodies.len()
    );
    assert_ne!(
        index_a, index_b,
        "constraint references solver body {index_a} for both A and B"
    );
    if index_a < index_b {
        let (low, high) = bodies.split_at_mut(index_b);
        (&mut low[index_a], &mut high[0])
    } else {
        let (low, high) = bodies.split_at_mut(index_a);
        (&mut high[0], &mut low[index_b])
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::arc_with_non_send_sync)] // families are single-threaded in this pipeline
    use super::*;
    use crate::base_math::{Mat3, Vec4};
    use crate::phys_solver::constraint_atom::atom::{
        PtrSlot, Quaternion, REAL_MAX, RotationMatrix3, Vector4,
    };
    use crate::phys_solver::constraint_atom::data::angular_friction::AngularFrictionConstraintData;
    use crate::phys_solver::constraint_atom::data::ball_and_socket::BallAndSocketConstraintData;
    use crate::phys_solver::constraint_atom::data::deformable_fixed::DeformableFixedConstraintData;
    use crate::phys_solver::constraint_atom::data::fixed::FixedConstraintData;
    use crate::phys_solver::constraint_atom::data::hinge::HingeConstraintData;
    use crate::phys_solver::constraint_atom::data::limited_hinge::LimitedHingeConstraintData;
    use crate::phys_solver::constraint_atom::data::point_to_plane::PointToPlaneConstraintData;
    use crate::phys_solver::constraint_atom::data::prismatic::PrismaticConstraintData;
    use crate::phys_solver::constraint_atom::data::pulley::PulleyConstraintData;
    use crate::phys_solver::constraint_atom::data::ragdoll::RagdollConstraintData;
    use crate::phys_solver::constraint_atom::data::six_dof::{
        AxisIdentifier, AxisMode, SixDofConstraintData,
    };
    use crate::phys_solver::constraint_atom::data::stiff_spring::StiffSpringConstraintData;
    use crate::phys_solver::constraint_atom::data::{ConstraintData, SolverResults};
    use crate::phys_solver::constraint_atom::motor::{
        PositionConstraintMotor, VelocityConstraintMotor,
    };
    use crate::phys_solver::constraint_atom::schema::{
        GotoSchema, OneLinTwoAngJacobian, SchemaStream, SingleConstraintDirectSolverSchema,
        TimerVolumeBeginSchema, TimerVolumeEndSchema, TwoAngJacobian,
    };
    use crate::phys_solver::constraint_atom::solver::angular::solve_1d_angular_user_tau;
    use crate::phys_solver::constraint_atom::solver::body::{AtomSolverBody, AtomSolverBodyType};
    use crate::phys_solver::constraint_atom::solver::internal::rotate_matrix;
    use crate::phys_solver::constraint_atom::solver::setup::setup_constraint;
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

    fn body(pos: [f32; 3], vel: [f32; 3], inv_mass: f32) -> SolverBodyState {
        SolverBodyState::new(AtomSolverBody {
            body_type: AtomSolverBodyType::RigidBody,
            gravity_factor: 1.0,
            inverse_inertia_mass: Vec4::new(inv_mass, inv_mass, inv_mass, inv_mass),
            linear_velocity: Vec4::new(vel[0], vel[1], vel[2], 0.0),
            angular_velocity: Vec4::ZERO,
            com: Vec4::new(pos[0], pos[1], pos[2], 0.0),
            core_from_world: Mat3::IDENTITY,
            core_q_world: Quaternion::IDENTITY,
        })
    }

    fn zero_step() -> SolverStep {
        SolverStep {
            current_step: 0,
            is_last_iteration: false,
        }
    }

    /// Iterates a two-body fixture without borrowing both array slots at once.
    fn solve_pair(
        instance: &mut ConstraintInstance,
        bodies: &mut [SolverBodyState; 2],
        settings: &AtomSolverSettings,
    ) -> IterationStats {
        let (low, high) = bodies.split_at_mut(1);
        iterate_constraint(instance, &mut low[0], &mut high[0], settings, zero_step())
    }

    /// Pushes `header + schemas` with `num_temps` in the header and fixes
    /// `schema_size_div16` once the stream is complete.
    fn craft(
        instance: &mut ConstraintInstance,
        num_temps: u8,
        push: impl FnOnce(&mut SchemaStream),
    ) {
        let mut header = JacobianHeaderSchema::default();
        header.init_header(
            instance.body_a as u32,
            instance.body_b as u32,
            0,
            0,
            num_temps,
            instance.constraint_index,
            PtrSlot(0),
            core::mem::size_of::<SolverResults>() as u8,
            0,
        );
        if instance.is_link_flipped {
            header.set_is_link_flipped(true);
        }
        instance.schema.clear();
        instance.schema.push(&header);
        push(&mut instance.schema);
        let div16 = instance.schema.len() / 16;
        instance
            .schema
            .get_mut::<JacobianHeaderSchema>(0)
            .schema_size_div16 = div16 as u8;
    }

    fn vector(x: f32, y: f32, z: f32, w: f32) -> Vector4 {
        Vector4 { x, y, z, w }
    }

    /// `x -> y, y -> -x, z -> z` rotation, written as columns.
    fn rotate_x_to_y() -> RotationMatrix3 {
        RotationMatrix3 {
            col0: vector(0.0, 1.0, 0.0, 0.0),
            col1: vector(-1.0, 0.0, 0.0, 0.0),
            col2: vector(0.0, 0.0, 1.0, 0.0),
        }
    }

    fn approx(a: f32, b: f32) {
        assert!((a - b).abs() < 1e-6, "expected {b}, got {a}");
    }

    #[test]
    fn ball_socket_solves_and_stores_only_velocities() {
        let mut instance =
            ConstraintInstance::new(Arc::new(BallAndSocketConstraintData::default()), 0, 1);
        let mut bodies = [
            body([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 1.0),
            body([0.0, 2.0, 0.0], [0.0, 2.0, 0.0], 1.0),
        ];
        setup_constraint(&mut instance, &bodies, &settings());

        let stats = solve_pair(&mut instance, &mut bodies, &settings());

        assert_eq!(stats.temps_used, 3);
        assert_eq!(stats.results_advanced, 3);
        // B is above A and moving further away; the socket pulls them together.
        assert!(
            bodies[0].body.linear_velocity.y > 0.0,
            "A should be pulled up: {:?}",
            bodies[0].body.linear_velocity
        );
        assert!(
            bodies[1].body.linear_velocity.y < 2.0,
            "B should be pulled down: {:?}",
            bodies[1].body.linear_velocity
        );
        // `store()` writes velocity only; summed velocities stay in the state.
        assert_eq!(bodies[0].sum_linear_velocity, Vec4::ZERO);
        assert_eq!(bodies[0].sum_angular_velocity, Vec4::ZERO);
        assert_eq!(bodies[1].sum_linear_velocity, Vec4::ZERO);
        assert_eq!(bodies[1].sum_angular_velocity, Vec4::ZERO);
    }

    #[test]
    fn point_to_plane_uses_one_temp_and_one_result() {
        let mut instance =
            ConstraintInstance::new(Arc::new(PointToPlaneConstraintData::default()), 0, 1);
        let mut bodies = [
            body([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 1.0),
            body([0.0, 2.0, 0.0], [1.0, 1.0, 1.0], 1.0),
        ];
        setup_constraint(&mut instance, &bodies, &settings());

        let stats = solve_pair(&mut instance, &mut bodies, &settings());

        assert_eq!(stats.temps_used, 1);
        assert_eq!(stats.results_advanced, 1);
        assert_ne!(
            bodies[1].body.linear_velocity,
            Vec4::new(1.0, 1.0, 1.0, 0.0),
            "the bilateral row must change the relative velocity"
        );
    }

    #[test]
    fn repeated_iteration_converges_and_replays_deterministically() {
        let initial = [
            body([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 1.0),
            body([0.0, 2.0, 0.0], [1.0, 1.0, 1.0], 1.0),
        ];

        let mut bodies = initial;
        let mut instance =
            ConstraintInstance::new(Arc::new(PointToPlaneConstraintData::default()), 0, 1);
        setup_constraint(&mut instance, &bodies, &settings());

        solve_pair(&mut instance, &mut bodies, &settings());
        let after_one = bodies;
        let impulse_after_one = instance.temps[0];
        assert_ne!(impulse_after_one, 0.0, "the row must apply an impulse");

        solve_pair(&mut instance, &mut bodies, &settings());
        // Temps persist across iterations (the SDK accumulates there).
        assert_ne!(instance.temps[0], 0.0);
        let first_delta =
            (after_one[1].body.linear_velocity - initial[1].body.linear_velocity).length();
        let second_delta =
            (bodies[1].body.linear_velocity - after_one[1].body.linear_velocity).length();
        assert!(
            second_delta <= first_delta,
            "velocity corrections should shrink: {first_delta} then {second_delta}"
        );

        // A fresh instance replaying the same two iterations is bit-identical.
        let mut replayed_bodies = initial;
        let mut replayed =
            ConstraintInstance::new(Arc::new(PointToPlaneConstraintData::default()), 0, 1);
        setup_constraint(&mut replayed, &replayed_bodies, &settings());
        for _ in 0..2 {
            solve_pair(&mut replayed, &mut replayed_bodies, &settings());
        }
        assert_eq!(bodies, replayed_bodies);
        assert_eq!(instance.temps, replayed.temps);
    }

    #[test]
    fn shift_solver_results_pointer_only_advances_the_cursor() {
        let mut instance =
            ConstraintInstance::new(Arc::new(BallAndSocketConstraintData::default()), 0, 1);
        let num_temps = instance.num_temps;
        craft(&mut instance, num_temps, |schema| {
            let mut shift = ShiftSolverResultsPointerSchema::default();
            shift.init_shift_solver_results_pointer(2);
            schema.push(&shift);
        });
        let mut bodies = [body([0.0; 3], [0.0; 3], 1.0), body([0.0; 3], [0.0; 3], 1.0)];
        let before = bodies;

        let stats = solve_pair(&mut instance, &mut bodies, &settings());

        assert_eq!(stats.results_advanced, 2);
        assert_eq!(stats.temps_used, 0);
        assert_eq!(bodies, before);
    }

    #[test]
    fn set_mass_overrides_the_accumulator_inverse_masses() {
        let mut instance =
            ConstraintInstance::new(Arc::new(PointToPlaneConstraintData::default()), 0, 1);
        let num_temps = instance.num_temps;
        craft(&mut instance, num_temps, |schema| {
            let mut set_mass = SetMassSchema::default();
            // A: inverse mass 0.25, B: 1.0. The bodies themselves say 1.0/1.0.
            set_mass.init_set_mass(vector(0.0, 0.0, 0.0, 0.25), vector(0.0, 0.0, 0.0, 1.0));
            schema.push(&set_mass);

            let mut jac = OneLinTwoAngJacobian::ZERO;
            jac.linear = vector(1.0, 0.0, 0.0, 0.0);
            // Precomputed for the overridden masses: 1 / (0.25 + 1) = 0.8.
            jac.set_eff_mass(0.8);
            let mut bilateral = Bilateral1DSchema::default();
            bilateral.init_1d_bilateral(jac, REAL_MAX);
            schema.push(&bilateral);
        });
        let mut bodies = [
            body([0.0; 3], [1.0, 0.0, 0.0], 1.0),
            body([0.0; 3], [0.0; 3], 1.0),
        ];

        let stats = solve_pair(&mut instance, &mut bodies, &settings());

        assert_eq!(stats.results_advanced, 1);
        assert_eq!(stats.temps_used, 1);
        // impulse = -relative velocity * eff_mass = -0.8; applying it through
        // the overridden inverse masses gives 1 - 0.8*0.25 = 0.8 and 0.8.
        approx(bodies[0].body.linear_velocity.x, 0.8);
        approx(bodies[1].body.linear_velocity.x, 0.8);
        approx(instance.temps[0], -0.8);
    }

    /// X-axis linear Jacobian with `eff_mass` in `angular[0].w`.
    fn linear_jac(eff_mass: f32) -> OneLinTwoAngJacobian {
        let mut jac = OneLinTwoAngJacobian::ZERO;
        jac.linear = vector(1.0, 0.0, 0.0, 0.0);
        jac.set_eff_mass(eff_mass);
        jac
    }

    /// X-axis angular Jacobian: A along `a`, B along `b`, effective mass in
    /// `angular[0].w`, RHS in `angular[1].w`.
    fn angular_jac(a: f32, b: f32, eff_mass: f32, rhs: f32) -> TwoAngJacobian {
        TwoAngJacobian {
            angular: [vector(a, 0.0, 0.0, eff_mass), vector(b, 0.0, 0.0, rhs)],
        }
    }

    #[test]
    fn schema_results_table_matches_sdk() {
        use SchemaType::*;
        let expected = [
            (End, 0),
            (Header, 0),
            (Goto, 0),
            (ShiftSolverResultsPointer, 0),
            (Bilateral1D, 1),
            (BilateralWithImpulseLimit, 1),
            (BilateralUserTau1D, 1),
            (LinearLimits1D, 1),
            (Friction1D, 2),
            (LinearMotor1D, 2),
            (Pulley1D, 1),
            (Angular1D, 1),
            (AngularUserTau1D, 1),
            (AngularLimits1D, 1),
            (AngularFriction1D, 2),
            (AngularMotor1D, 2),
            (AngularMotor3D, 6),
            (StableBallSocket, 3),
            (StableStiffSpring, 1),
            (Friction2D, 0),
            (Friction3D, 0),
            (SetMass, 0),
            (SetCenterOfMass, 0),
            (Angular3D, 3),
            (DeformableLin3D, 3),
            (DeformableAng3D, 3),
            (EllipticalLimit, 2),
            (TimerVolumeBegin, 0),
            (TimerVolumeEnd, 0),
            (WheelFriction, 0),
            (ConeLimit, 1),
            (SingleConstraintDirectSolver, 6),
            (StablePulley, 1),
        ];
        assert_eq!(expected.len(), SchemaType::Max as usize);
        for (ty, results) in expected {
            assert_eq!(schema_num_solver_results(ty), results, "{ty:?}");
        }
    }

    #[test]
    fn flipped_header_keeps_the_a_side_on_body_a() {
        let mut instance =
            ConstraintInstance::new(Arc::new(PointToPlaneConstraintData::default()), 0, 1);
        instance.is_link_flipped = true;
        let num_temps = instance.num_temps;
        craft(&mut instance, num_temps, |schema| {
            let mut set_mass = SetMassSchema::default();
            // A: inverse mass 0.25, B: 1.0; the bodies themselves say 1.0/1.0.
            set_mass.init_set_mass(vector(0.0, 0.0, 0.0, 0.25), vector(0.0, 0.0, 0.0, 1.0));
            schema.push(&set_mass);
            let mut bilateral = Bilateral1DSchema::default();
            bilateral.init_1d_bilateral(linear_jac(0.8), REAL_MAX);
            schema.push(&bilateral);
        });
        assert!(
            instance
                .schema
                .get::<JacobianHeaderSchema>(0)
                .is_link_flipped()
        );

        let mut bodies = [
            body([0.0; 3], [1.0, 0.0, 0.0], 1.0),
            body([0.0; 3], [0.0; 3], 1.0),
        ];
        let stats = solve_pair(&mut instance, &mut bodies, &settings());

        assert_eq!(stats.results_advanced, 1);
        assert_eq!(stats.temps_used, 1);
        // Same as the unflipped fixture: the flip selects an SDK velocity
        // stream, so body_a keeps `inv_mass0` and the A-side jacobian.
        approx(bodies[0].body.linear_velocity.x, 0.8);
        approx(bodies[1].body.linear_velocity.x, 0.8);
        approx(instance.temps[0], -0.8);
    }

    #[test]
    fn linear_limits_clamps_through_a_schema_row() {
        let mut instance =
            ConstraintInstance::new(Arc::new(PointToPlaneConstraintData::default()), 0, 1);
        let num_temps = instance.num_temps;
        craft(&mut instance, num_temps, |schema| {
            let mut limits = LinearLimits1DSchema::default();
            limits.init_1d_linear_limits(linear_jac(1.0), -1.0, -2.0, 0.5, 0.9);
            schema.push(&limits);
        });
        let mut bodies = [
            body([0.0; 3], [0.5, 0.0, 0.0], 1.0),
            body([0.0; 3], [0.0; 3], 1.0),
        ];

        let stats = solve_pair(&mut instance, &mut bodies, &settings());

        assert_eq!(stats.temps_used, 1);
        assert_eq!(stats.results_advanced, 1);
        // dv = 0*tau - 0.5*damping = -0.45; ruReal = -0.5 (tau=damping=1);
        // min impulse = (-0.45 - (-1)*0.5) * effMass = 0.05.
        approx(instance.temps[0], 0.05);
        approx(bodies[0].body.linear_velocity.x, 0.55);
        approx(bodies[1].body.linear_velocity.x, -0.05);
    }

    #[test]
    fn bilateral_with_impulse_limit_clamps_through_a_schema_row() {
        let mut instance =
            ConstraintInstance::new(Arc::new(PointToPlaneConstraintData::default()), 0, 1);
        let num_temps = instance.num_temps;
        craft(&mut instance, num_temps, |schema| {
            let mut bilateral = Bilateral1DSchema::default();
            // maxImpulse != REAL_MAX selects BilateralWithImpulseLimit.
            bilateral.init_1d_bilateral(linear_jac(1.0), 1.0);
            schema.push(&bilateral);
        });
        let mut bodies = [
            body([0.0; 3], [-2.0, 0.0, 0.0], 1.0),
            body([0.0; 3], [0.0; 3], 1.0),
        ];

        let stats = solve_pair(&mut instance, &mut bodies, &settings());

        assert_eq!(stats.temps_used, 1);
        assert_eq!(stats.results_advanced, 1);
        // Raw impulse +2 clamps to the +1 budget.
        approx(instance.temps[0], 1.0);
        approx(bodies[0].body.linear_velocity.x, -1.0);
        approx(bodies[1].body.linear_velocity.x, -1.0);
    }

    #[test]
    fn friction_then_bilateral_rebases_the_temps_cursor() {
        let mut instance =
            ConstraintInstance::new(Arc::new(BallAndSocketConstraintData::default()), 0, 1);
        // Ball-socket gives 3 temps and 3 result slots, exactly this stream.
        let num_temps = instance.num_temps;
        craft(&mut instance, num_temps, |schema| {
            let mut friction = Friction1DSchema::default();
            friction.init_1d_friction(linear_jac(0.5), 0.25);
            schema.push(&friction);
            let mut bilateral = Bilateral1DSchema::default();
            bilateral.init_1d_bilateral(linear_jac(0.5), REAL_MAX);
            schema.push(&bilateral);
        });
        let mut bodies = [
            body([0.0; 3], [1.0, 0.0, 0.0], 1.0),
            body([0.0; 3], [0.0; 3], 1.0),
        ];

        let stats = solve_pair(&mut instance, &mut bodies, &settings());

        assert_eq!(stats.temps_used, 3);
        assert_eq!(stats.results_advanced, 3);
        // Friction: raw -0.5 clips to -0.25, factor 0.5.
        approx(instance.temps[0], -0.25);
        approx(instance.temps[1], 0.5);
        // Bilateral starts at temps[2]: rel 0.5 -> impulse -0.25.
        approx(instance.temps[2], -0.25);
        // 0.75/0.25 after friction, then 0.5/0.5 after the bilateral row.
        approx(bodies[0].body.linear_velocity.x, 0.5);
        approx(bodies[1].body.linear_velocity.x, 0.5);
    }

    #[test]
    fn angular_schema_stream_advances_both_cursors() {
        let mut instance = ConstraintInstance::new(Arc::new(HingeConstraintData::default()), 0, 1);
        // Hinge gives exactly 5 temps and 5 result slots.
        let num_temps = instance.num_temps;
        craft(&mut instance, num_temps, |schema| {
            let mut limits = AngularLimits1DSchema::default();
            limits.init_1d_angular_limits(angular_jac(1.0, -1.0, 0.5, 1.0), 0.5, -1.0, 1.0, 0.0);
            schema.push(&limits);
            let mut bilateral = Angular1DSchema::default();
            bilateral.init(angular_jac(1.0, -1.0, 0.5, 0.0));
            schema.push(&bilateral);
            let mut user_tau = AngularUserTau1DSchema::default();
            user_tau.init_1d_angular_user_tau(angular_jac(1.0, -1.0, 0.5, 1.0), 0.5, 0.25);
            schema.push(&user_tau);
            let mut friction = AngularFriction1DSchema::default();
            friction.init_1d_angular_friction(angular_jac(1.0, -1.0, 0.25, 0.0), 0.1);
            schema.push(&friction);
        });
        let mut bodies = [body([0.0; 3], [0.0; 3], 1.0), body([0.0; 3], [0.0; 3], 1.0)];

        let stats = solve_pair(&mut instance, &mut bodies, &settings());

        assert_eq!(stats.temps_used, 5);
        assert_eq!(stats.results_advanced, 5);
        // Limits: min impulse (1 - 0.5) * 0.5 = 0.25 (identity rotation).
        approx(instance.temps[0], 0.25);
        // Angular1D: rel 0.5 -> impulse -0.25, relative velocity zeroed.
        approx(instance.temps[1], -0.25);
        // User tau: rhs*tau = 0.5 -> impulse 0.25.
        approx(instance.temps[2], 0.25);
        // Friction: raw -0.125 clips to -0.1, factor 0.8.
        approx(instance.temps[3], -0.1);
        approx(instance.temps[4], 0.8);
        approx(bodies[0].body.angular_velocity.x, 0.15);
        approx(bodies[1].body.angular_velocity.x, -0.15);
    }

    #[test]
    fn stable_stiff_spring_solves_through_the_stream() {
        let mut instance =
            ConstraintInstance::new(Arc::new(StiffSpringConstraintData::default()), 0, 1);
        let num_temps = instance.num_temps;
        craft(&mut instance, num_temps, |schema| {
            let mut spring = StableStiffSpringSchema::default();
            spring.init_stable_stiff_spring();
            spring.set_rest_lengths(1.0, 1.0);
            spring.damping = 1.0;
            spring.com_b_diff_a_in_world = vector(2.0, 0.0, 0.0, 0.0);
            schema.push(&spring);
        });
        let mut bodies = [body([0.0; 3], [0.0; 3], 1.0), body([0.0; 3], [0.0; 3], 1.0)];

        let stats = solve_pair(&mut instance, &mut bodies, &settings());

        assert_eq!(stats.temps_used, 1);
        assert_eq!(stats.results_advanced, 1);
        // distance 2, rest 1 -> bias -1; effMass = 0.5, inv_dt = 120.
        approx(instance.temps[0], -60.0);
        approx(bodies[0].body.linear_velocity.x, 60.0);
        approx(bodies[1].body.linear_velocity.x, -60.0);
    }

    #[test]
    fn set_center_of_mass_rotates_angular_into_linear_velocity() {
        let mut instance =
            ConstraintInstance::new(Arc::new(PointToPlaneConstraintData::default()), 0, 1);
        let num_temps = instance.num_temps;
        let rotation = rotate_x_to_y();
        craft(&mut instance, num_temps, |schema| {
            let mut com = SetCenterOfMassSchema::default();
            com.init_add_angular_velocity(rotation, rotation);
            schema.push(&com);
        });
        let mut bodies = [
            SolverBodyState::new(AtomSolverBody {
                angular_velocity: Vec4::new(1.0, 0.0, 0.0, 0.0),
                ..body([0.0; 3], [0.0; 3], 1.0).body
            }),
            SolverBodyState::new(AtomSolverBody {
                angular_velocity: Vec4::new(1.0, 0.0, 0.0, 0.0),
                ..body([0.0; 3], [0.0; 3], 1.0).body
            }),
        ];

        let stats = solve_pair(&mut instance, &mut bodies, &settings());

        assert_eq!(stats.temps_used, 0);
        assert_eq!(stats.results_advanced, 0);
        // M * (1, 0, 0) is the first column. Its x is the SDK type epsilon that
        // `init_*` folds into the schema's first float, so compare approximately.
        let linear_a = bodies[0].body.linear_velocity;
        approx(linear_a.x, 0.0);
        approx(linear_a.y, 1.0);
        approx(linear_a.z, 0.0);
        let linear_b = bodies[1].body.linear_velocity;
        approx(linear_b.x, 0.0);
        approx(linear_b.y, 1.0);
        approx(linear_b.z, 0.0);
        // The sums are accumulator-only; the body state keeps its own.
        assert_eq!(bodies[1].sum_angular_velocity, Vec4::ZERO);
    }

    #[test]
    fn set_center_of_mass_adds_b_angular_delta_to_the_angular_sum() {
        // The SDK's odd `mB.m_sumAngularVel.add(deltaSumVelB)` asymmetry is
        // observable through a following user-tau row, which reads sums.
        let rotation = rotate_x_to_y();
        let mut jac = TwoAngJacobian::ZERO;
        jac.angular[0] = vector(0.0, 0.0, 1.0, 1.0); // eff mass 1 in .w
        jac.angular[1] = vector(0.0, 0.0, 1.0, 0.0);

        let mut instance =
            ConstraintInstance::new(Arc::new(PointToPlaneConstraintData::default()), 0, 1);
        let num_temps = instance.num_temps;
        craft(&mut instance, num_temps, |schema| {
            let mut com = SetCenterOfMassSchema::default();
            com.init_add_angular_velocity(rotation, rotation);
            schema.push(&com);
            let mut row = AngularUserTau1DSchema::default();
            row.init_1d_angular_user_tau(jac, 0.5, 0.9);
            schema.push(&row);
        });

        let mut bodies = [
            SolverBodyState::new(AtomSolverBody {
                angular_velocity: Vec4::new(0.0, 0.0, 1.0, 0.0),
                ..body([0.0; 3], [0.0; 3], 1.0).body
            }),
            SolverBodyState::new(AtomSolverBody {
                angular_velocity: Vec4::new(0.0, 0.0, 1.0, 0.0),
                ..body([0.0; 3], [0.0; 3], 1.0).body
            }),
        ];
        bodies[1].sum_linear_velocity = Vec4::new(0.0, 1.0, 0.0, 0.0);
        bodies[1].sum_angular_velocity = Vec4::new(0.0, 0.0, 1.0, 0.0);

        // Reference: load, apply SetCenterOfMass exactly as the SDK does, run
        // the same frozen row solver. Use the stored matrix: `init_*` folded the
        // SDK type epsilon into its first float.
        let stored = *instance
            .schema
            .get::<SetCenterOfMassSchema>(HEADER_BLOCK_SIZE);
        let info = SolverStepInfo::from_settings(&settings());
        let mut expected_a = zero_accumulator();
        let mut expected_b = zero_accumulator();
        bodies[0].load_accumulator(&mut expected_a);
        bodies[1].load_accumulator(&mut expected_b);
        expected_a.linear_vel += rotate_matrix(&stored.ang_to_lin_vel_a, expected_a.angular_vel);
        expected_a.sum_linear_vel +=
            rotate_matrix(&stored.ang_to_lin_vel_a, expected_a.sum_angular_vel);
        expected_b.linear_vel += rotate_matrix(&stored.ang_to_lin_vel_b, expected_b.angular_vel);
        expected_b.sum_angular_vel +=
            rotate_matrix(&stored.ang_to_lin_vel_b, expected_b.sum_angular_vel);
        let mut expected_temps = [0.0f32];
        // Same init path as the crafted row so the type-encoded bytes match.
        let mut row = AngularUserTau1DSchema::default();
        row.init_1d_angular_user_tau(jac, 0.5, 0.9);
        solve_1d_angular_user_tau(
            &row,
            &info,
            &mut expected_a,
            &mut expected_b,
            &mut expected_temps,
        );
        let (expected_lin_a, expected_ang_a) = expected_a.store();
        let (expected_lin_b, expected_ang_b) = expected_b.store();

        let stats = solve_pair(&mut instance, &mut bodies, &settings());

        assert_eq!(stats.temps_used, 1);
        assert_eq!(stats.results_advanced, 1);
        assert_eq!(bodies[0].body.linear_velocity, expected_lin_a);
        assert_eq!(bodies[0].body.angular_velocity, expected_ang_a);
        assert_eq!(bodies[1].body.linear_velocity, expected_lin_b);
        assert_eq!(bodies[1].body.angular_velocity, expected_ang_b);
        assert_eq!(instance.temps[0], expected_temps[0]);
    }

    #[test]
    fn timer_schemas_are_no_ops() {
        let mut instance =
            ConstraintInstance::new(Arc::new(PointToPlaneConstraintData::default()), 0, 1);
        let num_temps = instance.num_temps;
        craft(&mut instance, num_temps, |schema| {
            let mut begin = TimerVolumeBeginSchema::default();
            begin.init_timer_volume_begin();
            schema.push(&begin);
            let mut end = TimerVolumeEndSchema::default();
            end.init_timer_volume_end();
            schema.push(&end);
        });
        let mut bodies = [
            body([0.0; 3], [1.0, 2.0, 3.0], 1.0),
            body([0.0; 3], [0.0; 3], 1.0),
        ];
        let before = bodies;

        let stats = solve_pair(&mut instance, &mut bodies, &settings());

        assert_eq!(stats.temps_used, 0);
        assert_eq!(stats.results_advanced, 0);
        assert_eq!(bodies, before);
    }

    #[test]
    #[should_panic(expected = "schema Goto has no solver row in P4c")]
    fn goto_is_not_silently_skipped() {
        let mut instance =
            ConstraintInstance::new(Arc::new(AngularFrictionConstraintData::default()), 0, 1);
        let num_temps = instance.num_temps;
        craft(&mut instance, num_temps, |schema| {
            let mut goto = GotoSchema::default();
            goto.init_goto(0);
            schema.push(&goto);
        });
        let mut bodies = [body([0.0; 3], [0.0; 3], 1.0), body([0.0; 3], [0.0; 3], 1.0)];
        solve_pair(&mut instance, &mut bodies, &settings());
    }

    #[test]
    #[should_panic(expected = "runtime direct solver solve is P7")]
    fn single_constraint_direct_solver_is_explicitly_unimplemented() {
        let mut instance =
            ConstraintInstance::new(Arc::new(AngularFrictionConstraintData::default()), 0, 1);
        let num_temps = instance.num_temps;
        craft(&mut instance, num_temps, |schema| {
            let mut direct = SingleConstraintDirectSolverSchema::default();
            direct.init_single_constraint_solver();
            schema.push(&direct);
        });
        let mut bodies = [body([0.0; 3], [0.0; 3], 1.0), body([0.0; 3], [0.0; 3], 1.0)];
        solve_pair(&mut instance, &mut bodies, &settings());
    }

    #[test]
    #[should_panic(expected = "solver temps")]
    fn temps_budget_overflow_is_caught() {
        let mut instance =
            ConstraintInstance::new(Arc::new(PointToPlaneConstraintData::default()), 0, 1);
        // The header promises zero temps, but Bilateral1D needs one.
        craft(&mut instance, 0, |schema| {
            let mut bilateral = Bilateral1DSchema::default();
            bilateral.init_1d_bilateral(OneLinTwoAngJacobian::ZERO, REAL_MAX);
            schema.push(&bilateral);
        });
        let mut bodies = [body([0.0; 3], [0.0; 3], 1.0), body([0.0; 3], [0.0; 3], 1.0)];
        solve_pair(&mut instance, &mut bodies, &settings());
    }

    #[test]
    fn batch_iteration_matches_serial_and_resolves_indices() {
        let data: Arc<dyn ConstraintData> = Arc::new(PointToPlaneConstraintData::default());
        let mut instances = vec![
            ConstraintInstance::new(Arc::clone(&data), 0, 1),
            ConstraintInstance::new(Arc::clone(&data), 1, 0),
        ];
        let initial = [
            body([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 1.0),
            body([0.0, 2.0, 0.0], [1.0, 1.0, 1.0], 1.0),
        ];
        let mut batched_bodies = initial;
        for instance in &mut instances {
            setup_constraint(instance, &batched_bodies, &settings());
        }
        iterate_constraints(
            &mut instances,
            &mut batched_bodies,
            &settings(),
            zero_step(),
        );

        let mut serial_bodies = initial;
        for instance in &mut instances {
            setup_constraint(instance, &serial_bodies, &settings());
            let (a, b) = body_pair(&mut serial_bodies, instance.body_a, instance.body_b);
            iterate_constraint(instance, a, b, &settings(), zero_step());
        }

        assert_eq!(batched_bodies, serial_bodies);
    }

    fn schema_types(instance: &ConstraintInstance) -> Vec<SchemaType> {
        let header = *instance.schema.get::<JacobianHeaderSchema>(0);
        let end = header.schema_size_div16 as usize * 16;
        let mut types = Vec::new();
        let mut com = HEADER_BLOCK_SIZE;
        while com < end {
            let ty = instance.schema.schema_type_at(com);
            types.push(ty);
            com += schema_size(ty);
        }
        assert_eq!(com, end);
        types
    }

    /// Setup then iterate a real family and check the header/runtime reservations.
    fn assert_setup_iterate_smoke(
        data: Arc<dyn ConstraintData>,
        bodies: &mut [SolverBodyState; 2],
        required: &[SchemaType],
    ) {
        let mut instance = ConstraintInstance::new(data, 0, 1);
        setup_constraint(&mut instance, bodies, &settings());

        let types = schema_types(&instance);
        for ty in required {
            assert!(types.contains(ty), "{ty:?} missing from {types:?}");
        }
        let header = *instance.schema.get::<JacobianHeaderSchema>(0);
        let reserved_results = instance.info.info.num_solver_results.max(0) as usize;

        let stats = solve_pair(&mut instance, bodies, &settings());

        assert!(stats.temps_used > 0, "{required:?}: no temps consumed");
        assert!(
            stats.temps_used <= header.num_temps as usize,
            "{required:?}: used {} temps, header reserves {}",
            stats.temps_used,
            header.num_temps
        );
        assert!(
            stats.results_advanced > 0,
            "{required:?}: no results advanced"
        );
        assert!(
            stats.results_advanced <= reserved_results,
            "{required:?}: advanced {} results, runtime reserves {reserved_results}",
            stats.results_advanced
        );
    }

    fn smoke_bodies() -> [SolverBodyState; 2] {
        [
            body([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 1.0),
            body([0.0, 2.0, 0.0], [0.0, 0.0, 0.0], 1.0),
        ]
    }

    #[test]
    fn p4c_linear_motor_1d_setup_iterate_smoke() {
        let mut data = PrismaticConstraintData::default();
        data.set_motor(Some(Arc::new(VelocityConstraintMotor::default())));
        data.set_motor_enabled(None, true);
        let mut bodies = smoke_bodies();
        assert_setup_iterate_smoke(Arc::new(data), &mut bodies, &[SchemaType::LinearMotor1D]);
    }

    #[test]
    fn p4c_angular_motor_1d_setup_iterate_smoke() {
        let mut data = LimitedHingeConstraintData::default();
        data.set_motor(Some(Arc::new(PositionConstraintMotor::default())));
        data.set_motor_enabled(None, true);
        let mut bodies = smoke_bodies();
        assert_setup_iterate_smoke(Arc::new(data), &mut bodies, &[SchemaType::AngularMotor1D]);
    }

    #[test]
    fn p4c_angular_motor_3d_and_cone_limit_setup_iterate_smoke() {
        let mut data = RagdollConstraintData::default();
        data.set_angular_slerp_motor(Some(Arc::new(PositionConstraintMotor::default())));
        data.set_angular_motors_slerp_mode(true);
        data.set_motors_enabled(None, true);
        let mut bodies = smoke_bodies();
        assert_setup_iterate_smoke(
            Arc::new(data),
            &mut bodies,
            &[SchemaType::AngularMotor3D, SchemaType::ConeLimit],
        );
    }

    #[test]
    fn p4c_angular_3d_setup_iterate_smoke() {
        let mut bodies = smoke_bodies();
        assert_setup_iterate_smoke(
            Arc::new(FixedConstraintData::default()),
            &mut bodies,
            &[SchemaType::Angular3D],
        );
    }

    #[test]
    fn p4c_deformable_3d_setup_iterate_smoke() {
        let mut bodies = smoke_bodies();
        assert_setup_iterate_smoke(
            Arc::new(DeformableFixedConstraintData::default()),
            &mut bodies,
            &[SchemaType::DeformableLin3D, SchemaType::DeformableAng3D],
        );
    }

    #[test]
    fn p4c_stable_pulley_setup_iterate_smoke() {
        let mut data = PulleyConstraintData::default();
        data.set_rope_length(1.0);
        let mut bodies = smoke_bodies();
        assert_setup_iterate_smoke(Arc::new(data), &mut bodies, &[SchemaType::StablePulley]);
    }

    #[test]
    fn p4c_elliptical_limit_setup_iterate_smoke() {
        let mut data = SixDofConstraintData::default();
        data.set_axis_mode(AxisIdentifier::AngularY, AxisMode::Limited);
        data.set_axis_mode(AxisIdentifier::AngularZ, AxisMode::Limited);
        data.set_axis_limits(AxisIdentifier::AngularY, -1.0, 1.0);
        data.set_axis_limits(AxisIdentifier::AngularZ, -0.5, 0.5);
        data.update_dirty_atoms();
        let mut bodies = smoke_bodies();
        assert_setup_iterate_smoke(Arc::new(data), &mut bodies, &[SchemaType::EllipticalLimit]);
    }
}
