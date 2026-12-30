//! P4d fixed-scenario acceptance tests and solver invariants.
//!
//! The five scenarios (ball-socket, hinge + limit, prismatic, ragdoll, 6DOF)
//! build the atom pipeline and the existing world-space row solver from the
//! **same initial bodies, pivots and axes**, and compare:
//!
//! * the solved linear/angular velocities of both bodies, and
//! * positions after the same explicit Euler step `x += v·dt`.
//!
//! To compare the velocity-projection core of both models without conflating
//! them with their different position-bias formulations, the atom settings use
//! `tau == damping == 1` (`m_integrateVelocityFactor = 1`, zero summed-velocity
//! history) and the row solver uses `baumgarte = 0` with warm starting off.
//! Both then enforce the same instantaneous velocity constraints on a valid
//! initial configuration; the tolerance is `abs ≤ 1e-4 + rel ≤ 1e-3`. The atom
//! side uses one frame with a single sub-step `dt = DT/8`
//! (`inv_num_steps = 0.125`) and 32 sweeps of pure velocity projection
//! (`tau == damping == 1`), which converges below that tolerance.
//!
//! Because the row solver's `SixDofJoint` only implements unilateral limits,
//! the 6DOF scenario uses the fully-fixed 6DOF atom configuration (linear and
//! angular axes all `Fixed`) against the row `FixedJoint`, which solves the
//! same physical 6-DOF lock.

#![allow(clippy::arc_with_non_send_sync)] // families are single-threaded in this pipeline

use std::sync::Arc;

use crate::base_math::{Mat3, Vec4};
use crate::phys_solver::constraint_atom::atom::{Quaternion, Vector4};
use crate::phys_solver::constraint_atom::data::ball_and_socket::BallAndSocketConstraintData;
use crate::phys_solver::constraint_atom::data::limited_hinge::LimitedHingeConstraintData;
use crate::phys_solver::constraint_atom::data::prismatic::PrismaticConstraintData;
use crate::phys_solver::constraint_atom::data::ragdoll::RagdollConstraintData;
use crate::phys_solver::constraint_atom::data::six_dof::{
    AxisIdentifier, AxisMode, SixDofConstraintData,
};
use crate::phys_solver::constraint_atom::data::{ConstraintData, SolverResults};
use crate::phys_solver::constraint_atom::instance::ConstraintInstance;
use crate::phys_solver::constraint_atom::schema::{
    JacobianHeaderSchema, JacobianSchema, SchemaType,
};
use crate::phys_solver::constraint_atom::solver::body::{
    AtomSolverBody, AtomSolverBodyType, SolverBodyState,
};
use crate::phys_solver::constraint_atom::solver::export::{export_constraint, export_constraints};
use crate::phys_solver::constraint_atom::solver::iterate::{
    IterationStats, SolverStep, iterate_constraint, iterate_constraints,
};
use crate::phys_solver::constraint_atom::solver::setup::{setup_constraint, setup_constraints};
use crate::phys_solver::constraint_atom::solver_info::AtomSolverSettings;
use crate::phys_solver::solver::{Solver, SolverBody, SolverSettings};
use crate::phys_solver::{
    BallAndSocketJoint, FixedJoint, HingeJoint, HingeLimits, JointConstraint, PrismaticJoint,
    RagdollJoint,
};

const DT: f32 = 1.0 / 60.0;
const ITERATIONS: usize = 32;
const ABS_TOL: f32 = 1e-4;
const REL_TOL: f32 = 1e-3;

fn settings() -> AtomSolverSettings {
    let inv_dt = 1.0 / DT;
    AtomSolverSettings {
        // Single frame step with one sub-step dt = DT/8 (inv_num_steps = 0.125);
        // 32 sweeps iterate the pure velocity projection (tau == damping == 1).
        sub_step_delta_time: DT / 8.0,
        micro_step_delta_time: DT / 8.0,
        sub_step_inv_delta_time: 8.0 * inv_dt,
        frame_delta_time: DT,
        frame_inv_delta_time: inv_dt,
        inv_num_steps: 0.125,
        inv_num_steps_times_micro_steps: 0.125,
        // tau == damping makes the atom solver's RSS bias a pure velocity
        // projection (m_integrateVelocityFactor = 1, v_factor = 0).
        tau: 1.0,
        damping: 1.0,
        rhs_factor: 8.0 * inv_dt,
        friction_rhs_factor: 8.0 * inv_dt,
    }
}

fn row_solver() -> Solver {
    Solver::new(SolverSettings {
        iterations: ITERATIONS as u32,
        baumgarte: 0.0,
        warm_starting: false,
        ..SolverSettings::default()
    })
}

fn initial_bodies() -> [SolverBodyState; 2] {
    let make = |com: [f32; 3], lin: [f32; 3], ang: [f32; 3]| {
        SolverBodyState::new(AtomSolverBody {
            body_type: AtomSolverBodyType::RigidBody,
            gravity_factor: 1.0,
            inverse_inertia_mass: Vec4::ONE,
            linear_velocity: Vec4::new(lin[0], lin[1], lin[2], 0.0),
            angular_velocity: Vec4::new(ang[0], ang[1], ang[2], 0.0),
            com: Vec4::new(com[0], com[1], com[2], 0.0),
            core_from_world: Mat3::IDENTITY,
            core_q_world: Quaternion::IDENTITY,
        })
    };
    [
        make([0.0, 0.0, 0.0], [0.2, -0.1, 0.0], [0.1, 0.3, -0.2]),
        make([0.0, 2.0, 0.0], [1.1, -0.6, 0.25], [0.25, 0.5, -0.25]),
    ]
}

fn to_row_bodies(states: &[SolverBodyState]) -> Vec<SolverBody> {
    states
        .iter()
        .map(|s| {
            SolverBody::new(
                s.body.inverse_inertia_mass.w,
                s.body.inverse_inertia_mass,
                s.body.com,
                s.body.linear_velocity,
                s.body.angular_velocity,
            )
        })
        .collect()
}

fn euler_integrate_atom(bodies: &mut [SolverBodyState], dt: f32) {
    for body in bodies {
        body.body.com += body.body.linear_velocity * dt;
    }
}

fn euler_integrate_row(bodies: &mut [SolverBody], dt: f32) {
    for body in bodies {
        body.position += body.linear_velocity * dt;
    }
}

fn run_atom(
    data: Arc<dyn ConstraintData>,
    initial: &[SolverBodyState],
) -> (Vec<SolverBodyState>, ConstraintInstance, IterationStats) {
    let mut bodies = initial.to_vec();
    let mut instance = ConstraintInstance::new(data, 0, 1);
    setup_constraint(&mut instance, &bodies, &settings());

    let mut total = IterationStats::default();
    for i in 0..ITERATIONS {
        let step = SolverStep {
            current_step: 0,
            is_last_iteration: i + 1 == ITERATIONS,
        };
        let (low, high) = bodies.split_at_mut(1);
        let stats = iterate_constraint(&mut instance, &mut low[0], &mut high[0], &settings(), step);
        total.temps_used = stats.temps_used;
        total.results_advanced = stats.results_advanced;
    }
    export_constraint(&mut instance, &bodies[0], &bodies[1], &settings());
    euler_integrate_atom(&mut bodies, DT);
    (bodies, instance, total)
}

fn run_row(joint: &JointConstraint, initial: &[SolverBodyState]) -> Vec<SolverBody> {
    let mut bodies = to_row_bodies(initial);
    row_solver().solve_joints(&mut bodies, &[(*joint)], DT);
    euler_integrate_row(&mut bodies, DT);
    bodies
}

fn assert_close(label: &str, actual: f32, expected: f32, failures: &mut Vec<String>) {
    let diff = (actual - expected).abs();
    let tol = ABS_TOL + REL_TOL * expected.abs();
    if diff > tol || !actual.is_finite() {
        failures.push(format!(
            "{label}: atom={actual:.9}, row={expected:.9}, diff={diff:.3e} > tol={tol:.3e}"
        ));
    }
}

fn compare_scenario(
    name: &str,
    data: Arc<dyn ConstraintData>,
    joint: JointConstraint,
    failures: &mut Vec<String>,
) {
    let initial = initial_bodies();
    let (atom_bodies, instance, stats) = run_atom(data, &initial);
    let row_bodies = run_row(&joint, &initial);

    for i in 0..2 {
        for axis in 0..3 {
            assert_close(
                &format!("{name}: body{i} linear vel[{axis}]"),
                atom_bodies[i].body.linear_velocity[axis],
                row_bodies[i].linear_velocity[axis],
                failures,
            );
            assert_close(
                &format!("{name}: body{i} angular vel[{axis}]"),
                atom_bodies[i].body.angular_velocity[axis],
                row_bodies[i].angular_velocity[axis],
                failures,
            );
            assert_close(
                &format!("{name}: body{i} position[{axis}]"),
                atom_bodies[i].body.com[axis],
                row_bodies[i].position[axis],
                failures,
            );
        }
    }

    let header = *instance.schema.get::<JacobianHeaderSchema>(0);
    assert_eq!(header.get_type(), SchemaType::Header);
    assert_eq!(
        header.schema_size_div16 as usize * 16,
        instance.schema.len()
    );
    assert_eq!(header.num_temps, instance.num_temps);
    assert!(
        stats.temps_used <= header.num_temps as usize,
        "{name}: temps {} > header {}",
        stats.temps_used,
        header.num_temps
    );
    assert!(
        stats.results_advanced <= instance.runtime_info.num_solver_results.max(0) as usize,
        "{name}: results {} > runtime {}",
        stats.results_advanced,
        instance.runtime_info.num_solver_results
    );
    assert!(
        instance.schema.len() <= instance.schema_capacity_bytes(),
        "{name}: stream {} > capacity {}",
        instance.schema.len(),
        instance.schema_capacity_bytes()
    );
    assert!(stats.results_advanced > 0, "{name}: no results exported");
    assert!(
        instance
            .runtime
            .solver_results(stats.results_advanced - 1)
            .is_some(),
        "{name}: exported results missing from runtime"
    );
}

fn v(x: f32, y: f32, z: f32) -> Vec4 {
    Vec4::new(x, y, z, 0.0)
}

fn av(x: f32, y: f32, z: f32, w: f32) -> Vector4 {
    Vector4 { x, y, z, w }
}

fn ball_socket_scenario() -> (Arc<dyn ConstraintData>, JointConstraint) {
    let mut data = BallAndSocketConstraintData::default();
    data.set_in_body_space(av(0.0, 1.0, 0.0, 0.0), av(0.0, -1.0, 0.0, 0.0));
    let joint = JointConstraint::BallAndSocket(BallAndSocketJoint {
        body_a: 0,
        body_b: 1,
        pivot_a: v(0.0, 1.0, 0.0),
        pivot_b: v(0.0, 1.0, 0.0),
    });
    (Arc::new(data), joint)
}

fn hinge_limit_scenario() -> (Arc<dyn ConstraintData>, JointConstraint) {
    let mut data = LimitedHingeConstraintData::default();
    data.atoms.transforms.transform_a.translation = av(0.0, 1.0, 0.0, 0.0);
    data.atoms.transforms.transform_b.translation = av(0.0, -1.0, 0.0, 0.0);
    data.atoms.two_d_ang.free_rotation_axis = 0;
    data.atoms.ang_limit.min_angle = -1.0;
    data.atoms.ang_limit.max_angle = 1.0;
    let joint = JointConstraint::Hinge(HingeJoint {
        body_a: 0,
        body_b: 1,
        pivot_a: v(0.0, 1.0, 0.0),
        pivot_b: v(0.0, 1.0, 0.0),
        axis_a: v(1.0, 0.0, 0.0),
        axis_b: v(1.0, 0.0, 0.0),
        angle: 0.0,
        limits: Some(HingeLimits {
            min_angle: -1.0,
            max_angle: 1.0,
        }),
        motor: None,
    });
    (Arc::new(data), joint)
}

fn prismatic_scenario() -> (Arc<dyn ConstraintData>, JointConstraint) {
    let mut data = PrismaticConstraintData::default();
    data.atoms.transforms.transform_a.translation = av(0.0, 1.0, 0.0, 0.0);
    data.atoms.transforms.transform_b.translation = av(0.0, -1.0, 0.0, 0.0);
    data.atoms.lin_limit.min = -0.5;
    data.atoms.lin_limit.max = 0.5;
    let joint = JointConstraint::Prismatic(PrismaticJoint {
        body_a: 0,
        body_b: 1,
        pivot_a: v(0.0, 1.0, 0.0),
        pivot_b: v(0.0, 1.0, 0.0),
        axis_a: v(1.0, 0.0, 0.0),
        axis_b: v(1.0, 0.0, 0.0),
        orientation_error: Vec4::ZERO,
        translation: 0.0,
        min_translation: -0.5,
        max_translation: 0.5,
        motor: None,
    });
    (Arc::new(data), joint)
}

#[allow(clippy::approx_constant)] // the C++ ctor writes the literal -0.5236f
fn ragdoll_scenario() -> (Arc<dyn ConstraintData>, JointConstraint) {
    let mut data = RagdollConstraintData::default();
    data.atoms.transforms.transform_a.translation = av(0.0, 1.0, 0.0, 0.0);
    data.atoms.transforms.transform_b.translation = av(0.0, -1.0, 0.0, 0.0);
    let joint = JointConstraint::Ragdoll(RagdollJoint {
        body_a: 0,
        body_b: 1,
        pivot_a: v(0.0, 1.0, 0.0),
        pivot_b: v(0.0, 1.0, 0.0),
        twist_axis_a: v(1.0, 0.0, 0.0),
        twist_axis_b: v(1.0, 0.0, 0.0),
        plane_axis_b: v(0.0, 1.0, 0.0),
        swing_angle: 0.0,
        cone_angle: 1.0,
        twist_angle: 0.0,
        twist_min: -0.5236,
        twist_max: 0.5236,
        plane_enabled: false,
        plane_angle: 0.0,
        plane_min: f32::NEG_INFINITY,
        plane_max: f32::INFINITY,
    });
    (Arc::new(data), joint)
}

fn six_dof_data() -> SixDofConstraintData {
    let mut data = SixDofConstraintData::default();
    data.blueprints.transforms.transform_a.translation = av(0.0, 1.0, 0.0, 0.0);
    data.blueprints.transforms.transform_b.translation = av(0.0, -1.0, 0.0, 0.0);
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

fn six_dof_scenario() -> (Arc<dyn ConstraintData>, JointConstraint) {
    let data = six_dof_data();
    // All six axes fixed compiles BallSocket + 3dAng; the row solver's
    // FixedJoint enforces the same 6-DOF lock.
    let joint = JointConstraint::Fixed(FixedJoint {
        body_a: 0,
        body_b: 1,
        pivot_a: v(0.0, 1.0, 0.0),
        pivot_b: v(0.0, 1.0, 0.0),
        orientation_error: Vec4::ZERO,
    });
    (Arc::new(data), joint)
}

fn scenarios() -> Vec<(&'static str, Arc<dyn ConstraintData>, JointConstraint)> {
    let mut out = Vec::new();
    for (name, build) in [
        (
            "ball-socket",
            ball_socket_scenario as fn() -> (Arc<dyn ConstraintData>, JointConstraint),
        ),
        ("hinge+limit", hinge_limit_scenario),
        ("prismatic", prismatic_scenario),
        ("ragdoll", ragdoll_scenario),
        ("6DOF", six_dof_scenario),
    ] {
        let (data, joint) = build();
        out.push((name, data, joint));
    }
    out
}

#[test]
fn p4d_five_fixed_scenarios_match_row_solver() {
    let mut failures = Vec::new();
    for (name, data, joint) in scenarios() {
        compare_scenario(name, data, joint, &mut failures);
    }
    for f in &failures {
        eprintln!("FAIL {f}");
    }
    assert!(
        failures.is_empty(),
        "{} scenario component(s) exceeded tolerance",
        failures.len()
    );
}

#[test]
fn p4d_repeated_runs_are_bit_identical() {
    for (name, data, _) in scenarios() {
        let initial = initial_bodies();
        let (bodies_a, instance_a, stats_a) = run_atom(Arc::clone(&data), &initial);
        let (bodies_b, instance_b, stats_b) = run_atom(data, &initial);
        assert_eq!(bodies_a, bodies_b, "{name}: velocities/positions drifted");
        assert_eq!(stats_a, stats_b, "{name}: iteration stats drifted");
        assert_eq!(
            instance_a.runtime.snapshot(),
            instance_b.runtime.snapshot(),
            "{name}: runtime bytes drifted"
        );
        assert_eq!(
            format!("{:?}", instance_a.schema),
            format!("{:?}", instance_b.schema),
            "{name}: schema stream drifted"
        );
        for i in 0..stats_a.results_advanced {
            assert_eq!(
                instance_a.runtime.solver_results(i),
                instance_b.runtime.solver_results(i),
                "{name}: result {i} drifted"
            );
            let result = instance_a.runtime.solver_results(i).unwrap();
            assert!(
                result.impulse_applied.is_finite() && result.internal_solver_data.is_finite(),
                "{name}: non-finite result {i}: {result:?}"
            );
        }
    }
}

#[test]
fn p4d_independent_constraints_batch_matches_serial_bit_for_bit() {
    // Two constraints with no shared bodies: one ball-socket (0,1) and one
    // hinge+limit (2,3). Batch setup/iterate/export must equal serial.
    let (bs_data, _) = ball_socket_scenario();
    let (hinge_data, _) = hinge_limit_scenario();
    let mut bodies = [
        initial_bodies()[0],
        initial_bodies()[1],
        initial_bodies()[0],
        initial_bodies()[1],
    ];
    let initial = bodies;
    let mut batch = vec![
        ConstraintInstance::new(Arc::clone(&bs_data), 0, 1),
        ConstraintInstance::new(Arc::clone(&hinge_data), 2, 3),
    ];

    setup_constraints(&mut batch, &bodies, &settings());
    for i in 0..ITERATIONS {
        iterate_constraints(
            &mut batch,
            &mut bodies,
            &settings(),
            SolverStep {
                current_step: i as i32,
                is_last_iteration: i + 1 == ITERATIONS,
            },
        );
    }
    export_constraints(&mut batch, &bodies, &settings());

    let mut serial_bodies = initial;
    let mut serial = vec![
        ConstraintInstance::new(Arc::clone(&bs_data), 0, 1),
        ConstraintInstance::new(hinge_data, 2, 3),
    ];
    for instance in &mut serial {
        setup_constraint(instance, &serial_bodies, &settings());
        for i in 0..ITERATIONS {
            let step = SolverStep {
                current_step: i as i32,
                is_last_iteration: i + 1 == ITERATIONS,
            };
            let (a, b) = if instance.body_a < instance.body_b {
                let (low, high) = serial_bodies.split_at_mut(instance.body_b);
                (&mut low[instance.body_a], &mut high[0])
            } else {
                let (low, high) = serial_bodies.split_at_mut(instance.body_a);
                (&mut high[0], &mut low[instance.body_b])
            };
            iterate_constraint(instance, a, b, &settings(), step);
        }
        export_constraint(
            instance,
            &serial_bodies[instance.body_a],
            &serial_bodies[instance.body_b],
            &settings(),
        );
    }

    assert_eq!(
        bodies, serial_bodies,
        "batched and serial velocities differ"
    );
    for (b, s) in batch.iter().zip(&serial) {
        assert_eq!(
            b.runtime.snapshot(),
            s.runtime.snapshot(),
            "runtime differs"
        );
        assert_eq!(
            format!("{:?}", b.schema),
            format!("{:?}", s.schema),
            "schema differs"
        );
    }
}

#[test]
fn p4d_six_dof_closes_constraint_info_reservation() {
    // `hknp6DofConstraintData::getConstraintInfo` adds a 0x100-byte / 4-temp
    // reservation; the built stream and runtime consumption must fit it.
    let data = six_dof_data();
    let instance = ConstraintInstance::new(Arc::new(data.clone()), 0, 1);
    // The 0x100-byte / 4-temp reservation is added on top of the compiled
    // atoms' own `ConstraintInfo` totals.
    let mut base = crate::phys_solver::constraint_atom::data::ConstraintInfo::default();
    crate::phys_solver::constraint_atom::data::get_constraint_info_util(
        &data.compiled_atoms,
        data.num_non_directly_solved_atoms(),
        &mut base,
    );
    assert_eq!(
        instance.info.info.size_of_schemas,
        base.info.size_of_schemas + 0x100
    );
    assert_eq!(
        instance.info.info.num_solver_elem_temps,
        base.info.num_solver_elem_temps + 4
    );
    assert_eq!(instance.temps.len(), instance.num_temps as usize);
    assert_eq!(instance.runtime_info.num_solver_results, 19);
    assert!(instance.runtime.len() >= 19 * core::mem::size_of::<SolverResults>());

    let initial = initial_bodies();
    let (_, instance, stats) = run_atom(instance.data.clone(), &initial);
    let header = *instance.schema.get::<JacobianHeaderSchema>(0);
    assert!(
        instance.schema.len() <= instance.schema_capacity_bytes(),
        "6DOF stream {} exceeds budget {}",
        instance.schema.len(),
        instance.schema_capacity_bytes()
    );
    assert_eq!(
        header.schema_size_div16 as usize * 16,
        instance.schema.len()
    );
    assert_eq!(header.num_temps as usize, instance.num_temps as usize);
    assert!(
        stats.temps_used <= header.num_temps as usize,
        "6DOF used {} temps, header reserves {}",
        stats.temps_used,
        header.num_temps
    );
}

#[test]
fn p4d_ragdoll_and_clearance_runtime_capacity_bounds() {
    // Ragdoll asks for 18 results; the actual stream must stay within it.
    let (ragdoll, _) = ragdoll_scenario();
    let initial = initial_bodies();
    let (_, instance, _) = run_atom(ragdoll, &initial);
    assert_eq!(instance.runtime_info.num_solver_results, 18);
    assert_eq!(
        instance.runtime.len(),
        instance.runtime_info.size_of_external_runtime.max(0) as usize
    );
    assert!(instance.runtime.len() >= 18 * core::mem::size_of::<SolverResults>());
    assert_eq!(instance.num_temps, 18);
    assert_eq!(instance.schema.get::<JacobianHeaderSchema>(0).num_temps, 18);
}
