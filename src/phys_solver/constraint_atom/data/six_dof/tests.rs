use super::compile::{mat3_to_rotation, rotation_to_mat3};
use super::*;
use crate::base_math::{Mat3Ext, Quat, QuatExt, Vec4};
use crate::phys_solver::constraint_atom::atom::{
    AtomType, BodySpaceIndex, ProjectionAxis, RagdollMotorMode, sphere_planar_project,
};
use crate::phys_solver::constraint_atom::motor::PositionConstraintMotor;
use core::mem::{offset_of, size_of};

fn approx(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-4
}

fn compile_changed(data: &mut SixDofConstraintData) {
    assert_eq!(data.update_dirty_atoms(), UpdateAtomsResult::RuntimeChanged);
}

fn compiled_types(data: &SixDofConstraintData) -> Vec<AtomType> {
    data.compiled_atoms
        .iter()
        .map(|atom| atom.atom_type())
        .collect()
}

fn info_of(data: &SixDofConstraintData) -> ConstraintInfo {
    let mut info = ConstraintInfo::default();
    data.get_constraint_info(&mut info);
    info
}

fn make_motor() -> Arc<dyn ConstraintMotor> {
    Arc::new(PositionConstraintMotor::default())
}

fn approx_rotation(a: RotationMatrix3, b: RotationMatrix3) -> bool {
    approx(a.col0.x, b.col0.x)
        && approx(a.col0.y, b.col0.y)
        && approx(a.col0.z, b.col0.z)
        && approx(a.col1.x, b.col1.x)
        && approx(a.col1.y, b.col1.y)
        && approx(a.col1.z, b.col1.z)
        && approx(a.col2.x, b.col2.x)
        && approx(a.col2.y, b.col2.y)
        && approx(a.col2.z, b.col2.z)
}

#[test]
fn runtime_layout_and_offsets_match_sdk() {
    assert_eq!(size_of::<Runtime>(), 192);
    assert_eq!(offset_of!(Runtime, solver_results), 0);
    assert_eq!(offset_of!(Runtime, ragdoll_motors_initialized), 152);
    assert_eq!(offset_of!(Runtime, linear_motors_initialized), 155);
    assert_eq!(offset_of!(Runtime, previous_target_angles), 160);
    assert_eq!(
        offset_of!(Runtime, linear_motor_previous_target_position),
        172
    );

    let runtime = Runtime::default();
    let base = &runtime as *const Runtime as usize;
    let offset = |ptr: *const u8| ptr as usize - base;
    assert_eq!(
        offset(&runtime.linear_motors_initialized[1] as *const u8),
        156
    );
    assert_eq!(
        offset(&runtime.linear_motors_initialized[2] as *const u8),
        157
    );
    assert_eq!(
        offset(&runtime.previous_target_angles[1] as *const f32 as *const u8),
        164
    );
    assert_eq!(
        offset(&runtime.linear_motor_previous_target_position[1] as *const f32 as *const u8),
        176
    );
    assert_eq!(
        offset(&runtime.linear_motor_previous_target_position[2] as *const f32 as *const u8),
        180
    );

    let data = SixDofConstraintData::default();
    let bp = &data.blueprints;
    assert_eq!(bp.ragdoll_motors.initialized_offset, 152);
    assert_eq!(bp.ragdoll_motors.previous_target_angles_offset, 160);
    assert_eq!(
        [
            bp.linear_motor0.initialized_offset,
            bp.linear_motor1.initialized_offset,
            bp.linear_motor2.initialized_offset,
        ],
        [155, 156, 157]
    );
    assert_eq!(
        [
            bp.linear_motor0.previous_target_position_offset,
            bp.linear_motor1.previous_target_position_offset,
            bp.linear_motor2.previous_target_position_offset,
        ],
        [172, 176, 180]
    );
}

#[test]
fn constants_match_sdk() {
    assert_eq!(
        [
            SOLVER_RESULT_LIN_0,
            SOLVER_RESULT_LIN_1,
            SOLVER_RESULT_LIN_2,
            SOLVER_RESULT_LIN_LIMIT,
            SOLVER_RESULT_ANG_MOTOR_0,
            SOLVER_RESULT_ANG_MOTOR_0_INTERNAL,
            SOLVER_RESULT_ANG_MOTOR_1,
            SOLVER_RESULT_ANG_MOTOR_1_INTERNAL,
            SOLVER_RESULT_ANG_MOTOR_2,
            SOLVER_RESULT_ANG_MOTOR_2_INTERNAL,
            SOLVER_RESULT_LIN_MOTOR_0,
            SOLVER_RESULT_LIN_MOTOR_0_INTERNAL,
            SOLVER_RESULT_LIN_MOTOR_1,
            SOLVER_RESULT_LIN_MOTOR_1_INTERNAL,
            SOLVER_RESULT_LIN_MOTOR_2,
            SOLVER_RESULT_LIN_MOTOR_2_INTERNAL,
            SOLVER_RESULT_TWIST,
            SOLVER_RESULT_SWING0,
            SOLVER_RESULT_SWING1,
        ],
        [
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18
        ]
    );
    assert_eq!(SOLVER_RESULT_MAX, 19);

    assert_eq!(
        [
            ATOM_SET_TRANSFORMS,
            ATOM_SETUP_STABILIZATION,
            ATOM_RAGDOLL_MOTORS,
            ATOM_ANG_FRICTION_X,
            ATOM_ANG_FRICTION_Y,
            ATOM_ANG_FRICTION_Z,
            ATOM_TWIST_LIMIT,
            ATOM_ELLIPTICAL_LIMIT,
            ATOM_STIFF_SPRING,
            ATOM_BALL_SOCKET,
            ATOM_LINEAR_LIMIT_X,
            ATOM_LINEAR_LIMIT_Y,
            ATOM_LINEAR_LIMIT_Z,
            ATOM_LINEAR_FRICTION_X,
            ATOM_LINEAR_FRICTION_Y,
            ATOM_LINEAR_FRICTION_Z,
            ATOM_LINEAR_MOTOR0,
            ATOM_LINEAR_MOTOR1,
            ATOM_LINEAR_MOTOR2,
        ],
        [
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18
        ]
    );
    assert_eq!(ATOM_TYPES_MAX, 19);

    assert_eq!(AXIS_TWIST, 0);
    assert_eq!(AXIS_SWING0, 1);
    assert_eq!(AXIS_SWING1, 2);
    assert_eq!(MAX_AXES, 6);

    assert_eq!(AxisIdentifier::LinearX as u8, 0);
    assert_eq!(AxisIdentifier::LinearZ as u8, 2);
    assert_eq!(AxisIdentifier::AngularX as u8, 3);
    assert_eq!(AxisIdentifier::AngularZ as u8, 5);
    assert_eq!(AxisMode::Unlimited as u8, 0);
    assert_eq!(AxisMode::Limited as u8, 1);
    assert_eq!(AxisMode::Fixed as u8, 2);
    assert_eq!(MotorIndex::Twist as u8, 0);
    assert_eq!(MotorIndex::Swing0 as u8, 1);
    assert_eq!(MotorIndex::Swing1 as u8, 2);
    assert_eq!(MotorIndex::All as u8, 3);
}

#[test]
fn defaults_match_ctor() {
    let data = SixDofConstraintData::default();
    assert_eq!(data.constraint_type(), ConstraintType::SixDof);
    assert!(data.is_dirty);
    assert_eq!(data.num_runtime_elements, 0);
    assert_eq!(data.last_offset, -1);
    assert_eq!(data.atom_to_compiled_atom_offset, [-1; ATOM_TYPES_MAX]);
    assert_eq!(data.result_index_to_atom_offset, [-1; SOLVER_RESULT_MAX]);
    assert_eq!(data.result_to_runtime, [-1; SOLVER_RESULT_MAX]);
    assert!(data.compiled_atoms.is_empty());
    assert!(data.linear_motors.iter().all(Option::is_none));
    assert!(data.angular_motors.iter().all(Option::is_none));

    let bp = &data.blueprints;
    assert_eq!(bp.axis_mode, [AxisMode::Unlimited; MAX_AXES]);
    assert_eq!(
        bp.elliptical_min_max,
        [-REAL_PI, REAL_PI, -REAL_PI, REAL_PI]
    );
    assert_eq!(bp.transforms.transform_a, Transform::IDENTITY);
    assert_eq!(bp.transforms.transform_b, Transform::IDENTITY);
    assert_eq!(bp.setup_stabilization, SetupStabilizationAtom::default());
    assert_eq!(bp.ball_socket, BallSocketAtom::default());

    assert_eq!(bp.ragdoll_motors.is_enabled, 0);
    assert_eq!(bp.ragdoll_motors.target_b_rca, RotationMatrix3::IDENTITY);
    assert_eq!(bp.ragdoll_motors.motors, [PtrSlot::default(); 3]);
    assert_eq!(bp.ragdoll_motors.initialized_offset, 152);
    assert_eq!(bp.ragdoll_motors.previous_target_angles_offset, 160);

    for (i, friction) in bp.ang_frictions.iter().enumerate() {
        assert_eq!(friction.is_enabled, 1);
        assert_eq!(friction.first_friction_axis as usize, i);
        assert_eq!(friction.num_friction_axes, 1);
        assert_eq!(friction.max_friction_torque, 0.0);
    }

    assert_eq!(bp.twist_limit.is_enabled, 1);
    assert_eq!(bp.twist_limit.twist_axis, 0);
    assert_eq!(bp.twist_limit.ref_axis, 1);
    assert_eq!(bp.twist_limit.get_min_limit(), -REAL_MAX);
    assert_eq!(bp.twist_limit.get_max_limit(), REAL_MAX);
    assert_eq!(
        bp.twist_limit.stiffness.kind,
        StiffnessKind::TauDampingFactors
    );
    assert_eq!(
        bp.twist_limit.stiffness.tau_and_damping_factors(),
        (0.8, 1.0)
    );

    assert_eq!(bp.elliptical_limit.is_enabled, 1);
    assert_eq!(bp.elliptical_limit.angle0, REAL_PI);
    assert_eq!(bp.elliptical_limit.angle1, REAL_PI);
    assert_eq!(bp.elliptical_limit.angular_limits_tau_factor, 0.8);
    assert_eq!(bp.elliptical_limit.angular_limits_damp_factor, 1.0);

    assert_eq!(bp.stiff_spring.length, 0.0);
    assert_eq!(bp.stiff_spring.max_length, REAL_MAX);
    assert_eq!(bp.stiff_spring.spring_constant, 100.0);
    assert_eq!(bp.stiff_spring.spring_damping, -1.0);
    assert_eq!(bp.stiff_spring.projection_axes, 0);
    assert_eq!(bp.stiff_spring.is_enabled, 1);
    assert_eq!(bp.stiff_spring.tau_factor, 1.0);
    assert_eq!(bp.stiff_spring.damping_factor, 1.0);

    for (i, limit) in bp.linear_limits.iter().enumerate() {
        assert_eq!(limit.axis_index as usize, i);
        assert_eq!(limit.min, -REAL_MAX);
        assert_eq!(limit.max, REAL_MAX);
        assert_eq!(limit.body_space_index, BodySpaceIndex::BodyB);
        assert_eq!(limit.stiffness.kind, StiffnessKind::TauDampingFactors);
        assert_eq!(limit.stiffness.tau_and_damping_factors(), (1.0, 1.0));
    }
    for (i, friction) in bp.linear_frictions.iter().enumerate() {
        assert_eq!(friction.is_enabled, 1);
        assert_eq!(friction.friction_axis as usize, i);
        assert_eq!(friction.max_friction_force, 0.0);
    }
    for i in 0..3 {
        let atom = bp.linear_motor(i);
        assert_eq!(atom.is_enabled, 0);
        assert_eq!(atom.target_position, 0.0);
        assert_eq!(atom.motor, PtrSlot::default());
        assert_eq!(atom.motor_axis as usize, i);
        assert_eq!(atom.initialized_offset, 155 + i as i16);
        assert_eq!(atom.previous_target_position_offset, 172 + 4 * i as i16);
    }

    assert!(data.is_valid());
    assert_eq!(
        data.get_axis_mode(AxisIdentifier::LinearX),
        AxisMode::Unlimited
    );
    assert_eq!(data.get_linear_limit(), REAL_MAX);
    assert_eq!(data.get_linear_distance_projection_axis(), -1);
    assert_eq!(data.get_linear_motor_target_position(), Vector4::ZERO);
    assert!(!data.are_angular_motors_enabled());
    assert!(!data.is_angular_motor_in_slerp_mode());
    assert_eq!(data.get_twist_min_angular_limit(), -REAL_MAX);
    assert_eq!(data.get_twist_max_angular_limit(), REAL_MAX);
    assert_eq!(data.get_swing0_limit(), REAL_PI);
    assert_eq!(data.get_swing1_limit(), REAL_PI);
    assert_eq!(data.get_cone_angular_limit(), 0.0);
    assert_eq!(data.get_max_friction_torque(), 0.0);
    assert!(data.get_angular_motor(MotorIndex::Twist).is_none());

    let mut want = RuntimeInfo::default();
    data.get_runtime_info(true, &mut want);
    assert_eq!(want.num_solver_results, 19);
    assert_eq!(want.size_of_external_runtime, 192);
    let mut no_want = RuntimeInfo::default();
    data.get_runtime_info(false, &mut no_want);
    assert_eq!(no_want, want);
}

#[test]
fn default_compiles_to_expected_stream() {
    let mut data = SixDofConstraintData::default();
    assert_eq!(data.update_dirty_atoms(), UpdateAtomsResult::RuntimeChanged);
    assert!(!data.is_dirty);
    assert_eq!(
        compiled_types(&data),
        [
            AtomType::TypeSetLocalTransforms,
            AtomType::TypeSetupStabilization,
            AtomType::TypeAngFriction,
            AtomType::TypeAngFriction,
            AtomType::TypeAngFriction,
        ]
    );
    assert_eq!(data.compiled_atoms.len(), 5);
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_SET_TRANSFORMS], 0);
    assert_eq!(
        data.atom_to_compiled_atom_offset[ATOM_SETUP_STABILIZATION],
        144
    );
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_RAGDOLL_MOTORS], -1);
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_ANG_FRICTION_X], 176);
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_ANG_FRICTION_Y], 208);
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_ANG_FRICTION_Z], 240);
    for slot in [
        ATOM_TWIST_LIMIT,
        ATOM_ELLIPTICAL_LIMIT,
        ATOM_STIFF_SPRING,
        ATOM_BALL_SOCKET,
        ATOM_LINEAR_LIMIT_X,
        ATOM_LINEAR_LIMIT_Y,
        ATOM_LINEAR_LIMIT_Z,
        ATOM_LINEAR_FRICTION_X,
        ATOM_LINEAR_FRICTION_Y,
        ATOM_LINEAR_FRICTION_Z,
        ATOM_LINEAR_MOTOR0,
        ATOM_LINEAR_MOTOR1,
        ATOM_LINEAR_MOTOR2,
    ] {
        assert_eq!(data.atom_to_compiled_atom_offset[slot], -1);
    }

    assert_eq!(data.num_runtime_elements, 6);
    assert_eq!(data.last_offset, 240);
    assert_eq!(&data.result_to_runtime[4..10], &[0, 1, 2, 3, 4, 5]);
    for (result, &runtime_index) in data.result_to_runtime.iter().enumerate() {
        if !(4..=9).contains(&result) {
            assert_eq!(runtime_index, -1);
        }
    }
    assert_eq!(data.result_index_to_atom_offset[4], 176);
    assert_eq!(data.result_index_to_atom_offset[6], 208);
    assert_eq!(data.result_index_to_atom_offset[8], 240);
    for (result, &atom_offset) in data.result_index_to_atom_offset.iter().enumerate() {
        if ![4, 6, 8].contains(&result) {
            assert_eq!(atom_offset, -1);
        }
    }

    for (i, offset) in [176, 208, 240].into_iter().enumerate() {
        assert_eq!(
            data.atom_to_compiled_atom_offset[ATOM_ANG_FRICTION_X + i],
            offset
        );
        match &data.compiled_atoms[2 + i] {
            Atom::AngFriction(atom) => {
                assert_eq!(atom.first_friction_axis as usize, i);
                assert_eq!(atom.num_friction_axes, 1);
            }
            other => panic!("unexpected atom {other:?}"),
        }
    }

    assert_eq!(
        data.update_dirty_atoms(),
        UpdateAtomsResult::RuntimeUnchanged
    );

    let info = info_of(&data);
    // Header 32 + 3×AngularFriction1D 144 + 0x100 = 432.
    assert_eq!(info.info.size_of_schemas, 32 + 3 * 48 + 0x100);
    assert_eq!(info.info.num_solver_results, 6);
    assert_eq!(info.info.num_solver_elem_temps, 3 * 2 + 4);
    assert_eq!(info.size_of_all_atoms, 144 + 32 + 3 * 32);
    assert_eq!(info.extra_schema_size, 0);

    for (offset, index, atom_type) in [
        (0, 0, AtomType::TypeSetLocalTransforms),
        (144, 1, AtomType::TypeSetupStabilization),
        (176, 2, AtomType::TypeAngFriction),
        (208, 3, AtomType::TypeAngFriction),
        (240, 4, AtomType::TypeAngFriction),
    ] {
        assert_eq!(data.compiled_atom_index_at_offset(offset), Some(index));
        assert_eq!(data.compiled_atoms[index].atom_type(), atom_type);
    }
    assert_eq!(data.compiled_atom_index_at_offset(272), None);
    assert_eq!(data.compiled_atom_index_at_offset(-1), None);

    let mut runtime = Runtime::default();
    runtime.solver_results[4].impulse_applied = 7.0;
    assert_eq!(
        runtime
            .get(SOLVER_RESULT_ANG_MOTOR_2, &data)
            .impulse_applied,
        7.0
    );
    let unmapped = runtime.get(SOLVER_RESULT_LIN_0, &data);
    assert_eq!(*unmapped, SolverResults::default());
    assert!(core::ptr::eq(
        unmapped,
        runtime.get(SOLVER_RESULT_LIN_1, &data)
    ));
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "must call updateDirtyAtoms")]
fn get_constraint_info_debug_asserts_when_dirty() {
    let data = SixDofConstraintData::default();
    let mut info = ConstraintInfo::default();
    data.get_constraint_info(&mut info);
}

#[test]
fn all_axes_fixed_compiles_3d_angular_and_ball_socket() {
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
    compile_changed(&mut data);

    assert_eq!(
        compiled_types(&data),
        [
            AtomType::TypeSetLocalTransforms,
            AtomType::TypeSetupStabilization,
            AtomType::Type3dAng,
            AtomType::TypeBallSocket,
        ]
    );
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_SET_TRANSFORMS], 0);
    assert_eq!(
        data.atom_to_compiled_atom_offset[ATOM_SETUP_STABILIZATION],
        144
    );
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_BALL_SOCKET], 208);
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_TWIST_LIMIT], -1);
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_ANG_FRICTION_X], -1);
    assert_eq!(data.num_runtime_elements, 6);
    assert_eq!(data.last_offset, 208);

    assert_eq!(data.result_to_runtime[16], 0);
    assert_eq!(data.result_to_runtime[17], 1);
    assert_eq!(data.result_to_runtime[18], 2);
    assert_eq!(data.result_to_runtime[0], 3);
    assert_eq!(data.result_to_runtime[1], 4);
    assert_eq!(data.result_to_runtime[2], 5);
    assert_eq!(data.result_index_to_atom_offset[16], 176);
    assert_eq!(data.result_index_to_atom_offset[17], -1);
    assert_eq!(data.result_index_to_atom_offset[18], -1);
    assert_eq!(data.result_index_to_atom_offset[0], 208);
    assert_eq!(data.result_index_to_atom_offset[1], -1);
    assert_eq!(data.result_index_to_atom_offset[2], -1);

    match &data.compiled_atoms[2] {
        Atom::ThreeDAngular(atom) => {
            assert_eq!(atom.tau_factor, 0.8);
            assert_eq!(atom.damping_factor, 1.0);
        }
        other => panic!("unexpected atom {other:?}"),
    }

    let info = info_of(&data);
    // Header 32 + StableAngular3D 96 + BallSocket 144 + 0x100 = 528.
    assert_eq!(info.info.size_of_schemas, 32 + 96 + 144 + 0x100);
    assert_eq!(info.info.num_solver_results, 3 + 3);
    assert_eq!(info.info.num_solver_elem_temps, 3 + 3 + 4);
    assert_eq!(info.size_of_all_atoms, 144 + 32 + 32 + 32);
    assert_eq!(info.extra_schema_size, 128 - 144);
}

#[test]
fn three_d_angular_only_copies_tau_damping_in_tau_mode() {
    let mut data = SixDofConstraintData::default();
    for axis in [
        AxisIdentifier::AngularX,
        AxisIdentifier::AngularY,
        AxisIdentifier::AngularZ,
    ] {
        data.set_axis_mode(axis, AxisMode::Fixed);
    }
    let stiffness = data.access_angular_stiffness();
    stiffness.kind = StiffnessKind::SpringDamper;
    stiffness.strength = 0.25;
    stiffness.damping = 0.5;
    compile_changed(&mut data);
    match &data.compiled_atoms[2] {
        Atom::ThreeDAngular(atom) => {
            assert_eq!(atom.tau_factor, 1.0);
            assert_eq!(atom.damping_factor, 1.0);
        }
        other => panic!("unexpected atom {other:?}"),
    }
}

#[test]
fn linear_fixed_axes_compile_lin_atoms() {
    let mut data = SixDofConstraintData::default();
    data.set_axis_mode(AxisIdentifier::LinearX, AxisMode::Fixed);
    data.set_axis_mode(AxisIdentifier::LinearY, AxisMode::Fixed);
    data.blueprints.linear_limits[0].body_space_index = BodySpaceIndex::BodyA;
    data.blueprints.linear_limits[1]
        .stiffness
        .set_tau_and_damping_factors(0.25, 0.5);
    compile_changed(&mut data);

    assert_eq!(
        compiled_types(&data),
        [
            AtomType::TypeSetLocalTransforms,
            AtomType::TypeSetupStabilization,
            AtomType::TypeAngFriction,
            AtomType::TypeAngFriction,
            AtomType::TypeAngFriction,
            AtomType::TypeLin,
            AtomType::TypeLin,
        ]
    );
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_ANG_FRICTION_X], 176);
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_ANG_FRICTION_Y], 208);
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_ANG_FRICTION_Z], 240);
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_BALL_SOCKET], -1);
    assert_eq!(data.num_runtime_elements, 8);
    assert_eq!(data.result_to_runtime[4], 0);
    assert_eq!(data.result_to_runtime[5], 1);
    assert_eq!(data.result_to_runtime[6], 2);
    assert_eq!(data.result_to_runtime[7], 3);
    assert_eq!(data.result_to_runtime[8], 4);
    assert_eq!(data.result_to_runtime[9], 5);
    assert_eq!(data.result_to_runtime[0], 6);
    assert_eq!(data.result_to_runtime[1], 7);
    assert_eq!(data.result_to_runtime[2], -1);
    assert_eq!(data.result_index_to_atom_offset[4], 176);
    assert_eq!(data.result_index_to_atom_offset[6], 208);
    assert_eq!(data.result_index_to_atom_offset[8], 240);
    assert_eq!(data.result_index_to_atom_offset[0], 272);
    assert_eq!(data.result_index_to_atom_offset[1], 304);
    assert_eq!(data.last_offset, 304);

    match &data.compiled_atoms[5] {
        Atom::Lin(atom) => {
            assert_eq!(atom.axis_index, 0);
            assert_eq!(atom.body_space_index, BodySpaceIndex::BodyA);
            assert_eq!(atom.tau_factor, 1.0);
            assert_eq!(atom.damping_factor, 1.0);
        }
        other => panic!("unexpected atom {other:?}"),
    }
    match &data.compiled_atoms[6] {
        Atom::Lin(atom) => {
            assert_eq!(atom.axis_index, 1);
            assert_eq!(atom.body_space_index, BodySpaceIndex::BodyB);
            assert_eq!(atom.tau_factor, 0.25);
            assert_eq!(atom.damping_factor, 0.5);
        }
        other => panic!("unexpected atom {other:?}"),
    }
}

fn lin_atoms_of(data: &SixDofConstraintData) -> Vec<LinAtom> {
    data.compiled_atoms
        .iter()
        .filter_map(|atom| match atom {
            Atom::Lin(lin) => Some(*lin),
            _ => None,
        })
        .collect()
}

#[test]
fn lin_atom_reuses_previous_stiffness_for_non_tau_kind() {
    let mut data = SixDofConstraintData::default();
    data.set_axis_mode(AxisIdentifier::LinearX, AxisMode::Fixed);
    data.set_axis_mode(AxisIdentifier::LinearY, AxisMode::Fixed);
    data.blueprints.linear_limits[0].stiffness.kind = StiffnessKind::SpringDamper;
    data.blueprints.linear_limits[0].stiffness.strength = 9.0;
    data.blueprints.linear_limits[0].stiffness.damping = 8.0;
    data.blueprints.linear_limits[1]
        .stiffness
        .set_tau_and_damping_factors(0.3, 0.4);
    compile_changed(&mut data);
    let lin_atoms = lin_atoms_of(&data);
    assert_eq!(lin_atoms.len(), 2);
    assert_eq!(
        (lin_atoms[0].tau_factor, lin_atoms[0].damping_factor),
        (1.0, 1.0)
    );
    assert_eq!(
        (lin_atoms[1].tau_factor, lin_atoms[1].damping_factor),
        (0.3, 0.4)
    );

    // Reverse order: the SpringDamper axis retains the previous Tau factors.
    let mut data = SixDofConstraintData::default();
    data.set_axis_mode(AxisIdentifier::LinearX, AxisMode::Fixed);
    data.set_axis_mode(AxisIdentifier::LinearY, AxisMode::Fixed);
    data.blueprints.linear_limits[0]
        .stiffness
        .set_tau_and_damping_factors(0.2, 0.3);
    data.blueprints.linear_limits[1].stiffness.kind = StiffnessKind::SpringDamper;
    compile_changed(&mut data);
    let lin_atoms = lin_atoms_of(&data);
    assert_eq!(
        (lin_atoms[0].tau_factor, lin_atoms[0].damping_factor),
        (0.2, 0.3)
    );
    assert_eq!(
        (lin_atoms[1].tau_factor, lin_atoms[1].damping_factor),
        (0.2, 0.3)
    );
}

#[test]
fn zero_length_stiff_spring_falls_back_to_ball_socket() {
    let mut data = SixDofConstraintData::default();
    data.set_linear_limit(0.0);
    assert_eq!(data.get_linear_limit(), 0.0);
    compile_changed(&mut data);
    assert_eq!(
        compiled_types(&data),
        [
            AtomType::TypeSetLocalTransforms,
            AtomType::TypeSetupStabilization,
            AtomType::TypeAngFriction,
            AtomType::TypeAngFriction,
            AtomType::TypeAngFriction,
            AtomType::TypeBallSocket,
        ]
    );
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_BALL_SOCKET], 272);
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_STIFF_SPRING], -1);
    assert_eq!(data.result_to_runtime[0], 6);
    assert_eq!(data.result_to_runtime[1], 7);
    assert_eq!(data.result_to_runtime[2], 8);
    assert_eq!(data.result_index_to_atom_offset[0], 272);
    assert_eq!(data.num_runtime_elements, 9);

    // A projection axis disables the ball-socket fallback, leaving a zero-length stiff spring.
    let mut data = SixDofConstraintData::default();
    data.set_linear_distance_projection_axis(ProjectionAxis::AxisX, true);
    data.set_linear_limit(0.0);
    compile_changed(&mut data);
    assert_eq!(
        compiled_types(&data),
        [
            AtomType::TypeSetLocalTransforms,
            AtomType::TypeSetupStabilization,
            AtomType::TypeStiffSpring,
            AtomType::TypeAngFriction,
            AtomType::TypeAngFriction,
            AtomType::TypeAngFriction,
        ]
    );
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_STIFF_SPRING], 176);
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_BALL_SOCKET], -1);
    assert_eq!(data.result_to_runtime[3], 0);
    assert_eq!(data.result_to_runtime[4], 1);
    assert_eq!(data.result_to_runtime[9], 6);
    assert_eq!(data.result_index_to_atom_offset[3], 176);
    assert_eq!(data.result_index_to_atom_offset[4], 224);
    assert_eq!(data.result_index_to_atom_offset[6], 256);
    assert_eq!(data.result_index_to_atom_offset[8], 288);
    assert_eq!(data.num_runtime_elements, 7);
}

#[test]
fn linear_motors_and_friction_compile_and_patch() {
    let motor = make_motor();
    let mut data = SixDofConstraintData::default();
    data.set_axis_motor(AxisIdentifier::LinearX, Some(Arc::clone(&motor)));
    data.set_axis_friction(AxisIdentifier::LinearX, 9.0);
    data.set_axis_friction(AxisIdentifier::LinearY, 1.5);
    data.set_axis_friction(AxisIdentifier::LinearZ, 2.5);
    assert!(data.is_linear_motor_enabled(0));
    assert!(Arc::ptr_eq(data.get_linear_motor(0).unwrap(), &motor));
    compile_changed(&mut data);

    assert_eq!(
        compiled_types(&data),
        [
            AtomType::TypeSetLocalTransforms,
            AtomType::TypeSetupStabilization,
            AtomType::TypeLinMotor,
            AtomType::TypeLinFriction,
            AtomType::TypeLinFriction,
            AtomType::TypeAngFriction,
            AtomType::TypeAngFriction,
            AtomType::TypeAngFriction,
        ]
    );
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_LINEAR_MOTOR0], 176);
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_LINEAR_MOTOR1], -1);
    assert_eq!(
        data.atom_to_compiled_atom_offset[ATOM_LINEAR_FRICTION_X],
        -1
    );
    assert_eq!(
        data.atom_to_compiled_atom_offset[ATOM_LINEAR_FRICTION_Y],
        224
    );
    assert_eq!(
        data.atom_to_compiled_atom_offset[ATOM_LINEAR_FRICTION_Z],
        256
    );
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_ANG_FRICTION_X], 288);
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_ANG_FRICTION_Y], 320);
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_ANG_FRICTION_Z], 352);

    assert_eq!(data.num_runtime_elements, 12);
    assert_eq!(&data.result_to_runtime[10..16], &[0, 1, 2, 3, 4, 5]);
    assert_eq!(&data.result_to_runtime[4..10], &[6, 7, 8, 9, 10, 11]);
    assert_eq!(data.result_index_to_atom_offset[10], 176);
    assert_eq!(data.result_index_to_atom_offset[12], 224);
    assert_eq!(data.result_index_to_atom_offset[14], 256);
    assert_eq!(data.result_index_to_atom_offset[4], 288);
    assert_eq!(data.result_index_to_atom_offset[6], 320);
    assert_eq!(data.result_index_to_atom_offset[8], 352);
    assert_eq!(data.last_offset, 352);

    match &data.compiled_atoms[2] {
        Atom::LinMotor(atom) => {
            assert_eq!(atom.is_enabled, 1);
            assert_eq!(atom.motor_axis, 0);
            assert_eq!(atom.target_position, 0.0);
            assert_eq!(atom.initialized_offset, 155);
            assert_eq!(atom.previous_target_position_offset, 172);
        }
        other => panic!("unexpected atom {other:?}"),
    }

    // Patches on clean data: motor enabled flag and target position.
    data.set_linear_motor_enabled(0, false);
    assert!(!data.is_linear_motor_enabled(0));
    assert!(!data.is_dirty);
    assert_eq!(
        data.update_dirty_atoms(),
        UpdateAtomsResult::RuntimeUnchanged
    );
    match &data.compiled_atoms[2] {
        Atom::LinMotor(atom) => assert_eq!(atom.is_enabled, 0),
        other => panic!("unexpected atom {other:?}"),
    }

    data.set_linear_motor_target_position(Vector4 {
        x: 1.5,
        y: -2.0,
        z: 3.5,
        w: 99.0,
    });
    assert!(!data.is_dirty);
    assert_eq!(
        data.get_linear_motor_target_position(),
        Vector4 {
            x: 1.5,
            y: -2.0,
            z: 3.5,
            w: 0.0,
        }
    );
    match &data.compiled_atoms[2] {
        Atom::LinMotor(atom) => assert_eq!(atom.target_position, 1.5),
        other => panic!("unexpected atom {other:?}"),
    }

    // Patch a linear friction atom.
    data.set_axis_friction(AxisIdentifier::LinearY, 4.0);
    assert!(!data.is_dirty);
    match &data.compiled_atoms[3] {
        Atom::LinFriction(atom) => assert_eq!(atom.max_friction_force, 4.0),
        other => panic!("unexpected atom {other:?}"),
    }

    // No compiled LinFriction X atom exists: patching falls back to dirty.
    data.set_axis_friction(AxisIdentifier::LinearX, 10.0);
    assert!(data.is_dirty);
    compile_changed(&mut data);
    assert_eq!(
        data.atom_to_compiled_atom_offset[ATOM_LINEAR_FRICTION_X],
        176
    );
}

#[test]
fn linear_motor_null_semantics_are_preserved() {
    let motor = make_motor();
    let mut data = SixDofConstraintData::default();
    data.set_axis_motor(AxisIdentifier::LinearX, Some(Arc::clone(&motor)));
    data.set_linear_motor_enabled(0, false);
    // Same pointer: early return, does not re-enable.
    data.set_axis_motor(AxisIdentifier::LinearX, Some(Arc::clone(&motor)));
    assert!(!data.is_linear_motor_enabled(0));
    // Linear setAxisMotor with null disables the motor.
    data.set_axis_motor(AxisIdentifier::LinearX, None);
    assert!(!data.is_linear_motor_enabled(0));
    assert!(data.get_axis_motor(AxisIdentifier::LinearX).is_none());

    // setLinearMotor with null still sets is_enabled = true.
    let mut data = SixDofConstraintData::default();
    data.set_linear_motor(0, Some(Arc::clone(&motor)));
    assert!(data.is_linear_motor_enabled(0));
    data.set_linear_motor(0, None);
    assert!(data.is_linear_motor_enabled(0));
    assert!(data.get_linear_motor(0).is_none());
    // Same pointer (null -> null) returns early and leaves enabled untouched.
    data.set_linear_motor_enabled(0, false);
    data.set_linear_motor(0, None);
    assert!(!data.is_linear_motor_enabled(0));

    // Angular setAxisMotor with null keeps the angular motor atom enabled.
    let mut data = SixDofConstraintData::default();
    data.set_axis_motor(AxisIdentifier::AngularX, Some(Arc::clone(&motor)));
    assert!(data.are_angular_motors_enabled());
    data.set_axis_motor(AxisIdentifier::AngularX, None);
    assert!(data.are_angular_motors_enabled());
    assert!(data.get_axis_motor(AxisIdentifier::AngularX).is_none());

    let mut data = SixDofConstraintData::default();
    data.set_angular_motors_enabled(false);
    data.set_angular_motor(MotorIndex::Twist, Some(Arc::clone(&motor)));
    assert!(data.are_angular_motors_enabled());
    data.set_angular_motor(MotorIndex::Twist, None);
    assert!(data.are_angular_motors_enabled());
    assert!(data.get_angular_motor(MotorIndex::Twist).is_none());
}

#[test]
fn angular_motors_compile_slerp_and_slerp_motor_quirk() {
    let motor = make_motor();
    let mut data = SixDofConstraintData::default();
    data.set_axis_motor(AxisIdentifier::AngularX, Some(Arc::clone(&motor)));
    compile_changed(&mut data);
    assert_eq!(
        compiled_types(&data),
        [
            AtomType::TypeSetLocalTransforms,
            AtomType::TypeSetupStabilization,
            AtomType::TypeRagdollMotor,
        ]
    );
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_RAGDOLL_MOTORS], 176);
    assert_eq!(data.num_runtime_elements, 6);
    assert_eq!(&data.result_to_runtime[4..10], &[0, 1, 2, 3, 4, 5]);
    for result in [0, 1, 2, 3, 10, 16, 17, 18] {
        assert_eq!(data.result_to_runtime[result], -1);
    }
    assert_eq!(data.result_index_to_atom_offset[4], 176);
    assert_eq!(data.result_index_to_atom_offset[5], -1);
    assert_eq!(data.last_offset, 176);
    match &data.compiled_atoms[2] {
        Atom::RagdollMotor(atom) => {
            assert_eq!(atom.is_enabled, 1);
            assert_eq!(atom.ragdoll_motor_mode, RagdollMotorMode::Orthogonal3d);
            assert_eq!(atom.initialized_offset, 152);
            assert_eq!(atom.previous_target_angles_offset, 160);
        }
        other => panic!("unexpected atom {other:?}"),
    }

    // Clean patch of the enabled flag.
    data.set_angular_motors_enabled(false);
    assert!(!data.are_angular_motors_enabled());
    assert!(!data.is_dirty);
    assert_eq!(
        data.update_dirty_atoms(),
        UpdateAtomsResult::RuntimeUnchanged
    );
    match &data.compiled_atoms[2] {
        Atom::RagdollMotor(atom) => assert_eq!(atom.is_enabled, 0),
        other => panic!("unexpected atom {other:?}"),
    }
    // Re-enabling patches the atom back to enabled before testing SLERP recompiles.
    data.set_angular_motors_enabled(true);
    assert!(data.are_angular_motors_enabled());
    assert!(!data.is_dirty);

    // SLERP mode always marks dirty, even when unchanged.
    data.set_angular_motors_slerp_mode(true);
    assert!(data.is_dirty);
    assert!(data.is_angular_motor_in_slerp_mode());
    compile_changed(&mut data);
    assert_eq!(
        data.update_dirty_atoms(),
        UpdateAtomsResult::RuntimeUnchanged
    );
    data.set_angular_motors_slerp_mode(true);
    assert!(data.is_dirty);
    compile_changed(&mut data);
    match &data.compiled_atoms[2] {
        Atom::RagdollMotor(atom) => {
            assert_eq!(atom.ragdoll_motor_mode, RagdollMotorMode::Slerp3d);
        }
        other => panic!("unexpected atom {other:?}"),
    }

    // setAngularSLERPMotor stores into slot 0, marks dirty, and does not enable motors.
    let mut data = SixDofConstraintData::default();
    let slerp_motor = make_motor();
    data.set_angular_slerp_motor(Some(Arc::clone(&slerp_motor)));
    assert!(!data.are_angular_motors_enabled());
    assert!(data.is_dirty);
    assert!(Arc::ptr_eq(
        data.get_angular_motor(MotorIndex::Twist).unwrap(),
        &slerp_motor
    ));
    compile_changed(&mut data);
    // Ragdoll motors are disabled, so angular frictions are compiled instead.
    assert_eq!(
        compiled_types(&data),
        [
            AtomType::TypeSetLocalTransforms,
            AtomType::TypeSetupStabilization,
            AtomType::TypeAngFriction,
            AtomType::TypeAngFriction,
            AtomType::TypeAngFriction,
        ]
    );
    data.set_angular_slerp_motor(Some(Arc::clone(&slerp_motor)));
    assert!(data.is_dirty);
    assert!(!data.are_angular_motors_enabled());
    compile_changed(&mut data);

    // MOTOR_ALL orders Swing0, Swing1, Twist and stores the same pointer.
    let mut data = SixDofConstraintData::default();
    let all_motor = make_motor();
    data.set_angular_motor(MotorIndex::All, Some(Arc::clone(&all_motor)));
    assert!(data.are_angular_motors_enabled());
    for slot in &data.angular_motors {
        assert!(Arc::ptr_eq(slot.as_ref().unwrap(), &all_motor));
    }
    let all = data.get_angular_motor(MotorIndex::All).unwrap();
    assert!(Arc::ptr_eq(all, &all_motor));
}

#[test]
fn hinge_swing_fixed_and_twist_limit() {
    let mut data = SixDofConstraintData::default();
    data.set_axis_mode(AxisIdentifier::AngularY, AxisMode::Fixed);
    data.set_axis_mode(AxisIdentifier::AngularZ, AxisMode::Fixed);
    compile_changed(&mut data);
    assert_eq!(
        compiled_types(&data),
        [
            AtomType::TypeSetLocalTransforms,
            AtomType::TypeSetupStabilization,
            AtomType::TypeAngFriction,
            AtomType::TypeAng,
        ]
    );
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_ANG_FRICTION_X], 176);
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_ANG_FRICTION_Y], -1);
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_ANG_FRICTION_Z], -1);
    assert_eq!(data.result_to_runtime[4], 0);
    assert_eq!(data.result_to_runtime[5], 1);
    assert_eq!(data.result_to_runtime[17], 2);
    assert_eq!(data.result_to_runtime[18], 3);
    assert_eq!(data.result_index_to_atom_offset[4], 176);
    assert_eq!(data.result_index_to_atom_offset[17], 208);
    assert_eq!(data.result_index_to_atom_offset[18], -1);
    assert_eq!(data.num_runtime_elements, 4);
    match &data.compiled_atoms[3] {
        Atom::Ang(atom) => {
            assert_eq!(atom.constrained_axes, [1, 2, 0]);
            assert_eq!(atom.num_constrained_axes, 2);
            assert_eq!(atom.tau_factor, 0.8);
            assert_eq!(atom.damping_factor, 1.0);
        }
        other => panic!("unexpected atom {other:?}"),
    }
    let info = info_of(&data);
    assert_eq!(info.info.size_of_schemas, 32 + 48 + 96 + 0x100);
    assert_eq!(info.info.num_solver_results, 4);
    assert_eq!(info.info.num_solver_elem_temps, 2 + 2 + 4);
    assert_eq!(info.size_of_all_atoms, 144 + 32 + 32 + 32);
    assert_eq!(info.extra_schema_size, 2 * (48 - 32));

    // AngularX limited adds the twist limit after the hinge atom.
    let mut data = SixDofConstraintData::default();
    data.set_axis_mode(AxisIdentifier::AngularX, AxisMode::Limited);
    data.set_axis_mode(AxisIdentifier::AngularY, AxisMode::Fixed);
    data.set_axis_mode(AxisIdentifier::AngularZ, AxisMode::Fixed);
    data.set_axis_limits(AxisIdentifier::AngularX, -0.5, 0.5);
    compile_changed(&mut data);
    assert_eq!(
        compiled_types(&data),
        [
            AtomType::TypeSetLocalTransforms,
            AtomType::TypeSetupStabilization,
            AtomType::TypeAngFriction,
            AtomType::TypeAng,
            AtomType::TypeTwistLimit,
        ]
    );
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_TWIST_LIMIT], 240);
    assert_eq!(data.result_to_runtime[16], 4);
    assert_eq!(data.result_index_to_atom_offset[16], 240);
    assert_eq!(data.num_runtime_elements, 5);
    assert_eq!(data.last_offset, 240);
    match &data.compiled_atoms[4] {
        Atom::TwistLimit(atom) => {
            assert_eq!(atom.get_min_limit(), -0.5);
            assert_eq!(atom.get_max_limit(), 0.5);
            assert_eq!(atom.stiffness.tau_and_damping_factors(), (0.8, 1.0));
        }
        other => panic!("unexpected atom {other:?}"),
    }
}

#[test]
fn single_fixed_swing_branches_use_reverse_slot_mappings() {
    // freeConstraintAxis == 2, fixed twist.
    let mut data = SixDofConstraintData::default();
    data.set_axis_mode(AxisIdentifier::AngularX, AxisMode::Fixed);
    data.set_axis_mode(AxisIdentifier::AngularY, AxisMode::Fixed);
    compile_changed(&mut data);
    assert_eq!(
        compiled_types(&data),
        [
            AtomType::TypeSetLocalTransforms,
            AtomType::TypeSetupStabilization,
            AtomType::TypeAngFriction,
            AtomType::TypeAng,
        ]
    );
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_ANG_FRICTION_Z], 176);
    assert_eq!(data.result_to_runtime[8], 0);
    assert_eq!(data.result_to_runtime[9], 1);
    assert_eq!(data.result_to_runtime[16], 2);
    assert_eq!(data.result_to_runtime[18], 3);
    assert_eq!(data.result_to_runtime[17], -1);
    assert_eq!(data.result_index_to_atom_offset[8], 176);
    assert_eq!(data.result_index_to_atom_offset[16], 208);
    assert_eq!(data.result_index_to_atom_offset[18], 208);
    assert_eq!(data.last_offset, 208);
    match &data.compiled_atoms[3] {
        Atom::Ang(atom) => {
            assert_eq!(atom.constrained_axes, [0, 1, 2]);
            assert_eq!(atom.num_constrained_axes, 2);
        }
        other => panic!("unexpected atom {other:?}"),
    }

    // freeConstraintAxis == 1, fixed twist.
    let mut data = SixDofConstraintData::default();
    data.set_axis_mode(AxisIdentifier::AngularX, AxisMode::Fixed);
    data.set_axis_mode(AxisIdentifier::AngularZ, AxisMode::Fixed);
    compile_changed(&mut data);
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_ANG_FRICTION_Y], 176);
    assert_eq!(data.result_to_runtime[6], 0);
    assert_eq!(data.result_to_runtime[7], 1);
    assert_eq!(data.result_to_runtime[16], 2);
    assert_eq!(data.result_to_runtime[17], 3);
    assert_eq!(data.result_index_to_atom_offset[6], 176);
    assert_eq!(data.result_index_to_atom_offset[16], 208);
    assert_eq!(data.result_index_to_atom_offset[17], 208);
    match &data.compiled_atoms[3] {
        Atom::Ang(atom) => {
            assert_eq!(atom.constrained_axes, [2, 0, 1]);
            assert_eq!(atom.num_constrained_axes, 2);
        }
        other => panic!("unexpected atom {other:?}"),
    }

    // freeConstraintAxis == 2, fixed twist, free axis limited: AngLimit uses SWING0.
    let mut data = SixDofConstraintData::default();
    data.set_axis_mode(AxisIdentifier::AngularX, AxisMode::Fixed);
    data.set_axis_mode(AxisIdentifier::AngularY, AxisMode::Fixed);
    data.set_axis_mode(AxisIdentifier::AngularZ, AxisMode::Limited);
    data.set_axis_limits(AxisIdentifier::AngularZ, -0.3, 0.4);
    compile_changed(&mut data);
    assert_eq!(
        compiled_types(&data),
        [
            AtomType::TypeSetLocalTransforms,
            AtomType::TypeSetupStabilization,
            AtomType::TypeAngFriction,
            AtomType::TypeAng,
            AtomType::TypeAngLimit,
        ]
    );
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_ANG_FRICTION_Z], 176);
    assert_eq!(data.result_to_runtime[8], 0);
    assert_eq!(data.result_to_runtime[9], 1);
    assert_eq!(data.result_to_runtime[16], 2);
    assert_eq!(data.result_to_runtime[18], 3);
    assert_eq!(data.result_to_runtime[17], 4);
    assert_eq!(data.result_index_to_atom_offset[8], 176);
    assert_eq!(data.result_index_to_atom_offset[16], 208);
    assert_eq!(data.result_index_to_atom_offset[18], 208);
    assert_eq!(data.result_index_to_atom_offset[17], 240);
    match &data.compiled_atoms[4] {
        Atom::AngLimit(atom) => {
            assert_eq!(atom.is_enabled, 1);
            assert_eq!(atom.limit_axis, 2);
            assert_eq!(atom.cosine_axis, 0);
            assert_eq!(atom.min_angle, -0.3);
            assert_eq!(atom.max_angle, 0.4);
            assert_eq!(atom.stiffness.tau_and_damping_factors(), (0.8, 1.0));
        }
        other => panic!("unexpected atom {other:?}"),
    }

    // freeConstraintAxis == 1, fixed twist, free axis limited: AngLimit uses SWING1.
    let mut data = SixDofConstraintData::default();
    data.set_axis_mode(AxisIdentifier::AngularX, AxisMode::Fixed);
    data.set_axis_mode(AxisIdentifier::AngularZ, AxisMode::Fixed);
    data.set_axis_mode(AxisIdentifier::AngularY, AxisMode::Limited);
    data.set_axis_limits(AxisIdentifier::AngularY, -0.2, 0.5);
    compile_changed(&mut data);
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_ANG_FRICTION_Y], 176);
    assert_eq!(data.result_to_runtime[6], 0);
    assert_eq!(data.result_to_runtime[7], 1);
    assert_eq!(data.result_to_runtime[16], 2);
    assert_eq!(data.result_to_runtime[17], 3);
    assert_eq!(data.result_to_runtime[18], 4);
    assert_eq!(data.result_index_to_atom_offset[6], 176);
    assert_eq!(data.result_index_to_atom_offset[16], 208);
    assert_eq!(data.result_index_to_atom_offset[17], 208);
    assert_eq!(data.result_index_to_atom_offset[18], 240);
    match &data.compiled_atoms[4] {
        Atom::AngLimit(atom) => {
            assert_eq!(atom.limit_axis, 1);
            assert_eq!(atom.min_angle, -0.2);
            assert_eq!(atom.max_angle, 0.5);
        }
        other => panic!("unexpected atom {other:?}"),
    }
}

#[test]
fn single_free_swing_without_fixed_twist_branches() {
    // freeConstraintAxis == 1, twist limited, free axis unlimited.
    let mut data = SixDofConstraintData::default();
    data.set_axis_mode(AxisIdentifier::AngularX, AxisMode::Limited);
    data.set_axis_mode(AxisIdentifier::AngularZ, AxisMode::Fixed);
    data.set_axis_limits(AxisIdentifier::AngularX, -0.6, 0.6);
    compile_changed(&mut data);
    assert_eq!(
        compiled_types(&data),
        [
            AtomType::TypeSetLocalTransforms,
            AtomType::TypeSetupStabilization,
            AtomType::TypeAngFriction,
            AtomType::TypeAngFriction,
            AtomType::TypeTwistLimit,
            AtomType::TypeAng,
        ]
    );
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_ANG_FRICTION_X], 176);
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_ANG_FRICTION_Y], 208);
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_ANG_FRICTION_Z], -1);
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_TWIST_LIMIT], 240);
    assert_eq!(data.result_to_runtime[4], 0);
    assert_eq!(data.result_to_runtime[5], 1);
    assert_eq!(data.result_to_runtime[6], 2);
    assert_eq!(data.result_to_runtime[7], 3);
    assert_eq!(data.result_to_runtime[16], 4);
    assert_eq!(data.result_to_runtime[17], 5);
    assert_eq!(data.result_index_to_atom_offset[4], 176);
    assert_eq!(data.result_index_to_atom_offset[6], 208);
    assert_eq!(data.result_index_to_atom_offset[16], 240);
    assert_eq!(data.result_index_to_atom_offset[17], 288);
    assert_eq!(data.last_offset, 288);
    match &data.compiled_atoms[5] {
        Atom::Ang(atom) => {
            assert_eq!(atom.constrained_axes, [2, 0, 1]);
            assert_eq!(atom.num_constrained_axes, 1);
        }
        other => panic!("unexpected atom {other:?}"),
    }

    // Same, with the free axis limited too: AngLimit uses the other swing slot.
    let mut data = SixDofConstraintData::default();
    data.set_axis_mode(AxisIdentifier::AngularX, AxisMode::Limited);
    data.set_axis_mode(AxisIdentifier::AngularY, AxisMode::Limited);
    data.set_axis_mode(AxisIdentifier::AngularZ, AxisMode::Fixed);
    data.set_axis_limits(AxisIdentifier::AngularX, -0.6, 0.6);
    data.set_axis_limits(AxisIdentifier::AngularY, -0.1, 0.2);
    compile_changed(&mut data);
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_TWIST_LIMIT], 240);
    assert_eq!(data.result_to_runtime[4], 0);
    assert_eq!(data.result_to_runtime[6], 2);
    assert_eq!(data.result_to_runtime[16], 4);
    assert_eq!(data.result_to_runtime[17], 5);
    assert_eq!(data.result_to_runtime[18], 6);
    assert_eq!(data.result_index_to_atom_offset[4], 176);
    assert_eq!(data.result_index_to_atom_offset[6], 208);
    assert_eq!(data.result_index_to_atom_offset[16], 240);
    assert_eq!(data.result_index_to_atom_offset[17], 288);
    assert_eq!(data.result_index_to_atom_offset[18], 320);
    assert_eq!(data.last_offset, 320);
    match &data.compiled_atoms[5] {
        Atom::Ang(atom) => assert_eq!(atom.constrained_axes, [2, 0, 1]),
        other => panic!("unexpected atom {other:?}"),
    }
    match &data.compiled_atoms[6] {
        Atom::AngLimit(atom) => {
            assert_eq!(atom.limit_axis, 1);
            assert_eq!(atom.min_angle, -0.1);
            assert_eq!(atom.max_angle, 0.2);
        }
        other => panic!("unexpected atom {other:?}"),
    }

    // freeConstraintAxis == 2, no twist limit, free axis limited: AngLimit uses SWING0.
    let mut data = SixDofConstraintData::default();
    data.set_axis_mode(AxisIdentifier::AngularY, AxisMode::Fixed);
    data.set_axis_mode(AxisIdentifier::AngularZ, AxisMode::Limited);
    data.set_axis_limits(AxisIdentifier::AngularZ, -0.4, 0.3);
    compile_changed(&mut data);
    assert_eq!(
        compiled_types(&data),
        [
            AtomType::TypeSetLocalTransforms,
            AtomType::TypeSetupStabilization,
            AtomType::TypeAngFriction,
            AtomType::TypeAngFriction,
            AtomType::TypeAng,
            AtomType::TypeAngLimit,
        ]
    );
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_ANG_FRICTION_X], 176);
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_ANG_FRICTION_Z], 208);
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_TWIST_LIMIT], -1);
    assert_eq!(data.result_to_runtime[4], 0);
    assert_eq!(data.result_to_runtime[5], 1);
    assert_eq!(data.result_to_runtime[8], 2);
    assert_eq!(data.result_to_runtime[9], 3);
    assert_eq!(data.result_to_runtime[18], 4);
    assert_eq!(data.result_to_runtime[17], 5);
    assert_eq!(data.result_index_to_atom_offset[4], 176);
    assert_eq!(data.result_index_to_atom_offset[8], 208);
    assert_eq!(data.result_index_to_atom_offset[18], 240);
    assert_eq!(data.result_index_to_atom_offset[17], 272);
    match &data.compiled_atoms[4] {
        Atom::Ang(atom) => {
            assert_eq!(atom.constrained_axes, [2, 0, 2]);
            assert_eq!(atom.num_constrained_axes, 1);
        }
        other => panic!("unexpected atom {other:?}"),
    }
    match &data.compiled_atoms[5] {
        Atom::AngLimit(atom) => {
            assert_eq!(atom.limit_axis, 2);
            assert_eq!(atom.min_angle, -0.4);
            assert_eq!(atom.max_angle, 0.3);
        }
        other => panic!("unexpected atom {other:?}"),
    }
}

#[test]
fn twist_fixed_and_single_swing_limit_branches() {
    // Twist fixed, no swing limits.
    let mut data = SixDofConstraintData::default();
    data.set_axis_mode(AxisIdentifier::AngularX, AxisMode::Fixed);
    compile_changed(&mut data);
    assert_eq!(
        compiled_types(&data),
        [
            AtomType::TypeSetLocalTransforms,
            AtomType::TypeSetupStabilization,
            AtomType::TypeAngFriction,
            AtomType::TypeAngFriction,
            AtomType::TypeAng,
        ]
    );
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_ANG_FRICTION_Y], 176);
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_ANG_FRICTION_Z], 208);
    assert_eq!(data.result_to_runtime[6], 0);
    assert_eq!(data.result_to_runtime[7], 1);
    assert_eq!(data.result_to_runtime[8], 2);
    assert_eq!(data.result_to_runtime[9], 3);
    assert_eq!(data.result_to_runtime[16], 4);
    assert_eq!(data.result_index_to_atom_offset[6], 176);
    assert_eq!(data.result_index_to_atom_offset[8], 208);
    assert_eq!(data.result_index_to_atom_offset[16], 240);
    match &data.compiled_atoms[4] {
        Atom::Ang(atom) => {
            assert_eq!(atom.constrained_axes, [0, 1, 2]);
            assert_eq!(atom.num_constrained_axes, 1);
            assert_eq!(atom.tau_factor, 0.8);
            assert_eq!(atom.damping_factor, 1.0);
        }
        other => panic!("unexpected atom {other:?}"),
    }

    // Twist limited with all three angular frictions.
    let mut data = SixDofConstraintData::default();
    data.set_axis_mode(AxisIdentifier::AngularX, AxisMode::Limited);
    data.set_axis_limits(AxisIdentifier::AngularX, -0.7, 0.7);
    compile_changed(&mut data);
    assert_eq!(
        compiled_types(&data),
        [
            AtomType::TypeSetLocalTransforms,
            AtomType::TypeSetupStabilization,
            AtomType::TypeAngFriction,
            AtomType::TypeAngFriction,
            AtomType::TypeAngFriction,
            AtomType::TypeTwistLimit,
        ]
    );
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_TWIST_LIMIT], 272);
    assert_eq!(data.result_to_runtime[4], 0);
    assert_eq!(data.result_to_runtime[9], 5);
    assert_eq!(data.result_to_runtime[16], 6);
    assert_eq!(data.result_index_to_atom_offset[4], 176);
    assert_eq!(data.result_index_to_atom_offset[6], 208);
    assert_eq!(data.result_index_to_atom_offset[8], 240);
    assert_eq!(data.result_index_to_atom_offset[16], 272);

    // Single swing axis limited (Y): direct AngLimit mapped to SWING0.
    let mut data = SixDofConstraintData::default();
    data.set_axis_mode(AxisIdentifier::AngularY, AxisMode::Limited);
    data.set_axis_limits(AxisIdentifier::AngularY, -0.25, 0.35);
    compile_changed(&mut data);
    assert_eq!(
        compiled_types(&data),
        [
            AtomType::TypeSetLocalTransforms,
            AtomType::TypeSetupStabilization,
            AtomType::TypeAngFriction,
            AtomType::TypeAngFriction,
            AtomType::TypeAngFriction,
            AtomType::TypeAngLimit,
        ]
    );
    assert_eq!(data.result_to_runtime[4], 0);
    assert_eq!(data.result_to_runtime[9], 5);
    assert_eq!(data.result_to_runtime[17], 6);
    assert_eq!(data.result_index_to_atom_offset[17], 272);
    match &data.compiled_atoms[5] {
        Atom::AngLimit(atom) => {
            assert_eq!(atom.is_enabled, 1);
            assert_eq!(atom.limit_axis, 1);
            assert_eq!(atom.cosine_axis, 0);
            assert_eq!(atom.min_angle, -0.25);
            assert_eq!(atom.max_angle, 0.35);
            assert_eq!(atom.stiffness.tau_and_damping_factors(), (0.8, 1.0));
        }
        other => panic!("unexpected atom {other:?}"),
    }

    // Single swing axis limited (Z): direct AngLimit mapped to SWING1.
    let mut data = SixDofConstraintData::default();
    data.set_axis_mode(AxisIdentifier::AngularZ, AxisMode::Limited);
    data.set_axis_limits(AxisIdentifier::AngularZ, -0.15, 0.45);
    compile_changed(&mut data);
    assert_eq!(data.result_to_runtime[18], 6);
    assert_eq!(data.result_index_to_atom_offset[18], 272);
    match &data.compiled_atoms[5] {
        Atom::AngLimit(atom) => {
            assert_eq!(atom.limit_axis, 2);
            assert_eq!(atom.min_angle, -0.15);
            assert_eq!(atom.max_angle, 0.45);
        }
        other => panic!("unexpected atom {other:?}"),
    }
}

#[test]
fn elliptical_limit_symmetric_compiles_and_smears_blueprint() {
    let mut data = SixDofConstraintData::default();
    data.set_axis_mode(AxisIdentifier::AngularY, AxisMode::Limited);
    data.set_axis_mode(AxisIdentifier::AngularZ, AxisMode::Limited);
    data.set_axis_limits(AxisIdentifier::AngularY, -1.0, 1.0);
    data.set_axis_limits(AxisIdentifier::AngularZ, -0.5, 0.5);
    compile_changed(&mut data);

    assert_eq!(
        compiled_types(&data),
        [
            AtomType::TypeSetLocalTransforms,
            AtomType::TypeSetupStabilization,
            AtomType::TypeAngFriction,
            AtomType::TypeAngFriction,
            AtomType::TypeAngFriction,
            AtomType::TypeEllipticalLimit,
        ]
    );
    assert_eq!(
        data.atom_to_compiled_atom_offset[ATOM_ELLIPTICAL_LIMIT],
        272
    );
    assert_eq!(data.result_to_runtime[4], 0);
    assert_eq!(data.result_to_runtime[6], 2);
    assert_eq!(data.result_to_runtime[8], 4);
    assert_eq!(data.result_to_runtime[17], 6);
    assert_eq!(data.result_to_runtime[18], 7);
    assert_eq!(data.result_index_to_atom_offset[4], 176);
    assert_eq!(data.result_index_to_atom_offset[6], 208);
    assert_eq!(data.result_index_to_atom_offset[8], 240);
    assert_eq!(data.result_index_to_atom_offset[17], 272);
    assert_eq!(data.result_index_to_atom_offset[18], -1);
    assert_eq!(data.num_runtime_elements, 8);
    assert_eq!(data.last_offset, 272);

    assert_eq!(data.get_swing0_limit(), 1.0);
    assert_eq!(data.get_swing1_limit(), 0.5);
    match &data.compiled_atoms[5] {
        Atom::EllipticalLimit(atom) => {
            assert_eq!(*atom, data.blueprints.elliptical_limit);
            assert_eq!(atom.is_enabled, 1);
            assert_eq!(atom.angle0, 1.0);
            assert_eq!(atom.angle1, 0.5);
            assert_eq!(atom.elliptical_limit_enabled, 1);
            assert_eq!(atom.cone_limit_enabled, 0);
            assert_eq!(atom.angular_limits_tau_factor, 0.8);
            assert_eq!(atom.angular_limits_damp_factor, 1.0);
            assert!(approx(atom.angle_corrected0, sphere_planar_project(1.0)));
            assert!(approx(atom.angle_corrected1, sphere_planar_project(0.5)));
            assert!(approx(
                atom.angle_corrected0_inv,
                1.0 / sphere_planar_project(1.0)
            ));
            assert!(approx(
                atom.angle_corrected1_inv,
                1.0 / sphere_planar_project(0.5)
            ));
        }
        other => panic!("unexpected atom {other:?}"),
    }
    assert_eq!(data.compiled_atoms.len(), 6);
}

#[test]
fn elliptical_limit_reorientation_with_extra_transforms() {
    let mut data = SixDofConstraintData::default();
    data.blueprints.transforms.transform_a.translation = Vector4 {
        x: 4.0,
        y: 5.0,
        z: 6.0,
        w: 0.0,
    };
    data.blueprints.transforms.transform_b.translation = Vector4 {
        x: 1.0,
        y: 2.0,
        z: 3.0,
        w: 0.0,
    };
    data.set_axis_mode(AxisIdentifier::AngularY, AxisMode::Limited);
    data.set_axis_mode(AxisIdentifier::AngularZ, AxisMode::Limited);
    data.set_axis_limits(AxisIdentifier::AngularY, -0.5, 1.5);
    data.set_axis_limits(AxisIdentifier::AngularZ, -0.2, 0.6);
    let original_transforms = data.blueprints.transforms;
    compile_changed(&mut data);

    assert_eq!(
        compiled_types(&data),
        [
            AtomType::TypeSetLocalTransforms,
            AtomType::TypeSetupStabilization,
            AtomType::TypeAngFriction,
            AtomType::TypeAngFriction,
            AtomType::TypeAngFriction,
            AtomType::TypeSetLocalTransforms,
            AtomType::TypeEllipticalLimit,
            AtomType::TypeSetLocalTransforms,
        ]
    );
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_ANG_FRICTION_X], 176);
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_ANG_FRICTION_Y], 208);
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_ANG_FRICTION_Z], 240);
    assert_eq!(
        data.atom_to_compiled_atom_offset[ATOM_ELLIPTICAL_LIMIT],
        416
    );
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_TWIST_LIMIT], -1);

    assert_eq!(data.result_to_runtime[4], 0);
    assert_eq!(data.result_to_runtime[6], 2);
    assert_eq!(data.result_to_runtime[8], 4);
    assert_eq!(data.result_to_runtime[17], 6);
    assert_eq!(data.result_to_runtime[18], 7);
    assert_eq!(data.result_index_to_atom_offset[17], 416);
    assert_eq!(data.result_index_to_atom_offset[18], -1);
    assert_eq!(data.num_runtime_elements, 8);
    assert_eq!(data.last_offset, 480);

    // Extra transforms: A copied, B translation copied, B rotation = a1 * a0 * B.
    let expected_a0 = Quat::from_axis_angle_sdk(
        Vec4::new(
            original_transforms.transform_b.rotation.col1.x,
            original_transforms.transform_b.rotation.col1.y,
            original_transforms.transform_b.rotation.col1.z,
            0.0,
        ),
        0.5,
    )
    .to_matrix_sdk();
    let expected_a1 = Quat::from_axis_angle_sdk(
        Vec4::new(
            original_transforms.transform_b.rotation.col2.x,
            original_transforms.transform_b.rotation.col2.y,
            original_transforms.transform_b.rotation.col2.z,
            0.0,
        ),
        0.2,
    )
    .to_matrix_sdk();
    let expected_rotation = expected_a1
        .mul_mat_sdk(expected_a0)
        .mul_mat_sdk(rotation_to_mat3(original_transforms.transform_b.rotation));
    let extra = match &data.compiled_atoms[5] {
        Atom::SetLocalTransforms(atom) => *atom,
        other => panic!("unexpected atom {other:?}"),
    };
    assert_eq!(extra.transform_a, original_transforms.transform_a);
    assert_eq!(
        extra.transform_b.translation,
        original_transforms.transform_b.translation
    );
    assert!(approx_rotation(
        extra.transform_b.rotation,
        mat3_to_rotation(expected_rotation)
    ));

    // Blueprint swing angles are smeared with the reoriented values.
    assert_eq!(data.get_swing0_limit(), 1.0);
    assert_eq!(data.get_swing1_limit(), 0.4);
    let expected_ratio = 1.0_f32 / (0.4_f32 * 2.0 + f32::EPSILON);
    let expected_ratio = expected_ratio.clamp(1.0, 1.5);
    let expected_ratio = (expected_ratio - 1.0) * 2.0;
    let a = 1.1_f32 * 1.0_f32;
    let b = a * 1.2 + 0.2;
    let c = a + expected_ratio * (b - a);
    let expected_corrected0 = sphere_planar_project(c);
    let expected_corrected1 = sphere_planar_project(0.4);
    match &data.compiled_atoms[6] {
        Atom::EllipticalLimit(atom) => {
            assert_eq!(*atom, data.blueprints.elliptical_limit);
            assert_eq!(atom.angle0, 1.0);
            assert_eq!(atom.angle1, 0.4);
            assert_eq!(atom.elliptical_limit_enabled, 1);
            assert_eq!(atom.cone_limit_enabled, 1);
            assert_eq!(atom.cone_angle, 1.0);
            assert!(approx(
                atom.cone_angle_corrected,
                sphere_planar_project(1.0)
            ));
            assert!(approx(atom.angle_corrected0, expected_corrected0));
            assert!(approx(atom.angle_corrected1, expected_corrected1));
            assert!(approx(atom.angle_corrected0_inv, 1.0 / expected_corrected0));
            assert!(approx(atom.angle_corrected1_inv, 1.0 / expected_corrected1));
        }
        other => panic!("unexpected atom {other:?}"),
    }

    // The trailing transform atom restores the original frame.
    match &data.compiled_atoms[7] {
        Atom::SetLocalTransforms(atom) => assert_eq!(*atom, original_transforms),
        other => panic!("unexpected atom {other:?}"),
    }
    assert_eq!(data.blueprints.transforms, original_transforms);
    assert_eq!(data.compiled_atoms.len(), 8);
}

#[test]
fn setters_patch_and_dirty_quirks() {
    // Axis mode changes only mark dirty on actual change.
    let mut data = SixDofConstraintData::default();
    compile_changed(&mut data);
    let compiled_before = data.compiled_atoms.clone();
    data.set_axis_mode(AxisIdentifier::LinearX, AxisMode::Unlimited);
    assert!(!data.is_dirty);
    assert_eq!(
        data.update_dirty_atoms(),
        UpdateAtomsResult::RuntimeUnchanged
    );
    assert_eq!(data.compiled_atoms, compiled_before);
    data.set_axis_mode(AxisIdentifier::LinearX, AxisMode::Limited);
    assert!(data.is_dirty);
    compile_changed(&mut data);
    assert_eq!(
        compiled_types(&data),
        [
            AtomType::TypeSetLocalTransforms,
            AtomType::TypeSetupStabilization,
            AtomType::TypeAngFriction,
            AtomType::TypeAngFriction,
            AtomType::TypeAngFriction,
            AtomType::TypeLinLimit,
        ]
    );
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_LINEAR_LIMIT_X], 272);
    assert_eq!(data.result_to_runtime[0], 6);
    assert_eq!(data.result_index_to_atom_offset[0], 272);
    assert_eq!(data.last_offset, 272);

    // Linear limit patch on clean data.
    data.set_axis_limits(AxisIdentifier::LinearX, -1.0, 2.0);
    assert!(!data.is_dirty);
    assert_eq!(
        data.update_dirty_atoms(),
        UpdateAtomsResult::RuntimeUnchanged
    );
    match &data.compiled_atoms[5] {
        Atom::LinLimit(atom) => {
            assert_eq!(atom.min, -1.0);
            assert_eq!(atom.max, 2.0);
        }
        other => panic!("unexpected atom {other:?}"),
    }
    data.set_axis_limits(AxisIdentifier::LinearX, -1.0, 2.0);
    assert!(!data.is_dirty);

    // Direct linear axis setters always mark dirty, even for the same value.
    data.set_linear_axis_min_limit(0, -1.0);
    assert!(data.is_dirty);
    compile_changed(&mut data);
    data.set_linear_axis_max_limit(0, 2.0);
    assert!(data.is_dirty);
    compile_changed(&mut data);
    data.set_linear_axis_friction(0, 5.0);
    assert!(data.is_dirty);
    compile_changed(&mut data);
    assert_eq!(data.result_to_runtime[10], 0);
    assert_eq!(data.result_to_runtime[0], 8);

    // Angular X limits patch the compiled twist limit; Y/Z limits mark dirty.
    let mut data = SixDofConstraintData::default();
    data.set_axis_mode(AxisIdentifier::AngularX, AxisMode::Limited);
    compile_changed(&mut data);
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_TWIST_LIMIT], 272);
    data.set_twist_angular_limits(-0.25, 0.75);
    assert!(!data.is_dirty);
    assert_eq!(
        data.update_dirty_atoms(),
        UpdateAtomsResult::RuntimeUnchanged
    );
    match &data.compiled_atoms[5] {
        Atom::TwistLimit(atom) => {
            assert_eq!(atom.get_min_limit(), -0.25);
            assert_eq!(atom.get_max_limit(), 0.75);
        }
        other => panic!("unexpected atom {other:?}"),
    }
    data.set_axis_limits(AxisIdentifier::AngularX, -0.25, 0.75);
    assert!(!data.is_dirty);
    data.set_axis_limits(AxisIdentifier::AngularX, -0.5, 0.5);
    assert!(!data.is_dirty);
    match &data.compiled_atoms[5] {
        Atom::TwistLimit(atom) => assert_eq!(atom.get_min_limit(), -0.5),
        other => panic!("unexpected atom {other:?}"),
    }

    let mut data = SixDofConstraintData::default();
    compile_changed(&mut data);
    data.set_axis_limits(AxisIdentifier::AngularY, -0.1, 0.1);
    assert!(data.is_dirty);
    assert_eq!(data.get_axis_min_limit(AxisIdentifier::AngularY), -0.1);
    assert_eq!(data.get_axis_max_limit(AxisIdentifier::AngularY), 0.1);
    compile_changed(&mut data);
    data.set_axis_limits(AxisIdentifier::AngularY, -0.1, 0.1);
    assert!(!data.is_dirty);

    // Swing min/max blueprints mark dirty only on change and do not touch angle0/1.
    let mut data = SixDofConstraintData::default();
    compile_changed(&mut data);
    data.set_swing0_min(-REAL_PI);
    data.set_swing0_max(REAL_PI);
    data.set_swing1_min(-REAL_PI);
    data.set_swing1_max(REAL_PI);
    assert!(!data.is_dirty);
    data.set_swing0_min(-0.3);
    assert!(data.is_dirty);
    assert_eq!(data.blueprints.elliptical_min_max[0], -0.3);
    assert_eq!(data.blueprints.elliptical_limit.angle0, REAL_PI);
    compile_changed(&mut data);
    data.set_swing1_max(0.4);
    assert!(data.is_dirty);
    assert_eq!(data.blueprints.elliptical_min_max[3], 0.4);
    assert_eq!(data.blueprints.elliptical_limit.angle1, REAL_PI);
}

#[test]
fn swing_limit_setters_clamp_and_smear_blueprint() {
    let mut data = SixDofConstraintData::default();
    data.set_swing0_limit(0.5);
    assert_eq!(
        data.blueprints.elliptical_min_max,
        [-0.5, 0.5, -REAL_PI, REAL_PI]
    );
    assert_eq!(data.get_swing0_limit(), 0.5);
    assert_eq!(data.blueprints.elliptical_limit.elliptical_limit_enabled, 1);
    assert_eq!(data.blueprints.elliptical_limit.cone_limit_enabled, 1);
    assert_eq!(data.blueprints.elliptical_limit.cone_angle, REAL_PI);
    assert!(approx(
        data.blueprints.elliptical_limit.cone_angle_corrected,
        REAL_PI * 1.2
    ));
    assert!(approx(
        data.blueprints.elliptical_limit.angle_corrected0,
        sphere_planar_project(0.5)
    ));
    let a = 1.1_f32 * REAL_PI;
    let b = a * 1.2 + 0.2;
    assert!(approx(
        data.blueprints.elliptical_limit.angle_corrected1,
        sphere_planar_project(b)
    ));

    // Clamp above PI resets both axes to PI: equal-angle cone-only path.
    data.set_swing0_limit(5.0);
    assert_eq!(data.get_swing0_limit(), REAL_PI);
    assert_eq!(
        data.blueprints.elliptical_min_max,
        [-REAL_PI, REAL_PI, -REAL_PI, REAL_PI]
    );
    assert_eq!(data.blueprints.elliptical_limit.elliptical_limit_enabled, 0);
    assert_eq!(data.blueprints.elliptical_limit.cone_limit_enabled, 1);
    assert_eq!(data.blueprints.elliptical_limit.cone_angle, REAL_PI);
    assert!(approx(
        data.blueprints.elliptical_limit.angle_corrected0,
        REAL_PI * 1.2
    ));
    assert!(approx(
        data.blueprints.elliptical_limit.angle_corrected0_inv,
        1.0 / (REAL_PI * 1.2)
    ));

    // Clamp below zero gives angle0 = 0, angle1 = PI.
    data.set_swing0_limit(-1.0);
    assert_eq!(data.get_swing0_limit(), 0.0);
    assert_eq!(data.blueprints.elliptical_min_max[0], 0.0);
    assert_eq!(data.blueprints.elliptical_min_max[1], 0.0);
    assert!(approx(
        data.blueprints.elliptical_limit.angle_corrected0,
        0.01
    ));
    assert_eq!(data.blueprints.elliptical_limit.cone_limit_enabled, 1);
    assert_eq!(data.blueprints.elliptical_limit.elliptical_limit_enabled, 1);

    // setSwing1Limit clamps and only dirties when the clamped value changes.
    let mut data = SixDofConstraintData::default();
    compile_changed(&mut data);
    data.set_swing1_limit(10.0);
    assert!(!data.is_dirty);
    data.set_swing1_limit(-1.0);
    assert!(data.is_dirty);
    assert_eq!(data.get_swing1_limit(), 0.0);
    assert_eq!(data.blueprints.elliptical_min_max[2], 0.0);
    assert_eq!(data.blueprints.elliptical_min_max[3], 0.0);
    assert!(approx(
        data.blueprints.elliptical_limit.angle_corrected1,
        0.01
    ));
    assert_eq!(data.blueprints.elliptical_limit.cone_limit_enabled, 1);
}

#[test]
fn angular_limit_factor_setters_do_not_dirty_or_patch() {
    let mut data = SixDofConstraintData::default();
    compile_changed(&mut data);
    let compiled_before = data.compiled_atoms.clone();
    data.set_angular_limits_damp_factor(0.25);
    assert!(!data.is_dirty);
    assert_eq!(data.get_angular_limits_damp_factor(), 0.25);
    assert_eq!(data.get_angular_limits_tau_factor(), 0.8);
    assert_eq!(
        data.blueprints
            .twist_limit
            .stiffness
            .tau_and_damping_factors(),
        (0.8, 0.25)
    );
    assert_eq!(
        data.blueprints.elliptical_limit.angular_limits_damp_factor,
        0.25
    );
    assert_eq!(
        data.update_dirty_atoms(),
        UpdateAtomsResult::RuntimeUnchanged
    );
    assert_eq!(data.compiled_atoms, compiled_before);

    data.set_angular_limits_tau_factor(0.5);
    assert!(!data.is_dirty);
    assert_eq!(data.get_angular_limits_tau_factor(), 0.5);
    assert_eq!(data.get_angular_limits_damp_factor(), 0.25);
    assert_eq!(
        data.blueprints
            .twist_limit
            .stiffness
            .tau_and_damping_factors(),
        (0.5, 0.25)
    );
    assert_eq!(
        data.blueprints.elliptical_limit.angular_limits_tau_factor,
        0.5
    );
    assert_eq!(
        data.update_dirty_atoms(),
        UpdateAtomsResult::RuntimeUnchanged
    );

    // Spring/damper stiffness is left untouched by both setters.
    let mut data = SixDofConstraintData::default();
    {
        let stiffness = data.access_angular_stiffness();
        stiffness.kind = StiffnessKind::SpringDamper;
        stiffness.strength = 0.1;
        stiffness.damping = 0.2;
    }
    data.set_angular_limits_damp_factor(0.7);
    data.set_angular_limits_tau_factor(0.9);
    let stiffness = &data.blueprints.twist_limit.stiffness;
    assert_eq!(stiffness.kind, StiffnessKind::SpringDamper);
    assert_eq!(stiffness.strength, 0.1);
    assert_eq!(stiffness.damping, 0.2);
    assert_eq!(data.get_angular_limits_tau_factor(), 0.1);
    assert_eq!(data.get_angular_limits_damp_factor(), 0.2);
    assert_eq!(
        data.blueprints.elliptical_limit.angular_limits_tau_factor,
        0.9
    );
    assert_eq!(
        data.blueprints.elliptical_limit.angular_limits_damp_factor,
        0.7
    );
}

#[test]
fn inertia_stabilization_factor_clamps_and_patches() {
    let mut data = SixDofConstraintData::default();
    for axis in [
        AxisIdentifier::LinearX,
        AxisIdentifier::LinearY,
        AxisIdentifier::LinearZ,
    ] {
        data.set_axis_mode(axis, AxisMode::Fixed);
    }
    compile_changed(&mut data);
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_BALL_SOCKET], 272);
    assert_eq!(data.get_inertia_stabilization_factor(), Some(0.0));

    data.set_inertia_stabilization_factor(2.0).unwrap();
    assert_eq!(data.get_inertia_stabilization_factor(), Some(1.0));
    assert!(!data.is_dirty);
    assert_eq!(
        data.update_dirty_atoms(),
        UpdateAtomsResult::RuntimeUnchanged
    );
    match &data.compiled_atoms[5] {
        Atom::BallSocket(atom) => assert_eq!(atom.inertia_stabilization_factor, 1.0),
        other => panic!("unexpected atom {other:?}"),
    }

    data.set_inertia_stabilization_factor(-1.0).unwrap();
    assert_eq!(data.get_inertia_stabilization_factor(), Some(0.0));
    match &data.compiled_atoms[5] {
        Atom::BallSocket(atom) => assert_eq!(atom.inertia_stabilization_factor, 0.0),
        other => panic!("unexpected atom {other:?}"),
    }

    data.set_inertia_stabilization_factor(0.5).unwrap();
    assert_eq!(data.get_inertia_stabilization_factor(), Some(0.5));
    assert!(!data.is_dirty);
    match &data.compiled_atoms[5] {
        Atom::BallSocket(atom) => assert_eq!(atom.inertia_stabilization_factor, 0.5),
        other => panic!("unexpected atom {other:?}"),
    }

    // No compiled ball socket: the patch helper falls back to dirty.
    let mut data = SixDofConstraintData::default();
    compile_changed(&mut data);
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_BALL_SOCKET], -1);
    data.set_inertia_stabilization_factor(0.5).unwrap();
    assert!(data.is_dirty);
    compile_changed(&mut data);
    assert_eq!(data.get_inertia_stabilization_factor(), Some(0.5));
}

#[test]
fn linear_limit_strength_projection_and_limit_patches() {
    let mut data = SixDofConstraintData::default();
    data.set_linear_distance_projection_axis(ProjectionAxis::AxisX, true);
    data.set_linear_limit(2.0);
    compile_changed(&mut data);
    assert_eq!(
        compiled_types(&data),
        [
            AtomType::TypeSetLocalTransforms,
            AtomType::TypeSetupStabilization,
            AtomType::TypeStiffSpring,
            AtomType::TypeAngFriction,
            AtomType::TypeAngFriction,
            AtomType::TypeAngFriction,
        ]
    );
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_STIFF_SPRING], 176);
    assert_eq!(data.get_linear_limit(), 2.0);
    assert_eq!(data.get_linear_distance_projection_axis(), 0);
    match &data.compiled_atoms[2] {
        Atom::StiffSpring(atom) => {
            assert_eq!(atom.max_length, 2.0);
            assert_eq!(atom.projection_axes, ProjectionAxis::AxisX as u8);
            assert_eq!(atom.spring_constant, 100.0);
            assert_eq!(atom.spring_damping, -1.0);
        }
        other => panic!("unexpected atom {other:?}"),
    }

    // Clean patches: max length (clamped), strength and projection axis.
    data.set_linear_limit(3.0);
    assert!(!data.is_dirty);
    match &data.compiled_atoms[2] {
        Atom::StiffSpring(atom) => assert_eq!(atom.max_length, 3.0),
        other => panic!("unexpected atom {other:?}"),
    }
    data.set_linear_limit(-2.0);
    assert_eq!(data.get_linear_limit(), 0.0);
    assert!(!data.is_dirty);
    match &data.compiled_atoms[2] {
        Atom::StiffSpring(atom) => assert_eq!(atom.max_length, 0.0),
        other => panic!("unexpected atom {other:?}"),
    }
    // The compiled stream is not re-evaluated until a full recompile.
    assert!(compiled_types(&data).contains(&AtomType::TypeStiffSpring));
    // C++ hkMath::max2 keeps the second operand when it is NaN.
    data.set_linear_limit(f32::NAN);
    assert!(data.get_linear_limit().is_nan());
    data.set_linear_limit(2.5);
    assert_eq!(data.get_linear_limit(), 2.5);

    data.set_linear_limit_strength(60.0, 6.0);
    assert!(!data.is_dirty);
    match &data.compiled_atoms[2] {
        Atom::StiffSpring(atom) => {
            assert_eq!(atom.spring_constant, 60.0);
            assert_eq!(atom.spring_damping, 6.0);
        }
        other => panic!("unexpected atom {other:?}"),
    }

    data.set_linear_distance_projection_axis(ProjectionAxis::AxisY, true);
    assert!(!data.is_dirty);
    assert_eq!(data.get_linear_distance_projection_axis(), 2);
    match &data.compiled_atoms[2] {
        Atom::StiffSpring(atom) => {
            assert_eq!(
                atom.projection_axes,
                ProjectionAxis::AxisX as u8 | ProjectionAxis::AxisY as u8
            );
        }
        other => panic!("unexpected atom {other:?}"),
    }
    data.set_linear_distance_projection_axis(ProjectionAxis::AxisY, true);
    assert!(!data.is_dirty);
    data.set_linear_distance_projection_axis(ProjectionAxis::AxisY, false);
    assert!(!data.is_dirty);
    assert_eq!(data.get_linear_distance_projection_axis(), 0);
    assert_eq!(
        data.update_dirty_atoms(),
        UpdateAtomsResult::RuntimeUnchanged
    );

    // Strength patch without a compiled stiff spring falls back to dirty.
    let mut data = SixDofConstraintData::default();
    compile_changed(&mut data);
    data.set_linear_limit_strength(10.0, 2.0);
    assert!(data.is_dirty);
    compile_changed(&mut data);
    assert_eq!(data.blueprints.stiff_spring.spring_constant, 10.0);
    assert_eq!(data.blueprints.stiff_spring.spring_damping, 2.0);
}

#[test]
fn is_valid_checks_rotation_and_angle_ranges() {
    let mut data = SixDofConstraintData::default();
    assert!(data.is_valid());
    assert_eq!(data.get_constraint_frame_a(), RotationMatrix3::IDENTITY);
    assert_eq!(data.get_constraint_frame_b(), RotationMatrix3::IDENTITY);

    data.blueprints.transforms.transform_a.rotation.col0.x = 2.0;
    assert!(!data.is_valid());
    data.blueprints.transforms.transform_a.rotation = RotationMatrix3::IDENTITY;

    data.blueprints.transforms.transform_b.rotation.col1.y = 0.0;
    assert!(!data.is_valid());
    data.blueprints.transforms.transform_b.rotation = RotationMatrix3::IDENTITY;

    data.blueprints.elliptical_limit.angle0 = -0.1;
    assert!(!data.is_valid());
    data.blueprints.elliptical_limit.angle0 = REAL_PI + 0.1;
    assert!(!data.is_valid());
    data.blueprints.elliptical_limit.angle0 = REAL_PI;
    assert!(data.is_valid());

    data.blueprints.elliptical_limit.angle1 = -0.01;
    assert!(!data.is_valid());
    data.blueprints.elliptical_limit.angle1 = REAL_PI + 0.01;
    assert!(!data.is_valid());
    data.blueprints.elliptical_limit.angle1 = 0.0;
    assert!(data.is_valid());
}

#[test]
fn clone_recompiles_dedups_and_is_independent() {
    let mut data = SixDofConstraintData::default();
    compile_changed(&mut data);
    let original_info = info_of(&data);

    let mut map = ClonedObjectMap::default();
    let clone = data.make_clone(CloneMode::ShallowCopyMotors, Some(&mut map));
    let clone_again = data.make_clone(CloneMode::ShallowCopyMotors, Some(&mut map));
    assert!(Arc::ptr_eq(&clone, &clone_again));
    let mut clone_info = ConstraintInfo::default();
    clone.get_constraint_info(&mut clone_info);
    assert_eq!(clone_info, original_info);

    // A compiled clone is already clean after make_clone's recompile.
    let mut standalone = data.make_clone(CloneMode::ShallowCopyMotors, None);
    assert_eq!(
        Arc::get_mut(&mut standalone).unwrap().update_dirty_atoms(),
        UpdateAtomsResult::RuntimeUnchanged
    );

    // Changing the source does not affect the clone's compiled data.
    data.set_axis_mode(AxisIdentifier::LinearX, AxisMode::Limited);
    compile_changed(&mut data);
    let new_info = info_of(&data);
    assert_ne!(new_info, original_info);
    assert_eq!(new_info.info.size_of_schemas, 32 + 3 * 48 + 64 + 0x100);
    assert_eq!(new_info.info.num_solver_results, 7);
    assert_eq!(new_info.info.num_solver_elem_temps, 6 + 1 + 4);
    assert_eq!(new_info.size_of_all_atoms, 144 + 32 + 3 * 32 + 48);
    assert_eq!(new_info.extra_schema_size, 0);
    let mut clone_info = ConstraintInfo::default();
    clone.get_constraint_info(&mut clone_info);
    assert_eq!(clone_info, original_info);

    // An uncompiled source produces a dirty, empty clone that recompiles on demand.
    let source = SixDofConstraintData::default();
    let mut uncompiled_clone = source.make_clone(CloneMode::ShallowCopyMotors, None);
    assert_eq!(
        Arc::get_mut(&mut uncompiled_clone)
            .unwrap()
            .update_dirty_atoms(),
        UpdateAtomsResult::RuntimeChanged
    );
    assert!(source.is_dirty);
    assert!(source.compiled_atoms.is_empty());

    // Compiling the source after the clone does not change the clone's dirtiness.
    let mut source = SixDofConstraintData::default();
    let mut clone = source.make_clone(CloneMode::ShallowCopyMotors, None);
    compile_changed(&mut source);
    assert_eq!(
        Arc::get_mut(&mut clone).unwrap().update_dirty_atoms(),
        UpdateAtomsResult::RuntimeChanged
    );
}

#[test]
fn clone_motor_deep_shallow_and_map_dedup() {
    let shared = make_motor();
    let mut data = SixDofConstraintData::default();
    data.set_linear_motor(0, Some(Arc::clone(&shared)));
    data.set_linear_motor(1, Some(Arc::clone(&shared)));
    data.set_angular_motor(MotorIndex::Twist, Some(Arc::clone(&shared)));
    compile_changed(&mut data);
    let source_info = info_of(&data);

    // Derived Clone is shallow for motors.
    let shallow_copy = data.clone();
    assert!(Arc::ptr_eq(
        shallow_copy.linear_motors[0].as_ref().unwrap(),
        &shared
    ));
    assert!(Arc::ptr_eq(
        shallow_copy.angular_motors[0].as_ref().unwrap(),
        &shared
    ));

    let mut map = ClonedObjectMap::default();
    let deep = data.make_clone(CloneMode::DeepCopyMotors, Some(&mut map));
    let registered = map
        .motor_clone(&shared)
        .expect("deep clone registers motor");
    assert!(!Arc::ptr_eq(&registered, &shared));
    assert_eq!(map.object_map_len(), 1);
    let deep_again = data.make_clone(CloneMode::DeepCopyMotors, Some(&mut map));
    assert!(Arc::ptr_eq(&deep, &deep_again));
    assert_eq!(map.object_map_len(), 1);
    let mut deep_info = ConstraintInfo::default();
    deep.get_constraint_info(&mut deep_info);
    assert_eq!(deep_info, source_info);

    let mut shallow_map = ClonedObjectMap::default();
    let shallow = data.make_clone(CloneMode::ShallowCopyMotors, Some(&mut shallow_map));
    assert!(shallow_map.motor_clone(&shared).is_none());
    assert_eq!(shallow_map.object_map_len(), 0);
    assert!(!Arc::ptr_eq(&shallow, &deep));
    let mut shallow_info = ConstraintInfo::default();
    shallow.get_constraint_info(&mut shallow_info);
    assert_eq!(shallow_info, source_info);
}

#[test]
fn angular_friction_patches_and_max_friction_torque() {
    let mut data = SixDofConstraintData::default();
    compile_changed(&mut data);
    data.set_axis_friction(AxisIdentifier::AngularX, 2.0);
    assert!(!data.is_dirty);
    assert_eq!(data.get_axis_friction(AxisIdentifier::AngularX), 2.0);
    match &data.compiled_atoms[2] {
        Atom::AngFriction(atom) => assert_eq!(atom.max_friction_torque, 2.0),
        other => panic!("unexpected atom {other:?}"),
    }
    assert_eq!(
        data.update_dirty_atoms(),
        UpdateAtomsResult::RuntimeUnchanged
    );

    data.set_max_friction_torque(3.0);
    assert!(!data.is_dirty);
    assert_eq!(data.get_max_friction_torque(), 3.0);
    assert_eq!(data.get_axis_friction(AxisIdentifier::AngularY), 3.0);
    assert_eq!(data.get_axis_friction(AxisIdentifier::AngularZ), 3.0);
    for atom in &data.compiled_atoms[2..5] {
        match atom {
            Atom::AngFriction(atom) => assert_eq!(atom.max_friction_torque, 3.0),
            other => panic!("unexpected atom {other:?}"),
        }
    }
    assert_eq!(
        data.update_dirty_atoms(),
        UpdateAtomsResult::RuntimeUnchanged
    );
}

#[test]
fn axis_motor_replacement_patches_on_clean_data() {
    let first = make_motor();
    let second = make_motor();
    let mut data = SixDofConstraintData::default();
    data.set_axis_motor(AxisIdentifier::LinearX, Some(Arc::clone(&first)));
    compile_changed(&mut data);
    assert_eq!(data.atom_to_compiled_atom_offset[ATOM_LINEAR_MOTOR0], 176);

    data.set_axis_motor(AxisIdentifier::LinearX, Some(Arc::clone(&second)));
    assert!(!data.is_dirty);
    assert!(Arc::ptr_eq(
        data.get_axis_motor(AxisIdentifier::LinearX).unwrap(),
        &second
    ));
    assert_eq!(
        data.update_dirty_atoms(),
        UpdateAtomsResult::RuntimeUnchanged
    );
    match &data.compiled_atoms[2] {
        Atom::LinMotor(atom) => assert_eq!(atom.is_enabled, 1),
        other => panic!("unexpected atom {other:?}"),
    }

    // Clearing via setAxisMotor disables the motor and patches the atom.
    data.set_axis_motor(AxisIdentifier::LinearX, None);
    assert!(!data.is_dirty);
    assert!(!data.is_linear_motor_enabled(0));
    match &data.compiled_atoms[2] {
        Atom::LinMotor(atom) => assert_eq!(atom.is_enabled, 0),
        other => panic!("unexpected atom {other:?}"),
    }
}
