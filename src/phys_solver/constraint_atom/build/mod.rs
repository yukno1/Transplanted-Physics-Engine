//! Atom → Jacobian-schema build (P3).
//!
//! Ports `original/.../Solver/ConstraintAtom/hknpBuildJacobianFromAtoms.hxx`
//! and `hknpBuildJacobiansFromAtoms.cpp`: walk a packed atom stream, and for
//! every atom append the schema it needs to a
//! [`SchemaStream`](crate::phys_solver::constraint_atom::schema::SchemaStream).
//!
//! Each slice lands one `build/*` file per schema category (plan §4.4):
//! `lin` (linear/bilateral, limits, friction), `stable` (in-place ball-socket
//! / stiff spring), `angular` (1D/3D angular, limits, friction), `limits`
//! (deformable linear/angular, elliptical and cone limits), `motors`
//! (linear, angular and ragdoll motors), `pulley` (stable pulley), `special`
//! (rack-and-pinion and cog wheels) and `point_to_path` (custom row sequence);
//! the dispatch walk already knows the atom order, so a new family only has to
//! fill in its own `build…` function.
//!
//! The per-family entry point is
//! [`ConstraintData::build_jacobian`](crate::phys_solver::constraint_atom::data::ConstraintData::build_jacobian);
//! until P5 wires the world switch nothing outside this module calls it.

use crate::base_math::{Mat3, Quat, Vec3};
use crate::phys_solver::constraint_atom::atom::{Quaternion, RotationMatrix3, Vector4};

pub(crate) mod angular;
pub(crate) mod dispatch;
pub(crate) mod limits;
pub(crate) mod lin;
pub(crate) mod motors;
pub(crate) mod point_to_path;
pub(crate) mod pulley;
pub(crate) mod single;
pub(crate) mod special;
pub(crate) mod stable;

pub use dispatch::{
    ATOM_COUNT_NO_DIRECT, BoundMotors, BuildInput, InstanceRuntime, build_jacobian_from_atoms,
};

/// Atom `Vector4` xyz as a `base_math` vector.
pub(crate) fn xyz(v: &Vector4) -> Vec3 {
    Vec3::new(v.x, v.y, v.z)
}

/// A `base_math` vector as an atom `Vector4` with the given `w` lane.
pub(crate) fn from_xyz(v: Vec3, w: f32) -> Vector4 {
    Vector4 {
        x: v.x,
        y: v.y,
        z: v.z,
        w,
    }
}

/// Four-lane vector difference (`hkVector4::setSub`).
pub(crate) fn sub(a: &Vector4, b: &Vector4) -> Vector4 {
    Vector4 {
        x: a.x - b.x,
        y: a.y - b.y,
        z: a.z - b.z,
        w: a.w - b.w,
    }
}

/// Four-lane negation (`hkVector4` unary minus).
pub(crate) fn neg(v: &Vector4) -> Vector4 {
    Vector4 {
        x: -v.x,
        y: -v.y,
        z: -v.z,
        w: -v.w,
    }
}

/// Three-lane dot product (the `w` lane is ignored).
pub(crate) fn dot3(a: &Vector4, b: &Vector4) -> f32 {
    a.x * b.x + a.y * b.y + a.z * b.z
}

/// Three-lane cross product (`w` = 0).
pub(crate) fn cross3(a: &Vector4, b: &Vector4) -> Vector4 {
    Vector4 {
        x: a.y * b.z - a.z * b.y,
        y: a.z * b.x - a.x * b.z,
        z: a.x * b.y - a.y * b.x,
        w: 0.0,
    }
}

/// The column-major `hkMatrix3` as a `base_math` matrix.
pub(crate) fn mat3_from_rotation(rotation: &RotationMatrix3) -> Mat3 {
    Mat3::from_cols(
        xyz(&rotation.col0),
        xyz(&rotation.col1),
        xyz(&rotation.col2),
    )
}

pub(crate) fn to_glam_quat(q: Quaternion) -> Quat {
    Quat::from_xyzw(q.x, q.y, q.z, q.w)
}

pub(crate) fn from_glam_quat(q: Quat) -> Quaternion {
    Quaternion {
        x: q.x,
        y: q.y,
        z: q.z,
        w: q.w,
    }
}

/// `hkVector4::mul(hkSimdReal)` — scale all four lanes.
pub(crate) fn scale4(v: Vector4, scale: f32) -> Vector4 {
    Vector4 {
        x: v.x * scale,
        y: v.y * scale,
        z: v.z * scale,
        w: v.w * scale,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base_math::{Mat3, Vec4};
    use crate::phys_solver::constraint_atom::atom::{
        AngAtom, AngFrictionAtom, AngLimitAtom, Atom, BodySpaceIndex, Quaternion, REAL_MAX,
        REAL_PI, RotationMatrix3, Transform, TwistLimitAtom, TwoDAngularAtom, Vector4,
    };
    use crate::phys_solver::constraint_atom::bridge::BridgeAtom;
    use crate::phys_solver::constraint_atom::data::angular_friction::AngularFrictionConstraintData;
    use crate::phys_solver::constraint_atom::data::ball_and_socket::BallAndSocketConstraintData;
    use crate::phys_solver::constraint_atom::data::clearance::LinearClearanceConstraintData;
    use crate::phys_solver::constraint_atom::data::cog_wheel::CogWheelConstraintData;
    use crate::phys_solver::constraint_atom::data::deformable_fixed::DeformableFixedConstraintData;
    use crate::phys_solver::constraint_atom::data::fixed::FixedConstraintData;
    use crate::phys_solver::constraint_atom::data::hinge::HingeConstraintData;
    use crate::phys_solver::constraint_atom::data::limited_hinge::LimitedHingeConstraintData;
    use crate::phys_solver::constraint_atom::data::parametric_curve::LinearParametricCurve;
    use crate::phys_solver::constraint_atom::data::point_to_path::PointToPathConstraintData;
    use crate::phys_solver::constraint_atom::data::point_to_plane::PointToPlaneConstraintData;
    use crate::phys_solver::constraint_atom::data::prismatic::PrismaticConstraintData;
    use crate::phys_solver::constraint_atom::data::pulley::PulleyConstraintData;
    use crate::phys_solver::constraint_atom::data::rack_and_pinion::RackAndPinionConstraintData;
    use crate::phys_solver::constraint_atom::data::ragdoll::RagdollConstraintData;
    use crate::phys_solver::constraint_atom::data::rotational::RotationalConstraintData;
    use crate::phys_solver::constraint_atom::data::six_dof::{
        AxisIdentifier, AxisMode, SixDofConstraintData,
    };
    use crate::phys_solver::constraint_atom::data::stiff_spring::StiffSpringConstraintData;
    use crate::phys_solver::constraint_atom::data::wheel::WheelConstraintData;
    use crate::phys_solver::constraint_atom::data::wheel_friction::WheelFrictionConstraintData;
    use crate::phys_solver::constraint_atom::data::wrapper::{
        BreakableConstraintData, MalleableConstraintData,
    };
    use crate::phys_solver::constraint_atom::data::{
        ConstraintData, ConstraintInfo, ConstraintType, SolverResults, UpdateAtomsResult,
    };
    use crate::phys_solver::constraint_atom::motor::{
        PositionConstraintMotor, VelocityConstraintMotor,
    };
    use crate::phys_solver::constraint_atom::schema::{
        Angular1DSchema, AngularFriction1DSchema, AngularLimits1DSchema, AngularMotor1DSchema,
        AngularMotor3DSchema, AngularUserTau1DSchema, BilateralUserTau1DSchema, GotoSchema,
        JacobianSchema, SchemaStream, SchemaType, ShiftSolverResultsPointerSchema,
        StableAngular3DSchema, StableBallSocketSchema, StableStiffSpringSchema, schema_size,
    };
    use crate::phys_solver::constraint_atom::solver::body::{AtomSolverBody, AtomSolverBodyType};
    use crate::phys_solver::constraint_atom::solver_info::AtomSolverSettings;
    use std::sync::Arc;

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

    /// A cell-backed runtime buffer sized to hold `results`, pre-seeded with them.
    fn runtime_from_results(results: &[SolverResults]) -> Vec<core::cell::Cell<u8>> {
        let size = core::mem::size_of_val(results);
        let cells = runtime_bytes(size);
        let runtime = InstanceRuntime::new(&cells);
        for (i, results) in results.iter().enumerate() {
            runtime.set_solver_results(i, *results);
        }
        cells
    }

    fn runtime_bytes(size: usize) -> Vec<core::cell::Cell<u8>> {
        (0..size).map(|_| core::cell::Cell::new(0)).collect()
    }

    /// The plan's per-slice contract: the schema type sequence, the stream
    /// length, and `stream ≤ ConstraintInfo` (the info is the conservative
    /// upper bound the SDK computes without knowing which path is taken).
    fn assert_stream(
        data: &dyn ConstraintData,
        input: &BuildInput,
        expected_types: &[SchemaType],
        expected_len: usize,
    ) {
        let mut info = ConstraintInfo::default();
        data.get_constraint_info(&mut info);

        let mut stream = SchemaStream::new();
        data.build_jacobian(input, &mut stream);

        assert_eq!(stream.len(), expected_len, "stream byte length");
        assert!(
            stream.len() <= info.info.size_of_schemas as usize,
            "stream {} exceeds the predicted {}",
            stream.len(),
            info.info.size_of_schemas
        );
        let mut offset = 0;
        for ty in expected_types {
            assert_eq!(stream.get::<GotoSchema>(offset).get_type(), *ty);
            offset += schema_size(*ty);
        }
        assert_eq!(
            offset,
            stream.len(),
            "expected types cover the whole stream"
        );
    }

    /// One row of the P3g 21-family matrix: schema type order, stream bytes,
    /// the `ConstraintInfo` prediction bound (including signed
    /// `extra_schema_size`) and the solver-result / temp counts.
    fn assert_family(
        covered: &mut Vec<ConstraintType>,
        data: &dyn ConstraintData,
        input: &BuildInput,
        expected_types: &[SchemaType],
        expected_len: usize,
        expected_results: i32,
        expected_temps: i32,
    ) {
        let mut info = ConstraintInfo::default();
        data.get_constraint_info(&mut info);

        let mut stream = SchemaStream::new();
        data.build_jacobian(input, &mut stream);

        assert_eq!(stream.len(), expected_len, "stream byte length");
        let mut offset = 0;
        for ty in expected_types {
            assert_eq!(stream.get::<GotoSchema>(offset).get_type(), *ty);
            offset += schema_size(*ty);
        }
        assert_eq!(
            offset,
            stream.len(),
            "expected types cover the whole stream"
        );

        let predicted = info.info.size_of_schemas + info.extra_schema_size;
        assert!(
            stream.len() <= predicted as usize,
            "stream {} exceeds the predicted {}",
            stream.len(),
            predicted
        );
        assert_eq!(info.info.num_solver_results, expected_results);
        assert_eq!(info.info.num_solver_elem_temps, expected_temps);
        covered.push(data.constraint_type());
    }

    #[test]
    fn point_to_plane_builds_one_user_tau_row() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let data = PointToPlaneConstraintData::default();
        let input = input(&s, &a, &b);
        assert_stream(&data, &input, &[SchemaType::BilateralUserTau1D], 64);
    }

    #[test]
    fn ball_and_socket_builds_one_stable_schema() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let data = BallAndSocketConstraintData::default();
        let input = input(&s, &a, &b);
        assert_stream(&data, &input, &[SchemaType::StableBallSocket], 128);
    }

    #[test]
    fn stiff_spring_builds_one_stable_schema() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let data = StiffSpringConstraintData::default();
        let input = input(&s, &a, &b);
        assert_stream(&data, &input, &[SchemaType::StableStiffSpring], 128);
    }

    #[test]
    fn bridge_atom_delegates_to_the_bound_constraint_data() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let data = StiffSpringConstraintData::default();
        let direct_input = input(&s, &a, &b);
        let mut direct = SchemaStream::new();
        data.build_jacobian(&direct_input, &mut direct);

        let bound = BuildInput {
            bridge: Some(&data),
            ..input(&s, &a, &b)
        };
        let mut bridged = SchemaStream::new();
        build_jacobian_from_atoms(&[Atom::Bridge(BridgeAtom::default())], &bound, &mut bridged);

        assert_eq!(direct.len(), 128);
        assert_eq!(
            bridged.get::<StableStiffSpringSchema>(0),
            direct.get::<StableStiffSpringSchema>(0)
        );
    }

    #[test]
    #[should_panic(expected = "bridge atom has no bound constraint data")]
    fn unbound_bridge_atom_panics() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let mut out = SchemaStream::new();
        build_jacobian_from_atoms(
            &[Atom::Bridge(BridgeAtom::default())],
            &input(&s, &a, &b),
            &mut out,
        );
    }

    #[test]
    fn deformable_fixed_builds_lin_then_ang() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let data = DeformableFixedConstraintData::default();
        assert_stream(
            &data,
            &input(&s, &a, &b),
            &[SchemaType::DeformableLin3D, SchemaType::DeformableAng3D],
            368,
        );
    }

    #[test]
    fn disabled_stiff_spring_skips_one_solver_result() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let mut data = StiffSpringConstraintData::default();
        data.atoms.spring.is_enabled = 0;

        let mut info = ConstraintInfo::default();
        data.get_constraint_info(&mut info);
        let mut stream = SchemaStream::new();
        data.build_jacobian(&input(&s, &a, &b), &mut stream);

        assert_eq!(stream.len(), 16);
        assert_eq!(
            stream.get::<ShiftSolverResultsPointerSchema>(0).get_type(),
            SchemaType::ShiftSolverResultsPointer
        );
        assert_eq!(
            stream
                .get::<ShiftSolverResultsPointerSchema>(0)
                .num_solver_results_to_skip,
            1
        );
        assert!(stream.len() <= info.info.size_of_schemas as usize);
    }

    #[test]
    fn ball_socket_error_and_damping_use_the_current_pivots() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        // Body B's COM sits at (0, 1, 0), so the arm picks up the offset.
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 1.0, 0.0]);
        let data = BallAndSocketConstraintData::default();
        let mut stream = SchemaStream::new();
        data.build_jacobian(&input(&s, &a, &b), &mut stream);

        let schema = stream.get::<StableBallSocketSchema>(0);
        // error = armB − armA + comB, with both arms zero => comB.
        assert_eq!(xyz(&schema.current_error), [0.0, 1.0, 0.0]);
        // The damping rides in the w lane, erp in data1.x.
        assert!((schema.current_error.w - 0.9).abs() < 1e-6);
        assert!((schema.data1.x - 60.0 * (0.8 * 1.0)).abs() < 1e-6);
        // No linear impulse limit => HK_REAL_MAX.
        assert_eq!(
            schema.max_linear_impulse,
            crate::phys_solver::constraint_atom::atom::REAL_MAX
        );
        // Zero arms fall back to HK_QUADREAL_1000 = (1, 0, 0) with length 0.
        assert_eq!(schema.arm_length_a(), 0.0);
        assert_eq!(schema.arm_vec_a.x, 1.0);
        assert_eq!(schema.arm_vec_a.y, 0.0);
        assert_eq!(schema.arm_vec_a.z, 0.0);
    }

    #[test]
    fn lin_row_uses_the_body_b_axis_and_pivot_a() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let mut data = PointToPlaneConstraintData::default();
        data.atoms.lin.axis_index = 1; // y
        data.atoms.transforms.transform_b.translation = Vector4 {
            x: 0.0,
            y: 2.0,
            z: 0.0,
            w: 0.0,
        };

        let mut stream = SchemaStream::new();
        data.build_jacobian(&input(&s, &a, &b), &mut stream);
        let schema = stream.get::<BilateralUserTau1DSchema>(0);

        // The constrained axis is body B's y column. The x lane carries the
        // `set_type` epsilon (the type byte shares that word).
        let axis = xyz(&schema.jac.linear);
        assert!(axis[0].abs() < 1e-6 && (axis[1] - 1.0).abs() < 1e-6 && axis[2].abs() < 1e-6);
        // rhs = (pivotB − pivotA)·axis · invSubstep = 2 · 60.
        assert!((schema.jac.rhs() - 120.0).abs() < 1e-3);
        assert!((schema.tau - 0.8).abs() < 1e-6);
        assert!((schema.damping - 0.9).abs() < 1e-6);
    }

    #[test]
    fn hinge_builds_two_angular_rows_and_a_stable_ball_socket() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let data = HingeConstraintData::default();
        assert_stream(
            &data,
            &input(&s, &a, &b),
            &[
                SchemaType::AngularUserTau1D,
                SchemaType::AngularUserTau1D,
                SchemaType::StableBallSocket,
            ],
            224,
        );
    }

    #[test]
    fn hinge_hard_factors_build_angular_1d_rows() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let mut data = HingeConstraintData::default();
        data.atoms.two_d_ang.tau_factor = -1.0;
        let inp = input(&s, &a, &b);
        assert_stream(
            &data,
            &inp,
            &[
                SchemaType::Angular1D,
                SchemaType::Angular1D,
                SchemaType::StableBallSocket,
            ],
            192,
        );

        let mut stream = SchemaStream::new();
        data.build_jacobian(&inp, &mut stream);
        assert_eq!(stream.get::<Angular1DSchema>(0).jac.angular[1].w, 0.0);
    }

    #[test]
    fn fixed_builds_stable_socket_and_stable_angular_3d() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let data = FixedConstraintData::default();
        let inp = input(&s, &a, &b);
        assert_stream(
            &data,
            &inp,
            &[SchemaType::StableBallSocket, SchemaType::Angular3D],
            224,
        );

        let mut stream = SchemaStream::new();
        data.build_jacobian(&inp, &mut stream);
        let ang = stream.get::<StableAngular3DSchema>(128);
        assert_eq!(ang.get_type(), SchemaType::Angular3D);
        assert!((ang.data.y - 60.0 * 0.8).abs() < 1e-4);
        assert!((ang.data.w - 0.9).abs() < 1e-6);
        assert!(ang.data.z > 0.0 && ang.data.z <= REAL_MAX);
        assert_eq!(ang.pivot_a, Quaternion::IDENTITY);
        assert_eq!(ang.pivot_b, Quaternion::IDENTITY);
        assert_eq!(xyz(&ang.initial_ang_error), [0.0, 0.0, 0.0]);
        assert!((ang.initial_ang_error.w - 1.0).abs() < 1e-6);
    }

    #[test]
    fn rotational_builds_three_angular_rows() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let data = RotationalConstraintData::default();
        let inp = input(&s, &a, &b);
        assert_stream(
            &data,
            &inp,
            &[
                SchemaType::AngularUserTau1D,
                SchemaType::AngularUserTau1D,
                SchemaType::AngularUserTau1D,
            ],
            144,
        );

        let mut stream = SchemaStream::new();
        data.build_jacobian(&inp, &mut stream);
        // SDK quirk: the multi-axis branch uses the atom factors directly.
        let row = stream.get::<AngularUserTau1DSchema>(0);
        assert_eq!(row.tau, 1.0);
        assert_eq!(row.damping, 1.0);
    }

    #[test]
    fn angular_friction_zero_torque_skips_all_axes() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let data = AngularFrictionConstraintData::default();
        let inp = input(&s, &a, &b);
        assert_stream(&data, &inp, &[SchemaType::ShiftSolverResultsPointer], 16);

        let mut stream = SchemaStream::new();
        data.build_jacobian(&inp, &mut stream);
        let skip = stream.get::<ShiftSolverResultsPointerSchema>(0);
        assert_eq!(skip.num_solver_results_to_skip, 6);
    }

    #[test]
    fn angular_friction_builds_rows_from_runtime() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let mut data = AngularFrictionConstraintData::default();
        data.set_max_friction_torque(5.0);

        let mut results = [SolverResults::default(); 6];
        results[0].internal_solver_data = 1.0;
        results[2].internal_solver_data = 2.0;
        results[4].internal_solver_data = 3.0;
        let cells = runtime_from_results(&results);
        let inp = BuildInput {
            settings: &s,
            body_a: &a,
            body_b: &b,
            base_a_diff_com_a: Transform::IDENTITY,
            base_b_diff_com_a: Transform::IDENTITY,
            runtime: Some(InstanceRuntime::new(&cells)),
            motors: BoundMotors::default(),
            com_a_in_world: Vector4::ZERO,
            bridge: None,
        };
        assert_stream(
            &data,
            &inp,
            &[
                SchemaType::AngularFriction1D,
                SchemaType::AngularFriction1D,
                SchemaType::AngularFriction1D,
            ],
            144,
        );

        let mut stream = SchemaStream::new();
        data.build_jacobian(&inp, &mut stream);
        for (i, internal) in [1.0_f32, 2.0, 3.0].into_iter().enumerate() {
            let sc = stream.get::<AngularFriction1DSchema>(i * 48);
            assert_eq!(sc.friction_index, i as u32);
            assert_eq!(sc.jac.angular[1].w, internal);
            assert!((sc.max_impulse - 5.0 / 240.0).abs() < 1e-4);
        }
    }

    #[test]
    fn ang_limit_builds_one_limits_schema_or_skips_one() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let inp = input(&s, &a, &b);

        let atom = AngLimitAtom {
            min_angle: -0.5,
            max_angle: 0.5,
            ..AngLimitAtom::default()
        };
        let mut stream = SchemaStream::new();
        build_jacobian_from_atoms(&[Atom::AngLimit(atom)], &inp, &mut stream);
        assert_eq!(stream.len(), 48);
        let sc = stream.get::<AngularLimits1DSchema>(0);
        assert_eq!(sc.get_type(), SchemaType::AngularLimits1D);
        assert!((sc.min_rhs - 30.0).abs() < 1e-4);
        assert!((sc.max_rhs + 30.0).abs() < 1e-4);
        assert_eq!(sc.jac.angular[1].w, 0.0);

        let disabled = AngLimitAtom {
            is_enabled: 0,
            ..AngLimitAtom::default()
        };
        let mut stream = SchemaStream::new();
        build_jacobian_from_atoms(&[Atom::AngLimit(disabled)], &inp, &mut stream);
        assert_eq!(stream.len(), 16);
        assert_eq!(
            stream
                .get::<ShiftSolverResultsPointerSchema>(0)
                .num_solver_results_to_skip,
            1
        );
    }

    #[test]
    fn twist_limit_builds_one_limits_schema_or_skips_one() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let inp = input(&s, &a, &b);

        let mut stream = SchemaStream::new();
        build_jacobian_from_atoms(
            &[Atom::TwistLimit(TwistLimitAtom::default())],
            &inp,
            &mut stream,
        );
        assert_eq!(stream.len(), 48);
        assert_eq!(
            stream.get::<AngularLimits1DSchema>(0).get_type(),
            SchemaType::AngularLimits1D
        );

        let disabled = TwistLimitAtom {
            is_enabled: 0,
            ..TwistLimitAtom::default()
        };
        let mut stream = SchemaStream::new();
        build_jacobian_from_atoms(&[Atom::TwistLimit(disabled)], &inp, &mut stream);
        assert_eq!(stream.len(), 16);
        assert_eq!(
            stream
                .get::<ShiftSolverResultsPointerSchema>(0)
                .num_solver_results_to_skip,
            1
        );
    }

    fn xyz(v: &Vector4) -> [f32; 3] {
        [v.x, v.y, v.z]
    }

    fn assert_xyz_close(v: &Vector4, want: [f32; 3]) {
        let got = xyz(v);
        for i in 0..3 {
            assert!(
                (got[i] - want[i]).abs() < 1e-5,
                "lane {i}: got {got:?}, want {want:?}"
            );
        }
    }

    fn z_rotation_90() -> RotationMatrix3 {
        RotationMatrix3 {
            col0: Vector4 {
                x: 0.0,
                y: 1.0,
                z: 0.0,
                w: 0.0,
            },
            col1: Vector4 {
                x: -1.0,
                y: 0.0,
                z: 0.0,
                w: 0.0,
            },
            col2: Vector4 {
                x: 0.0,
                y: 0.0,
                z: 1.0,
                w: 0.0,
            },
        }
    }

    #[test]
    fn fixed_rotated_input_builds_the_sdk_pivots_and_initial_error() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let inp = BuildInput {
            settings: &s,
            body_a: &a,
            body_b: &b,
            base_a_diff_com_a: Transform {
                rotation: z_rotation_90(),
                translation: Vector4::ZERO,
            },
            base_b_diff_com_a: Transform::IDENTITY,
            runtime: None,
            motors: BoundMotors::default(),
            com_a_in_world: Vector4::ZERO,
            bridge: None,
        };
        let mut stream = SchemaStream::new();
        FixedConstraintData::default().build_jacobian(&inp, &mut stream);
        let ang = stream.get::<StableAngular3DSchema>(128);
        let half_sqrt2 = core::f32::consts::FRAC_1_SQRT_2;
        assert!(ang.pivot_a.x.abs() < 1e-6);
        assert!(ang.pivot_a.y.abs() < 1e-6);
        assert!((ang.pivot_a.z - half_sqrt2).abs() < 1e-6);
        assert!((ang.pivot_a.w - half_sqrt2).abs() < 1e-6);
        assert!(ang.initial_ang_error.x.abs() < 1e-6);
        assert!(ang.initial_ang_error.y.abs() < 1e-6);
        assert!((ang.initial_ang_error.z + half_sqrt2).abs() < 1e-6);
        assert!((ang.initial_ang_error.w - half_sqrt2).abs() < 1e-6);
    }

    #[test]
    fn ang_limit_uses_the_runtime_screw_angle() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let results = [SolverResults {
            impulse_applied: 0.0,
            internal_solver_data: REAL_PI + 0.1,
        }];
        let cells = runtime_from_results(&results);
        let inp = BuildInput {
            settings: &s,
            body_a: &a,
            body_b: &b,
            base_a_diff_com_a: Transform::IDENTITY,
            base_b_diff_com_a: Transform::IDENTITY,
            runtime: Some(InstanceRuntime::new(&cells)),
            motors: BoundMotors::default(),
            com_a_in_world: Vector4::ZERO,
            bridge: None,
        };
        let atom = AngLimitAtom {
            min_angle: -0.5,
            max_angle: 0.5,
            ..AngLimitAtom::default()
        };
        let mut stream = SchemaStream::new();
        build_jacobian_from_atoms(&[Atom::AngLimit(atom)], &inp, &mut stream);
        let sc = stream.get::<AngularLimits1DSchema>(0);
        // lastAngle = -internal = -(pi + 0.1), unwrap lands on -2pi.
        let expected_rhs = (-2.0 * REAL_PI) * (-60.0);
        assert!((sc.jac.angular[1].w - expected_rhs).abs() < 1e-3);
    }

    #[test]
    fn ang_single_axis_builds_one_row_along_the_cross_product() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let inp = input(&s, &a, &b);
        let atom = AngAtom {
            constrained_axes: [0, 1, 2],
            num_constrained_axes: 1,
            ..AngAtom::default()
        };
        let mut stream = SchemaStream::new();
        build_jacobian_from_atoms(&[Atom::Ang(atom)], &inp, &mut stream);
        assert_eq!(stream.len(), 48);
        let sc = stream.get::<AngularUserTau1DSchema>(0);
        assert_xyz_close(&sc.jac.angular[0], [1.0, 0.0, 0.0]);
        assert_xyz_close(&sc.jac.angular[1], [-1.0, 0.0, 0.0]);
    }

    #[test]
    fn two_d_ang_body_a_swaps_the_base_rotations() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let inp = BuildInput {
            settings: &s,
            body_a: &a,
            body_b: &b,
            base_a_diff_com_a: Transform {
                rotation: z_rotation_90(),
                translation: Vector4::ZERO,
            },
            base_b_diff_com_a: Transform::IDENTITY,
            runtime: None,
            motors: BoundMotors::default(),
            com_a_in_world: Vector4::ZERO,
            bridge: None,
        };
        let atom = TwoDAngularAtom {
            free_rotation_axis: 0,
            body_space_index: BodySpaceIndex::BodyA,
            ..TwoDAngularAtom::default()
        };
        let mut stream = SchemaStream::new();
        build_jacobian_from_atoms(&[Atom::TwoDAngular(atom)], &inp, &mut stream);
        assert_eq!(stream.len(), 96);
        let first = stream.get::<AngularUserTau1DSchema>(0);
        assert_xyz_close(&first.jac.angular[0], [0.0, 0.0, 1.0]);
        assert_xyz_close(&first.jac.angular[1], [0.0, 0.0, -1.0]);
        assert_eq!(first.jac.angular[1].w, 1.0);
        let second = stream.get::<AngularUserTau1DSchema>(48);
        assert_xyz_close(&second.jac.angular[0], [1.0, 0.0, 0.0]);
        assert_eq!(second.jac.angular[1].w, 0.0);
    }

    #[test]
    fn runtime_cursor_advances_across_atoms() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let mut results = [SolverResults::default(); 5];
        results[0].internal_solver_data = 99.0;
        results[1].internal_solver_data = 1.0;
        results[3].internal_solver_data = 2.0;
        let cells = runtime_from_results(&results);
        let inp = BuildInput {
            settings: &s,
            body_a: &a,
            body_b: &b,
            base_a_diff_com_a: Transform::IDENTITY,
            base_b_diff_com_a: Transform::IDENTITY,
            runtime: Some(InstanceRuntime::new(&cells)),
            motors: BoundMotors::default(),
            com_a_in_world: Vector4::ZERO,
            bridge: None,
        };
        let atoms = [
            Atom::AngLimit(AngLimitAtom {
                is_enabled: 0,
                ..AngLimitAtom::default()
            }),
            Atom::AngFriction(AngFrictionAtom {
                max_friction_torque: 5.0,
                num_friction_axes: 2,
                ..AngFrictionAtom::default()
            }),
        ];
        let mut stream = SchemaStream::new();
        build_jacobian_from_atoms(&atoms, &inp, &mut stream);
        assert_eq!(stream.len(), 16 + 2 * 48);
        assert_eq!(
            stream.get::<AngularFriction1DSchema>(16).jac.angular[1].w,
            1.0
        );
        assert_eq!(
            stream.get::<AngularFriction1DSchema>(64).jac.angular[1].w,
            2.0
        );
    }

    #[test]
    fn fixed_with_shifted_body_com_uses_com_for_the_base_translation() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 1.0, 0.0]);
        let data = FixedConstraintData::default();
        let mut stream = SchemaStream::new();
        data.build_jacobian(&input(&s, &a, &b), &mut stream);

        let socket = stream.get::<StableBallSocketSchema>(0);
        assert_eq!(socket.arm_length_a(), 0.0);
        assert_eq!(socket.arm_length_b(), 0.0);
        assert_xyz_close(&socket.current_error, [0.0, 1.0, 0.0]);
    }

    #[test]
    fn twist_limit_computes_angles_and_wraps_out_of_range() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);

        // Body B is rotated +90° about X. The twist angle comes out as -pi/2,
        // so rhs = angle * -invDt = +30*pi.
        let inp = BuildInput {
            settings: &s,
            body_a: &a,
            body_b: &b,
            base_a_diff_com_a: Transform::IDENTITY,
            base_b_diff_com_a: Transform {
                rotation: RotationMatrix3 {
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
                },
                translation: Vector4::ZERO,
            },
            runtime: None,
            motors: BoundMotors::default(),
            com_a_in_world: Vector4::ZERO,
            bridge: None,
        };
        let mut stream = SchemaStream::new();
        build_jacobian_from_atoms(
            &[Atom::TwistLimit(TwistLimitAtom::default())],
            &inp,
            &mut stream,
        );
        let sc = stream.get::<AngularLimits1DSchema>(0);
        assert!((sc.jac.angular[1].w - 30.0 * REAL_PI).abs() < 1e-3);
        assert_xyz_close(&sc.jac.angular[0], [1.0, 0.0, 0.0]);
        assert_xyz_close(&sc.jac.angular[1], [-1.0, 0.0, 0.0]);

        // Identity bases give angle 0; with limits [3, 4] the center is 3.5, so
        // normalize wraps the angle up by 2*pi (rhs = 2*pi * -60 = -120*pi).
        let inp = input(&s, &a, &b);
        let atom = TwistLimitAtom {
            min_angle: 3.0,
            max_angle: 4.0,
            ..TwistLimitAtom::default()
        };
        let mut stream = SchemaStream::new();
        build_jacobian_from_atoms(&[Atom::TwistLimit(atom)], &inp, &mut stream);
        let sc = stream.get::<AngularLimits1DSchema>(0);
        assert!((sc.jac.angular[1].w + 120.0 * REAL_PI).abs() < 1e-3);
    }

    #[test]
    fn limited_hinge_builds_the_default_stream() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let data = LimitedHingeConstraintData::default();
        assert_stream(
            &data,
            &input(&s, &a, &b),
            &[
                SchemaType::ShiftSolverResultsPointer,
                SchemaType::ShiftSolverResultsPointer,
                SchemaType::AngularLimits1D,
                SchemaType::AngularUserTau1D,
                SchemaType::AngularUserTau1D,
                SchemaType::StableBallSocket,
            ],
            304,
        );
    }

    #[test]
    fn limited_hinge_with_motor_builds_the_angular_motor_schema() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let mut data = LimitedHingeConstraintData::default();
        data.set_motor(Some(
            std::sync::Arc::new(PositionConstraintMotor::default()),
        ));
        data.set_motor_enabled(None, true);

        let cells = runtime_bytes(core::mem::size_of::<
            crate::phys_solver::constraint_atom::data::limited_hinge::Runtime,
        >());
        let inp = BuildInput {
            runtime: Some(InstanceRuntime::new(&cells)),
            ..input(&s, &a, &b)
        };
        assert_stream(
            &data,
            &inp,
            &[
                SchemaType::AngularMotor1D,
                SchemaType::ShiftSolverResultsPointer,
                SchemaType::AngularLimits1D,
                SchemaType::AngularUserTau1D,
                SchemaType::AngularUserTau1D,
                SchemaType::StableBallSocket,
            ],
            352,
        );
        let mut stream = SchemaStream::new();
        data.build_jacobian(&inp, &mut stream);
        assert_eq!(
            stream.get::<AngularMotor1DSchema>(0).get_type(),
            SchemaType::AngularMotor1D
        );
        // The motor's `initialized` byte sits right after the 10 results.
        assert_eq!(cells[80].get(), 1);
    }

    #[test]
    fn prismatic_builds_the_default_stream() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let data = PrismaticConstraintData::default();
        assert_stream(
            &data,
            &input(&s, &a, &b),
            &[
                SchemaType::ShiftSolverResultsPointer,
                SchemaType::ShiftSolverResultsPointer,
                SchemaType::AngularUserTau1D,
                SchemaType::AngularUserTau1D,
                SchemaType::AngularUserTau1D,
                SchemaType::BilateralUserTau1D,
                SchemaType::BilateralUserTau1D,
                SchemaType::LinearLimits1D,
            ],
            368,
        );
    }

    #[test]
    fn prismatic_with_motor_builds_the_linear_motor_schema() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let mut data = PrismaticConstraintData::default();
        data.set_motor(Some(
            std::sync::Arc::new(VelocityConstraintMotor::default()),
        ));
        data.set_motor_enabled(None, true);
        let cells = runtime_bytes(core::mem::size_of::<
            crate::phys_solver::constraint_atom::data::prismatic::Runtime,
        >());
        let inp = BuildInput {
            runtime: Some(InstanceRuntime::new(&cells)),
            ..input(&s, &a, &b)
        };
        assert_stream(
            &data,
            &inp,
            &[
                SchemaType::LinearMotor1D,
                SchemaType::ShiftSolverResultsPointer,
                SchemaType::AngularUserTau1D,
                SchemaType::AngularUserTau1D,
                SchemaType::AngularUserTau1D,
                SchemaType::BilateralUserTau1D,
                SchemaType::BilateralUserTau1D,
                SchemaType::LinearLimits1D,
            ],
            432,
        );
        let mut stream = SchemaStream::new();
        data.build_jacobian(&inp, &mut stream);
        let sc = stream.get::<crate::phys_solver::constraint_atom::schema::LinearMotor1DSchema>(0);
        assert_eq!(sc.motor_solver_info.velocity, 1.0);
    }

    #[test]
    fn ragdoll_builds_the_default_stream() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let data = RagdollConstraintData::default();
        assert_stream(
            &data,
            &input(&s, &a, &b),
            &[
                SchemaType::ShiftSolverResultsPointer,
                SchemaType::ShiftSolverResultsPointer,
                SchemaType::AngularLimits1D,
                SchemaType::ConeLimit,
                SchemaType::ConeLimit,
                SchemaType::StableBallSocket,
            ],
            368,
        );
    }

    #[test]
    fn ragdoll_slerp_motor_builds_the_3d_angular_motor() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let mut data = RagdollConstraintData::default();
        data.set_angular_slerp_motor(Some(
            std::sync::Arc::new(PositionConstraintMotor::default()),
        ));
        data.set_angular_motors_slerp_mode(true);
        data.set_motors_enabled(None, true);
        let cells = runtime_bytes(core::mem::size_of::<
            crate::phys_solver::constraint_atom::data::ragdoll::Runtime,
        >());
        let inp = BuildInput {
            runtime: Some(InstanceRuntime::new(&cells)),
            ..input(&s, &a, &b)
        };
        assert_stream(
            &data,
            &inp,
            &[
                SchemaType::AngularMotor3D,
                SchemaType::ShiftSolverResultsPointer,
                SchemaType::AngularLimits1D,
                SchemaType::ConeLimit,
                SchemaType::ConeLimit,
                SchemaType::StableBallSocket,
            ],
            480,
        );
        let mut stream = SchemaStream::new();
        data.build_jacobian(&inp, &mut stream);
        assert_eq!(
            stream.get::<AngularMotor3DSchema>(0).get_type(),
            SchemaType::AngularMotor3D
        );
        // The SLERP motor initializes slot 0 right after the 18 results.
        assert_eq!(cells[144].get(), 1);
    }

    #[test]
    fn family_matrix_covers_all_21_constraint_types() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let inp = input(&s, &a, &b);
        let mut covered = Vec::new();

        assert_family(
            &mut covered,
            &BallAndSocketConstraintData::default(),
            &inp,
            &[SchemaType::StableBallSocket],
            128,
            3,
            3,
        );
        assert_family(
            &mut covered,
            &HingeConstraintData::default(),
            &inp,
            &[
                SchemaType::AngularUserTau1D,
                SchemaType::AngularUserTau1D,
                SchemaType::StableBallSocket,
            ],
            224,
            5,
            5,
        );
        assert_family(
            &mut covered,
            &LimitedHingeConstraintData::default(),
            &inp,
            &[
                SchemaType::ShiftSolverResultsPointer,
                SchemaType::ShiftSolverResultsPointer,
                SchemaType::AngularLimits1D,
                SchemaType::AngularUserTau1D,
                SchemaType::AngularUserTau1D,
                SchemaType::StableBallSocket,
            ],
            304,
            10,
            10,
        );

        // 6DOF: compiled all-fixed stream; its ConstraintInfo reserves 0x100
        // extra schema bytes and 4 extra temps (plan §8.3 P3g).
        let mut six = SixDofConstraintData::default();
        for axis in [
            AxisIdentifier::LinearX,
            AxisIdentifier::LinearY,
            AxisIdentifier::LinearZ,
            AxisIdentifier::AngularX,
            AxisIdentifier::AngularY,
            AxisIdentifier::AngularZ,
        ] {
            six.set_axis_mode(axis, AxisMode::Fixed);
        }
        assert_eq!(six.update_dirty_atoms(), UpdateAtomsResult::RuntimeChanged);
        let mut six_info = ConstraintInfo::default();
        six.get_constraint_info(&mut six_info);
        assert_eq!(six_info.info.size_of_schemas, 32 + 96 + 144 + 0x100);
        assert_eq!(six_info.info.num_solver_elem_temps, 3 + 3 + 4);
        assert_family(
            &mut covered,
            &six,
            &inp,
            &[SchemaType::Angular3D, SchemaType::StableBallSocket],
            224,
            6,
            10,
        );

        assert_family(
            &mut covered,
            &RagdollConstraintData::default(),
            &inp,
            &[
                SchemaType::ShiftSolverResultsPointer,
                SchemaType::ShiftSolverResultsPointer,
                SchemaType::AngularLimits1D,
                SchemaType::ConeLimit,
                SchemaType::ConeLimit,
                SchemaType::StableBallSocket,
            ],
            368,
            18,
            18,
        );
        assert_family(
            &mut covered,
            &FixedConstraintData::default(),
            &inp,
            &[SchemaType::StableBallSocket, SchemaType::Angular3D],
            224,
            6,
            6,
        );
        assert_family(
            &mut covered,
            &StiffSpringConstraintData::default(),
            &inp,
            &[SchemaType::StableStiffSpring],
            128,
            1,
            1,
        );
        assert_family(
            &mut covered,
            &PrismaticConstraintData::default(),
            &inp,
            &[
                SchemaType::ShiftSolverResultsPointer,
                SchemaType::ShiftSolverResultsPointer,
                SchemaType::AngularUserTau1D,
                SchemaType::AngularUserTau1D,
                SchemaType::AngularUserTau1D,
                SchemaType::BilateralUserTau1D,
                SchemaType::BilateralUserTau1D,
                SchemaType::LinearLimits1D,
            ],
            368,
            10,
            10,
        );
        assert_family(
            &mut covered,
            &PulleyConstraintData::default(),
            &inp,
            &[SchemaType::StablePulley],
            128,
            1,
            1,
        );
        assert_family(
            &mut covered,
            &RackAndPinionConstraintData::default(),
            &inp,
            &[SchemaType::BilateralUserTau1D],
            64,
            1,
            1,
        );
        assert_family(
            &mut covered,
            &RotationalConstraintData::default(),
            &inp,
            &[
                SchemaType::AngularUserTau1D,
                SchemaType::AngularUserTau1D,
                SchemaType::AngularUserTau1D,
            ],
            144,
            3,
            3,
        );

        let mut curve = LinearParametricCurve::default();
        curve.add_point(Vec4::new(0.0, 0.0, 0.0, 0.0));
        curve.add_point(Vec4::new(10.0, 0.0, 0.0, 0.0));
        let point_to_path = PointToPathConstraintData {
            path: Some(Arc::new(curve)),
            ..PointToPathConstraintData::default()
        };
        assert_family(
            &mut covered,
            &point_to_path,
            &inp,
            &[
                SchemaType::Bilateral1D,
                SchemaType::Bilateral1D,
                SchemaType::LinearLimits1D,
            ],
            160,
            8,
            8,
        );
        assert_family(
            &mut covered,
            &PointToPlaneConstraintData::default(),
            &inp,
            &[SchemaType::BilateralUserTau1D],
            64,
            1,
            1,
        );
        assert_family(
            &mut covered,
            &AngularFrictionConstraintData::default(),
            &inp,
            &[SchemaType::ShiftSolverResultsPointer],
            16,
            6,
            6,
        );
        assert_family(
            &mut covered,
            &CogWheelConstraintData::default(),
            &inp,
            &[SchemaType::BilateralUserTau1D],
            64,
            1,
            1,
        );
        assert_family(
            &mut covered,
            &WheelConstraintData::default(),
            &inp,
            &[
                SchemaType::LinearLimits1D,
                SchemaType::BilateralUserTau1D,
                SchemaType::BilateralUserTau1D,
                SchemaType::BilateralUserTau1D,
                SchemaType::AngularUserTau1D,
                SchemaType::AngularUserTau1D,
            ],
            352,
            6,
            6,
        );
        assert_family(
            &mut covered,
            &LinearClearanceConstraintData::default(),
            &inp,
            &[
                SchemaType::ShiftSolverResultsPointer,
                SchemaType::ShiftSolverResultsPointer,
                SchemaType::ShiftSolverResultsPointer,
                SchemaType::ShiftSolverResultsPointer,
                SchemaType::AngularUserTau1D,
                SchemaType::AngularUserTau1D,
                SchemaType::AngularUserTau1D,
                SchemaType::LinearLimits1D,
                SchemaType::LinearLimits1D,
                SchemaType::LinearLimits1D,
            ],
            400,
            14,
            14,
        );
        assert_family(
            &mut covered,
            &DeformableFixedConstraintData::default(),
            &inp,
            &[SchemaType::DeformableLin3D, SchemaType::DeformableAng3D],
            368,
            6,
            6,
        );

        let inner: Arc<dyn ConstraintData> = Arc::new(StiffSpringConstraintData::default());
        assert_family(
            &mut covered,
            &BreakableConstraintData::new(Some(Arc::clone(&inner))),
            &inp,
            &[SchemaType::StableStiffSpring],
            128,
            1,
            1,
        );
        assert_family(
            &mut covered,
            &MalleableConstraintData::new(Some(inner), false),
            &inp,
            &[SchemaType::StableStiffSpring],
            128,
            1,
            1,
        );

        // WheelFriction has no build path in the SDK (plan §4.6), so the
        // matrix marks it Blocked instead of counting it as a built family.
        let mut types: Vec<u8> = covered.iter().map(|ty| *ty as u8).collect();
        types.sort_unstable();
        let expected: Vec<u8> = (0u8..=20)
            .filter(|&value| value != ConstraintType::WheelFriction as u8)
            .collect();
        assert_eq!(types, expected);
    }

    #[test]
    fn clearance_motor_enabled_builds_the_linear_motor_row() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let mut data = LinearClearanceConstraintData::default();
        data.set_motor(Some(Arc::new(PositionConstraintMotor::default())));
        data.set_motor_enabled(None, true);
        let cells = runtime_bytes(core::mem::size_of::<
            crate::phys_solver::constraint_atom::data::clearance::Runtime,
        >());
        let inp = BuildInput {
            runtime: Some(InstanceRuntime::new(&cells)),
            ..input(&s, &a, &b)
        };
        assert_stream(
            &data,
            &inp,
            &[
                SchemaType::LinearMotor1D,
                SchemaType::ShiftSolverResultsPointer,
                SchemaType::ShiftSolverResultsPointer,
                SchemaType::ShiftSolverResultsPointer,
                SchemaType::AngularUserTau1D,
                SchemaType::AngularUserTau1D,
                SchemaType::AngularUserTau1D,
                SchemaType::LinearLimits1D,
                SchemaType::LinearLimits1D,
                SchemaType::LinearLimits1D,
            ],
            464,
        );
        // The motor's initialized byte sits at Runtime::initialized (112).
        assert_eq!(cells[112].get(), 1);
    }

    #[test]
    fn six_dof_motors_bind_to_the_compiled_motor_atoms() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let mut six = SixDofConstraintData::default();
        six.set_axis_motor(
            AxisIdentifier::LinearX,
            Some(Arc::new(PositionConstraintMotor::default())),
        );
        six.set_axis_motor(
            AxisIdentifier::AngularX,
            Some(Arc::new(PositionConstraintMotor::default())),
        );
        assert_eq!(six.update_dirty_atoms(), UpdateAtomsResult::RuntimeChanged);
        let cells = runtime_bytes(core::mem::size_of::<
            crate::phys_solver::constraint_atom::data::six_dof::Runtime,
        >());
        let inp = BuildInput {
            runtime: Some(InstanceRuntime::new(&cells)),
            ..input(&s, &a, &b)
        };
        assert_stream(
            &six,
            &inp,
            &[
                SchemaType::LinearMotor1D,
                SchemaType::AngularMotor1D,
                SchemaType::ShiftSolverResultsPointer,
                SchemaType::ShiftSolverResultsPointer,
            ],
            176,
        );
        // Runtime::ragdoll_motors_initialized[0] = 152,
        // Runtime::linear_motors_initialized[0] = 155.
        assert_eq!(cells[152].get(), 1);
        assert_eq!(cells[155].get(), 1);
    }

    #[test]
    #[should_panic(expected = "has no Jacobian build path")]
    fn wheel_friction_has_no_build_path() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let mut stream = SchemaStream::new();
        WheelFrictionConstraintData::default().build_jacobian(&input(&s, &a, &b), &mut stream);
    }
}
