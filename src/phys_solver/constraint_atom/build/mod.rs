//! Atom → Jacobian-schema build (P3).
//!
//! Ports `original/.../Solver/ConstraintAtom/hknpBuildJacobianFromAtoms.hxx`
//! and `hknpBuildJacobiansFromAtoms.cpp`: walk a packed atom stream, and for
//! every atom append the schema it needs to a
//! [`SchemaStream`](crate::phys_solver::constraint_atom::schema::SchemaStream).
//!
//! Each slice lands one `build/*` file per schema category (plan §4.4):
//! `lin` (linear/bilateral), `stable` (in-place ball-socket / stiff spring).
//! P3c–P3f add the angular, limit, motor and pulley/special files; the
//! dispatch walk already knows the atom order, so a new family only has to
//! fill in its own `build…` function.
//!
//! The per-family entry point is
//! [`ConstraintData::build_jacobian`](crate::phys_solver::constraint_atom::data::ConstraintData::build_jacobian);
//! until P5 wires the world switch nothing outside this module calls it.

pub(crate) mod dispatch;
pub(crate) mod lin;
pub(crate) mod stable;

pub use dispatch::{BuildInput, build_jacobian_from_atoms};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base_math::{Mat3, Vec4};
    use crate::phys_solver::constraint_atom::atom::{Quaternion, Transform, Vector4};
    use crate::phys_solver::constraint_atom::data::ball_and_socket::BallAndSocketConstraintData;
    use crate::phys_solver::constraint_atom::data::point_to_plane::PointToPlaneConstraintData;
    use crate::phys_solver::constraint_atom::data::stiff_spring::StiffSpringConstraintData;
    use crate::phys_solver::constraint_atom::data::{ConstraintData, ConstraintInfo};
    use crate::phys_solver::constraint_atom::schema::{
        BilateralUserTau1DSchema, GotoSchema, JacobianSchema, SchemaStream, SchemaType,
        ShiftSolverResultsPointerSchema, StableBallSocketSchema,
    };
    use crate::phys_solver::constraint_atom::solver::body::{AtomSolverBody, AtomSolverBodyType};
    use crate::phys_solver::constraint_atom::solver_info::AtomSolverSettings;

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
        }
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
        for (i, ty) in expected_types.iter().enumerate() {
            assert_eq!(stream.get::<GotoSchema>(i * 16).get_type(), *ty);
        }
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
        // Zero arms fall back to the (1000,1000,1000) direction with length 0.
        assert_eq!(schema.arm_length_a(), 0.0);
        assert_eq!(schema.arm_vec_a.x, 1000.0);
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

    fn xyz(v: &Vector4) -> [f32; 3] {
        [v.x, v.y, v.z]
    }
}
