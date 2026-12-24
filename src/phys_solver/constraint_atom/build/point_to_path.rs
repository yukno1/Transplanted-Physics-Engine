//! Point-to-path schema build (`hknpPointToPathConstraintData::buildJacobian`).
//!
//! Unlike every other family this one has a hand-written build sequence rather
//! than an atom walk: one optional friction row, two linear bilateral rows, two
//! or three angular rows, and one linear limit row for an open path.
//!
//! The path is expressed in body B's space; the constraint pivots in body A's.
//! World positions are shifted by body A's COM, following the
//! [`dispatch`](super::dispatch) base-transform convention: a base transform's
//! rotation is world ← object and its translation is the body position relative
//! to body A's COM. Composing a `transform_OS_KS` entry onto it therefore
//! matches the SDK's `in.m_transform * transform_OS_KS - comA`.

use crate::base_math::{Vec3, Vec4, Vec4Ext};
use crate::phys_solver::constraint_atom::atom::{
    AtomStiffness, REAL_MAX, RotationMatrix3, Transform, Vector4,
};
use crate::phys_solver::constraint_atom::data::parametric_curve::calculate_perpendicular_vector;
use crate::phys_solver::constraint_atom::data::point_to_path::{
    OrientationConstraintType, PointToPathConstraintData, Runtime, SOLVER_RESULT_FRICTION,
};
use crate::phys_solver::constraint_atom::schema::{
    Angular1DSchema, Bilateral1DSchema, Friction1DSchema, LinearLimits1DSchema,
    OneLinTwoAngJacobian, SchemaStream, TwoAngJacobian, build_angular_jacobian,
    build_linear_and_rhs, build_linear_jacobian,
};

use super::dispatch::{BuildInput, base_to_atom, matmul, rotate};
use super::{cross3, dot3, from_xyz, mat3_from_rotation, neg, sub, xyz};

/// `offsetof(Data::Runtime, m_parametricPosition)` — after the 8 solver results.
const PARAMETRIC_POSITION_OFFSET: usize = core::mem::offset_of!(Runtime, parametric_position);

/// `hkTransform::setMul` for the dispatch base convention (see the module doc).
fn compose(base: &Transform, local: &Transform) -> Transform {
    let base_rot = mat3_from_rotation(&base.rotation);
    let rotation = matmul(&base.rotation, &local.rotation);
    Transform {
        rotation,
        translation: from_xyz(
            base_rot * xyz(&local.translation) + xyz(&base.translation),
            base.translation.w,
        ),
    }
}

/// `hkVector4::_setTransformedInversePos` — `Rᵀ · (p − t)`.
fn inverse_transform_point(transform: &Transform, point: &Vector4) -> Vec4 {
    let rot = mat3_from_rotation(&transform.rotation);
    let local =
        rot.transpose() * (Vec3::new(point.x, point.y, point.z) - xyz(&transform.translation));
    Vec4::new(local.x, local.y, local.z, 0.0)
}

/// `hkVector4::_setTransformedPos` — `R · p + t`.
fn transform_point(transform: &Transform, point: &Vec4) -> Vector4 {
    let rot = mat3_from_rotation(&transform.rotation);
    let world = rot * Vec3::new(point.x, point.y, point.z) + xyz(&transform.translation);
    from_xyz(world, transform.translation.w)
}

/// `hkVector4::_setRotatedDir`.
fn rotate_vec(rotation: &RotationMatrix3, v: &Vec4) -> Vector4 {
    rotate(
        rotation,
        &Vector4 {
            x: v.x,
            y: v.y,
            z: v.z,
            w: v.w,
        },
    )
}

/// `vector.setAddMul(base, direction, scale)`.
fn add_scaled(base: &Vector4, direction: &Vector4, scale: f32) -> Vector4 {
    Vector4 {
        x: base.x + direction.x * scale,
        y: base.y + direction.y * scale,
        z: base.z + direction.z * scale,
        w: base.w + direction.w * scale,
    }
}

/// `hkVector4Util::calculatePerpendicularVector` + `normalize<3>`.
fn perpendicular(tangent: &Vector4) -> Vector4 {
    let perp = calculate_perpendicular_vector(Vec4::new(tangent.x, tangent.y, tangent.z, 0.0));
    let perp = perp.normalized3();
    from_xyz(Vec3::new(perp.x, perp.y, perp.z), 0.0)
}

/// `hknp1dAngularBilateralConstraintBuildJacobian` — one angular row.
fn push_angular_row(
    input: &BuildInput,
    zero_error_axis_a: &Vector4,
    perp_zero_error_axis_b: &Vector4,
    constrained_dof: Vector4,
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
    let rhs = dot3(zero_error_axis_a, perp_zero_error_axis_b);
    jac.set_angular_rhs(-rhs * input.settings.rhs_factor);

    let mut schema = Angular1DSchema::default();
    schema.init(jac);
    out.push(&schema);
}

/// `hknpPointToPathConstraintDataFunctions::buildJacobian`.
pub(crate) fn build_jacobian_from_point_to_path(
    data: &PointToPathConstraintData,
    input: &BuildInput,
    out: &mut SchemaStream,
) {
    let path = data
        .path
        .as_ref()
        .expect("PointToPath build requires a path");

    let mut parametric_position = match input.runtime {
        Some(runtime) => runtime.read_f32(PARAMETRIC_POSITION_OFFSET),
        None => 0.0,
    };

    let base_a = Transform {
        rotation: input.base_a_diff_com_a.rotation,
        translation: base_to_atom(&input.body_a.com),
    };
    let base_b = Transform {
        rotation: input.base_b_diff_com_a.rotation,
        translation: base_to_atom(&input.body_b.com),
    };
    let ws_t_aks = compose(&base_a, &data.transform_os_ks[0]);
    let ws_t_rks = compose(&base_b, &data.transform_os_ks[1]);

    let heading_aws = ws_t_aks.rotation.col0;
    let right_aws = ws_t_aks.rotation.col1;
    let up_aws = ws_t_aks.rotation.col2;
    let pivot_aws = ws_t_aks.translation;

    let path_point = inverse_transform_point(&ws_t_rks, &pivot_aws);
    let (nearest, path_point) = path.get_nearest_point(parametric_position, &path_point);
    parametric_position = nearest;
    if let Some(runtime) = input.runtime {
        runtime.write_f32(PARAMETRIC_POSITION_OFFSET, nearest);
    }
    let path_point_ws = transform_point(&ws_t_rks, &path_point);

    let tangent = path.get_tangent(parametric_position);
    let tangent_rws = rotate_vec(&ws_t_rks.rotation, &tangent);
    let perp_tangent_rws = perpendicular(&tangent_rws);
    let perp_tangent2_rws = cross3(&tangent_rws, &perp_tangent_rws);

    let actual_dist = path.get_length_from_start(parametric_position);
    let localized_parametric_ws = add_scaled(&pivot_aws, &tangent_rws, -actual_dist);

    // Friction must be the first constraint.
    if data.max_friction_force > 0.0 {
        let internal = match input.runtime {
            Some(runtime) => {
                runtime
                    .solver_results(SOLVER_RESULT_FRICTION)
                    .expect("instance runtime too short for PointToPath friction")
                    .internal_solver_data
            }
            None => 0.0,
        };
        let mut jac = OneLinTwoAngJacobian::ZERO;
        build_linear_jacobian(
            input.body_a,
            input.body_b,
            localized_parametric_ws,
            tangent_rws,
            input.settings.damping,
            &mut jac,
        );
        jac.set_rhs(internal * input.settings.rhs_factor);

        let mut schema = Friction1DSchema::default();
        schema.init_1d_friction(
            jac,
            data.max_friction_force * input.settings.micro_step_delta_time,
        );
        out.push(&schema);
    }

    // Constrain off the two linear directions (body space default is body B, so
    // the bilateral builder uses pivot A for both bodies).
    for direction in [perp_tangent_rws, perp_tangent2_rws] {
        let mut jac = OneLinTwoAngJacobian::ZERO;
        build_linear_jacobian(
            input.body_a,
            input.body_b,
            pivot_aws,
            direction,
            input.settings.damping,
            &mut jac,
        );
        let diff = sub(&path_point_ws, &pivot_aws);
        jac.set_rhs(dot3(&diff, &direction) * input.settings.rhs_factor);

        let mut schema = Bilateral1DSchema::default();
        schema.init_1d_bilateral(jac, REAL_MAX);
        out.push(&schema);
    }

    // Constrain off angular DOFs.
    if data.angular_constrained_dof as i8
        > OrientationConstraintType::ConstrainOrientationNone as i8
    {
        push_angular_row(input, &tangent_rws, &up_aws, right_aws, out);
        push_angular_row(input, &tangent_rws, &right_aws, neg(&up_aws), out);

        if data.angular_constrained_dof == OrientationConstraintType::ConstrainOrientationToPath {
            let right_r = path.get_binormal(parametric_position);
            let right_rws = rotate_vec(&ws_t_rks.rotation, &right_r);
            push_angular_row(input, &up_aws, &neg(&right_rws), heading_aws, out);
        }
    }

    // Handle limits (open paths only).
    if !path.is_closed_loop() {
        let min = path.get_length_from_start(path.get_start());
        let max = path.get_length_from_start(path.get_end());
        let min_rhs = min * -input.settings.sub_step_inv_delta_time;
        let max_rhs = max * -input.settings.sub_step_inv_delta_time;

        let mut jac = OneLinTwoAngJacobian::ZERO;
        build_linear_and_rhs(
            input.body_a,
            input.body_b,
            pivot_aws,
            localized_parametric_ws,
            tangent_rws,
            input.settings.sub_step_inv_delta_time,
            input.settings.damping,
            &mut jac,
        );

        let mut stiffness = AtomStiffness::default();
        stiffness.set_tau_and_damping_factors(1.0, 1.0);
        let (tau, damping) = stiffness.converted_tau_damping_values(
            input.settings.tau,
            input.settings.damping,
            jac.eff_mass(),
            input.settings.sub_step_delta_time,
        );

        let mut schema = LinearLimits1DSchema::default();
        schema.init_1d_linear_limits(jac, min_rhs, max_rhs, tau, damping);
        out.push(&schema);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base_math::{Mat3, Vec4};
    use crate::phys_solver::constraint_atom::atom::Quaternion;
    use crate::phys_solver::constraint_atom::data::parametric_curve::LinearParametricCurve;
    use crate::phys_solver::constraint_atom::data::{
        ConstraintData, ConstraintInfo, SolverResults,
    };
    use crate::phys_solver::constraint_atom::schema::{
        GotoSchema, JacobianSchema, LinearLimits1DSchema, SchemaType, schema_size,
    };
    use crate::phys_solver::constraint_atom::solver::body::{AtomSolverBody, AtomSolverBodyType};
    use crate::phys_solver::constraint_atom::solver_info::AtomSolverSettings;
    use crate::phys_solver::constraint_atom::{BoundMotors, InstanceRuntime};
    use core::cell::Cell;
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

    fn line_curve()
    -> Arc<dyn crate::phys_solver::constraint_atom::data::parametric_curve::ParametricCurve> {
        let mut curve = LinearParametricCurve::default();
        curve.add_point(Vec4::new(0.0, 0.0, 0.0, 0.0));
        curve.add_point(Vec4::new(10.0, 0.0, 0.0, 0.0));
        Arc::new(curve)
    }

    fn data_with_line() -> PointToPathConstraintData {
        PointToPathConstraintData {
            path: Some(line_curve()),
            ..Default::default()
        }
    }

    fn cells(size: usize) -> Vec<Cell<u8>> {
        (0..size).map(|_| Cell::new(0)).collect()
    }

    fn build(data: &PointToPathConstraintData, input: &BuildInput) -> SchemaStream {
        let mut stream = SchemaStream::new();
        data.build_jacobian(input, &mut stream);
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

    fn assert_types(stream: &SchemaStream, expected: &[SchemaType]) {
        let mut offset = 0;
        for ty in expected {
            assert_eq!(stream.get::<GotoSchema>(offset).get_type(), *ty);
            offset += schema_size(*ty);
        }
        assert_eq!(offset, stream.len(), "expected types cover the stream");
    }

    fn assert_within_info(data: &PointToPathConstraintData, stream: &SchemaStream) {
        let mut info = ConstraintInfo::default();
        data.get_constraint_info(&mut info);
        assert!(stream.len() <= info.info.size_of_schemas as usize);
    }

    #[test]
    fn default_emits_linear_rows_and_limit() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let data = data_with_line();

        // The SDK default is `CONSTRAIN_ORIENTATION_NONE`: no angular rows.
        let stream = build(&data, &input(&s, &a, &b));
        assert_eq!(stream.len(), 160);
        assert_types(
            &stream,
            &[
                SchemaType::Bilateral1D,
                SchemaType::Bilateral1D,
                SchemaType::LinearLimits1D,
            ],
        );
        assert_within_info(&data, &stream);
    }

    #[test]
    fn orientation_and_loop_variants_change_the_row_set() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let inp = input(&s, &a, &b);

        let mut allow_spin = data_with_line();
        allow_spin.set_orientation_type(OrientationConstraintType::ConstrainOrientationAllowSpin);
        let stream = build(&allow_spin, &inp);
        assert_eq!(stream.len(), 224);
        assert_types(
            &stream,
            &[
                SchemaType::Bilateral1D,
                SchemaType::Bilateral1D,
                SchemaType::Angular1D,
                SchemaType::Angular1D,
                SchemaType::LinearLimits1D,
            ],
        );

        let mut to_path = data_with_line();
        to_path.set_orientation_type(OrientationConstraintType::ConstrainOrientationToPath);
        let stream = build(&to_path, &inp);
        assert_eq!(stream.len(), 256);
        assert_types(
            &stream,
            &[
                SchemaType::Bilateral1D,
                SchemaType::Bilateral1D,
                SchemaType::Angular1D,
                SchemaType::Angular1D,
                SchemaType::Angular1D,
                SchemaType::LinearLimits1D,
            ],
        );

        let mut closed = data_with_line();
        closed.set_orientation_type(OrientationConstraintType::ConstrainOrientationAllowSpin);
        closed.path = Some({
            let mut curve = LinearParametricCurve::default();
            curve.add_point(Vec4::new(0.0, 0.0, 0.0, 0.0));
            curve.add_point(Vec4::new(10.0, 0.0, 0.0, 0.0));
            curve.set_closed_loop(true);
            Arc::new(curve)
        });
        let stream = build(&closed, &inp);
        assert_eq!(stream.len(), 160);
        assert_types(
            &stream,
            &[
                SchemaType::Bilateral1D,
                SchemaType::Bilateral1D,
                SchemaType::Angular1D,
                SchemaType::Angular1D,
            ],
        );
    }

    #[test]
    fn friction_prepends_a_row_with_its_seeded_result() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let mut data = data_with_line();
        data.set_orientation_type(OrientationConstraintType::ConstrainOrientationAllowSpin);
        data.set_max_friction_force(3.0);

        let cells = cells(core::mem::size_of::<Runtime>());
        let runtime = InstanceRuntime::new(&cells);
        runtime.set_solver_results(
            SOLVER_RESULT_FRICTION,
            SolverResults {
                impulse_applied: 0.0,
                internal_solver_data: 2.0,
            },
        );
        let inp = BuildInput {
            runtime: Some(runtime),
            ..input(&s, &a, &b)
        };

        let stream = build(&data, &inp);
        assert_eq!(stream.len(), 288);
        assert_types(
            &stream,
            &[
                SchemaType::Friction1D,
                SchemaType::Bilateral1D,
                SchemaType::Bilateral1D,
                SchemaType::Angular1D,
                SchemaType::Angular1D,
                SchemaType::LinearLimits1D,
            ],
        );
        let friction = stream.get::<Friction1DSchema>(0);
        assert_close(friction.max_impulse, 3.0 / 240.0);
        // rhs = last friction internal result * rhsFactor.
        assert_close(friction.jac.rhs(), 2.0);
        assert_within_info(&data, &stream);
    }

    #[test]
    fn runtime_parametric_position_roundtrips_at_offset_64() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let mut data = data_with_line();

        let cells = cells(core::mem::size_of::<Runtime>());
        let runtime = InstanceRuntime::new(&cells);
        assert_eq!(
            PARAMETRIC_POSITION_OFFSET,
            core::mem::offset_of!(Runtime, parametric_position)
        );
        // Seed a stale value so the read is observable in a second build.
        runtime.write_f32(PARAMETRIC_POSITION_OFFSET, 0.25);

        data.transform_os_ks[0].translation = Vector4 {
            x: 5.0,
            ..Vector4::ZERO
        };
        let inp = BuildInput {
            runtime: Some(runtime),
            ..input(&s, &a, &b)
        };
        build(&data, &inp);
        assert_close(runtime.read_f32(PARAMETRIC_POSITION_OFFSET), 0.5);

        data.transform_os_ks[0].translation = Vector4 {
            x: 9.0,
            ..Vector4::ZERO
        };
        build(&data, &inp);
        assert_close(runtime.read_f32(PARAMETRIC_POSITION_OFFSET), 0.9);
    }

    #[test]
    fn row_values_follow_the_path_geometry() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let mut data = data_with_line();
        data.set_orientation_type(OrientationConstraintType::ConstrainOrientationToPath);
        // Pivot off the x-axis path at (2, 1, 0): the nearest point is (2, 0, 0).
        data.transform_os_ks[0].translation = Vector4 {
            x: 2.0,
            y: 1.0,
            ..Vector4::ZERO
        };

        let stream = build(&data, &input(&s, &a, &b));

        // First bilateral row: perpendicular to the tangent is +y.
        let row0 = stream.get::<Bilateral1DSchema>(0);
        assert_xyz_close(&row0.jac.linear, [0.0, 1.0, 0.0]);
        assert_close(row0.jac.rhs(), -1.0);
        // Second row: tangent × perp = +z, the path point already lies on it.
        let row1 = stream.get::<Bilateral1DSchema>(48);
        assert_xyz_close(&row1.jac.linear, [0.0, 0.0, 1.0]);
        assert_close(row1.jac.rhs(), 0.0);

        // Two angular rows plus the ToPath row.
        let ang0 = stream.get::<Angular1DSchema>(96);
        assert_xyz_close(&ang0.jac.angular[0], [0.0, 1.0, 0.0]);
        assert_xyz_close(&ang0.jac.angular[1], [0.0, -1.0, 0.0]);
        let ang1 = stream.get::<Angular1DSchema>(128);
        assert_xyz_close(&ang1.jac.angular[0], [0.0, 0.0, -1.0]);
        assert_xyz_close(&ang1.jac.angular[1], [0.0, 0.0, 1.0]);
        let ang2 = stream.get::<Angular1DSchema>(160);
        assert_xyz_close(&ang2.jac.angular[0], [1.0, 0.0, 0.0]);
        assert_xyz_close(&ang2.jac.angular[1], [-1.0, 0.0, 0.0]);
        // rhs = up · (−binormal) = −1, negated into the angular rhs.
        assert_close(ang2.jac.angular[1].w, 1.0);

        // Limit row: distance from start is 2, so rhs = −2 * invDeltaTime.
        let limit = stream.get::<LinearLimits1DSchema>(192);
        assert_xyz_close(&limit.jac.linear, [1.0, 0.0, 0.0]);
        assert_close(limit.jac.rhs(), -120.0);
        assert_close(limit.min_rhs, 0.0);
        assert_close(limit.max_rhs, -600.0);
        assert_eq!(limit.tau, 0.8);
        assert_eq!(limit.damping, 0.9);
    }

    /// R_z(−90°): X → −Y, Y → X, Z → Z.
    fn rz_minus_90_transform(translation: Vector4) -> Transform {
        Transform {
            rotation: RotationMatrix3 {
                col0: Vector4 {
                    x: 0.0,
                    y: -1.0,
                    z: 0.0,
                    w: 0.0,
                },
                col1: Vector4 {
                    x: 1.0,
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
            },
            translation,
        }
    }

    #[test]
    fn rotated_frames_compose_and_rotate_through_the_build() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let mut data = data_with_line();
        data.set_orientation_type(OrientationConstraintType::ConstrainOrientationAllowSpin);
        // Body A is rotated −90° about Z with pivot local (5,0,0) → world
        // (0,−5,0); B's constraint frame rotates the path −90° about Z too.
        data.transform_os_ks[0] = Transform {
            translation: Vector4 {
                x: 5.0,
                ..Vector4::ZERO
            },
            ..Transform::IDENTITY
        };
        data.transform_os_ks[1] = rz_minus_90_transform(Vector4::ZERO);
        let base_a = rz_minus_90_transform(Vector4::ZERO);
        let cells = cells(core::mem::size_of::<Runtime>());
        let runtime = InstanceRuntime::new(&cells);
        let inp = BuildInput {
            base_a_diff_com_a: Transform {
                rotation: base_a.rotation,
                translation: Vector4::ZERO,
            },
            runtime: Some(runtime),
            ..input(&s, &a, &b)
        };

        let stream = build(&data, &inp);
        assert_eq!(stream.len(), 224);
        assert_close(runtime.read_f32(PARAMETRIC_POSITION_OFFSET), 0.5);

        // Tangent Rz(−90)·(1,0,0) = (0,−1,0); its perpendicular is (1,0,0),
        // and cross(tangent, perp) is (0,0,1). The pivot (0,−5,0) sits on the
        // rotated path at t = 0.5, so both bilateral rhs values are zero.
        let row0 = stream.get::<Bilateral1DSchema>(0);
        assert_xyz_close(&row0.jac.linear, [1.0, 0.0, 0.0]);
        assert_close(row0.jac.rhs(), 0.0);
        let row1 = stream.get::<Bilateral1DSchema>(48);
        assert_xyz_close(&row1.jac.linear, [0.0, 0.0, 1.0]);
        assert_close(row1.jac.rhs(), 0.0);

        // Constrained axes come from the rotated A frame: right = (1,0,0),
        // −up = (0,0,−1).
        let ang0 = stream.get::<Angular1DSchema>(96);
        assert_xyz_close(&ang0.jac.angular[0], [1.0, 0.0, 0.0]);
        assert_xyz_close(&ang0.jac.angular[1], [-1.0, 0.0, 0.0]);
        assert_close(ang0.jac.angular[1].w, 0.0);
        let ang1 = stream.get::<Angular1DSchema>(128);
        assert_xyz_close(&ang1.jac.angular[0], [0.0, 0.0, -1.0]);
        assert_xyz_close(&ang1.jac.angular[1], [0.0, 0.0, 1.0]);

        // Limit direction is the rotated tangent; localized − pivot = (0,5,0)
        // dotted with (0,−1,0) and scaled by invDeltaTime = 60.
        let limit = stream.get::<LinearLimits1DSchema>(160);
        assert_xyz_close(&limit.jac.linear, [0.0, -1.0, 0.0]);
        assert_close(limit.jac.rhs(), -300.0);
        assert_close(limit.min_rhs, 0.0);
        assert_close(limit.max_rhs, -600.0);
    }

    #[test]
    #[should_panic(expected = "PointToPath build requires a path")]
    fn empty_path_panics() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let data = PointToPathConstraintData::default();
        build(&data, &input(&s, &a, &b));
    }
}
