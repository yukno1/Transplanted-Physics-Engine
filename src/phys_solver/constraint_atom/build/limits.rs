//! Limit and deformable schema builders
//! (`hknpBuildJacobianFromAtoms.hxx`).
//!
//! P3d covers schema 24/25 deformable linear/angular, 26 elliptical limit and
//! 30 cone limit.

use crate::base_math::{Quat, QuatExt, quat_normalize};
use crate::phys_solver::constraint_atom::atom::{
    AtomStiffness, ConeLimitAtom, DeformableAngAtom, DeformableLinAtom, EllipticalLimitAtom,
    Quaternion, StiffnessKind, Transform, Vector4,
};
use crate::phys_solver::constraint_atom::schema::{
    ConeLimitSchema, DeformableAng3DSchema, DeformableLin3DSchema, EllipticalLimitSchema,
    SchemaStream, TwoAngJacobian,
};

use super::dispatch::{BuildInput, base_to_atom, column, skip_solver_results};
use super::{
    cross3, dot3, from_glam_quat, from_xyz, mat3_from_rotation, scale4, to_glam_quat, xyz,
};

/// `buildJacobianFromLinDeformableAtom` — schema 24.
pub(crate) fn build_jacobian_from_lin_deformable_atom(
    atom: &DeformableLinAtom,
    base_a: &Transform,
    base_b: &Transform,
    input: &BuildInput,
    out: &mut SchemaStream,
) {
    let mut schema = DeformableLin3DSchema {
        world_com_b_diff_a: base_to_atom(&input.body_b.com),
        core_from_world_a: input.body_a.core_q_world,
        core_from_world_b: input.body_b.core_q_world,
        ..Default::default()
    };

    schema.set_strength(
        input.settings.micro_step_delta_time,
        atom.yield_strength_diag,
        atom.yield_strength_off_diag,
        atom.ultimate_strength_diag,
        atom.ultimate_strength_off_diag,
    );

    let pivot_a = from_xyz(
        input.body_a.core_from_world
            * (xyz(&base_a.translation) - xyz(&base_to_atom(&input.body_a.com))),
        0.0,
    );
    let pivot_b = from_xyz(
        input.body_b.core_from_world
            * (xyz(&base_b.translation) - xyz(&base_to_atom(&input.body_b.com))),
        0.0,
    );
    schema.set_pivots(pivot_a, pivot_b);

    let world_offset = from_xyz(
        mat3_from_rotation(&input.base_a_diff_com_a.rotation) * xyz(&atom.offset),
        0.0,
    );
    let local_offset_a = from_xyz(input.body_a.core_from_world * xyz(&world_offset), 0.0);
    let local_offset_b = from_xyz(input.body_b.core_from_world * xyz(&world_offset), 0.0);
    let inv_mass_a = input.body_a.inverse_inertia_mass.w;
    let inv_mass_b = input.body_b.inverse_inertia_mass.w;
    let mass_ab = 1.0 / (inv_mass_a + inv_mass_b);
    let offset_a = scale4(local_offset_a, inv_mass_b * mass_ab);
    let offset_b = scale4(local_offset_b, inv_mass_a * mass_ab);
    schema.set_offsets(offset_a, offset_b);

    let tau = input.settings.tau;
    let erp = input.settings.sub_step_inv_delta_time * tau;
    let d0 = (atom.offset.x * atom.offset.x
        + atom.offset.y * atom.offset.y
        + atom.offset.z * atom.offset.z)
        .sqrt();
    schema.set_data(erp, tau, d0, atom.offset.w);

    schema.init_deformable_lin();
    out.push(&schema);
}

/// `buildJacobianFromAngDeformableAtom` — schema 25.
pub(crate) fn build_jacobian_from_ang_deformable_atom(
    atom: &DeformableAngAtom,
    base_a: &Transform,
    base_b: &Transform,
    input: &BuildInput,
    out: &mut SchemaStream,
) {
    let mut schema = DeformableAng3DSchema {
        world_com_a: base_to_atom(&input.body_a.com),
        world_com_b: base_to_atom(&input.body_b.com),
        core_from_world_a: input.body_a.core_q_world,
        core_from_world_b: input.body_b.core_q_world,
        ..Default::default()
    };

    schema.set_strength(
        input.settings.micro_step_delta_time,
        atom.yield_strength_diag,
        atom.yield_strength_off_diag,
        atom.ultimate_strength_diag,
        atom.ultimate_strength_off_diag,
    );

    let core_from_pivot_a = input.body_a.core_from_world * mat3_from_rotation(&base_a.rotation);
    let core_from_pivot_b = input.body_b.core_from_world * mat3_from_rotation(&base_b.rotation);
    // `setPivots` normalizes (the SDK's `setAndNormalize`).
    schema.set_pivots(
        from_glam_quat(Quat::from_mat3(&core_from_pivot_a)),
        from_glam_quat(Quat::from_mat3(&core_from_pivot_b)),
    );

    let q_offset_ab = to_glam_quat(atom.offset);
    let mut q_unit = Quat::IDENTITY;
    if q_offset_ab.dot(q_unit) < 0.0 {
        q_unit = Quat::from_xyzw(-q_unit.x, -q_unit.y, -q_unit.z, -q_unit.w);
    }
    let inv_mass_a = input.body_a.inverse_inertia_mass.w;
    let inv_mass_b = input.body_b.inverse_inertia_mass.w;
    let mass_ab = 1.0 / (inv_mass_a + inv_mass_b);
    let t = inv_mass_b * mass_ab;
    let q_offset_a = quat_normalize(Quat::from_xyzw(
        q_unit.x + (q_offset_ab.x - q_unit.x) * t,
        q_unit.y + (q_offset_ab.y - q_unit.y) * t,
        q_unit.z + (q_offset_ab.z - q_unit.z) * t,
        q_unit.w + (q_offset_ab.w - q_unit.w) * t,
    ));
    let q_offset_b = q_offset_ab.inverse_mul_sdk(q_offset_a);
    schema.set_offsets(from_glam_quat(q_offset_a), from_glam_quat(q_offset_b));

    let tau = input.settings.tau;
    let erp = input.settings.sub_step_inv_delta_time * tau;
    let offset_imag = imag(atom.offset);
    let cos_a0 = 1.0 - 2.0 * dot3(&offset_imag, &offset_imag);
    let cos_a_max = atom.yield_strength_diag.w;
    schema.set_data(erp, tau, cos_a0, cos_a_max);

    schema.init_deformable_ang();
    out.push(&schema);
}

fn imag(q: Quaternion) -> Vector4 {
    Vector4 {
        x: q.x,
        y: q.y,
        z: q.z,
        w: 0.0,
    }
}

/// `buildJacobianFromEllipticalLimit` — schema 26. Disabled atoms emit no
/// schema and no skip sentinel.
pub(crate) fn build_jacobian_from_elliptical_limit_atom(
    atom: &EllipticalLimitAtom,
    base_a: &Transform,
    base_b: &Transform,
    input: &BuildInput,
    out: &mut SchemaStream,
) {
    if atom.is_enabled == 0 {
        return;
    }

    let mut schema = EllipticalLimitSchema {
        core_q_world_a: input.body_a.core_q_world,
        core_q_world_b: input.body_b.core_q_world,
        ..Default::default()
    };

    let world_q_constraint_a =
        quat_normalize(Quat::from_mat3(&mat3_from_rotation(&base_a.rotation)));
    let world_q_constraint_b =
        quat_normalize(Quat::from_mat3(&mat3_from_rotation(&base_b.rotation)));
    let core_q_constraint_a = to_glam_quat(schema.core_q_world_a) * world_q_constraint_a;
    let core_q_constraint_b = to_glam_quat(schema.core_q_world_b) * world_q_constraint_b;
    schema.constraint_q_core_a = from_glam_quat(core_q_constraint_a.inverse());
    schema.constraint_q_core_b = from_glam_quat(core_q_constraint_b.inverse());

    schema.cone_angle_corrected = atom.cone_angle_corrected;
    schema.swing0 = atom.angle_corrected0;
    schema.swing1 = atom.angle_corrected1;
    schema.swing0_inv = atom.angle_corrected0_inv;
    schema.swing1_inv = atom.angle_corrected1_inv;
    let tau = input.settings.tau * atom.angular_limits_tau_factor;
    let damp = input.settings.damping * atom.angular_limits_damp_factor;
    schema.erp = input.settings.sub_step_inv_delta_time * tau;
    schema.damp = damp;
    schema.cone_limit_enabled = atom.cone_limit_enabled;
    schema.elliptical_limit_enabled = atom.elliptical_limit_enabled;

    schema.init_elliptical_limit();
    out.push(&schema);
}

/// `buildJacobianFromConeLimitAtom` — schema 30, or a skipped solver result.
pub(crate) fn build_jacobian_from_cone_limit_atom(
    atom: &ConeLimitAtom,
    base_a: &Transform,
    base_b: &Transform,
    input: &BuildInput,
    out: &mut SchemaStream,
) {
    if atom.is_enabled == 0 {
        skip_solver_results(1, out);
        return;
    }

    let axis_a = column(&base_a.rotation, atom.twist_axis_in_a);
    let axis_b = column(&base_b.rotation, atom.ref_axis_in_b);
    let axis_a_in_a = from_xyz(input.body_a.core_from_world * xyz(&axis_a), 0.0);
    let axis_b_in_b = from_xyz(input.body_b.core_from_world * xyz(&axis_b), 0.0);
    let cos_angle = dot3(&axis_a, &axis_b);
    let estimate_coefficients = Vector4 {
        x: atom.inv_cos_min_angle,
        y: atom.inv_cos_max_angle,
        z: atom.tan_min_angle,
        w: atom.tan_max_angle,
    };

    let mut schema = ConeLimitSchema::default();
    schema.init_cone_limit(
        input.body_a.core_from_world,
        input.body_b.core_from_world,
        axis_a_in_a,
        axis_b_in_b,
        estimate_coefficients,
        cos_angle,
        input.settings.tau,
        input.settings.damping,
    );

    let (tau, damping) = cone_stiffness(atom, &schema, axis_a_in_a, input);
    schema.axis_a_in_a.w = tau;
    schema.axis_b_in_b.w = damping;
    out.push(&schema);
}

fn cone_stiffness(
    atom: &ConeLimitAtom,
    schema: &ConeLimitSchema,
    axis_a_in_a: Vector4,
    input: &BuildInput,
) -> (f32, f32) {
    if atom.stiffness.kind == StiffnessKind::SpringDamper {
        let axis_b_in_a = rotate_vector(schema.a_from_b, schema.axis_b_in_b);
        let mut jac = TwoAngJacobian::ZERO;
        jac.angular[0] = cross3(&axis_a_in_a, &axis_b_in_a);
        jac.angular[1] = rotate_inverse_vector(schema.a_from_b, jac.angular[0]);
        let diag = jac.angular_diag(input.body_a, input.body_b);
        let effective_mass = 1.0 / diag;
        stiffness_converted(atom.stiffness, input, effective_mass)
    } else {
        let (tau_f, damping_f) = atom.stiffness.tau_and_damping_factors();
        (
            tau_f * input.settings.tau,
            damping_f * input.settings.damping,
        )
    }
}

fn stiffness_converted(
    stiffness: AtomStiffness,
    input: &BuildInput,
    effective_mass: f32,
) -> (f32, f32) {
    stiffness.converted_tau_damping_values(
        input.settings.tau,
        input.settings.damping,
        effective_mass,
        input.settings.sub_step_delta_time,
    )
}

fn rotate_vector(q: Quaternion, v: Vector4) -> Vector4 {
    from_xyz(to_glam_quat(q).mul_vec3(xyz(&v)), 0.0)
}

fn rotate_inverse_vector(q: Quaternion, v: Vector4) -> Vector4 {
    from_xyz(to_glam_quat(q).inverse().mul_vec3(xyz(&v)), 0.0)
}

#[cfg(test)]
mod tests {
    use super::super::dispatch::BoundMotors;
    use super::*;
    use crate::base_math::{Mat3, Vec3, Vec4};
    use crate::phys_solver::constraint_atom::atom::{
        Atom, REAL_PI, RotationMatrix3, SetLocalTranslationsAtom,
    };
    use crate::phys_solver::constraint_atom::schema::{
        JacobianSchema, SchemaType, ShiftSolverResultsPointerSchema, schema_size,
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
            runtime: None,
            motors: BoundMotors::default(),
            com_a_in_world: Vector4::ZERO,
            bridge: None,
        }
    }

    fn broadcast4(v: f32) -> Vector4 {
        Vector4 {
            x: v,
            y: v,
            z: v,
            w: v,
        }
    }

    fn build_stream(atom: Atom, input: &BuildInput) -> SchemaStream {
        let mut stream = SchemaStream::new();
        crate::phys_solver::constraint_atom::build::build_jacobian_from_atoms(
            &[atom],
            input,
            &mut stream,
        );
        stream
    }

    fn assert_close3(v: &Vector4, want: [f32; 3]) {
        assert!((v.x - want[0]).abs() < 1e-5, "got {v:?}");
        assert!((v.y - want[1]).abs() < 1e-5, "got {v:?}");
        assert!((v.z - want[2]).abs() < 1e-5, "got {v:?}");
    }

    fn assert_rotates_to(q: Quat, from: Vec3, to: Vec3) {
        let got = q.mul_vec3(from);
        assert!((got - to).length() < 1e-5, "got {got:?}, want {to:?}");
    }

    fn assert_rotation_identity(q: Quat) {
        assert_rotates_to(q, Vec3::X, Vec3::X);
        assert_rotates_to(q, Vec3::Y, Vec3::Y);
        assert_rotates_to(q, Vec3::Z, Vec3::Z);
    }

    #[test]
    fn cone_limit_disabled_skips_one_solver_result() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let atom = Atom::ConeLimit(ConeLimitAtom {
            is_enabled: 0,
            ..ConeLimitAtom::default()
        });
        let stream = build_stream(atom, &input(&s, &a, &b));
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
    }

    #[test]
    fn elliptical_limit_disabled_emits_no_schema() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let atom = Atom::EllipticalLimit(EllipticalLimitAtom {
            is_enabled: 0,
            ..EllipticalLimitAtom::default()
        });
        assert!(build_stream(atom, &input(&s, &a, &b)).is_empty());
    }

    #[test]
    fn elliptical_limit_writes_corrected_fields_and_timing() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let atom = Atom::EllipticalLimit(EllipticalLimitAtom {
            angle_corrected0: 0.2,
            angle_corrected1: 0.3,
            cone_angle_corrected: 0.25,
            angle_corrected0_inv: 5.0,
            angle_corrected1_inv: 10.0 / 3.0,
            cone_limit_enabled: 1,
            elliptical_limit_enabled: 1,
            angular_limits_tau_factor: 0.5,
            angular_limits_damp_factor: 0.25,
            ..EllipticalLimitAtom::default()
        });
        let stream = build_stream(atom, &input(&s, &a, &b));
        assert_eq!(stream.len(), schema_size(SchemaType::EllipticalLimit));
        let schema = stream.get::<EllipticalLimitSchema>(0);
        assert_eq!(schema.get_type(), SchemaType::EllipticalLimit);
        assert_eq!(schema.swing0, 0.2);
        assert_eq!(schema.swing1, 0.3);
        assert_eq!(schema.swing0_inv, 5.0);
        assert_eq!(schema.swing1_inv, 10.0 / 3.0);
        assert_eq!(schema.cone_angle_corrected, 0.25);
        assert_eq!(schema.cone_limit_enabled, 1);
        assert_eq!(schema.elliptical_limit_enabled, 1);
        assert!((schema.erp - 60.0 * 0.8 * 0.5).abs() < 1e-5);
        assert!((schema.damp - 0.9 * 0.25).abs() < 1e-5);
    }

    #[test]
    fn deformable_lin_uses_input_rotation_and_mass_scaling() {
        let s = settings();
        let a = body([2.0, 2.0, 2.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([4.0, 4.0, 4.0, 4.0], [0.0, 1.0, 0.0]);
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
        let atom = DeformableLinAtom {
            offset: Vector4 {
                x: 1.0,
                y: 0.0,
                z: 0.0,
                w: 4.0,
            },
            yield_strength_diag: broadcast4(1.0),
            yield_strength_off_diag: broadcast4(2.0),
            ultimate_strength_diag: broadcast4(3.0),
            ultimate_strength_off_diag: broadcast4(4.0),
            ..DeformableLinAtom::default()
        };
        let stream = build_stream(Atom::DeformableLin(atom), &inp);
        assert_eq!(stream.len(), schema_size(SchemaType::DeformableLin3D));
        let sc = stream.get::<DeformableLin3DSchema>(0);
        assert!((sc.yield_strength_diag.y - 1.0 / 240.0).abs() < 1e-6);
        assert!((sc.yield_strength_off_diag.w - 2.0 / 240.0).abs() < 1e-6);
        assert!((sc.ultimate_strength_diag.w - 0.8).abs() < 1e-6);
        assert!((sc.ultimate_strength_off_diag.w - 60.0 * 0.8).abs() < 1e-6);
        let pivot_b = xyz(&sc.pivot_b);
        assert!((pivot_b[0] - 0.0).abs() < 1e-6 && (pivot_b[1] - 0.0).abs() < 1e-6);
        let world_offset = xyz(&sc.offset_a);
        // input rotation maps (1,0,0) to (0,1,0), scaled by invMassB*massAB=4/6.
        assert!(world_offset[0].abs() < 1e-6);
        assert!((world_offset[1] - (4.0 / 6.0)).abs() < 1e-6);
        assert!((sc.offset_a.w - 1.0).abs() < 1e-6);
        assert!((sc.offset_b.w - 4.0).abs() < 1e-6);
    }

    #[test]
    fn deformable_lin_pivots_subtract_com_and_rotate_into_core() {
        let s = settings();
        let mut a = body([1.0, 1.0, 1.0, 2.0], [0.0, 2.0, 0.0]);
        a.core_from_world =
            Mat3::from_cols(Vec3::new(0.0, 1.0, 0.0), Vec3::new(-1.0, 0.0, 0.0), Vec3::Z);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 1.0]);
        let atoms = [
            Atom::SetLocalTranslations(SetLocalTranslationsAtom {
                translation_a: Vector4 {
                    x: 1.0,
                    y: 0.0,
                    z: 0.0,
                    w: 0.0,
                },
                translation_b: Vector4 {
                    x: 0.0,
                    y: 0.0,
                    z: 3.0,
                    w: 0.0,
                },
                ..SetLocalTranslationsAtom::default()
            }),
            Atom::DeformableLin(DeformableLinAtom::default()),
        ];
        let mut stream = SchemaStream::new();
        crate::phys_solver::constraint_atom::build::build_jacobian_from_atoms(
            &atoms,
            &input(&s, &a, &b),
            &mut stream,
        );
        let sc = stream.get::<DeformableLin3DSchema>(0);
        // pivotA = coreFromWorld · (baseA.translation − comA) = Rz90 · (1,0,0).
        assert_close3(&sc.pivot_a, [0.0, 1.0, 0.0]);
        assert!((sc.pivot_a.w - 1.0).abs() < 1e-6);
        // pivotB = (0,0,3) in the identity core frame.
        assert_close3(&sc.pivot_b, [0.0, 0.0, 3.0]);
        assert!((sc.pivot_b.w - 3.0).abs() < 1e-6);
    }

    #[test]
    fn deformable_ang_offsets_nlerp_and_norm() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let half = core::f32::consts::FRAC_1_SQRT_2;
        let offset = Quaternion {
            x: 0.0,
            y: 0.0,
            z: half,
            w: half,
        };
        let atom = DeformableAngAtom {
            offset,
            yield_strength_diag: broadcast4(1.0),
            yield_strength_off_diag: broadcast4(2.0),
            ultimate_strength_diag: broadcast4(3.0),
            ultimate_strength_off_diag: broadcast4(4.0),
            ..DeformableAngAtom::default()
        };
        let stream = build_stream(Atom::DeformableAng(atom), &input(&s, &a, &b));
        assert_eq!(stream.len(), schema_size(SchemaType::DeformableAng3D));
        let sc = stream.get::<DeformableAng3DSchema>(0);
        assert!((sc.yield_strength_diag.w - 0.8).abs() < 1e-6);
        // cos(initial angle) = 1 − 2·|imag(offset)|² = 1 − 2·½ = 0.
        assert!(sc.ultimate_strength_diag.w.abs() < 1e-6);
        assert!((sc.ultimate_strength_off_diag.w - 1.0).abs() < 1e-6);
        let q_a = to_glam_quat(sc.pivot_from_offset_a);
        let len = (sc.pivot_from_offset_a.x * sc.pivot_from_offset_a.x
            + sc.pivot_from_offset_a.y * sc.pivot_from_offset_a.y
            + sc.pivot_from_offset_a.z * sc.pivot_from_offset_a.z
            + sc.pivot_from_offset_a.w * sc.pivot_from_offset_a.w)
            .sqrt();
        assert!((len - 1.0).abs() < 1e-5);
        // invMassB·massAB = 3/4, so qOffsetB = offset⁻¹·qOffsetA and
        // offset·qOffsetB recomposes qOffsetA.
        let recomposed = to_glam_quat(offset) * to_glam_quat(sc.pivot_from_offset_b);
        assert!((recomposed.x - q_a.x).abs() < 1e-5, "got {recomposed:?}");
        assert!((recomposed.y - q_a.y).abs() < 1e-5, "got {recomposed:?}");
        assert!((recomposed.z - q_a.z).abs() < 1e-5, "got {recomposed:?}");
        assert!((recomposed.w - q_a.w).abs() < 1e-5, "got {recomposed:?}");
    }

    #[test]
    fn elliptical_limit_uses_the_rotated_base_quaternions() {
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
        let atom = Atom::EllipticalLimit(EllipticalLimitAtom::default());
        let stream = build_stream(atom, &inp);
        let sc = stream.get::<EllipticalLimitSchema>(0);
        // constraintQcoreA = (coreQworldA · worldQconstraintA)⁻¹ = Rz90⁻¹,
        // which maps X to −Y; a transposed product would map it to +Y.
        assert_rotates_to(to_glam_quat(sc.constraint_q_core_a), Vec3::X, -Vec3::Y);
        assert_rotation_identity(to_glam_quat(sc.constraint_q_core_b));
    }

    #[test]
    fn cone_limit_uses_the_stiffness_factors() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let mut atom = ConeLimitAtom::default();
        atom.stiffness.set_tau_and_damping_factors(0.5, 0.25);
        let stream = build_stream(Atom::ConeLimit(atom), &input(&s, &a, &b));
        assert_eq!(stream.len(), schema_size(SchemaType::ConeLimit));
        let sc = stream.get::<ConeLimitSchema>(0);
        assert_close3(&sc.axis_a_in_a, [1.0, 0.0, 0.0]);
        assert_close3(&sc.axis_b_in_b, [0.0, 1.0, 0.0]);
        assert!((sc.axis_a_in_a.w - 0.5 * 0.8).abs() < 1e-6);
        assert!((sc.axis_b_in_b.w - 0.25 * 0.9).abs() < 1e-6);
    }

    #[test]
    fn cone_limit_calculate_error_lanes_and_signs() {
        let mut atom = ConeLimitAtom::default();
        atom.set_min_angle(REAL_PI / 2.0);
        atom.set_max_angle(REAL_PI / 2.0);
        let mut schema = ConeLimitSchema {
            estimate_coefficients: Vector4 {
                x: 2.0,
                y: 2.0,
                z: 1.0,
                w: 1.0,
            },
            ..Default::default()
        };
        let err = schema.calculate_error(0.0, 0.25);
        assert!((err.x + 1.0).abs() < 1e-6);
        assert!((err.y - 1.0).abs() < 1e-6);
        assert!(err.z.is_finite() && err.w.is_finite());

        schema.estimate_coefficients = Vector4 {
            x: 0.5,
            y: 0.5,
            z: 1.0,
            w: 1.0,
        };
        let sin_angle = (1.0f32 - 0.25f32 * 0.25f32).sqrt();
        let alt = sin_angle * 0.5 - 1.0;
        let err = schema.calculate_error(sin_angle, 0.25);
        assert!((err.x + alt).abs() < 1e-6);
        assert!((err.y - alt).abs() < 1e-6);
        schema.estimate_coefficients.x = -2.0;
        schema.estimate_coefficients.y = 0.5;
        schema.estimate_coefficients.z = 0.0;
        schema.estimate_coefficients.w = 0.0;
        // x = -2: raw = 4, signed root = -2, tan = 0, then the min lane is
        // negated -> +2. y = 0.5 is below the threshold, so the alt branch
        // is used; cos < 0 flips it to pi - (sin * 0.5).
        let sin_angle = 0.75f32;
        let err = schema.calculate_error(sin_angle, -0.25);
        assert!((err.x - 2.0).abs() < 1e-5);
        assert!((err.y - (REAL_PI - sin_angle * 0.5)).abs() < 1e-5);
    }

    #[test]
    fn cone_limit_disabled_angles_produce_large_errors() {
        let mut atom = ConeLimitAtom::default();
        atom.set_min_angle(-1.0);
        atom.set_max_angle(REAL_PI);
        let schema = ConeLimitSchema {
            estimate_coefficients: Vector4 {
                x: atom.inv_cos_min_angle,
                y: atom.inv_cos_max_angle,
                z: atom.tan_min_angle,
                w: atom.tan_max_angle,
            },
            ..Default::default()
        };
        let err = schema.calculate_error(0.0, 1.0);
        assert!(err.x < -1e18, "min error {}", err.x);
        assert!(err.y < -1e18, "max error {}", err.y);
    }

    #[test]
    fn cone_limit_spring_damper_uses_jacobian_diag() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 4.0, 1.0], [0.0, 0.0, 0.0]);
        let mut atom = ConeLimitAtom::default();
        atom.set_min_angle(-1.0);
        atom.set_max_angle(1.0);
        atom.stiffness.set_tau_and_damping_factors(0.001, 0.001);
        atom.stiffness.kind = StiffnessKind::SpringDamper;
        let stream = build_stream(Atom::ConeLimit(atom), &input(&s, &a, &b));
        let sc = stream.get::<ConeLimitSchema>(0);
        // identity bases -> axis_a = X, axis_b = Y; axis_b_in_a is Y, so both
        // Jacobian rows are Z. The z lane is the only one with squares, so
        // diag = 1*1 + 1*4 + eps = 5 + eps.
        let diag = 5.0 + f32::EPSILON;
        assert!((sc.axis_a_in_a.w - diag * 0.001 / 60.0 / 60.0).abs() < 1e-12);
        assert!((sc.axis_b_in_b.w - diag * 0.001 / 60.0).abs() < 1e-6);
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
}
