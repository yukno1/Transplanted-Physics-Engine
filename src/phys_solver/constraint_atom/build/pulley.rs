//! Pulley schema build (`buildStableSchemaFromPulleyAtom`).
//!
//! P3f covers schema 32 `StablePulley`. The SDK has no builder for the legacy
//! `Pulley1D` schema (type 10) — only its layout/init exists — so there is no
//! second path here.

use crate::base_math::{Mat3, Vec3};
use crate::phys_solver::constraint_atom::atom::{PulleyAtom, Transform, Vector4};
use crate::phys_solver::constraint_atom::schema::{SchemaStream, StablePulleySchema};

use super::dispatch::{BuildInput, base_to_atom};
use super::{from_xyz, sub, xyz};

/// `buildStableSchemaFromPulleyAtom` — schema 32.
pub(crate) fn build_jacobian_from_pulley_atom(
    atom: &PulleyAtom,
    base_a: &Transform,
    base_b: &Transform,
    input: &BuildInput,
    out: &mut SchemaStream,
) {
    // The atom's pivots are absolute world coordinates; shifted coordinates
    // are relative to body A's COM (`in.m_comA`, not the shifted body origin).
    let com_b_diff_a_in_world = base_to_atom(&input.body_b.com);
    let fixed_pivot_a = sub(&atom.fixed_pivot_a_in_world, &input.com_a_in_world);
    let fixed_pivot_b = sub(&atom.fixed_pivot_b_in_world, &input.com_a_in_world);

    // World arms, then principle-axis arms (`_setRotatedDir`, rotation only).
    let v_arm_a = base_a.translation;
    let v_arm_b = sub(&base_b.translation, &com_b_diff_a_in_world);
    let local_arm_a = rotate_core(&input.body_a.core_from_world, &v_arm_a);
    let local_arm_b = rotate_core(&input.body_b.core_from_world, &v_arm_b);

    let mut schema = StablePulleySchema {
        com_b_diff_a_in_world,
        fixed_pivot_a_diff_a_in_world: fixed_pivot_a,
        fixed_pivot_b_diff_a_in_world: fixed_pivot_b,
        local_arm_a,
        local_arm_b,
        core_q_world_a: input.body_a.core_q_world,
        core_q_world_b: input.body_b.core_q_world,
        ..StablePulleySchema::default()
    };

    let diff_a = sub(&fixed_pivot_a, &v_arm_a);
    let com_b_plus_arm_b = from_xyz(
        xyz(&com_b_diff_a_in_world) + xyz(&v_arm_b),
        com_b_diff_a_in_world.w + v_arm_b.w,
    );
    let diff_b = sub(&com_b_plus_arm_b, &fixed_pivot_b);
    let initial_error =
        xyz(&diff_a).length() + xyz(&diff_b).length() * atom.leverage_on_body_b - atom.rope_length;

    // `setScalarData` overwrites the five `.w` lanes (and zeroes the type).
    schema.set_scalar_data(
        atom.leverage_on_body_b,
        initial_error
            * input.settings.sub_step_inv_delta_time
            * input.settings.tau
            * atom.tau_factor,
        input.settings.damping * atom.damping_factor,
        atom.rope_length,
        initial_error,
    );
    schema.init_stable_pulley();
    out.push(&schema);
}

/// `_setRotatedDir(coreFromWorld, v)` — world → principle-axis, keeping `.w`.
fn rotate_core(core_from_world: &Mat3, v: &Vector4) -> Vector4 {
    from_xyz(core_from_world * Vec3::new(v.x, v.y, v.z), v.w)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base_math::{Mat3, Vec4};
    use crate::phys_solver::constraint_atom::BoundMotors;
    use crate::phys_solver::constraint_atom::atom::{
        Quaternion, SetLocalTranslationsAtom, Transform, Vector4,
    };
    use crate::phys_solver::constraint_atom::data::pulley::PulleyConstraintData;
    use crate::phys_solver::constraint_atom::data::{ConstraintData, ConstraintInfo};
    use crate::phys_solver::constraint_atom::schema::{JacobianSchema, SchemaType};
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

    fn v(x: f32, y: f32, z: f32) -> Vector4 {
        Vector4 { x, y, z, w: 0.0 }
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

    #[test]
    fn default_pulley_builds_one_stable_pulley_schema() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        let data = PulleyConstraintData::default();

        let mut info = ConstraintInfo::default();
        data.get_constraint_info(&mut info);

        let mut stream = SchemaStream::new();
        data.build_jacobian(&input(&s, &a, &b), &mut stream);

        assert_eq!(stream.len(), 128);
        assert_eq!(
            stream.get::<StablePulleySchema>(0).get_type(),
            SchemaType::StablePulley
        );
        // The info predicts Pulley1D (96) plus the StablePulley delta (64).
        assert!(
            stream.len()
                <= info.info.size_of_schemas as usize + info.extra_schema_size.max(0) as usize
        );

        let schema = stream.get::<StablePulleySchema>(0);
        assert_xyz_close(&schema.fixed_pivot_a_diff_a_in_world, [0.0, 0.0, 0.0]);
        assert_xyz_close(&schema.fixed_pivot_b_diff_a_in_world, [0.0, 0.0, 0.0]);
        // Default error: |0| + |0| * 1 − 0.
        assert_eq!(schema.local_arm_b.w, 0.0);
        assert_eq!(schema.com_b_diff_a_in_world.w, 1.0);
    }

    #[test]
    fn translations_and_pivots_drive_the_arms_and_scalars() {
        let s = settings();
        // body_a.com is the shifted origin (pA − comA), distinct from the
        // absolute COM A passed in `com_a_in_world`.
        let a = body([1.0, 1.0, 1.0, 2.0], [2.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 2.0, 0.0]);
        let mut data = PulleyConstraintData::default();
        data.atoms.translations = SetLocalTranslationsAtom {
            translation_a: v(2.0, 0.0, 0.0),
            translation_b: v(0.0, 0.0, 3.0),
            ..SetLocalTranslationsAtom::default()
        };
        data.atoms.pulley.fixed_pivot_a_in_world = v(8.0, 0.0, 0.0);
        data.atoms.pulley.fixed_pivot_b_in_world = v(1.0, 4.0, 3.0);
        data.set_rope_length(5.0);
        data.set_leverage_on_body_b(2.0);

        let inp = BuildInput {
            com_a_in_world: v(1.0, 0.0, 0.0),
            ..input(&s, &a, &b)
        };
        let mut stream = SchemaStream::new();
        data.build_jacobian(&inp, &mut stream);
        assert_eq!(stream.len(), 128);
        let schema = stream.get::<StablePulleySchema>(0);

        // Fixed pivots are world coordinates minus absolute COM A (1,0,0),
        // not minus body_a.com (the (2,0,0) shifted origin).
        assert_xyz_close(&schema.fixed_pivot_a_diff_a_in_world, [7.0, 0.0, 0.0]);
        assert_xyz_close(&schema.fixed_pivot_b_diff_a_in_world, [0.0, 4.0, 3.0]);
        assert_xyz_close(&schema.com_b_diff_a_in_world, [0.0, 2.0, 0.0]);

        // SetLocalTranslations: vArmA sits at translation A + body_a shift;
        // vArmB at translation B (comB cancels).
        assert_xyz_close(&schema.local_arm_a, [4.0, 0.0, 0.0]);
        assert_xyz_close(&schema.local_arm_b, [0.0, 0.0, 3.0]);

        // error = |[3,0,0]| + |[0,-2,0]| * 2 − 5 = 2.
        assert!((schema.local_arm_b.w - 2.0).abs() < 1e-5);
        // Scalar lanes: leverage, erp × error, damping, rope, error.
        assert!((schema.com_b_diff_a_in_world.w - 2.0).abs() < 1e-6);
        assert!((schema.fixed_pivot_a_diff_a_in_world.w - 2.0 * 60.0 * 0.8).abs() < 1e-4);
        assert!((schema.fixed_pivot_b_diff_a_in_world.w - 0.9).abs() < 1e-6);
        assert!((schema.local_arm_a.w - 5.0).abs() < 1e-6);
    }

    #[test]
    fn local_arms_rotate_and_factors_scale_erp_and_damping() {
        let s = settings();
        let half_sqrt2 = core::f32::consts::FRAC_1_SQRT_2;
        let q = Quaternion {
            x: 0.0,
            y: 0.0,
            z: half_sqrt2,
            w: half_sqrt2,
        };
        let mut a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        a.core_from_world = Mat3::from_rotation_z(core::f32::consts::FRAC_PI_2);
        a.core_q_world = q;
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);

        let mut data = PulleyConstraintData::default();
        data.atoms.translations = SetLocalTranslationsAtom {
            translation_a: v(1.0, 0.0, 0.0),
            ..SetLocalTranslationsAtom::default()
        };
        data.atoms.pulley.tau_factor = 0.5;
        data.atoms.pulley.damping_factor = 2.0;

        let mut stream = SchemaStream::new();
        data.build_jacobian(&input(&s, &a, &b), &mut stream);
        let schema = stream.get::<StablePulleySchema>(0);

        // Rz(90°) turns the world arm (1,0,0) into (0,1,0); no normalization.
        assert_xyz_close(&schema.local_arm_a, [0.0, 1.0, 0.0]);
        assert_eq!(schema.core_q_world_a, q);
        // error = |−vArmA| = 1; erp = 1·60·0.8·0.5, damping = 0.9·2.
        assert!((schema.local_arm_b.w - 1.0).abs() < 1e-6);
        assert!((schema.fixed_pivot_a_diff_a_in_world.w - 24.0).abs() < 1e-4);
        assert!((schema.fixed_pivot_b_diff_a_in_world.w - 1.8).abs() < 1e-6);
    }
}
