//! Linear / bilateral schema build (`hknp1dBilateralConstraintBuildJacobian.cpp`).
//!
//! Covers the plain linear row (schema 4/5/6, the point-to-plane family's
//! `Lin` atom), the linear limit (schema 7) and linear friction (schema 8)
//! used by Prismatic (P3e) and the wheel/clearance/point-to-path families.

use crate::phys_solver::constraint_atom::atom::{
    BodySpaceIndex, ConstraintAtom, LinAtom, LinFrictionAtom, LinLimitAtom, Transform,
};
use crate::phys_solver::constraint_atom::schema::{
    BilateralUserTau1DSchema, Friction1DSchema, LinearLimits1DSchema, OneLinTwoAngJacobian,
    SchemaStream, build_linear_and_rhs, build_linear_jacobian,
};

use super::dispatch::{BuildInput, column, skip_solver_results};
use super::sub;

/// `buildJacobianFromLinAtom` → `hknp1dLinearBilateralConstraintUserTauBuildJacobian`.
pub(crate) fn build_jacobian_from_lin_atom(
    atom: &LinAtom,
    base_a: &Transform,
    base_b: &Transform,
    input: &BuildInput,
    out: &mut SchemaStream,
) {
    let pivot_a = base_a.translation;
    let pivot_b = base_b.translation;
    let constrained_dof = column(
        if atom.body_space_index == BodySpaceIndex::BodyB {
            &base_b.rotation
        } else {
            &base_a.rotation
        },
        atom.axis_index,
    );

    // The user-tau variant builds with unit damping and applies the real
    // damping through the schema's own field.
    let mut jac = OneLinTwoAngJacobian::ZERO;
    let pivot = if atom.body_space_index == BodySpaceIndex::BodyB {
        pivot_a
    } else {
        pivot_b
    };
    build_linear_jacobian(
        input.body_a,
        input.body_b,
        pivot,
        constrained_dof,
        1.0,
        &mut jac,
    );

    let diff = sub(&pivot_b, &pivot_a);
    let along =
        diff.x * constrained_dof.x + diff.y * constrained_dof.y + diff.z * constrained_dof.z;
    jac.set_rhs(along * input.settings.sub_step_inv_delta_time);

    let mut schema = BilateralUserTau1DSchema::default();
    schema.init_1d_bilateral_user_tau(
        jac,
        input.settings.tau * atom.tau_factor,
        input.settings.damping * atom.damping_factor,
    );
    out.push(&schema);
}

/// `buildJacobianFromLinLimitAtom` → `hknp1dLinearLimitBuildJacobian` —
/// schema 7.
pub(crate) fn build_jacobian_from_lin_limit_atom(
    atom: &LinLimitAtom,
    base_a: &Transform,
    base_b: &Transform,
    input: &BuildInput,
    out: &mut SchemaStream,
) {
    let pivot_a = base_a.translation;
    let pivot_b = base_b.translation;
    let constrained_dof = column(
        if atom.body_space_index == BodySpaceIndex::BodyB {
            &base_b.rotation
        } else {
            &base_a.rotation
        },
        atom.axis_index,
    );

    let mut jac = OneLinTwoAngJacobian::ZERO;
    build_linear_and_rhs(
        input.body_a,
        input.body_b,
        pivot_a,
        pivot_b,
        constrained_dof,
        input.settings.sub_step_inv_delta_time,
        input.settings.damping,
        &mut jac,
    );

    let f = -input.settings.sub_step_inv_delta_time;
    let min_rhs = atom.min * f;
    let max_rhs = atom.max * f;
    let (tau, damping) = atom.stiffness.converted_tau_damping_values(
        input.settings.tau,
        input.settings.damping,
        jac.eff_mass(),
        input.settings.sub_step_delta_time,
    );

    let mut schema = LinearLimits1DSchema::default();
    schema.init_1d_linear_limits(jac, min_rhs, max_rhs, tau, damping);
    out.push(&schema);
}

/// `buildJacobianFromLinFrictionAtom` → `_1dLinearFrictionBuildJacobian` —
/// schema 8, or a skipped result pair when disabled or unforced.
pub(crate) fn build_jacobian_from_lin_friction_atom(
    atom: &LinFrictionAtom,
    base_a: &Transform,
    base_b: &Transform,
    input: &BuildInput,
    runtime_cursor: usize,
    out: &mut SchemaStream,
) {
    if atom.is_enabled == 0 || atom.max_friction_force <= 0.0 {
        skip_solver_results(atom.num_solver_results() as u8, out);
        return;
    }

    let pivot_diff_com_a = base_a.translation;
    let constrained_dof = column(&base_b.rotation, atom.friction_axis);
    let mut jac = OneLinTwoAngJacobian::ZERO;
    build_linear_jacobian(
        input.body_a,
        input.body_b,
        pivot_diff_com_a,
        constrained_dof,
        input.settings.damping,
        &mut jac,
    );

    let internal = match input.runtime {
        Some(runtime) => {
            runtime
                .solver_results(runtime_cursor)
                .expect("instance runtime too short for LinFriction")
                .internal_solver_data
        }
        None => 0.0,
    };
    jac.set_rhs(internal * input.settings.rhs_factor);

    let max_impulse = atom.max_friction_force * input.settings.micro_step_delta_time;
    let mut schema = Friction1DSchema::default();
    schema.init_1d_friction(jac, max_impulse);
    out.push(&schema);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base_math::{Mat3, Vec4};
    use crate::phys_solver::constraint_atom::atom::{
        Atom, AtomStiffness, Quaternion, StiffnessKind, Vector4,
    };
    use crate::phys_solver::constraint_atom::data::SolverResults;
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

    fn body(inv: [f32; 4]) -> AtomSolverBody {
        AtomSolverBody {
            body_type: AtomSolverBodyType::RigidBody,
            gravity_factor: 1.0,
            inverse_inertia_mass: Vec4::new(inv[0], inv[1], inv[2], inv[3]),
            linear_velocity: Vec4::ZERO,
            angular_velocity: Vec4::ZERO,
            com: Vec4::ZERO,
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

    fn assert_close(got: f32, want: f32) {
        assert!((got - want).abs() < 1e-4, "got {got}, want {want}");
    }

    #[test]
    fn lin_limit_builds_the_limits_schema() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0]);
        let b = body([1.0, 1.0, 1.0, 3.0]);
        let inp = input(&s, &a, &b);
        let atom = LinLimitAtom {
            axis_index: 0,
            body_space_index: BodySpaceIndex::BodyB,
            min: -0.5,
            max: 0.25,
            ..LinLimitAtom::default()
        };
        let mut stream = SchemaStream::new();
        build_jacobian_from_atoms(&[Atom::LinLimit(atom)], &inp, &mut stream);
        assert_eq!(stream.len(), 64);
        let sc = stream.get::<LinearLimits1DSchema>(0);
        assert_eq!(sc.get_type(), SchemaType::LinearLimits1D);
        assert_close(sc.jac.linear.x, 1.0); // carries the set_type epsilon
        assert_eq!([sc.jac.linear.y, sc.jac.linear.z], [0.0, 0.0]);
        assert_eq!(sc.jac.rhs(), 0.0);
        // Zero pivots: diag = invMassA.w + invMassB.w = 5, effMass = 0.9/5.
        assert_close(sc.jac.eff_mass(), 0.9 / 5.0);
        assert_close(sc.min_rhs, 30.0);
        assert_close(sc.max_rhs, -15.0);
        assert_eq!(sc.tau, 0.8);
        assert_eq!(sc.damping, 0.9);

        // Spring-damper stiffness converts through the jacobian's eff mass.
        let spring = LinLimitAtom {
            stiffness: AtomStiffness {
                kind: StiffnessKind::SpringDamper,
                strength: 36.0,
                damping: 18.0,
                ..AtomStiffness::default()
            },
            ..atom
        };
        let mut stream = SchemaStream::new();
        build_jacobian_from_atoms(&[Atom::LinLimit(spring)], &inp, &mut stream);
        let sc = stream.get::<LinearLimits1DSchema>(0);
        let inv_eff_mass: f32 = 1.0 / (0.9 / 5.0);
        assert_close(sc.tau, (inv_eff_mass * 36.0 / 3600.0).clamp(0.0, 1.0));
        assert_close(sc.damping, (inv_eff_mass * 18.0 / 60.0).clamp(0.0, 1.0));
    }

    #[test]
    fn lin_friction_builds_a_schema_or_skips_two_results() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0]);
        let b = body([1.0, 1.0, 1.0, 3.0]);
        let atom = LinFrictionAtom {
            is_enabled: 1,
            friction_axis: 0,
            max_friction_force: 120.0,
            ..LinFrictionAtom::default()
        };

        // No runtime: the internal solver data reads as zero.
        let mut stream = SchemaStream::new();
        build_jacobian_from_atoms(&[Atom::LinFriction(atom)], &input(&s, &a, &b), &mut stream);
        assert_eq!(stream.len(), 64);
        let sc = stream.get::<Friction1DSchema>(0);
        assert_eq!(sc.get_type(), SchemaType::Friction1D);
        assert_close(sc.jac.linear.x, 1.0); // carries the set_type epsilon
        assert_eq!([sc.jac.linear.y, sc.jac.linear.z], [0.0, 0.0]);
        // buildLinearJacobian runs with the solver damping: 0.9/5.
        assert_close(sc.jac.eff_mass(), 0.9 / 5.0);
        assert_eq!(sc.jac.rhs(), 0.0);
        assert_close(sc.max_impulse, 120.0 / 240.0);

        // Runtime result supplies the rhs internal data * rhsFactor.
        let cells: Vec<Cell<u8>> = (0..16).map(|_| Cell::new(0)).collect();
        let runtime = InstanceRuntime::new(&cells);
        runtime.set_solver_results(
            0,
            SolverResults {
                impulse_applied: 0.0,
                internal_solver_data: 2.0,
            },
        );
        let inp = BuildInput {
            runtime: Some(runtime),
            ..input(&s, &a, &b)
        };
        let mut stream = SchemaStream::new();
        build_jacobian_from_atoms(&[Atom::LinFriction(atom)], &inp, &mut stream);
        assert_close(stream.get::<Friction1DSchema>(0).jac.rhs(), 2.0);

        // Zero force and disabled both skip two results.
        let unforced = LinFrictionAtom {
            max_friction_force: 0.0,
            ..atom
        };
        let mut stream = SchemaStream::new();
        build_jacobian_from_atoms(&[Atom::LinFriction(unforced)], &inp, &mut stream);
        assert_eq!(stream.len(), 16);
        assert_eq!(
            stream
                .get::<ShiftSolverResultsPointerSchema>(0)
                .num_solver_results_to_skip,
            2
        );

        let disabled = LinFrictionAtom {
            is_enabled: 0,
            ..atom
        };
        let mut stream = SchemaStream::new();
        build_jacobian_from_atoms(&[Atom::LinFriction(disabled)], &inp, &mut stream);
        assert_eq!(stream.len(), 16);
        assert_eq!(
            stream
                .get::<ShiftSolverResultsPointerSchema>(0)
                .num_solver_results_to_skip,
            2
        );
    }
}
