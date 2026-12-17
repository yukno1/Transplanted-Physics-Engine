//! Linear / bilateral schema build (`hknp1dBilateralConstraintBuildJacobian.cpp`).
//!
//! P3b covers the plain linear row (schema 4/5/6): the point-to-plane family's
//! `Lin` atom. The linear limit (7) and linear friction (8) rows land with
//! their families in P3c/P3f.

use crate::phys_solver::constraint_atom::atom::{BodySpaceIndex, LinAtom, Transform, Vector4};
use crate::phys_solver::constraint_atom::schema::{
    BilateralUserTau1DSchema, OneLinTwoAngJacobian, SchemaStream, build_linear_jacobian,
};

use super::dispatch::{BuildInput, column};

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

fn sub(a: &Vector4, b: &Vector4) -> Vector4 {
    Vector4 {
        x: a.x - b.x,
        y: a.y - b.y,
        z: a.z - b.z,
        w: a.w - b.w,
    }
}
