//! The atom-stream walk that dispatches each atom to its schema builder
//! (`hknpBuildJacobiansFromAtoms.cpp`).
//!
//! The loop keeps the state the "stabilized" atoms share — the two arms in
//! principle-axis space and the cached impulse limits — because a
//! `SetupStabilization` atom appears *before* the ball-socket / stiff-spring
//! atom that consumes it. Pivot atoms (`SetLocalTransforms`,
//! `SetLocalTranslations`, `SetLocalRotations`) rewrite the running base
//! transforms in place, exactly as the SDK's `baseADiffComA` /
//! `baseBDiffComA` references do.

use crate::base_math::{Mat3, Vec4};
use crate::phys_solver::constraint_atom::atom::{
    Atom, REAL_MAX, RotationMatrix3, SetLocalRotationsAtom, SetLocalTransformsAtom,
    SetLocalTranslationsAtom, Transform, Vector4,
};
use crate::phys_solver::constraint_atom::data::SolverResults;
use crate::phys_solver::constraint_atom::schema::{SchemaStream, ShiftSolverResultsPointerSchema};
use crate::phys_solver::constraint_atom::solver::body::AtomSolverBody;
use crate::phys_solver::constraint_atom::solver_info::AtomSolverSettings;

use super::angular::{
    build_jacobian_from_2d_ang_atom, build_jacobian_from_3d_angular_atom,
    build_jacobian_from_ang_atom, build_jacobian_from_ang_friction_atom,
    build_jacobian_from_ang_limit_atom, build_jacobian_from_twist_limit_atom,
};
use super::limits::{
    build_jacobian_from_ang_deformable_atom, build_jacobian_from_cone_limit_atom,
    build_jacobian_from_elliptical_limit_atom, build_jacobian_from_lin_deformable_atom,
};
use super::lin::build_jacobian_from_lin_atom;
use super::stable::{
    Stabilization, build_jacobian_from_stiff_spring_atom, build_schema_from_ball_socket_atom,
    setup_stabilization_from_atom,
};
use super::{from_xyz, xyz};

/// Everything a build needs besides the atoms themselves: the per-step settings,
/// the two bodies, and the *input* base transforms (world ← core rotations).
/// The shifted translations come from each body's `com` (the SDK's
/// `in.m_body*PositionDiffComA`). The running copies live in this walk.
pub struct BuildInput<'a> {
    pub settings: &'a AtomSolverSettings,
    pub body_a: &'a AtomSolverBody,
    pub body_b: &'a AtomSolverBody,
    pub base_a_diff_com_a: Transform,
    pub base_b_diff_com_a: Transform,
    /// The constraint's runtime solver results starting at atom 0, or `None`
    /// for a fresh/absent runtime. When `Some`, the slice must cover every
    /// atom's `num_solver_results()` (bounds are checked while building).
    pub runtime: Option<&'a [SolverResults]>,
}

/// `hknpSolverBuildJacobianFromAtomsNotContact` — walk `atoms` and append one
/// schema per atom to `out`.
///
/// `shortcut: the whole slice is built, so the direct-solver tail is not split
/// off yet — add the atom-count limit when P4 wires the direct solver.`
pub fn build_jacobian_from_atoms(atoms: &[Atom], input: &BuildInput, out: &mut SchemaStream) {
    let mut base_a = input.base_a_diff_com_a;
    base_a.translation = base_to_atom(&input.body_a.com);
    let mut base_b = input.base_b_diff_com_a;
    base_b.translation = base_to_atom(&input.body_b.com);

    // `HK_QUADREAL_MAX` until a SetupStabilization atom overrides them.
    let mut max_angular_impulse = REAL_MAX;
    let mut max_linear_impulse = REAL_MAX;
    let mut arms = Stabilization::default();
    let mut runtime_cursor = 0usize;

    for atom in atoms {
        match atom {
            Atom::SetLocalTransforms(a) => {
                set_local_transforms_from_atom(a, input, &mut base_a, &mut base_b)
            }
            Atom::SetLocalTranslations(a) => {
                set_local_translations_from_atom(a, input, &mut base_a, &mut base_b)
            }
            Atom::SetLocalRotations(a) => {
                set_local_rotations_from_atom(a, input, &mut base_a, &mut base_b)
            }
            Atom::SetupStabilization(a) => {
                arms = setup_stabilization_from_atom(a, &base_a, &base_b, input);
                max_angular_impulse = arms.max_angular_impulse;
                max_linear_impulse = arms.max_linear_impulse;
            }
            Atom::BallSocket(a) => build_schema_from_ball_socket_atom(
                a,
                &base_a,
                &base_b,
                input,
                &arms,
                max_angular_impulse,
                max_linear_impulse,
                out,
            ),
            Atom::StiffSpring(a) => build_jacobian_from_stiff_spring_atom(
                a,
                &base_a,
                &base_b,
                input,
                &arms,
                max_angular_impulse,
                max_linear_impulse,
                out,
            ),
            Atom::Lin(a) => build_jacobian_from_lin_atom(a, &base_a, &base_b, input, out),
            Atom::TwoDAngular(a) => {
                build_jacobian_from_2d_ang_atom(a, &base_a, &base_b, input, out)
            }
            Atom::Ang(a) => build_jacobian_from_ang_atom(a, &base_a, &base_b, input, out),
            Atom::AngLimit(a) => {
                build_jacobian_from_ang_limit_atom(a, &base_a, &base_b, input, runtime_cursor, out)
            }
            Atom::TwistLimit(a) => {
                build_jacobian_from_twist_limit_atom(a, &base_a, &base_b, input, out)
            }
            Atom::AngFriction(a) => build_jacobian_from_ang_friction_atom(
                a,
                &base_a,
                &base_b,
                input,
                runtime_cursor,
                out,
            ),
            Atom::ThreeDAngular(a) => build_jacobian_from_3d_angular_atom(
                a,
                &base_a,
                &base_b,
                input,
                max_angular_impulse,
                out,
            ),
            Atom::DeformableLin(a) => {
                build_jacobian_from_lin_deformable_atom(a, &base_a, &base_b, input, out)
            }
            Atom::DeformableAng(a) => {
                build_jacobian_from_ang_deformable_atom(a, &base_a, &base_b, input, out)
            }
            Atom::EllipticalLimit(a) => {
                build_jacobian_from_elliptical_limit_atom(a, &base_a, &base_b, input, out)
            }
            Atom::ConeLimit(a) => {
                build_jacobian_from_cone_limit_atom(a, &base_a, &base_b, input, out)
            }
            other => unimplemented!(
                "atom type {:?} has no Jacobian build path yet (P3e–P3f)",
                other.atom_type()
            ),
        }
        runtime_cursor += atom.num_solver_results() as usize;
    }
}

/// `setLocalTransform(atomTransform, inputTransform, bodyPositionDiffComA)` —
/// `baseOut.rotation = input.rotation · atom.rotation`,
/// `baseOut.translation = input.rotation · atom.translation + bodyPositionDiffComA`.
fn set_local_transform(
    base_in: &Transform,
    transform: &Transform,
    body_diff_com_a: &Vector4,
    out: &mut Transform,
) {
    out.rotation = matmul(&base_in.rotation, &transform.rotation);
    let rotated_translation = rotate(&base_in.rotation, &transform.translation);
    out.translation = add(&rotated_translation, body_diff_com_a);
}

/// `setLocalTransformsFromAtom`.
fn set_local_transforms_from_atom(
    atom: &SetLocalTransformsAtom,
    input: &BuildInput,
    base_a: &mut Transform,
    base_b: &mut Transform,
) {
    let shift_a = base_to_atom(&input.body_a.com);
    let shift_b = base_to_atom(&input.body_b.com);
    set_local_transform(
        &input.base_a_diff_com_a,
        &atom.transform_a,
        &shift_a,
        base_a,
    );
    set_local_transform(
        &input.base_b_diff_com_a,
        &atom.transform_b,
        &shift_b,
        base_b,
    );
}

/// `setLocalTranslationsFromAtom` — rotates the two stored pivots by the
/// *input* transforms and adds the body A shift.
fn set_local_translations_from_atom(
    atom: &SetLocalTranslationsAtom,
    input: &BuildInput,
    base_a: &mut Transform,
    base_b: &mut Transform,
) {
    let pivot_a = rotate(&input.base_a_diff_com_a.rotation, &atom.translation_a);
    let pivot_b = rotate(&input.base_b_diff_com_a.rotation, &atom.translation_b);
    base_a.translation = add(&pivot_a, &base_to_atom(&input.body_a.com));
    base_b.translation = add(&pivot_b, &base_to_atom(&input.body_b.com));
}

/// `setLocalRotationsFromAtom`.
fn set_local_rotations_from_atom(
    atom: &SetLocalRotationsAtom,
    input: &BuildInput,
    base_a: &mut Transform,
    base_b: &mut Transform,
) {
    base_a.rotation = matmul(&input.base_a_diff_com_a.rotation, &atom.rotation_a);
    base_b.rotation = matmul(&input.base_b_diff_com_a.rotation, &atom.rotation_b);
}

/// `base_math::Vec4` (body COM) as an atom `Vector4`.
pub(crate) fn base_to_atom(v: &Vec4) -> Vector4 {
    Vector4 {
        x: v.x,
        y: v.y,
        z: v.z,
        w: v.w,
    }
}

fn add(a: &Vector4, b: &Vector4) -> Vector4 {
    from_xyz(xyz(a) + xyz(b), a.w + b.w)
}

/// `hkMatrix3 · hkMatrix3` on the column-major layout.
fn matmul(a: &RotationMatrix3, b: &RotationMatrix3) -> RotationMatrix3 {
    let mat = Mat3::from_cols(xyz(&a.col0), xyz(&a.col1), xyz(&a.col2));
    let out = mat * Mat3::from_cols(xyz(&b.col0), xyz(&b.col1), xyz(&b.col2));
    RotationMatrix3 {
        col0: from_xyz(out.x_axis, 0.0),
        col1: from_xyz(out.y_axis, 0.0),
        col2: from_xyz(out.z_axis, 0.0),
    }
}

/// `hkVector4Util::rotatePoints(rotation, vector)` — one vector, xyz only.
fn rotate(rotation: &RotationMatrix3, v: &Vector4) -> Vector4 {
    let mat = Mat3::from_cols(
        xyz(&rotation.col0),
        xyz(&rotation.col1),
        xyz(&rotation.col2),
    );
    from_xyz(mat * xyz(v), v.w)
}

/// `hkSkipSolverResults(n, out)` — one `ShiftSolverResultsPointer` schema.
pub(crate) fn skip_solver_results(num_solver_results_to_skip: u8, out: &mut SchemaStream) {
    let mut skip = ShiftSolverResultsPointerSchema::default();
    skip.init_shift_solver_results_pointer(num_solver_results_to_skip);
    out.push(&skip);
}

/// Column `index` (0..2) of a `RotationMatrix3` — the constrained axis.
pub(crate) fn column(rotation: &RotationMatrix3, index: u8) -> Vector4 {
    match index {
        0 => rotation.col0,
        1 => rotation.col1,
        _ => rotation.col2,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rot(cols: [Vector4; 3]) -> RotationMatrix3 {
        RotationMatrix3 {
            col0: cols[0],
            col1: cols[1],
            col2: cols[2],
        }
    }

    fn v(x: f32, y: f32, z: f32) -> Vector4 {
        Vector4 { x, y, z, w: 0.0 }
    }

    #[test]
    fn set_local_transform_uses_input_rotation_and_rotates_the_atom_translation() {
        // Input Rx(90°); atom Rz(90°) with translation (0, 1, 0).
        let input = Transform {
            rotation: rot([v(1.0, 0.0, 0.0), v(0.0, 0.0, 1.0), v(0.0, -1.0, 0.0)]),
            translation: v(9.0, 9.0, 9.0),
        };
        let atom = Transform {
            rotation: rot([v(0.0, 1.0, 0.0), v(-1.0, 0.0, 0.0), v(0.0, 0.0, 1.0)]),
            translation: v(0.0, 1.0, 0.0),
        };
        let shift = v(0.0, 4.0, 0.0);
        let mut out = Transform::IDENTITY;
        set_local_transform(&input, &atom, &shift, &mut out);

        // Expected rotation = input · atom (columns below), not atom · input.
        let expected = matmul(&input.rotation, &atom.rotation);
        for (got, want) in [
            (&out.rotation.col0, &expected.col0),
            (&out.rotation.col1, &expected.col1),
            (&out.rotation.col2, &expected.col2),
        ] {
            assert!((got.x - want.x).abs() < 1e-6);
            assert!((got.y - want.y).abs() < 1e-6);
            assert!((got.z - want.z).abs() < 1e-6);
        }
        // Input rotation maps the atom's (0, 1, 0) to (0, 0, 1), then add the
        // body's shifted position (not the input transform's translation).
        assert!((out.translation.x - 0.0).abs() < 1e-6);
        assert!((out.translation.y - 4.0).abs() < 1e-6);
        assert!((out.translation.z - 1.0).abs() < 1e-6);
    }
}
