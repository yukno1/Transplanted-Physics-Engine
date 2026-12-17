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

use crate::base_math::{Mat3, Vec3, Vec4};
use crate::phys_solver::constraint_atom::atom::{
    Atom, REAL_MAX, RotationMatrix3, SetLocalRotationsAtom, SetLocalTransformsAtom,
    SetLocalTranslationsAtom, Transform, Vector4,
};
use crate::phys_solver::constraint_atom::schema::SchemaStream;
use crate::phys_solver::constraint_atom::solver::body::AtomSolverBody;
use crate::phys_solver::constraint_atom::solver_info::AtomSolverSettings;

use super::lin::build_jacobian_from_lin_atom;
use super::stable::{
    Stabilization, build_jacobian_from_stiff_spring_atom, build_schema_from_ball_socket_atom,
    setup_stabilization_from_atom,
};

/// Everything a build needs besides the atoms themselves: the per-step settings,
/// the two bodies, and the *input* base transforms (world ← core, shifted by
/// body A's centre of mass). The running copies live in this walk.
pub struct BuildInput<'a> {
    pub settings: &'a AtomSolverSettings,
    pub body_a: &'a AtomSolverBody,
    pub body_b: &'a AtomSolverBody,
    pub base_a_diff_com_a: Transform,
    pub base_b_diff_com_a: Transform,
}

/// `hknpSolverBuildJacobianFromAtomsNotContact` — walk `atoms` and append one
/// schema per atom to `out`.
///
/// `shortcut: the whole slice is built, so the direct-solver tail is not split
/// off yet — add the atom-count limit when P4 wires the direct solver.`
pub fn build_jacobian_from_atoms(atoms: &[Atom], input: &BuildInput, out: &mut SchemaStream) {
    let mut base_a = input.base_a_diff_com_a;
    let mut base_b = input.base_b_diff_com_a;

    // `HK_QUADREAL_MAX` until a SetupStabilization atom overrides them.
    let mut max_angular_impulse = REAL_MAX;
    let mut max_linear_impulse = REAL_MAX;
    let mut arms = Stabilization::default();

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
            other => unimplemented!(
                "atom type {:?} has no Jacobian build path yet (P3c–P3f)",
                other.atom_type()
            ),
        }
    }
}

/// `setLocalTransform` — `baseOut.rotation = transform.rotation · baseIn.rotation`,
/// `baseOut.translation = baseIn.translation + transformTranslation`.
fn set_local_transform(base_in: &Transform, transform: &Transform, out: &mut Transform) {
    out.rotation = matmul(&transform.rotation, &base_in.rotation);
    out.translation = add(&base_in.translation, &transform.translation);
}

/// `setLocalTransformsFromAtom`.
fn set_local_transforms_from_atom(
    atom: &SetLocalTransformsAtom,
    input: &BuildInput,
    base_a: &mut Transform,
    base_b: &mut Transform,
) {
    set_local_transform(&input.base_a_diff_com_a, &atom.transform_a, base_a);
    set_local_transform(&input.base_b_diff_com_a, &atom.transform_b, base_b);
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

fn xyz(v: &Vector4) -> Vec3 {
    Vec3::new(v.x, v.y, v.z)
}

fn from_xyz(v: Vec3, w: f32) -> Vector4 {
    Vector4 {
        x: v.x,
        y: v.y,
        z: v.z,
        w,
    }
}

/// `base_math::Vec4` (body COM) as an atom `Vector4`.
fn base_to_atom(v: &Vec4) -> Vector4 {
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

/// Column `index` (0..2) of a `RotationMatrix3` — the constrained axis.
pub(crate) fn column(rotation: &RotationMatrix3, index: u8) -> Vector4 {
    match index {
        0 => rotation.col0,
        1 => rotation.col1,
        _ => rotation.col2,
    }
}
