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

use core::cell::Cell;

use crate::base_math::{Mat3, Vec4};
use crate::phys_solver::constraint_atom::atom::{
    Atom, REAL_MAX, RotationMatrix3, SetLocalRotationsAtom, SetLocalTransformsAtom,
    SetLocalTranslationsAtom, Transform, Vector4,
};
use crate::phys_solver::constraint_atom::data::{ConstraintData, SolverResults};
use crate::phys_solver::constraint_atom::motor::ConstraintMotor;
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
use super::lin::{
    build_jacobian_from_lin_atom, build_jacobian_from_lin_friction_atom,
    build_jacobian_from_lin_limit_atom,
};
use super::motors::{
    build_jacobian_from_ang_motor_atom, build_jacobian_from_lin_motor_atom,
    build_jacobian_from_ragdoll_motor_atom,
};
use super::pulley::build_jacobian_from_pulley_atom;
use super::single::build_single_constraint_direct_solver_schema;
use super::special::{
    build_jacobian_from_cog_wheel_atom, build_jacobian_from_rack_and_pinion_atom,
};
use super::stable::{
    Stabilization, build_jacobian_from_stiff_spring_atom, build_schema_from_ball_socket_atom,
    setup_stabilization_from_atom,
};
use super::{from_xyz, xyz};

/// One constraint instance's runtime buffer (`out.m_instanceRuntime` in the
/// SDK): the solver results array followed by the family's motor caches, laid
/// out like the SDK `Runtime` structs. The byte offsets stored in motor atoms
/// (`initialized_offset`, `previous_target*_offset`, ...) index this buffer,
/// starting at the first solver result.
///
/// The bytes live in [`Cell`]s so the builders can read and update the cache
/// through the shared `&BuildInput`, mirroring the SDK's `hknpConstraintQueryOut`.
///
/// The view also carries the constraint's direct-solver atom-count limit
/// (`num_non_direct_atoms`, mirroring `hknpConstraint::getNumNonDirectSolverAtoms`).
/// This rides on the runtime view rather than [`BuildInput`] because [`BuildInput`]
/// is constructed with full struct literals in `data/*` (a do-not-touch boundary);
/// [`InstanceRuntime`] is only ever built through [`InstanceRuntime::new`], so a
/// new field here defaults safely for every existing call site. `new` seeds the
/// SDK's "no direct solving" sentinel ([`ATOM_COUNT_NO_DIRECT`]); the real setup
/// path overrides it through [`InstanceRuntime::with_num_non_direct_atoms`].
#[derive(Clone, Copy)]
pub struct InstanceRuntime<'a> {
    bytes: &'a [Cell<u8>],
    num_non_direct_atoms: usize,
}

/// The C++ `getNumNonDirectSolverAtoms()` sentinel for "the direct solver is
/// off": `255` means every atom is solved by its own schema (no atom stream is
/// ever 255 atoms long here), so the dispatch walk never truncates.
pub const ATOM_COUNT_NO_DIRECT: usize = 255;

impl<'a> InstanceRuntime<'a> {
    pub fn new(bytes: &'a [Cell<u8>]) -> Self {
        Self {
            bytes,
            num_non_direct_atoms: ATOM_COUNT_NO_DIRECT,
        }
    }

    /// Sets the direct-solver atom-count limit (the number of leading atoms the
    /// per-atom builders handle before the single-constraint direct-solver tail
    /// takes the rest). Builder-style so the real setup path can chain it onto
    /// [`AtomRuntime::view`](crate::phys_solver::constraint_atom::AtomRuntime::view).
    pub fn with_num_non_direct_atoms(mut self, n: usize) -> Self {
        self.num_non_direct_atoms = n;
        self
    }

    /// The direct-solver atom-count limit
    /// (`hknpConstraint::getNumNonDirectSolverAtoms`).
    pub fn num_non_direct_atoms(&self) -> usize {
        self.num_non_direct_atoms
    }

    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// `hknpSolverResults` at result slot `index` (8 bytes), or `None` when the
    /// buffer is too short.
    pub fn solver_results(&self, index: usize) -> Option<SolverResults> {
        let offset = index.checked_mul(core::mem::size_of::<SolverResults>())?;
        if offset.checked_add(core::mem::size_of::<SolverResults>())? > self.bytes.len() {
            return None;
        }
        Some(SolverResults {
            impulse_applied: self.read_f32(offset),
            internal_solver_data: self.read_f32(offset + 4),
        })
    }

    /// Writes one `hknpSolverResults` slot; panics when out of bounds.
    pub fn set_solver_results(&self, index: usize, results: SolverResults) {
        let offset = index * core::mem::size_of::<SolverResults>();
        assert!(
            offset + core::mem::size_of::<SolverResults>() <= self.bytes.len(),
            "instance runtime offset {offset} out of bounds (len {})",
            self.bytes.len()
        );
        self.write_f32(offset, results.impulse_applied);
        self.write_f32(offset + 4, results.internal_solver_data);
    }

    pub fn read_u8(&self, offset: usize) -> u8 {
        self.cell(offset).get()
    }

    pub fn write_u8(&self, offset: usize, value: u8) {
        self.cell(offset).set(value);
    }

    pub fn read_f32(&self, offset: usize) -> f32 {
        let mut bytes = [0u8; 4];
        for (i, byte) in bytes.iter_mut().enumerate() {
            *byte = self.read_u8(offset + i);
        }
        f32::from_ne_bytes(bytes)
    }

    pub fn write_f32(&self, offset: usize, value: f32) {
        let bytes = value.to_ne_bytes();
        for (i, byte) in bytes.into_iter().enumerate() {
            self.write_u8(offset + i, byte);
        }
    }

    pub fn read_i32(&self, offset: usize) -> i32 {
        let mut bytes = [0u8; 4];
        for (i, byte) in bytes.iter_mut().enumerate() {
            *byte = self.read_u8(offset + i);
        }
        i32::from_ne_bytes(bytes)
    }

    pub fn write_i32(&self, offset: usize, value: i32) {
        let bytes = value.to_ne_bytes();
        for (i, byte) in bytes.into_iter().enumerate() {
            self.write_u8(offset + i, byte);
        }
    }

    fn cell(&self, offset: usize) -> &Cell<u8> {
        self.bytes.get(offset).unwrap_or_else(|| {
            panic!(
                "instance runtime offset {offset} out of bounds (len {})",
                self.bytes.len()
            )
        })
    }
}

/// Motor objects the walk binds to motor atoms. The atoms' `motor` / `motors`
/// fields are layout-only `PtrSlot`s in the Rust port; the owning constraint
/// data supplies the real references here (the SDK reaches them through the
/// atom pointers).
#[derive(Clone, Copy, Default)]
pub struct BoundMotors<'a> {
    /// `LinMotor` atoms, indexed by the atom's `motor_axis`.
    pub lin: [Option<&'a dyn ConstraintMotor>; 3],
    /// The `AngMotor` atom's motor.
    pub ang: Option<&'a dyn ConstraintMotor>,
    /// The `RagdollMotor` atom's three motors (slot 0 is also the SLERP motor).
    pub ragdoll: [Option<&'a dyn ConstraintMotor>; 3],
}

/// Everything a build needs besides the atoms themselves: the per-step settings,
/// the two bodies, and the *input* base transforms (world ← core rotations).
/// The shifted translations come from each body's `com` (the SDK's
/// `in.m_body*PositionDiffComA`). The running copies live in this walk.
#[derive(Clone, Copy)]
pub struct BuildInput<'a> {
    pub settings: &'a AtomSolverSettings,
    pub body_a: &'a AtomSolverBody,
    pub body_b: &'a AtomSolverBody,
    pub base_a_diff_com_a: Transform,
    pub base_b_diff_com_a: Transform,
    /// The constraint instance's runtime buffer (solver results + motor
    /// caches), or `None` for a fresh build without runtime state. When
    /// `Some`, solver results are read at the per-atom result cursor; motor
    /// builders read and write the cache bytes at the atom's offsets.
    pub runtime: Option<InstanceRuntime<'a>>,
    /// Motor objects bound for this build.
    pub motors: BoundMotors<'a>,
    /// Absolute world-space COM of body A (`in.m_comA` in the SDK). Legacy
    /// atoms with absolute world coordinates (the pulley pivots) subtract it
    /// to enter shifted coordinates; all other builders use `body_*.com`.
    pub com_a_in_world: Vector4,
    /// Bridge callback target (`hknpBridgeConstraintAtom::m_constraintData`);
    /// the family owning an `Atom::Bridge` binds its data here.
    pub bridge: Option<&'a dyn ConstraintData>,
}

/// `hknpSolverBuildJacobianFromAtomsNotContact` — walk `atoms` and append the
/// schemas they need to `out`.
///
/// The walk stops after the constraint's direct-solver atom-count limit
/// (`input.runtime.num_non_direct_atoms`, mirroring C++
/// `atomCountLimit = constraint ? constraint->getNumNonDirectSolverAtoms() : 255`);
/// the atoms the limit leaves over are packed into ONE schema-31 direct-solver
/// tail by `build_single_constraint_direct_solver_schema` (C++
/// `hknpBuildJacobiansFromAtoms.cpp:74` + the `currentAtom < atomsEnd` branch).
/// When the direct solver is off the limit is [`ATOM_COUNT_NO_DIRECT`] (255),
/// which exceeds every atom stream here, so the whole slice is built as before.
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

    // `atomCountLimit` — the leading atoms each keep their own schema; the rest
    // is the direct-solver tail. No runtime (a fresh test build) means no
    // direct solving, so every atom is walked.
    let atom_count_limit = input
        .runtime
        .map_or(ATOM_COUNT_NO_DIRECT, |r| r.num_non_direct_atoms())
        .min(atoms.len());

    for atom in &atoms[..atom_count_limit] {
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
            Atom::LinLimit(a) => {
                build_jacobian_from_lin_limit_atom(a, &base_a, &base_b, input, out)
            }
            Atom::LinFriction(a) => build_jacobian_from_lin_friction_atom(
                a,
                &base_a,
                &base_b,
                input,
                runtime_cursor,
                out,
            ),
            Atom::LinMotor(a) => {
                build_jacobian_from_lin_motor_atom(a, &base_a, &base_b, input, runtime_cursor, out)
            }
            Atom::AngMotor(a) => {
                build_jacobian_from_ang_motor_atom(a, &base_a, &base_b, input, runtime_cursor, out)
            }
            Atom::RagdollMotor(a) => build_jacobian_from_ragdoll_motor_atom(
                a,
                &base_a,
                &base_b,
                input,
                runtime_cursor,
                out,
            ),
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
            Atom::Pulley(a) => build_jacobian_from_pulley_atom(a, &base_a, &base_b, input, out),
            Atom::RackAndPinion(a) => {
                build_jacobian_from_rack_and_pinion_atom(a, &base_a, &base_b, input, out)
            }
            Atom::CogWheel(a) => {
                build_jacobian_from_cog_wheel_atom(a, &base_a, &base_b, input, out)
            }
            Atom::Bridge(a) => {
                let data = input.bridge.unwrap_or_else(|| {
                    panic!(
                        "bridge atom has no bound constraint data (num_solver_results {})",
                        a.num_solver_results
                    )
                });
                data.build_jacobian(input, out);
            }
            other => unimplemented!(
                "atom type {:?} has no Jacobian build path",
                other.atom_type()
            ),
        }
        runtime_cursor += atom.num_solver_results() as usize;
    }

    // `if (currentAtom < atomsEnd)` — the direct solver handles the atoms the
    // count limit left over, packing them into one schema-31 tail. The tail
    // advances the runtime cursor by its six reserved result slots (cursor
    // only; no tail result memory is written during build — R2 / plan #18).
    if atom_count_limit < atoms.len() {
        build_single_constraint_direct_solver_schema(
            &atoms[atom_count_limit..],
            &base_a,
            &base_b,
            input,
            &arms,
            max_linear_impulse,
            max_angular_impulse,
            runtime_cursor,
            out,
        );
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

pub(crate) fn add(a: &Vector4, b: &Vector4) -> Vector4 {
    from_xyz(xyz(a) + xyz(b), a.w + b.w)
}

/// `hkMatrix3 · hkMatrix3` on the column-major layout.
pub(crate) fn matmul(a: &RotationMatrix3, b: &RotationMatrix3) -> RotationMatrix3 {
    let mat = Mat3::from_cols(xyz(&a.col0), xyz(&a.col1), xyz(&a.col2));
    let out = mat * Mat3::from_cols(xyz(&b.col0), xyz(&b.col1), xyz(&b.col2));
    RotationMatrix3 {
        col0: from_xyz(out.x_axis, 0.0),
        col1: from_xyz(out.y_axis, 0.0),
        col2: from_xyz(out.z_axis, 0.0),
    }
}

/// `hkVector4Util::rotatePoints(rotation, vector)` — one vector, xyz only.
pub(crate) fn rotate(rotation: &RotationMatrix3, v: &Vector4) -> Vector4 {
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
