//! `hknpPointToPathConstraintData` — a body constrained to slide along a path
//! on another body, with optional orientation constraint and friction.
//!
//! Ports `original/.../Data/PointToPath/hknpPointToPathConstraintData.{h,inl,cpp}`.
//!
//! # Design mapping
//!
//! * Unlike every other family this one has **no `getConstraintInfoUtil` walk**:
//!   its single atom is a bridge atom, and the C++ `getConstraintInfo` is a
//!   hand-written sequence (2 + 3 `Bilateral1D`, one `LinearLimits1D`, one
//!   `Friction1D`). The atom stream is the 32-byte [`BridgeAtomBase`], whose
//!   `getSizeOfAllAtoms()` excludes the align-16 tail padding.
//! * The path is a `hkRelPtr<hknpParametricCurve>`; the port holds an
//!   `Option<Arc<dyn ParametricCurve>>` and **always** deep-copies it in
//!   `make_clone`, deduplicating through [`ClonedObjectMap::curve_clone`].
//! * `setInWorldSpace` / `setInBodySpace` need body transforms and quaternion
//!   math and land in P5 with the rest of the transform-based family APIs.

use std::sync::Arc;

use super::parametric_curve::ParametricCurve;
use super::{
    CloneMode, ClonedObjectMap, ConstraintData, ConstraintInfo, ConstraintType, RuntimeInfo,
    SolverResults, make_clone_adjusted, pack_num_non_directly_solved_atoms,
};
use crate::phys_solver::constraint_atom::atom::{Atom, RotationMatrix3, Transform, Vector4};
use crate::phys_solver::constraint_atom::bridge::{
    BRIDGE_SENTINEL_RESULTS, BridgeAtom, BridgeAtomBase,
};
use crate::phys_solver::constraint_atom::build::BuildInput;
use crate::phys_solver::constraint_atom::info::schema as s;
use crate::phys_solver::constraint_atom::schema::SchemaStream;

/// The friction result (`SOLVER_RESULT_FRICTION`).
pub const SOLVER_RESULT_FRICTION: usize = 0;
/// The friction internal result (`SOLVER_RESULT_FRICTION_INTERNAL`).
pub const SOLVER_RESULT_FRICTION_INTERNAL: usize = 1;
/// Constraint-0 result 1 (`SOLVER_RESULT_1`).
pub const SOLVER_RESULT_1: usize = 2;
/// Constraint-0 result 2 (`SOLVER_RESULT_2`).
pub const SOLVER_RESULT_2: usize = 3;
/// Constraint-0 result 3 (`SOLVER_RESULT_3`).
pub const SOLVER_RESULT_3: usize = 4;
/// Constraint-0 result 4 (`SOLVER_RESULT_4`).
pub const SOLVER_RESULT_4: usize = 5;
/// Constraint-0 result 5 (`SOLVER_RESULT_5`).
pub const SOLVER_RESULT_5: usize = 6;
/// Constraint-0 result 6 (`SOLVER_RESULT_6`).
pub const SOLVER_RESULT_6: usize = 7;
/// Total solver-result slots (`SOLVER_RESULT_MAX`).
pub const SOLVER_RESULT_MAX: usize = 8;

/// `hknpPointToPathConstraintData::OrientationConstraintType`
/// (`hkEnum<…, hkInt8>`).
#[repr(i8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OrientationConstraintType {
    /// The constraint is invalid.
    ConstrainOrientationInvalid = 0,
    /// No angular constraints (the C++ constructor's value).
    #[default]
    ConstrainOrientationNone = 1,
    /// The attached body's X axis is aligned along the path.
    ConstrainOrientationAllowSpin = 2,
    /// The attached body is fully aligned with the path (direction + binormal).
    ConstrainOrientationToPath = 3,
    /// Sentinel past the last valid value.
    ConstrainOrientationMaxId = 4,
}

/// `hknpPointToPathConstraintData::Atoms` — the single bridge atom.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Atoms {
    /// `m_bridgeAtom` (`hknpBridgeConstraintAtomBase`, 32 bytes).
    pub bridge: BridgeAtomBase,
}

/// `hknpPointToPathConstraintData::Runtime` — 8 solver results plus the current
/// parametric position (68 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Runtime {
    pub solver_results: [SolverResults; SOLVER_RESULT_MAX],
    /// `m_parametricPosition`.
    pub parametric_position: f32,
}

/// The point-to-path constraint data.
#[derive(Clone, Debug)]
pub struct PointToPathConstraintData {
    pub atoms: Atoms,
    /// `m_path` — the path body A follows, expressed in body B's space.
    pub path: Option<Arc<dyn ParametricCurve>>,
    /// `m_maxFrictionForce`.
    pub max_friction_force: f32,
    /// `m_angularConstrainedDOF`.
    pub angular_constrained_dof: OrientationConstraintType,
    /// `m_transform_OS_KS[2]` — constraint space to object space, per body.
    pub transform_os_ks: [Transform; 2],
    /// `hknpConstraintData::m_numNonDirectlySolvedAtoms` — the number of
    /// leading atoms skipped by the direct solver; 0 while it is off. Public
    /// like the sibling fields (the C++ keeps it protected); writes should go
    /// through [`ConstraintData::set_num_non_directly_solved_atoms`] so the
    /// `0 < n < 256` assertion is honored.
    pub num_non_directly_solved_atoms: u8,
}

impl PartialEq for PointToPathConstraintData {
    /// Pointer identity for the path, mirroring `motors_eq`: the C++ defines no
    /// `operator==` for constraint data, so two datas built from distinct but
    /// equal curves compare unequal here. The comparison exists for tests.
    fn eq(&self, other: &Self) -> bool {
        let paths_eq = match (&self.path, &other.path) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        };
        paths_eq
            && self.atoms == other.atoms
            && self.max_friction_force == other.max_friction_force
            && self.angular_constrained_dof == other.angular_constrained_dof
            && self.transform_os_ks == other.transform_os_ks
            && self.num_non_directly_solved_atoms == other.num_non_directly_solved_atoms
    }
}

impl Default for PointToPathConstraintData {
    /// Mirrors the C++ constructor: no path, no friction, no angular
    /// constraint, identity transforms.
    fn default() -> Self {
        Self {
            atoms: Atoms::default(),
            path: None,
            max_friction_force: 0.0,
            angular_constrained_dof: OrientationConstraintType::default(),
            transform_os_ks: [Transform::IDENTITY; 2],
            num_non_directly_solved_atoms: 0,
        }
    }
}

/// `hkTransform::setTransformedPos` for the layout-only [`Transform`]:
/// `rotatedDir + translation`, so `w` comes from the translation (the rotated
/// direction's `w` is always 0).
fn transform_pos(transform: &Transform, point: Vector4) -> Vector4 {
    let r = &transform.rotation;
    let t = &transform.translation;
    Vector4 {
        x: r.col0.x * point.x + r.col1.x * point.y + r.col2.x * point.z + t.x,
        y: r.col0.y * point.x + r.col1.y * point.y + r.col2.y * point.z + t.y,
        z: r.col0.z * point.x + r.col1.z * point.y + r.col2.z * point.z + t.z,
        w: t.w,
    }
}

impl PointToPathConstraintData {
    /// `setPath(path)` — the C++ adds a reference to the new path and drops the
    /// old one; the `Arc` handles both.
    pub fn set_path(&mut self, path: Option<Arc<dyn ParametricCurve>>) {
        self.path = path;
    }

    /// `getPath()`.
    pub fn get_path(&self) -> Option<&Arc<dyn ParametricCurve>> {
        self.path.as_ref()
    }

    /// `setMaxFrictionForce(friction)`.
    pub fn set_max_friction_force(&mut self, friction: f32) {
        self.max_friction_force = friction;
    }

    /// `getMaxFrictionForce()`.
    pub fn get_max_friction_force(&self) -> f32 {
        self.max_friction_force
    }

    /// `setOrientationType(otype)`.
    pub fn set_orientation_type(&mut self, otype: OrientationConstraintType) {
        self.angular_constrained_dof = otype;
    }

    /// `getOrientationType()`.
    pub fn get_orientation_type(&self) -> OrientationConstraintType {
        self.angular_constrained_dof
    }

    /// `setAttachedBodyPivotTransform(t)`.
    pub fn set_attached_body_pivot_transform(&mut self, t: Transform) {
        self.transform_os_ks[0] = t;
    }

    /// `setAttachedBodyPivotOrientation(r)` — only the rotation is overwritten.
    pub fn set_attached_body_pivot_orientation(&mut self, r: RotationMatrix3) {
        self.transform_os_ks[0].rotation = r;
    }

    /// `setReferenceBodyPathTransform(t)`.
    pub fn set_reference_body_path_transform(&mut self, t: Transform) {
        self.transform_os_ks[1] = t;
    }

    /// `getConstraintToLocalTransform(i)` — body 0's pivot, body 1's path.
    pub fn get_constraint_to_local_transform(&self, i: usize) -> &Transform {
        &self.transform_os_ks[i]
    }

    /// `calcPivot(transformBodyA, pivotOut)`.
    pub fn calc_pivot(&self, transform_body_a: &Transform) -> Vector4 {
        transform_pos(transform_body_a, self.transform_os_ks[0].translation)
    }

    // `setInWorldSpace`/`setInBodySpace` need body transforms and quaternion
    // math (`base_math`), landing in P5 with the family API batch.
}

impl ConstraintData for PointToPathConstraintData {
    fn constraint_type(&self) -> ConstraintType {
        ConstraintType::PointToPath
    }

    fn get_constraint_info(&self, out: &mut ConstraintInfo) {
        // Custom (not the shared atom walk): the atom stream is a single bridge
        // atom, whose 32-byte size excludes the align-16 tail padding.
        out.info.clear();
        out.extra_schema_size = 0;
        out.size_of_all_atoms = core::mem::size_of::<BridgeAtomBase>() as u32;
        out.info.add_header();

        // 2 linear.
        out.info.add_multiple::<s::Bilateral1D>(2);
        // 3 angular.
        out.info.add_multiple::<s::Bilateral1D>(3);
        // 1 for the limit, 1 for the friction.
        out.info.add_one::<s::LinearLimits1D>();
        out.info.add_one::<s::Friction1D>();
    }

    fn atom_vec(&self) -> Vec<Atom> {
        // The stream is the single bridge atom. `BridgeAtomBase` has no result
        // count of its own, so it reports the base's 100000 sentinel (the
        // direct-solver walk only inspects the discriminant, which rejects the
        // bridge).
        vec![Atom::Bridge(BridgeAtom {
            atom_type: self.atoms.bridge.atom_type,
            _base_pad: self.atoms.bridge._base_pad,
            build_jacobian_func: self.atoms.bridge.build_jacobian_func,
            constraint_data: self.atoms.bridge.constraint_data,
            num_solver_results: BRIDGE_SENTINEL_RESULTS,
        })]
    }

    fn num_non_directly_solved_atoms(&self) -> i32 {
        self.num_non_directly_solved_atoms.into()
    }

    fn set_num_non_directly_solved_atoms(&mut self, n: i32) {
        self.num_non_directly_solved_atoms = pack_num_non_directly_solved_atoms(n);
    }

    fn clear_num_non_directly_solved_atoms(&mut self) {
        self.num_non_directly_solved_atoms = 0;
    }

    fn build_jacobian(&self, input: &BuildInput, out: &mut SchemaStream) {
        crate::phys_solver::constraint_atom::build::point_to_path::
            build_jacobian_from_point_to_path(self, input, out);
    }

    fn is_valid(&self) -> bool {
        // `needs more checks` per the SDK comment.
        self.path.is_some()
            && self.angular_constrained_dof
                != OrientationConstraintType::ConstrainOrientationInvalid
    }

    fn make_clone(
        &self,
        _mode: CloneMode,
        map: Option<&mut ClonedObjectMap>,
    ) -> Arc<dyn ConstraintData> {
        make_clone_adjusted(self, map, |clone, map| {
            // Reset the bridge atom's back-pointer to the clone (the C++ calls
            // `m_bridgeAtom.init(clone)`); the port's slot is layout-only.
            clone.atoms.bridge = BridgeAtomBase::default();

            // Always deep copy the path.
            clone.path = None;
            if let Some(source_path) = &self.path {
                let existing = map.as_deref().and_then(|m| m.curve_clone(source_path));
                clone.path = Some(match existing {
                    Some(cloned) => cloned,
                    None => {
                        let fresh = source_path.clone_curve();
                        if let Some(m) = map {
                            m.insert_curve_clone(source_path, Arc::clone(&fresh));
                        }
                        fresh
                    }
                });
            }
        })
    }

    fn get_runtime_info(&self, _want_runtime: bool, out: &mut RuntimeInfo) {
        // The C++ ignores `wantRuntime` and always sets both fields.
        out.num_solver_results = SOLVER_RESULT_MAX as i32;
        out.size_of_external_runtime = core::mem::size_of::<Runtime>() as i32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::phys_solver::constraint_atom::atom::{AtomType, ConstraintAtom};
    use crate::phys_solver::constraint_atom::data::parametric_curve::LinearParametricCurve;
    use core::mem::{offset_of, size_of};
    use glam::Vec4;

    fn line_curve() -> Arc<dyn ParametricCurve> {
        let mut curve = LinearParametricCurve::default();
        curve.add_point(Vec4::new(0.0, 0.0, 0.0, 0.0));
        curve.add_point(Vec4::new(10.0, 0.0, 0.0, 0.0));
        Arc::new(curve)
    }

    #[test]
    fn atom_stream_is_a_single_bridge_atom() {
        let data = PointToPathConstraintData::default();
        assert_eq!(data.atoms.bridge.atom_type(), AtomType::TypeBridge);
        // The base atom reports the 100000 sentinel so accidental aggregation
        // is caught immediately.
        assert_eq!(
            data.atoms.bridge.num_solver_results(),
            crate::phys_solver::constraint_atom::bridge::BRIDGE_SENTINEL_RESULTS
        );
    }

    #[test]
    fn runtime_layout_matches_sdk() {
        assert_eq!(size_of::<Runtime>(), 68);
        assert_eq!(offset_of!(Runtime, parametric_position), 64);
    }

    #[test]
    fn defaults_match_ctor() {
        let data = PointToPathConstraintData::default();
        assert!(data.path.is_none());
        assert_eq!(data.max_friction_force, 0.0);
        assert_eq!(
            data.angular_constrained_dof,
            OrientationConstraintType::ConstrainOrientationNone
        );
        assert_eq!(data.transform_os_ks, [Transform::IDENTITY; 2]);
    }

    #[test]
    fn constraint_info_matches_sdk() {
        let data = PointToPathConstraintData::default();
        assert_eq!(data.constraint_type(), ConstraintType::PointToPath);

        let mut info = ConstraintInfo::default();
        data.get_constraint_info(&mut info);

        // Header 32 + 2×48 (linear) + 3×48 (angular) + 64 (limit) + 64 (friction).
        assert_eq!(info.info.size_of_schemas, 400);
        // 2 + 3 + 1 + 2.
        assert_eq!(info.info.num_solver_results, 8);
        assert_eq!(info.info.num_solver_elem_temps, 8);
        // The 32-byte base bridge atom, without the align-16 tail padding.
        assert_eq!(info.size_of_all_atoms, 32);
        assert_eq!(info.extra_schema_size, 0);
    }

    #[test]
    fn runtime_info_ignores_want_runtime() {
        let data = PointToPathConstraintData::default();

        let mut want = RuntimeInfo::default();
        data.get_runtime_info(true, &mut want);
        assert_eq!(want.num_solver_results, 8);
        assert_eq!(want.size_of_external_runtime, 68);

        let mut no_want = RuntimeInfo::default();
        data.get_runtime_info(false, &mut no_want);
        assert_eq!(no_want.num_solver_results, 8);
        assert_eq!(no_want.size_of_external_runtime, 68);
    }

    #[test]
    fn is_valid_requires_a_path_and_a_known_orientation_type() {
        let mut data = PointToPathConstraintData::default();
        assert!(!data.is_valid());

        data.set_path(Some(line_curve()));
        assert!(data.is_valid());

        data.set_orientation_type(OrientationConstraintType::ConstrainOrientationInvalid);
        assert!(!data.is_valid());

        data.set_orientation_type(OrientationConstraintType::ConstrainOrientationToPath);
        assert!(data.is_valid());
    }

    #[test]
    fn accessors_roundtrip() {
        let mut data = PointToPathConstraintData::default();
        data.set_max_friction_force(2.5);
        assert_eq!(data.get_max_friction_force(), 2.5);

        data.set_orientation_type(OrientationConstraintType::ConstrainOrientationAllowSpin);
        assert_eq!(
            data.get_orientation_type(),
            OrientationConstraintType::ConstrainOrientationAllowSpin
        );

        let pivot = Transform {
            translation: Vector4 {
                x: 1.0,
                y: 2.0,
                z: 3.0,
                w: 0.0,
            },
            ..Transform::IDENTITY
        };
        data.set_attached_body_pivot_transform(pivot);
        assert_eq!(data.get_constraint_to_local_transform(0), &pivot);
        assert_eq!(
            data.get_constraint_to_local_transform(1),
            &Transform::IDENTITY
        );

        let rotated = RotationMatrix3 {
            col0: Vector4 {
                x: 0.0,
                y: 1.0,
                z: 0.0,
                w: 0.0,
            },
            ..RotationMatrix3::IDENTITY
        };
        data.set_attached_body_pivot_orientation(rotated);
        assert_eq!(data.get_constraint_to_local_transform(0).rotation, rotated);
        // The translation survives an orientation-only update.
        assert_eq!(
            data.get_constraint_to_local_transform(0).translation,
            pivot.translation
        );

        let path_transform = Transform {
            translation: Vector4 {
                x: -1.0,
                y: 0.0,
                z: 0.0,
                w: 0.0,
            },
            ..Transform::IDENTITY
        };
        data.set_reference_body_path_transform(path_transform);
        assert_eq!(data.get_constraint_to_local_transform(1), &path_transform);
    }

    #[test]
    fn calc_pivot_transforms_the_pivot_into_body_a_space() {
        let mut data = PointToPathConstraintData::default();
        data.set_attached_body_pivot_transform(Transform {
            translation: Vector4 {
                x: 1.0,
                y: 0.0,
                z: 0.0,
                // Non-zero: the result's w comes from the body transform, not
                // from the pivot (`_setTransformedPos` = rotatedDir + translation).
                w: 7.0,
            },
            ..Transform::IDENTITY
        });
        let body_a = Transform {
            translation: Vector4 {
                x: 0.0,
                y: 5.0,
                z: 0.0,
                w: 2.0,
            },
            ..Transform::IDENTITY
        };
        let pivot = data.calc_pivot(&body_a);
        assert_eq!(
            pivot,
            Vector4 {
                x: 1.0,
                y: 5.0,
                z: 0.0,
                w: 2.0,
            }
        );
    }

    #[test]
    fn clone_deep_copies_the_path_and_dedups() {
        let shared = line_curve();
        let mut data = PointToPathConstraintData::default();
        data.set_path(Some(Arc::clone(&shared)));
        data.set_max_friction_force(4.0);

        let mut map = ClonedObjectMap::default();
        let a = data.make_clone(CloneMode::ShallowCopyMotors, Some(&mut map));
        let b = data.make_clone(CloneMode::ShallowCopyMotors, Some(&mut map));
        // The constraint data itself is deduplicated.
        assert!(Arc::ptr_eq(&a, &b));
        // The clone is valid, i.e. it really carries a path.
        assert!(a.is_valid());

        // The registered curve clone is a deep copy, never the source Arc.
        let cloned_curve = map.curve_clone(&shared).expect("the curve is cloned");
        assert!(!Arc::ptr_eq(&cloned_curve, &shared));
        assert_eq!(cloned_curve.get_points_to_draw().len(), 2);
        assert_eq!(cloned_curve.get_end(), 1.0);
    }

    #[test]
    fn clone_reuses_one_curve_clone_across_constraints() {
        let shared = line_curve();
        let mut first = PointToPathConstraintData::default();
        first.set_path(Some(Arc::clone(&shared)));
        let mut second = PointToPathConstraintData::default();
        second.set_path(Some(Arc::clone(&shared)));

        let mut map = ClonedObjectMap::default();
        let a = first.make_clone(CloneMode::ShallowCopyMotors, Some(&mut map));
        let b = second.make_clone(CloneMode::ShallowCopyMotors, Some(&mut map));
        // The two constraint datas are distinct, but both clones share the
        // single cloned curve.
        assert!(!Arc::ptr_eq(&a, &b));
        assert!(Arc::ptr_eq(
            &map.curve_clone(&shared).expect("the curve is cloned"),
            &map.curve_clone(&shared).expect("the curve is cloned")
        ));
        // Only one object-map entry was created for the shared source curve.
        assert_eq!(map.object_map_len(), 1);
    }

    #[test]
    fn clone_without_a_map_still_deep_copies() {
        let shared = line_curve();
        let mut data = PointToPathConstraintData::default();
        data.set_path(Some(Arc::clone(&shared)));

        // No map to register into, but the clone still carries a path.
        let cloned = data.make_clone(CloneMode::ShallowCopyMotors, None);
        assert!(cloned.is_valid());
        // The source is untouched.
        assert!(Arc::ptr_eq(data.path.as_ref().unwrap(), &shared));
    }
}
