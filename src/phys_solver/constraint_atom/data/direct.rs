//! Single-constraint direct-solver support check.
//!
//! Ports `hknpConstraintDataUtils::isSupportedByDirectSolver`
//! (`original/Physics/Source/Physics/Physics/Dynamics/Constraint/Data/hknpConstraintDataUtils.cpp:743-830`).
//! The check is purely structural: it walks the atom stream and classifies
//! every atom as skipped (0 DOFs), directly solvable (its DOF count) or
//! unsupported. Skipped atoms are only legal as a stream *prefix* — a skipped
//! atom after a solved one violates the prefix rule. The stream is supported
//! when every atom is classified, the solved DOFs land in the open interval
//! `(1, 7)` and at least one atom is skipped. `is_enabled` flags are
//! deliberately ignored, exactly as in the C++.
//!
//! # Deferred to P7 (plan decisions #18/#22)
//!
//! The direct-solver tail schema always reserves 6 solver results
//! ([`SingleConstraintDirectSolver`](crate::phys_solver::constraint_atom::schema::SchemaType::SingleConstraintDirectSolver)),
//! which can exceed a family runtime's result-slot capacity (e.g. the
//! 3-result ball-and-socket runtime). P4e only lands the structural support
//! check and the `m_numNonDirectlySolvedAtoms` bookkeeping; reconciling the
//! runtime allocation with the 6-slot tail is deferred to the P7 solver work.

use super::super::atom::Atom;

/// `isSupportedByDirectSolver(data, numAtomsToSkip, numDirectSolverDOFs)`.
///
/// Returns `Some((num_atoms_to_skip, num_direct_solver_dofs))` when the atom
/// stream can be solved by the single-constraint direct solver, `None`
/// otherwise (the C++ `false` return; its out-parameters are don't-care
/// there). The C++ walks `getConstraintInfo().m_atoms`; the port walks the
/// [`Atom`](super::super::atom::Atom) stream the families expose through
/// [`ConstraintData::atom_vec`](super::ConstraintData::atom_vec).
pub(crate) fn is_supported_by_direct_solver(atoms: &[Atom]) -> Option<(usize, usize)> {
    // Early exit if this is not a valid constraint (the C++ null/zero-size
    // `m_atoms` check).
    if atoms.is_empty() {
        return None;
    }

    let mut is_atom_supported = true;
    // The C++ starts `isAtomSkipped = true` so the first atom can never
    // trip the prefix rule.
    let mut is_atom_skipped = true;
    let mut num_atoms_to_skip = 0usize;
    let mut num_direct_solver_dofs = 0usize;

    for atom in atoms {
        let is_atom_skipped_previous = is_atom_skipped;

        is_atom_skipped = match atom {
            // Atoms that are usually at the beginning.
            Atom::SetLocalTransforms(_)
            | Atom::SetupStabilization(_)
            | Atom::SetLocalTranslations(_)
            | Atom::SetLocalRotations(_) => true,

            // All the motors and frictions that are also skipped.
            Atom::AngFriction(_)
            | Atom::AngMotor(_)
            | Atom::LinFriction(_)
            | Atom::LinMotor(_)
            | Atom::WheelFriction(_)
            | Atom::RagdollMotor(_) => true,

            // Other atoms that we skip for the moment.
            Atom::StiffSpring(_) => true,

            // List of supported and solved atoms by the single constraint
            // direct solver.
            Atom::BallSocket(_) => {
                num_direct_solver_dofs += 3;
                false
            }
            Atom::ThreeDAngular(_) => {
                num_direct_solver_dofs += 3;
                false
            }
            Atom::Lin(_) => {
                num_direct_solver_dofs += 1;
                false
            }
            Atom::LinLimit(_) => {
                num_direct_solver_dofs += 1;
                false
            }
            Atom::TwoDAngular(_) => {
                num_direct_solver_dofs += 2;
                false
            }
            Atom::Ang(ang) => {
                num_direct_solver_dofs += ang.num_constrained_axes as usize;
                false
            }
            Atom::AngLimit(_) => {
                num_direct_solver_dofs += 1;
                false
            }
            Atom::ConeLimit(_) => {
                num_direct_solver_dofs += 1;
                false
            }
            Atom::TwistLimit(_) => {
                num_direct_solver_dofs += 1;
                false
            }

            // Unsupported atom (pulley, rack-and-pinion, cog wheel, elliptical
            // limit, deformables, bridge, ...): no direct solver support.
            _ => {
                is_atom_supported = false;
                break;
            }
        };

        // Increase the number of atoms to be skipped.
        if is_atom_skipped {
            num_atoms_to_skip += 1;
        }

        // We can skip atoms only at the beginning, not in between.
        if !is_atom_skipped_previous && is_atom_skipped {
            is_atom_supported = false;
            break;
        }
    }

    // Analyze and return the final boolean.
    if is_atom_supported
        && num_direct_solver_dofs > 1
        && num_direct_solver_dofs < 7
        && num_atoms_to_skip > 0
    {
        Some((num_atoms_to_skip, num_direct_solver_dofs))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::phys_solver::constraint_atom::atom::{
        AngAtom, AngFrictionAtom, Atom, BallSocketAtom, CogWheelAtom, DeformableAngAtom,
        DeformableLinAtom, EllipticalLimitAtom, LinAtom, PulleyAtom, RackAndPinionAtom,
        SetLocalRotationsAtom, SetLocalTransformsAtom, SetLocalTranslationsAtom,
        SetupStabilizationAtom, StiffSpringAtom, ThreeDAngularAtom, TwoDAngularAtom,
    };
    use crate::phys_solver::constraint_atom::bridge::BridgeAtom;
    use crate::phys_solver::constraint_atom::data::angular_friction::AngularFrictionConstraintData;
    use crate::phys_solver::constraint_atom::data::ball_and_socket::BallAndSocketConstraintData;
    use crate::phys_solver::constraint_atom::data::clearance::LinearClearanceConstraintData;
    use crate::phys_solver::constraint_atom::data::cog_wheel::CogWheelConstraintData;
    use crate::phys_solver::constraint_atom::data::deformable_fixed::DeformableFixedConstraintData;
    use crate::phys_solver::constraint_atom::data::fixed::FixedConstraintData;
    use crate::phys_solver::constraint_atom::data::hinge::HingeConstraintData;
    use crate::phys_solver::constraint_atom::data::limited_hinge::LimitedHingeConstraintData;
    use crate::phys_solver::constraint_atom::data::point_to_path::PointToPathConstraintData;
    use crate::phys_solver::constraint_atom::data::point_to_plane::PointToPlaneConstraintData;
    use crate::phys_solver::constraint_atom::data::prismatic::PrismaticConstraintData;
    use crate::phys_solver::constraint_atom::data::pulley::PulleyConstraintData;
    use crate::phys_solver::constraint_atom::data::rack_and_pinion::RackAndPinionConstraintData;
    use crate::phys_solver::constraint_atom::data::ragdoll::RagdollConstraintData;
    use crate::phys_solver::constraint_atom::data::rotational::RotationalConstraintData;
    use crate::phys_solver::constraint_atom::data::six_dof::{
        AxisIdentifier, AxisMode, SixDofConstraintData,
    };
    use crate::phys_solver::constraint_atom::data::stiff_spring::StiffSpringConstraintData;
    use crate::phys_solver::constraint_atom::data::wheel::WheelConstraintData;
    use crate::phys_solver::constraint_atom::data::wheel_friction::WheelFrictionConstraintData;
    use crate::phys_solver::constraint_atom::data::wrapper::{
        BreakableConstraintData, MalleableConstraintData,
    };
    use crate::phys_solver::constraint_atom::data::{ConstraintData, ConstraintInfo};
    use std::sync::Arc;

    // -----------------------------------------------------------------------
    // The raw check on synthetic streams
    // -----------------------------------------------------------------------

    #[test]
    fn empty_stream_is_unsupported() {
        // The C++ early-exits on a null/zero-size atom stream.
        assert_eq!(is_supported_by_direct_solver(&[]), None);
    }

    #[test]
    fn skip_only_streams_have_zero_dofs() {
        let atoms = [
            Atom::SetLocalTranslations(SetLocalTranslationsAtom::default()),
            Atom::SetupStabilization(SetupStabilizationAtom::default()),
            Atom::StiffSpring(StiffSpringAtom::default()),
        ];
        // StiffSpring is a *skipped* atom for the direct solver, so the whole
        // stream solves nothing: dofs == 0 fails the `> 1` gate.
        assert_eq!(is_supported_by_direct_solver(&atoms), None);
    }

    #[test]
    fn dofs_must_exceed_one() {
        let atoms = [
            Atom::SetLocalTransforms(SetLocalTransformsAtom::default()),
            Atom::Lin(LinAtom::default()),
        ];
        assert_eq!(is_supported_by_direct_solver(&atoms), None);

        let atoms = [
            Atom::SetLocalTransforms(SetLocalTransformsAtom::default()),
            Atom::TwoDAngular(TwoDAngularAtom::default()),
        ];
        assert_eq!(is_supported_by_direct_solver(&atoms), Some((1, 2)));
    }

    #[test]
    fn ang_atom_contributes_its_constrained_axes() {
        let atoms = [
            Atom::SetLocalRotations(SetLocalRotationsAtom::default()),
            Atom::Ang(AngAtom {
                constrained_axes: [0, 1, 2],
                num_constrained_axes: 2,
                ..AngAtom::default()
            }),
        ];
        assert_eq!(is_supported_by_direct_solver(&atoms), Some((1, 2)));
    }

    #[test]
    fn dofs_upper_bound_is_exclusive() {
        let skip = || Atom::SetLocalTransforms(SetLocalTransformsAtom::default());
        // 3 + 3 == 6 dofs: supported.
        let atoms = [
            skip(),
            Atom::BallSocket(BallSocketAtom::default()),
            Atom::ThreeDAngular(ThreeDAngularAtom::default()),
        ];
        assert_eq!(is_supported_by_direct_solver(&atoms), Some((1, 6)));

        // 3 + 3 + 1 == 7 dofs: rejected.
        let atoms = [
            skip(),
            Atom::BallSocket(BallSocketAtom::default()),
            Atom::ThreeDAngular(ThreeDAngularAtom::default()),
            Atom::Lin(LinAtom::default()),
        ];
        assert_eq!(is_supported_by_direct_solver(&atoms), None);
    }

    #[test]
    fn at_least_one_atom_must_be_skipped() {
        let atoms = [
            Atom::BallSocket(BallSocketAtom::default()),
            Atom::ThreeDAngular(ThreeDAngularAtom::default()),
        ];
        // 6 dofs but no skipped prefix atom: rejected.
        assert_eq!(is_supported_by_direct_solver(&atoms), None);
    }

    #[test]
    fn skipped_atoms_are_only_legal_as_a_prefix() {
        let atoms = [
            Atom::SetLocalTransforms(SetLocalTransformsAtom::default()),
            Atom::BallSocket(BallSocketAtom::default()),
            // A skip atom after a solved atom violates the prefix rule.
            Atom::SetLocalTransforms(SetLocalTransformsAtom::default()),
            Atom::BallSocket(BallSocketAtom::default()),
        ];
        assert_eq!(is_supported_by_direct_solver(&atoms), None);

        // The same rule catches motors/frictions placed behind solved atoms.
        let atoms = [
            Atom::SetLocalTransforms(SetLocalTransformsAtom::default()),
            Atom::BallSocket(BallSocketAtom::default()),
            Atom::AngFriction(AngFrictionAtom::default()),
        ];
        assert_eq!(is_supported_by_direct_solver(&atoms), None);
    }

    #[test]
    fn unsupported_atoms_reject_the_whole_stream() {
        let prefix = Atom::SetLocalTransforms(SetLocalTransformsAtom::default());
        let solved = Atom::BallSocket(BallSocketAtom::default());
        for unsupported in [
            Atom::Pulley(PulleyAtom::default()),
            Atom::RackAndPinion(RackAndPinionAtom::default()),
            Atom::CogWheel(CogWheelAtom::default()),
            Atom::EllipticalLimit(EllipticalLimitAtom::default()),
            Atom::DeformableLin(DeformableLinAtom::default()),
            Atom::DeformableAng(DeformableAngAtom::default()),
            Atom::Bridge(BridgeAtom::default()),
        ] {
            let atoms = [prefix, solved, unsupported];
            assert_eq!(
                is_supported_by_direct_solver(&atoms),
                None,
                "{unsupported:?} must be rejected"
            );
        }
    }

    // -----------------------------------------------------------------------
    // The 21-family audit matrix
    // -----------------------------------------------------------------------

    /// One audit-matrix row: family name, a default-constructed data, and the
    /// exact `(numAtomsToSkip, numDirectSolverDOFs)` pair the C++ reports.
    type SupportedFamily = (&'static str, Box<dyn ConstraintData>, (usize, usize));

    /// Families whose default atom stream the direct solver supports.
    fn supported_families() -> Vec<SupportedFamily> {
        vec![
            (
                "BallAndSocket",
                Box::new(BallAndSocketConstraintData::default()),
                (2, 3),
            ),
            ("Hinge", Box::new(HingeConstraintData::default()), (2, 5)),
            (
                "LimitedHinge",
                Box::new(LimitedHingeConstraintData::default()),
                (4, 6),
            ),
            ("Fixed", Box::new(FixedConstraintData::default()), (2, 6)),
            (
                "Prismatic",
                Box::new(PrismaticConstraintData::default()),
                (3, 6),
            ),
            (
                "Ragdoll",
                Box::new(RagdollConstraintData::default()),
                (4, 6),
            ),
            (
                "Rotational",
                Box::new(RotationalConstraintData::default()),
                (1, 3),
            ),
            (
                "LinearSlack",
                Box::new(LinearClearanceConstraintData::default()),
                (5, 6),
            ),
        ]
    }

    /// Families whose default atom stream the direct solver rejects.
    fn unsupported_families() -> Vec<(&'static str, Box<dyn ConstraintData>)> {
        vec![
            // One solved row only: dofs == 1 fails the `> 1` gate.
            (
                "PointToPlane",
                Box::new(PointToPlaneConstraintData::default()),
            ),
            // The stiff-spring atom is skipped, so dofs == 0.
            (
                "StiffSpring",
                Box::new(StiffSpringConstraintData::default()),
            ),
            // Skips only: dofs == 0.
            (
                "AngularFriction",
                Box::new(AngularFrictionConstraintData::default()),
            ),
            (
                "WheelFriction",
                Box::new(WheelFrictionConstraintData::default()),
            ),
            // Solved rows, then a mid-stream SetLocalRotations: prefix rule.
            ("Wheel", Box::new(WheelConstraintData::default())),
            // Unsupported atoms.
            ("Pulley", Box::new(PulleyConstraintData::default())),
            (
                "RackAndPinion",
                Box::new(RackAndPinionConstraintData::default()),
            ),
            ("CogWheel", Box::new(CogWheelConstraintData::default())),
            (
                "DeformableFixed",
                Box::new(DeformableFixedConstraintData::default()),
            ),
            // A single bridge atom.
            (
                "PointToPath",
                Box::new(PointToPathConstraintData::default()),
            ),
        ]
    }

    #[test]
    fn supported_family_audit_matrix() {
        for (name, mut data, expected) in supported_families() {
            assert_eq!(
                is_supported_by_direct_solver(&data.atom_vec()),
                Some(expected),
                "{name}"
            );
            assert_eq!(data.num_non_directly_solved_atoms(), 0, "{name}");
            assert!(!data.is_direct_solver_enabled(), "{name}");

            data.enable_direct_solver(true)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(
                data.num_non_directly_solved_atoms(),
                expected.0 as i32,
                "{name}"
            );
            assert!(data.is_direct_solver_enabled(), "{name}");

            // Disabling zeroes the count (the C++ disable branch).
            data.enable_direct_solver(false)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(data.num_non_directly_solved_atoms(), 0, "{name}");
            assert!(!data.is_direct_solver_enabled(), "{name}");
        }
    }

    #[test]
    fn unsupported_family_audit_matrix() {
        for (name, mut data) in unsupported_families() {
            assert_eq!(
                is_supported_by_direct_solver(&data.atom_vec()),
                None,
                "{name}"
            );

            let err = data
                .enable_direct_solver(true)
                .expect_err(&format!("{name} must not enable the direct solver"));
            assert_eq!(err, crate::base_types::HkResult::FAILURE, "{name}");
            // The failed enable leaves the count untouched.
            assert_eq!(data.num_non_directly_solved_atoms(), 0, "{name}");
            assert!(!data.is_direct_solver_enabled(), "{name}");

            // Disable is unconditional, even on a family that never enabled.
            data.enable_direct_solver(false)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(data.num_non_directly_solved_atoms(), 0, "{name}");
        }
    }

    #[test]
    fn every_family_is_covered_by_the_matrix() {
        // 8 supported + 10 unsupported + SixDof (below) + the two wrappers
        // (below) == the 21 built-in families.
        assert_eq!(supported_families().len(), 8);
        assert_eq!(unsupported_families().len(), 10);
    }

    // -----------------------------------------------------------------------
    // Enabling feeds the shared constraint-info walk
    // -----------------------------------------------------------------------

    #[test]
    fn enabling_truncates_the_constraint_info_to_the_direct_tail() {
        let mut data = BallAndSocketConstraintData::default();
        let mut info = ConstraintInfo::default();
        data.get_constraint_info(&mut info);
        // Header (32) + ball-socket schema (144), 3 results, 3 temps.
        assert_eq!(info.info.size_of_schemas, 32 + 144);
        assert_eq!(info.info.num_solver_results, 3);

        data.enable_direct_solver(true).unwrap();
        data.get_constraint_info(&mut info);
        // The 2 skipped prefix atoms remain; the direct-solver tail (320)
        // replaces the ball-socket schema, exactly as
        // `util_direct_solver_tail_replaces_skipped_atoms` locks for the
        // shared walk.
        assert_eq!(info.info.size_of_schemas, 32 + 320);
        assert_eq!(info.info.num_solver_results, 0);
        assert_eq!(info.info.num_solver_elem_temps, 6);
        assert_eq!(info.extra_schema_size, 0);
        assert_eq!(info.size_of_all_atoms, 112);

        data.enable_direct_solver(false).unwrap();
        data.get_constraint_info(&mut info);
        assert_eq!(info.info.size_of_schemas, 32 + 144);
        assert_eq!(info.info.num_solver_results, 3);
    }

    // -----------------------------------------------------------------------
    // SixDof configurations
    // -----------------------------------------------------------------------

    fn six_dof_all_fixed() -> SixDofConstraintData {
        let mut data = SixDofConstraintData::default();
        for axis in [
            AxisIdentifier::LinearX,
            AxisIdentifier::LinearY,
            AxisIdentifier::LinearZ,
            AxisIdentifier::AngularX,
            AxisIdentifier::AngularY,
            AxisIdentifier::AngularZ,
        ] {
            data.set_axis_mode(axis, AxisMode::Fixed);
        }
        data.update_dirty_atoms();
        data
    }

    #[test]
    fn six_dof_all_fixed_is_supported() {
        let mut data = six_dof_all_fixed();
        // Compiled stream: transforms + stabilization (skipped) then
        // 3dAng (3) + ballSocket (3).
        assert_eq!(
            is_supported_by_direct_solver(&data.atom_vec()),
            Some((2, 6))
        );
        data.enable_direct_solver(true).unwrap();
        assert_eq!(data.num_non_directly_solved_atoms(), 2);
        assert!(data.is_direct_solver_enabled());
    }

    #[test]
    fn six_dof_with_elliptical_limit_is_unsupported() {
        let mut data = SixDofConstraintData::default();
        data.set_axis_mode(AxisIdentifier::AngularY, AxisMode::Limited);
        data.set_axis_mode(AxisIdentifier::AngularZ, AxisMode::Limited);
        data.update_dirty_atoms();
        assert!(
            data.atom_vec()
                .iter()
                .any(|atom| matches!(atom, Atom::EllipticalLimit(_))),
            "both swing axes limited must compile the elliptical-limit atom"
        );
        assert_eq!(is_supported_by_direct_solver(&data.atom_vec()), None);
        assert!(data.enable_direct_solver(true).is_err());
        assert_eq!(data.num_non_directly_solved_atoms(), 0);
    }

    /// A clean 6DOF data whose compiled stream is fed in directly (the
    /// stream is what `atom_vec` exposes; the offset tables are irrelevant
    /// for the support check).
    fn six_dof_with_compiled(compiled_atoms: Vec<Atom>) -> SixDofConstraintData {
        SixDofConstraintData {
            compiled_atoms,
            is_dirty: false,
            ..SixDofConstraintData::default()
        }
    }

    #[test]
    fn six_dof_mid_stream_set_local_transforms_is_unsupported() {
        // The elliptical-limit reorientation compiles exactly this shape:
        // a SetLocalTransforms *after* solved atoms. Feed the stream in
        // directly to lock the prefix rule independent of the compiler.
        let mut data = six_dof_with_compiled(vec![
            Atom::SetLocalTransforms(SetLocalTransformsAtom::default()),
            Atom::BallSocket(BallSocketAtom::default()),
            Atom::SetLocalTransforms(SetLocalTransformsAtom::default()),
            Atom::BallSocket(BallSocketAtom::default()),
        ]);
        assert_eq!(is_supported_by_direct_solver(&data.atom_vec()), None);
        assert!(data.enable_direct_solver(true).is_err());
        assert_eq!(data.num_non_directly_solved_atoms(), 0);
    }

    #[test]
    fn six_dof_seven_dofs_is_unsupported() {
        let mut data = six_dof_with_compiled(vec![
            Atom::SetLocalTransforms(SetLocalTransformsAtom::default()),
            Atom::BallSocket(BallSocketAtom::default()),
            Atom::ThreeDAngular(ThreeDAngularAtom::default()),
            Atom::Lin(LinAtom::default()),
        ]);
        // 3 + 3 + 1 == 7 dofs: the `< 7` gate rejects it.
        assert_eq!(is_supported_by_direct_solver(&data.atom_vec()), None);
        assert!(data.enable_direct_solver(true).is_err());
        assert_eq!(data.num_non_directly_solved_atoms(), 0);
    }

    #[test]
    fn six_dof_uncompiled_stream_is_unsupported() {
        // A fresh (dirty, empty) compiled stream hits the early exit.
        let mut data = SixDofConstraintData::default();
        assert!(data.atom_vec().is_empty());
        assert_eq!(is_supported_by_direct_solver(&data.atom_vec()), None);
        assert!(data.enable_direct_solver(true).is_err());
    }

    // -----------------------------------------------------------------------
    // Wrappers delegate to the wrapped data and copy the count back
    // -----------------------------------------------------------------------

    fn ball_socket_dyn() -> Arc<dyn ConstraintData> {
        Arc::new(BallAndSocketConstraintData::default())
    }

    #[test]
    fn breakable_delegates_enable_and_copies_the_count() {
        let mut wrapper = BreakableConstraintData::new(Some(ball_socket_dyn()));
        wrapper.enable_direct_solver(true).unwrap();
        // The wrapper copies the inner count into its own base field.
        assert_eq!(wrapper.num_non_directly_solved_atoms(), 2);
        assert!(wrapper.is_direct_solver_enabled());
        assert_eq!(
            wrapper
                .get_wrapped_constraint_data()
                .unwrap()
                .num_non_directly_solved_atoms(),
            2
        );

        // The wrapper's constraint info reflects the inner truncation.
        let mut info = ConstraintInfo::default();
        wrapper.get_constraint_info(&mut info);
        assert_eq!(info.info.size_of_schemas, 32 + 320);

        wrapper.enable_direct_solver(false).unwrap();
        assert_eq!(wrapper.num_non_directly_solved_atoms(), 0);
        assert!(!wrapper.is_direct_solver_enabled());
        assert_eq!(
            wrapper
                .get_wrapped_constraint_data()
                .unwrap()
                .num_non_directly_solved_atoms(),
            0
        );
    }

    #[test]
    fn malleable_delegates_enable_and_copies_the_count() {
        let mut wrapper = MalleableConstraintData::new(Some(ball_socket_dyn()), false);
        wrapper.enable_direct_solver(true).unwrap();
        assert_eq!(wrapper.num_non_directly_solved_atoms(), 2);
        assert!(wrapper.is_direct_solver_enabled());
        assert_eq!(
            wrapper
                .get_wrapped_constraint_data()
                .unwrap()
                .num_non_directly_solved_atoms(),
            2
        );

        wrapper.enable_direct_solver(false).unwrap();
        assert_eq!(wrapper.num_non_directly_solved_atoms(), 0);
        assert_eq!(
            wrapper
                .get_wrapped_constraint_data()
                .unwrap()
                .num_non_directly_solved_atoms(),
            0
        );
    }

    #[test]
    fn wrapper_enable_fails_for_unsupported_wrapped_data() {
        let mut wrapper =
            BreakableConstraintData::new(Some(Arc::new(PointToPlaneConstraintData::default())));
        assert!(wrapper.enable_direct_solver(true).is_err());
        assert_eq!(wrapper.num_non_directly_solved_atoms(), 0);
        assert!(!wrapper.is_direct_solver_enabled());

        let mut wrapper =
            MalleableConstraintData::new(Some(Arc::new(PulleyConstraintData::default())), true);
        assert!(wrapper.enable_direct_solver(true).is_err());
        assert_eq!(wrapper.num_non_directly_solved_atoms(), 0);
    }

    #[test]
    fn wrapper_enable_needs_a_uniquely_owned_wrapped_data() {
        // The C++ mutates the wrapped data through a raw pointer even when it
        // is shared; the port mirrors the settled `update_dirty_atoms`
        // unique-ownership contract instead and fails while the Arc is shared.
        let inner = ball_socket_dyn();
        let held = Arc::clone(&inner);
        let mut wrapper = BreakableConstraintData::new(Some(inner));
        assert!(wrapper.enable_direct_solver(true).is_err());
        assert_eq!(wrapper.num_non_directly_solved_atoms(), 0);
        drop(held);
        wrapper.enable_direct_solver(true).unwrap();
        assert_eq!(wrapper.num_non_directly_solved_atoms(), 2);
    }

    #[test]
    fn null_wrapper_enable_fails() {
        let mut breakable = BreakableConstraintData::new(None);
        assert!(breakable.enable_direct_solver(true).is_err());
        assert!(breakable.enable_direct_solver(false).is_err());
        assert_eq!(breakable.num_non_directly_solved_atoms(), 0);
        assert!(breakable.atom_vec().is_empty());

        let mut malleable = MalleableConstraintData::new(None, true);
        assert!(malleable.enable_direct_solver(true).is_err());
        assert_eq!(malleable.num_non_directly_solved_atoms(), 0);
    }

    // -----------------------------------------------------------------------
    // The setter's `0 < n < 256` assertion (mirrored as `debug_assert!`)
    // -----------------------------------------------------------------------

    #[test]
    fn setter_accepts_the_open_interval() {
        let mut data = BallAndSocketConstraintData::default();
        data.set_num_non_directly_solved_atoms(1);
        assert_eq!(data.num_non_directly_solved_atoms(), 1);
        assert!(data.is_direct_solver_enabled());
        data.set_num_non_directly_solved_atoms(255);
        assert_eq!(data.num_non_directly_solved_atoms(), 255);
        data.clear_num_non_directly_solved_atoms();
        assert_eq!(data.num_non_directly_solved_atoms(), 0);
        assert!(!data.is_direct_solver_enabled());
    }

    #[test]
    #[should_panic(expected = "must be greater than 0")]
    fn setter_rejects_zero() {
        BallAndSocketConstraintData::default().set_num_non_directly_solved_atoms(0);
    }

    #[test]
    #[should_panic(expected = "must be greater than 0")]
    fn setter_rejects_negative() {
        BallAndSocketConstraintData::default().set_num_non_directly_solved_atoms(-1);
    }

    #[test]
    #[should_panic(expected = "must be less than 256")]
    fn setter_rejects_256() {
        BallAndSocketConstraintData::default().set_num_non_directly_solved_atoms(256);
    }
}
