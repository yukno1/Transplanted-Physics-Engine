//! The constraint-instance skeleton (P4).
//!
//! Mirrors the persistent part of `hknpConstraint` for the atom pipeline:
//! the shared [`ConstraintData`], the two body indices, the per-constraint
//! runtime buffer, the scalar temps buffer and the built Jacobian schema
//! stream. Deep-copy/bridge life-cycle lands in P6; the world-side
//! registration/ID table lands in P5.
//!
//! The SDK stores a raw `hknpSolverResults*` in the header schema; in Rust the
//! results are resolved through this instance's [`AtomRuntime`] instead. The
//! header pointer field stays a layout placeholder.

use std::sync::Arc;

use crate::phys_solver::constraint_atom::build::InstanceRuntime;
use crate::phys_solver::constraint_atom::data::{
    ConstraintData, ConstraintInfo, RuntimeInfo, SolverResults,
};
use crate::phys_solver::constraint_atom::info::HEADER_SIZE;
use crate::phys_solver::constraint_atom::runtime::AtomRuntime;
use crate::phys_solver::constraint_atom::schema::{
    HEADER_BLOCK_SIZE, JacobianHeaderSchema, SchemaStream,
};

/// Size delta between the real solver header and the schema-size table's
/// deprecated 32-byte header (`sizeof(hknpJacobianHeaderSchema) - Header::Sizeof`).
pub const SOLVER_HEADER_EXTRA: i32 = HEADER_BLOCK_SIZE as i32 - HEADER_SIZE;

/// One constraint instance in the internal P4 atom pipeline.
#[derive(Clone, Debug)]
pub struct ConstraintInstance {
    /// Shared family data (`hknpConstraint::m_data`).
    pub data: Arc<dyn ConstraintData>,
    /// Solver body index of body A (world body id in P5).
    pub body_a: usize,
    /// Solver body index of body B.
    pub body_b: usize,
    /// Low byte of `hknpConstraint::Flags` copied into the header schema.
    pub flags: u8,
    /// Whether results are allocated/exported (`IS_EXPORTABLE`).
    pub exportable: bool,
    /// `ConstraintInfo` snapshot (`getConstraintInfo`).
    pub info: ConstraintInfo,
    /// `RuntimeInfo` snapshot (`getRuntimeInfo(exportable)`).
    pub runtime_info: RuntimeInfo,
    /// Built schema stream: real 48-byte header followed by the family schemas.
    pub schema: SchemaStream,
    /// Owned runtime bytes; `0` length when the family asks for no runtime.
    pub runtime: AtomRuntime,
    /// Scalar solver-element temps (`num_temps` slots).
    pub temps: Vec<f32>,
    /// Header `m_numTemps` (bits 0..5 of the constraint's packed field).
    pub num_temps: u8,
    /// The number of leading atoms the direct solver skips — bits 5..7 of the
    /// C++ packed `m_numSolverElemTempsAndDirectSolverInformation` byte
    /// (`hknpConstraint::setNumNonDirectSolverAtoms`). `0` means the direct
    /// solver is off; [`Self::num_non_direct_solver_atoms`] maps that to the
    /// C++ `255` "no direct solving" sentinel the dispatch walk consumes.
    pub direct_solver_atoms_to_skip: u8,
    /// Header `m_constraintIndex`; immediate constraints use `u32::MAX`.
    pub constraint_index: u32,
    /// Cell index of body A/B copied into the header (space-splitter data; 0 in P4).
    pub cell_index_a: u8,
    pub cell_index_b: u8,
    /// Whether the link is flipped (header flag).
    pub is_link_flipped: bool,
}

impl ConstraintInstance {
    /// Creates an exportable constraint between two solver-body indices.
    pub fn new(data: Arc<dyn ConstraintData>, body_a: usize, body_b: usize) -> Self {
        Self::with_exportable(data, body_a, body_b, true)
    }

    /// Creates a constraint with an explicit exportable flag
    /// (`hknpConstraint::init`: `wantRuntime = flags.IS_EXPORTABLE`).
    pub fn with_exportable(
        data: Arc<dyn ConstraintData>,
        body_a: usize,
        body_b: usize,
        exportable: bool,
    ) -> Self {
        let mut info = ConstraintInfo::default();
        data.get_constraint_info(&mut info);
        let mut runtime_info = RuntimeInfo::default();
        data.get_runtime_info(exportable, &mut runtime_info);

        let num_temps = info.info.num_solver_elem_temps.max(0);
        assert!(
            num_temps < 32,
            "num solver elem temps {num_temps} does not fit in the header's 5 bits"
        );
        let runtime_size = runtime_info.size_of_external_runtime.max(0) as usize;

        // `hknpConstraint::_initCommon` (hknpConstraint.cpp:21-36) copies the
        // data's direct-solver state into the instance; `setNumNonDirectSolver-
        // Atoms` (hknpConstraint.cpp:116-120) packs it into bits 5..7, so the
        // skip count must stay below 8. The data layer only asserts `0 < n <
        // 256` (`pack_num_non_directly_solved_atoms`), so a data set that
        // enables the direct solver with >= 8 skip atoms reaches this assert.
        let direct_solver_atoms_to_skip = if data.is_direct_solver_enabled() {
            let skip = data.num_non_directly_solved_atoms();
            assert!(
                skip < 8,
                "number of atoms to skip cannot be greater than 7 (got {skip})"
            );
            skip as u8
        } else {
            0
        };

        Self {
            data,
            body_a,
            body_b,
            flags: 0,
            exportable,
            info,
            runtime_info,
            schema: SchemaStream::new(),
            runtime: AtomRuntime::zeroed(runtime_size),
            temps: vec![0.0; num_temps as usize],
            num_temps: num_temps as u8,
            direct_solver_atoms_to_skip,
            constraint_index: 0,
            cell_index_a: 0,
            cell_index_b: 0,
            is_link_flipped: false,
        }
    }

    /// `hknpConstraint::getNumNonDirectSolverAtoms` — the atom-count limit the
    /// dispatch walk consumes: the skip count when the direct solver is active,
    /// otherwise the C++ `255` sentinel meaning "no direct solving" (every atom
    /// keeps its own schema).
    pub fn num_non_direct_solver_atoms(&self) -> usize {
        if self.direct_solver_atoms_to_skip > 0 {
            self.direct_solver_atoms_to_skip as usize
        } else {
            crate::phys_solver::constraint_atom::build::ATOM_COUNT_NO_DIRECT
        }
    }

    /// Total schema bytes the instance may write: the P3-predicted body schemas
    /// plus the extra 16 bytes the real 48-byte header adds over the 32-byte
    /// `Header::Sizeof` prediction (`hknpConstraint.cpp:26`).
    pub fn schema_capacity_bytes(&self) -> usize {
        (self.info.info.size_of_schemas + self.info.extra_schema_size + SOLVER_HEADER_EXTRA).max(0)
            as usize
    }

    /// Builder view over the runtime bytes.
    pub fn runtime_view(&self) -> InstanceRuntime<'_> {
        self.runtime.view()
    }

    /// Returns the solver-results slot at `index` from the runtime, if allocated.
    pub fn solver_results(&self, index: usize) -> Option<SolverResults> {
        self.runtime.solver_results(index)
    }

    /// Resets runtime and temps (cold-start / `warm_starting == false`).
    pub fn reset_state(&mut self) {
        self.runtime.reset();
        self.temps.fill(0.0);
    }

    /// `hknpJacobianHeaderSchema::initHeader` snapshot used by setup; exposed
    /// for tests that inspect the header fields without parsing the stream.
    pub fn make_header(&self, schema_size_div16: u8) -> JacobianHeaderSchema {
        let mut header = JacobianHeaderSchema::default();
        let result_sentinel = if self.exportable {
            hnp_solver_result_placeholder()
        } else {
            Default::default()
        };
        header.init_header(
            self.body_a as u32,
            self.body_b as u32,
            self.cell_index_a,
            self.cell_index_b,
            self.num_temps,
            self.constraint_index,
            result_sentinel,
            core::mem::size_of::<SolverResults>() as u8,
            self.flags,
        );
        header.schema_size_div16 = schema_size_div16;
        if self.is_link_flipped {
            header.set_is_link_flipped(true);
        }
        header
    }
}

/// Non-null layout sentinel written into `m_solverResult` when results are
/// allocated. The Rust solver never dereferences it (see module docs).
fn hnp_solver_result_placeholder() -> crate::phys_solver::constraint_atom::atom::PtrSlot {
    crate::phys_solver::constraint_atom::atom::PtrSlot(1)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::arc_with_non_send_sync)] // families are single-threaded in this pipeline
    use super::*;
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
    use crate::phys_solver::constraint_atom::data::{ConstraintType, UpdateAtomsResult};
    use crate::phys_solver::constraint_atom::schema::{JacobianSchema, SchemaType};

    #[test]
    fn ball_socket_instance_allocates_runtime_when_exportable() {
        let instance =
            ConstraintInstance::new(Arc::new(BallAndSocketConstraintData::default()), 0, 1);
        // 3 solver results * 8 bytes.
        assert_eq!(instance.runtime.len(), 24);
        assert_eq!(instance.num_temps, 3);
        assert_eq!(instance.temps.len(), 3);
        assert_eq!(instance.runtime_info.num_solver_results, 3);
        // 32 (header prediction) + 144 (ball-socket max) - 16 extra + 16 real-header delta.
        assert_eq!(instance.schema_capacity_bytes(), 48 + 128);
    }

    #[test]
    fn non_exportable_ball_socket_has_no_runtime() {
        let instance = ConstraintInstance::with_exportable(
            Arc::new(BallAndSocketConstraintData::default()),
            0,
            1,
            false,
        );
        assert_eq!(instance.runtime.len(), 0);
        assert_eq!(instance.temps.len(), 3);
    }

    #[test]
    fn limited_hinge_runtime_is_always_allocated() {
        let instance = ConstraintInstance::with_exportable(
            Arc::new(LimitedHingeConstraintData::default()),
            0,
            1,
            false,
        );
        assert!(!instance.runtime.is_empty());
        assert_eq!(instance.temps.len(), 10);
    }

    #[test]
    fn direct_solver_count_mirrors_into_the_instance() {
        // `hknpConstraint::_initCommon` copies the data's skip count into the
        // instance; ball-and-socket skips its two pivot/stabilization atoms.
        let mut data = BallAndSocketConstraintData::default();
        data.enable_direct_solver(true).unwrap();
        assert_eq!(data.num_non_directly_solved_atoms(), 2);
        let instance = ConstraintInstance::new(Arc::new(data), 0, 1);
        assert_eq!(instance.direct_solver_atoms_to_skip, 2);
        assert_eq!(instance.num_non_direct_solver_atoms(), 2);
    }

    #[test]
    fn disabled_direct_solver_reports_the_255_sentinel() {
        let data = BallAndSocketConstraintData::default();
        let instance = ConstraintInstance::new(Arc::new(data), 0, 1);
        assert_eq!(instance.direct_solver_atoms_to_skip, 0);
        // C++ `getNumNonDirectSolverAtoms` maps the 0 skip count to 255 ("no
        // direct solving"), which the dispatch walk reads as "build every atom".
        assert_eq!(instance.num_non_direct_solver_atoms(), 255);
    }

    #[test]
    #[should_panic(expected = "number of atoms to skip cannot be greater than 7")]
    fn six_dof_multi_motor_skip_of_eight_fails_the_instance_assert() {
        // A SixDof with two fixed linear axes (friction on all three), a stiff
        // spring, and three angular frictions compiles a nine-atom skip prefix
        // (transforms + stabilization + 3 lin-friction + spring + 3
        // ang-friction) with two solved DOFs (the two fixed linear axes). The
        // data support check accepts it (`0 < n < 256`), but the instance packs
        // the count into bits 5..7 (`setNumNonDirectSolverAtoms`), so >= 8 is
        // rejected — the data/instance gate divergence the task calls out.
        let mut data = SixDofConstraintData::default();
        data.set_axis_mode(AxisIdentifier::LinearX, AxisMode::Fixed);
        data.set_axis_mode(AxisIdentifier::LinearY, AxisMode::Fixed);
        for friction in data.blueprints.linear_frictions.iter_mut() {
            friction.max_friction_force = 1.0;
        }
        data.blueprints.stiff_spring.is_enabled = 1;
        data.blueprints.stiff_spring.max_length = 1.0;
        data.update_dirty_atoms();

        data.enable_direct_solver(true)
            .expect("configuration must be direct-solvable");
        assert!(
            data.num_non_directly_solved_atoms() >= 8,
            "test setup requires skip >= 8, got {}",
            data.num_non_directly_solved_atoms()
        );

        let _instance = ConstraintInstance::new(Arc::new(data), 0, 1);
    }

    #[test]
    fn make_header_writes_the_sdk_fields() {
        let mut instance =
            ConstraintInstance::new(Arc::new(BallAndSocketConstraintData::default()), 2, 5);
        instance.constraint_index = 7;
        instance.cell_index_a = 1;
        instance.cell_index_b = 3;
        instance.flags = 0b101;
        instance.is_link_flipped = true;

        let header = instance.make_header(11);
        assert_eq!(header.get_type(), SchemaType::Header);
        assert_eq!(header.body_a_solver_index, 2);
        assert_eq!(header.body_b_solver_index, 5);
        assert_eq!(header.cell_index_a, 1);
        assert_eq!(header.cell_index_b, 3);
        assert_eq!(header.num_temps, 3);
        assert_eq!(header.constraint_index, 7);
        assert_eq!(header.schema_size_div16, 11);
        assert_eq!(
            header.solver_result_striding,
            core::mem::size_of::<SolverResults>() as u8
        );
        assert_eq!(header.flags, 0b101);
        assert!(header.is_link_flipped());
        // Exportable constraints get a non-null layout sentinel.
        assert_ne!(header.solver_result, Default::default());

        let plain = ConstraintInstance::with_exportable(
            Arc::new(BallAndSocketConstraintData::default()),
            0,
            1,
            false,
        );
        let header = plain.make_header(0);
        assert_eq!(header.solver_result, Default::default());
        assert_eq!(header.num_temps, 3);
    }

    /// One row of the P4a 21-family matrix: the runtime bytes allocated when
    /// exportable / not, the runtime's result-slot count and the schema temps.
    struct FamilyCase {
        name: &'static str,
        data: Arc<dyn ConstraintData>,
        runtime_exportable: usize,
        runtime_plain: usize,
        results: usize,
        temps: usize,
    }

    fn family(
        name: &'static str,
        data: Arc<dyn ConstraintData>,
        (runtime_exportable, runtime_plain): (usize, usize),
        (results, temps): (usize, usize),
    ) -> FamilyCase {
        FamilyCase {
            name,
            data,
            runtime_exportable,
            runtime_plain,
            results,
            temps,
        }
    }

    /// Asserts the instance's runtime/temps/capacity match the SDK's
    /// `getRuntimeInfo` / `getConstraintInfo` reports for both export modes.
    fn assert_family(case: FamilyCase) {
        let mut info = ConstraintInfo::default();
        case.data.get_constraint_info(&mut info);

        let mut want_runtime = RuntimeInfo::default();
        case.data.get_runtime_info(true, &mut want_runtime);
        assert_eq!(
            want_runtime.size_of_external_runtime as usize, case.runtime_exportable,
            "{}: getRuntimeInfo(true) size",
            case.name
        );
        assert_eq!(
            want_runtime.num_solver_results as usize, case.results,
            "{}: getRuntimeInfo(true) result slots",
            case.name
        );
        assert_eq!(
            info.info.num_solver_elem_temps as usize, case.temps,
            "{}: ConstraintInfo temps",
            case.name
        );
        assert!(
            case.temps < 32,
            "{}: {}-bit temps do not fit the header's 5 bits",
            case.name,
            case.temps
        );
        assert!(
            info.info.num_solver_results as usize <= case.results,
            "{}: runtime results {} must cover the {} schema results",
            case.name,
            case.results,
            info.info.num_solver_results
        );

        for exportable in [true, false] {
            let mut runtime_info = RuntimeInfo::default();
            case.data.get_runtime_info(exportable, &mut runtime_info);
            let expected_runtime = if exportable {
                case.runtime_exportable
            } else {
                case.runtime_plain
            };
            let instance =
                ConstraintInstance::with_exportable(Arc::clone(&case.data), 2, 5, exportable);

            assert_eq!(
                instance.runtime.len(),
                expected_runtime,
                "{}: exportable={exportable} runtime bytes",
                case.name
            );
            assert_eq!(
                instance.runtime.len(),
                runtime_info.size_of_external_runtime as usize,
                "{}: exportable={exportable} matches getRuntimeInfo",
                case.name
            );
            assert_eq!(instance.runtime_info, runtime_info, "{}", case.name);
            assert_eq!(
                instance.temps.len(),
                case.temps,
                "{}: exportable={exportable} temps",
                case.name
            );
            assert_eq!(
                instance.temps.len(),
                info.info.num_solver_elem_temps as usize
            );
            assert_eq!(instance.num_temps as usize, case.temps, "{}", case.name);
            assert_eq!(instance.exportable, exportable);

            // Stream capacity = info + extra + (real 48B header - 32B prediction).
            assert_eq!(
                instance.schema_capacity_bytes(),
                (info.info.size_of_schemas + info.extra_schema_size + SOLVER_HEADER_EXTRA).max(0)
                    as usize,
                "{}: exportable={exportable} capacity",
                case.name
            );
            assert_eq!(
                instance.schema_capacity_bytes(),
                (info.info.size_of_schemas + info.extra_schema_size + 16) as usize,
                "{}: exportable={exportable} capacity formula",
                case.name
            );

            // The result region holds exactly `num_solver_results` slots.
            assert!(
                instance.runtime.len() >= runtime_info.num_solver_results as usize * 8,
                "{}: exportable={exportable} runtime too small for results",
                case.name
            );
            if runtime_info.num_solver_results > 0 {
                let last = runtime_info.num_solver_results as usize - 1;
                assert!(
                    instance.solver_results(last).is_some(),
                    "{}: exportable={exportable} result slot {last}",
                    case.name
                );
            } else {
                assert!(
                    instance.solver_results(0).is_none(),
                    "{}: exportable={exportable} has no result slots",
                    case.name
                );
            }
        }
    }

    #[test]
    fn family_matrix_runtime_results_and_temps() {
        let mut six = SixDofConstraintData::default();
        for axis in [
            AxisIdentifier::LinearX,
            AxisIdentifier::LinearY,
            AxisIdentifier::LinearZ,
            AxisIdentifier::AngularX,
            AxisIdentifier::AngularY,
            AxisIdentifier::AngularZ,
        ] {
            six.set_axis_mode(axis, AxisMode::Fixed);
        }
        assert_eq!(six.update_dirty_atoms(), UpdateAtomsResult::RuntimeChanged);

        let inner: Arc<dyn ConstraintData> = Arc::new(StiffSpringConstraintData::default());
        let cases = vec![
            family(
                "BallAndSocket",
                Arc::new(BallAndSocketConstraintData::default()),
                (24, 0),
                (3, 3),
            ),
            family(
                "Hinge",
                Arc::new(HingeConstraintData::default()),
                (40, 0),
                (5, 5),
            ),
            family(
                "LimitedHinge",
                Arc::new(LimitedHingeConstraintData::default()),
                (96, 96),
                (10, 10),
            ),
            // All-fixed 6DOF: reserves the extra 0x100 schema bytes / 4 temps
            // and always allocates its 19-slot runtime (plan §8.3).
            family("SixDof", Arc::new(six), (192, 192), (19, 10)),
            family(
                "Ragdoll",
                Arc::new(RagdollConstraintData::default()),
                (160, 160),
                (18, 18),
            ),
            family(
                "Fixed",
                Arc::new(FixedConstraintData::default()),
                (48, 0),
                (6, 6),
            ),
            family(
                "StiffSpring",
                Arc::new(StiffSpringConstraintData::default()),
                (8, 0),
                (1, 1),
            ),
            family(
                "Prismatic",
                Arc::new(PrismaticConstraintData::default()),
                (88, 88),
                (10, 10),
            ),
            family(
                "Pulley",
                Arc::new(PulleyConstraintData::default()),
                (8, 0),
                (1, 1),
            ),
            family(
                "RackAndPinion",
                Arc::new(RackAndPinionConstraintData::default()),
                (20, 20),
                (1, 1),
            ),
            family(
                "Rotational",
                Arc::new(RotationalConstraintData::default()),
                (24, 0),
                (3, 3),
            ),
            family(
                "PointToPath",
                Arc::new(PointToPathConstraintData::default()),
                (68, 68),
                (8, 8),
            ),
            family(
                "PointToPlane",
                Arc::new(PointToPlaneConstraintData::default()),
                (8, 0),
                (1, 1),
            ),
            family(
                "AngularFriction",
                Arc::new(AngularFrictionConstraintData::default()),
                (64, 64),
                (6, 6),
            ),
            family(
                "CogWheel",
                Arc::new(CogWheelConstraintData::default()),
                (32, 32),
                (1, 1),
            ),
            family(
                "Wheel",
                Arc::new(WheelConstraintData::default()),
                (48, 0),
                (6, 6),
            ),
            // Empty C++ runtime (sizeof == 1) with no solver results.
            family(
                "WheelFriction",
                Arc::new(WheelFrictionConstraintData::default()),
                (1, 0),
                (0, 2),
            ),
            family(
                "LinearSlack",
                Arc::new(LinearClearanceConstraintData::default()),
                (120, 120),
                (14, 14),
            ),
            family(
                "DeformableFixed",
                Arc::new(DeformableFixedConstraintData::default()),
                (48, 0),
                (6, 6),
            ),
            family(
                "Breakable",
                Arc::new(BreakableConstraintData::new(Some(Arc::clone(&inner)))),
                (8, 0),
                (1, 1),
            ),
            family(
                "Malleable",
                Arc::new(MalleableConstraintData::new(Some(inner), false)),
                (8, 0),
                (1, 1),
            ),
        ];

        let mut types: Vec<u8> = cases
            .iter()
            .map(|case| case.data.constraint_type() as u8)
            .collect();
        types.sort_unstable();
        assert_eq!(types, (0u8..=20).collect::<Vec<_>>());
        assert_eq!(
            cases[0].data.constraint_type(),
            ConstraintType::BallAndSocket
        );

        for case in cases {
            assert_family(case);
        }
    }
}
