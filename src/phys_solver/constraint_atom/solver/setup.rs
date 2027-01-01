//! Constraint Jacobian setup (P4).
//!
//! Ports the per-constraint body of `hknpConstraintAtomSolverSetup::
//! buildJacobiansSt`: initialise the real 48-byte header, build the body
//! schemas through [`ConstraintData::build_jacobian`], size the stream and
//! fill `m_schemaSizeDiv16`. The world-level pieces of the C++ loop (cell
//! lookup, link flipping, constraint groups, modifier mass overrides) are P5/P7.
//!
//! Bodies passed here are **global** solver states: `AtomSolverBody.com` is the
//! world-space COM. The shifted inputs the builders expect
//! (`bodyB.com = comB - comA`, base transforms relative to COM A) are derived
//! per constraint, matching the SDK's large-world convention.

use std::sync::Arc;

use crate::base_math::{Mat3, Vec4};
use crate::phys_solver::constraint_atom::atom::{RotationMatrix3, Transform, Vector4};
use crate::phys_solver::constraint_atom::build::BuildInput;
use crate::phys_solver::constraint_atom::instance::ConstraintInstance;
use crate::phys_solver::constraint_atom::schema::JacobianHeaderSchema;
use crate::phys_solver::constraint_atom::solver::body::SolverBodyState;
use crate::phys_solver::constraint_atom::solver_info::AtomSolverSettings;

use super::super::build::BoundMotors;

/// Builds one constraint's schema stream from its global body states.
///
/// `temps` is cleared (a fresh frame's cold scratch buffer). The runtime is
/// **not** cleared: motor caches and last-angle state persist across frames in
/// the SDK, just as `hknpConstraint::m_runtime` does.
pub(crate) fn setup_constraint(
    instance: &mut ConstraintInstance,
    bodies: &[SolverBodyState],
    settings: &AtomSolverSettings,
) {
    instance.schema.clear();
    instance.temps.fill(0.0);

    let body_a = &bodies[instance.body_a];
    let body_b = &bodies[instance.body_b];

    let header = instance.make_header(0);
    let header_offset = instance.schema.push(&header);

    // Shifted views the builders expect.
    let mut shifted_a = body_a.body;
    shifted_a.com = Vec4::ZERO;
    let mut shifted_b = body_b.body;
    shifted_b.com = body_b.body.com - body_a.body.com;

    let base_a = base_transform(&shifted_a);
    let base_b = base_transform(&shifted_b);

    let data = Arc::clone(&instance.data);
    {
        // The direct-solver atom-count limit rides on the runtime view (see
        // `InstanceRuntime`); 255 (no direct solving) unless the instance was
        // built from direct-enabled data.
        let atom_limit = instance.num_non_direct_solver_atoms();
        let runtime = instance
            .runtime
            .view()
            .with_num_non_direct_atoms(atom_limit);
        let input = BuildInput {
            settings,
            body_a: &shifted_a,
            body_b: &shifted_b,
            base_a_diff_com_a: base_a,
            base_b_diff_com_a: base_b,
            runtime: Some(runtime),
            // Families that need motors/`Bridge` bind them from their own data
            // inside `build_jacobian`, so nothing is lost here.
            motors: BoundMotors::default(),
            com_a_in_world: vec_to_atom(body_a.body.com),
            bridge: None,
        };
        data.build_jacobian(&input, &mut instance.schema);
    }

    let schema_size = instance.schema.len();
    let capacity = instance.schema_capacity_bytes();
    assert_eq!(
        schema_size % 16,
        0,
        "schema stream must stay 16-byte aligned"
    );
    assert!(
        schema_size <= capacity,
        "constraint {} built {schema_size} schema bytes, exceeding the allocated {capacity} bytes",
        instance.constraint_index
    );
    let div16 = schema_size / 16;
    assert!(
        div16 < 256,
        "schema size {schema_size} does not fit in m_schemaSizeDiv16"
    );
    instance
        .schema
        .get_mut::<JacobianHeaderSchema>(header_offset)
        .schema_size_div16 = div16 as u8;
}

/// Builds every constraint in `instances`, in slice order (the serial path).
#[allow(dead_code)] // wired into the island solver in P4d/P5.
pub(crate) fn setup_constraints(
    instances: &mut [ConstraintInstance],
    bodies: &[SolverBodyState],
    settings: &AtomSolverSettings,
) {
    for instance in instances {
        setup_constraint(instance, bodies, settings);
    }
}

fn base_transform(body: &super::body::AtomSolverBody) -> Transform {
    // `AtomSolverBody.core_from_world` is world -> core; the base transform
    // stores world <- core rotation. Its translation is the body position
    // relative to COM A (`in.m_body*PositionDiffComA`), which is exactly the
    // shifted `com` the caller stored in the body.
    let world_from_core = body.core_from_world.transpose();
    Transform {
        rotation: rotation_from_mat3(world_from_core),
        translation: vec_to_atom(body.com),
    }
}

fn rotation_from_mat3(m: Mat3) -> RotationMatrix3 {
    RotationMatrix3 {
        col0: vec_to_atom(m.x_axis.extend(0.0)),
        col1: vec_to_atom(m.y_axis.extend(0.0)),
        col2: vec_to_atom(m.z_axis.extend(0.0)),
    }
}

fn vec_to_atom(v: Vec4) -> Vector4 {
    Vector4 {
        x: v.x,
        y: v.y,
        z: v.z,
        w: v.w,
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::arc_with_non_send_sync)] // families are single-threaded in this pipeline
    use super::*;
    use crate::phys_solver::constraint_atom::atom::Quaternion;
    use crate::phys_solver::constraint_atom::data::angular_friction::AngularFrictionConstraintData;
    use crate::phys_solver::constraint_atom::data::ball_and_socket::BallAndSocketConstraintData;
    use crate::phys_solver::constraint_atom::data::clearance::LinearClearanceConstraintData;
    use crate::phys_solver::constraint_atom::data::cog_wheel::CogWheelConstraintData;
    use crate::phys_solver::constraint_atom::data::deformable_fixed::DeformableFixedConstraintData;
    use crate::phys_solver::constraint_atom::data::fixed::FixedConstraintData;
    use crate::phys_solver::constraint_atom::data::hinge::HingeConstraintData;
    use crate::phys_solver::constraint_atom::data::limited_hinge::LimitedHingeConstraintData;
    use crate::phys_solver::constraint_atom::data::parametric_curve::LinearParametricCurve;
    use crate::phys_solver::constraint_atom::data::point_to_path::PointToPathConstraintData;
    use crate::phys_solver::constraint_atom::data::point_to_plane::PointToPlaneConstraintData;
    use crate::phys_solver::constraint_atom::data::prismatic::PrismaticConstraintData;
    use crate::phys_solver::constraint_atom::data::pulley::PulleyConstraintData;
    use crate::phys_solver::constraint_atom::data::rack_and_pinion::RackAndPinionConstraintData;
    use crate::phys_solver::constraint_atom::data::ragdoll::RagdollConstraintData;
    use crate::phys_solver::constraint_atom::data::rotational::RotationalConstraintData;
    use crate::phys_solver::constraint_atom::data::six_dof::SixDofConstraintData;
    use crate::phys_solver::constraint_atom::data::stiff_spring::StiffSpringConstraintData;
    use crate::phys_solver::constraint_atom::data::wheel::WheelConstraintData;
    use crate::phys_solver::constraint_atom::data::wrapper::{
        BreakableConstraintData, MalleableConstraintData,
    };
    use crate::phys_solver::constraint_atom::data::{ConstraintData, SolverResults};
    use crate::phys_solver::constraint_atom::schema::{
        HEADER_BLOCK_SIZE, JacobianSchema, SchemaType,
    };
    use crate::phys_solver::constraint_atom::solver::body::{AtomSolverBody, AtomSolverBodyType};
    use crate::phys_solver::constraint_atom::solver_info::AtomSolverSettings;
    use core::mem::size_of;

    fn settings() -> AtomSolverSettings {
        AtomSolverSettings {
            sub_step_delta_time: 1.0 / 120.0,
            micro_step_delta_time: 1.0 / 480.0,
            sub_step_inv_delta_time: 120.0,
            frame_delta_time: 1.0 / 30.0,
            frame_inv_delta_time: 30.0,
            inv_num_steps: 0.25,
            inv_num_steps_times_micro_steps: 0.0625,
            tau: 0.5,
            damping: 0.9,
            rhs_factor: (0.5 / 0.9) * 120.0,
            friction_rhs_factor: (0.25 / 0.9) * 120.0,
        }
    }

    fn body(pos: [f32; 3]) -> SolverBodyState {
        SolverBodyState::new(AtomSolverBody {
            body_type: AtomSolverBodyType::RigidBody,
            gravity_factor: 1.0,
            inverse_inertia_mass: Vec4::new(1.0, 1.0, 1.0, 1.0),
            linear_velocity: Vec4::ZERO,
            angular_velocity: Vec4::ZERO,
            com: Vec4::new(pos[0], pos[1], pos[2], 0.0),
            core_from_world: Mat3::IDENTITY,
            core_q_world: Quaternion::IDENTITY,
        })
    }

    fn bodies() -> [SolverBodyState; 2] {
        [body([0.0, 0.0, 0.0]), body([0.0, 2.0, 0.0])]
    }

    fn setup_into(data: Arc<dyn ConstraintData>) -> ConstraintInstance {
        let mut instance = ConstraintInstance::new(data, 0, 1);
        setup_constraint(&mut instance, &bodies(), &settings());
        instance
    }

    fn point_to_path() -> PointToPathConstraintData {
        let mut curve = LinearParametricCurve::default();
        curve.add_point(Vec4::new(0.0, 0.0, 0.0, 0.0));
        curve.add_point(Vec4::new(10.0, 0.0, 0.0, 0.0));
        PointToPathConstraintData {
            path: Some(Arc::new(curve)),
            ..PointToPathConstraintData::default()
        }
    }

    fn six_dof() -> SixDofConstraintData {
        let mut data = SixDofConstraintData::default();
        data.update_dirty_atoms();
        data
    }

    /// The invariants every setup run must satisfy: 16-byte aligned stream that
    /// fits the instance budget, and a header describing it.
    fn assert_well_formed(instance: &ConstraintInstance) {
        let len = instance.schema.len();
        let capacity = instance.schema_capacity_bytes();
        let ty = instance.data.constraint_type();
        assert_eq!(len % 16, 0, "{ty:?}: stream is not 16-byte aligned");
        assert!(len <= capacity, "{ty:?}: built {len} > {capacity} bytes");

        let header = instance.schema.get::<JacobianHeaderSchema>(0);
        assert_eq!(header.get_type(), SchemaType::Header, "{ty:?}");
        assert_eq!(header.body_a_solver_index, instance.body_a as u32);
        assert_eq!(header.body_b_solver_index, instance.body_b as u32);
        assert_eq!(header.cell_index_a, instance.cell_index_a);
        assert_eq!(header.cell_index_b, instance.cell_index_b);
        assert_eq!(header.schema_size_div16 as usize, len / 16, "{ty:?}");
        assert_eq!(header.num_temps, instance.num_temps, "{ty:?}");
        assert_eq!(header.constraint_index, instance.constraint_index);
        assert_eq!(
            header.solver_result_striding as usize,
            size_of::<SolverResults>()
        );
        assert_eq!(header.flags, instance.flags);
        assert!(!header.is_link_flipped());
    }

    #[test]
    fn header_is_48_bytes_with_sdk_field_offsets() {
        use core::mem::{offset_of, size_of};
        assert_eq!(size_of::<JacobianHeaderSchema>(), 48);
        assert_eq!(offset_of!(JacobianHeaderSchema, type_little_endian), 0);
        assert_eq!(offset_of!(JacobianHeaderSchema, solver_result_striding), 1);
        assert_eq!(offset_of!(JacobianHeaderSchema, flags), 2);
        assert_eq!(offset_of!(JacobianHeaderSchema, type_big_endian), 3);
        assert_eq!(offset_of!(JacobianHeaderSchema, body_a_solver_index), 4);
        assert_eq!(offset_of!(JacobianHeaderSchema, body_b_solver_index), 8);
        assert_eq!(offset_of!(JacobianHeaderSchema, cell_index_a), 12);
        assert_eq!(offset_of!(JacobianHeaderSchema, cell_index_b), 13);
        assert_eq!(offset_of!(JacobianHeaderSchema, schema_size_div16), 14);
        assert_eq!(offset_of!(JacobianHeaderSchema, num_temps), 15);
        assert_eq!(offset_of!(JacobianHeaderSchema, constraint_index), 16);
        assert_eq!(offset_of!(JacobianHeaderSchema, solver_result), 24);
        assert_eq!(offset_of!(JacobianHeaderSchema, header_flags), 32);
        assert_eq!(offset_of!(JacobianHeaderSchema, union_data), 40);
    }

    #[test]
    fn ball_socket_builds_48_plus_128_and_writes_the_header() {
        let instance = setup_into(Arc::new(BallAndSocketConstraintData::default()));
        assert_well_formed(&instance);

        assert_eq!(instance.schema.len(), HEADER_BLOCK_SIZE + 128);
        let header = instance.schema.get::<JacobianHeaderSchema>(0);
        assert_eq!(header.num_temps, 3);
        assert_eq!(header.schema_size_div16, 11);
        // The exportable instance gets a non-null results-pointer sentinel.
        assert_ne!(header.solver_result, Default::default());
        assert_eq!(
            instance.schema.schema_type_at(HEADER_BLOCK_SIZE),
            SchemaType::StableBallSocket
        );
    }

    #[test]
    fn limited_hinge_fits_its_budget() {
        let instance = setup_into(Arc::new(LimitedHingeConstraintData::default()));
        assert_well_formed(&instance);
        assert_eq!(instance.schema.len(), HEADER_BLOCK_SIZE + 304);
        assert_eq!(instance.schema.get::<JacobianHeaderSchema>(0).num_temps, 10);
    }

    #[test]
    fn point_to_path_custom_build_fits_its_budget() {
        // Point-to-path does not walk its atoms, so it exercises the custom
        // build path rather than the dispatch loop.
        let instance = setup_into(Arc::new(point_to_path()));
        assert_well_formed(&instance);
        assert_eq!(instance.schema.len(), HEADER_BLOCK_SIZE + 160);
    }

    #[test]
    fn setup_smoke_covers_every_constructible_family() {
        let inner: Arc<dyn ConstraintData> = Arc::new(StiffSpringConstraintData::default());
        let mut families: Vec<Arc<dyn ConstraintData>> = Vec::new();
        families.push(Arc::new(BallAndSocketConstraintData::default()));
        families.push(Arc::new(HingeConstraintData::default()));
        families.push(Arc::new(LimitedHingeConstraintData::default()));
        families.push(Arc::new(FixedConstraintData::default()));
        families.push(Arc::new(PrismaticConstraintData::default()));
        families.push(Arc::new(RagdollConstraintData::default()));
        families.push(Arc::new(RotationalConstraintData::default()));
        families.push(Arc::new(StiffSpringConstraintData::default()));
        families.push(Arc::new(PointToPlaneConstraintData::default()));
        families.push(Arc::new(PulleyConstraintData::default()));
        families.push(Arc::new(RackAndPinionConstraintData::default()));
        families.push(Arc::new(CogWheelConstraintData::default()));
        families.push(Arc::new(AngularFrictionConstraintData::default()));
        families.push(Arc::new(LinearClearanceConstraintData::default()));
        families.push(Arc::new(DeformableFixedConstraintData::default()));
        families.push(Arc::new(WheelConstraintData::default()));
        families.push(Arc::new(point_to_path()));
        families.push(Arc::new(six_dof()));
        families.push(Arc::new(BreakableConstraintData::new(Some(Arc::clone(
            &inner,
        )))));
        families.push(Arc::new(MalleableConstraintData::new(Some(inner), false)));

        for data in families {
            let instance = setup_into(data);
            assert_well_formed(&instance);
            assert!(
                instance.schema.len() > HEADER_BLOCK_SIZE,
                "{:?} produced the header only",
                instance.data.constraint_type()
            );
        }
    }

    #[test]
    fn repeated_setup_is_stable_and_clears_only_temps() {
        let mut instance = setup_into(Arc::new(BallAndSocketConstraintData::default()));
        let seeded = SolverResults {
            impulse_applied: 1.5,
            internal_solver_data: -2.5,
        };
        instance.runtime.set_solver_results(0, seeded);
        let runtime_before = instance.runtime.snapshot();
        instance.temps.fill(7.0);

        let expected_stream = format!("{:?}", instance.schema);
        let expected_header = *instance.schema.get::<JacobianHeaderSchema>(0);

        // Setup on a dirty instance: re-runs over its own output.
        setup_constraint(&mut instance, &bodies(), &settings());
        assert_eq!(format!("{:?}", instance.schema), expected_stream);
        assert_eq!(
            *instance.schema.get::<JacobianHeaderSchema>(0),
            expected_header
        );
        // Runtime (motor caches / results) persists; temps are per-frame scratch.
        assert_eq!(instance.runtime.snapshot(), runtime_before);
        assert_eq!(instance.runtime.solver_results(0), Some(seeded));
        assert!(instance.temps.iter().all(|&t| t == 0.0));

        // Explicit clear plus setup matches the identical stream.
        instance.schema.clear();
        setup_constraint(&mut instance, &bodies(), &settings());
        assert_eq!(format!("{:?}", instance.schema), expected_stream);
    }

    #[test]
    fn setup_constraints_matches_per_constraint_setup() {
        let data: Arc<dyn ConstraintData> = Arc::new(LimitedHingeConstraintData::default());
        let mut batch = vec![
            ConstraintInstance::new(Arc::clone(&data), 0, 1),
            ConstraintInstance::new(Arc::clone(&data), 1, 0),
        ];
        setup_constraints(&mut batch, &bodies(), &settings());

        for instance in &batch {
            let mut single =
                ConstraintInstance::new(Arc::clone(&data), instance.body_a, instance.body_b);
            setup_constraint(&mut single, &bodies(), &settings());
            assert_eq!(
                format!("{:?}", single.schema),
                format!("{:?}", instance.schema)
            );
        }
        // The result count each family asked for is reported by the header.
        assert_eq!(
            batch[0].schema.get::<JacobianHeaderSchema>(0).num_temps,
            batch[0].num_temps
        );
    }
}
