//! Special coupling builds: rack-and-pinion (or screw) and cog wheels.
//!
//! Ports `buildJacobianFromRackAndPinionAtom` and
//! `buildJacobianFromCogWheelAtom` from `hknpBuildJacobianFromAtoms.hxx`.
//! Both emit one `BilateralUserTau1D` row and keep their angle/revolution
//! bookkeeping in the instance runtime at the atom's byte offsets.

use crate::phys_solver::constraint_atom::atom::{
    CogWheelAtom, REAL_PI, RackAndPinionAtom, Transform, Vector4,
};
use crate::phys_solver::constraint_atom::schema::{
    BilateralUserTau1DSchema, OneLinTwoAngJacobian, SchemaStream, build_linear_and_rhs,
    build_linear_and_rhs_for_screw,
};

use super::dispatch::{BuildInput, add, column};
use super::{cross3, dot3, from_xyz, scale4, sub, xyz};

/// A signed atom offset as a buffer index; the data's finishing constructor
/// always stores the real offsets.
fn byte_offset(offset: i8, field: &str) -> usize {
    assert!(offset >= 0, "invalid {field} offset {offset}");
    offset as usize
}

/// Normalize a direction vector (`w` stays 0). A zero-length input maps to
/// zero — an intentional safe divergence from the SDK's debug length asserts
/// and release-time NaN — so degenerate constraint axes yield a zero Jacobian
/// row instead of poisoning the solve.
fn normalized(v: &Vector4) -> Vector4 {
    from_xyz(xyz(v).normalize_or_zero(), 0.0)
}

/// `buildJacobianFromRackAndPinionAtom` — schema 6 (or its screw variant).
pub(crate) fn build_jacobian_from_rack_and_pinion_atom(
    atom: &RackAndPinionAtom,
    base_a: &Transform,
    base_b: &Transform,
    input: &BuildInput,
    out: &mut SchemaStream,
) {
    let runtime = input.runtime;
    let initial_off = runtime.map(|_| {
        byte_offset(
            atom.mem_offset_to_initial_angle_offset,
            "RackAndPinion initial_angle_offset",
        )
    });
    let prev_off =
        runtime.map(|_| byte_offset(atom.mem_offset_to_prev_angle, "RackAndPinion prev_angle"));
    let revo_off = runtime.map(|_| {
        byte_offset(
            atom.mem_offset_to_revolution_counter,
            "RackAndPinion revolution_counter",
        )
    });

    let mut initial_angle_offset = match (runtime, initial_off) {
        (Some(rt), Some(offset)) => rt.read_f32(offset),
        _ => 0.0,
    };
    let mut prev_angle = match (runtime, prev_off) {
        (Some(rt), Some(offset)) => rt.read_f32(offset),
        _ => 0.0,
    };
    let mut revolution_counter = match (runtime, revo_off) {
        (Some(rt), Some(offset)) => rt.read_i32(offset),
        _ => 0,
    };

    let mut contact_a = base_a.translation;
    let mut contact_b = base_b.translation;
    let pinion_axis = column(&base_a.rotation, 0);
    let rack_axis = column(&base_b.rotation, 0);

    let mut cross = Vector4::ZERO;
    let arbitrary_axis;
    if atom.is_screw == 0 {
        cross = normalized(&cross3(&rack_axis, &pinion_axis));
        let shift = scale4(cross, atom.pinion_radius_or_screw_pitch);
        contact_a = add(&contact_a, &shift);
        contact_b = add(&contact_b, &shift);
        arbitrary_axis = cross;
    } else {
        // Leave the pivots on the rotation axis; use body B's col1 for the angle.
        arbitrary_axis = column(&base_b.rotation, 1);
    }

    let sinx = dot3(&arbitrary_axis, &column(&base_a.rotation, 1));
    let cosx = dot3(&arbitrary_axis, &column(&base_a.rotation, 2));
    let computed_angle = sinx.atan2(cosx);

    let diff = sub(&contact_b, &contact_a);
    let mut rhs = dot3(&diff, &rack_axis);

    // Initialize the runtime: a true zero angle becomes a tiny sentinel so the
    // next call sees a non-zero offset (the SDK uses `0.1 * epsilon`).
    if initial_angle_offset == 0.0 {
        let computed = computed_angle - rhs / atom.pinion_radius_or_screw_pitch;
        initial_angle_offset = if computed != 0.0 {
            computed
        } else {
            0.1 * f32::EPSILON
        };
        prev_angle = computed_angle;
        if let (Some(rt), Some(offset)) = (runtime, initial_off) {
            rt.write_f32(offset, initial_angle_offset);
        }
        if let (Some(rt), Some(offset)) = (runtime, prev_off) {
            rt.write_f32(offset, prev_angle);
        }
    }

    // Update the revolution counter (wrapping backwards/forwards).
    if REAL_PI < computed_angle - prev_angle {
        revolution_counter -= 1;
    }
    if computed_angle - prev_angle < -REAL_PI {
        revolution_counter += 1;
    }
    if let (Some(rt), Some(offset)) = (runtime, revo_off) {
        rt.write_i32(offset, revolution_counter);
    }

    prev_angle = computed_angle;
    if let (Some(rt), Some(offset)) = (runtime, prev_off) {
        rt.write_f32(offset, prev_angle);
    }

    let full_angle =
        computed_angle - initial_angle_offset + 2.0 * REAL_PI * revolution_counter as f32;
    let mut full_angular_rhs = full_angle * atom.pinion_radius_or_screw_pitch;

    let mut jac = OneLinTwoAngJacobian::ZERO;
    if atom.is_screw == 0 {
        let pinion_rhs_direction = cross3(&pinion_axis, &cross);
        let dot = dot3(&pinion_rhs_direction, &rack_axis);
        full_angular_rhs *= dot;
        build_linear_and_rhs(
            input.body_a,
            input.body_b,
            contact_a,
            contact_b,
            rack_axis,
            input.settings.rhs_factor,
            input.settings.damping,
            &mut jac,
        );
    } else {
        full_angular_rhs *= 0.5 / REAL_PI;
        build_linear_and_rhs_for_screw(
            input.body_a,
            input.body_b,
            contact_a,
            contact_b,
            rack_axis,
            input.settings.rhs_factor,
            input.settings.damping,
            atom.pinion_radius_or_screw_pitch,
            &mut jac,
        );
    }

    rhs -= full_angular_rhs;
    jac.set_rhs(rhs * input.settings.rhs_factor);

    let mut schema = BilateralUserTau1DSchema::default();
    schema.init_1d_bilateral_user_tau(
        jac,
        input.settings.tau * atom.tau_factor,
        input.settings.damping * atom.damping_factor,
    );
    out.push(&schema);
}

/// `buildJacobianFromCogWheelAtom` — schema 6.
pub(crate) fn build_jacobian_from_cog_wheel_atom(
    atom: &CogWheelAtom,
    base_a: &Transform,
    base_b: &Transform,
    input: &BuildInput,
    out: &mut SchemaStream,
) {
    let runtime = input.runtime;
    let initial_off = runtime.map(|_| {
        byte_offset(
            atom.mem_offset_to_initial_angle_offset,
            "CogWheel initial_angle_offset",
        )
    });
    let prev_off =
        runtime.map(|_| byte_offset(atom.mem_offset_to_prev_angle, "CogWheel prev_angle"));
    let revo_off = runtime.map(|_| {
        byte_offset(
            atom.mem_offset_to_revolution_counter,
            "CogWheel revolution_counter",
        )
    });

    let mut initial_angle_offset = [0.0f32; 2];
    let mut prev_angle = [0.0f32; 2];
    let mut revolution_counter = [0i32; 2];
    if let Some(rt) = runtime {
        if let Some(base) = initial_off {
            initial_angle_offset = [rt.read_f32(base), rt.read_f32(base + 4)];
        }
        if let Some(base) = prev_off {
            prev_angle = [rt.read_f32(base), rt.read_f32(base + 4)];
        }
        if let Some(base) = revo_off {
            revolution_counter = [rt.read_i32(base), rt.read_i32(base + 4)];
        }
    }

    let mut contact_a = base_a.translation;
    let mut contact_b = base_b.translation;

    let rotation_axis_a = column(&base_a.rotation, 0);
    let rotation_axis_b = column(&base_b.rotation, 0);

    let pos_diff = sub(&contact_b, &contact_a);

    let cross_a = cross3(&pos_diff, &rotation_axis_a);
    let cross_b = cross3(&rotation_axis_b, &pos_diff);
    let radius_a = normalized(&cross3(&rotation_axis_a, &cross_a));
    let radius_b = normalized(&cross3(&rotation_axis_b, &cross_b));

    contact_a = add(&contact_a, &scale4(radius_a, atom.cog_wheel_radius_a));
    contact_b = add(&contact_b, &scale4(radius_b, atom.cog_wheel_radius_b));

    let sin_a = dot3(&radius_a, &column(&base_a.rotation, 1));
    let cos_a = dot3(&radius_a, &column(&base_a.rotation, 2));
    let sin_b = dot3(&radius_b, &column(&base_b.rotation, 1));
    let cos_b = dot3(&radius_b, &column(&base_b.rotation, 2));
    let computed_angle = [sin_a.atan2(cos_a), sin_b.atan2(cos_b)];

    if initial_angle_offset[0] == 0.0 {
        for ((initial, prev), &computed) in initial_angle_offset
            .iter_mut()
            .zip(prev_angle.iter_mut())
            .zip(computed_angle.iter())
        {
            *initial = if computed != 0.0 {
                computed
            } else {
                0.1 * f32::EPSILON
            };
            *prev = computed;
        }
        if let (Some(rt), Some(base)) = (runtime, initial_off) {
            for (i, &value) in initial_angle_offset.iter().enumerate() {
                rt.write_f32(base + 4 * i, value);
            }
        }
        if let (Some(rt), Some(base)) = (runtime, prev_off) {
            for (i, &value) in prev_angle.iter().enumerate() {
                rt.write_f32(base + 4 * i, value);
            }
        }
    }

    for ((prev, counter), &computed) in prev_angle
        .iter_mut()
        .zip(revolution_counter.iter_mut())
        .zip(computed_angle.iter())
    {
        if REAL_PI < computed - *prev {
            *counter -= 1;
        }
        if computed - *prev < -REAL_PI {
            *counter += 1;
        }
    }
    if let (Some(rt), Some(base)) = (runtime, revo_off) {
        for (i, &value) in revolution_counter.iter().enumerate() {
            rt.write_i32(base + 4 * i, value);
        }
    }

    prev_angle = computed_angle;
    if let (Some(rt), Some(base)) = (runtime, prev_off) {
        for (i, &value) in prev_angle.iter().enumerate() {
            rt.write_f32(base + 4 * i, value);
        }
    }

    let full_angle_a =
        computed_angle[0] - initial_angle_offset[0] + 2.0 * REAL_PI * revolution_counter[0] as f32;
    let full_angle_b =
        computed_angle[1] - initial_angle_offset[1] + 2.0 * REAL_PI * revolution_counter[1] as f32;
    let full_angular_rhs_a = full_angle_a * atom.cog_wheel_radius_a;
    let mut full_angular_rhs_b = full_angle_b * atom.cog_wheel_radius_b;

    let direction_a = cross3(&rotation_axis_a, &radius_a);
    let direction_b = cross3(&rotation_axis_b, &radius_b);
    let direction = if dot3(&direction_a, &direction_b) <= 0.0 {
        normalized(&sub(&direction_a, &direction_b))
    } else {
        full_angular_rhs_b *= -1.0;
        normalized(&add(&direction_a, &direction_b))
    };

    let mut jac = OneLinTwoAngJacobian::ZERO;
    build_linear_and_rhs(
        input.body_a,
        input.body_b,
        contact_a,
        contact_b,
        direction,
        input.settings.rhs_factor,
        input.settings.damping,
        &mut jac,
    );

    let rhs = full_angular_rhs_a + full_angular_rhs_b;
    jac.set_rhs(-rhs * input.settings.rhs_factor);

    let mut schema = BilateralUserTau1DSchema::default();
    schema.init_1d_bilateral_user_tau(
        jac,
        input.settings.tau * atom.tau_factor,
        input.settings.damping * atom.damping_factor,
    );
    out.push(&schema);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base_math::{Mat3, Vec4};
    use crate::phys_solver::constraint_atom::atom::{Quaternion, RotationMatrix3};
    use crate::phys_solver::constraint_atom::data::ConstraintData;
    use crate::phys_solver::constraint_atom::data::cog_wheel::{
        CogWheelConstraintData, Runtime as CogRuntime,
    };
    use crate::phys_solver::constraint_atom::data::rack_and_pinion::{
        RackAndPinionConstraintData, Runtime as RackRuntime,
    };
    use crate::phys_solver::constraint_atom::schema::{JacobianSchema, SchemaType};
    use crate::phys_solver::constraint_atom::solver::body::{AtomSolverBody, AtomSolverBodyType};
    use crate::phys_solver::constraint_atom::solver_info::AtomSolverSettings;
    use crate::phys_solver::constraint_atom::{BoundMotors, InstanceRuntime};
    use core::cell::Cell;
    use core::mem::{offset_of, size_of};

    const RACK_INIT: usize = offset_of!(RackRuntime, initial_angle_offset);
    const RACK_PREV: usize = offset_of!(RackRuntime, prev_angle);
    const RACK_REVO: usize = offset_of!(RackRuntime, revolution_counter);
    const COG_INIT: usize = offset_of!(CogRuntime, initial_angle_offset);
    const COG_PREV: usize = offset_of!(CogRuntime, prev_angle);
    const COG_REVO: usize = offset_of!(CogRuntime, revolution_counter);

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

    fn cells(size: usize) -> Vec<Cell<u8>> {
        (0..size).map(|_| Cell::new(0)).collect()
    }

    fn assert_close(got: f32, want: f32) {
        assert!((got - want).abs() < 1e-4, "got {got}, want {want}");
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

    /// R_z(90°): X → Y, Y → −X, Z → Z.
    fn rz90_rotation() -> RotationMatrix3 {
        RotationMatrix3 {
            col0: Vector4 {
                x: 0.0,
                y: 1.0,
                z: 0.0,
                w: 0.0,
            },
            col1: Vector4 {
                x: -1.0,
                y: 0.0,
                z: 0.0,
                w: 0.0,
            },
            col2: Vector4 {
                x: 0.0,
                y: 0.0,
                z: 1.0,
                w: 0.0,
            },
        }
    }

    /// R_x(angle): X → X, Y → (0, cos, sin), Z → (0, −sin, cos).
    fn rx_rotation(angle: f32) -> RotationMatrix3 {
        let (sin, cos) = angle.sin_cos();
        RotationMatrix3 {
            col0: Vector4 {
                x: 1.0,
                y: 0.0,
                z: 0.0,
                w: 0.0,
            },
            col1: Vector4 {
                x: 0.0,
                y: cos,
                z: sin,
                w: 0.0,
            },
            col2: Vector4 {
                x: 0.0,
                y: -sin,
                z: cos,
                w: 0.0,
            },
        }
    }

    fn build(data: &dyn ConstraintData, input: &BuildInput) -> SchemaStream {
        let mut stream = SchemaStream::new();
        data.build_jacobian(input, &mut stream);
        stream
    }

    fn rack_data() -> RackAndPinionConstraintData {
        let mut data = RackAndPinionConstraintData::default();
        // pinion axis = X (body A), rack shift axis = Y (body B).
        data.atoms.transforms.transform_b.rotation = rz90_rotation();
        data
    }

    #[test]
    fn rack_and_pinion_rack_branch_builds_one_row() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0]);
        let b = body([1.0, 1.0, 1.0, 3.0]);
        let mut data = rack_data();
        data.atoms.transforms.transform_b.translation = Vector4 {
            x: 0.0,
            y: 2.0,
            z: 0.0,
            w: 0.0,
        };

        let stream = build(&data, &input(&s, &a, &b));
        assert_eq!(stream.len(), 64);
        let sc = stream.get::<BilateralUserTau1DSchema>(0);
        assert_eq!(sc.get_type(), SchemaType::BilateralUserTau1D);
        assert_xyz_close(&sc.jac.linear, [0.0, 1.0, 0.0]);
        // cross = Y × X = −Z moves both pivots by the unit pinion radius.
        assert_xyz_close(&sc.jac.angular[0], [1.0, 0.0, 0.0]);
        assert_xyz_close(&sc.jac.angular[1], [-1.0, 0.0, 0.0]);
        // diag = 1·1 + 1·1 + 2 + 3 = 7, effMass = 0.9 / 7.
        assert_close(sc.jac.eff_mass(), 0.9 / 7.0);
        // The first build sets the offset = π − 2, so the full angle (and the
        // angular rhs) exactly cancels the 2 m rack shift: rhs = 2 − 2 = 0.
        assert_close(sc.jac.rhs(), 0.0);
        assert_eq!(sc.tau, 0.8);
        assert_eq!(sc.damping, 0.9);
    }

    #[test]
    fn rack_and_pinion_screw_branch_scales_by_half_over_pi() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0]);
        let b = body([1.0, 1.0, 1.0, 3.0]);
        let mut data = RackAndPinionConstraintData::default();
        data.atoms.rack_and_pinion.is_screw = 1;
        data.atoms.transforms.transform_b.translation = Vector4 {
            x: 2.0,
            y: 0.0,
            z: 0.0,
            w: 0.0,
        };

        let stream = build(&data, &input(&s, &a, &b));
        assert_eq!(stream.len(), 64);
        let sc = stream.get::<BilateralUserTau1DSchema>(0);
        // Identity rotations: computed angle = π/2, the first build sets
        // offset = π/2 − 2, so the full angle is the 2 m shift. The screw
        // branch scales the angular rhs by 0.5/π.
        assert_close(sc.jac.rhs(), 2.0 - 1.0 / REAL_PI);
        assert_xyz_close(&sc.jac.linear, [1.0, 0.0, 0.0]);
        assert_xyz_close(&sc.jac.angular[0], [1.0, 0.0, 0.0]);
        assert_xyz_close(&sc.jac.angular[1], [-1.0, 0.0, 0.0]);
        assert_close(sc.jac.eff_mass(), 0.9 / 7.0);
    }

    #[test]
    fn rack_and_pinion_initializes_the_zero_angle_sentinel() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0]);
        let b = body([1.0, 1.0, 1.0, 3.0]);
        let data = RackAndPinionConstraintData::default();
        let cells = cells(size_of::<
            crate::phys_solver::constraint_atom::data::rack_and_pinion::Runtime,
        >());
        let runtime = InstanceRuntime::new(&cells);
        let inp = BuildInput {
            runtime: Some(runtime),
            ..input(&s, &a, &b)
        };

        let stream = build(&data, &inp);
        assert_eq!(stream.len(), 64);
        // Identity bases are parallel: computed angle 0, so the offset falls
        // back to the tiny sentinel and the previous angle is 0.
        assert_eq!(runtime.read_f32(RACK_INIT), 0.1 * f32::EPSILON);
        assert_eq!(runtime.read_f32(RACK_PREV), 0.0);
        assert_eq!(runtime.read_i32(RACK_REVO), 0);
    }

    #[test]
    fn rack_and_pinion_second_build_increments_the_revolution_counter() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0]);
        let b = body([1.0, 1.0, 1.0, 3.0]);
        let cells = cells(size_of::<
            crate::phys_solver::constraint_atom::data::rack_and_pinion::Runtime,
        >());
        let runtime = InstanceRuntime::new(&cells);
        let mut data = rack_data();
        data.atoms.transforms.transform_b.translation = Vector4 {
            x: 0.0,
            y: 2.0,
            z: 0.0,
            w: 0.0,
        };
        let inp = BuildInput {
            runtime: Some(runtime),
            ..input(&s, &a, &b)
        };

        // First build: computed angle π, offset π − 2 (rhs / pitch), previous
        // angle π.
        build(&data, &inp);
        assert_close(runtime.read_f32(RACK_INIT), REAL_PI - 2.0);
        assert_close(runtime.read_f32(RACK_PREV), REAL_PI);
        assert_eq!(runtime.read_i32(RACK_REVO), 0);

        // Rotate body A slightly: the angle snaps to −π+0.1, so the counter
        // wraps forwards and the full angle stays 2.1 (not −2π+2.1).
        data.atoms.transforms.transform_a.rotation = rx_rotation(0.1);
        let stream = build(&data, &inp);
        let sc = stream.get::<BilateralUserTau1DSchema>(0);
        assert_eq!(runtime.read_i32(RACK_REVO), 1);
        assert_close(runtime.read_f32(RACK_PREV), -REAL_PI + 0.1);
        // rhs = 2 (rack shift) − 2.1 (full angular rhs · dot).
        assert_close(sc.jac.rhs(), -0.1);
    }

    #[test]
    fn cog_wheel_default_builds_one_row_with_the_sentinel() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0]);
        let b = body([1.0, 1.0, 1.0, 3.0]);
        let data = CogWheelConstraintData::default();
        let cells = cells(size_of::<
            crate::phys_solver::constraint_atom::data::cog_wheel::Runtime,
        >());
        let runtime = InstanceRuntime::new(&cells);
        let inp = BuildInput {
            runtime: Some(runtime),
            ..input(&s, &a, &b)
        };

        let stream = build(&data, &inp);
        assert_eq!(stream.len(), 64);
        let sc = stream.get::<BilateralUserTau1DSchema>(0);
        assert_eq!(sc.get_type(), SchemaType::BilateralUserTau1D);
        assert_eq!(sc.tau, 0.8);
        assert_eq!(sc.damping, 0.9);
        // Coincident pivots and identical axes: both angles are 0.
        assert_eq!(runtime.read_f32(COG_INIT), 0.1 * f32::EPSILON);
        assert_eq!(
            runtime.read_f32(COG_INIT + size_of::<f32>()),
            0.1 * f32::EPSILON
        );
        assert_eq!(runtime.read_f32(COG_PREV), 0.0);
        assert_eq!(runtime.read_f32(COG_PREV + size_of::<f32>()), 0.0);
        assert_eq!(runtime.read_i32(COG_REVO), 0);
        assert_eq!(runtime.read_i32(COG_REVO + size_of::<i32>()), 0);
    }

    #[test]
    fn cog_wheel_direction_uses_the_direction_sign() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0]);
        let b = body([1.0, 1.0, 1.0, 3.0]);
        let inp = input(&s, &a, &b);

        // posDiff (1, 1, 0): directionA = directionB = +Z → sum.
        let mut data = CogWheelConstraintData::default();
        data.atoms.transforms.transform_b.rotation = rz90_rotation();
        data.atoms.transforms.transform_b.translation = Vector4 {
            x: 1.0,
            y: 1.0,
            z: 0.0,
            w: 0.0,
        };
        let stream = build(&data, &inp);
        assert_xyz_close(
            &stream.get::<BilateralUserTau1DSchema>(0).jac.linear,
            [0.0, 0.0, 1.0],
        );

        // posDiff (1, −1, 0): the two directions oppose → difference.
        let mut data = CogWheelConstraintData::default();
        data.atoms.transforms.transform_b.rotation = rz90_rotation();
        data.atoms.transforms.transform_b.translation = Vector4 {
            x: 1.0,
            y: -1.0,
            z: 0.0,
            w: 0.0,
        };
        let stream = build(&data, &inp);
        let sc = stream.get::<BilateralUserTau1DSchema>(0);
        assert_xyz_close(&sc.jac.linear, [0.0, 0.0, -1.0]);
        assert_xyz_close(&sc.jac.angular[0], [1.0, 0.0, 0.0]);
        assert_xyz_close(&sc.jac.angular[1], [-1.0, 0.0, 0.0]);
    }

    #[test]
    fn cog_wheel_second_build_increments_the_revolution_counter() {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0]);
        let b = body([1.0, 1.0, 1.0, 3.0]);
        let cells = cells(size_of::<
            crate::phys_solver::constraint_atom::data::cog_wheel::Runtime,
        >());
        let runtime = InstanceRuntime::new(&cells);
        let mut data = CogWheelConstraintData::default();
        data.atoms.transforms.transform_b.rotation = rz90_rotation();
        data.atoms.transforms.transform_b.translation = Vector4 {
            x: 1.0,
            y: 1.0,
            z: 0.0,
            w: 0.0,
        };
        let inp = BuildInput {
            runtime: Some(runtime),
            ..input(&s, &a, &b)
        };

        // First build: both angles π/2.
        build(&data, &inp);
        assert_close(runtime.read_f32(COG_INIT), 0.5 * REAL_PI);
        assert_close(runtime.read_f32(COG_INIT + size_of::<f32>()), 0.5 * REAL_PI);
        assert_eq!(runtime.read_i32(COG_REVO), 0);
        assert_eq!(runtime.read_i32(COG_REVO + size_of::<i32>()), 0);

        // Rotate body A by π−0.1: its angle snaps to just below −π/2, so the
        // counter wraps forwards and the full angle stays small.
        let theta = REAL_PI - 0.1;
        let expected = theta.cos().atan2(-theta.sin());
        data.atoms.transforms.transform_a.rotation = rx_rotation(theta);
        let stream = build(&data, &inp);
        let sc = stream.get::<BilateralUserTau1DSchema>(0);
        // Angle B is unchanged; angle A wraps.
        assert_close(runtime.read_f32(COG_PREV), expected);
        assert_close(runtime.read_f32(COG_PREV + size_of::<f32>()), 0.5 * REAL_PI);
        assert_eq!(runtime.read_i32(COG_REVO), 1);
        assert_eq!(runtime.read_i32(COG_REVO + size_of::<i32>()), 0);
        let full_angle_a = expected - 0.5 * REAL_PI + 2.0 * REAL_PI;
        assert_close(sc.jac.rhs(), -full_angle_a);
    }
}
