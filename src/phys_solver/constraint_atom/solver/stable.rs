//! Stable in-place schema solvers (`hknpSolverFunction.hxx`): ball-socket and stiff spring.

use crate::base_math::{Mat3, Vec4};

use crate::phys_solver::constraint_atom::schema::{
    StableBallSocketSchema, StableStiffSpringSchema,
};
use crate::phys_solver::constraint_atom::solver::body::VelocityAccumulator;
use crate::phys_solver::constraint_atom::solver::internal::{
    EPS, apply_linear_impulse, clamp_scalar_bounds, cross3, dot3, estimate_future_transforms,
    estimate_future_transforms_and_velocities, from_quat, from_vec4, lane_mul3, rotate_inv_vec,
    rotate_vec, solve_linear_3d, to_quat, to_vec4,
};
use crate::phys_solver::constraint_atom::solver_info::SolverStepInfo;

/// `hknp1Lin2AngJacobian::computeDiag` — the linear direction must be unit
/// length; `w` is overwritten by the lane-maxed summed inverse mass.
fn compute_diag(
    jac_lin: Vec4,
    jac_ang_a: Vec4,
    jac_ang_b: Vec4,
    m_a: &VelocityAccumulator,
    m_b: &VelocityAccumulator,
) -> f32 {
    debug_assert!(
        (dot3(jac_lin, jac_lin) - 1.0).abs() < 0.01,
        "the linear part must be unit length"
    );
    let ang0 = lane_mul3(lane_mul3(jac_ang_a, jac_ang_a), m_a.inverse_inertia_mass);
    let ang1 = lane_mul3(lane_mul3(jac_ang_b, jac_ang_b), m_b.inverse_inertia_mass);
    let sum = ang0 + ang1;
    // `setW(sm)` keeps only `sm.w`, after `sm` is lane-maxed with `EPS_SQRD`.
    let w = (m_a.inverse_inertia_mass + m_b.inverse_inertia_mass)
        .w
        .max(EPS * EPS);
    // `horizontalAdd<4>` pairs the lanes: (x + y) + (z + w).
    (sum.x + sum.y) + (sum.z + w)
}

/// `hkVector4::setNormalizedEnsureUnitLength<3>`.
///
/// A squared length below `EPS_SQRD` yields the default `HK_QUADREAL_1000`
/// direction `(1, 0, 0, 0)` and a zero length; returns `(length, direction)`.
fn normalized_ensure_unit_length_3(v: Vec4) -> (f32, Vec4) {
    let len_sq = dot3(v, v);
    if len_sq < EPS * EPS {
        (0.0, Vec4::X)
    } else {
        let inv_len = 1.0 / len_sq.sqrt();
        (len_sq * inv_len, v * inv_len)
    }
}

/// `solveStableBallSocket`.
pub(crate) fn solve_stable_ball_socket(
    schema: &StableBallSocketSchema,
    info: &SolverStepInfo,
    m_a: &mut VelocityAccumulator,
    m_b: &mut VelocityAccumulator,
    temps: &mut [f32],
) {
    let (rot_a, trans_a, rot_b, trans_b) = estimate_future_transforms(
        info,
        m_a,
        to_quat(schema.core_q_world_a),
        m_b,
        to_vec4(schema.com_b_diff_a_in_world),
        to_quat(schema.core_q_world_b),
    );

    // Arms in world space (`_setRotatedDir` keeps the `w` lane).
    let mut d_a = rotate_vec(rot_a, to_vec4(schema.arm_vec_a));
    let mut d_b = rotate_vec(rot_b, to_vec4(schema.arm_vec_b));
    let arm_len_a = schema.arm_length_a();
    let arm_len_b = schema.arm_length_b();
    let v_arm_a = d_a * arm_len_a;
    let v_arm_b = d_b * arm_len_b;

    let v_com_ab = trans_b - trans_a;

    // error = (vArmB - vArmA) + vComAB
    let mut v_new_error = v_arm_b - v_arm_a;
    v_new_error += v_com_ab;

    let current_error = to_vec4(schema.current_error);
    let damping = current_error.w;
    let erp = schema.data1.x;
    let mut v_error = (v_new_error - current_error) * (damping * info.sub_step_inv_delta_time);
    v_error += current_error * erp;

    // Encode the arm length into the arms' `w` lane.
    d_a.w = arm_len_a;
    d_b.w = arm_len_b;

    solve_linear_3d(
        &Mat3::IDENTITY,
        schema.data1.z,
        schema.data1.w,
        d_a,
        d_b,
        v_error,
        schema.max_linear_impulse,
        schema.data1.y,
        rot_a,
        rot_b,
        m_a,
        m_b,
        temps,
        1.0,
    );
}

/// `solveStableStiffSpring`.
pub(crate) fn solve_stable_stiff_spring(
    schema: &StableStiffSpringSchema,
    info: &SolverStepInfo,
    m_a: &mut VelocityAccumulator,
    m_b: &mut VelocityAccumulator,
    temps: &mut [f32],
) {
    let f = estimate_future_transforms_and_velocities(
        info,
        m_a,
        to_quat(schema.core_q_world_a),
        m_b,
        to_vec4(schema.com_b_diff_a_in_world),
        to_quat(schema.core_q_world_b),
    );

    // Future pivots: rotate the scaled arm, then offset by the future COM.
    let arm_a = to_vec4(schema.arm_vec_a) * schema.arm_length_a();
    let mut future_arm_a = rotate_vec(f.rot_a, arm_a);
    let future_pivot_a = future_arm_a + f.trans_a;

    let arm_b = to_vec4(schema.arm_vec_b) * schema.arm_length_b();
    let future_arm_b = rotate_vec(f.rot_b, arm_b);
    let future_pivot_b = future_arm_b + f.trans_b;

    let mut distance_vec = future_pivot_a - future_pivot_b;

    // Pivot A is projected onto the plane normal to the cylinder axis.
    if schema.valid_pivot_axis_for_cylinder_in_a != 0 {
        // Mirrors the SDK, which passes the *future* rotation here.
        let (new_distance, new_arm_a) = schema.compute_new_pivot_a_and_vector_if_axis_given(
            from_quat(f.rot_a),
            from_vec4(f.trans_a),
            from_vec4(future_pivot_a),
            from_vec4(future_pivot_b),
            schema.pivot_axis_in_a_for_cylinder_limit,
            from_vec4(distance_vec),
        );
        distance_vec = to_vec4(new_distance);
        future_arm_a = to_vec4(new_arm_a);
    }

    // Distance error.
    let (distance_len, distance_dir) = normalized_ensure_unit_length_3(distance_vec);
    let min_rest_len = schema.data0.y;
    let max_rest_len = schema.data0.z;
    let mut rest_len = distance_len;
    if distance_len > max_rest_len {
        rest_len = max_rest_len;
    }
    if distance_len < min_rest_len {
        rest_len = min_rest_len;
    }
    let spring_bias = rest_len - distance_len;

    // Jacobian.
    let jac_lin_a = distance_dir;
    let jac_ang_a_neg = cross3(future_arm_a, distance_dir);
    let jac_ang_b = cross3(future_arm_b, distance_dir);

    let future_arm_local_a_neg = rotate_inv_vec(f.rot_a, jac_ang_a_neg);
    let future_arm_local_b = rotate_inv_vec(f.rot_b, jac_ang_b);

    // Clip the impulse magnitude against the implicit solver's maximum.
    let jb = compute_diag(
        jac_lin_a,
        future_arm_local_a_neg,
        future_arm_local_b,
        m_a,
        m_b,
    );
    // `computeDiag` never returns zero.
    let eff_mass = 1.0 / jb;
    let erp = schema.data0.w;
    let initial_pos_error = schema.com_b_diff_a_in_world.w;
    let damping = schema.damping;
    let mut max_impulse = erp * initial_pos_error
        + damping * info.sub_step_inv_delta_time * (spring_bias - initial_pos_error);
    max_impulse *= eff_mass;

    let impulse_mag = if schema.soft_limits_enabled != 0 {
        let proj_vel = f.projected_vel(distance_vec, future_arm_local_a_neg, future_arm_local_b);
        let mut impulse = spring_bias * schema.spring_constant + proj_vel * schema.spring_damping;
        impulse *= info.sub_step_delta_time; // force to impulse

        let abs_max = max_impulse.abs();
        impulse = clamp_scalar_bounds(impulse, -abs_max, abs_max);

        // Outside the [min, max] rest range only the inward impulse survives.
        if min_rest_len < max_rest_len {
            let avg_len = min_rest_len + (max_rest_len - min_rest_len) * 0.5;
            let impulse_pos = impulse.max(0.0);
            let impulse_neg = impulse.min(0.0);
            impulse = if distance_len > avg_len {
                impulse_neg
            } else {
                0.0
            };
            impulse = if distance_len < avg_len {
                impulse_pos
            } else {
                impulse
            };
        }
        impulse
    } else {
        max_impulse
    };

    // `hkSimdReal::isEqualZero` is an exact comparison (NaN counts as non-zero).
    if impulse_mag == 0.0 {
        return;
    }

    // Linear and local angular impulses.
    let imp_lin_a = jac_lin_a * impulse_mag;
    let imp_local_ang_a_neg = future_arm_local_a_neg * impulse_mag;
    let imp_local_ang_b = future_arm_local_b * impulse_mag;

    apply_linear_impulse(imp_lin_a, imp_local_ang_a_neg, imp_local_ang_b, m_a, m_b);

    temps[0] += impulse_mag;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::phys_solver::constraint_atom::atom::Vector4;

    const DT: f32 = 1.0 / 60.0;

    fn step_info() -> SolverStepInfo {
        SolverStepInfo {
            sub_step_delta_time: DT,
            sub_step_inv_delta_time: 60.0,
            delta_time: DT,
            num_steps: 1.0,
            inv_num_steps: 1.0,
            integrate_velocity_factor: 1.0,
            inv_integrate_velocity_factor: 1.0, // vFactor = 0
            rhs_factor_inv: DT,
        }
    }

    fn acc(inv_mass: f32, inv_inertia: Vec4) -> VelocityAccumulator {
        VelocityAccumulator {
            linear_vel: Vec4::ZERO,
            angular_vel: Vec4::ZERO,
            inverse_inertia_mass: Vec4::new(inv_inertia.x, inv_inertia.y, inv_inertia.z, inv_mass),
            sum_linear_vel: Vec4::ZERO,
            sum_angular_vel: Vec4::ZERO,
        }
    }

    fn v4(x: f32, y: f32, z: f32, w: f32) -> Vec4 {
        Vec4::new(x, y, z, w)
    }

    fn atom(v: Vec4) -> Vector4 {
        Vector4 {
            x: v.x,
            y: v.y,
            z: v.z,
            w: v.w,
        }
    }

    fn assert_close(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() < 1e-5,
            "expected {expected}, got {actual}"
        );
    }

    fn ball_schema(com_b: Vec4, damping: f32, erp: f32) -> StableBallSocketSchema {
        let mut s = StableBallSocketSchema::default();
        s.init_stable_ball_socket();
        s.set_data(erp, 1000.0, 1000.0, 1.0, 1.0);
        s.set_damping(damping);
        s.com_b_diff_a_in_world = atom(com_b);
        s
    }

    fn spring_schema(com_b: Vec4, min_len: f32, max_len: f32) -> StableStiffSpringSchema {
        let mut s = StableStiffSpringSchema::default();
        s.init_stable_stiff_spring();
        s.set_rest_lengths(min_len, max_len);
        s.com_b_diff_a_in_world = atom(com_b);
        s.damping = 1.0;
        s
    }

    #[test]
    fn ball_socket_resolves_initial_offset() {
        let info = step_info();
        let mut a = acc(0.5, Vec4::ONE);
        let mut b = acc(0.5, Vec4::ONE);
        // vNewError = (1,0,0); damping * 1/dt = 30.
        let schema = ball_schema(v4(1.0, 0.0, 0.0, 0.0), 0.5, 0.0);
        let mut temps = [0.0f32; 3];

        solve_stable_ball_socket(&schema, &info, &mut a, &mut b, &mut temps);

        assert_close(temps[0], 30.0);
        assert_close(temps[1], 0.0);
        assert_close(temps[2], 0.0);
        // K = diag(invMassA + invMassB) = 1, so lambda = bias.
        assert_close(a.linear_vel.x, 15.0);
        assert_close(b.linear_vel.x, -15.0);
        assert_close(a.angular_vel.z, 0.0);
    }

    #[test]
    fn ball_socket_zero_error_leaves_everything_untouched() {
        let info = step_info();
        let mut a = acc(0.5, Vec4::ONE);
        let mut b = acc(0.5, Vec4::ONE);
        let mut schema = ball_schema(v4(1.0, 0.0, 0.0, 0.0), 0.5, 0.0);
        schema.set_current_error(atom(v4(1.0, 0.0, 0.0, 0.0)));
        schema.set_damping(0.5);
        let mut temps = [7.0f32; 3];

        solve_stable_ball_socket(&schema, &info, &mut a, &mut b, &mut temps);

        assert_eq!(temps, [7.0; 3]);
        assert_eq!(a.linear_vel, Vec4::ZERO);
        assert_eq!(b.linear_vel, Vec4::ZERO);
    }

    #[test]
    fn ball_socket_arm_couples_into_angular_impulse() {
        let info = step_info();
        let mut a = acc(0.5, v4(2.0, 3.0, 4.0, 0.0));
        let mut b = acc(0.5, v4(2.0, 3.0, 4.0, 0.0));
        let mut schema = ball_schema(v4(1.0, 0.0, 0.0, 0.0), 0.5, 0.0);
        // Unit arm A along +y; arm B is zero.
        schema.arm_vec_a = atom(v4(0.0, 1.0, 0.0, 1.0));
        let mut temps = [0.0f32; 3];

        solve_stable_ball_socket(&schema, &info, &mut a, &mut b, &mut temps);

        // vError = (30, -30, 0); K = diag(5, 1, 3) with fA = 1.
        assert_close(temps[0], 6.0);
        assert_close(temps[1], -30.0);
        assert_close(temps[2], 0.0);
        assert_close(a.linear_vel.x, 3.0);
        assert_close(a.linear_vel.y, -15.0);
        // UA * lambda = (0, 0, -6); invInertiaA scales z by 4.
        assert_close(a.angular_vel.z, -24.0);
        assert_close(b.linear_vel.x, -3.0);
        assert_close(b.linear_vel.y, 15.0);
        assert_eq!(b.angular_vel, Vec4::ZERO);
    }

    #[test]
    fn ball_socket_temps_accumulate() {
        let info = step_info();
        let schema = ball_schema(v4(1.0, 0.0, 0.0, 0.0), 0.5, 0.0);
        let mut temps = [0.0f32; 3];

        {
            let mut a = acc(0.5, Vec4::ONE);
            let mut b = acc(0.5, Vec4::ONE);
            solve_stable_ball_socket(&schema, &info, &mut a, &mut b, &mut temps);
        }
        // Reset the bodies so the second call sees the same state.
        {
            let mut a = acc(0.5, Vec4::ONE);
            let mut b = acc(0.5, Vec4::ONE);
            solve_stable_ball_socket(&schema, &info, &mut a, &mut b, &mut temps);
        }

        assert_close(temps[0], 60.0);
    }

    #[test]
    fn stiff_spring_pulls_bodies_together() {
        let info = step_info();
        let mut a = acc(1.0, Vec4::ONE);
        let mut b = acc(1.0, Vec4::ONE);
        // distance 2, rest length 1 -> springBias = -1.
        let schema = spring_schema(v4(2.0, 0.0, 0.0, 0.0), 1.0, 1.0);
        let mut temps = [0.0f32; 1];

        solve_stable_stiff_spring(&schema, &info, &mut a, &mut b, &mut temps);

        // maxImpulse = (damping/dt) * bias * effMass = 60 * -1 * 0.5.
        assert_close(temps[0], -30.0);
        // impLin = distanceDir * impulse = (30, 0, 0); invMass = 1.
        assert_close(a.linear_vel.x, 30.0);
        assert_close(b.linear_vel.x, -30.0);
        assert_eq!(a.angular_vel, Vec4::ZERO);
    }

    #[test]
    fn stiff_spring_soft_limits_only_allow_inward_impulses() {
        let info = step_info();

        // Stretched beyond the max rest length: distance > average -> negative.
        {
            let mut a = acc(1.0, Vec4::ONE);
            let mut b = acc(1.0, Vec4::ONE);
            let mut schema = spring_schema(v4(4.0, 0.0, 0.0, 0.0), 1.0, 3.0);
            schema.soft_limits_enabled = 1;
            schema.spring_constant = 10.0;
            let mut temps = [0.0f32; 1];

            solve_stable_stiff_spring(&schema, &info, &mut a, &mut b, &mut temps);

            // impulse = springBias * k * dt = -1 * 10 * (1/60).
            assert_close(temps[0], -10.0 / 60.0);
            // distanceDir = (-1, 0, 0), invMass = 1 -> A moves +x, B -x.
            assert_close(a.linear_vel.x, 10.0 / 60.0);
            assert_close(b.linear_vel.x, -10.0 / 60.0);
        }

        // Compressed below the min rest length: distance < average -> positive.
        {
            let mut a = acc(1.0, Vec4::ONE);
            let mut b = acc(1.0, Vec4::ONE);
            let mut schema = spring_schema(v4(0.5, 0.0, 0.0, 0.0), 1.0, 3.0);
            schema.soft_limits_enabled = 1;
            schema.spring_constant = 10.0;
            let mut temps = [0.0f32; 1];

            solve_stable_stiff_spring(&schema, &info, &mut a, &mut b, &mut temps);

            // springBias = 1 - 0.5 = 0.5.
            assert_close(temps[0], 5.0 / 60.0);
            // distanceDir = (-1, 0, 0): A moves -x (away), B +x.
            assert_close(a.linear_vel.x, -5.0 / 60.0);
            assert_close(b.linear_vel.x, 5.0 / 60.0);
        }
    }

    #[test]
    fn stiff_spring_zero_distance_falls_back_to_unit_x() {
        let info = step_info();
        let mut a = acc(1.0, Vec4::ONE);
        let mut b = acc(1.0, Vec4::ONE);
        let mut schema = spring_schema(Vec4::ZERO, 1.0, 1.0);
        schema.soft_limits_enabled = 1;
        schema.spring_constant = 10.0;
        let mut temps = [0.0f32; 1];

        solve_stable_stiff_spring(&schema, &info, &mut a, &mut b, &mut temps);

        // distanceLen = 0, springBias = 1, fallback direction = +x.
        assert_close(temps[0], 10.0 / 60.0);
        assert_close(a.linear_vel.x, 10.0 / 60.0);
        assert_close(a.linear_vel.y, 0.0);
        assert_close(b.linear_vel.x, -10.0 / 60.0);
    }

    #[test]
    fn stiff_spring_zero_impulse_returns_early() {
        let info = step_info();
        let mut a = acc(1.0, Vec4::ONE);
        let mut b = acc(1.0, Vec4::ONE);
        // distance equals the rest length -> zero spring bias at rest.
        let mut schema = spring_schema(v4(1.0, 0.0, 0.0, 0.0), 1.0, 1.0);
        schema.soft_limits_enabled = 1;
        schema.spring_constant = 10.0;
        let mut temps = [5.0f32; 1];

        solve_stable_stiff_spring(&schema, &info, &mut a, &mut b, &mut temps);

        assert_eq!(temps, [5.0]);
        assert_eq!(a.linear_vel, Vec4::ZERO);
        assert_eq!(b.linear_vel, Vec4::ZERO);
    }

    #[test]
    fn stiff_spring_projects_pivot_onto_cylinder_axis_plane() {
        let info = step_info();
        let mut a = acc(1.0, Vec4::ONE);
        let mut b = acc(1.0, Vec4::ONE);
        // Pivot B is offset along +y only; projection onto the world +y plane
        // leaves a distance of 1, not sqrt(2).
        let mut schema = spring_schema(v4(1.0, 1.0, 0.0, 0.0), 2.0, 2.0);
        schema.valid_pivot_axis_for_cylinder_in_a = 1;
        schema.pivot_axis_in_a_for_cylinder_limit = atom(v4(0.0, 1.0, 0.0, 0.0));
        let mut temps = [0.0f32; 1];

        solve_stable_stiff_spring(&schema, &info, &mut a, &mut b, &mut temps);

        // Projected arm A = (0, 1, 0), distanceDir = (-1, 0, 0), bias = 1.
        // computeDiag = 1 (angular A) + 2 (invMassAB) = 3 -> effMass = 1/3.
        assert_close(temps[0], 20.0);
        assert_close(a.linear_vel.x, -20.0);
        assert_close(b.linear_vel.x, 20.0);
        assert_close(a.angular_vel.z, 20.0);
    }

    #[test]
    fn stiff_spring_temps_accumulate() {
        let info = step_info();
        let schema = spring_schema(v4(2.0, 0.0, 0.0, 0.0), 1.0, 1.0);
        let mut temps = [0.0f32; 1];

        {
            let mut a = acc(1.0, Vec4::ONE);
            let mut b = acc(1.0, Vec4::ONE);
            solve_stable_stiff_spring(&schema, &info, &mut a, &mut b, &mut temps);
        }
        {
            let mut a = acc(1.0, Vec4::ONE);
            let mut b = acc(1.0, Vec4::ONE);
            solve_stable_stiff_spring(&schema, &info, &mut a, &mut b, &mut temps);
        }

        assert_close(temps[0], -60.0);
    }
}
