//! Stable in-place schema solvers (`hknpSolverFunction.hxx`): ball-socket,
//! stiff spring and pulley.

use crate::base_math::{Mat3, Vec4, Vec4Ext};

use crate::phys_solver::constraint_atom::schema::stable::normalized_ensure_unit_length;
use crate::phys_solver::constraint_atom::schema::{
    StableBallSocketSchema, StablePulleySchema, StableStiffSpringSchema, TwoLinTwoAngJacobian,
};
use crate::phys_solver::constraint_atom::solver::body::VelocityAccumulator;
use crate::phys_solver::constraint_atom::solver::internal::{
    apply_linear_impulse, clamp_scalar_bounds, compute_diag, estimate_future_transforms,
    estimate_future_transforms_and_velocities, from_quat, from_vec4, reciprocal_set_zero,
    rotate_inv_vec, rotate_vec, solve_linear_3d, to_quat, to_vec4,
};
use crate::phys_solver::constraint_atom::solver_info::SolverStepInfo;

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

    // Arms in world space (`_setRotatedDir` fills all four lanes; the `w` lane is
    // overwritten below with the arm length).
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
    let (distance_len, distance_dir) = normalized_ensure_unit_length(from_vec4(distance_vec));
    let distance_dir = to_vec4(distance_dir);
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
    let jac_ang_a_neg = future_arm_a.cross3(distance_dir);
    let jac_ang_b = future_arm_b.cross3(distance_dir);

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

/// `hkVector4::normalizeWithLength<3, HK_ACC_FULL, HK_SQRT_SET_ZERO>` — the
/// vector is normalized in place (all four lanes are divided) and its 3-length
/// is returned; a zero-length vector becomes zero and returns length 0.
fn normalize_with_length3(v: &mut Vec4) -> f32 {
    let len_sq = v.dot3(*v);
    if len_sq == 0.0 {
        *v = Vec4::ZERO;
        return 0.0;
    }
    let len = len_sq.sqrt();
    *v /= len;
    len
}

/// `hknpSolver::applyImpulse2Lin2Ang`.
fn apply_impulse_2lin_2ang(
    imp: f32,
    jac: &TwoLinTwoAngJacobian,
    m_a: &mut VelocityAccumulator,
    m_b: &mut VelocityAccumulator,
    temp: &mut f32,
) {
    let imp_a = m_a.inverse_inertia_mass * imp;
    let imp_b = m_b.inverse_inertia_mass * imp;
    let lin_a = Vec4::splat(imp_a.w) * to_vec4(jac.linear[0]);
    let lin_b = Vec4::splat(imp_b.w) * to_vec4(jac.linear[1]);

    m_a.linear_vel += lin_a;
    m_b.linear_vel -= lin_b;
    m_a.angular_vel += imp_a * to_vec4(jac.angular[0]);
    m_b.angular_vel += imp_b * to_vec4(jac.angular[1]);
    *temp += imp;
}

/// `solveStablePulley`.
pub(crate) fn solve_stable_pulley(
    schema: &StablePulleySchema,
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

    let future_arm_a = rotate_vec(rot_a, to_vec4(schema.local_arm_a));
    let future_arm_b = rotate_vec(rot_b, to_vec4(schema.local_arm_b));
    let future_pivot_a = future_arm_a + trans_a;
    let future_pivot_b = future_arm_b + trans_b;

    let leverage = schema.com_b_diff_a_in_world.w;
    let erp_mul_initial_error = schema.fixed_pivot_a_diff_a_in_world.w;
    let damping = schema.fixed_pivot_b_diff_a_in_world.w;
    let rope_length = schema.local_arm_a.w;
    let initial_error = schema.local_arm_b.w;

    // The SDK's `normalizeWithLength` normalizes in place, so the Jacobian
    // keeps the normalized direction (the `w` lane included).
    let mut dir_a = to_vec4(schema.fixed_pivot_a_diff_a_in_world) - future_pivot_a;
    let mut dir_b = future_pivot_b - to_vec4(schema.fixed_pivot_b_diff_a_in_world);
    let l_a = normalize_with_length3(&mut dir_a);
    let l_b = normalize_with_length3(&mut dir_b);
    let current_error = l_a + leverage * l_b - rope_length;

    // A numerically zero direction falls back to the identity columns.
    if l_a < f32::EPSILON {
        dir_a = Vec4::new(1.0, 0.0, 0.0, 0.0); // identity column 0
    }
    if l_b < f32::EPSILON {
        dir_b = Vec4::new(-1.0, 0.0, 0.0, 0.0); // negated identity column 0
    }
    // The B linear part is scaled by the leverage.
    dir_b *= leverage;

    let jac = TwoLinTwoAngJacobian {
        linear: [from_vec4(dir_a), from_vec4(dir_b)],
        angular: [
            from_vec4(rotate_inv_vec(rot_a, future_arm_a.cross3(dir_a))),
            from_vec4(rotate_inv_vec(rot_b, future_arm_b.cross3(-dir_b))),
        ],
    };

    // `|linear| = 1` (except B's leverage), so only the angular terms need
    // the inverse inertia.
    let ang0 = to_vec4(jac.angular[0]) * to_vec4(jac.angular[0]) * m_a.inverse_inertia_mass;
    let ang1 = to_vec4(jac.angular[1]) * to_vec4(jac.angular[1]) * m_b.inverse_inertia_mass;
    let dot = (ang0 + ang1).horizontal_add3();
    let x = m_a.inverse_inertia_mass.w
        + m_b.inverse_inertia_mass.w * leverage * leverage
        + f32::EPSILON;
    let eff_mass = reciprocal_set_zero(dot + x);

    let rhs = erp_mul_initial_error
        + damping * info.sub_step_inv_delta_time * (current_error - initial_error);
    let impulse = eff_mass * rhs;

    apply_impulse_2lin_2ang(impulse, &jac, m_a, m_b, &mut temps[0]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base_math::Vec4;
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

    /// Pulley schema with identity core rotations. The `.w` lanes carry
    /// leverage / erp / damping / rope length / initial error.
    fn pulley_schema(
        com_b: Vec4,
        fixed_pivot_a: Vec4,
        fixed_pivot_b: Vec4,
        arm_a: Vec4,
        arm_b: Vec4,
    ) -> StablePulleySchema {
        StablePulleySchema {
            com_b_diff_a_in_world: atom(com_b),
            fixed_pivot_a_diff_a_in_world: atom(fixed_pivot_a),
            fixed_pivot_b_diff_a_in_world: atom(fixed_pivot_b),
            local_arm_a: atom(arm_a),
            local_arm_b: atom(arm_b),
            ..StablePulleySchema::default()
        }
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

    #[test]
    fn pulley_resolves_rope_error_without_arms() {
        let info = step_info();
        let mut a = acc(0.5, Vec4::ONE);
        let mut b = acc(0.5, Vec4::ONE);
        // Zero arms => future pivots are the COMs (A at origin, B at 0 . w is
        // the leverage and is carried into B's translation).
        let schema = pulley_schema(
            v4(0.0, 0.0, 0.0, 1.0), // leverage 1
            v4(1.0, 0.0, 0.0, 0.0), // erp * initialError 0
            v4(0.0, 0.0, 0.0, 1.0), // damping 1
            v4(0.0, 0.0, 0.0, 0.5), // rope length 0.5
            v4(0.0, 0.0, 0.0, 0.0), // initial error 0
        );
        let mut temps = [0.0f32; 1];

        solve_stable_pulley(&schema, &info, &mut a, &mut b, &mut temps);

        // linearDirectionA = (1,0,0) -> lA = 1, dirA = (1,0,0).
        // linearDirectionB = (0,0,0) -> lB = 0, fallback dirB = (-1,0,0) * leverage.
        // currentError = 1 + 1*0 - 0.5 = 0.5; rhs = 1 * 60 * 0.5 = 30.
        // Zero arms => angular Jacobian zero; K = 0.5 + 0.5*1^2 + EPS = 1 + EPS.
        let impulse = (1.0 / (1.0 + f32::EPSILON)) * 30.0;
        assert_close(temps[0], impulse);
        assert_close(a.linear_vel.x, 0.5 * impulse);
        assert_close(a.linear_vel.y, 0.0);
        assert_close(a.linear_vel.z, 0.0);
        // B's linear impulse is subtracted: -(-1 * 0.5 * impulse) = +.
        assert_close(b.linear_vel.x, 0.5 * impulse);
        assert_close(b.linear_vel.y, 0.0);
        assert_close(b.linear_vel.z, 0.0);
        assert_close(a.angular_vel.x, 0.0);
        assert_close(b.angular_vel.z, 0.0);
    }

    #[test]
    fn pulley_nonzero_arm_couples_into_angular_velocity() {
        let info = step_info();
        let mut a = acc(0.5, Vec4::ONE);
        let mut b = acc(0.5, Vec4::ONE);
        // Arm A points along local +y; B has no arm (and takes the fallback).
        let schema = pulley_schema(
            v4(0.0, 0.0, 0.0, 1.0),
            v4(1.0, 0.0, 0.0, 0.0),
            v4(0.0, 0.0, 0.0, 1.0),
            v4(0.0, 1.0, 0.0, 1.0), // rope length 1
            v4(0.0, 0.0, 0.0, 0.0),
        );
        let mut temps = [0.0f32; 1];

        solve_stable_pulley(&schema, &info, &mut a, &mut b, &mut temps);

        // futurePivotA = (0,1,0); dirA = (1,-1,0)/sqrt2, lA = sqrt2.
        // currentError = sqrt2 - 1; rhs = 60*(sqrt2 - 1).
        // jacAngA = (0,1,0) x dirA = (0,0,-1/sqrt2).
        // K = (1/sqrt2)^2 + 0.5 + 0.5*1^2 + EPS = 1.5 + EPS.
        let s = 1.0 / 2.0f32.sqrt();
        let impulse = (1.0 / (1.5 + f32::EPSILON)) * (60.0 * (2.0f32.sqrt() - 1.0));
        assert_close(temps[0], impulse);
        assert_close(a.linear_vel.x, 0.5 * impulse * s);
        assert_close(a.linear_vel.y, -0.5 * impulse * s);
        assert_close(a.linear_vel.z, 0.0);
        // UA * lambda = (0, 0, -impulse/sqrt2); identity inertia passes it through.
        assert_close(a.angular_vel.x, 0.0);
        assert_close(a.angular_vel.y, 0.0);
        assert_close(a.angular_vel.z, -impulse * s);
        assert_close(b.linear_vel.x, 0.5 * impulse);
        assert_close(b.linear_vel.y, 0.0);
        assert_close(b.angular_vel.z, 0.0);
    }

    #[test]
    fn pulley_leverage_scales_body_b_response() {
        // Arm B along +y; fixed pivot B at (1,0,0) makes dirB = (-1,1,0)/sqrt2,
        // so jacAngB = (0,1,0) x (-L*dirB) = (0,0,-L/sqrt2).
        // currentError = 1 + L*sqrt2 - 1 = L*sqrt2; rhs = 60*L*sqrt2.
        // K = (L/sqrt2)^2 + 0.5 + 0.5*L^2 + EPS = L^2 + 0.5 + EPS.
        let s = 1.0 / 2.0f32.sqrt();
        for &leverage in &[1.0f32, 2.0] {
            let info = step_info();
            let mut a = acc(0.5, Vec4::ONE);
            let mut b = acc(0.5, Vec4::ONE);
            let schema = pulley_schema(
                v4(0.0, 0.0, 0.0, leverage),
                v4(1.0, 0.0, 0.0, 0.0),
                v4(1.0, 0.0, 0.0, 1.0),
                v4(0.0, 0.0, 0.0, 1.0), // rope length 1
                v4(0.0, 1.0, 0.0, 0.0),
            );
            let mut temps = [0.0f32; 1];

            solve_stable_pulley(&schema, &info, &mut a, &mut b, &mut temps);

            let ang_z = -leverage * s;
            let inverse_mass = ang_z * ang_z + (0.5 + 0.5 * leverage * leverage + f32::EPSILON);
            let impulse = (1.0 / inverse_mass) * (60.0 * (leverage * 2.0f32.sqrt()));

            assert_close(temps[0], impulse);
            // body A is driven by dirA = (1,0,0).
            assert_close(a.linear_vel.x, 0.5 * impulse);
            assert_close(a.angular_vel.z, 0.0);
            // body B: linB = (0.5*impulse) * (-L/sqrt2, L/sqrt2, 0), subtracted.
            assert_close(b.linear_vel.x, 0.5 * impulse * leverage * s);
            assert_close(b.linear_vel.y, -0.5 * impulse * leverage * s);
            // angB = impulse * (0,0,-L/sqrt2).
            assert_close(b.angular_vel.z, -impulse * leverage * s);
            assert_close(b.angular_vel.x, 0.0);
        }
    }

    #[test]
    fn pulley_rope_length_and_initial_error_drive_the_rhs() {
        // Zero arms, lA = 1, lB = 0, leverage 1:
        // currentError = 1 - ropeLength; rhs = erp + damping*60*(currentError - initialError).
        let info = step_info();
        let run = |rope: f32, initial_error: f32, erp: f32| -> (f32, f32) {
            let mut a = acc(0.5, Vec4::ONE);
            let mut b = acc(0.5, Vec4::ONE);
            let schema = pulley_schema(
                v4(0.0, 0.0, 0.0, 1.0),
                v4(1.0, 0.0, 0.0, erp),
                v4(0.0, 0.0, 0.0, 1.0),
                v4(0.0, 0.0, 0.0, rope),
                v4(0.0, 0.0, 0.0, initial_error),
            );
            let mut temps = [0.0f32; 1];
            solve_stable_pulley(&schema, &info, &mut a, &mut b, &mut temps);
            (temps[0], a.linear_vel.x)
        };
        let eff_mass = 1.0 / (1.0 + f32::EPSILON);

        // rope 0.25 -> rhs 45.
        let imp = 45.0 * eff_mass;
        assert_close(run(0.25, 0.0, 0.0).0, imp);
        assert_close(run(0.25, 0.0, 0.0).1, 0.5 * imp);
        // rope 0.5 -> rhs 30 (rope length enters linearly).
        assert_close(run(0.5, 0.0, 0.0).0, 30.0 * eff_mass);
        // initialError cancels the 0.5 current error -> zero impulse.
        let (imp, vel) = run(0.5, 0.5, 0.0);
        assert_close(imp, 0.0);
        assert_close(vel, 0.0);
        // The erp term adds directly: rhs = 2.
        assert_close(run(0.5, 0.5, 2.0).0, 2.0 * eff_mass);
    }
}
