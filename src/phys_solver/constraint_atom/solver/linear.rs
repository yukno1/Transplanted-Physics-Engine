//! Linear schema solvers (`hknpSolverFunction.hxx` linear/limits/friction).
//!
//! These functions consume the schema structs produced by P3 and update the
//! two velocity accumulators plus the scalar `temps` slots exactly in the
//! order of `hknpSolverFunction.hxx`.

use crate::phys_solver::constraint_atom::schema::{
    Bilateral1DSchema, BilateralUserTau1DSchema, Friction1DSchema, LinearLimits1DSchema,
    LinearMotor1DSchema,
};
use crate::phys_solver::constraint_atom::solver::body::VelocityAccumulator;
use crate::phys_solver::constraint_atom::solver::internal::{
    apply_impulse, get_linear_dv0, get_linear_dv0_user_tau,
    get_linear_dv0_user_tau_with_custom_rhs, sdk_scalar_max, sdk_scalar_min,
};
use crate::phys_solver::constraint_atom::solver_info::SolverStepInfo;

/// `solve1dLinLimits`.
pub(crate) fn solve_1d_linear_limits(
    schema: &LinearLimits1DSchema,
    info: &SolverStepInfo,
    m_a: &mut VelocityAccumulator,
    m_b: &mut VelocityAccumulator,
    temps: &mut [f32],
) {
    let jac = &schema.jac;
    let tau = schema.tau;
    let rhs = jac.rhs();

    // ruReal = rhs - hadd3(svel4 + vel4). Evaluating the shared RHS-update
    // helper with tau = damping = 1 leaves exactly that sum (multiplying by
    // one is exact), so both quantities come from the same SDK formula.
    let ru_real = get_linear_dv0_user_tau_with_custom_rhs(jac, m_a, m_b, info, 1.0, 1.0, rhs);
    let dv = get_linear_dv0_user_tau_with_custom_rhs(jac, m_a, m_b, info, tau, schema.damping, rhs);

    // Read the applied impulse once: the max block below uses this original
    // value and its impulse formula does not subtract it (SDK behaviour).
    let applied = temps[0];
    let neg_applied = -applied;
    {
        let impulse = (dv - schema.min_rhs * tau) * jac.eff_mass();
        if impulse > neg_applied && (applied != 0.0 || ru_real >= schema.min_rhs) {
            apply_impulse(impulse, jac, m_a, m_b, &mut temps[0]);
        }
    }
    {
        let impulse = (dv - schema.max_rhs * tau) * jac.eff_mass();
        if impulse < neg_applied && (applied != 0.0 || ru_real <= schema.max_rhs) {
            apply_impulse(impulse, jac, m_a, m_b, &mut temps[0]);
        }
    }
}

/// `solve1dBilateral`.
pub(crate) fn solve_1d_bilateral(
    schema: &Bilateral1DSchema,
    m_a: &mut VelocityAccumulator,
    m_b: &mut VelocityAccumulator,
    temps: &mut [f32],
) {
    let impulse = get_linear_dv0(&schema.jac, m_a, m_b) * schema.jac.eff_mass();
    apply_impulse(impulse, &schema.jac, m_a, m_b, &mut temps[0]);
}

/// `solve1dBilateralWithImpulseLimit`.
pub(crate) fn solve_1d_bilateral_with_limit(
    schema: &Bilateral1DSchema,
    m_a: &mut VelocityAccumulator,
    m_b: &mut VelocityAccumulator,
    temps: &mut [f32],
) {
    let impulse = get_linear_dv0(&schema.jac, m_a, m_b) * schema.jac.eff_mass();
    let applied = temps[0];

    let max_impulse = schema.jac.user_value();
    // SDK: setMax(minImpulse) then setMin(maxImpulse), both relative to the
    // impulse already applied in earlier sub-steps. Either intrinsic keeps its
    // second operand when an input is NaN, unlike `f32::max`/`f32::min`.
    let min = -max_impulse - applied;
    let max = max_impulse - applied;
    let impulse = sdk_scalar_min(sdk_scalar_max(impulse, min), max);

    apply_impulse(impulse, &schema.jac, m_a, m_b, &mut temps[0]);
}

/// `solve1dBilateralUserTau`.
pub(crate) fn solve_1d_bilateral_user_tau(
    schema: &BilateralUserTau1DSchema,
    info: &SolverStepInfo,
    m_a: &mut VelocityAccumulator,
    m_b: &mut VelocityAccumulator,
    temps: &mut [f32],
) {
    let dv = get_linear_dv0_user_tau(&schema.jac, m_a, m_b, info, schema.tau, schema.damping);
    let impulse = dv * schema.jac.eff_mass();
    apply_impulse(impulse, &schema.jac, m_a, m_b, &mut temps[0]);
}

/// `solve1dFriction`.
pub(crate) fn solve_1d_friction(
    schema: &Friction1DSchema,
    m_a: &mut VelocityAccumulator,
    m_b: &mut VelocityAccumulator,
    temps: &mut [f32],
) {
    let mut imp0 = get_linear_dv0(&schema.jac, m_a, m_b) * schema.jac.eff_mass();
    let fimp0 = imp0.abs();
    if fimp0 > schema.max_impulse {
        let factor = schema.max_impulse / fimp0;
        // `setFlipSign(maxImpulse, imp0)`: flip the stored sign only.
        imp0 = if imp0 < 0.0 {
            -schema.max_impulse
        } else {
            schema.max_impulse
        };
        temps[1] = factor;
    } else {
        temps[1] = 1.0;
    }
    apply_impulse(imp0, &schema.jac, m_a, m_b, &mut temps[0]);
}

/// `solve1dLinearMotor`.
pub(crate) fn solve_1d_linear_motor(
    schema: &LinearMotor1DSchema,
    info: &SolverStepInfo,
    current_step: i32,
    m_a: &mut VelocityAccumulator,
    m_b: &mut VelocityAccumulator,
    temps: &mut [f32],
) {
    let motor = &schema.motor_solver_info;
    let jac = &schema.jac;

    let dv0 = get_linear_dv0_user_tau_with_custom_rhs(
        jac,
        m_a,
        m_b,
        info,
        motor.tau,
        motor.damping,
        jac.rhs(),
    ) + motor.target_velocity_factor * motor.velocity * (current_step + 1) as f32;
    let mut impulse = dv0 * jac.eff_mass();

    // SDK non-HK_EXPENSIVE_FLOAT_IF branch; temps[1] is the used impulse factor.
    if impulse > motor.max_impulse_per_substep {
        temps[1] = motor.max_impulse_per_substep / impulse;
        impulse = motor.max_impulse_per_substep;
    } else if impulse < motor.min_impulse_per_substep {
        temps[1] = motor.min_impulse_per_substep / impulse;
        impulse = motor.min_impulse_per_substep;
    } else {
        temps[1] = 1.0;
    }

    apply_impulse(impulse, jac, m_a, m_b, &mut temps[0]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base_math::Vec4;
    use crate::phys_solver::constraint_atom::atom::Vector4;
    use crate::phys_solver::constraint_atom::schema::{OneDMotorSolverInfo, OneLinTwoAngJacobian};

    fn motor_schema(jac: OneLinTwoAngJacobian, motor: OneDMotorSolverInfo) -> LinearMotor1DSchema {
        LinearMotor1DSchema {
            jac,
            motor_solver_info: motor,
            padding: [0.0; 2],
        }
    }

    fn v(x: f32, y: f32, z: f32) -> Vector4 {
        Vector4 { x, y, z, w: 0.0 }
    }

    fn accum(inv_mass: f32) -> VelocityAccumulator {
        VelocityAccumulator {
            linear_vel: Vec4::ZERO,
            angular_vel: Vec4::ZERO,
            inverse_inertia_mass: Vec4::new(0.0, 0.0, 0.0, inv_mass),
            sum_linear_vel: Vec4::ZERO,
            sum_angular_vel: Vec4::ZERO,
        }
    }

    fn jac_along_x(eff_mass: f32) -> OneLinTwoAngJacobian {
        let mut jac = OneLinTwoAngJacobian::ZERO;
        jac.linear = v(1.0, 0.0, 0.0);
        jac.set_eff_mass(eff_mass);
        jac
    }

    fn step_info(inv_integrate_velocity_factor: f32) -> SolverStepInfo {
        SolverStepInfo {
            sub_step_delta_time: 1.0 / 60.0,
            sub_step_inv_delta_time: 60.0,
            delta_time: 1.0 / 60.0,
            num_steps: 1.0,
            inv_num_steps: 1.0,
            integrate_velocity_factor: 0.0,
            inv_integrate_velocity_factor,
            rhs_factor_inv: 0.0,
        }
    }

    fn close(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() < 1e-6,
            "actual {actual} expected {expected}"
        );
    }

    #[test]
    fn bilateral_zeroes_relative_velocity() {
        let schema = Bilateral1DSchema {
            jac: jac_along_x(0.5),
        };
        let mut a = accum(1.0);
        let mut b = accum(1.0);
        a.linear_vel = Vec4::new(1.0, 0.0, 0.0, 0.0);
        let mut temps = [0.0f32; 2];

        solve_1d_bilateral(&schema, &mut a, &mut b, &mut temps);

        // dv = rhs - (vA - vB) = -1, impulse = dv * effMass = -0.5; the
        // applied impulse is negative because it cancels A's positive motion.
        close(a.linear_vel.x, 0.5);
        close(b.linear_vel.x, 0.5);
        close(temps[0], -0.5);
    }

    #[test]
    fn bilateral_angular_arms_and_accumulation_across_calls() {
        let mut jac = jac_along_x(0.5);
        // Keep the effective mass in angular[0].w while adding the arm.
        jac.angular[0] = Vector4 {
            x: 0.0,
            y: 1.0,
            z: 0.0,
            w: 0.5,
        };
        let schema = Bilateral1DSchema { jac };
        let mut a = accum(1.0);
        let mut b = accum(1.0);
        a.inverse_inertia_mass = Vec4::new(1.0, 1.0, 1.0, 1.0);
        b.inverse_inertia_mass = Vec4::new(1.0, 1.0, 1.0, 1.0);
        a.linear_vel = Vec4::new(1.0, 0.0, 0.0, 0.0);
        a.angular_vel = Vec4::new(0.0, 1.0, 0.0, 0.0);
        let mut temps = [0.0f32; 2];

        // Projection = linear 1 + angular 1 = 2 => impulse -1.
        solve_1d_bilateral(&schema, &mut a, &mut b, &mut temps);
        close(temps[0], -1.0);
        close(a.linear_vel.x, 0.0);
        close(a.angular_vel.y, 0.0);
        close(b.linear_vel.x, 1.0);

        // Projection is now vA.x - vB.x = -1 => dv = 1, impulse 0.5.
        solve_1d_bilateral(&schema, &mut a, &mut b, &mut temps);
        close(a.linear_vel.x, 0.5);
        close(b.linear_vel.x, 0.5);
        close(a.angular_vel.y, 0.5);
        close(temps[0], -0.5); // accumulated across both calls
    }

    #[test]
    fn bilateral_with_limit_clamps_to_remaining_budget() {
        let mut jac = jac_along_x(1.0);
        jac.set_user_value(1.0);
        let schema = Bilateral1DSchema { jac };

        // Raw impulse +1 with 0.6 already applied: budget is 1.0 - 0.6 = 0.4.
        let mut a = accum(1.0);
        let mut b = accum(1.0);
        a.linear_vel = Vec4::new(-1.0, 0.0, 0.0, 0.0);
        let mut temps = [0.6f32, 0.0];
        solve_1d_bilateral_with_limit(&schema, &mut a, &mut b, &mut temps);
        close(temps[0], 1.0);
        close(a.linear_vel.x, -0.6);
        close(b.linear_vel.x, -0.4);

        // Symmetric side: raw impulse -1 with -0.6 applied.
        let mut a = accum(1.0);
        let mut b = accum(1.0);
        a.linear_vel = Vec4::new(1.0, 0.0, 0.0, 0.0);
        let mut temps = [-0.6f32, 0.0];
        solve_1d_bilateral_with_limit(&schema, &mut a, &mut b, &mut temps);
        close(temps[0], -1.0);
        close(a.linear_vel.x, 0.6);
        close(b.linear_vel.x, 0.4);
    }

    #[test]
    fn bilateral_with_limit_nan_inputs_keep_the_second_operand() {
        // The SDK clamp is `_mm_max_ps(impulse, min)` then `_mm_min_ps(.., max)`;
        // either intrinsic returns its second operand when an input is NaN.
        assert!(sdk_scalar_max(1.0, f32::NAN).is_nan());
        assert_eq!(sdk_scalar_max(f32::NAN, 1.0), 1.0);
        assert!(sdk_scalar_min(1.0, f32::NAN).is_nan());
        assert_eq!(sdk_scalar_min(f32::NAN, 1.0), 1.0);

        // NaN impulse with finite bounds: setMax keeps the min bound.
        let mut jac = jac_along_x(1.0);
        jac.set_user_value(1.0);
        let schema = Bilateral1DSchema { jac };
        let mut a = accum(1.0);
        let mut b = accum(1.0);
        a.linear_vel = Vec4::new(f32::NAN, 0.0, 0.0, 0.0);
        let mut temps = [0.0f32; 2];
        solve_1d_bilateral_with_limit(&schema, &mut a, &mut b, &mut temps);
        close(temps[0], -1.0);

        // NaN impulse bound: setMax keeps its NaN second operand, and the
        // subsequent setMin keeps the (already NaN) first operand untouched.
        let mut jac = jac_along_x(1.0);
        jac.set_user_value(f32::NAN);
        let schema = Bilateral1DSchema { jac };
        let mut a = accum(1.0);
        let mut b = accum(1.0);
        a.linear_vel = Vec4::new(-1.0, 0.0, 0.0, 0.0);
        let mut temps = [0.0f32; 2];
        solve_1d_bilateral_with_limit(&schema, &mut a, &mut b, &mut temps);
        assert!(temps[0].is_nan());
        assert!(a.linear_vel.x.is_nan());
        assert!(b.linear_vel.x.is_nan());

        // NaN max bound only (`inf - inf`): setMax passes the finite impulse
        // but setMin keeps its NaN second operand. Rust's `f32::min` would
        // instead return the finite impulse.
        let mut jac = jac_along_x(1.0);
        jac.set_user_value(f32::INFINITY);
        let schema = Bilateral1DSchema { jac };
        let mut a = accum(1.0);
        let mut b = accum(1.0);
        a.linear_vel = Vec4::new(-1.0, 0.0, 0.0, 0.0);
        let mut temps = [f32::INFINITY, 0.0];
        solve_1d_bilateral_with_limit(&schema, &mut a, &mut b, &mut temps);
        assert!(temps[0].is_nan());
        assert!(a.linear_vel.x.is_nan());
    }

    #[test]
    fn bilateral_user_tau_weights_sum_and_current_velocities() {
        let mut jac = jac_along_x(0.5);
        jac.set_rhs(0.0);
        let schema = BilateralUserTau1DSchema {
            jac,
            tau: 0.5,
            damping: 0.9,
            padding: [0.0; 2],
        };
        let info = step_info(2.0);
        let mut a = accum(1.0);
        let mut b = accum(1.0);
        a.linear_vel = Vec4::new(1.0, 0.0, 0.0, 0.0);
        a.sum_linear_vel = Vec4::new(0.5, 0.0, 0.0, 0.0);
        let mut temps = [0.0f32; 2];

        solve_1d_bilateral_user_tau(&schema, &info, &mut a, &mut b, &mut temps);

        // vel4 = 1 - 0.5 = 0.5; svel4 = 0.5 * 2 = 1;
        // dv = tau*svel4 + damping*vel4 = 0.5 + 0.45 = 0.95 (negated by rhs=0).
        let dv = -(0.5 * 1.0 + 0.9 * 0.5);
        close(temps[0], dv * 0.5);
        close(a.linear_vel.x, 1.0 + dv * 0.5);
        close(b.linear_vel.x, -dv * 0.5);
    }

    #[test]
    fn linear_limits_min_side_clamps() {
        let schema = LinearLimits1DSchema {
            jac: jac_along_x(1.0),
            min_rhs: -1.0,
            max_rhs: -2.0, // only the min block can fire (ruReal = -0.5 >= -1)
            tau: 1.0,
            damping: 1.0,
        };
        let info = step_info(1.0);
        let mut a = accum(0.5);
        let mut b = accum(0.5);
        a.linear_vel = Vec4::new(0.5, 0.0, 0.0, 0.0);
        let mut temps = [0.0f32; 2];

        solve_1d_linear_limits(&schema, &info, &mut a, &mut b, &mut temps);

        // dv = -0.5, ruReal = -0.5; min impulse = -0.5 + 1 = 0.5.
        close(temps[0], 0.5);
        close(a.linear_vel.x, 0.75);
        close(b.linear_vel.x, -0.25);
    }

    #[test]
    fn linear_limits_max_side_clamps() {
        let schema = LinearLimits1DSchema {
            jac: jac_along_x(1.0),
            min_rhs: -0.5,
            max_rhs: -1.0,
            tau: 1.0,
            damping: 1.0,
        };
        let info = step_info(1.0);
        let mut a = accum(0.5);
        let mut b = accum(0.5);
        a.linear_vel = Vec4::new(2.0, 0.0, 0.0, 0.0);
        let mut temps = [0.0f32; 2];

        solve_1d_linear_limits(&schema, &info, &mut a, &mut b, &mut temps);

        // dv = -2, ruReal = -2; min impulse = -1.5 (no), max impulse = -1.
        close(temps[0], -1.0);
        close(a.linear_vel.x, 1.5);
        close(b.linear_vel.x, 0.5);
    }

    #[test]
    fn linear_limits_no_pull_before_limit_is_reached() {
        let schema = LinearLimits1DSchema {
            jac: jac_along_x(1.0),
            min_rhs: -3.0,
            max_rhs: -4.0,
            tau: 1.0,
            damping: 0.5,
        };
        let info = step_info(1.0);
        let mut a = accum(0.5);
        let mut b = accum(0.5);
        a.linear_vel = Vec4::new(4.0, 0.0, 0.0, 0.0);
        let mut temps = [0.0f32; 2];

        solve_1d_linear_limits(&schema, &info, &mut a, &mut b, &mut temps);

        // dv = -2 wants a positive impulse, but ruReal = -4 has not reached
        // minRhs = -3 and nothing was applied earlier, so the gate holds it off.
        close(temps[0], 0.0);
        close(a.linear_vel.x, 4.0);
        close(b.linear_vel.x, 0.0);
    }

    #[test]
    fn linear_limits_both_blocks_use_the_pre_read_applied_impulse() {
        // min_rhs < max_rhs never happens for real schemas (builds negate the
        // range); it is used here only to exercise both blocks in one call.
        let schema = LinearLimits1DSchema {
            jac: jac_along_x(1.0),
            min_rhs: -1.0,
            max_rhs: 1.0,
            tau: 1.0,
            damping: 1.0,
        };
        let info = step_info(1.0);
        let mut a = accum(0.5);
        let mut b = accum(0.5);
        a.linear_vel = Vec4::new(0.5, 0.0, 0.0, 0.0);
        let mut temps = [0.3f32, 0.0];

        solve_1d_linear_limits(&schema, &info, &mut a, &mut b, &mut temps);

        // min: 0.5 (+0.3 => 0.8); max: dv - maxRhs*tau = -1.5, without
        // subtracting the applied impulse (that would give -1.8 total).
        close(temps[0], -0.7);
        close(a.linear_vel.x, 0.0);
        close(b.linear_vel.x, 0.5);
    }

    #[test]
    fn linear_limits_gate_and_impulse_use_schema_tau_and_damping() {
        let schema = LinearLimits1DSchema {
            jac: jac_along_x(1.0),
            min_rhs: -3.5,
            max_rhs: -10.0,
            tau: 0.8,
            damping: 0.5,
        };
        let info = step_info(1.0);

        // ruReal = -4 is beyond minRhs = -3.5 with nothing applied yet, so the
        // gate suppresses the +0.8 impulse: dv = -4 * 0.5 = -2,
        // impulse = -2 - (-3.5 * 0.8) = 0.8.
        let mut a = accum(0.5);
        let mut b = accum(0.5);
        a.linear_vel = Vec4::new(4.0, 0.0, 0.0, 0.0);
        let mut temps = [0.0f32; 2];
        solve_1d_linear_limits(&schema, &info, &mut a, &mut b, &mut temps);
        close(temps[0], 0.0);
        close(a.linear_vel.x, 4.0);
        close(b.linear_vel.x, 0.0);

        // Same state but 0.1 already applied: the gate opens and the impulse
        // lands (a += 0.5 * 0.8, b -= 0.5 * 0.8).
        let mut a = accum(0.5);
        let mut b = accum(0.5);
        a.linear_vel = Vec4::new(4.0, 0.0, 0.0, 0.0);
        let mut temps = [0.1f32, 0.0];
        solve_1d_linear_limits(&schema, &info, &mut a, &mut b, &mut temps);
        close(temps[0], 0.9);
        close(a.linear_vel.x, 4.4);
        close(b.linear_vel.x, -0.4);
    }

    #[test]
    fn linear_limits_max_threshold_uses_schema_tau_and_damping() {
        let schema = LinearLimits1DSchema {
            jac: jac_along_x(1.0),
            min_rhs: 0.0,
            max_rhs: -1.5,
            tau: 0.5,
            damping: 0.8,
        };
        let info = step_info(1.0);
        let mut a = accum(0.5);
        let mut b = accum(0.5);
        a.linear_vel = Vec4::new(2.0, 0.0, 0.0, 0.0);
        let mut temps = [0.0f32; 2];

        solve_1d_linear_limits(&schema, &info, &mut a, &mut b, &mut temps);

        // dv = -2 * 0.8 = -1.6, ruReal = -2 <= -1.5, min impulse = -1.6 - 0
        // (not > 0), max impulse = -1.6 + 1.5 * 0.5 = -0.85.
        close(temps[0], -0.85);
        close(a.linear_vel.x, 1.575);
        close(b.linear_vel.x, 0.425);
    }

    #[test]
    fn friction_clips_to_max_impulse_and_keeps_sign() {
        let schema = Friction1DSchema {
            jac: jac_along_x(0.5),
            max_impulse: 0.25,
            padding: [0.0; 3],
        };

        // Negative impulse: A moving +x, dv0 = -1, raw impulse -0.5.
        let mut a = accum(1.0);
        let mut b = accum(1.0);
        a.linear_vel = Vec4::new(1.0, 0.0, 0.0, 0.0);
        let mut temps = [0.0f32; 2];
        solve_1d_friction(&schema, &mut a, &mut b, &mut temps);
        close(temps[0], -0.25);
        close(temps[1], 0.5);
        close(a.linear_vel.x, 0.75);
        close(b.linear_vel.x, 0.25);

        // Positive impulse keeps its sign through the clip.
        let mut a = accum(1.0);
        let mut b = accum(1.0);
        a.linear_vel = Vec4::new(-1.0, 0.0, 0.0, 0.0);
        let mut temps = [0.0f32; 2];
        solve_1d_friction(&schema, &mut a, &mut b, &mut temps);
        close(temps[0], 0.25);
        close(temps[1], 0.5);
        close(a.linear_vel.x, -0.75);
        close(b.linear_vel.x, -0.25);
    }

    #[test]
    fn friction_below_max_keeps_full_impulse_and_factor_one() {
        let schema = Friction1DSchema {
            jac: jac_along_x(0.5),
            max_impulse: 0.25,
            padding: [0.0; 3],
        };
        let mut a = accum(1.0);
        let mut b = accum(1.0);
        a.linear_vel = Vec4::new(0.25, 0.0, 0.0, 0.0);
        let mut temps = [0.0f32; 2];

        solve_1d_friction(&schema, &mut a, &mut b, &mut temps);

        // raw impulse -0.125: unclipped, factor 1.
        close(temps[0], -0.125);
        close(temps[1], 1.0);
        close(a.linear_vel.x, 0.125);
        close(b.linear_vel.x, 0.125);
    }

    #[test]
    fn friction_temps_accumulate_and_factor_is_overwritten() {
        let schema = Friction1DSchema {
            jac: jac_along_x(0.5),
            max_impulse: 0.25,
            padding: [0.0; 3],
        };
        let mut a = accum(1.0);
        let mut b = accum(1.0);
        a.linear_vel = Vec4::new(1.0, 0.0, 0.0, 0.0);
        let mut temps = [0.0f32; 2];

        solve_1d_friction(&schema, &mut a, &mut b, &mut temps);
        close(temps[0], -0.25);
        close(temps[1], 0.5);

        // Second call: impulse lands exactly on the limit (not clipped), so
        // temps[1] is overwritten with 1 while temps[0] keeps accumulating.
        solve_1d_friction(&schema, &mut a, &mut b, &mut temps);
        close(temps[0], -0.5);
        close(temps[1], 1.0);
        close(a.linear_vel.x, 0.5);
        close(b.linear_vel.x, 0.5);
    }

    #[test]
    fn linear_motor_target_velocity_scales_with_current_step() {
        // Rest bodies with inv masses 1/1 => eff mass 0.5, jac rhs 0, tau =
        // damping = 1, so the helper returns 0 and
        // dv0 = target_velocity_factor * velocity * (step + 1)
        //     = 0.5 * 2 * (step + 1); impulse = dv0 * 0.5.
        let motor = OneDMotorSolverInfo {
            max_impulse_per_substep: 100.0,
            min_impulse_per_substep: -100.0,
            velocity: 2.0,
            target_velocity_factor: 0.5,
            ..Default::default()
        };
        let schema = motor_schema(jac_along_x(0.5), motor);
        let info = step_info(1.0);

        let mut a = accum(1.0);
        let mut b = accum(1.0);
        let mut temps = [0.0f32; 2];
        solve_1d_linear_motor(&schema, &info, 0, &mut a, &mut b, &mut temps);
        // step 0: dv0 = 1, impulse 0.5 -> A +0.5, B -0.5.
        close(temps[0], 0.5);
        close(temps[1], 1.0);
        close(a.linear_vel.x, 0.5);
        close(b.linear_vel.x, -0.5);

        let mut a = accum(1.0);
        let mut b = accum(1.0);
        let mut temps = [0.0f32; 2];
        solve_1d_linear_motor(&schema, &info, 1, &mut a, &mut b, &mut temps);
        // step 1: dv0 = 2, impulse 1.0 -> A +1, B -1.
        close(temps[0], 1.0);
        close(temps[1], 1.0);
        close(a.linear_vel.x, 1.0);
        close(b.linear_vel.x, -1.0);
    }

    #[test]
    fn linear_motor_clamps_to_max_and_min_with_used_factor() {
        let info = step_info(1.0);

        // Max clamp: dv0 = 10, raw impulse 5 > max 2 => factor 2/5 = 0.4.
        let motor = OneDMotorSolverInfo {
            max_impulse_per_substep: 2.0,
            min_impulse_per_substep: -100.0,
            velocity: 10.0,
            ..Default::default()
        };
        let schema = motor_schema(jac_along_x(0.5), motor);
        let mut a = accum(1.0);
        let mut b = accum(1.0);
        let mut temps = [0.5f32, 0.0];
        solve_1d_linear_motor(&schema, &info, 0, &mut a, &mut b, &mut temps);
        close(temps[1], 0.4);
        // Pre-seeded 0.5 + clamped impulse 2.0.
        close(temps[0], 2.5);
        close(a.linear_vel.x, 2.0);
        close(b.linear_vel.x, -2.0);

        // Min clamp: dv0 = -10, raw impulse -5 < min -2 => factor -2/-5 = 0.4.
        let motor = OneDMotorSolverInfo {
            max_impulse_per_substep: 100.0,
            min_impulse_per_substep: -2.0,
            velocity: -10.0,
            ..Default::default()
        };
        let schema = motor_schema(jac_along_x(0.5), motor);
        let mut a = accum(1.0);
        let mut b = accum(1.0);
        let mut temps = [-0.5f32, 0.0];
        solve_1d_linear_motor(&schema, &info, 0, &mut a, &mut b, &mut temps);
        close(temps[1], 0.4);
        close(temps[0], -2.5);
        close(a.linear_vel.x, -2.0);
        close(b.linear_vel.x, 2.0);
    }

    #[test]
    fn linear_motor_custom_rhs_shifts_the_impulse() {
        // Rest bodies, tau = damping = 1, motor term = 1 * 1 * 1 = 1 at step 0:
        // dv0 = rhs + 1, impulse = 0.5 * (rhs + 1).
        let info = step_info(1.0);
        let motor = OneDMotorSolverInfo {
            max_impulse_per_substep: 100.0,
            min_impulse_per_substep: -100.0,
            velocity: 1.0,
            target_velocity_factor: 1.0,
            ..Default::default()
        };

        // rhs = -3: dv0 = -2, impulse -1 (positive motor target reversed).
        let mut jac = jac_along_x(0.5);
        jac.set_rhs(-3.0);
        let schema = motor_schema(jac, motor);
        let mut a = accum(1.0);
        let mut b = accum(1.0);
        let mut temps = [0.0f32; 2];
        solve_1d_linear_motor(&schema, &info, 0, &mut a, &mut b, &mut temps);
        close(temps[0], -1.0);
        close(temps[1], 1.0);
        close(a.linear_vel.x, -1.0);
        close(b.linear_vel.x, 1.0);

        // rhs = 1: dv0 = 2, impulse +1 (same sign but twice the no-rhs 0.5).
        let mut jac = jac_along_x(0.5);
        jac.set_rhs(1.0);
        let schema = motor_schema(jac, motor);
        let mut a = accum(1.0);
        let mut b = accum(1.0);
        let mut temps = [0.0f32; 2];
        solve_1d_linear_motor(&schema, &info, 0, &mut a, &mut b, &mut temps);
        close(temps[0], 1.0);
        close(a.linear_vel.x, 1.0);
        close(b.linear_vel.x, -1.0);
    }
}
