//! Angular 1D schema solvers (`hknpSolverFunction.hxx` angular family).

use crate::base_math::Quat;

use crate::phys_solver::constraint_atom::schema::{
    Angular1DSchema, AngularFriction1DSchema, AngularLimits1DSchema, AngularUserTau1DSchema,
    TwoAngJacobian,
};
use crate::phys_solver::constraint_atom::solver::body::VelocityAccumulator;
use crate::phys_solver::constraint_atom::solver::internal::*;
use crate::phys_solver::constraint_atom::solver_info::SolverStepInfo;

/// `solve1dAngular`.
pub(crate) fn solve_1d_angular(
    schema: &Angular1DSchema,
    m_a: &mut VelocityAccumulator,
    m_b: &mut VelocityAccumulator,
    temps: &mut [f32],
) {
    let dv = get_angular_dv0(&schema.jac, m_a, m_b);
    let impulse = dv * schema.jac.eff_mass();
    apply_angular_impulse(impulse, &schema.jac, m_a, m_b, &mut temps[0]);
}

/// `solve1dAngularUserTau`.
pub(crate) fn solve_1d_angular_user_tau(
    schema: &AngularUserTau1DSchema,
    info: &SolverStepInfo,
    m_a: &mut VelocityAccumulator,
    m_b: &mut VelocityAccumulator,
    temps: &mut [f32],
) {
    let dv = get_angular_dv0_user_tau(&schema.jac, m_a, m_b, info, schema.tau, schema.damping);
    let impulse = dv * schema.jac.eff_mass();
    apply_angular_impulse(impulse, &schema.jac, m_a, m_b, &mut temps[0]);
}

/// `solve1dAngLimits` — rotates the angular Jacobian by the future relative
/// rotation, then clamps the bilateral limit impulse.
pub(crate) fn solve_1d_angular_limits(
    schema: &AngularLimits1DSchema,
    info: &SolverStepInfo,
    m_a: &mut VelocityAccumulator,
    m_b: &mut VelocityAccumulator,
    temps: &mut [f32],
) {
    let dt = info.sub_step_delta_time;
    let v_factor = info.inv_integrate_velocity_factor - 1.0;
    let v_ang_a = m_a.angular_vel + m_a.sum_angular_vel * v_factor;
    let v_ang_b = m_b.angular_vel + m_b.sum_angular_vel * v_factor;

    // Full 4-lane normalize: the real part is forced to 2 before normalizing.
    let dq_a = normalize_quat(Quat::from_xyzw(
        v_ang_a.x * dt,
        v_ang_a.y * dt,
        v_ang_a.z * dt,
        2.0,
    ));
    let dq_b = normalize_quat(Quat::from_xyzw(
        v_ang_b.x * dt,
        v_ang_b.y * dt,
        v_ang_b.z * dt,
        2.0,
    ));

    let mut jac = TwoAngJacobian::ZERO;
    jac.angular[0] = from_vec4(rotate_vec(dq_a, to_vec4(schema.jac.angular[0])));
    jac.angular[1] = from_vec4(rotate_vec(dq_b, to_vec4(schema.jac.angular[1])));
    // `rotate_vec` rotates all four lanes, so angular[1].w is already the
    // rotated RHS. The rotated angular[0].w is never read (effective mass
    // comes from `schema.jac`).

    let tau = schema.tau;
    let damping = schema.damping;

    let (vel4, svel4) = angular_projected_velocity_vectors(&schema.jac, m_a, m_b, info);
    let rhs_update_real = svel4 + vel4;
    let ru_real = jac.angular[1].w - (rhs_update_real.x + rhs_update_real.y + rhs_update_real.z);

    let rhs_update = svel4 * tau + vel4 * damping;
    let ru = rhs_update.x + rhs_update.y + rhs_update.z;
    let dv = jac.angular[1].w * tau - ru;

    // The SDK reads the applied impulse once, before either clamp block.
    let applied = temps[0];
    let neg_applied = -applied;
    {
        let impulse = (dv - schema.min_rhs * tau) * schema.jac.eff_mass();
        if impulse > neg_applied && (applied != 0.0 || ru_real >= schema.min_rhs) {
            apply_angular_impulse(impulse, &jac, m_a, m_b, &mut temps[0]);
            // The min branch returns, so the max branch is skipped.
            return;
        }
    }
    {
        let impulse = (dv - schema.max_rhs * tau) * schema.jac.eff_mass();
        if impulse < neg_applied && (applied != 0.0 || ru_real <= schema.max_rhs) {
            apply_angular_impulse(impulse, &jac, m_a, m_b, &mut temps[0]);
        }
    }
}

/// `solve1dAngFriction`.
pub(crate) fn solve_1d_angular_friction(
    schema: &AngularFriction1DSchema,
    m_a: &mut VelocityAccumulator,
    m_b: &mut VelocityAccumulator,
    temps: &mut [f32],
) {
    let dv0 = get_angular_dv0(&schema.jac, m_a, m_b);
    let mut imp0 = dv0 * schema.jac.eff_mass();
    let fimp0 = imp0.abs();
    if fimp0 > schema.max_impulse {
        temps[1] = schema.max_impulse / fimp0;
        // `hkSimdReal::setFlipSign(maxImpulse, imp0)`.
        imp0 = if imp0 < 0.0 {
            -schema.max_impulse
        } else {
            schema.max_impulse
        };
    } else {
        temps[1] = 1.0;
    }
    apply_angular_impulse(imp0, &schema.jac, m_a, m_b, &mut temps[0]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base_math::Vec4;
    use crate::phys_solver::constraint_atom::atom::Vector4;

    fn info(sub_step_delta_time: f32, inv_integrate_velocity_factor: f32) -> SolverStepInfo {
        SolverStepInfo {
            sub_step_delta_time,
            sub_step_inv_delta_time: if sub_step_delta_time != 0.0 {
                1.0 / sub_step_delta_time
            } else {
                0.0
            },
            delta_time: sub_step_delta_time,
            num_steps: 1.0,
            inv_num_steps: 1.0,
            integrate_velocity_factor: 0.5,
            inv_integrate_velocity_factor,
            rhs_factor_inv: inv_integrate_velocity_factor * sub_step_delta_time,
        }
    }

    fn accum(inv_inertia_x: f32) -> VelocityAccumulator {
        VelocityAccumulator {
            linear_vel: Vec4::ZERO,
            angular_vel: Vec4::ZERO,
            inverse_inertia_mass: Vec4::new(inv_inertia_x, 0.0, 0.0, 0.0),
            sum_linear_vel: Vec4::ZERO,
            sum_angular_vel: Vec4::ZERO,
        }
    }

    /// Single-x-axis angular Jacobian: body A along `axis_a`, B along `axis_b`.
    fn jac(axis_a: f32, axis_b: f32, eff_mass: f32, rhs: f32) -> TwoAngJacobian {
        TwoAngJacobian {
            angular: [
                Vector4 {
                    x: axis_a,
                    y: 0.0,
                    z: 0.0,
                    w: eff_mass,
                },
                Vector4 {
                    x: axis_b,
                    y: 0.0,
                    z: 0.0,
                    w: rhs,
                },
            ],
        }
    }

    fn close(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() < 1e-5,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn bilateral_zeroes_relative_angular_velocity() {
        // invI = 2 on both bodies => eff mass 1/4.
        let schema = Angular1DSchema {
            jac: jac(1.0, -1.0, 0.25, 0.0),
        };
        let mut a = accum(2.0);
        let mut b = accum(2.0);
        a.angular_vel = Vec4::new(1.0, 0.0, 0.0, 0.0);
        let mut temps = [0.0f32; 2];

        solve_1d_angular(&schema, &mut a, &mut b, &mut temps);

        // dv = 0 - 1 = -1, impulse = -1/4, each body picks up 2 * -1/4.
        close(temps[0], -0.25);
        close(a.angular_vel.x, 0.5);
        close(b.angular_vel.x, 0.5);
        close(a.angular_vel.x - b.angular_vel.x, 0.0);
    }

    #[test]
    fn user_tau_uses_sum_velocity_and_weighted_tau_damping() {
        let schema = AngularUserTau1DSchema {
            jac: jac(1.0, -1.0, 0.5, 1.0),
            tau: 0.5,
            damping: 0.25,
            padding: [0.0; 2],
        };
        let mut a = accum(1.0);
        let mut b = accum(1.0);
        a.angular_vel = Vec4::new(1.0, 0.0, 0.0, 0.0);
        a.sum_angular_vel = Vec4::new(0.5, 0.0, 0.0, 0.0);
        let mut temps = [0.0f32; 2];

        solve_1d_angular_user_tau(&schema, &info(1.0, 2.0), &mut a, &mut b, &mut temps);

        // vel = (1 - 0.5) = 0.5, svel = 0.5 * 2 = 1,
        // dv = 1 * 0.5 - (1 * 0.5 + 0.5 * 0.25) = -0.125.
        close(temps[0], -0.0625);
        close(a.angular_vel.x, 0.9375);
        close(b.angular_vel.x, 0.0625);
    }

    #[test]
    fn limits_no_impulse_inside_limits() {
        // Zero velocity, rhs 0 inside (minRhs=1, maxRhs=-1): both clamps idle.
        let schema = AngularLimits1DSchema {
            jac: jac(1.0, -1.0, 0.5, 0.0),
            min_rhs: 1.0,
            max_rhs: -1.0,
            tau: 1.0,
            damping: 0.0,
        };
        let mut a = accum(1.0);
        let mut b = accum(1.0);
        let mut temps = [0.0f32; 2];

        solve_1d_angular_limits(&schema, &info(1.0, 1.0), &mut a, &mut b, &mut temps);

        close(temps[0], 0.0);
        close(a.angular_vel.x, 0.0);
        close(b.angular_vel.x, 0.0);
    }

    #[test]
    fn limits_min_clamp_applies() {
        // rhs 1 > minRhs 0.5 (lower limit passed); dv = 1, impulse = 0.5 * 0.5.
        let schema = AngularLimits1DSchema {
            jac: jac(1.0, -1.0, 0.5, 1.0),
            min_rhs: 0.5,
            max_rhs: -1.0,
            tau: 1.0,
            damping: 0.0,
        };
        let mut a = accum(1.0);
        let mut b = accum(1.0);
        let mut temps = [0.0f32; 2];

        solve_1d_angular_limits(&schema, &info(1.0, 1.0), &mut a, &mut b, &mut temps);

        close(temps[0], 0.25);
        close(a.angular_vel.x, 0.25);
        close(b.angular_vel.x, -0.25);
    }

    #[test]
    fn limits_max_clamp_applies() {
        // rhs -0.5 below maxRhs 0; min impulse would be negative.
        let schema = AngularLimits1DSchema {
            jac: jac(1.0, -1.0, 0.5, -0.5),
            min_rhs: 0.5,
            max_rhs: 0.0,
            tau: 1.0,
            damping: 1.0,
        };
        let mut a = accum(1.0);
        let mut b = accum(1.0);
        let mut temps = [0.0f32; 2];

        solve_1d_angular_limits(&schema, &info(1.0, 1.0), &mut a, &mut b, &mut temps);

        // dv = -0.5, max impulse = (-0.5 - 0) * 0.5 = -0.25.
        close(temps[0], -0.25);
        close(a.angular_vel.x, -0.25);
        close(b.angular_vel.x, 0.25);
    }

    #[test]
    fn limits_min_branch_returns_before_max() {
        // minRhs < maxRhs so both clamps would fire; the early return must keep
        // only the min impulse (max alone would cancel it).
        let schema = AngularLimits1DSchema {
            jac: jac(1.0, -1.0, 0.5, 0.5),
            min_rhs: 0.0,
            max_rhs: 1.0,
            tau: 1.0,
            damping: 0.0,
        };
        let mut a = accum(1.0);
        let mut b = accum(1.0);
        let mut temps = [0.0f32; 2];

        solve_1d_angular_limits(&schema, &info(1.0, 1.0), &mut a, &mut b, &mut temps);

        close(temps[0], 0.25);
        close(a.angular_vel.x, 0.25);
        close(b.angular_vel.x, -0.25);
    }

    #[test]
    fn limits_accumulate_applied_impulse_across_calls() {
        // dt = 0 keeps the relative-motion quaternion at identity so the second
        // call is hand-computable.
        let schema = AngularLimits1DSchema {
            jac: jac(1.0, -1.0, 0.5, 2.0),
            min_rhs: 1.0,
            max_rhs: -1.0,
            tau: 1.0,
            damping: 0.0,
        };
        let step = info(0.0, 1.0);
        let mut a = accum(1.0);
        let mut b = accum(1.0);
        let mut temps = [0.0f32; 2];

        solve_1d_angular_limits(&schema, &step, &mut a, &mut b, &mut temps);
        close(temps[0], 0.5);
        close(a.angular_vel.x, 0.5);
        close(b.angular_vel.x, -0.5);

        // Relative velocity is now 1; dv is still 2, and the prior impulse
        // skips the position gate, so another 0.5 is applied and accumulated.
        solve_1d_angular_limits(&schema, &step, &mut a, &mut b, &mut temps);
        close(temps[0], 1.0);
        close(a.angular_vel.x, 1.0);
        close(b.angular_vel.x, -1.0);
    }

    #[test]
    fn limits_weight_velocity_by_tau_and_damping() {
        // dt = 0 keeps the relative-motion quaternion at identity, so the
        // rotated RHS equals the schema RHS and only tau/damping matter.
        let schema = AngularLimits1DSchema {
            jac: jac(1.0, -1.0, 0.5, 1.0),
            min_rhs: 1.0,
            max_rhs: 1.0,
            tau: 0.5,
            damping: 0.25,
        };
        let mut a = accum(1.0);
        let mut b = accum(1.0);
        a.angular_vel = Vec4::new(1.0, 0.0, 0.0, 0.0);
        let mut temps = [0.0f32; 2];

        solve_1d_angular_limits(&schema, &info(0.0, 1.0), &mut a, &mut b, &mut temps);

        // vel4 = (1, 0, 0), svel = 0; dv = 1*0.5 - 1*0.25 = 0.25. The min
        // impulse (0.25 - 0.5)*0.5 < 0 and ru_real = 0 < minRhs, so the min
        // branch is skipped; the max branch applies (0.25 - 0.5)*0.5 = -1/8.
        close(temps[0], -0.125);
        close(a.angular_vel.x, 0.875);
        close(b.angular_vel.x, 0.125);
    }

    #[test]
    fn limits_applied_impulse_bypasses_the_position_gate() {
        // At rest with rhs 0, ru_real = 0 < minRhs, so the min branch is
        // gated off while nothing has been applied yet.
        let schema = AngularLimits1DSchema {
            jac: jac(1.0, -1.0, 0.5, 0.0),
            min_rhs: 0.5,
            max_rhs: -1.0,
            tau: 0.5,
            damping: 0.25,
        };
        let step = info(0.0, 1.0);
        let mut a = accum(1.0);
        let mut b = accum(1.0);
        let mut temps = [0.0f32; 2];

        solve_1d_angular_limits(&schema, &step, &mut a, &mut b, &mut temps);
        close(temps[0], 0.0);
        close(a.angular_vel.x, 0.0);

        // A nonzero applied impulse bypasses the gate:
        // min impulse = (dv - minRhs*tau) * effMass = (0 - 0.25) * 0.5.
        temps[0] = 0.5;
        solve_1d_angular_limits(&schema, &step, &mut a, &mut b, &mut temps);
        close(temps[0], 0.375);
        close(a.angular_vel.x, -0.125);
        close(b.angular_vel.x, 0.125);
    }

    #[test]
    fn limits_rhs_uses_rotated_quaternion_w_lane() {
        // Body B spins +3 about x with dt = 1: dqB = (3, 0, 0, 2) / sqrt(13).
        // `_setRotatedDir` also rotates the RHS lane:
        //   w' = 2 * (1 * (4/13 - 1/2) + (2/sqrt13) * (-3/sqrt13)) = -17/13.
        let schema = AngularLimits1DSchema {
            jac: jac(1.0, -1.0, 0.25, 1.0),
            min_rhs: -10.0,
            max_rhs: -20.0,
            tau: 1.0,
            damping: 1.0,
        };
        let mut a = accum(2.0);
        let mut b = accum(2.0);
        b.angular_vel = Vec4::new(3.0, 0.0, 0.0, 0.0);
        let mut temps = [0.0f32; 2];

        solve_1d_angular_limits(&schema, &info(1.0, 1.0), &mut a, &mut b, &mut temps);

        // vel4.x = 3 * (-1) = -3, ru = -3, dv = -17/13 + 3 = 22/13.
        // impulse = (22/13 + 10) * 1/4 = 38/13.
        close(temps[0], 38.0 / 13.0);
        close(a.angular_vel.x, 76.0 / 13.0);
        close(b.angular_vel.x, 3.0 - 76.0 / 13.0);
    }

    #[test]
    fn friction_clips_negative_and_accumulates_temps() {
        // invI = 2 on both, eff mass 1/4, A spins +2.
        let j = jac(1.0, -1.0, 0.25, 0.0);
        let mut a = accum(2.0);
        let mut b = accum(2.0);
        a.angular_vel = Vec4::new(2.0, 0.0, 0.0, 0.0);
        let mut temps = [0.0f32; 2];

        let first = AngularFriction1DSchema {
            jac: j,
            max_impulse: 0.25,
            friction_index: 0,
            padding: [0; 2],
        };
        // dv0 = -2, imp0 = -0.5 -> clipped to -0.25, factor 0.5.
        solve_1d_angular_friction(&first, &mut a, &mut b, &mut temps);
        close(temps[0], -0.25);
        close(temps[1], 0.5);
        close(a.angular_vel.x, 1.5);
        close(b.angular_vel.x, 0.5);

        let second = AngularFriction1DSchema {
            max_impulse: 0.1,
            ..first
        };
        // Relative velocity 1 -> imp0 = -0.25 -> clipped to -0.1, factor 0.4.
        solve_1d_angular_friction(&second, &mut a, &mut b, &mut temps);
        close(temps[0], -0.35);
        close(temps[1], 0.4);
        close(a.angular_vel.x, 1.3);
        close(b.angular_vel.x, 0.7);
    }

    #[test]
    fn friction_positive_clip_and_unclipped_factor() {
        let schema = AngularFriction1DSchema {
            jac: jac(1.0, -1.0, 0.25, 0.0),
            max_impulse: 0.25,
            friction_index: 0,
            padding: [0; 2],
        };
        let mut a = accum(2.0);
        let mut b = accum(2.0);
        a.angular_vel = Vec4::new(-2.0, 0.0, 0.0, 0.0);
        let mut temps = [0.0f32; 2];

        // dv0 = +2, imp0 = +0.5 -> clipped to +0.25.
        solve_1d_angular_friction(&schema, &mut a, &mut b, &mut temps);
        close(temps[0], 0.25);
        close(temps[1], 0.5);
        close(a.angular_vel.x, -1.5);
        close(b.angular_vel.x, -0.5);

        // Same motion, generous limit: impulse passes through unchanged.
        let unclipped = AngularFriction1DSchema {
            max_impulse: 1.0,
            ..schema
        };
        let mut a = accum(2.0);
        let mut b = accum(2.0);
        a.angular_vel = Vec4::new(-2.0, 0.0, 0.0, 0.0);
        let mut temps = [0.0f32; 2];
        solve_1d_angular_friction(&unclipped, &mut a, &mut b, &mut temps);
        close(temps[0], 0.5);
        close(temps[1], 1.0);
        close(a.angular_vel.x, -1.0);
        close(b.angular_vel.x, -1.0);
    }
}
