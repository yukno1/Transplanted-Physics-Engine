//! Deformable, elliptical and cone limit solvers (P4c).
//!
//! Ports the corresponding rows of `hknpSolverFunction.hxx`
//! (`solveDeformableLinConstraint`, `solveDeformableAngConstraint`,
//! `solveEllipticalLimit`, `solveConeLimit`) on top of the shared helpers in
//! [`super::internal`]. `iterate.rs` dispatches to these by schema type.

use crate::base_math::{Mat3, Quat, QuatExt, Vec4, Vec4Ext};

use crate::phys_solver::constraint_atom::schema::{
    ConeLimitSchema, DeformableAng3DSchema, DeformableLin3DSchema, EllipticalLimitSchema,
    TwoAngJacobian,
};
use crate::phys_solver::constraint_atom::solver::body::VelocityAccumulator;
use crate::phys_solver::constraint_atom::solver::internal::{
    SymmetricMatrix3, apply_angular_impulse, apply_linear_impulse, apply_local_angular_impulse,
    compute_inverse_virtual_mass_3d_2, div_set_zero, estimate_future_orientations,
    estimate_future_transforms, from_vec4, lane_mul3, normalize_quat, pre_multiply_operator_matrix,
    quat_conjugate, reciprocal_set_zero, rotate_by_matrix, rotate_inv_vec, rotate_vec,
    sdk_scalar_max, sdk_vec_max, sdk_vec_min, symmetric_from_inverse_basis, symmetric_mul,
    symmetric_solve_lcp_4, to_quat, to_vec4, transpose_mul,
};
use crate::phys_solver::constraint_atom::solver_info::SolverStepInfo;

/// `HK_QUADREAL_EPS_SQRD` (2⁻⁴⁶).
const EPS_SQRD: f32 = f32::EPSILON * f32::EPSILON;
/// Lambert projection sampling constants (`solveEllipticalLimit`).
const SAMPLE_DIST: f32 = 0.01;
const SAMPLE_FACT: f32 = 0.99995;

/// `hkSimdReal::setSqrtInverse<HK_ACC_FULL, HK_SQRT_SET_ZERO>`.
#[inline]
fn sqrt_inv_set_zero(x: f32) -> f32 {
    if x == 0.0 { 0.0 } else { 1.0 / x.sqrt() }
}

/// `v.setAbs(v)` (all lanes).
#[inline]
fn abs_vec(v: Vec4) -> Vec4 {
    v.abs()
}

/// `hkVector4::setCross` (xyz; `w` is zero).
#[inline]
fn cross3(a: Vec4, b: Vec4) -> Vec4 {
    Vec4::new(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
        0.0,
    )
}

/// `hkVector4Util::dot3_1vs3(v, a0, a1, a2)` — lane order `(v·a0, v·a1, v·a2, 0)`.
#[inline]
fn dot3_1vs3(v: Vec4, a0: Vec4, a1: Vec4, a2: Vec4) -> Vec4 {
    Vec4::new(v.dot3(a0), v.dot3(a1), v.dot3(a2), 0.0)
}

#[inline]
fn scale_mat3(m: Mat3, s: f32) -> Mat3 {
    Mat3::from_cols(m.x_axis * s, m.y_axis * s, m.z_axis * s)
}

/// `hkVector4::zeroIfTrue(v.lessZero())` per lane.
#[inline]
fn zero_if_negative(v: Vec4) -> Vec4 {
    Vec4::new(
        if v.x < 0.0 { 0.0 } else { v.x },
        if v.y < 0.0 { 0.0 } else { v.y },
        if v.z < 0.0 { 0.0 } else { v.z },
        if v.w < 0.0 { 0.0 } else { v.w },
    )
}

/// `hkVector4::setFlipSign(v, vSign)` per lane.
#[inline]
fn flip_sign_lane(v: f32, sign: f32) -> f32 {
    if sign < 0.0 { -v } else { v }
}

// ---------------------------------------------------------------------------
// Maximum impulse estimates (`hknpStableSchemas.inl`)
// ---------------------------------------------------------------------------

/// `hknpDeformableLinSchema::computeMaxImpulse`.
fn compute_max_impulse_lin(schema: &DeformableLin3DSchema, movement_dir: Vec4) -> Vec4 {
    let d_sq = movement_dir.dot3(movement_dir);
    let inv_d = sqrt_inv_set_zero(d_sq);
    let mut dir = movement_dir * inv_d;
    if d_sq.is_nan() || d_sq <= EPS_SQRD {
        dir = Vec4::new(1.0, 0.0, 0.0, 0.0);
    }

    let d = d_sq * inv_d;
    let d0 = schema.offset_a.w;
    let d_err = d - d0;

    let yield_m = SymmetricMatrix3 {
        diag: to_vec4(schema.yield_strength_diag),
        off_diag: to_vec4(schema.yield_strength_off_diag),
    };
    let yield_imp = abs_vec(symmetric_mul(&yield_m, dir));
    let ultimate_m = SymmetricMatrix3 {
        diag: to_vec4(schema.ultimate_strength_diag),
        off_diag: to_vec4(schema.ultimate_strength_off_diag),
    };
    let ultimate_imp = abs_vec(symmetric_mul(&ultimate_m, dir));

    let mut dist_scale = div_set_zero(d, schema.offset_b.w);
    dist_scale = sdk_scalar_max(dist_scale - schema.ultimate_strength_diag.w, 0.0);
    if d_err.is_nan() || d_err <= 0.0 {
        dist_scale = 0.0;
    }

    yield_imp + (ultimate_imp - yield_imp) * dist_scale
}

/// `hknpDeformableAngSchema::computeMaxImpulse`.
fn compute_max_impulse_ang(schema: &DeformableAng3DSchema, rotation_axis: Vec4) -> Vec4 {
    let sin_half_sq = rotation_axis.dot3(rotation_axis);
    let inv_sin_half = sqrt_inv_set_zero(sin_half_sq);
    let mut u = rotation_axis * inv_sin_half;
    if sin_half_sq.is_nan() || sin_half_sq <= EPS_SQRD {
        u = Vec4::new(1.0, 0.0, 0.0, 0.0);
    }

    let cos_a = 1.0 - (sin_half_sq + sin_half_sq);
    let cos_a0 = schema.ultimate_strength_diag.w;
    let cos_a_max = schema.ultimate_strength_off_diag.w;
    let sin_half_a_max_sq = 0.5 * (1.0 - cos_a_max);

    let yield_m = SymmetricMatrix3 {
        diag: to_vec4(schema.yield_strength_diag),
        off_diag: to_vec4(schema.yield_strength_off_diag),
    };
    let yield_imp = abs_vec(symmetric_mul(&yield_m, u));
    let ultimate_m = SymmetricMatrix3 {
        diag: to_vec4(schema.ultimate_strength_diag),
        off_diag: to_vec4(schema.ultimate_strength_off_diag),
    };
    let ultimate_imp = abs_vec(symmetric_mul(&ultimate_m, u));

    let mut angle_factor = div_set_zero(sin_half_sq, sin_half_a_max_sq);
    angle_factor = sdk_scalar_max(angle_factor - schema.yield_strength_diag.w, 0.0);
    if cos_a.is_nan() || cos_a >= cos_a0 {
        angle_factor = 0.0;
    }

    yield_imp + (ultimate_imp - yield_imp) * angle_factor
}

// ---------------------------------------------------------------------------
// Deformable linear / angular
// ---------------------------------------------------------------------------

/// `solveDeformableLinConstraintStub` + `solveDeformableLinConstraint`.
pub(crate) fn solve_deformable_lin_3d(
    schema: &DeformableLin3DSchema,
    info: &SolverStepInfo,
    m_a: &mut VelocityAccumulator,
    m_b: &mut VelocityAccumulator,
    temps: &mut [f32],
) {
    assert!(
        temps.len() >= 3,
        "solve_deformable_lin_3d needs 3 temp lanes, got {}",
        temps.len()
    );

    let (rot_a, trans_a, rot_b, trans_b) = estimate_future_transforms(
        info,
        m_a,
        to_quat(schema.core_from_world_a),
        m_b,
        to_vec4(schema.world_com_b_diff_a),
        to_quat(schema.core_from_world_b),
    );

    // Arms in world space.
    let world_arm_a = rotate_vec(rot_a, to_vec4(schema.pivot_a));
    let world_arm_b = rotate_vec(rot_b, to_vec4(schema.pivot_b));
    let (k, ua, ub) = compute_inverse_virtual_mass_3d_2(
        rot_a,
        rot_b,
        world_arm_a,
        world_arm_b,
        m_a.inverse_inertia_mass,
        m_b.inverse_inertia_mass,
    );

    // error = (armB - armA) + transB - transA; the max impulse uses it before
    // the offset pivots are removed.
    let mut error = world_arm_b - world_arm_a;
    error += trans_b;
    error -= trans_a;
    let v_max_impulse = compute_max_impulse_lin(schema, error);

    let offset_a = rotate_vec(rot_a, to_vec4(schema.offset_a));
    let offset_b = rotate_vec(rot_b, to_vec4(schema.offset_b));
    error -= offset_a;
    error -= offset_b;
    error *= schema.ultimate_strength_off_diag.w;

    let lin_impulse = symmetric_solve_lcp_4(&k, error, v_max_impulse);

    let ang_impulse_a = rotate_by_matrix(&ua, lin_impulse) * schema.pivot_a.w;
    let ang_impulse_b = rotate_by_matrix(&ub, lin_impulse) * schema.pivot_b.w;

    temps[0] += lin_impulse.x;
    temps[1] += lin_impulse.y;
    temps[2] += lin_impulse.z;

    apply_linear_impulse(lin_impulse, ang_impulse_a, ang_impulse_b, m_a, m_b);
}

/// `solveDeformableAngConstraintStub` + `solveDeformableAngConstraint`.
pub(crate) fn solve_deformable_ang_3d(
    schema: &DeformableAng3DSchema,
    info: &SolverStepInfo,
    m_a: &mut VelocityAccumulator,
    m_b: &mut VelocityAccumulator,
    temps: &mut [f32],
) {
    assert!(
        temps.len() >= 3,
        "solve_deformable_ang_3d needs 3 temp lanes, got {}",
        temps.len()
    );

    // The stub also folds `world_com_a` into A's translation, but the angular
    // solve only consumes the rotations.
    let (rot_a, _trans_a, rot_b, _trans_b) = estimate_future_transforms(
        info,
        m_a,
        to_quat(schema.core_from_world_a),
        m_b,
        to_vec4(schema.world_com_b),
        to_quat(schema.core_from_world_b),
    );

    let p_a = rot_a * to_quat(schema.core_from_pivot_a);
    let p_b = rot_b * to_quat(schema.core_from_pivot_b);
    let mut p_ab = quat_conjugate(p_a) * p_b;

    let v_max_impulse = compute_max_impulse_ang(schema, Vec4::new(p_ab.x, p_ab.y, p_ab.z, 0.0));

    // Preserve the current rotation offset.
    p_ab *= to_quat(schema.pivot_from_offset_b);
    p_ab = quat_conjugate(to_quat(schema.pivot_from_offset_a)) * p_ab;

    let v_bias = Vec4::new(p_ab.x, p_ab.y, p_ab.z, p_ab.w) * (-schema.yield_strength_off_diag.w);

    let p = pre_multiply_operator_matrix(p_ab);

    let l_b = to_quat(schema.core_from_pivot_b) * to_quat(schema.pivot_from_offset_b);
    let inv_rot_b = quat_conjugate(l_b).to_matrix_sdk();
    let ubt = scale_mat3(transpose_mul(inv_rot_b, p), 0.5);

    let p_t = p.transpose();
    let l_a = to_quat(schema.core_from_pivot_a) * to_quat(schema.pivot_from_offset_a);
    let inv_rot_a = quat_conjugate(l_a).to_matrix_sdk();
    let uat = scale_mat3(transpose_mul(inv_rot_a, p_t), -0.5);

    let k = symmetric_from_inverse_basis(&uat, m_a.inverse_inertia_mass)
        .add(symmetric_from_inverse_basis(&ubt, m_b.inverse_inertia_mass));

    let lambda = symmetric_solve_lcp_4(&k, v_bias, v_max_impulse);

    let ang_impulse_a = rotate_by_matrix(&uat, lambda);
    let ang_impulse_b = rotate_by_matrix(&ubt, lambda);

    temps[0] += lambda.x;
    temps[1] += lambda.y;
    temps[2] += lambda.z;

    apply_local_angular_impulse(ang_impulse_a, ang_impulse_b, m_a, m_b);
}

// ---------------------------------------------------------------------------
// Elliptical limit
// ---------------------------------------------------------------------------

/// `hknp2AngJacobian::getAngularDiag` (float build: `horizontalAdd<3> + EPS`).
fn angular_diag(jac: &TwoAngJacobian, m_a: &VelocityAccumulator, m_b: &VelocityAccumulator) -> f32 {
    let ang0 = lane_mul3(
        lane_mul3(to_vec4(jac.angular[0]), to_vec4(jac.angular[0])),
        m_a.inverse_inertia_mass,
    );
    let ang1 = lane_mul3(
        lane_mul3(to_vec4(jac.angular[1]), to_vec4(jac.angular[1])),
        m_b.inverse_inertia_mass,
    );
    let sum = ang0 + ang1;
    (sum.x + sum.y + sum.z) + f32::EPSILON
}

/// `solveEllipticalLimit`.
pub(crate) fn solve_elliptical_limit(
    schema: &EllipticalLimitSchema,
    info: &SolverStepInfo,
    m_a: &mut VelocityAccumulator,
    m_b: &mut VelocityAccumulator,
    temps: &mut [f32],
) {
    assert!(
        temps.len() >= 2,
        "solve_elliptical_limit needs 2 temp lanes, got {}",
        temps.len()
    );

    let (future_a, future_b, _, _) = estimate_future_orientations(
        info,
        schema.damp,
        m_a,
        to_quat(schema.core_q_world_a),
        m_b,
        to_quat(schema.core_q_world_b),
    );

    let world_q_constraint_a = future_a * quat_conjugate(to_quat(schema.constraint_q_core_a));
    let world_q_constraint_b = future_b * quat_conjugate(to_quat(schema.constraint_q_core_b));

    let axis_a = world_q_constraint_a.to_matrix_sdk();
    let axis_b = world_q_constraint_b.to_matrix_sdk();
    let twist_axis_world = Vec4::new(axis_a.x_axis.x, axis_a.x_axis.y, axis_a.x_axis.z, 0.0);
    let swing_axis0 = Vec4::new(axis_a.y_axis.x, axis_a.y_axis.y, axis_a.y_axis.z, 0.0);
    let swing_axis1 = Vec4::new(axis_a.z_axis.x, axis_a.z_axis.y, axis_a.z_axis.z, 0.0);

    let col_b0 = Vec4::new(axis_b.x_axis.x, axis_b.x_axis.y, axis_b.x_axis.z, 0.0);
    let col_b1 = Vec4::new(axis_b.y_axis.x, axis_b.y_axis.y, axis_b.y_axis.z, 0.0);
    let col_b2 = Vec4::new(axis_b.z_axis.x, axis_b.z_axis.y, axis_b.z_axis.z, 0.0);

    // Sample the twist axis and two swing axes (three samples each).
    let z = sample_triple(dot3_1vs3(
        col_b0,
        twist_axis_world,
        swing_axis1,
        swing_axis0,
    ));
    let x = sample_triple(dot3_1vs3(
        col_b1,
        twist_axis_world,
        swing_axis1,
        swing_axis0,
    ));
    let y = sample_triple(dot3_1vs3(
        col_b2,
        twist_axis_world,
        swing_axis1,
        swing_axis0,
    ));

    // Lambert azimuthal equal-area projection.
    let hz = zero_if_negative((z + Vec4::ONE) * 0.5);
    let f = Vec4::new(
        sqrt_inv_set_zero(hz.x),
        sqrt_inv_set_zero(hz.y),
        sqrt_inv_set_zero(hz.z),
        sqrt_inv_set_zero(hz.w),
    );
    let u = x * f;
    let v = y * f;

    let mut delta_swing0 = 0.0f32;
    let mut delta_swing1 = 0.0f32;
    let mut elliptical_applied = false;

    if schema.elliptical_limit_enabled != 0 {
        // The SDK swaps the inverse limits here.
        let s0_inv = schema.swing1_inv;
        let s1_inv = schema.swing0_inv;
        let pu = u * s0_inv;
        let pv = v * s1_inv;
        let dist_unit_sq = pu * pu + pv * pv;

        if dist_unit_sq.x > 1.0 {
            let dist_inv = sqrt_inv_vec(dist_unit_sq);
            let unscaled_sq = u * pu + v * pv;
            let unscaled = Vec4::new(
                unscaled_sq.x.sqrt(),
                unscaled_sq.y.sqrt(),
                unscaled_sq.z.sqrt(),
                unscaled_sq.w.sqrt(),
            );
            let d3 = Vec4::ONE - dist_inv;
            let distance4 = unscaled * d3;
            let distance = distance4.x;

            delta_swing0 = 100.0 * (distance4.y - distance);
            delta_swing1 = 100.0 * (distance4.z - distance);

            let gradient = delta_swing0 * delta_swing0 + delta_swing1 * delta_swing1;
            let grad0 = -distance / gradient;
            delta_swing0 *= grad0;
            delta_swing1 *= grad0;
            elliptical_applied = true;
        }
    }

    if schema.cone_limit_enabled != 0 {
        let cone_angle = schema.cone_angle_corrected;
        let rad_sq = Vec4::splat(cone_angle * cone_angle);
        let distance4 = u * u + v * v - rad_sq;
        let distance = distance4.x;

        if distance > 0.0 {
            let dc0 = 100.0 * (distance4.y - distance);
            let dc1 = 100.0 * (distance4.z - distance);
            let gradient = dc0 * dc0 + dc1 * dc1;
            let grad0 = -distance / gradient;
            delta_swing0 += dc0 * grad0;
            delta_swing1 += dc1 * grad0;
        } else if !elliptical_applied {
            return;
        }
    } else if !elliptical_applied {
        return;
    }

    delta_swing0 *= schema.erp;
    delta_swing1 *= schema.erp;

    // Swing axes are taken from axisA in the *original* core frames.
    let q_a = to_quat(schema.core_q_world_a);
    let q_b = to_quat(schema.core_q_world_b);

    let mut swing0_jac = TwoAngJacobian::ZERO;
    swing0_jac.angular[0] = from_vec4(rotate_vec(q_a, swing_axis0));
    swing0_jac.angular[1] = from_vec4(rotate_vec(q_b, -swing_axis0));
    let mut swing1_jac = TwoAngJacobian::ZERO;
    swing1_jac.angular[0] = from_vec4(rotate_vec(q_a, swing_axis1));
    swing1_jac.angular[1] = from_vec4(rotate_vec(q_b, -swing_axis1));

    let inv_eff_mass0 = angular_diag(&swing0_jac, m_a, m_b);
    let inv_eff_mass1 = angular_diag(&swing1_jac, m_a, m_b);

    let impulse0 = div_set_zero(-delta_swing0, inv_eff_mass0);
    let impulse1 = div_set_zero(delta_swing1, inv_eff_mass1);

    apply_angular_impulse(impulse0, &swing0_jac, m_a, m_b, &mut temps[0]);
    apply_angular_impulse(impulse1, &swing1_jac, m_a, m_b, &mut temps[1]);
}

/// `hkVector4::mul` by `(1, sampleDist, sampleDist, 1)`, then add the
/// broadcast of the first lane, then scale by `(0.5, sampleFact, sampleFact, 0)`.
fn sample_triple(v: Vec4) -> Vec4 {
    let scaled = v * Vec4::new(1.0, SAMPLE_DIST, SAMPLE_DIST, 1.0);
    let scaled = scaled + Vec4::splat(scaled.x);
    scaled * Vec4::new(0.5, SAMPLE_FACT, SAMPLE_FACT, 0.0)
}

#[inline]
fn sqrt_inv_vec(v: Vec4) -> Vec4 {
    Vec4::new(
        sqrt_inv_set_zero(v.x),
        sqrt_inv_set_zero(v.y),
        sqrt_inv_set_zero(v.z),
        sqrt_inv_set_zero(v.w),
    )
}

// ---------------------------------------------------------------------------
// Cone limit
// ---------------------------------------------------------------------------

/// `solveConeLimit`.
pub(crate) fn solve_cone_limit(
    schema: &ConeLimitSchema,
    info: &SolverStepInfo,
    m_a: &mut VelocityAccumulator,
    m_b: &mut VelocityAccumulator,
    temps: &mut [f32],
) {
    assert!(!temps.is_empty(), "solve_cone_limit needs 1 temp lane");

    let initial_errors = Vec4::new(
        schema.initial_min_error,
        schema.initial_max_error,
        schema.padding[0],
        schema.padding[1],
    );
    let previous_impulse_sum = temps[0];

    // Integrate angular velocities.
    let v_factor = info.inv_integrate_velocity_factor - 1.0;
    let v_ang_a = m_a.angular_vel + m_a.sum_angular_vel * v_factor;
    let v_ang_b = m_b.angular_vel + m_b.sum_angular_vel * v_factor;
    let dt = info.sub_step_delta_time;
    let delta_angle_a = v_ang_a * dt;
    let delta_angle_b = v_ang_b * dt;

    // Early out: with no impulse yet applied, slack wider than the rotation in
    // this substep cannot violate either limit.
    if previous_impulse_sum == 0.0 {
        let summed = delta_angle_a * delta_angle_a + delta_angle_b * delta_angle_b;
        let max_delta_angle_sq = Vec4::splat(summed.x + summed.y + summed.z);
        let initial_errors_sq = initial_errors * initial_errors;
        let neg_initial = -initial_errors;
        let flipped = Vec4::new(
            flip_sign_lane(initial_errors_sq.x, neg_initial.x),
            flip_sign_lane(initial_errors_sq.y, neg_initial.y),
            flip_sign_lane(initial_errors_sq.z, neg_initial.z),
            flip_sign_lane(initial_errors_sq.w, neg_initial.w),
        );
        if flipped.x > max_delta_angle_sq.x && flipped.y > max_delta_angle_sq.y {
            return;
        }
    }

    // Predict aFromB at the end of the substep.
    let dq_a = Quat::from_xyzw(delta_angle_a.x, delta_angle_a.y, delta_angle_a.z, 2.0);
    let dq_b = Quat::from_xyzw(delta_angle_b.x, delta_angle_b.y, delta_angle_b.z, 2.0);
    let mut a_from_b = to_quat(schema.a_from_b) * dq_b;
    a_from_b = quat_conjugate(dq_a) * a_from_b;
    a_from_b = normalize_quat(a_from_b);

    let axis_a_in_a = to_vec4(schema.axis_a_in_a);
    let axis_b_in_a = rotate_vec(a_from_b, to_vec4(schema.axis_b_in_b));

    let jac_a = cross3(axis_a_in_a, axis_b_in_a);
    let jac_b = rotate_inv_vec(a_from_b, jac_a);

    let axis_length_sq = jac_a.dot3(jac_a);
    let inv_axis_len = sqrt_inv_set_zero(axis_length_sq);
    let sin_angle = axis_length_sq * inv_axis_len;

    let inv_eff_terms =
        jac_a * jac_a * m_a.inverse_inertia_mass + jac_b * jac_b * m_b.inverse_inertia_mass;
    let inv_effective_mass = inv_eff_terms.x + inv_eff_terms.y + inv_eff_terms.z;
    let effective_mass = reciprocal_set_zero(inv_effective_mass) * axis_length_sq;

    let jac_a = jac_a * inv_axis_len;
    let jac_b = jac_b * inv_axis_len;

    let cos_angle = axis_a_in_a.dot3(axis_b_in_a);
    let errors = to_vec4(schema.calculate_error(sin_angle, cos_angle));

    // Slightly reduce any error that does not exceed the initial error, and
    // damp the remainder. `setMinI`/`setMaxI` are integer min/max; identical to
    // the float variants for the finite inputs used here.
    let mut clipped_errors = sdk_vec_min(errors, initial_errors);
    clipped_errors = sdk_vec_max(clipped_errors, Vec4::ZERO);
    let tau = schema.axis_a_in_a.w;
    let damping = schema.axis_b_in_b.w;
    let errors = clipped_errors * tau + (errors - clipped_errors) * damping;

    let impulses = errors * (info.sub_step_inv_delta_time * effective_mass);

    // Clip and combine: only the first lane is negated, rest keep the sum.
    let mut new_impulses = Vec4::splat(previous_impulse_sum);
    new_impulses.x = -new_impulses.x;
    new_impulses += impulses;
    let new_impulses = sdk_vec_max(new_impulses, Vec4::ZERO);

    let new_impulse_sum = new_impulses.y - new_impulses.x;
    temps[0] = new_impulse_sum;

    let delta_impulse = new_impulse_sum - previous_impulse_sum;
    m_a.angular_vel += (m_a.inverse_inertia_mass * jac_a) * delta_impulse;
    m_b.angular_vel -= (m_b.inverse_inertia_mass * jac_b) * delta_impulse;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::phys_solver::constraint_atom::atom::Quaternion;
    use crate::phys_solver::constraint_atom::atom::Vector4;

    const DT: f32 = 1.0 / 60.0;

    fn info() -> SolverStepInfo {
        SolverStepInfo {
            sub_step_delta_time: DT,
            sub_step_inv_delta_time: 60.0,
            delta_time: DT,
            num_steps: 1.0,
            inv_num_steps: 1.0,
            integrate_velocity_factor: 1.0,
            inv_integrate_velocity_factor: 1.0,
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

    fn atom(x: f32, y: f32, z: f32, w: f32) -> Vector4 {
        Vector4 { x, y, z, w }
    }

    fn quat(x: f32, y: f32, z: f32, w: f32) -> Quaternion {
        Quaternion { x, y, z, w }
    }

    fn approx(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() < 1e-4,
            "expected {expected}, got {actual}"
        );
    }

    fn close_xyz(actual: Vec4, expected: Vec4) {
        approx(actual.x, expected.x);
        approx(actual.y, expected.y);
        approx(actual.z, expected.z);
    }

    // ---- deformable linear -------------------------------------------------

    /// Point-mass-ish deformable link: zero arms, unit COM difference, bulky
    /// strength so the impulse is not clamped.
    fn deformable_lin_schema(yield_diag: f32) -> DeformableLin3DSchema {
        let mut s = DeformableLin3DSchema::default();
        s.set_pivots(atom(0.0, 0.0, 0.0, 0.0), atom(0.0, 0.0, 0.0, 0.0));
        s.set_offsets(atom(0.0, 0.0, 0.0, 0.0), atom(0.0, 0.0, 0.0, 0.0));
        s.set_strength(
            1.0,
            atom(yield_diag, yield_diag, yield_diag, 0.0),
            atom(0.0, 0.0, 0.0, 0.0),
            atom(1000.0, 1000.0, 1000.0, 0.0),
            atom(0.0, 0.0, 0.0, 0.0),
        );
        s.set_data(1.0, 0.0, 1.0, 10.0);
        s.world_com_b_diff_a = atom(1.0, 0.0, 0.0, 0.0);
        s
    }

    #[test]
    fn deformable_lin_point_masses_pull_together() {
        let schema = deformable_lin_schema(1000.0);
        let mut a = acc(0.5, Vec4::ZERO);
        let mut b = acc(0.5, Vec4::ZERO);
        let mut temps = [0.0f32; 3];

        solve_deformable_lin_3d(&schema, &info(), &mut a, &mut b, &mut temps);

        // K = diag(1,1,1), e = (1,0,0) -> lambda = (1,0,0).
        assert_eq!(temps, [1.0, 0.0, 0.0]);
        close_xyz(a.linear_vel, Vec4::new(0.5, 0.0, 0.0, 0.0));
        close_xyz(b.linear_vel, Vec4::new(-0.5, 0.0, 0.0, 0.0));
        assert_eq!(a.angular_vel, Vec4::ZERO);
        assert_eq!(b.angular_vel, Vec4::ZERO);
    }

    #[test]
    fn deformable_lin_clamps_lambda_to_yield_strength() {
        // Initial distance == current distance, so `distScale` is zero and the
        // yield strength is the cap: lambda = 0.25 instead of 1.
        let schema = deformable_lin_schema(0.25);
        let mut a = acc(0.5, Vec4::ZERO);
        let mut b = acc(0.5, Vec4::ZERO);
        let mut temps = [0.0f32; 3];

        solve_deformable_lin_3d(&schema, &info(), &mut a, &mut b, &mut temps);

        approx(temps[0], 0.25);
        approx(a.linear_vel.x, 0.125);
        approx(b.linear_vel.x, -0.125);
    }

    #[test]
    fn deformable_lin_arm_couples_into_angular_velocity() {
        // Arm A = (0,1,0) with length 1, equal inverse inertia (2,3,4).
        // K = diag(5,1,3), e = (1,-1,0) -> lambda = (0.2,-1,0);
        // UA * lambda = (0,0,-0.2) -> dOmega_A = (0,0,-0.8).
        let mut schema = deformable_lin_schema(1000.0);
        schema.set_pivots(atom(0.0, 1.0, 0.0, 0.0), atom(0.0, 0.0, 0.0, 0.0));

        let mut a = acc(0.5, Vec4::new(2.0, 3.0, 4.0, 0.0));
        let mut b = acc(0.5, Vec4::new(2.0, 3.0, 4.0, 0.0));
        let mut temps = [0.0f32; 3];

        solve_deformable_lin_3d(&schema, &info(), &mut a, &mut b, &mut temps);

        approx(temps[0], 0.2);
        approx(temps[1], -1.0);
        approx(temps[2], 0.0);
        close_xyz(a.linear_vel, Vec4::new(0.1, -0.5, 0.0, 0.0));
        close_xyz(b.linear_vel, Vec4::new(-0.1, 0.5, 0.0, 0.0));
        close_xyz(a.angular_vel, Vec4::new(0.0, 0.0, -0.8, 0.0));
        assert_eq!(b.angular_vel, Vec4::ZERO);
    }

    #[test]
    fn deformable_lin_offsets_subtract_from_the_error() {
        // offsetA = (0.5,0,0) leaves e = (0.5,0,0) -> half the impulse.
        let mut schema = deformable_lin_schema(1000.0);
        schema.set_offsets(atom(0.5, 0.0, 0.0, 0.0), atom(0.0, 0.0, 0.0, 0.0));
        schema.set_data(1.0, 0.0, 1.0, 10.0);

        let mut a = acc(0.5, Vec4::ZERO);
        let mut b = acc(0.5, Vec4::ZERO);
        let mut temps = [0.0f32; 3];

        solve_deformable_lin_3d(&schema, &info(), &mut a, &mut b, &mut temps);

        approx(temps[0], 0.5);
        approx(a.linear_vel.x, 0.25);
        approx(b.linear_vel.x, -0.25);
    }

    // ---- deformable angular -----------------------------------------------

    fn deformable_ang_schema(erp: f32) -> DeformableAng3DSchema {
        let mut s = DeformableAng3DSchema::default();
        s.set_pivots(Quaternion::IDENTITY, Quaternion::IDENTITY);
        s.set_offsets(Quaternion::IDENTITY, Quaternion::IDENTITY);
        s.set_strength(
            1.0,
            atom(1000.0, 1000.0, 1000.0, 0.0),
            atom(0.0, 0.0, 0.0, 0.0),
            atom(1000.0, 1000.0, 1000.0, 0.0),
            atom(0.0, 0.0, 0.0, 0.0),
        );
        s.set_data(erp, 0.0, 0.99, 0.0);
        s
    }

    /// 90° about +x: `(s, 0, 0, s)` with `s = 1/√2`.
    fn half_sqrt2() -> f32 {
        core::f32::consts::FRAC_1_SQRT_2
    }

    #[test]
    fn deformable_ang_pivot_rotation_drives_lambda() {
        let mut schema = deformable_ang_schema(1.0);
        schema.core_from_pivot_b = quat(half_sqrt2(), 0.0, 0.0, half_sqrt2());

        let mut a = acc(1.0, Vec4::new(1.0, 1.0, 1.0, 0.0));
        let mut b = acc(1.0, Vec4::new(1.0, 1.0, 1.0, 0.0));
        let mut temps = [0.0f32; 3];

        solve_deformable_ang_3d(&schema, &info(), &mut a, &mut b, &mut temps);

        // pAB = (s,0,0,s); K = diag(0.25, 0.5, 0.5); bias x = -s
        // -> lambda x = -4s = -2.8284. UAT * lambda = (1,0,0),
        // UBT * lambda = (-1,0,0).
        approx(temps[0], -4.0 * half_sqrt2());
        approx(temps[1], 0.0);
        approx(temps[2], 0.0);
        close_xyz(a.angular_vel, Vec4::new(1.0, 0.0, 0.0, 0.0));
        close_xyz(b.angular_vel, Vec4::new(-1.0, 0.0, 0.0, 0.0));
        assert_eq!(a.linear_vel, Vec4::ZERO);
        assert_eq!(b.linear_vel, Vec4::ZERO);
    }

    #[test]
    fn deformable_ang_offset_rotation_matches_pivot_rotation() {
        // A rotation in `pivotFromOffsetB` produces the same pAB (and solve) as
        // the same rotation in `coreFromPivotB`.
        let mut schema = deformable_ang_schema(1.0);
        schema.pivot_from_offset_b = quat(half_sqrt2(), 0.0, 0.0, half_sqrt2());

        let mut a = acc(1.0, Vec4::new(1.0, 1.0, 1.0, 0.0));
        let mut b = acc(1.0, Vec4::new(1.0, 1.0, 1.0, 0.0));
        let mut temps = [0.0f32; 3];

        solve_deformable_ang_3d(&schema, &info(), &mut a, &mut b, &mut temps);

        approx(temps[0], -4.0 * half_sqrt2());
        close_xyz(a.angular_vel, Vec4::new(1.0, 0.0, 0.0, 0.0));
        close_xyz(b.angular_vel, Vec4::new(-1.0, 0.0, 0.0, 0.0));
    }

    #[test]
    fn deformable_ang_erp_scales_the_bias() {
        let mut schema = deformable_ang_schema(0.5);
        schema.core_from_pivot_b = quat(half_sqrt2(), 0.0, 0.0, half_sqrt2());

        let mut a = acc(1.0, Vec4::new(1.0, 1.0, 1.0, 0.0));
        let mut b = acc(1.0, Vec4::new(1.0, 1.0, 1.0, 0.0));
        let mut temps = [0.0f32; 3];

        solve_deformable_ang_3d(&schema, &info(), &mut a, &mut b, &mut temps);

        approx(temps[0], -2.0 * half_sqrt2());
        close_xyz(a.angular_vel, Vec4::new(0.5, 0.0, 0.0, 0.0));
        close_xyz(b.angular_vel, Vec4::new(-0.5, 0.0, 0.0, 0.0));
    }

    // ---- elliptical limit -------------------------------------------------

    fn elliptical_schema() -> EllipticalLimitSchema {
        EllipticalLimitSchema {
            erp: 1.0,
            swing0: 1.0,
            swing1: 1.0,
            swing0_inv: 1.0,
            swing1_inv: 1.0,
            ..Default::default()
        }
    }

    /// axisB = 90° rotation about `(0,1,1)/√2`; worldQconstraintB becomes its
    /// conjugate of `constraintQcoreB`.
    fn configured_elliptical_schema() -> EllipticalLimitSchema {
        let mut s = elliptical_schema();
        s.constraint_q_core_b = quat(0.0, -0.5, -0.5, half_sqrt2());
        s
    }

    #[test]
    fn elliptical_returns_early_when_no_limit_is_enabled() {
        let schema = elliptical_schema();
        let mut a = acc(1.0, Vec4::ONE);
        let mut b = acc(1.0, Vec4::ONE);
        let mut temps = [7.0f32, 9.0];

        solve_elliptical_limit(&schema, &info(), &mut a, &mut b, &mut temps);

        assert_eq!(temps, [7.0, 9.0]);
        assert_eq!(a.angular_vel, Vec4::ZERO);
        assert_eq!(b.angular_vel, Vec4::ZERO);
    }

    #[test]
    fn elliptical_swing_limit_applies_both_impulses() {
        let mut schema = configured_elliptical_schema();
        schema.elliptical_limit_enabled = 1;

        let mut a = acc(1.0, Vec4::new(1.0, 1.0, 1.0, 0.0));
        let mut b = acc(1.0, Vec4::new(1.0, 1.0, 1.0, 0.0));
        let mut temps = [0.0f32; 2];

        solve_elliptical_limit(&schema, &info(), &mut a, &mut b, &mut temps);

        // Hand-evaluated Lambert-projection gradient (see the P4c report):
        // deltaSwing0 = -0.413506, deltaSwing1 = +0.414958; with
        // invEffMass = 2 + eps these give impulses (+0.206753, +0.207479)
        // about the y and z axes respectively.
        approx(temps[0], 0.206753);
        approx(temps[1], 0.207479);
        close_xyz(a.angular_vel, Vec4::new(0.0, 0.206753, 0.207479, 0.0));
        close_xyz(b.angular_vel, Vec4::new(0.0, -0.206753, -0.207479, 0.0));
    }

    #[test]
    fn cone_swing_branch_applies_impulses() {
        let mut schema = configured_elliptical_schema();
        schema.cone_limit_enabled = 1;
        schema.cone_angle_corrected = 1.0;

        let mut a = acc(1.0, Vec4::new(1.0, 1.0, 1.0, 0.0));
        let mut b = acc(1.0, Vec4::new(1.0, 1.0, 1.0, 0.0));
        let mut temps = [0.0f32; 2];

        solve_elliptical_limit(&schema, &info(), &mut a, &mut b, &mut temps);

        // deltaCone0 = -0.353580, deltaCone1 = +0.353568 -> impulses about y/z.
        approx(temps[0], 0.176790);
        approx(temps[1], 0.176784);
        close_xyz(a.angular_vel, Vec4::new(0.0, 0.176790, 0.176784, 0.0));
        close_xyz(b.angular_vel, Vec4::new(0.0, -0.176790, -0.176784, 0.0));
    }

    #[test]
    fn cone_branch_returns_when_inside_radius() {
        let mut schema = configured_elliptical_schema();
        schema.cone_limit_enabled = 1;
        schema.cone_angle_corrected = 2.0; // rad² = 4 > |swing|² ≈ 2

        let mut a = acc(1.0, Vec4::ONE);
        let mut b = acc(1.0, Vec4::ONE);
        let mut temps = [7.0f32, 9.0];

        solve_elliptical_limit(&schema, &info(), &mut a, &mut b, &mut temps);

        assert_eq!(temps, [7.0, 9.0]);
        assert_eq!(a.angular_vel, Vec4::ZERO);
        assert_eq!(b.angular_vel, Vec4::ZERO);
    }

    // ---- cone limit -------------------------------------------------------

    /// Axes at 90° with an intentionally simple error estimate:
    /// errors = (-0.3, +0.3, -0.3, -0.3), so the max-limit side is exceeded.
    fn cone_schema() -> ConeLimitSchema {
        ConeLimitSchema {
            axis_a_in_a: atom(1.0, 0.0, 0.0, 0.0), // w = tau = 0
            axis_b_in_b: atom(0.0, 1.0, 0.0, 1.0), // w = damping = 1
            estimate_coefficients: atom(0.5, 0.6, 0.2, 0.3),
            ..Default::default()
        }
    }

    #[test]
    fn cone_limit_early_out_ignores_slack_below_velocity() {
        // Negative initial errors (slack) with zero velocities and no previous
        // impulse -> the substep cannot violate either limit.
        let mut schema = cone_schema();
        schema.initial_min_error = -0.1;
        schema.initial_max_error = -0.1;

        let mut a = acc(1.0, Vec4::new(1.0, 1.0, 1.0, 0.0));
        let mut b = acc(1.0, Vec4::new(0.0, 0.0, 0.0, 0.0));
        let mut temps = [0.0f32];

        solve_cone_limit(&schema, &info(), &mut a, &mut b, &mut temps);

        // Early out leaves the temp lane untouched; a real solve would have
        // added ~18 to A's angular velocity.
        assert_eq!(temps, [0.0]);
        assert_eq!(a.angular_vel, Vec4::ZERO);
        assert_eq!(b.angular_vel, Vec4::ZERO);
    }

    #[test]
    fn cone_limit_hand_computed_impulse() {
        // At 90°: sin = 1, cos = 0; errors = (-0.3, 0.3, -0.3, -0.3). With
        // tau=0, damping=1 the errors pass through. effectiveMass = 1,
        // impulses = 60 * errors, lane 0 negated: (-18, 18, -18, -18), clamped
        // to (0, 18, 0, 0), newImpulseSum = 18. jacA = (0,0,1), so A's angular
        // z velocity jumps by 18.
        let schema = cone_schema();
        let mut a = acc(1.0, Vec4::new(1.0, 1.0, 1.0, 0.0));
        let mut b = acc(0.0, Vec4::ZERO);
        let mut temps = [0.0f32];

        solve_cone_limit(&schema, &info(), &mut a, &mut b, &mut temps);

        approx(temps[0], 18.0);
        close_xyz(a.angular_vel, Vec4::new(0.0, 0.0, 18.0, 0.0));
        assert_eq!(b.angular_vel, Vec4::ZERO);
    }

    #[test]
    fn cone_limit_relaunch_adds_to_the_previous_impulse() {
        // previous = 10: newImpulses = (-10+(-18), 10+18, 10-18, 10-18)
        // = (-28, 28, -8, -8) -> clamp (0, 28, 0, 0), sum = 28; delta = 18.
        let schema = cone_schema();
        let mut a = acc(1.0, Vec4::new(1.0, 1.0, 1.0, 0.0));
        let mut b = acc(0.0, Vec4::ZERO);
        let mut temps = [10.0f32];

        solve_cone_limit(&schema, &info(), &mut a, &mut b, &mut temps);

        approx(temps[0], 28.0);
        close_xyz(a.angular_vel, Vec4::new(0.0, 0.0, 18.0, 0.0));
        assert_eq!(b.angular_vel, Vec4::ZERO);
    }
}
