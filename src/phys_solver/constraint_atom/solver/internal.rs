//! Solver-side math helpers shared by the P4 iterate implementations.
//!
//! Ports `hknpSolverInternal.h` (projected velocity / RHS / impulse
//! application) and the small vector/quaternion helpers from
//! `hknpSolverFunction.hxx`. Accumulators hold `glam::Vec4` (xyz used; `w` is
//! ignored unless noted); schema Jacobians use the atom `Vector4`.

use crate::base_math::{Mat3, Mat3Ext, Quat, Vec3, Vec4, Vec4Ext};

use crate::phys_solver::constraint_atom::atom::{Quaternion, RotationMatrix3, Vector4};
use crate::phys_solver::constraint_atom::schema::{OneLinTwoAngJacobian, TwoAngJacobian};
use crate::phys_solver::constraint_atom::solver::body::VelocityAccumulator;
use crate::phys_solver::constraint_atom::solver_info::SolverStepInfo;

const EPS_SQRD: f32 = f32::EPSILON * f32::EPSILON;

#[inline]
pub(crate) fn to_vec4(v: Vector4) -> Vec4 {
    Vec4::new(v.x, v.y, v.z, v.w)
}

#[inline]
pub(crate) fn from_vec4(v: Vec4) -> Vector4 {
    Vector4 {
        x: v.x,
        y: v.y,
        z: v.z,
        w: v.w,
    }
}


#[inline]
pub(crate) fn lane_mul3(a: Vec4, b: Vec4) -> Vec4 {
    Vec4::new(a.x * b.x, a.y * b.y, a.z * b.z, 0.0)
}

#[inline]
fn lane_mul4(a: Vec4, b: Vec4) -> Vec4 {
    Vec4::new(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w)
}

/// `hkVector4::setClampedToMaxLength` (all four lanes are scaled).
pub(crate) fn clamp_to_max_length(v: Vec4, max: f32) -> Vec4 {
    let len_sq = v.dot3(v);
    if len_sq > max * max {
        // Mirrors the SDK: no zero/negative-max special case; a negative max
        // flips the vector and a zero max zeroes it.
        v * (max / len_sq.sqrt())
    } else {
        v
    }
}

/// `hkSimdReal::setClamped` — clamp high first (NaN maps to `hi`), then floor.
#[inline]
pub(crate) fn clamp_scalar_bounds(v: f32, lo: f32, hi: f32) -> f32 {
    let clamped = if hi > v { v } else { hi };
    // `setMax(minVal, clamped)` keeps `clamped` when either side is NaN.
    if lo > clamped { lo } else { clamped }
}

// ---------------------------------------------------------------------------
// Jacobian projection / RHS helpers (`hknpSolverInternal.h`)
// ---------------------------------------------------------------------------

pub(crate) fn linear_projected_velocity_vectors(
    jac: &OneLinTwoAngJacobian,
    m_a: &VelocityAccumulator,
    m_b: &VelocityAccumulator,
    info: &SolverStepInfo,
) -> (Vec4, Vec4) {
    let lin_a = m_a.linear_vel - m_a.sum_linear_vel;
    let aug_a = m_a.angular_vel - m_a.sum_angular_vel;
    let lin_b = m_b.linear_vel - m_b.sum_linear_vel;
    let ang_b = m_b.angular_vel - m_b.sum_angular_vel;

    let c = lane_mul4(lin_a - lin_b, to_vec4(jac.linear));
    let a = lane_mul4(aug_a, to_vec4(jac.angular[0]));
    let b = lane_mul4(ang_b, to_vec4(jac.angular[1]));
    let vel4 = (a + b) + c;

    let c_sum = lane_mul4(m_a.sum_linear_vel - m_b.sum_linear_vel, to_vec4(jac.linear));
    let a_sum = lane_mul4(m_a.sum_angular_vel, to_vec4(jac.angular[0]));
    let b_sum = lane_mul4(m_b.sum_angular_vel, to_vec4(jac.angular[1]));
    let mut svel4 = (a_sum + b_sum) + c_sum;
    svel4 *= info.inv_integrate_velocity_factor;
    (vel4, svel4)
}

pub(crate) fn angular_projected_velocity_vectors(
    jac: &TwoAngJacobian,
    m_a: &VelocityAccumulator,
    m_b: &VelocityAccumulator,
    info: &SolverStepInfo,
) -> (Vec4, Vec4) {
    let ang_a = m_a.angular_vel - m_a.sum_angular_vel;
    let ang_b = m_b.angular_vel - m_b.sum_angular_vel;
    let a = lane_mul4(ang_a, to_vec4(jac.angular[0]));
    let b = lane_mul4(ang_b, to_vec4(jac.angular[1]));
    let vel4 = a + b;

    let a_sum = lane_mul4(m_a.sum_angular_vel, to_vec4(jac.angular[0]));
    let b_sum = lane_mul4(m_b.sum_angular_vel, to_vec4(jac.angular[1]));
    let mut svel4 = a_sum + b_sum;
    svel4 *= info.inv_integrate_velocity_factor;
    (vel4, svel4)
}

/// `hknpSolver::getLinearDv0UserTauWithCustomRhs`.
pub(crate) fn get_linear_dv0_user_tau_with_custom_rhs(
    jac: &OneLinTwoAngJacobian,
    m_a: &VelocityAccumulator,
    m_b: &VelocityAccumulator,
    info: &SolverStepInfo,
    tau: f32,
    damping: f32,
    rhs: f32,
) -> f32 {
    let (vel4, svel4) = linear_projected_velocity_vectors(jac, m_a, m_b, info);
    let rhs_update = svel4 * tau + vel4 * damping;
    let ru = rhs_update.x + rhs_update.y + rhs_update.z;
    rhs * tau - ru
}

/// `hknpSolver::getLinearDv0UserTau`.
pub(crate) fn get_linear_dv0_user_tau(
    jac: &OneLinTwoAngJacobian,
    m_a: &VelocityAccumulator,
    m_b: &VelocityAccumulator,
    info: &SolverStepInfo,
    tau: f32,
    damping: f32,
) -> f32 {
    get_linear_dv0_user_tau_with_custom_rhs(jac, m_a, m_b, info, tau, damping, jac.rhs())
}

/// `hknpSolver::getLinearDv0` (raw velocities; accumulated sums are ignored).
pub(crate) fn get_linear_dv0(
    jac: &OneLinTwoAngJacobian,
    m_a: &VelocityAccumulator,
    m_b: &VelocityAccumulator,
) -> f32 {
    let c = lane_mul4(m_a.linear_vel - m_b.linear_vel, to_vec4(jac.linear));
    let a = lane_mul4(m_a.angular_vel, to_vec4(jac.angular[0]));
    let b = lane_mul4(m_b.angular_vel, to_vec4(jac.angular[1]));
    let sum = (a + b) + c;
    jac.rhs() - (sum.x + sum.y + sum.z)
}

/// `hknpSolver::getAngularDv0UserTauWithCustomRhs`.
pub(crate) fn get_angular_dv0_user_tau_with_custom_rhs(
    jac: &TwoAngJacobian,
    m_a: &VelocityAccumulator,
    m_b: &VelocityAccumulator,
    info: &SolverStepInfo,
    tau: f32,
    damping: f32,
    rhs: f32,
) -> f32 {
    let (vel4, svel4) = angular_projected_velocity_vectors(jac, m_a, m_b, info);
    let rhs_update = svel4 * tau + vel4 * damping;
    let ru = rhs_update.x + rhs_update.y + rhs_update.z;
    rhs * tau - ru
}

/// `hknpSolver::getAngularDv0UserTau`.
pub(crate) fn get_angular_dv0_user_tau(
    jac: &TwoAngJacobian,
    m_a: &VelocityAccumulator,
    m_b: &VelocityAccumulator,
    info: &SolverStepInfo,
    tau: f32,
    damping: f32,
) -> f32 {
    // `TwoAngJacobian` stores the angular RHS in `angular[1].w`.
    get_angular_dv0_user_tau_with_custom_rhs(jac, m_a, m_b, info, tau, damping, jac.angular[1].w)
}

/// `hknpSolver::getAngularDv0`.
pub(crate) fn get_angular_dv0(
    jac: &TwoAngJacobian,
    m_a: &VelocityAccumulator,
    m_b: &VelocityAccumulator,
) -> f32 {
    let a = lane_mul4(m_a.angular_vel, to_vec4(jac.angular[0]));
    let b = lane_mul4(m_b.angular_vel, to_vec4(jac.angular[1]));
    let sum = a + b;
    jac.angular[1].w - (sum.x + sum.y + sum.z)
}

// ---------------------------------------------------------------------------
// Impulse application (`hknpSolver::applyImpulse*`)
// ---------------------------------------------------------------------------

/// `hknpSolver::applyImpulse` for a 1Lin2Ang Jacobian.
pub(crate) fn apply_impulse(
    imp: f32,
    jac: &OneLinTwoAngJacobian,
    m_a: &mut VelocityAccumulator,
    m_b: &mut VelocityAccumulator,
    temp: &mut f32,
) {
    let imp_a = m_a.inverse_inertia_mass * imp;
    let imp_b = m_b.inverse_inertia_mass * imp;
    let lin_a = Vec4::splat(imp_a.w);
    let lin_b = Vec4::splat(imp_b.w);
    let jac_lin = to_vec4(jac.linear);

    m_a.linear_vel += lane_mul4(jac_lin, lin_a);
    m_b.linear_vel -= lane_mul4(jac_lin, lin_b);
    m_a.angular_vel += lane_mul4(to_vec4(jac.angular[0]), imp_a);
    m_b.angular_vel += lane_mul4(to_vec4(jac.angular[1]), imp_b);
    *temp += imp;
}

/// `hknpSolver::applyAngularImpulse`.
pub(crate) fn apply_angular_impulse(
    imp: f32,
    jac: &TwoAngJacobian,
    m_a: &mut VelocityAccumulator,
    m_b: &mut VelocityAccumulator,
    temp: &mut f32,
) {
    let imp_a = m_a.inverse_inertia_mass * imp;
    let imp_b = m_b.inverse_inertia_mass * imp;
    m_a.angular_vel += lane_mul4(to_vec4(jac.angular[0]), imp_a);
    m_b.angular_vel += lane_mul4(to_vec4(jac.angular[1]), imp_b);
    *temp += imp;
}

/// `hknpSolver::applyLinearImpulse` — B's angular delta is subtracted.
pub(crate) fn apply_linear_impulse(
    lin_impulse: Vec4,
    local_ang_a: Vec4,
    local_ang_b: Vec4,
    m_a: &mut VelocityAccumulator,
    m_b: &mut VelocityAccumulator,
) {
    let d_omega_a = lane_mul4(m_a.inverse_inertia_mass, local_ang_a);
    let d_omega_b = lane_mul4(m_b.inverse_inertia_mass, local_ang_b);
    m_a.angular_vel += d_omega_a;
    m_b.angular_vel -= d_omega_b;

    let inv_mass_a = m_a.inverse_inertia_mass.w;
    let inv_mass_b = m_b.inverse_inertia_mass.w;
    m_a.linear_vel += lin_impulse * inv_mass_a;
    m_b.linear_vel -= lin_impulse * inv_mass_b;
}

/// `hknpSolver::applyLocalAngularImpulse` — both angular deltas are added.
#[allow(dead_code)] // frozen P4 helper; its 3D rows land in P4c.
pub(crate) fn apply_local_angular_impulse(
    local_ang_a: Vec4,
    local_ang_b: Vec4,
    m_a: &mut VelocityAccumulator,
    m_b: &mut VelocityAccumulator,
) {
    let d_omega_a = lane_mul4(m_a.inverse_inertia_mass, local_ang_a);
    let d_omega_b = lane_mul4(m_b.inverse_inertia_mass, local_ang_b);
    m_a.angular_vel += d_omega_a;
    m_b.angular_vel += d_omega_b;
}

// ---------------------------------------------------------------------------
// Quaternion helpers
// ---------------------------------------------------------------------------

#[inline]
pub(crate) fn to_quat(q: Quaternion) -> Quat {
    Quat::from_xyzw(q.x, q.y, q.z, q.w)
}

#[inline]
pub(crate) fn from_quat(q: Quat) -> Quaternion {
    Quaternion {
        x: q.x,
        y: q.y,
        z: q.z,
        w: q.w,
    }
}

/// `hkVector4::normalize<4, HK_ACC_FULL, HK_SQRT_IGNORE>`.
pub(crate) fn normalize_quat(q: Quat) -> Quat {
    // IGNORE has no zero guard: a zero quaternion propagates inf/NaN, as in the SDK.
    q * (1.0 / q.length_squared().sqrt())
}

/// `hkVector4::_setRotatedDir(quat, v)` — rotates all four lanes.
///
/// xyz is `q·v.xyz·q⁻¹`; the SDK's quaternion expansion also transforms the
/// `w` lane: `2·(v.w·(q.w² − ½) + q.w·(q.xyz·v.xyz))` (`hkVector4f.inl`). The
/// scalar operation order is kept for parity.
#[inline]
pub(crate) fn rotate_vec(q: Quat, v: Vec4) -> Vec4 {
    let r = q.mul_vec3(Vec3::new(v.x, v.y, v.z));
    let qw2_minus_half = q.w * q.w - 0.5;
    let imag_dot_dir = q.x * v.x + q.y * v.y + q.z * v.z;
    let w = v.w * qw2_minus_half + q.w * imag_dot_dir;
    Vec4::new(r.x, r.y, r.z, w + w)
}

/// `hkVector4::_setRotatedInverseDir(quat, v)` — the SDK conjugates the
/// quaternion without renormalising it (`setInverse`).
#[inline]
pub(crate) fn rotate_inv_vec(q: Quat, v: Vec4) -> Vec4 {
    rotate_vec(Quat::from_xyzw(-q.x, -q.y, -q.z, q.w), v)
}

/// `hkMatrix3::_setRotatedDir(matrix, v)` — all four lanes follow the columns.
#[inline]
pub(crate) fn rotate_matrix(dir: &RotationMatrix3, v: Vec4) -> Vec4 {
    let c0 = to_vec4(dir.col0);
    let c1 = to_vec4(dir.col1);
    let c2 = to_vec4(dir.col2);
    let mut r = c0 * v.x;
    r += c1 * v.y;
    r += c2 * v.z;
    r
}

/// `integrateRotation` from `hknpSolverFunction.hxx`: half-angle integration
/// of the angular velocities, expressed relative to the current core
/// quaternions.
fn integrate_rotation(
    v_ang_a: Vec4,
    v_ang_b: Vec4,
    dt: f32,
    core_q_world_a: Quat,
    core_q_world_b: Quat,
) -> (Quat, Quat) {
    let half = dt * 0.5;
    let dq_a = Quat::from_xyzw(v_ang_a.x * half, v_ang_a.y * half, v_ang_a.z * half, 1.0);
    let dq_b = Quat::from_xyzw(v_ang_b.x * half, v_ang_b.y * half, v_ang_b.z * half, 1.0);
    let q_a = normalize_quat(
        Quat::from_xyzw(
            -core_q_world_a.x,
            -core_q_world_a.y,
            -core_q_world_a.z,
            core_q_world_a.w,
        ) * dq_a,
    );
    let q_b = normalize_quat(
        Quat::from_xyzw(
            -core_q_world_b.x,
            -core_q_world_b.y,
            -core_q_world_b.z,
            core_q_world_b.w,
        ) * dq_b,
    );
    (q_a, q_b)
}

/// Output of `estimateFutureTransformsAndVelocities`: future transforms for
/// A/B plus the integrated (projected) linear/angular velocities.
pub(crate) struct FuturePosVel {
    pub rot_a: Quat,
    pub rot_b: Quat,
    pub trans_a: Vec4,
    pub trans_b: Vec4,
    pub lin_vel_a: Vec4,
    pub lin_vel_b: Vec4,
    pub ang_vel_a: Vec4,
    pub ang_vel_b: Vec4,
}

impl FuturePosVel {
    /// `getProjectedVel(direction, armLocalANeg, armLocalB)`.
    pub(crate) fn projected_vel(&self, direction: Vec4, arm_a_neg: Vec4, arm_b: Vec4) -> f32 {
        let mut d_lin = lane_mul4(self.lin_vel_b - self.lin_vel_a, direction);
        d_lin += lane_mul4(arm_a_neg, self.ang_vel_a);
        d_lin += lane_mul4(arm_b, self.ang_vel_b);
        d_lin.x + d_lin.y + d_lin.z
    }
}

fn integrated_velocities(
    info: &SolverStepInfo,
    m_a: &VelocityAccumulator,
    m_b: &VelocityAccumulator,
) -> (Vec4, Vec4, Vec4, Vec4) {
    let v_factor = info.inv_integrate_velocity_factor - 1.0;
    (
        m_a.linear_vel + m_a.sum_linear_vel * v_factor,
        m_b.linear_vel + m_b.sum_linear_vel * v_factor,
        m_a.angular_vel + m_a.sum_angular_vel * v_factor,
        m_b.angular_vel + m_b.sum_angular_vel * v_factor,
    )
}

/// `estimateFutureTransformsAndVelocities`.
pub(crate) fn estimate_future_transforms_and_velocities(
    info: &SolverStepInfo,
    m_a: &VelocityAccumulator,
    core_q_world_a: Quat,
    m_b: &VelocityAccumulator,
    com_b_in_world: Vec4,
    core_q_world_b: Quat,
) -> FuturePosVel {
    let (lin_a, lin_b, ang_a, ang_b) = integrated_velocities(info, m_a, m_b);
    let dt = info.sub_step_delta_time;
    let trans_a = lin_a * dt;
    let trans_b = com_b_in_world + lin_b * dt;
    let (rot_a, rot_b) = integrate_rotation(ang_a, ang_b, dt, core_q_world_a, core_q_world_b);
    FuturePosVel {
        rot_a,
        rot_b,
        trans_a,
        trans_b,
        lin_vel_a: lin_a,
        lin_vel_b: lin_b,
        ang_vel_a: ang_a,
        ang_vel_b: ang_b,
    }
}

/// `estimateFutureTransforms` — same integration, only transforms.
pub(crate) fn estimate_future_transforms(
    info: &SolverStepInfo,
    m_a: &VelocityAccumulator,
    core_q_world_a: Quat,
    m_b: &VelocityAccumulator,
    com_b_in_world: Vec4,
    core_q_world_b: Quat,
) -> (Quat, Vec4, Quat, Vec4) {
    let f = estimate_future_transforms_and_velocities(
        info,
        m_a,
        core_q_world_a,
        m_b,
        com_b_in_world,
        core_q_world_b,
    );
    (f.rot_a, f.trans_a, f.rot_b, f.trans_b)
}

/// `estimateFutureOrientations` — scales the angular integration interval.
#[allow(dead_code)] // frozen P4 helper; its 3D angular rows land in P4c.
pub(crate) fn estimate_future_orientations(
    info: &SolverStepInfo,
    velocity_scaling: f32,
    m_a: &VelocityAccumulator,
    core_q_world_a: Quat,
    m_b: &VelocityAccumulator,
    core_q_world_b: Quat,
) -> (Quat, Quat, Vec4, Vec4) {
    let (_, _, ang_a, ang_b) = integrated_velocities(info, m_a, m_b);
    let dt = info.sub_step_delta_time;
    let dt = dt * velocity_scaling;
    let (rot_a, rot_b) = integrate_rotation(ang_a, ang_b, dt, core_q_world_a, core_q_world_b);
    (rot_a, rot_b, ang_a, ang_b)
}

// ---------------------------------------------------------------------------
// 3D linear solve (`computeInverseVirtualMass3D` / `solveLinear3D`)
// ---------------------------------------------------------------------------

/// `computeAngularInverseMass` — per-coordinate contributions are summed in
/// SDK order: `(x + y) + z`, with the B term folded into each coordinate.
fn compute_angular_inverse_mass(inv_ia: Vec4, inv_ib: Vec4, ua: &Mat3, ub: &Mat3) -> Mat3 {
    let a = [ua.x_axis, ua.y_axis, ua.z_axis];
    let b = [ub.x_axis, ub.y_axis, ub.z_axis];
    let mut m = [[0.0f32; 3]; 3];
    for (i, ai) in a.iter().enumerate() {
        let bi = b[i];
        for (j, aj) in a.iter().enumerate() {
            let bj = b[j];
            let t0 = (ai.x * aj.x) * inv_ia.x + (bi.x * bj.x) * inv_ib.x;
            let t1 = (ai.y * aj.y) * inv_ia.y + (bi.y * bj.y) * inv_ib.y;
            let t2 = (ai.z * aj.z) * inv_ia.z + (bi.z * bj.z) * inv_ib.z;
            m[i][j] = (t0 + t1) + t2;
        }
    }
    Mat3::from_cols(
        Vec3::new(m[0][0], m[1][0], m[2][0]),
        Vec3::new(m[0][1], m[1][1], m[2][1]),
        Vec3::new(m[0][2], m[1][2], m[2][2]),
    )
}

/// `hkMatrix3Util::_computeCrossMul(v, src)`: columns are `v × src.column(i)`.
fn cross_mul_matrix(v: Vec4, src: &Mat3) -> Mat3 {
    let v3 = Vec3::new(v.x, v.y, v.z);
    Mat3::from_cols(
        v3.cross(src.x_axis),
        v3.cross(src.y_axis),
        v3.cross(src.z_axis),
    )
}

/// Rotate every column of `m` into local space (`Matrix3::setMul(invRot, m)`).
fn rotate_matrix_inv_columns(q: Quat, m: &Mat3) -> Mat3 {
    let c0 = rotate_inv_vec(q, Vec4::new(m.x_axis.x, m.x_axis.y, m.x_axis.z, 0.0));
    let c1 = rotate_inv_vec(q, Vec4::new(m.y_axis.x, m.y_axis.y, m.y_axis.z, 0.0));
    let c2 = rotate_inv_vec(q, Vec4::new(m.z_axis.x, m.z_axis.y, m.z_axis.z, 0.0));
    Mat3::from_cols(
        Vec3::new(c0.x, c0.y, c0.z),
        Vec3::new(c1.x, c1.y, c1.z),
        Vec3::new(c2.x, c2.y, c2.z),
    )
}

/// `_setRotatedDir(matrix, v)` for the internal 3x3 matrices (their `w`
/// column lanes are zero, so the result's `w` is zero).
#[inline]
fn rotate_by_matrix(m: &Mat3, v: Vec4) -> Vec4 {
    let r = m.mul_vec_sdk(Vec3::new(v.x, v.y, v.z));
    Vec4::new(r.x, r.y, r.z, 0.0)
}

/// `solveLinear3D` from `hknpSolverFunction.hxx`. The arms are world-space
/// directions with the arm length in `.w`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_linear_3d(
    axes: &Mat3,
    f_a: f32,
    f_b: f32,
    arm_dir_a: Vec4,
    arm_dir_b: Vec4,
    bias: Vec4,
    max_linear_impulse: f32,
    max_angular_impulse: f32,
    rot_a: Quat,
    rot_b: Quat,
    m_a: &mut VelocityAccumulator,
    m_b: &mut VelocityAccumulator,
    temps: &mut [f32],
    impulse_multiplier: f32,
) {
    assert!(
        temps.len() >= 3,
        "solve_linear_3d needs 3 temp lanes, got {}",
        temps.len()
    );
    // `computeInverseVirtualMass3D`: the linear inverse mass is read before
    // the inverse inertias are scaled by the arm lengths.
    let inv_mass_ab = m_a.inverse_inertia_mass.w + m_b.inverse_inertia_mass.w;
    let inv_ia = m_a.inverse_inertia_mass * (f_a * arm_dir_a.w);
    let inv_ib = m_b.inverse_inertia_mass * (f_b * arm_dir_b.w);

    let tmp_a = cross_mul_matrix(arm_dir_a, axes);
    let tmp_b = cross_mul_matrix(arm_dir_b, axes);
    let ua = rotate_matrix_inv_columns(rot_a, &tmp_a);
    let ub = rotate_matrix_inv_columns(rot_b, &tmp_b);

    let mut k = compute_angular_inverse_mass(inv_ia, inv_ib, &ua, &ub);
    // `addDiagonal(Scalar)` adds the same value to all three diagonal entries.
    k.x_axis.x += inv_mass_ab;
    k.y_axis.y += inv_mass_ab;
    k.z_axis.z += inv_mass_ab;

    // K * lambda = bias; the SDK's inversion failure case yields a zero
    // matrix, hence a zero lambda.
    let (inv_k, _det) = k.inverse_sdk();
    let mut full_lambda = inv_k.mul_vec4_sdk(bias);
    full_lambda *= impulse_multiplier;

    // Clamp the magnitude before projecting on the axes.
    let lin_lambda = clamp_to_max_length(full_lambda, max_linear_impulse);
    let ang_lambda = clamp_to_max_length(full_lambda, max_angular_impulse);

    let lin_impulse = rotate_by_matrix(axes, lin_lambda);
    let local_a = rotate_by_matrix(&ua, ang_lambda) * f_a;
    let local_b = rotate_by_matrix(&ub, ang_lambda) * f_b;

    temps[0] += lin_lambda.x;
    temps[1] += lin_lambda.y;
    temps[2] += lin_lambda.z;

    apply_linear_impulse(lin_impulse, local_a, local_b, m_a, m_b);
}

/// `hknp1Lin2AngJacobian::computeDiag` — the linear direction must be unit
/// length; the `w` lane is overwritten by the lane-maxed summed inverse mass.
pub(crate) fn compute_diag(
    jac_lin: Vec4,
    jac_ang_a: Vec4,
    jac_ang_b: Vec4,
    m_a: &VelocityAccumulator,
    m_b: &VelocityAccumulator,
) -> f32 {
    debug_assert!(
        (jac_lin.dot3(jac_lin) - 1.0).abs() < 0.01,
        "the linear part must be unit length"
    );
    let ang0 = lane_mul3(lane_mul3(jac_ang_a, jac_ang_a), m_a.inverse_inertia_mass);
    let ang1 = lane_mul3(lane_mul3(jac_ang_b, jac_ang_b), m_b.inverse_inertia_mass);
    let sum = ang0 + ang1;
    // `setW(sm)`: overwrite (not add) the `w` lane with the lane-maxed inverse
    // mass; `horizontalAdd<4>` then pairs the lanes as `(x + y) + (z + w)`.
    let w = (m_a.inverse_inertia_mass + m_b.inverse_inertia_mass)
        .w
        .max(EPS_SQRD);
    (sum.x + sum.y) + (sum.z + w)
}

/// `hknp1Lin2AngJacobian::computeDiag` for a schema Jacobian.
#[allow(dead_code)] // kept for the P4c schema rows.
pub(crate) fn one_lin_two_ang_diag(
    jac: &OneLinTwoAngJacobian,
    m_a: &VelocityAccumulator,
    m_b: &VelocityAccumulator,
) -> f32 {
    compute_diag(
        to_vec4(jac.linear),
        to_vec4(jac.angular[0]),
        to_vec4(jac.angular[1]),
        m_a,
        m_b,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::phys_solver::constraint_atom::schema::{OneLinTwoAngJacobian, TwoAngJacobian};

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

    fn approx(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() < 1e-5,
            "expected {expected}, got {actual}"
        );
    }

    fn close_vec(a: Vec4, b: Vec4) {
        approx(a.x, b.x);
        approx(a.y, b.y);
        approx(a.z, b.z);
        approx(a.w, b.w);
    }

    #[test]
    fn linear_dv0_ignores_accumulated_sums() {
        let mut jac = OneLinTwoAngJacobian::ZERO;
        jac.linear = atom(1.0, 0.0, 0.0, 2.0);
        jac.angular[0] = atom(0.0, 1.0, 0.0, 0.0);
        jac.angular[1] = atom(0.0, 0.0, 1.0, 0.0);

        let mut a = acc(1.0, Vec4::ONE);
        a.linear_vel = Vec4::new(1.0, 2.0, 3.0, 0.0);
        a.sum_linear_vel = Vec4::new(100.0, 0.0, 0.0, 0.0);
        a.angular_vel = Vec4::new(0.5, 0.0, 0.0, 0.0);
        let mut b = acc(1.0, Vec4::ONE);
        b.linear_vel = Vec4::new(4.0, 5.0, 6.0, 0.0);
        b.sum_linear_vel = Vec4::new(0.0, 100.0, 0.0, 0.0);

        assert_eq!(get_linear_dv0(&jac, &a, &b), 5.0);
    }

    #[test]
    fn linear_dv0_user_tau_uses_sum_velocities() {
        let mut jac = OneLinTwoAngJacobian::ZERO;
        jac.linear = atom(1.0, 0.0, 0.0, 2.0);

        let mut a = acc(1.0, Vec4::ONE);
        a.linear_vel = Vec4::new(1.0, 2.0, 3.0, 0.0);
        a.sum_linear_vel = Vec4::new(2.0, 0.0, 0.0, 0.0);
        let mut b = acc(1.0, Vec4::ONE);
        b.linear_vel = Vec4::new(4.0, 5.0, 6.0, 0.0);

        let step = info();
        // vel = (linA - sumA - linB) . jac = -5; svel = sumLinDiff . jac = 2;
        // dv = rhs*tau - (svel*tau + vel*damping) = 4 - (4 - 15) = 15.
        assert_eq!(get_linear_dv0_user_tau(&jac, &a, &b, &step, 2.0, 3.0), 15.0);
    }

    #[test]
    fn angular_dv0_and_user_tau() {
        let mut jac = TwoAngJacobian::ZERO;
        jac.angular[0] = atom(1.0, 0.0, 0.0, 0.0);
        jac.angular[1] = atom(0.0, 1.0, 0.0, 4.0);

        let mut a = acc(1.0, Vec4::ONE);
        a.angular_vel = Vec4::new(1.0, 0.0, 0.0, 0.0);
        a.sum_angular_vel = Vec4::new(2.0, 0.0, 0.0, 0.0);
        let mut b = acc(1.0, Vec4::ONE);
        b.sum_angular_vel = Vec4::new(0.0, 3.0, 0.0, 0.0);

        assert_eq!(get_angular_dv0(&jac, &a, &b), 3.0);
        // raw velocity omits sums: (1,0,0).j0 + 0.j1 = 1 -> rhs 4 - 1 = 3.
        // svel = (2, 3, 0); vel = (-1, -3, 0); ru = (0, -6, 0); dv = 8 + 6.
        assert_eq!(
            get_angular_dv0_user_tau(&jac, &a, &b, &info(), 2.0, 4.0),
            14.0
        );
    }

    #[test]
    fn apply_impulse_linear_and_angular_lanes() {
        let mut jac = OneLinTwoAngJacobian::ZERO;
        jac.linear = atom(1.0, 0.0, 0.0, 0.0);
        jac.angular[0] = atom(1.0, 0.0, 0.0, 0.0);
        jac.angular[1] = atom(0.0, 1.0, 0.0, 0.0);

        let mut a = acc(2.0, Vec4::new(1.0, 2.0, 3.0, 0.0));
        let mut b = acc(3.0, Vec4::new(4.0, 5.0, 6.0, 0.0));
        let mut temp = 1.0;

        apply_impulse(10.0, &jac, &mut a, &mut b, &mut temp);

        // impA = (10, 20, 30, 20); impB = (40, 50, 60, 30).
        approx(a.linear_vel.x, 20.0);
        approx(a.linear_vel.y, 0.0);
        approx(a.angular_vel.x, 10.0);
        approx(a.angular_vel.y, 0.0);
        approx(b.linear_vel.x, -30.0);
        approx(b.angular_vel.x, 0.0);
        approx(b.angular_vel.y, 50.0);
        approx(temp, 11.0);
    }

    #[test]
    fn apply_angular_impulse_leaves_linear_velocity_alone() {
        let mut jac = TwoAngJacobian::ZERO;
        jac.angular[0] = atom(0.0, 0.0, 1.0, 0.0);
        jac.angular[1] = atom(1.0, 0.0, 0.0, 0.0);

        let mut a = acc(2.0, Vec4::new(2.0, 2.0, 2.0, 0.0));
        let mut b = acc(3.0, Vec4::new(3.0, 3.0, 3.0, 0.0));
        let mut temp = 0.0;

        apply_angular_impulse(2.0, &jac, &mut a, &mut b, &mut temp);

        approx(a.angular_vel.z, 4.0); // 2 * invIA.z(2)
        approx(b.angular_vel.x, 6.0); // 2 * invIB.x(3)
        assert_eq!(a.linear_vel, Vec4::ZERO);
        approx(temp, 2.0);
    }

    #[test]
    fn apply_linear_impulse_subtracts_b_angular_delta() {
        let mut a = acc(0.5, Vec4::new(2.0, 3.0, 4.0, 0.0));
        let mut b = acc(0.25, Vec4::new(5.0, 6.0, 7.0, 0.0));

        apply_linear_impulse(
            Vec4::new(1.0, 2.0, 3.0, 0.0),
            Vec4::new(1.0, 0.0, 0.0, 0.0),
            Vec4::new(0.0, 1.0, 0.0, 0.0),
            &mut a,
            &mut b,
        );

        close_vec(a.angular_vel, Vec4::new(2.0, 0.0, 0.0, 0.0));
        close_vec(b.angular_vel, Vec4::new(0.0, -6.0, 0.0, 0.0));
        close_vec(a.linear_vel, Vec4::new(0.5, 1.0, 1.5, 0.0));
        close_vec(b.linear_vel, Vec4::new(-0.25, -0.5, -0.75, 0.0));
    }

    #[test]
    fn apply_local_angular_impulse_adds_b_delta() {
        let mut a = acc(0.5, Vec4::new(2.0, 3.0, 4.0, 0.0));
        let mut b = acc(0.25, Vec4::new(5.0, 6.0, 7.0, 0.0));

        apply_local_angular_impulse(
            Vec4::new(1.0, 0.0, 0.0, 0.0),
            Vec4::new(0.0, 1.0, 0.0, 0.0),
            &mut a,
            &mut b,
        );

        close_vec(a.angular_vel, Vec4::new(2.0, 0.0, 0.0, 0.0));
        close_vec(b.angular_vel, Vec4::new(0.0, 6.0, 0.0, 0.0));
    }

    #[test]
    fn clamp_to_max_length_scales_all_four_lanes() {
        close_vec(
            clamp_to_max_length(Vec4::new(3.0, 0.0, 0.0, 7.0), 1.0),
            Vec4::new(1.0, 0.0, 0.0, 7.0 / 3.0),
        );
        // Zero max zeroes a non-zero vector; a negative max flips it.
        assert_eq!(
            clamp_to_max_length(Vec4::new(1.0, 0.0, 0.0, 5.0), 0.0),
            Vec4::ZERO
        );
        close_vec(
            clamp_to_max_length(Vec4::new(3.0, 0.0, 0.0, 6.0), -1.0),
            Vec4::new(-1.0, 0.0, 0.0, -2.0),
        );
        // NaN max leaves the vector untouched (the comparison is false).
        let nan = Vec4::new(3.0, 0.0, 0.0, 7.0);
        assert_eq!(clamp_to_max_length(nan, f32::NAN), nan);
    }

    #[test]
    fn clamp_scalar_bounds_maps_nan_to_hi() {
        assert_eq!(clamp_scalar_bounds(-5.0, -1.0, 2.0), -1.0);
        assert_eq!(clamp_scalar_bounds(3.0, -1.0, 2.0), 2.0);
        assert_eq!(clamp_scalar_bounds(0.5, -1.0, 2.0), 0.5);
        assert_eq!(clamp_scalar_bounds(f32::NAN, -1.0, 2.0), 2.0);
    }

    #[test]
    fn estimate_future_transforms_at_rest() {
        let step = info();
        let a = acc(1.0, Vec4::ONE);
        let b = acc(1.0, Vec4::ONE);
        let com_b = Vec4::new(1.0, 2.0, 3.0, 0.0);

        let (rot_a, trans_a, rot_b, trans_b) =
            estimate_future_transforms(&step, &a, Quat::IDENTITY, &b, com_b, Quat::IDENTITY);

        close_vec(trans_a, Vec4::ZERO);
        close_vec(trans_b, com_b);
        close_vec(
            Vec4::new(rot_a.x, rot_a.y, rot_a.z, rot_a.w),
            Vec4::new(0.0, 0.0, 0.0, 1.0),
        );
        close_vec(
            Vec4::new(rot_b.x, rot_b.y, rot_b.z, rot_b.w),
            Vec4::new(0.0, 0.0, 0.0, 1.0),
        );
    }

    #[test]
    fn integrate_rotation_uses_half_angle() {
        let step = SolverStepInfo {
            sub_step_delta_time: 1.0,
            ..info()
        };
        let mut a = acc(1.0, Vec4::ONE);
        a.angular_vel = Vec4::new(0.0, 0.0, core::f32::consts::FRAC_PI_2, 0.0);
        let b = acc(1.0, Vec4::ONE);

        let (rot_a, _, _, _) =
            estimate_future_transforms(&step, &a, Quat::IDENTITY, &b, Vec4::ZERO, Quat::IDENTITY);

        let expected = Quat::from_xyzw(0.0, 0.0, core::f32::consts::FRAC_PI_4, 1.0).normalize();
        close_vec(
            Vec4::new(rot_a.x, rot_a.y, rot_a.z, rot_a.w),
            Vec4::new(expected.x, expected.y, expected.z, expected.w),
        );
    }

    #[test]
    fn integrated_velocities_apply_inv_factor() {
        let step = SolverStepInfo {
            inv_integrate_velocity_factor: 2.0,
            sub_step_delta_time: 0.1,
            ..info()
        };
        let mut a = acc(1.0, Vec4::ONE);
        a.linear_vel = Vec4::new(1.0, 0.0, 0.0, 0.0);
        a.sum_linear_vel = Vec4::new(2.0, 0.0, 0.0, 0.0);
        a.angular_vel = Vec4::new(0.5, 0.0, 0.0, 0.0);
        a.sum_angular_vel = Vec4::new(0.5, 0.0, 0.0, 0.0);
        let b = acc(1.0, Vec4::ONE);

        let f = estimate_future_transforms_and_velocities(
            &step,
            &a,
            Quat::IDENTITY,
            &b,
            Vec4::ZERO,
            Quat::IDENTITY,
        );

        approx(f.lin_vel_a.x, 3.0);
        approx(f.ang_vel_a.x, 1.0);
        approx(f.trans_a.x, 0.3);
        approx(
            f.projected_vel(Vec4::new(1.0, 0.0, 0.0, 0.0), Vec4::ZERO, Vec4::ZERO),
            -3.0,
        );
    }

    #[test]
    fn estimate_future_orientations_scales_dt() {
        let step = SolverStepInfo {
            sub_step_delta_time: 0.5,
            ..info()
        };
        let mut a = acc(1.0, Vec4::ONE);
        a.angular_vel = Vec4::new(0.0, 0.0, 1.0, 0.0);
        let b = acc(1.0, Vec4::ONE);

        let (rot_a, _, ang_a, _) =
            estimate_future_orientations(&step, 2.0, &a, Quat::IDENTITY, &b, Quat::IDENTITY);

        approx(ang_a.z, 1.0);
        let expected = Quat::from_xyzw(0.0, 0.0, 0.5, 1.0).normalize();
        close_vec(
            Vec4::new(rot_a.x, rot_a.y, rot_a.z, rot_a.w),
            Vec4::new(expected.x, expected.y, expected.z, expected.w),
        );
    }

    #[test]
    fn solve_linear_3d_point_masses() {
        let step_axes = Mat3::IDENTITY;
        let mut a = acc(1.0, Vec4::ZERO);
        let mut b = acc(1.0, Vec4::ZERO);
        let mut temps = [0.0f32; 3];

        solve_linear_3d(
            &step_axes,
            1.0,
            1.0,
            Vec4::new(0.0, 1.0, 0.0, 0.0),
            Vec4::new(0.0, 0.0, 0.0, 0.0),
            Vec4::new(2.0, 0.0, 0.0, 0.0),
            1000.0,
            1000.0,
            Quat::IDENTITY,
            Quat::IDENTITY,
            &mut a,
            &mut b,
            &mut temps,
            1.0,
        );

        // K = diag(1 + 1); lambda = (1, 0, 0).
        assert_eq!(temps, [1.0, 0.0, 0.0]);
        close_vec(a.linear_vel, Vec4::new(1.0, 0.0, 0.0, 0.0));
        close_vec(b.linear_vel, Vec4::new(-1.0, 0.0, 0.0, 0.0));
        assert_eq!(a.angular_vel, Vec4::ZERO);
    }

    #[test]
    fn solve_linear_3d_clamps_and_scales_the_impulse() {
        let mut a = acc(1.0, Vec4::ZERO);
        let mut b = acc(1.0, Vec4::ZERO);
        let mut temps = [0.0f32; 3];

        solve_linear_3d(
            &Mat3::IDENTITY,
            1.0,
            1.0,
            Vec4::new(0.0, 1.0, 0.0, 0.0),
            Vec4::new(0.0, 0.0, 0.0, 0.0),
            Vec4::new(2.0, 0.0, 0.0, 0.0),
            0.5,
            1000.0,
            Quat::IDENTITY,
            Quat::IDENTITY,
            &mut a,
            &mut b,
            &mut temps,
            2.0,
        );

        // lambda = (1, 0, 0) * 2, then clamped to length 0.5.
        assert_eq!(temps, [0.5, 0.0, 0.0]);
        close_vec(a.linear_vel, Vec4::new(0.5, 0.0, 0.0, 0.0));
        close_vec(b.linear_vel, Vec4::new(-0.5, 0.0, 0.0, 0.0));
    }

    #[test]
    fn solve_linear_3d_arm_couples_into_angular_impulse() {
        let mut a = acc(0.5, Vec4::new(2.0, 3.0, 4.0, 0.0));
        let mut b = acc(0.5, Vec4::new(2.0, 3.0, 4.0, 0.0));
        let mut temps = [0.0f32; 3];

        solve_linear_3d(
            &Mat3::IDENTITY,
            1.0,
            1.0,
            Vec4::new(0.0, 1.0, 0.0, 1.0),
            Vec4::new(0.0, 0.0, 0.0, 0.0),
            Vec4::new(30.0, -30.0, 0.0, 0.0),
            1000.0,
            1000.0,
            Quat::IDENTITY,
            Quat::IDENTITY,
            &mut a,
            &mut b,
            &mut temps,
            1.0,
        );

        // K = diag(5, 1, 3): 4 from the arm's angular term plus invMassAB = 1.
        approx(temps[0], 6.0);
        approx(temps[1], -30.0);
        approx(temps[2], 0.0);
        close_vec(a.linear_vel, Vec4::new(3.0, -15.0, 0.0, 0.0));
        close_vec(a.angular_vel, Vec4::new(0.0, 0.0, -24.0, 0.0));
        close_vec(b.linear_vel, Vec4::new(-3.0, 15.0, 0.0, 0.0));
        assert_eq!(b.angular_vel, Vec4::ZERO);
    }

    #[test]
    fn compute_diag_overwrites_the_w_lane() {
        let mut jac = OneLinTwoAngJacobian::ZERO;
        jac.linear = atom(1.0, 0.0, 0.0, 0.0);
        jac.angular[0] = atom(1.0, 2.0, 0.0, 9.0);
        jac.angular[1] = atom(3.0, 0.0, 1.0, 9.0);

        let a = acc(2.0, Vec4::new(1.0, 1.0, 1.0, 0.0));
        let b = acc(3.0, Vec4::new(2.0, 2.0, 2.0, 0.0));

        // ang0 = (1, 4, 0), ang1 = (18, 0, 2); sum = (19, 4, 2);
        // w = max(2 + 3, EPS_SQRD) = 5, summed as hadd4: (19+4)+(2+5).
        let expected = (19.0 + 4.0) + (2.0 + 5.0);
        assert_eq!(one_lin_two_ang_diag(&jac, &a, &b), expected);
        // The same-jacobian `.w` inputs (9.0) must not leak into the result.
        assert_eq!(one_lin_two_ang_diag(&jac, &a, &b), 30.0);
    }

    #[test]
    fn rotate_vec_fills_all_four_lanes() {
        // q = (3, 0, 0, 2)/√13, v = (-1, 0, 0, 1): the rotation is about x, so
        // xyz is unchanged; w = 2*(1*(4/13 - 1/2) + (2/√13)*(-3/√13)) = -17/13.
        let q = Quat::from_xyzw(3.0, 0.0, 0.0, 2.0) / 13.0f32.sqrt();
        let v = Vec4::new(-1.0, 0.0, 0.0, 1.0);
        close_vec(rotate_vec(q, v), Vec4::new(-1.0, 0.0, 0.0, -17.0 / 13.0));
        // Conjugating flips the `q·v` term: w = 2*(-5/26 + 6/13) = 7/13.
        close_vec(rotate_inv_vec(q, v), Vec4::new(-1.0, 0.0, 0.0, 7.0 / 13.0));
    }

    #[test]
    fn rotate_inv_vec_negates_the_rotation() {
        // q = (0, 0, 3, 2)/√13 (rotation about z) maps (1, 0, 0) to
        // (cosθ, sinθ) = (-5/13, 12/13); the inverse flips sinθ.
        let q = Quat::from_xyzw(0.0, 0.0, 3.0, 2.0) / 13.0f32.sqrt();
        let v = Vec4::new(1.0, 0.0, 0.0, 1.0);
        close_vec(
            rotate_vec(q, v),
            Vec4::new(-5.0 / 13.0, 12.0 / 13.0, 0.0, -5.0 / 13.0),
        );
        close_vec(
            rotate_inv_vec(q, v),
            Vec4::new(-5.0 / 13.0, -12.0 / 13.0, 0.0, -5.0 / 13.0),
        );
    }

    #[test]
    fn solve_linear_3d_inverts_a_non_diagonal_k() {
        // Arm A along (s, s, 0) with s = 1/√2 gives
        // ua = [(0, 0, -s), (0, 0, s), (s, -s, 0)], so the angular block is
        // M = [[1/2, -1/2, 0], [-1/2, 1/2, 0], [0, 0, 1]]. With invMassAB = 1,
        // K = [[3/2, -1/2, 0], [-1/2, 3/2, 0], [0, 0, 2]] and
        // K⁻¹ (2, 0, 0) = (3/2, 1/2, 0).
        let s = 1.0 / 2.0f32.sqrt();
        let mut a = acc(0.5, Vec4::new(1.0, 1.0, 1.0, 0.0));
        let mut b = acc(0.5, Vec4::new(1.0, 1.0, 1.0, 0.0));
        let mut temps = [0.0f32; 3];

        solve_linear_3d(
            &Mat3::IDENTITY,
            1.0,
            1.0,
            Vec4::new(s, s, 0.0, 1.0),
            Vec4::new(0.0, 0.0, 0.0, 0.0),
            Vec4::new(2.0, 0.0, 0.0, 0.0),
            1000.0,
            1000.0,
            Quat::IDENTITY,
            Quat::IDENTITY,
            &mut a,
            &mut b,
            &mut temps,
            1.0,
        );

        approx(temps[0], 1.5);
        approx(temps[1], 0.5);
        approx(temps[2], 0.0);
        // UA * lambda = (0, 0, -s); the identity inertia passes it through.
        close_vec(a.angular_vel, Vec4::new(0.0, 0.0, -s, 0.0));
        close_vec(a.linear_vel, Vec4::new(0.75, 0.25, 0.0, 0.0));
        close_vec(b.linear_vel, Vec4::new(-0.75, -0.25, 0.0, 0.0));
        assert_eq!(b.angular_vel, Vec4::ZERO);
    }
}
