//! `hknpMotion` — rigid motion state.

use crate::base_math::{
    Mat3, Mat3Ext, Quat, QuatExt, Transform, Vec4, Vec4Ext,
    quat::{quat_mul, quat_normalize},
};
use crate::phys_body::motion_properties::MotionProperties;
use crate::phys_shape::MassProperties;
use crate::phys_types::{MotionPropertiesId, MotionType};
use glam::Vec3;

/// SDK `1 - 2*eps` clip margin making speed-limit clipping idempotent
/// (`HNP-4050` in `hknpMotion::setLinearVelocity`).
const CLIP_MARGIN: f32 = 1.0 - 2.0 * f32::EPSILON;

/// Clip a velocity to `max_speed`, mirroring `hknpMotion::setLinearVelocity` /
/// `setAngularVelocityLocal`.
///
/// Returns `None` for NaN input (the SDK's ordered speed-square compare fails)
/// or a non-finite reciprocal. The precise `sqrt` + reciprocal replaces the
/// SDK's `sqrtInverse<HK_ACC_FULL, HK_SQRT_IGNORE>`.
pub fn clip_velocity_to_speed_limit(velocity: Vec4, max_speed: f32) -> Option<Vec4> {
    let speed_sq = velocity.x * velocity.x + velocity.y * velocity.y + velocity.z * velocity.z;
    let max_sq = max_speed * max_speed;
    // Ordered comparison: false for NaNs, as in the SDK.
    if speed_sq <= max_sq {
        return Some(velocity);
    }
    if !speed_sq.is_finite() || speed_sq == 0.0 {
        return None;
    }
    let inverse_speed = 1.0 / speed_sq.sqrt();
    if !inverse_speed.is_finite() {
        return None;
    }
    let factor = max_speed * inverse_speed * CLIP_MARGIN;
    if !factor.is_finite() {
        return None;
    }
    Some(velocity * factor)
}

/// Whether the off-diagonal terms are small enough to use the legacy fast path.
#[inline]
pub fn inverse_inertia_is_diagonal(matrix: Mat3, epsilon: f32) -> bool {
    matrix.element_sdk(0, 1).abs() <= epsilon
        && matrix.element_sdk(0, 2).abs() <= epsilon
        && matrix.element_sdk(1, 0).abs() <= epsilon
        && matrix.element_sdk(1, 2).abs() <= epsilon
        && matrix.element_sdk(2, 0).abs() <= epsilon
        && matrix.element_sdk(2, 1).abs() <= epsilon
}

/// Compute the world-space inverse inertia matrix from shape mass properties.
///
/// Singular (zero-volume/static) inertia produces a zero matrix, matching the
/// SDK's `HK_INVERSION_FAILURE_SET_ZERO` policy.
///
/// The `Transform` argument stays on the legacy type while the `Transform`
/// signature chain awaits its own migration step (plan §Phase 3 boundary ①).
pub fn world_inverse_inertia_from_mass_properties(
    properties: &MassProperties,
    transform: &Transform,
) -> Mat3 {
    if properties.mass <= 0.0 {
        return Mat3::ZERO;
    }
    let (inverse_local, _) = properties.inertia_tensor.inverse_sdk();
    let rotation = transform.rotation;
    rotation
        .mul_mat_sdk(inverse_local)
        .mul_mat_sdk(rotation.transpose())
}

/// Motion state of a body (`hknpMotion`).
///
/// The SDK stores the orientation plus a double-precision center of mass and
/// packed half-precision inverse inertia. This phase stores the center of mass
/// as an f32 [`Vec4`], the mass as `0 == infinite`, and inverse inertia as a
/// diagonal [`Vec4`] in motion space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Motion {
    /// Motion type (`STATIC`, `KEYFRAMED`, `DYNAMIC`).
    pub motion_type: MotionType,
    /// Center of mass in world space (`m_centerOfMass`).
    pub position: Vec4,
    /// Orientation from world to inertia space (`m_orientation`).
    pub orientation: Quat,
    /// Current linear velocity in world space.
    pub linear_velocity: Vec4,
    /// Current angular velocity in world space.
    ///
    /// Note: the SDK stores angular velocity in motion/local space; this port
    /// exposes world-space values directly (see the crate docs).
    pub angular_velocity: Vec4,
    /// Mass; `0` means infinite mass (`m_inverseInertia[3] == 0` in the SDK).
    pub mass: f32,
    /// Diagonal inverse inertia in motion space (`m_inverseInertia[0..3]`).
    ///
    /// Kept as the compatibility view of [`Motion::inverse_inertia_world`].
    pub inverse_inertia: Vec4,
    /// Full world-space inverse inertia matrix used by the matrix solver path.
    pub inverse_inertia_world: Mat3,
    /// Velocity used for the previous integration step
    /// (`hknpMotion::getPreviousStepVelocity` subset). Captured at
    /// [`Motion::integrate`] time; consumed by the restitution TOI fallback.
    pub previous_linear_velocity: Vec4,
    /// Angular velocity of the previous integration step (world space).
    pub previous_angular_velocity: Vec4,
    /// `m_linearVelocityAndSpeedLimit.w` (`f32::MAX` = SDK `HK_REAL_HIGH`).
    pub max_linear_speed: f32,
    /// `m_angularVelocityLocalAndSpeedLimit.w` (`f32::MAX` = unlimited).
    pub max_angular_speed: f32,
    /// `m_motionPropertiesId` used by the speed-limit sync path.
    pub motion_properties_id: MotionPropertiesId,
}

impl Motion {
    /// The shared static motion (`hknpMotionId::PRESET_STATIC`).
    pub fn static_motion() -> Self {
        Self {
            motion_type: MotionType::Static,
            position: Vec4::ZERO,
            orientation: Quat::IDENTITY,
            linear_velocity: Vec4::ZERO,
            angular_velocity: Vec4::ZERO,
            mass: 0.0,
            inverse_inertia: Vec4::ZERO,
            inverse_inertia_world: Mat3::ZERO,
            previous_linear_velocity: Vec4::ZERO,
            previous_angular_velocity: Vec4::ZERO,
            max_linear_speed: f32::MAX,
            max_angular_speed: f32::MAX,
            motion_properties_id: MotionPropertiesId::PRESET_STATIC,
        }
    }

    /// Construct a motion with the given type and state.
    pub fn new(
        motion_type: MotionType,
        position: Vec4,
        orientation: Quat,
        linear_velocity: Vec4,
        angular_velocity: Vec4,
        mass: f32,
    ) -> Self {
        Self {
            motion_type,
            position,
            orientation,
            linear_velocity,
            angular_velocity,
            mass,
            inverse_inertia: Vec4::ZERO,
            inverse_inertia_world: Mat3::ZERO,
            previous_linear_velocity: Vec4::ZERO,
            previous_angular_velocity: Vec4::ZERO,
            max_linear_speed: f32::MAX,
            max_angular_speed: f32::MAX,
            motion_properties_id: MotionPropertiesId::PRESET_DYNAMIC,
        }
    }

    /// The motion transform (`orientation`, `position`).
    pub fn transform(&self) -> Transform {
        Transform::from_quat(self.orientation, self.position)
    }

    /// Update position/orientation from a transform.
    pub fn set_transform(&mut self, transform: Transform) {
        self.position = transform.translation;
        self.orientation = Quat::from_matrix_sdk(transform.rotation);
    }

    /// Inverse mass (`0` for infinite mass).
    pub fn inverse_mass(&self) -> f32 {
        if self.mass > 0.0 {
            1.0 / self.mass
        } else {
            0.0
        }
    }

    /// Set the diagonal inverse inertia view and keep the matrix in sync.
    pub fn set_inverse_inertia_diagonal(&mut self, value: Vec4) {
        self.inverse_inertia = value;
        self.inverse_inertia_world = Mat3::from_diagonal(Vec3::new(value.x, value.y, value.z));
    }

    /// Set the full world-space inverse inertia matrix and refresh the diagonal view.
    pub fn set_inverse_inertia_world(&mut self, matrix: Mat3) {
        self.inverse_inertia_world = matrix;
        self.inverse_inertia = Vec4::from_xyz(
            matrix.element_sdk(0, 0),
            matrix.element_sdk(1, 1),
            matrix.element_sdk(2, 2),
        );
    }

    /// Set linear velocity, optionally applying the SDK speed-limit clip.
    ///
    /// With limits disabled this is the historical unchecked assignment, so
    /// existing worlds stay bit-identical. With limits enabled, NaN components
    /// reject the write (as the SDK's `hkResult` failure does) and magnitudes
    /// above the cap are clipped with the `1 - 2*eps` idempotency margin.
    pub fn set_linear_velocity_limited(&mut self, velocity: Vec4, limits_enabled: bool) -> bool {
        if !limits_enabled {
            self.linear_velocity = velocity;
            return true;
        }
        if !velocity.x.is_finite() || !velocity.y.is_finite() || !velocity.z.is_finite() {
            return false;
        }
        match clip_velocity_to_speed_limit(velocity, self.max_linear_speed) {
            Some(clipped) => {
                self.linear_velocity = clipped;
                true
            }
            None => false,
        }
    }

    /// Set angular velocity with the same opt-in clipping semantics.
    ///
    /// The SDK stores angular velocity in motion space while this port stores
    /// it in world space; the magnitude limit is rotation-invariant, so the
    /// clip is equivalent.
    pub fn set_angular_velocity_limited(&mut self, velocity: Vec4, limits_enabled: bool) -> bool {
        if !limits_enabled {
            self.angular_velocity = velocity;
            return true;
        }
        if !velocity.x.is_finite() || !velocity.y.is_finite() || !velocity.z.is_finite() {
            return false;
        }
        match clip_velocity_to_speed_limit(velocity, self.max_angular_speed) {
            Some(clipped) => {
                self.angular_velocity = clipped;
                true
            }
            None => false,
        }
    }

    /// Record and optionally apply a motion-property template.
    ///
    /// This mirrors `hknpMotion::setMotionProperties`: the ID is always stored,
    /// but when a limit changes the current velocity is re-submitted through
    /// the clipping setter. With `limits_enabled == false` only the ID changes,
    /// keeping default worlds untouched.
    pub fn apply_motion_properties(
        &mut self,
        id: MotionPropertiesId,
        properties: MotionProperties,
        limits_enabled: bool,
    ) {
        self.motion_properties_id = id;
        if !limits_enabled {
            return;
        }
        if self.max_linear_speed != properties.max_linear_speed {
            self.max_linear_speed = properties.max_linear_speed;
            let velocity = self.linear_velocity;
            self.set_linear_velocity_limited(velocity, true);
        }
        if self.max_angular_speed != properties.max_angular_speed {
            self.max_angular_speed = properties.max_angular_speed;
            let velocity = self.angular_velocity;
            self.set_angular_velocity_limited(velocity, true);
        }
    }

    /// Whether this motion is static.
    pub fn is_static(&self) -> bool {
        self.motion_type.is_static()
    }

    /// Whether this motion is dynamic.
    pub fn is_dynamic(&self) -> bool {
        self.motion_type.is_dynamic()
    }

    /// Integrate the motion for `delta_time` (semi-implicit Euler, no forces).
    ///
    /// Dynamic motions advance `position += linear_velocity * dt` and apply the
    /// world angular velocity as `q' = normalize(Δq * q)`. Static and keyframed
    /// motions are left untouched; collision/contact impulses are Phase 7/8 work,
    /// so this is only the kinematic half of the integrator.
    pub fn integrate(&mut self, delta_time: f32) {
        debug_assert!(delta_time >= 0.0 && delta_time.is_finite());
        if !self.is_dynamic() || delta_time == 0.0 {
            return;
        }

        // `setPreviousStepVelocity`: the velocity used for this integration,
        // consumed by the next step's restitution TOI fallback.
        self.previous_linear_velocity = self.linear_velocity;
        self.previous_angular_velocity = self.angular_velocity;

        self.position += self.linear_velocity * delta_time;

        let angular_speed = self.angular_velocity.length_squared3().sqrt();
        if angular_speed > 0.0 {
            let axis = self.angular_velocity / angular_speed;
            let delta_rotation = Quat::from_axis_angle(
                Vec3::new(axis.x, axis.y, axis.z),
                angular_speed * delta_time,
            );
            self.orientation = quat_normalize(quat_mul(delta_rotation, self.orientation));
        }
    }

    /// Apply a world-space linear impulse.
    pub fn apply_linear_impulse(&mut self, impulse: Vec4) {
        self.linear_velocity += impulse * self.inverse_mass();
    }

    /// Apply a world-space angular impulse.
    ///
    /// Diagonal matrices keep the original component-wise operation order; full
    /// tensors use a single matrix-vector product.
    pub fn apply_angular_impulse(&mut self, impulse: Vec4) {
        if inverse_inertia_is_diagonal(self.inverse_inertia_world, 1e-8) {
            self.angular_velocity += Vec4::from_xyz(
                impulse.x * self.inverse_inertia.x,
                impulse.y * self.inverse_inertia.y,
                impulse.z * self.inverse_inertia.z,
            );
        } else {
            let delta = self
                .inverse_inertia_world
                .mul_vec_sdk(Vec3::new(impulse.x, impulse.y, impulse.z));
            self.angular_velocity += Vec4::from_xyz(delta.x, delta.y, delta.z);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::phys_types::MotionType;
    use core::f32::consts::FRAC_PI_2;

    #[test]
    fn static_motion_is_at_rest() {
        let motion = Motion::static_motion();
        assert!(motion.is_static());
        assert_eq!(motion.position, Vec4::ZERO);
        assert_eq!(motion.orientation, Quat::IDENTITY);
        assert_eq!(motion.inverse_mass(), 0.0);
    }

    #[test]
    fn dynamic_motion_integrates_translation() {
        let mut motion = Motion::new(
            MotionType::Dynamic,
            Vec4::ZERO,
            Quat::IDENTITY,
            Vec4::from_xyz(2.0, 0.0, 0.0),
            Vec4::ZERO,
            1.0,
        );
        motion.integrate(0.5);
        assert!(
            motion
                .position
                .all_equal3(Vec4::from_xyz(1.0, 0.0, 0.0), 1e-6)
        );
        motion.integrate(0.0);
        assert!(
            motion
                .position
                .all_equal3(Vec4::from_xyz(1.0, 0.0, 0.0), 1e-6)
        );
    }

    #[test]
    fn dynamic_motion_integrates_rotation() {
        let mut motion = Motion::new(
            MotionType::Dynamic,
            Vec4::ZERO,
            Quat::IDENTITY,
            Vec4::ZERO,
            Vec4::from_xyz(0.0, 0.0, FRAC_PI_2),
            1.0,
        );
        motion.integrate(1.0);
        let transform = motion.transform();
        // 90° about Z maps +X to +Y.
        let mapped = transform.transform_point(crate::base_math::Vec4::X);
        assert!(
            mapped.all_equal3(crate::base_math::Vec4::Y, 1e-5),
            "mapped {mapped:?}"
        );
        let length_squared = motion.orientation.x * motion.orientation.x
            + motion.orientation.y * motion.orientation.y
            + motion.orientation.z * motion.orientation.z
            + motion.orientation.w * motion.orientation.w;
        assert!((length_squared.sqrt() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn static_and_keyframed_do_not_integrate() {
        let mut motion = Motion::new(
            MotionType::Static,
            Vec4::ZERO,
            Quat::IDENTITY,
            Vec4::from_xyz(1.0, 0.0, 0.0),
            Vec4::ZERO,
            1.0,
        );
        motion.integrate(1.0);
        assert_eq!(motion.position, Vec4::ZERO);

        let mut motion = Motion::new(
            MotionType::Keyframed,
            Vec4::ZERO,
            Quat::IDENTITY,
            Vec4::from_xyz(1.0, 0.0, 0.0),
            Vec4::ZERO,
            1.0,
        );
        motion.integrate(1.0);
        assert_eq!(motion.position, Vec4::ZERO);
    }

    #[test]
    fn impulses_use_mass_and_diagonal_inertia() {
        let mut motion = Motion::new(
            MotionType::Dynamic,
            Vec4::ZERO,
            Quat::IDENTITY,
            Vec4::ZERO,
            Vec4::ZERO,
            2.0,
        );
        motion.inverse_inertia = Vec4::from_xyz(1.0, 2.0, 3.0);
        motion.apply_linear_impulse(Vec4::from_xyz(2.0, 0.0, 0.0));
        assert_eq!(motion.linear_velocity, Vec4::from_xyz(1.0, 0.0, 0.0));
        motion.apply_angular_impulse(Vec4::from_xyz(1.0, 1.0, 1.0));
        assert_eq!(motion.angular_velocity, Vec4::from_xyz(1.0, 2.0, 3.0));

        // Infinite mass ignores linear impulses.
        let mut infinite = Motion::new(
            MotionType::Dynamic,
            Vec4::ZERO,
            Quat::IDENTITY,
            Vec4::ZERO,
            Vec4::ZERO,
            0.0,
        );
        infinite.apply_linear_impulse(Vec4::from_xyz(1.0, 0.0, 0.0));
        assert_eq!(infinite.linear_velocity, Vec4::ZERO);
    }

    #[test]
    fn speed_limit_clips_axis_and_diagonal_velocities() {
        let max = 4.0f32;
        let axis = clip_velocity_to_speed_limit(Vec4::from_xyz(8.0, 0.0, 0.0), max).unwrap();
        assert!((axis.length3() - max).abs() <= 3.0 * f32::EPSILON * max);
        let diagonal = clip_velocity_to_speed_limit(Vec4::from_xyz(max, max, max), max).unwrap();
        assert!((diagonal.length3() - max).abs() <= 3.0 * f32::EPSILON * max);
    }

    #[test]
    fn speed_limit_clip_is_idempotent() {
        let velocity = Vec4::from_xyz(3.0, -7.0, 2.0);
        let clipped = clip_velocity_to_speed_limit(velocity, 1.0).unwrap();
        let again = clip_velocity_to_speed_limit(clipped, 1.0).unwrap();
        assert_eq!(clipped, again, "HNP-4050: second clip must be a no-op");
    }

    #[test]
    fn speed_limit_rejects_nan_and_leaves_velocity_unchanged() {
        let mut motion = Motion::new(
            MotionType::Dynamic,
            Vec4::ZERO,
            Quat::IDENTITY,
            Vec4::from_xyz(1.0, 0.0, 0.0),
            Vec4::ZERO,
            1.0,
        );
        motion.max_linear_speed = 2.0;
        let nan = Vec4::from_xyz(f32::NAN, 0.0, 0.0);
        assert!(!motion.set_linear_velocity_limited(nan, true));
        assert_eq!(motion.linear_velocity, Vec4::from_xyz(1.0, 0.0, 0.0));
        // Disabled path keeps the historical unchecked assignment.
        assert!(motion.set_linear_velocity_limited(nan, false));
        assert!(motion.linear_velocity.x.is_nan());
    }

    #[test]
    fn applying_properties_reclips_current_velocity() {
        let mut motion = Motion::new(
            MotionType::Dynamic,
            Vec4::ZERO,
            Quat::IDENTITY,
            Vec4::from_xyz(4.0, 0.0, 0.0),
            Vec4::from_xyz(0.0, 4.0, 0.0),
            1.0,
        );
        motion.apply_motion_properties(
            MotionPropertiesId::PRESET_DYNAMIC,
            MotionProperties::new(2.0, 2.0).unwrap(),
            true,
        );
        assert!(motion.linear_velocity.length3() <= 2.0);
        assert!(motion.angular_velocity.length3() <= 2.0);
        assert_eq!(
            motion.motion_properties_id,
            MotionPropertiesId::PRESET_DYNAMIC
        );
    }
}
