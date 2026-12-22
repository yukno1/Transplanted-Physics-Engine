//! `hknpConstraintMotor` — the motor class family shared by motor-bearing
//! constraint data.
//!
//! Ports `original/.../Dynamics/Constraint/Motor/`: the base tag type, the
//! `LimitedForce` intermediate, and the four concrete motors (Position,
//! Velocity, SpringDamper, Callback).
//!
//! Motors are reference-counted objects: a family holds
//! [`Arc`]`<dyn ConstraintMotor>` and its `makeClone` either deep-copies or
//! shares them according to [`CloneMode`](super::data::CloneMode).
//!
//! # Design mapping (plan §4.5)
//!
//! * Rust has no class inheritance: the C++ base's `m_type` tag becomes
//!   [`ConstraintMotor::motor_type`], and `hknpLimitedForceConstraintMotor`'s
//!   two force fields become the shared [`LimitedForceMotor`] sub-object
//!   embedded in every concrete motor.
//! * The static `hknpConstraintMotor::makeClone(src, map)` — clone-map dedup
//!   plus type dispatch — maps to [`make_motor_clone`]; the per-class
//!   `makeClone()` maps to [`ConstraintMotor::make_clone`] (a plain value
//!   copy).
//! * `hknpMaxSizeConstraintMotor` exists only to reserve in-place storage and
//!   host the `static_assert` size checks. The Rust port keeps the capacity as
//!   [`MAX_SIZE_CONSTRAINT_MOTOR`] plus a test; the number differs from the
//!   C++ one because Rust motors embed no vtable or reference count (`Arc`
//!   handles ownership).
//! * [`MotorInput`] / [`MotorOutput`] live in the solver-side
//!   `hknpMotorConstraintInfo.h`, but they are the callback motor's calc
//!   interface, so they are ported here; the P3 build machinery consumes them.

use std::sync::Arc;

use super::atom::REAL_MAX;
use super::data::{ClonedObjectMap, SolverResults};
use super::solver_info::AtomSolverSettings;

// ---------------------------------------------------------------------------
// Type tags
// ---------------------------------------------------------------------------

/// `hknpConstraintMotor::MotorType` — the runtime tag of every motor.
///
/// Serialized into assets, so values must never be renumbered.
#[repr(i8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MotorType {
    Invalid = 0,
    Position = 1,
    Velocity = 2,
    SpringDamper = 3,
    Callback = 4,
    /// `TYPE_MAX` — only carried by the C++ padding type; never a live motor.
    Max = 5,
}

/// `hknpCallbackConstraintMotor::CallbackType` — four user callback slots.
///
/// Serialized into assets, so values must never be renumbered.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallbackType {
    User0 = 0,
    User1 = 1,
    User2 = 2,
    User3 = 3,
}

// ---------------------------------------------------------------------------
// LimitedForce intermediate
// ---------------------------------------------------------------------------

/// `hknpLimitedForceConstraintMotor`'s data — the force window shared by all
/// four concrete motors (`m_minForce` / `m_maxForce`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LimitedForceMotor {
    /// `m_minForce`.
    pub min_force: f32,
    /// `m_maxForce`.
    pub max_force: f32,
}

impl LimitedForceMotor {
    /// `getDefaultLimit()`.
    pub const DEFAULT_LIMIT: f32 = 1e6;

    /// The `hknpLimitedForceConstraintMotor` ctor state: `±getDefaultLimit()`.
    pub const fn new() -> Self {
        Self {
            min_force: -Self::DEFAULT_LIMIT,
            max_force: Self::DEFAULT_LIMIT,
        }
    }

    /// `setMaxForce(f)` — symmetric limit. The C++ release build ignores the
    /// non-negativity assert; `debug_assert!` preserves that in release while
    /// still catching misuse in tests.
    pub fn set_max_force(&mut self, f: f32) {
        debug_assert!(f >= 0.0, "Max force must be a non-negative value.");
        self.min_force = -f;
        self.max_force = f;
    }

    /// `setMinMaxForces(fMin, fMax)`.
    pub fn set_min_max_forces(&mut self, min: f32, max: f32) {
        debug_assert!(
            min <= max,
            "Max force must be greater or equal to min force."
        );
        self.min_force = min;
        self.max_force = max;
    }
}

impl Default for LimitedForceMotor {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Base trait
// ---------------------------------------------------------------------------

/// `hknpConstraintMotor` — the interface every motor implements.
///
/// `is_active` is a non-virtual base method in C++ (it switches on `m_type`
/// and downcasts); the Rust port distributes the same switch across the
/// concrete impls, so each impl reproduces exactly its own C++ branch.
///
/// `Debug` is a supertrait so families storing `Arc<dyn ConstraintMotor>` can
/// still derive `Debug` on their data structs.
pub trait ConstraintMotor: std::fmt::Debug {
    /// `getType()`.
    fn motor_type(&self) -> MotorType;

    /// `isActive()` — whether this motor imparts a force on the constrained
    /// bodies. This cannot know whether the motor is enabled on its owning
    /// constraint.
    fn is_active(&self) -> bool;

    /// The per-class `makeClone()` — a value copy.
    ///
    /// Clone-map deduplication and the deep-vs-shallow decision live in
    /// [`make_motor_clone`] and the owning family's `makeClone`, mirroring the
    /// C++ split between the static base `makeClone` and the per-class one.
    fn make_clone(&self) -> Arc<dyn ConstraintMotor>;

    /// Downcast hook for `motor_type`-driven dispatch — the Rust equivalent of
    /// the C++ `static_cast` the solver performs after switching on `m_type`
    /// (e.g. in `hknpCalcMotorData`).
    fn as_any(&self) -> &dyn std::any::Any;
}

/// The static `hknpConstraintMotor::makeClone(src, map)` — return the
/// registered clone when `map` already holds one (keyed by object address),
/// otherwise value-copy the motor and register it.
///
/// For the four built-in motors the C++ default branch (`HK_ERROR` + null for
/// an unknown `m_type`) cannot trigger. A downstream `ConstraintMotor`
/// implementation reporting `Invalid`/`Max` would still be cloned through its
/// vtable instead of hitting that error path.
pub fn make_motor_clone(
    src: &Arc<dyn ConstraintMotor>,
    map: Option<&mut ClonedObjectMap>,
) -> Arc<dyn ConstraintMotor> {
    if let Some(existing) = map.as_ref().and_then(|m| m.motor_clone(src)) {
        return existing;
    }
    let fresh = src.make_clone();
    if let Some(m) = map {
        m.insert_motor_clone(src, Arc::clone(&fresh));
    }
    fresh
}

// ---------------------------------------------------------------------------
// Position motor
// ---------------------------------------------------------------------------

/// `hknpPositionConstraintMotor` — drives a 1DOF towards a target
/// position/angle given a max force and a recovery speed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PositionConstraintMotor {
    /// `hknpLimitedForceConstraintMotor` base fields.
    pub limited_force: LimitedForceMotor,
    /// `m_tau` — relative stiffness in [0, 1].
    pub tau: f32,
    /// `m_damping` — relative damping in [0, 1].
    pub damping: f32,
    /// `m_proportionalRecoveryVelocity` — factor of the current error used to
    /// calculate the recovery velocity.
    pub proportional_recovery_velocity: f32,
    /// `m_constantRecoveryVelocity` — constant recovery velocity.
    pub constant_recovery_velocity: f32,
}

impl Default for PositionConstraintMotor {
    fn default() -> Self {
        // C++ ctor: setMaxForce(getDefaultLimit()) then the four fields.
        Self {
            limited_force: LimitedForceMotor::new(),
            tau: 0.8,
            damping: 1.0,
            proportional_recovery_velocity: 2.0,
            constant_recovery_velocity: 1.0,
        }
    }
}

impl ConstraintMotor for PositionConstraintMotor {
    fn motor_type(&self) -> MotorType {
        MotorType::Position
    }

    fn is_active(&self) -> bool {
        self.tau > 0.0 && self.limited_force.max_force > 0.0
    }

    fn make_clone(&self) -> Arc<dyn ConstraintMotor> {
        Arc::new(*self)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

// ---------------------------------------------------------------------------
// Velocity motor
// ---------------------------------------------------------------------------

/// `hknpVelocityConstraintMotor` — tries to reach and hold a target velocity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VelocityConstraintMotor {
    /// `hknpLimitedForceConstraintMotor` base fields.
    pub limited_force: LimitedForceMotor,
    /// `m_tau` — stiffness in [0, 1].
    pub tau: f32,
    /// `m_damping` — damping stiffness in [0, 1].
    pub damping: f32,
    /// `m_velocityTarget`.
    pub velocity_target: f32,
    /// `m_useVelocityTargetFromConstraintTargets` — when true the motor derives
    /// the requested velocity from the constraint's own target orientations
    /// instead of `velocity_target`.
    pub use_velocity_target_from_constraint_targets: bool,
}

impl Default for VelocityConstraintMotor {
    fn default() -> Self {
        // C++ default ctor.
        Self {
            limited_force: LimitedForceMotor::new(),
            tau: 0.8,
            damping: 0.8,
            velocity_target: 1.0,
            use_velocity_target_from_constraint_targets: false,
        }
    }
}

impl VelocityConstraintMotor {
    /// `hknpVelocityConstraintMotor(velocityTarget, maxForce)`.
    pub fn new(velocity_target: f32, max_force: f32) -> Self {
        let mut limited_force = LimitedForceMotor::default();
        limited_force.set_max_force(max_force);
        Self {
            limited_force,
            velocity_target,
            ..Default::default()
        }
    }
}

impl ConstraintMotor for VelocityConstraintMotor {
    fn motor_type(&self) -> MotorType {
        MotorType::Velocity
    }

    fn is_active(&self) -> bool {
        self.tau > 0.0 && self.limited_force.max_force > 0.0
    }

    fn make_clone(&self) -> Arc<dyn ConstraintMotor> {
        Arc::new(*self)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

// ---------------------------------------------------------------------------
// Spring-damper motor
// ---------------------------------------------------------------------------

/// `hknpSpringDamperConstraintMotor` — an angular spring/damper pulling
/// towards a target with a spring constant.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpringDamperConstraintMotor {
    /// `hknpLimitedForceConstraintMotor` base fields.
    pub limited_force: LimitedForceMotor,
    /// `m_springConstant` — in N/m.
    pub spring_constant: f32,
    /// `m_springDamping` — in N·s/m.
    pub spring_damping: f32,
}

impl Default for SpringDamperConstraintMotor {
    fn default() -> Self {
        // C++ default ctor: forces at 1e6 (not REAL_MAX), strengths zero.
        Self {
            limited_force: LimitedForceMotor::new(),
            spring_constant: 0.0,
            spring_damping: 0.0,
        }
    }
}

impl SpringDamperConstraintMotor {
    /// `hknpSpringDamperConstraintMotor(springConstant, springDamping)` — the
    /// C++ default argument for `maxForce` is `HK_REAL_MAX`.
    pub fn new(spring_constant: f32, spring_damping: f32) -> Self {
        Self::with_max_force(spring_constant, spring_damping, REAL_MAX)
    }

    /// `hknpSpringDamperConstraintMotor(springConstant, springDamping, maxForce)`.
    pub fn with_max_force(spring_constant: f32, spring_damping: f32, max_force: f32) -> Self {
        let mut limited_force = LimitedForceMotor::default();
        limited_force.set_max_force(max_force);
        Self {
            limited_force,
            spring_constant,
            spring_damping,
        }
    }
}

impl ConstraintMotor for SpringDamperConstraintMotor {
    fn motor_type(&self) -> MotorType {
        MotorType::SpringDamper
    }

    fn is_active(&self) -> bool {
        self.spring_constant > 0.0 && self.limited_force.max_force > 0.0
    }

    fn make_clone(&self) -> Arc<dyn ConstraintMotor> {
        Arc::new(*self)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

// ---------------------------------------------------------------------------
// Callback motor
// ---------------------------------------------------------------------------

/// `hknpCallbackConstraintMotor::CalcMotorDataCallbackFunc`.
///
/// A null callback is representable (the C++ field is a raw pointer):
/// [`CallbackConstraintMotor::new`] takes a non-null callback, while
/// [`CallbackConstraintMotor::with_optional_callback`] also accepts null.
pub type CalcMotorDataCallback = fn(&CallbackConstraintMotor, &MotorInput, &mut MotorOutput);

/// `hknpCallbackConstraintMotor` — delegates its setup to a user callback.
#[derive(Clone, Copy, Debug)]
pub struct CallbackConstraintMotor {
    /// `hknpLimitedForceConstraintMotor` base fields.
    pub limited_force: LimitedForceMotor,
    /// `m_callbackFunc`.
    pub callback_func: Option<CalcMotorDataCallback>,
    /// `m_callbackType`.
    pub callback_type: CallbackType,
    /// `m_userData0`.
    pub user_data0: u64,
    /// `m_userData1`.
    pub user_data1: u64,
    /// `m_userData2`.
    pub user_data2: u64,
}

impl PartialEq for CallbackConstraintMotor {
    /// Field-wise comparison; the callback pointers are compared with
    /// `fn_addr_eq` (the std-recommended form for function pointers).
    fn eq(&self, other: &Self) -> bool {
        self.limited_force == other.limited_force
            && self.callback_type == other.callback_type
            && self.user_data0 == other.user_data0
            && self.user_data1 == other.user_data1
            && self.user_data2 == other.user_data2
            && match (self.callback_func, other.callback_func) {
                (None, None) => true,
                (Some(a), Some(b)) => core::ptr::fn_addr_eq(a, b),
                _ => false,
            }
    }
}

impl CallbackConstraintMotor {
    /// `hknpCallbackConstraintMotor(callbackType, callbackFunc)`.
    pub fn new(callback_type: CallbackType, callback_func: CalcMotorDataCallback) -> Self {
        Self::with_optional_callback(callback_type, Some(callback_func))
    }

    /// The same ctor for a possibly-null callback pointer: the C++ parameter is
    /// a raw function pointer, so `nullptr` (an unused slot) is representable.
    ///
    /// The value initialisation mirrors the C++ ctor: a symmetric
    /// `±DEFAULT_LIMIT` force window plus zeroed user data. (The C++ ctor
    /// hardcodes the literal `1e6`; it equals `DEFAULT_LIMIT` today.)
    pub fn with_optional_callback(
        callback_type: CallbackType,
        callback_func: Option<CalcMotorDataCallback>,
    ) -> Self {
        // The C++ type is `BypassCtor`: there is no default constructor.
        Self {
            limited_force: LimitedForceMotor::new(),
            callback_func,
            callback_type,
            user_data0: 0,
            user_data1: 0,
            user_data2: 0,
        }
    }
}

impl ConstraintMotor for CallbackConstraintMotor {
    fn motor_type(&self) -> MotorType {
        MotorType::Callback
    }

    fn is_active(&self) -> bool {
        true
    }

    fn make_clone(&self) -> Arc<dyn ConstraintMotor> {
        Arc::new(*self)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

// ---------------------------------------------------------------------------
// Calc interface (C++ `hknpMotorConstraintInfo.h`)
// ---------------------------------------------------------------------------

/// `hknpConstraintMotorInput` — the low-level input handed to the calc path.
///
/// The C++ struct holds `const hknpConstraintQueryStepInfo* m_stepInfo`; the
/// Rust port snapshots [`AtomSolverSettings`] by value. That type is a
/// superset of the C++ step info (the same nine time fields plus the merged
/// `tau`/`damping`), `Copy`, and read-only for the callback's duration.
///
/// No `Default`: like the C++ struct there is no meaningful zeroed state; the
/// P3 build machinery fills every field.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MotorInput {
    /// `m_effMass` (from `hknp1dBilateralConstraintStatus`).
    pub eff_mass: f32,
    /// `m_stepInfo` — delta-time information about the solver.
    pub step_info: AtomSolverSettings,
    /// `m_lastResults` — solver results from the last step.
    pub last_results: SolverResults,
    /// `m_deltaTarget` — new target minus old target.
    pub delta_target: f32,
    /// `m_positionError` — old target minus current position.
    pub position_error: f32,
}

/// `hknpConstraintMotorOutput` (`hknp1dConstraintMotorInfo`) — what the calc
/// path produces for the Jacobian builder.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MotorOutput {
    /// `m_targetPosition`.
    pub target_position: f32,
    /// `m_targetVelocity`.
    pub target_velocity: f32,
    /// `m_targetVelocityFactor` — defaults to `tau` if left untouched.
    pub target_velocity_factor: f32,
    /// `m_maxForce`.
    pub max_force: f32,
    /// `m_minForce`.
    pub min_force: f32,
    /// `m_tau`.
    pub tau: f32,
    /// `m_damping`.
    pub damping: f32,
}

impl Default for MotorOutput {
    fn default() -> Self {
        // C++ `hknp1dConstraintMotorInfo` ctor: everything zero except
        // `m_targetVelocityFactor = -1`.
        Self {
            target_position: 0.0,
            target_velocity: 0.0,
            target_velocity_factor: -1.0,
            max_force: 0.0,
            min_force: 0.0,
            tau: 0.0,
            damping: 0.0,
        }
    }
}

/// `hkMath::clamp(x, mi, ma)` — the SDK's comparison form (no panic on NaN or
/// an inverted range).
fn hk_clamp(x: f32, min: f32, max: f32) -> f32 {
    if x < min {
        min
    } else if x > max {
        max
    } else {
        x
    }
}

/// `hknpCalcMotorData` — evaluate the motor's force law into `output`.
///
/// Mirrors `original/.../Solver/ConstraintAtom/hknpMotorBuildJacobian.cpp`.
/// The caller passes a fresh [`MotorOutput::default()`] (the C++ default
/// ctor) so the callback branch sees the same starting fields.
pub fn calc_motor_data(motor: &dyn ConstraintMotor, input: &MotorInput, output: &mut MotorOutput) {
    let frame_dt = input.step_info.frame_delta_time;
    let frame_inv_dt = input.step_info.frame_inv_delta_time;

    match motor.motor_type() {
        MotorType::Position => {
            let Some(m) = motor.as_any().downcast_ref::<PositionConstraintMotor>() else {
                return;
            };
            let delta = input.delta_target;
            let error = input.position_error;

            let mut recovery = error * m.proportional_recovery_velocity * frame_dt;
            {
                let rest_error = error - recovery;
                let lin_speed = m.constant_recovery_velocity * frame_dt;
                if rest_error.abs() > lin_speed {
                    recovery += if rest_error > 0.0 {
                        lin_speed
                    } else {
                        -lin_speed
                    };
                } else {
                    recovery = error;
                }
            }

            // The recovery should not overshoot the rhs.
            {
                let ferror = error.abs();
                let last = input.last_results.internal_solver_data;
                recovery = hk_clamp(recovery, -ferror - last, ferror - last);
            }

            output.target_velocity = (delta + recovery) * frame_inv_dt;
            output.target_position = input.last_results.internal_solver_data;
            output.max_force = m.limited_force.max_force;
            output.min_force = m.limited_force.min_force;
            output.tau = m.tau;
            output.damping = m.damping;
            output.target_velocity_factor = output.tau;
        }
        MotorType::Velocity => {
            let Some(m) = motor.as_any().downcast_ref::<VelocityConstraintMotor>() else {
                return;
            };
            if m.use_velocity_target_from_constraint_targets {
                output.target_velocity = (input.delta_target + input.position_error) * frame_inv_dt;
            } else {
                output.target_velocity = m.velocity_target;
            }
            output.target_position = input.last_results.internal_solver_data;
            output.tau = m.tau;
            output.damping = m.damping;
            output.max_force = m.limited_force.max_force;
            output.min_force = m.limited_force.min_force;
            output.target_velocity_factor = output.tau;
        }
        MotorType::SpringDamper => {
            let Some(m) = motor.as_any().downcast_ref::<SpringDamperConstraintMotor>() else {
                return;
            };
            output.target_velocity = 0.0;
            output.target_position = input.delta_target + input.position_error;
            let inv_mass = 1.0 / input.eff_mass;
            let dt = input.step_info.sub_step_delta_time;

            let tau = m.spring_constant * dt * dt * inv_mass;
            output.tau = hk_clamp(tau, 0.0, 1.0);
            let damp = m.spring_damping * dt * inv_mass;
            output.damping = hk_clamp(damp, 0.0, 1.0);
            output.max_force = m.limited_force.max_force;
            output.min_force = m.limited_force.min_force;
            // HNP-4600: target velocity scales by damping, not tau.
            output.target_velocity_factor = output.damping;
        }
        MotorType::Callback => {
            let Some(m) = motor.as_any().downcast_ref::<CallbackConstraintMotor>() else {
                return;
            };
            if let Some(callback) = m.callback_func {
                callback(m, input, output);
            }
            // HNP-4600: an untouched target velocity factor defaults to tau.
            if output.target_velocity_factor <= -1.0 {
                output.target_velocity_factor = output.tau;
            }
        }
        MotorType::Invalid | MotorType::Max => {
            // C++ asserts on an unknown motor type and leaves the output alone.
        }
    }
}

// ---------------------------------------------------------------------------
// Size reservation
// ---------------------------------------------------------------------------

/// Capacity reservation corresponding to `sizeof(hknpMaxSizeConstraintMotor)`.
///
/// The C++ class only exists so the concrete-motor `static_assert`s have
/// something to compare against; the Rust port keeps the guarantee as this
/// constant. The value is the x86_64 size of the largest concrete motor
/// ([`CallbackConstraintMotor`]), which
/// `max_size_covers_every_concrete_motor` pins with `assert_eq!`; the C++ size
/// is larger because its motors embed a vtable pointer and reference count.
pub const MAX_SIZE_CONSTRAINT_MOTOR: usize = 48;

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::size_of;

    #[test]
    fn motor_type_discriminants_match_sdk() {
        // `hkEnum<MotorType, hkInt8>` — serialized, must never renumber.
        assert_eq!(MotorType::Invalid as i8, 0);
        assert_eq!(MotorType::Position as i8, 1);
        assert_eq!(MotorType::Velocity as i8, 2);
        assert_eq!(MotorType::SpringDamper as i8, 3);
        assert_eq!(MotorType::Callback as i8, 4);
        assert_eq!(MotorType::Max as i8, 5);
    }

    #[test]
    fn callback_type_discriminants_match_sdk() {
        assert_eq!(CallbackType::User0 as u32, 0);
        assert_eq!(CallbackType::User1 as u32, 1);
        assert_eq!(CallbackType::User2 as u32, 2);
        assert_eq!(CallbackType::User3 as u32, 3);
    }

    #[test]
    fn limited_force_defaults_and_setters() {
        let mut l = LimitedForceMotor::new();
        assert_eq!(l.min_force, -1e6);
        assert_eq!(l.max_force, 1e6);
        assert_eq!(LimitedForceMotor::default(), l);

        l.set_max_force(5.0);
        assert_eq!(l.min_force, -5.0);
        assert_eq!(l.max_force, 5.0);

        l.set_min_max_forces(-2.0, 3.0);
        assert_eq!(l.min_force, -2.0);
        assert_eq!(l.max_force, 3.0);
    }

    #[test]
    fn position_defaults_match_ctor() {
        let m = PositionConstraintMotor::default();
        assert_eq!(m.motor_type(), MotorType::Position);
        assert_eq!(m.limited_force.min_force, -1e6);
        assert_eq!(m.limited_force.max_force, 1e6);
        assert_eq!(m.tau, 0.8);
        assert_eq!(m.damping, 1.0);
        assert_eq!(m.proportional_recovery_velocity, 2.0);
        assert_eq!(m.constant_recovery_velocity, 1.0);
    }

    #[test]
    fn velocity_defaults_and_targeted_ctor() {
        let m = VelocityConstraintMotor::default();
        assert_eq!(m.motor_type(), MotorType::Velocity);
        assert_eq!(m.tau, 0.8);
        assert_eq!(m.damping, 0.8);
        assert_eq!(m.velocity_target, 1.0);
        assert!(!m.use_velocity_target_from_constraint_targets);

        let m = VelocityConstraintMotor::new(3.5, 250.0);
        assert_eq!(m.velocity_target, 3.5);
        assert_eq!(m.limited_force.min_force, -250.0);
        assert_eq!(m.limited_force.max_force, 250.0);
        // The non-force fields keep the same defaults as the default ctor.
        assert_eq!(m.tau, 0.8);
        assert_eq!(m.damping, 0.8);
        assert!(!m.use_velocity_target_from_constraint_targets);
    }

    #[test]
    fn spring_damper_defaults_and_ctors() {
        let m = SpringDamperConstraintMotor::default();
        assert_eq!(m.motor_type(), MotorType::SpringDamper);
        assert_eq!(m.spring_constant, 0.0);
        assert_eq!(m.spring_damping, 0.0);
        // The default ctor uses 1e6, not REAL_MAX.
        assert_eq!(m.limited_force.max_force, 1e6);

        // The 2-arg ctor defaults maxForce to HK_REAL_MAX.
        let m = SpringDamperConstraintMotor::new(12.0, 0.5);
        assert_eq!(m.spring_constant, 12.0);
        assert_eq!(m.spring_damping, 0.5);
        assert_eq!(m.limited_force.max_force, REAL_MAX);
        assert_eq!(m.limited_force.min_force, -REAL_MAX);

        let m = SpringDamperConstraintMotor::with_max_force(12.0, 0.5, 40.0);
        assert_eq!(m.limited_force.max_force, 40.0);
        assert_eq!(m.limited_force.min_force, -40.0);
    }

    #[test]
    fn callback_defaults_match_ctor() {
        fn noop(_: &CallbackConstraintMotor, _: &MotorInput, _: &mut MotorOutput) {}

        let m = CallbackConstraintMotor::new(CallbackType::User2, noop);
        assert_eq!(m.motor_type(), MotorType::Callback);
        assert_eq!(m.limited_force.max_force, 1e6);
        assert_eq!(m.limited_force.min_force, -1e6);
        assert_eq!(m.callback_type, CallbackType::User2);
        assert_eq!(m.user_data0, 0);
        assert_eq!(m.user_data1, 0);
        assert_eq!(m.user_data2, 0);
        assert!(m.callback_func.is_some());
    }

    #[test]
    fn is_active_matches_base_switch() {
        let mut p = PositionConstraintMotor::default();
        assert!(p.is_active());
        p.tau = 0.0;
        assert!(!p.is_active());
        p.tau = 0.8;
        p.limited_force.max_force = 0.0;
        assert!(!p.is_active());

        let mut v = VelocityConstraintMotor::default();
        assert!(v.is_active());
        v.tau = 0.0;
        assert!(!v.is_active());
        v.tau = 0.8;
        v.limited_force.max_force = 0.0;
        assert!(!v.is_active());

        let mut s = SpringDamperConstraintMotor::new(1.0, 1.0);
        assert!(s.is_active());
        s.spring_constant = 0.0;
        assert!(!s.is_active());
        s.spring_constant = 1.0;
        s.limited_force.max_force = 0.0;
        assert!(!s.is_active());

        // Callback is unconditionally active.
        fn noop(_: &CallbackConstraintMotor, _: &MotorInput, _: &mut MotorOutput) {}
        let c = CallbackConstraintMotor::new(CallbackType::User0, noop);
        assert!(c.is_active());
    }

    #[test]
    fn make_motor_clone_dedups_and_copies_by_value() {
        // Two distinct source motors with identical values must produce two
        // distinct clones; the same source must dedup to one.
        let src_a: Arc<dyn ConstraintMotor> = Arc::new(PositionConstraintMotor::default());
        let src_b: Arc<dyn ConstraintMotor> = Arc::new(PositionConstraintMotor::default());

        let mut map = ClonedObjectMap::default();
        let clone_a1 = make_motor_clone(&src_a, Some(&mut map));
        let clone_a2 = make_motor_clone(&src_a, Some(&mut map));
        // Dedup: same source address returns the registered clone.
        assert!(Arc::ptr_eq(&clone_a1, &clone_a2));
        // The clone is a new object, not the source.
        assert!(!Arc::ptr_eq(&clone_a1, &src_a));
        // Distinct source objects clone distinctly.
        let clone_b = make_motor_clone(&src_b, Some(&mut map));
        assert!(!Arc::ptr_eq(&clone_a1, &clone_b));

        // Without a map, every call is a fresh value copy.
        let no_map_1 = make_motor_clone(&src_a, None);
        let no_map_2 = make_motor_clone(&src_a, None);
        assert!(!Arc::ptr_eq(&no_map_1, &no_map_2));
    }

    #[test]
    fn cloned_motor_is_a_value_copy() {
        let original = VelocityConstraintMotor {
            tau: 0.25,
            velocity_target: 7.5,
            use_velocity_target_from_constraint_targets: true,
            limited_force: LimitedForceMotor {
                min_force: -3.0,
                max_force: 4.0,
            },
            ..Default::default()
        };

        let src: Arc<dyn ConstraintMotor> = Arc::new(original);
        let clone = make_motor_clone(&src, None);
        assert!(!Arc::ptr_eq(&src, &clone));

        // The clone keeps the concrete type and every field value, as the
        // C++ per-class `makeClone()` (a value copy) does.
        let typed = clone
            .as_any()
            .downcast_ref::<VelocityConstraintMotor>()
            .expect("clone keeps its concrete type");
        assert_eq!(*typed, original);
    }

    #[test]
    fn callback_clone_preserves_pointer_and_user_data() {
        fn cb(_: &CallbackConstraintMotor, _: &MotorInput, _: &mut MotorOutput) {}

        let mut m = CallbackConstraintMotor::new(CallbackType::User3, cb);
        m.user_data0 = 0xDEAD_BEEF;
        m.user_data1 = 42;
        m.user_data2 = u64::MAX;

        let src: Arc<dyn ConstraintMotor> = Arc::new(m);
        let clone = make_motor_clone(&src, None);
        assert_eq!(clone.motor_type(), MotorType::Callback);
        assert!(clone.is_active());

        let typed = clone
            .as_any()
            .downcast_ref::<CallbackConstraintMotor>()
            .expect("clone keeps its concrete type");
        assert_eq!(*typed, m);
        assert_eq!(typed.callback_type, CallbackType::User3);
        assert_eq!(typed.user_data0, 0xDEAD_BEEF);
        assert_eq!(typed.user_data1, 42);
        assert_eq!(typed.user_data2, u64::MAX);
        assert!(typed.callback_func.is_some());
    }

    #[test]
    fn callback_with_null_pointer_clones_and_compares() {
        // The C++ ctor takes a raw pointer, so a null callback is a valid
        // (unused) slot; it must clone and compare as such.
        let null = CallbackConstraintMotor::with_optional_callback(CallbackType::User1, None);
        let src: Arc<dyn ConstraintMotor> = Arc::new(null);
        let clone = make_motor_clone(&src, None);
        let typed = clone
            .as_any()
            .downcast_ref::<CallbackConstraintMotor>()
            .expect("clone keeps its concrete type");
        assert_eq!(*typed, null);
        assert!(typed.callback_func.is_none());

        // PartialEq arms: (None, None) equal, (Some, None) unequal.
        fn cb(_: &CallbackConstraintMotor, _: &MotorInput, _: &mut MotorOutput) {}
        let some = CallbackConstraintMotor::new(CallbackType::User1, cb);
        assert!(some.callback_func.is_some());
        assert_ne!(*typed, some);
    }

    #[test]
    fn motor_output_defaults_match_ctor() {
        let o = MotorOutput::default();
        assert_eq!(o.target_position, 0.0);
        assert_eq!(o.target_velocity, 0.0);
        // The C++ ctor sets m_targetVelocityFactor = -1.
        assert_eq!(o.target_velocity_factor, -1.0);
        assert_eq!(o.max_force, 0.0);
        assert_eq!(o.min_force, 0.0);
        assert_eq!(o.tau, 0.0);
        assert_eq!(o.damping, 0.0);
    }

    #[test]
    fn max_size_covers_every_concrete_motor() {
        // The C++ `static_assert(sizeof(concrete) <= sizeof(MaxSize))` checks.
        assert!(size_of::<PositionConstraintMotor>() <= MAX_SIZE_CONSTRAINT_MOTOR);
        assert!(size_of::<VelocityConstraintMotor>() <= MAX_SIZE_CONSTRAINT_MOTOR);
        assert!(size_of::<SpringDamperConstraintMotor>() <= MAX_SIZE_CONSTRAINT_MOTOR);
        // Anchor the constant to the largest concrete motor (x86_64) so an
        // inflated reservation cannot pass unnoticed.
        assert_eq!(
            size_of::<CallbackConstraintMotor>(),
            MAX_SIZE_CONSTRAINT_MOTOR
        );
    }

    fn settings() -> AtomSolverSettings {
        AtomSolverSettings {
            sub_step_delta_time: 1.0 / 60.0,
            micro_step_delta_time: 1.0 / 240.0,
            sub_step_inv_delta_time: 60.0,
            frame_delta_time: 1.0 / 60.0,
            frame_inv_delta_time: 60.0,
            inv_num_steps: 4.0,
            inv_num_steps_times_micro_steps: 16.0,
            tau: 0.8,
            damping: 0.9,
            rhs_factor: 0.8 / 0.9 * 60.0,
            friction_rhs_factor: 0.8 / 0.9 * 60.0,
        }
    }

    fn make_input(
        eff_mass: f32,
        last_internal: f32,
        delta_target: f32,
        position_error: f32,
    ) -> MotorInput {
        MotorInput {
            eff_mass,
            step_info: settings(),
            last_results: SolverResults {
                impulse_applied: 0.0,
                internal_solver_data: last_internal,
            },
            delta_target,
            position_error,
        }
    }

    fn assert_close(a: f32, b: f32) {
        assert!((a - b).abs() < 1e-5, "got {a}, want {b}");
    }

    #[test]
    fn position_motor_combines_proportional_and_constant_recovery() {
        let input = make_input(1.0, 0.0, 0.25, 1.0);
        let mut out = MotorOutput::default();
        calc_motor_data(&PositionConstraintMotor::default(), &input, &mut out);
        // recovery = 2/60 + 1/60 = 0.05; velocity = (0.25 + 0.05) * 60 = 18.
        assert_close(out.target_velocity, 18.0);
        assert_eq!(out.target_position, 0.0);
        assert_eq!(out.max_force, 1.0e6);
        assert_eq!(out.min_force, -1.0e6);
        assert_eq!(out.tau, 0.8);
        assert_eq!(out.damping, 1.0);
        assert_eq!(out.target_velocity_factor, 0.8);
    }

    #[test]
    fn position_motor_clamps_recovery_to_the_last_rhs() {
        // last internal = 0.99 leaves only 0.01 of positive rhs headroom.
        let input = make_input(1.0, 0.99, 0.0, 1.0);
        let mut out = MotorOutput::default();
        calc_motor_data(&PositionConstraintMotor::default(), &input, &mut out);
        assert_close(out.target_velocity, 0.01 * 60.0);
        assert_eq!(out.target_position, 0.99);
    }

    #[test]
    fn velocity_motor_uses_target_or_constraint_targets() {
        let input = make_input(1.0, 0.3, 0.5, 0.25);
        let mut out = MotorOutput::default();
        calc_motor_data(&VelocityConstraintMotor::default(), &input, &mut out);
        assert_eq!(out.target_velocity, 1.0);
        assert_eq!(out.target_position, 0.3);
        assert_eq!(out.tau, 0.8);
        assert_eq!(out.damping, 0.8);
        assert_eq!(out.target_velocity_factor, 0.8);

        let motor = VelocityConstraintMotor {
            use_velocity_target_from_constraint_targets: true,
            ..VelocityConstraintMotor::default()
        };
        let mut out = MotorOutput::default();
        calc_motor_data(&motor, &input, &mut out);
        assert_close(out.target_velocity, 0.75 * 60.0);
    }

    #[test]
    fn spring_damper_motor_converts_to_tau_and_damping() {
        let input = make_input(2.0, 0.7, 0.1, 0.2);
        let motor = SpringDamperConstraintMotor::with_max_force(100.0, 10.0, 50.0);
        let mut out = MotorOutput::default();
        calc_motor_data(&motor, &input, &mut out);
        // invMass = 0.5, dt = 1/60: tau = 100*dt²*0.5, damping = 10*dt*0.5.
        assert_close(out.tau, 50.0 / 3600.0);
        assert_close(out.damping, 5.0 / 60.0);
        assert_eq!(out.target_position, 0.3);
        assert_eq!(out.target_velocity, 0.0);
        assert_eq!(out.max_force, 50.0);
        assert_eq!(out.min_force, -50.0);
        // HNP-4600: target velocity factor follows damping.
        assert_eq!(out.target_velocity_factor, out.damping);
    }

    #[test]
    fn callback_motor_defaults_target_velocity_factor_to_tau() {
        fn sets_tau_only(_: &CallbackConstraintMotor, _: &MotorInput, out: &mut MotorOutput) {
            out.tau = 0.25;
            out.target_position = 3.0;
        }
        let motor = CallbackConstraintMotor::new(CallbackType::User0, sets_tau_only);
        let input = make_input(1.0, 0.0, 0.0, 0.0);
        let mut out = MotorOutput::default();
        calc_motor_data(&motor, &input, &mut out);
        assert_eq!(out.target_position, 3.0);
        assert_eq!(out.target_velocity_factor, 0.25);

        fn sets_factor(_: &CallbackConstraintMotor, _: &MotorInput, out: &mut MotorOutput) {
            out.tau = 0.25;
            out.target_velocity_factor = 0.6;
        }
        let motor = CallbackConstraintMotor::new(CallbackType::User1, sets_factor);
        let mut out = MotorOutput::default();
        calc_motor_data(&motor, &input, &mut out);
        assert_eq!(out.target_velocity_factor, 0.6);
    }
}
