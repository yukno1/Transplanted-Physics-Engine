//! `phys-body` — hknp bodies and motion.
//!
//! Rust port of `original/Physics/Source/Physics/Physics/Dynamics/{Body,Motion}/`
//! (migration Phase 6, README §4).
//!
//! | Rust item | Original C++ | Notes |
//! |---|---|---|
//! | [`Body`] | `hknpBody` | cached transform/AABB, shape, motion id, flags, ids |
//! | [`BodyCinfo`] | `hknpBodyCinfo` | builder for body construction |
//! | [`BodyManager`] | `hknpBodyManager` | index pool with 8-bit serial, reuses slots |
//! | [`Motion`] | `hknpMotion` | orientation, center of mass, linear/angular velocity, mass/inertia |
//! | [`MotionManager`] | `hknpMotionManager` | motion slot pool, static motion lives at id 0 |
//! | [`MotionProperties`] / [`MotionPropertiesLibrary`] | `hknpMotionProperties` / `hknpMotionPropertiesLibrary` | speed-limit template subset |
//! | [`Material`] / [`MaterialLibrary`] | `hknpMaterial` / `hknpMaterialLibrary` | friction/restitution values, combine policies, preset ids |
//!
//! The C++ runtime stores raw pointers (`m_shape`, body/motion buffers) and
//! relies on `hknpThreadSafeObjectPool` free lists. Here bodies and motions live
//! in typed managers keyed by [`proton::np_types::BodyId`] / [`proton::np_types::MotionId`];
//! shapes are shared through `Arc<dyn Shape>`.
//!
//! # Simplifications in this phase
//!
//! - `hknpBody::m_transform` is a `hkPreciseTransform` (double translation). The
//!   port uses the f32 [`proton::math::Transform`] for now; precision migration is
//!   scheduled
//!   with the large-world/shift work (Phase 10).
//! - Motion angular velocity is stored in **world space** (the SDK stores it in
//!   motion/inertia space and converts on access). The integration math
//!   (`q' = Δq * q`, normalized) is equivalent for a world-space input.
//! - `mass`/`inverse_inertia` are stored as plain `f32`/`Vec4`; the SDK's
//!   packed `hknpHalf` representation is deferred to the mass-properties work.
//!   [`MotionPropertiesLibrary`] only carries the speed-limit fields; gravity
//!   factor, damping and solver stabilization are not ported.
//! - Attached bodies (`allocateAttachedBody`), drag, deactivation, solver ids
//!   and space-splitter cells are not ported. Previous-step velocities
//!   ([`Motion::previous_linear_velocity`] / [`Motion::previous_angular_velocity`])
//!   exist for the restitution TOI fallback; the SDK's integration-velocity
//!   export machinery does not.
//! - `hknpBodyManager` body slots carry an 8-bit serial (`hknpBodyIndex`); a stale
//!   `BodyId` after slot reuse is rejected, matching the C++ validity rule.
//!   `MotionId` is a plain u32 slot index in the SDK, so stale motion ids are
//!   **not** detected by a serial; the manager documents this explicitly.

pub mod body;
pub mod body_manager;
pub mod material;
pub mod motion;
pub mod motion_manager;
pub mod motion_properties;

pub use body::{Body, BodyCinfo};
pub use body_manager::BodyManager;
pub use material::{
    CombinePolicy, Material, MaterialLibrary, combine_values, combined_dynamic_friction,
    combined_restitution, combined_static_friction, combined_welding_tolerance,
};
pub use motion::{
    Motion, clip_velocity_to_speed_limit, inverse_inertia_is_diagonal,
    world_inverse_inertia_from_mass_properties,
};
pub use motion_manager::MotionManager;
pub use motion_properties::{MotionProperties, MotionPropertiesLibrary};
