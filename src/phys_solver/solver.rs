//! `phys-solver` — iterative contact solver.
//!
//! Rust port of the contact branch of
//! `original/Physics/Source/Physics/Physics/Dynamics/Solver/` (migration
//! Phase 8, README §4).
//!
//! | Rust item | Original C++ | Notes |
//! |---|---|---|
//! | [`SolverBody`] | solver velocity buffer entry | inverse mass/inertia, position, linear/angular velocity |
//! | [`ContactConstraint`] | `hknpContactJacobian` (single point) | body indices, B→A normal, contact point, penetration, friction |
//! | [`SolverSettings`] | `hknpSolverInfo` subset | iterations, Baumgarte factor, recovery speed cap, friction |
//! | [`Solver`] | `hknpSolver` | sequential-impulse normal + tangential solve |
//!
//! # Algorithm
//!
//! The solver is a sequential-impulse (Gauss-Seidel) velocity solver, matching
//! the iteration order of the SDK: contacts are solved in insertion order for
//! `iterations` sweeps, with accumulated normal impulses clamped to be non-
//! negative. Penetration is corrected with a Baumgarte velocity bias capped by
//! `max_recovery_speed` (the `hknpBody` depenetration speed limit analog).
//! Tangential impulses use a deterministic orthonormal basis of the contact
//! normal and are clamped by `friction * accumulated_normal`.
//!
//! # Warm starting
//!
//! [`ContactImpulse`] holds the accumulated normal/tangent impulses of one
//! contact row. Callers may carry these across steps (the world matches rows by
//! body pair and local contact point); [`Solver::solve_with_impulses`] applies
//! the previous impulses before the first sweep and writes the new ones back,
//! which is the SDK's warm starting. [`Solver::solve`] is the cold-start
//! shortcut (zeroed impulses).
//!
//! # Subsets (islands)
//!
//! [`Solver::solve_contacts_subset`] / [`Solver::solve_joints_subset`] solve only
//! the listed constraint indices. The world passes one island at a time; since
//! islands share no dynamic body the impulses are identical to a global sweep,
//! but solver state stays local to an island.
//!
//! # Not ported in this phase
//!
//! The SDK constraint-atom pipeline (ported opt-in, see
//! `crate::phys_solver::constraint_atom`), mass modifiers,
//! packed `hknpHalf` inertia storage,
//! deactivation, and the SDK's determinism-check instrumentation. The
//! restitution velocity offset ([`ContactConstraint::restitution_velocity`])
//! and the friction effective-mass scale arrive from the world's material
//! library (see `phys_body::material`); static/dynamic friction switching is a
//! cached-coefficient subset (see `phys_world::cache`), not a velocity-level
//! switch. Multi-point manifolds are already handled (each manifold point
//! becomes its own row).

use crate::base_math::{Mat3, Mat3Ext, Vec4, Vec4Ext};
use crate::phys_body::inverse_inertia_is_diagonal;

#[inline]
pub(crate) fn angular_impulse_vector(body: &SolverBody, torque: Vec4) -> Vec4 {
    if inverse_inertia_is_diagonal(body.inverse_inertia_world, 1e-8) {
        Vec4::from_xyz(
            torque.x * body.inverse_inertia.x,
            torque.y * body.inverse_inertia.y,
            torque.z * body.inverse_inertia.z,
        )
    } else {
        let delta = body
            .inverse_inertia_world
            .mul_vec_sdk(glam::Vec3::new(torque.x, torque.y, torque.z));
        Vec4::from_xyz(delta.x, delta.y, delta.z)
    }
}

#[inline]
pub(crate) fn inertia_scalar(body: &SolverBody, axis: Vec4) -> f32 {
    angular_impulse_vector(body, axis).dot3(axis)
}

/// A body as seen by the solver (a velocity-buffer entry).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolverBody {
    /// Inverse mass (`0` for static/keyframed/infinite mass).
    pub inverse_mass: f32,
    /// Diagonal inverse inertia (world-space compatibility view).
    pub inverse_inertia: Vec4,
    /// Full world-space inverse inertia matrix.
    pub inverse_inertia_world: Mat3,
    /// Center-of-mass position in world space.
    pub position: Vec4,
    /// Linear velocity in world space.
    pub linear_velocity: Vec4,
    /// Angular velocity in world space.
    pub angular_velocity: Vec4,
}

impl SolverBody {
    /// Construct a solver body.
    pub fn new(
        inverse_mass: f32,
        inverse_inertia: Vec4,
        position: Vec4,
        linear_velocity: Vec4,
        angular_velocity: Vec4,
    ) -> Self {
        Self {
            inverse_mass,
            inverse_inertia,
            inverse_inertia_world: Mat3::from_diagonal(glam::Vec3::new(
                inverse_inertia.x,
                inverse_inertia.y,
                inverse_inertia.z,
            )),
            position,
            linear_velocity,
            angular_velocity,
        }
    }

    /// Construct a solver body with a full world inverse inertia matrix.
    pub fn new_with_inertia_matrix(
        inverse_mass: f32,
        inverse_inertia_world: Mat3,
        position: Vec4,
        linear_velocity: Vec4,
        angular_velocity: Vec4,
    ) -> Self {
        Self {
            inverse_mass,
            inverse_inertia: Vec4::from_xyz(
                inverse_inertia_world.element_sdk(0, 0),
                inverse_inertia_world.element_sdk(1, 1),
                inverse_inertia_world.element_sdk(2, 2),
            ),
            inverse_inertia_world,
            position,
            linear_velocity,
            angular_velocity,
        }
    }

    /// A non-responsive body (static or keyframed).
    pub fn static_body(position: Vec4) -> Self {
        Self::new(0.0, Vec4::ZERO, position, Vec4::ZERO, Vec4::ZERO)
    }

    /// Whether this body can respond to impulses.
    pub fn is_dynamic(&self) -> bool {
        self.inverse_mass > 0.0
    }

    /// Velocity at a world point: `v + ω × r`.
    pub fn velocity_at(&self, point: Vec4) -> Vec4 {
        self.linear_velocity + self.angular_velocity.cross3(point - self.position)
    }

    /// Apply a world-space impulse at a world point.
    pub fn apply_impulse_at(&mut self, point: Vec4, impulse: Vec4) {
        if self.inverse_mass > 0.0 {
            self.linear_velocity += impulse * self.inverse_mass;
        }
        let r = point - self.position;
        let torque = r.cross3(impulse);
        self.angular_velocity += angular_impulse_vector(self, torque);
    }
}

/// Single-point contact constraint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactConstraint {
    /// Solver index of shape A's body.
    pub body_a: usize,
    /// Solver index of shape B's body.
    pub body_b: usize,
    /// Unit normal from B to A.
    pub normal: Vec4,
    /// Contact point in world space (midway between the surfaces).
    pub point: Vec4,
    /// Penetration depth (positive).
    pub penetration: f32,
    /// Coulomb friction coefficient.
    pub friction: f32,
    /// Restitution velocity offset (`hknpRestitutionModifier`'s
    /// `JacModNormalVel::m_deltaNormalVel` subset, always `<= 0`).
    ///
    /// The solver adds it to the measured normal velocity, so an approaching
    /// contact is resolved with the extra separation speed the modifier
    /// estimated from the previous step's impact velocity. `0` keeps the row
    /// bit-identical to the non-restitution path.
    pub restitution_velocity: f32,
    /// Friction effective-mass multiplier (`hknpContactJacobianUtil::scaleFriction`
    /// subset): `0.25` for manifolds where restitution was applied, otherwise
    /// `1.0`.
    pub friction_scale: f32,
    /// Per-iteration normal impulse increment cap
    /// (`hknpStreamContactJacobian::getClipMaxImpulse`). `f32::MAX` disables
    /// clipping and matches the SDK default material.
    pub max_contact_impulse: f32,
    /// Fraction of the cap applied once an increment is clipped
    /// (`JacHeader::m_clipImpulseFraction`), in `[0, 1]`.
    pub fraction_of_clipped_impulse_to_apply: f32,
    /// Distance from the manifold anchor used by the angular friction
    /// Jacobian (`hknpStreamContactSolver::calcFrictContactRad`). `0` disables
    /// the angular branch even when the solver opt-in is set.
    pub contact_radius: f32,
    /// Previous step's velocity RHS along the first tangent.
    pub friction_rhs_1: f32,
    /// Previous step's velocity RHS along the second tangent.
    pub friction_rhs_2: f32,
    /// Previous step's velocity RHS on the normal angular axis.
    pub friction_rhs_angular: f32,
}

impl ContactConstraint {
    /// Construct a constraint; `normal` is normalized defensively.
    pub fn new(
        body_a: usize,
        body_b: usize,
        normal: Vec4,
        point: Vec4,
        penetration: f32,
        friction: f32,
    ) -> Self {
        let length = normal.length3();
        let normal = if length > 0.0 {
            Vec4::from_xyz(normal.x / length, normal.y / length, normal.z / length)
        } else {
            Vec4::Y
        };
        Self {
            body_a,
            body_b,
            normal,
            point,
            penetration: penetration.max(0.0),
            friction: friction.max(0.0),
            restitution_velocity: 0.0,
            friction_scale: 1.0,
            max_contact_impulse: f32::MAX,
            fraction_of_clipped_impulse_to_apply: 1.0,
            contact_radius: 0.0,
            friction_rhs_1: 0.0,
            friction_rhs_2: 0.0,
            friction_rhs_angular: 0.0,
        }
    }
}

/// Accumulated impulse of one contact row (`hknpContactJacobian` accumulator).
///
/// Persisting these values between steps and feeding them back through
/// [`Solver::solve_with_impulses`] implements warm starting: the solver starts
/// from last step's solution instead of zero, which removes most of the
/// convergence error in stacks.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ContactImpulse {
    /// Accumulated impulse along the contact normal (never negative).
    pub normal: f32,
    /// Accumulated friction impulse along the first tangent.
    pub tangent_1: f32,
    /// Accumulated friction impulse along the second tangent.
    pub tangent_2: f32,
}

impl ContactImpulse {
    /// Whether no impulse has been accumulated yet.
    pub fn is_zero(&self) -> bool {
        self.normal == 0.0 && self.tangent_1 == 0.0 && self.tangent_2 == 0.0
    }

    /// Total accumulated impulse vector given the contact normal.
    pub fn to_vector(&self, normal: Vec4) -> Vec4 {
        let (tangent_1, tangent_2) = contact_tangents(normal);
        normal * self.normal + tangent_1 * self.tangent_1 + tangent_2 * self.tangent_2
    }
}

/// Cross-step velocity RHS of one contact row
/// (`hknpStreamContactSolver::Jac3dFriction::m_*Rhs` subset).
///
/// Values are the previous step's contact-point relative velocities projected
/// on the two tangents and the normal angular axis, scaled by `delta_time`
/// and the continuous friction fraction. Zero keeps the historical RHS-free
/// solver path bit-identical.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct FrictionFeedback {
    pub(crate) tangent_1: f32,
    pub(crate) tangent_2: f32,
    pub(crate) angular: f32,
}

/// Deterministic orthonormal tangent basis of a (unit) contact normal.
///
/// The reference axis is `+X` unless the normal is nearly parallel to it, in
/// which case `+Y` is used, so the basis only depends on the normal and is
/// therefore stable across steps (required for warm starting).
pub fn contact_tangents(normal: Vec4) -> (Vec4, Vec4) {
    let reference = if normal.x.abs() < 0.9 {
        Vec4::X
    } else {
        Vec4::Y
    };
    let tangent_1 = normal.cross3(reference).normalize_or_zero3();
    let tangent_2 = normal.cross3(tangent_1);
    (tangent_1, tangent_2)
}

/// Clamp a pair of tangent impulses to a two-dimensional friction circle.
///
/// Returns the continuous saturation fraction (`min(1, limit / norm)`), which
/// is also the SDK's linear friction multiplier for this subset. Non-finite
/// inputs and non-positive limits produce a zeroed pair and fraction `0`.
pub(crate) fn clamp_tangent_pair_circular(
    limit: f32,
    tangent_1: &mut f32,
    tangent_2: &mut f32,
) -> f32 {
    if !limit.is_finite() || limit <= 0.0 {
        *tangent_1 = 0.0;
        *tangent_2 = 0.0;
        return 0.0;
    }
    let norm_squared = *tangent_1 * *tangent_1 + *tangent_2 * *tangent_2;
    if !norm_squared.is_finite() {
        *tangent_1 = 0.0;
        *tangent_2 = 0.0;
        return 0.0;
    }
    if norm_squared <= limit * limit {
        return 1.0;
    }
    let scale = limit / norm_squared.sqrt();
    *tangent_1 *= scale;
    *tangent_2 *= scale;
    scale
}

/// Opt-in solver branches shared by serial and parallel world paths.
///
/// Public solver entry points always use [`SolveOptions::default`], so adding
/// a new opt-in branch cannot perturb the historical trajectory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SolveOptions {
    /// Clip two tangential impulses by their combined norm.
    pub(crate) circular_cone: bool,
    /// Include the angular Jacobian about the contact normal with SDK-style
    /// linear/angular importance splitting.
    pub(crate) angular_friction: bool,
    /// Subtract the cached velocity RHS from friction projections and export
    /// the next step's RHS from the solved velocities.
    pub(crate) velocity_friction_switch: bool,
    /// Clip each normal impulse increment to the material-derived cap.
    pub(crate) impulse_clipping: bool,
}

/// Lower bound of the SDK's linear/angular friction importance split
/// (`HK_QUADREAL_INV_15`). Exact arithmetic replaces the SDK's approximate
/// division here; no `hknpHalf` quantization is performed.
pub(crate) const ANGULAR_FRICTION_IMPORTANCE_MIN: f32 = 1.0 / 15.0;

/// Inverse effective mass of the angular friction Jacobian about `normal`.
///
/// Mirrors `calcAngularJac` with the SDK default damping of `1.0`:
/// `effMassFactor = damping / contactRadius` and the stored Jacobian effective
/// mass is `effMassFactor / (n·IA⁻¹n + n·IB⁻¹n)`.
pub(crate) fn angular_friction_inv_mass(
    bodies: &[SolverBody],
    body_a: usize,
    body_b: usize,
    normal: Vec4,
    contact_radius: f32,
) -> f32 {
    if !contact_radius.is_finite() || contact_radius <= 0.0 {
        return 0.0;
    }
    let sum = inertia_scalar(&bodies[body_a], normal) + inertia_scalar(&bodies[body_b], normal);
    if !sum.is_finite() || sum <= 1e-12 {
        return 0.0;
    }
    1.0 / (contact_radius * sum)
}

/// Relative angular velocity projected on the contact normal.
pub(crate) fn angular_relative_velocity(
    bodies: &[SolverBody],
    body_a: usize,
    body_b: usize,
    normal: Vec4,
) -> f32 {
    (bodies[body_a].angular_velocity - bodies[body_b].angular_velocity).dot3(normal)
}

/// Multipliers produced by the SDK's friction-circle importance split.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct AngularFrictionMultipliers {
    /// Scale applied to both linear tangent impulses.
    pub(crate) linear: f32,
    /// Scale applied to the angular impulse.
    pub(crate) angular: f32,
    /// Continuous feedback fraction for the next step.
    pub(crate) fraction: f32,
}

/// Inputs of the 3D friction-circle importance split.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct AngularFrictionInput {
    pub(crate) limit: f32,
    pub(crate) linear_velocity_1: f32,
    pub(crate) linear_velocity_2: f32,
    pub(crate) angular_velocity: f32,
    pub(crate) impulse_1: f32,
    pub(crate) impulse_2: f32,
    pub(crate) angular_impulse: f32,
    pub(crate) contact_radius: f32,
}

/// Split an over-limit 3D friction impulse into linear and angular budgets.
///
/// The SDK clamps both relative importances to `[1/15, 1]` and clips each
/// multiplier at `1`. Zero denominators keep the corresponding multiplier at
/// `1` so a pure linear or pure angular contact degenerates predictably.
pub(crate) fn angular_friction_multipliers(
    input: AngularFrictionInput,
) -> AngularFrictionMultipliers {
    let AngularFrictionInput {
        limit,
        linear_velocity_1,
        linear_velocity_2,
        angular_velocity,
        impulse_1,
        impulse_2,
        angular_impulse,
        contact_radius,
    } = input;
    if !limit.is_finite() || limit <= 0.0 {
        return AngularFrictionMultipliers {
            linear: 1.0,
            angular: 1.0,
            fraction: 0.0,
        };
    }
    let impulse_squared =
        impulse_1 * impulse_1 + impulse_2 * impulse_2 + angular_impulse * angular_impulse;
    if !impulse_squared.is_finite() || impulse_squared <= limit * limit {
        return AngularFrictionMultipliers {
            linear: 1.0,
            angular: 1.0,
            fraction: 1.0,
        };
    }

    let linear_velocity_squared =
        (linear_velocity_1 * linear_velocity_1 + linear_velocity_2 * linear_velocity_2) * 0.5;
    let angular_velocity_scaled = angular_velocity * contact_radius;
    let angular_velocity_squared = angular_velocity_scaled * angular_velocity_scaled;
    let relative_linear = if angular_velocity_squared > 1e-12 {
        linear_velocity_squared / angular_velocity_squared
    } else if linear_velocity_squared > 0.0 {
        f32::INFINITY
    } else {
        1.0
    }
    .clamp(ANGULAR_FRICTION_IMPORTANCE_MIN, 1.0);
    let relative_angular = (1.0 - relative_linear).max(ANGULAR_FRICTION_IMPORTANCE_MIN);

    let max_linear = limit * relative_linear;
    let max_angular = limit * relative_angular;
    let linear_norm = (impulse_1 * impulse_1 + impulse_2 * impulse_2).sqrt();
    let linear = if linear_norm > 0.0 && linear_norm.is_finite() {
        (max_linear / linear_norm).min(1.0)
    } else {
        1.0
    };
    let angular = if angular_impulse.abs() > 0.0 && angular_impulse.is_finite() {
        (max_angular / angular_impulse.abs()).min(1.0)
    } else {
        1.0
    };
    AngularFrictionMultipliers {
        linear,
        angular,
        fraction: linear.min(angular),
    }
}

/// Apply a scaled angular friction impulse around the contact normal.
pub(crate) fn apply_angular_friction_impulse(
    bodies: &mut [SolverBody],
    body_a: usize,
    body_b: usize,
    normal: Vec4,
    contact_radius: f32,
    impulse: f32,
) {
    if impulse == 0.0 || contact_radius <= 0.0 {
        return;
    }
    let torque = normal * (impulse * contact_radius);
    let delta_a = angular_impulse_vector(&bodies[body_a], torque);
    let delta_b = angular_impulse_vector(&bodies[body_b], torque);
    bodies[body_a].angular_velocity += delta_a;
    bodies[body_b].angular_velocity -= delta_b;
}

/// Clip one normal impulse increment like
/// `hknpStreamContactSolver::ImpulseClipper::clipAbove`.
///
/// The SDK compares the increment (not the accumulated impulse) against the
/// cap and replaces an exceeding increment with `cap * fraction`. A sentinel
/// `f32::MAX` or a non-positive cap disables clipping, which keeps the default
/// material bit-identical to the historical path.
pub(crate) fn clip_normal_delta(max_impulse: f32, fraction: f32, delta: f32) -> f32 {
    if !max_impulse.is_finite() || max_impulse <= 0.0 || max_impulse >= f32::MAX {
        return delta;
    }
    if delta <= max_impulse {
        return delta;
    }
    let applied = if fraction.is_finite() {
        fraction.clamp(0.0, 1.0)
    } else {
        0.0
    };
    max_impulse * applied
}

/// Solver configuration (`hknpSolverInfo` subset).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolverSettings {
    /// Number of Gauss-Seidel sweeps.
    pub iterations: u32,
    /// Baumgarte penetration-recovery factor (`m_tau` analog).
    pub baumgarte: f32,
    /// Maximum penetration-recovery velocity.
    pub max_recovery_speed: f32,
    /// Default Coulomb friction coefficient.
    pub friction: f32,
    /// Apply the supplied accumulated impulses before the first sweep and keep
    /// them updated afterwards (`hknpSolverInfo::m_warmStarting`).
    pub warm_starting: bool,
}

impl Default for SolverSettings {
    fn default() -> Self {
        Self {
            iterations: 4,
            baumgarte: 0.2,
            max_recovery_speed: 1.0,
            friction: 0.5,
            warm_starting: true,
        }
    }
}

/// Statistics returned by a solve.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SolverStats {
    /// Number of contact constraints processed.
    pub contacts: usize,
    /// Number of sweeps executed.
    pub iterations: u32,
}

/// Sequential-impulse contact solver.
#[derive(Clone, Copy, Debug, Default)]
pub struct Solver {
    settings: SolverSettings,
}

impl Solver {
    /// Construct with the given settings.
    pub fn new(settings: SolverSettings) -> Self {
        Self { settings }
    }

    /// Current settings.
    pub fn settings(&self) -> SolverSettings {
        self.settings
    }

    /// Solve `contacts` in place on `bodies` without warm starting.
    ///
    /// Constraints must reference valid body indices; invalid ones are skipped.
    /// `delta_time` is used for the Baumgarte bias (0 disables recovery).
    pub fn solve(
        &self,
        bodies: &mut [SolverBody],
        contacts: &[ContactConstraint],
        delta_time: f32,
    ) -> SolverStats {
        let mut impulses = vec![ContactImpulse::default(); contacts.len()];
        let indices: Vec<usize> = (0..contacts.len()).collect();
        self.solve_contacts_subset(bodies, contacts, &indices, &mut impulses, delta_time)
    }

    /// Solve all `contacts`, warm starting from (and updating) `impulses`.
    ///
    /// `impulses` is indexed like `contacts`; entries left over from a previous
    /// step are applied before the first sweep. When
    /// [`SolverSettings::warm_starting`] is `false` the incoming impulses are
    /// discarded and the call behaves like [`Solver::solve`].
    pub fn solve_with_impulses(
        &self,
        bodies: &mut [SolverBody],
        contacts: &[ContactConstraint],
        impulses: &mut [ContactImpulse],
        delta_time: f32,
    ) -> SolverStats {
        let indices: Vec<usize> = (0..contacts.len()).collect();
        self.solve_contacts_subset(bodies, contacts, &indices, impulses, delta_time)
    }

    /// Solve only the contacts listed in `subset`, in ascending index order.
    ///
    /// `subset` indices address `contacts`; `impulses` must be at least as long
    /// as `contacts` so warm-start state can be updated in place. The world uses
    /// this to solve one constraint island at a time.
    pub fn solve_contacts_subset(
        &self,
        bodies: &mut [SolverBody],
        contacts: &[ContactConstraint],
        subset: &[usize],
        impulses: &mut [ContactImpulse],
        delta_time: f32,
    ) -> SolverStats {
        self.solve_contacts_subset_inner(
            bodies,
            contacts,
            subset,
            impulses,
            None,
            None,
            delta_time,
            SolveOptions::default(),
        )
    }

    /// Solve contacts and additionally export each row's continuous friction
    /// feedback fraction (`hknpStreamContactSolver::SolveState::m_frictionFraction`
    /// subset). `fractions` is indexed like `contacts`; the value is `0` for a
    /// row with no effective friction and otherwise `min(1, limit / raw)`
    /// against the pre-clamp box-cone impulse.
    #[cfg(test)]
    pub(crate) fn solve_contacts_subset_with_fractions(
        &self,
        bodies: &mut [SolverBody],
        contacts: &[ContactConstraint],
        subset: &[usize],
        impulses: &mut [ContactImpulse],
        fractions: &mut [f32],
        delta_time: f32,
    ) -> SolverStats {
        self.solve_contacts_subset_with_fractions_and_cone(
            bodies, contacts, subset, impulses, fractions, delta_time, false,
        )
    }

    /// Friction-feedback entry with an opt-in two-tangent circular cone.
    ///
    /// `false` delegates to the historical box cone and is bit-identical to
    /// [`Self::solve_contacts_subset_with_fractions`]. `true` clips both
    /// tangential impulses by their combined norm, matching the linear part of
    /// `hknpStreamContactSolver::solve3dFriction` without its angular Jacobian.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn solve_contacts_subset_with_fractions_and_cone(
        &self,
        bodies: &mut [SolverBody],
        contacts: &[ContactConstraint],
        subset: &[usize],
        impulses: &mut [ContactImpulse],
        fractions: &mut [f32],
        delta_time: f32,
        circular_cone: bool,
    ) -> SolverStats {
        self.solve_contacts_subset_with_options(
            bodies,
            contacts,
            subset,
            impulses,
            fractions,
            delta_time,
            SolveOptions {
                circular_cone,
                ..SolveOptions::default()
            },
        )
    }

    /// Friction-feedback entry with explicit opt-in solver branches.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn solve_contacts_subset_with_options(
        &self,
        bodies: &mut [SolverBody],
        contacts: &[ContactConstraint],
        subset: &[usize],
        impulses: &mut [ContactImpulse],
        fractions: &mut [f32],
        delta_time: f32,
        options: SolveOptions,
    ) -> SolverStats {
        debug_assert!(fractions.len() >= contacts.len());
        self.solve_contacts_subset_inner(
            bodies,
            contacts,
            subset,
            impulses,
            Some(fractions),
            None,
            delta_time,
            options,
        )
    }

    /// Solve contacts and additionally export next-step velocity RHS feedback.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn solve_contacts_subset_with_feedback(
        &self,
        bodies: &mut [SolverBody],
        contacts: &[ContactConstraint],
        subset: &[usize],
        impulses: &mut [ContactImpulse],
        fractions: &mut [f32],
        feedbacks: &mut [FrictionFeedback],
        delta_time: f32,
        options: SolveOptions,
    ) -> SolverStats {
        debug_assert!(fractions.len() >= contacts.len());
        debug_assert!(feedbacks.len() >= contacts.len());
        self.solve_contacts_subset_inner(
            bodies,
            contacts,
            subset,
            impulses,
            Some(fractions),
            Some(feedbacks),
            delta_time,
            options,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_contacts_subset_inner(
        &self,
        bodies: &mut [SolverBody],
        contacts: &[ContactConstraint],
        subset: &[usize],
        impulses: &mut [ContactImpulse],
        mut fractions: Option<&mut [f32]>,
        mut feedbacks: Option<&mut [FrictionFeedback]>,
        delta_time: f32,
        options: SolveOptions,
    ) -> SolverStats {
        debug_assert!(delta_time >= 0.0 && delta_time.is_finite());
        debug_assert!(impulses.len() >= contacts.len());
        if let Some(fractions) = &mut fractions {
            fractions.fill(0.0);
        }
        if let Some(feedbacks) = &mut feedbacks {
            feedbacks.fill(FrictionFeedback::default());
        }

        let bias_scale = if delta_time > 0.0 {
            self.settings.baumgarte / delta_time
        } else {
            0.0
        };

        // Warm start: replay last step's impulses, or reset them when disabled.
        for &index in subset {
            let contact = &contacts[index];
            let (Ok(body_a), Ok(body_b)) = (
                body_index(bodies.len(), contact.body_a),
                body_index(bodies.len(), contact.body_b),
            ) else {
                impulses[index] = ContactImpulse::default();
                continue;
            };
            if body_a == body_b {
                impulses[index] = ContactImpulse::default();
                continue;
            }
            if !self.settings.warm_starting {
                impulses[index] = ContactImpulse::default();
                continue;
            }
            let accumulated = impulses[index];
            if !accumulated.is_zero() {
                let impulse = accumulated.to_vector(contact.normal);
                apply_impulses(bodies, body_a, body_b, contact.point, impulse);
            }
        }

        for _ in 0..self.settings.iterations {
            for &index in subset {
                let contact = &contacts[index];
                let (Ok(body_a), Ok(body_b)) = (
                    body_index(bodies.len(), contact.body_a),
                    body_index(bodies.len(), contact.body_b),
                ) else {
                    continue;
                };
                if body_a == body_b {
                    continue;
                }
                let normal = contact.normal;
                let point = contact.point;
                let mut accumulated = impulses[index];

                let relative =
                    velocity_at(bodies, body_a, point) - velocity_at(bodies, body_b, point);
                // Restitution offset (`hknpStreamContactSolver::calcNormalVelDiff`:
                // `velocity = measured + normalVelOffset`); 0 keeps the row
                // bit-identical to the non-restitution path.
                let normal_velocity = normal.dot3(relative) + contact.restitution_velocity;
                let bias = (contact.penetration * bias_scale).min(self.settings.max_recovery_speed);
                // The modifier also reduces the penetration rhs by the
                // restitution amount (`rhs = max(rhs + restitutionVelocity *
                // rhsFactor * dt, 0)`); `settings.baumgarte` stands in for the
                // SDK's `tauDivDamp` factor.
                let bias = (bias + contact.restitution_velocity * self.settings.baumgarte).max(0.0);
                let normal_mass = effective_mass(bodies, body_a, body_b, normal, point);
                if normal_mass <= 1e-12 {
                    continue;
                }

                let lambda = (bias - normal_velocity) / normal_mass;
                let lambda = if options.impulse_clipping {
                    clip_normal_delta(
                        contact.max_contact_impulse,
                        contact.fraction_of_clipped_impulse_to_apply,
                        lambda,
                    )
                } else {
                    lambda
                };
                let next = (accumulated.normal + lambda).max(0.0);
                let delta = next - accumulated.normal;
                accumulated.normal = next;
                if delta != 0.0 {
                    apply_impulses(bodies, body_a, body_b, point, normal * delta);
                }

                // Tangential friction along both basis vectors, clamped by the
                // accumulated normal impulse. The default box cone clamps each
                // axis independently; the opt-in circular cone clips their
                // combined norm.
                let mut friction_fraction = 0.0;
                let mut last_velocity_1 = 0.0f32;
                let mut last_velocity_2 = 0.0f32;
                let mut last_angular_velocity = 0.0f32;
                if contact.friction > 0.0 && next > 0.0 {
                    let (tangent_1, tangent_2) = contact_tangents(normal);
                    let max_friction = contact.friction * next;
                    let mut angular_branch_applied = false;
                    if options.angular_friction && contact.contact_radius > 0.0 {
                        let mass_1 = effective_mass(bodies, body_a, body_b, tangent_1, point)
                            * contact.friction_scale;
                        let mass_2 = effective_mass(bodies, body_a, body_b, tangent_2, point)
                            * contact.friction_scale;
                        let angular_inv_mass = angular_friction_inv_mass(
                            bodies,
                            body_a,
                            body_b,
                            normal,
                            contact.contact_radius,
                        );
                        if mass_1 > 1e-12
                            && mass_2 > 1e-12
                            && angular_inv_mass > 1e-12
                            && max_friction > 0.0
                        {
                            let relative = velocity_at(bodies, body_a, point)
                                - velocity_at(bodies, body_b, point);
                            let (rhs_1, rhs_2, rhs_angular) = if options.velocity_friction_switch {
                                (
                                    contact.friction_rhs_1,
                                    contact.friction_rhs_2,
                                    contact.friction_rhs_angular,
                                )
                            } else {
                                (0.0, 0.0, 0.0)
                            };
                            let velocity_1 = relative.dot3(tangent_1) - rhs_1;
                            let velocity_2 = relative.dot3(tangent_2) - rhs_2;
                            let angular_velocity =
                                angular_relative_velocity(bodies, body_a, body_b, normal)
                                    - rhs_angular;
                            last_velocity_1 = velocity_1;
                            last_velocity_2 = velocity_2;
                            last_angular_velocity = angular_velocity;
                            let impulse_1 = velocity_1 * mass_1;
                            let impulse_2 = velocity_2 * mass_2;
                            let angular_impulse = angular_velocity * angular_inv_mass;
                            let multipliers = angular_friction_multipliers(AngularFrictionInput {
                                limit: max_friction,
                                linear_velocity_1: velocity_1,
                                linear_velocity_2: velocity_2,
                                angular_velocity,
                                impulse_1,
                                impulse_2,
                                angular_impulse,
                                contact_radius: contact.contact_radius,
                            });
                            let previous_1 = accumulated.tangent_1;
                            let previous_2 = accumulated.tangent_2;
                            let clipped_1 = previous_1 - impulse_1 * multipliers.linear;
                            let clipped_2 = previous_2 - impulse_2 * multipliers.linear;
                            accumulated.tangent_1 = clipped_1;
                            accumulated.tangent_2 = clipped_2;
                            let delta_1 = clipped_1 - previous_1;
                            if delta_1 != 0.0 {
                                apply_impulses(bodies, body_a, body_b, point, tangent_1 * delta_1);
                            }
                            let delta_2 = clipped_2 - previous_2;
                            if delta_2 != 0.0 {
                                apply_impulses(bodies, body_a, body_b, point, tangent_2 * delta_2);
                            }
                            apply_angular_friction_impulse(
                                bodies,
                                body_a,
                                body_b,
                                normal,
                                contact.contact_radius,
                                -angular_impulse * multipliers.angular,
                            );
                            friction_fraction = multipliers.fraction;
                            angular_branch_applied = true;
                        }
                    }
                    if !angular_branch_applied && options.circular_cone {
                        // SDK `solve3dFriction` samples both tangential
                        // velocities before applying either impulse. Without
                        // the angular opt-in the Jacobian remains linear-only.
                        let relative =
                            velocity_at(bodies, body_a, point) - velocity_at(bodies, body_b, point);
                        let rhs = if options.velocity_friction_switch {
                            [contact.friction_rhs_1, contact.friction_rhs_2]
                        } else {
                            [0.0, 0.0]
                        };
                        let previous = [accumulated.tangent_1, accumulated.tangent_2];
                        let mut raw = previous;
                        for (index, (slot, tangent)) in
                            raw.iter_mut().zip([tangent_1, tangent_2]).enumerate()
                        {
                            // `scaleFriction(jac, 0.25, 0.0)`: friction
                            // effective mass is scaled when restitution was
                            // applied (the rhs factor is already zero here).
                            let tangent_mass =
                                effective_mass(bodies, body_a, body_b, tangent, point)
                                    * contact.friction_scale;
                            let velocity = relative.dot3(tangent) - rhs[index];
                            if index == 0 {
                                last_velocity_1 = velocity;
                            } else {
                                last_velocity_2 = velocity;
                            }
                            if tangent_mass > 1e-12 {
                                *slot = previous[index] - velocity / tangent_mass;
                            }
                        }
                        let mut clipped = raw;
                        let (first, second) = clipped.split_at_mut(1);
                        friction_fraction = clamp_tangent_pair_circular(
                            max_friction,
                            &mut first[0],
                            &mut second[0],
                        );
                        accumulated.tangent_1 = clipped[0];
                        accumulated.tangent_2 = clipped[1];
                        let delta_1 = clipped[0] - previous[0];
                        if delta_1 != 0.0 {
                            apply_impulses(bodies, body_a, body_b, point, tangent_1 * delta_1);
                        }
                        let delta_2 = clipped[1] - previous[1];
                        if delta_2 != 0.0 {
                            apply_impulses(bodies, body_a, body_b, point, tangent_2 * delta_2);
                        }
                    } else if !angular_branch_applied {
                        let mut raw_max = 0.0f32;
                        let mut raw_finite = true;
                        for (axis, (slot, tangent)) in [
                            (&mut accumulated.tangent_1, tangent_1),
                            (&mut accumulated.tangent_2, tangent_2),
                        ]
                        .into_iter()
                        .enumerate()
                        {
                            // `scaleFriction(jac, 0.25, 0.0)`: the friction
                            // effective mass is scaled when restitution was
                            // applied (the rhs factor is already zero in this
                            // solver).
                            let tangent_mass =
                                effective_mass(bodies, body_a, body_b, tangent, point)
                                    * contact.friction_scale;
                            let relative = velocity_at(bodies, body_a, point)
                                - velocity_at(bodies, body_b, point);
                            let rhs = if options.velocity_friction_switch {
                                if axis == 0 {
                                    contact.friction_rhs_1
                                } else {
                                    contact.friction_rhs_2
                                }
                            } else {
                                0.0
                            };
                            let velocity = relative.dot3(tangent) - rhs;
                            if axis == 0 {
                                last_velocity_1 = velocity;
                            } else {
                                last_velocity_2 = velocity;
                            }
                            if tangent_mass <= 1e-12 {
                                continue;
                            }
                            let previous = *slot;
                            let raw = previous - velocity / tangent_mass;
                            let next = raw.clamp(-max_friction, max_friction);
                            if raw.is_finite() {
                                raw_max = raw_max.max(raw.abs());
                            } else {
                                raw_finite = false;
                            }
                            let delta = next - previous;
                            *slot = next;
                            if delta != 0.0 {
                                apply_impulses(bodies, body_a, body_b, point, tangent * delta);
                            }
                        }
                        friction_fraction = if max_friction <= 0.0 || !raw_finite {
                            0.0
                        } else if raw_max <= max_friction {
                            1.0
                        } else {
                            (max_friction / raw_max).clamp(0.0, 1.0)
                        };
                    }
                }
                if let Some(fractions) = &mut fractions {
                    fractions[index] = friction_fraction;
                }
                if let Some(feedbacks) = &mut feedbacks {
                    let scale = if options.velocity_friction_switch {
                        delta_time * friction_fraction
                    } else {
                        0.0
                    };
                    // SDK `m_frictionRhsFactor` is negative, so the exported
                    // RHS is the negated previous relative velocity. The
                    // solver subtracts it, which increases the corrective
                    // impulse and promotes sticking.
                    feedbacks[index] = FrictionFeedback {
                        tangent_1: -last_velocity_1 * scale,
                        tangent_2: -last_velocity_2 * scale,
                        angular: -last_angular_velocity * scale,
                    };
                }

                impulses[index] = accumulated;
            }
        }

        SolverStats {
            contacts: contacts.len(),
            iterations: self.settings.iterations,
        }
    }
}

fn body_index(length: usize, index: usize) -> Result<usize, ()> {
    if index < length { Ok(index) } else { Err(()) }
}

fn velocity_at(bodies: &[SolverBody], index: usize, point: Vec4) -> Vec4 {
    bodies[index].velocity_at(point)
}

fn apply_impulses(
    bodies: &mut [SolverBody],
    body_a: usize,
    body_b: usize,
    point: Vec4,
    impulse: Vec4,
) {
    bodies[body_a].apply_impulse_at(point, impulse);
    bodies[body_b].apply_impulse_at(point, -impulse);
}

/// Effective inverse mass along `direction` at `point`:
/// `1/mA + 1/mB + n·((IA^-1 (rA×n))×rA) + n·((IB^-1 (rB×n))×rB)`.
fn effective_mass(
    bodies: &[SolverBody],
    body_a: usize,
    body_b: usize,
    direction: Vec4,
    point: Vec4,
) -> f32 {
    let body_a = &bodies[body_a];
    let body_b = &bodies[body_b];
    body_a.inverse_mass
        + body_b.inverse_mass
        + angular_mass(body_a, direction, point)
        + angular_mass(body_b, direction, point)
}

pub(crate) fn angular_mass(body: &SolverBody, direction: Vec4, point: Vec4) -> f32 {
    if body.inverse_inertia == Vec4::ZERO && body.inverse_inertia_world == Mat3::ZERO {
        return 0.0;
    }
    let r = point - body.position;
    let torque = r.cross3(direction);
    let angular = angular_impulse_vector(body, torque);
    angular.cross3(r).dot3(direction)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ground_and_falling() -> (Vec<SolverBody>, ContactConstraint) {
        let bodies = vec![
            SolverBody::new(
                1.0,
                Vec4::ZERO,
                Vec4::from_xyz(0.0, 1.0, 0.0),
                Vec4::from_xyz(0.0, -1.0, 0.0),
                Vec4::ZERO,
            ),
            SolverBody::static_body(Vec4::ZERO),
        ];
        let contact =
            ContactConstraint::new(0, 1, Vec4::Y, Vec4::from_xyz(0.0, 0.5, 0.0), 0.1, 0.5);
        (bodies, contact)
    }

    #[test]
    fn contact_tangents_are_orthonormal() {
        for normal in [
            Vec4::Y,
            Vec4::X,
            Vec4::from_xyz(0.3, -0.8, 0.5).normalize_or_zero3(),
        ] {
            let (tangent_1, tangent_2) = contact_tangents(normal);
            assert!((tangent_1.length3() - 1.0).abs() < 1e-5);
            assert!((tangent_2.length3() - 1.0).abs() < 1e-5);
            assert!(tangent_1.dot3(normal).abs() < 1e-5);
            assert!(tangent_2.dot3(normal).abs() < 1e-5);
            assert!(tangent_1.dot3(tangent_2).abs() < 1e-5);
            // Deterministic: the same normal always maps to the same basis.
            assert_eq!(contact_tangents(normal), (tangent_1, tangent_2));
        }
    }

    #[test]
    fn continuous_friction_fraction_tracks_box_cone_saturation() {
        let solver = Solver::default();
        let indices = [0usize];

        // A resting contact with no tangential demand is unsaturated.
        let (mut bodies, contact) = ground_and_falling();
        let mut impulses = vec![ContactImpulse::default(); 1];
        let mut fractions = vec![-1.0; 1];
        solver.solve_contacts_subset_with_fractions(
            &mut bodies,
            &[contact],
            &indices,
            &mut impulses,
            &mut fractions,
            1.0 / 60.0,
        );
        assert_eq!(fractions[0], 1.0);

        // A large tangential velocity clips the box cone; the exported
        // fraction is the clipping ratio, not a binary saturated flag.
        let (mut bodies, mut contact) = ground_and_falling();
        bodies[0].linear_velocity = Vec4::from_xyz(1.0, -1.0, 0.0);
        contact.friction = 0.1;
        let mut impulses = vec![ContactImpulse::default(); 1];
        let mut fractions = vec![-1.0; 1];
        solver.solve_contacts_subset_with_fractions(
            &mut bodies,
            &[contact],
            &indices,
            &mut impulses,
            &mut fractions,
            1.0 / 60.0,
        );
        assert!(
            fractions[0] > 0.0 && fractions[0] < 1.0,
            "fraction {}",
            fractions[0]
        );
        let limit = contact.friction * impulses[0].normal;
        assert!(impulses[0].tangent_1.abs() <= limit);
        assert!(impulses[0].tangent_2.abs() <= limit);

        // No friction coefficient means no feedback extra.
        let (mut bodies, mut contact) = ground_and_falling();
        bodies[0].linear_velocity = Vec4::from_xyz(1.0, -1.0, 0.0);
        contact.friction = 0.0;
        let mut impulses = vec![ContactImpulse::default(); 1];
        let mut fractions = vec![-1.0; 1];
        solver.solve_contacts_subset_with_fractions(
            &mut bodies,
            &[contact],
            &indices,
            &mut impulses,
            &mut fractions,
            1.0 / 60.0,
        );
        assert_eq!(fractions[0], 0.0);
    }

    #[test]
    fn continuous_friction_fraction_is_produced_without_warm_starting() {
        let solver = Solver::new(SolverSettings {
            warm_starting: false,
            ..SolverSettings::default()
        });
        let (mut bodies, mut contact) = ground_and_falling();
        bodies[0].linear_velocity = Vec4::from_xyz(1.0, -1.0, 0.0);
        contact.friction = 0.1;
        let mut impulses = vec![ContactImpulse::default(); 1];
        let mut fractions = vec![-1.0; 1];
        solver.solve_contacts_subset_with_fractions(
            &mut bodies,
            &[contact],
            &[0],
            &mut impulses,
            &mut fractions,
            1.0 / 60.0,
        );
        assert!(fractions[0] > 0.0 && fractions[0] < 1.0);
    }

    #[test]
    fn warm_start_impulses_are_reused() {
        // Resting contact: no penetration, approaching at the per-step gravity
        // delta so the required impulse is 0.1 N·s.
        let mut bodies = vec![
            SolverBody::new(
                1.0,
                Vec4::ZERO,
                Vec4::from_xyz(0.0, 1.0, 0.0),
                Vec4::from_xyz(0.0, -0.1, 0.0),
                Vec4::ZERO,
            ),
            SolverBody::static_body(Vec4::ZERO),
        ];
        let contact =
            ContactConstraint::new(0, 1, Vec4::Y, Vec4::from_xyz(0.0, 0.5, 0.0), 0.0, 0.0);
        let solver = Solver::default();
        let mut impulses = vec![ContactImpulse::default(); 1];
        solver.solve_with_impulses(&mut bodies, &[contact], &mut impulses, 1.0 / 60.0);
        assert!((impulses[0].normal - 0.1).abs() < 1e-4);

        // Next step: gravity adds the same velocity again. Warm starting must
        // reuse the cached impulse and need no extra correction.
        bodies[0].linear_velocity = Vec4::from_xyz(0.0, -0.1, 0.0);
        solver.solve_with_impulses(&mut bodies, &[contact], &mut impulses, 1.0 / 60.0);
        assert!((impulses[0].normal - 0.1).abs() < 1e-4);
        assert!(
            bodies[0].linear_velocity.y.abs() < 1e-4,
            "vy {}",
            bodies[0].linear_velocity.y
        );
    }

    #[test]
    fn warm_starting_disabled_discards_impulses() {
        let mut bodies = vec![
            SolverBody::new(
                1.0,
                Vec4::ZERO,
                Vec4::from_xyz(0.0, 1.0, 0.0),
                Vec4::from_xyz(0.0, -0.1, 0.0),
                Vec4::ZERO,
            ),
            SolverBody::static_body(Vec4::ZERO),
        ];
        let contact =
            ContactConstraint::new(0, 1, Vec4::Y, Vec4::from_xyz(0.0, 0.5, 0.0), 0.0, 0.0);
        let mut solver = Solver::default();
        solver.settings.warm_starting = false;
        let mut impulses = vec![ContactImpulse {
            normal: 100.0,
            tangent_1: 0.0,
            tangent_2: 0.0,
        }];
        solver.solve_with_impulses(&mut bodies, &[contact], &mut impulses, 1.0 / 60.0);
        // The bogus 100 N·s warm-start impulse must not have been applied.
        assert!(
            (impulses[0].normal - 0.1).abs() < 1e-4,
            "impulse {}",
            impulses[0].normal
        );
        assert!(bodies[0].linear_velocity.y.abs() < 1e-4);
    }

    #[test]
    fn subset_solve_leaves_other_contacts_untouched() {
        let mut bodies = vec![
            SolverBody::new(
                1.0,
                Vec4::ZERO,
                Vec4::from_xyz(0.0, 1.0, 0.0),
                Vec4::from_xyz(0.0, -1.0, 0.0),
                Vec4::ZERO,
            ),
            SolverBody::static_body(Vec4::ZERO),
            SolverBody::new(
                1.0,
                Vec4::ZERO,
                Vec4::from_xyz(5.0, 1.0, 0.0),
                Vec4::from_xyz(0.0, -1.0, 0.0),
                Vec4::ZERO,
            ),
            SolverBody::static_body(Vec4::from_xyz(5.0, 0.0, 0.0)),
        ];
        let contacts = [
            ContactConstraint::new(0, 1, Vec4::Y, Vec4::from_xyz(0.0, 0.5, 0.0), 0.1, 0.5),
            ContactConstraint::new(2, 3, Vec4::Y, Vec4::from_xyz(5.0, 0.5, 0.0), 0.1, 0.5),
        ];
        let mut impulses = vec![ContactImpulse::default(); 2];
        let stats = Solver::default().solve_contacts_subset(
            &mut bodies,
            &contacts,
            &[1],
            &mut impulses,
            1.0 / 60.0,
        );
        assert_eq!(stats.contacts, 2);
        assert_eq!(bodies[0].linear_velocity.y, -1.0);
        assert!(bodies[2].linear_velocity.y >= -1e-3);
        assert_eq!(impulses[0], ContactImpulse::default());
        assert!(impulses[1].normal > 0.0);
    }

    #[test]
    fn friction_impulses_stay_inside_the_cone() {
        let mut bodies = vec![
            SolverBody::new(
                1.0,
                Vec4::ZERO,
                Vec4::from_xyz(0.0, 1.0, 0.0),
                Vec4::from_xyz(10.0, -5.0, 3.0),
                Vec4::ZERO,
            ),
            SolverBody::static_body(Vec4::ZERO),
        ];
        let contact =
            ContactConstraint::new(0, 1, Vec4::Y, Vec4::from_xyz(0.0, 0.5, 0.0), 0.1, 0.5);
        let mut impulses = vec![ContactImpulse::default(); 1];
        Solver::default().solve_with_impulses(&mut bodies, &[contact], &mut impulses, 1.0 / 60.0);
        let impulse = impulses[0];
        let limit = 0.5 * impulse.normal;
        assert!(impulse.tangent_1.abs() <= limit + 1e-5);
        assert!(impulse.tangent_2.abs() <= limit + 1e-5);
    }

    #[test]
    fn normal_impulse_stops_falling_body() {
        let (mut bodies, contact) = ground_and_falling();
        let stats = Solver::default().solve(&mut bodies, &[contact], 1.0 / 60.0);
        assert_eq!(stats.contacts, 1);
        assert_eq!(stats.iterations, 4);
        assert!(
            bodies[0].linear_velocity.y >= -1e-3,
            "vy {}",
            bodies[0].linear_velocity.y
        );
        assert_eq!(bodies[1].linear_velocity, Vec4::ZERO);
    }

    #[test]
    fn dynamic_dynamic_relative_velocity_is_separated() {
        let mut bodies = vec![
            SolverBody::new(
                1.0,
                Vec4::ZERO,
                Vec4::from_xyz(0.0, 0.0, 0.0),
                Vec4::from_xyz(0.0, -1.0, 0.0),
                Vec4::ZERO,
            ),
            SolverBody::new(
                1.0,
                Vec4::ZERO,
                Vec4::from_xyz(0.0, 1.0, 0.0),
                Vec4::from_xyz(0.0, 1.0, 0.0),
                Vec4::ZERO,
            ),
        ];
        let contact =
            ContactConstraint::new(0, 1, Vec4::Y, Vec4::from_xyz(0.0, 0.5, 0.0), 0.02, 0.0);
        Solver::default().solve(&mut bodies, &[contact], 1.0 / 60.0);
        let relative = (bodies[0].linear_velocity - bodies[1].linear_velocity).dot3(Vec4::Y);
        assert!(relative >= -1e-3, "relative normal velocity {relative}");
    }

    #[test]
    fn friction_reduces_tangential_velocity() {
        let mut bodies = vec![
            SolverBody::new(
                1.0,
                Vec4::ZERO,
                Vec4::from_xyz(0.0, 1.0, 0.0),
                Vec4::from_xyz(3.0, -1.0, 0.0),
                Vec4::ZERO,
            ),
            SolverBody::static_body(Vec4::ZERO),
        ];
        let contact =
            ContactConstraint::new(0, 1, Vec4::Y, Vec4::from_xyz(0.0, 0.5, 0.0), 0.1, 0.5);
        Solver::default().solve(&mut bodies, &[contact], 1.0 / 60.0);
        assert!(bodies[0].linear_velocity.x.abs() < 3.0);
        assert!(bodies[0].linear_velocity.y >= -1e-3);
    }

    #[test]
    fn non_dynamic_pair_is_unchanged() {
        let mut bodies = vec![
            SolverBody::static_body(Vec4::from_xyz(0.0, 1.0, 0.0)),
            SolverBody::static_body(Vec4::ZERO),
        ];
        let contact =
            ContactConstraint::new(0, 1, Vec4::Y, Vec4::from_xyz(0.0, 0.5, 0.0), 0.1, 0.5);
        Solver::default().solve(&mut bodies, &[contact], 1.0 / 60.0);
        assert_eq!(bodies[0].linear_velocity, Vec4::ZERO);
        assert_eq!(bodies[1].linear_velocity, Vec4::ZERO);
    }

    #[test]
    fn invalid_indices_are_ignored() {
        let mut bodies = vec![SolverBody::new(
            1.0,
            Vec4::ZERO,
            Vec4::ZERO,
            Vec4::X,
            Vec4::ZERO,
        )];
        let contact = ContactConstraint::new(0, 99, Vec4::Y, Vec4::ZERO, 0.1, 0.5);
        Solver::default().solve(&mut bodies, &[contact], 1.0 / 60.0);
        assert_eq!(bodies[0].linear_velocity, Vec4::X);
    }

    #[test]
    fn circular_cone_helper_clips_combined_norm() {
        let mut tangent_1 = 3.0f32;
        let mut tangent_2 = 4.0f32;
        let fraction = clamp_tangent_pair_circular(2.5, &mut tangent_1, &mut tangent_2);
        assert!((fraction - 0.5).abs() < 1e-6, "fraction {}", fraction);
        let norm = (tangent_1 * tangent_1 + tangent_2 * tangent_2).sqrt();
        assert!(norm <= 2.5 + 1e-6, "norm {}", norm);

        let mut unsaturated_1 = 1.0f32;
        let mut unsaturated_2 = 1.0f32;
        assert_eq!(
            clamp_tangent_pair_circular(2.0, &mut unsaturated_1, &mut unsaturated_2),
            1.0
        );
        assert_eq!((unsaturated_1, unsaturated_2), (1.0, 1.0));

        let mut zeroed_1 = 1.0f32;
        let mut zeroed_2 = 1.0f32;
        assert_eq!(
            clamp_tangent_pair_circular(0.0, &mut zeroed_1, &mut zeroed_2),
            0.0
        );
        assert_eq!((zeroed_1, zeroed_2), (0.0, 0.0));
    }

    #[test]
    fn circular_cone_clips_diagonal_friction_impulses() {
        let solver = Solver::default();
        let (mut bodies, mut contact) = ground_and_falling();
        bodies[0].linear_velocity = Vec4::from_xyz(1.0, -1.0, 1.0);
        contact.friction = 0.1;
        let mut impulses = vec![ContactImpulse::default(); 1];
        let mut fractions = vec![-1.0; 1];
        solver.solve_contacts_subset_with_fractions_and_cone(
            &mut bodies,
            &[contact],
            &[0],
            &mut impulses,
            &mut fractions,
            1.0 / 60.0,
            true,
        );
        let limit = contact.friction * impulses[0].normal;
        let norm = (impulses[0].tangent_1 * impulses[0].tangent_1
            + impulses[0].tangent_2 * impulses[0].tangent_2)
            .sqrt();
        assert!(norm <= limit + 1e-5, "norm {} limit {}", norm, limit);
        assert!((0.0..=1.0).contains(&fractions[0]));
    }

    #[test]
    fn circular_cone_disabled_matches_box_path_bitwise() {
        let solver = Solver::default();
        let (mut box_bodies, mut contact) = ground_and_falling();
        box_bodies[0].linear_velocity = Vec4::from_xyz(1.0, -1.0, 1.0);
        contact.friction = 0.1;
        let mut box_impulses = vec![ContactImpulse::default(); 1];
        let mut box_fractions = vec![-1.0; 1];
        solver.solve_contacts_subset_with_fractions(
            &mut box_bodies,
            &[contact],
            &[0],
            &mut box_impulses,
            &mut box_fractions,
            1.0 / 60.0,
        );

        let (mut cone_bodies, mut cone_contact) = ground_and_falling();
        cone_bodies[0].linear_velocity = Vec4::from_xyz(1.0, -1.0, 1.0);
        cone_contact.friction = 0.1;
        let mut cone_impulses = vec![ContactImpulse::default(); 1];
        let mut cone_fractions = vec![-1.0; 1];
        solver.solve_contacts_subset_with_fractions_and_cone(
            &mut cone_bodies,
            &[cone_contact],
            &[0],
            &mut cone_impulses,
            &mut cone_fractions,
            1.0 / 60.0,
            false,
        );

        assert_eq!(box_impulses, cone_impulses);
        assert_eq!(box_fractions, cone_fractions);
        assert_eq!(box_bodies, cone_bodies);
    }

    #[test]
    fn clip_normal_delta_helper_matches_sdk_select_semantics() {
        assert_eq!(clip_normal_delta(f32::MAX, 1.0, 2.5), 2.5);
        assert_eq!(clip_normal_delta(1.0, 1.0, 0.5), 0.5);
        assert_eq!(clip_normal_delta(1.0, 1.0, 2.5), 1.0);
        assert_eq!(clip_normal_delta(1.0, 0.0, 2.5), 0.0);
        assert_eq!(clip_normal_delta(1.0, 0.25, 2.5), 0.25);
        assert_eq!(clip_normal_delta(f32::NAN, 1.0, 2.5), 2.5);
        assert_eq!(clip_normal_delta(0.0, 1.0, 2.5), 2.5);
        assert_eq!(clip_normal_delta(-1.0, 1.0, 2.5), 2.5);
        assert_eq!(clip_normal_delta(1.0, f32::NAN, 2.5), 0.0);
    }

    #[test]
    fn impulse_clipping_caps_each_normal_increment() {
        let solver = Solver::default();
        let (mut bodies, mut contact) = ground_and_falling();
        contact.max_contact_impulse = 0.01;
        contact.fraction_of_clipped_impulse_to_apply = 1.0;
        let mut impulses = vec![ContactImpulse::default(); 1];
        let mut fractions = vec![-1.0; 1];
        solver.solve_contacts_subset_with_options(
            &mut bodies,
            &[contact],
            &[0],
            &mut impulses,
            &mut fractions,
            1.0 / 60.0,
            SolveOptions {
                impulse_clipping: true,
                ..SolveOptions::default()
            },
        );
        assert!(impulses[0].normal <= 0.04 + 1e-6, "{}", impulses[0].normal);
        assert!(bodies[0].linear_velocity.y < -0.5);
    }

    #[test]
    fn impulse_clipping_disabled_matches_legacy_bitwise() {
        let solver = Solver::default();
        let (mut legacy_bodies, legacy_contact) = ground_and_falling();
        let mut legacy_impulses = vec![ContactImpulse::default(); 1];
        let mut legacy_fractions = vec![-1.0; 1];
        solver.solve_contacts_subset_with_options(
            &mut legacy_bodies,
            &[legacy_contact],
            &[0],
            &mut legacy_impulses,
            &mut legacy_fractions,
            1.0 / 60.0,
            SolveOptions::default(),
        );

        let (mut capped_bodies, mut capped_contact) = ground_and_falling();
        capped_contact.max_contact_impulse = 0.01;
        capped_contact.fraction_of_clipped_impulse_to_apply = 0.0;
        let mut capped_impulses = vec![ContactImpulse::default(); 1];
        let mut capped_fractions = vec![-1.0; 1];
        solver.solve_contacts_subset_with_options(
            &mut capped_bodies,
            &[capped_contact],
            &[0],
            &mut capped_impulses,
            &mut capped_fractions,
            1.0 / 60.0,
            SolveOptions::default(),
        );
        assert_eq!(legacy_impulses, capped_impulses);
        assert_eq!(legacy_fractions, capped_fractions);
        assert_eq!(legacy_bodies, capped_bodies);

        let (mut sentinel_bodies, sentinel_contact) = ground_and_falling();
        let mut sentinel_impulses = vec![ContactImpulse::default(); 1];
        let mut sentinel_fractions = vec![-1.0; 1];
        solver.solve_contacts_subset_with_options(
            &mut sentinel_bodies,
            &[sentinel_contact],
            &[0],
            &mut sentinel_impulses,
            &mut sentinel_fractions,
            1.0 / 60.0,
            SolveOptions {
                impulse_clipping: true,
                ..SolveOptions::default()
            },
        );
        assert_eq!(legacy_impulses, sentinel_impulses);
        assert_eq!(legacy_fractions, sentinel_fractions);
        assert_eq!(legacy_bodies, sentinel_bodies);
    }

    fn spinning_bodies() -> (Vec<SolverBody>, ContactConstraint) {
        let bodies = vec![
            SolverBody::new(
                1.0,
                Vec4::from_xyz(1.0, 1.0, 1.0),
                Vec4::from_xyz(0.0, 1.0, 0.0),
                Vec4::from_xyz(1.0, -1.0, 0.0),
                Vec4::from_xyz(0.0, 5.0, 0.0),
            ),
            SolverBody::static_body(Vec4::ZERO),
        ];
        let mut contact =
            ContactConstraint::new(0, 1, Vec4::Y, Vec4::from_xyz(0.0, 0.5, 0.0), 0.1, 0.5);
        contact.contact_radius = 0.5;
        (bodies, contact)
    }

    #[test]
    fn angular_friction_multipliers_split_an_over_limit_impulse() {
        let multipliers = angular_friction_multipliers(AngularFrictionInput {
            limit: 1.0,
            linear_velocity_1: 1.0,
            linear_velocity_2: 0.0,
            angular_velocity: 2.0,
            impulse_1: 0.6,
            impulse_2: 0.0,
            angular_impulse: 0.8,
            contact_radius: 0.5,
        });
        assert!(multipliers.linear > 0.0 && multipliers.linear <= 1.0);
        assert!(multipliers.angular > 0.0 && multipliers.angular <= 1.0);
        assert!(multipliers.fraction <= multipliers.linear);
        assert!(multipliers.fraction <= multipliers.angular);
    }

    #[test]
    fn angular_friction_multipliers_keep_unsaturated_fraction_at_one() {
        let multipliers = angular_friction_multipliers(AngularFrictionInput {
            limit: 10.0,
            linear_velocity_1: 1.0,
            linear_velocity_2: 0.0,
            angular_velocity: 1.0,
            impulse_1: 0.1,
            impulse_2: 0.1,
            angular_impulse: 0.1,
            contact_radius: 0.5,
        });
        assert_eq!(multipliers.linear, 1.0);
        assert_eq!(multipliers.angular, 1.0);
        assert_eq!(multipliers.fraction, 1.0);
    }

    #[test]
    fn angular_friction_disabled_matches_legacy_bitwise() {
        let solver = Solver::default();
        let (mut legacy_bodies, legacy_contact) = spinning_bodies();
        let mut legacy_impulses = vec![ContactImpulse::default(); 1];
        let mut legacy_fractions = vec![-1.0; 1];
        solver.solve_contacts_subset_with_options(
            &mut legacy_bodies,
            &[legacy_contact],
            &[0],
            &mut legacy_impulses,
            &mut legacy_fractions,
            1.0 / 60.0,
            SolveOptions::default(),
        );

        let (mut plain_bodies, plain_contact) = spinning_bodies();
        let mut plain_impulses = vec![ContactImpulse::default(); 1];
        let mut plain_fractions = vec![-1.0; 1];
        solver.solve_contacts_subset_with_options(
            &mut plain_bodies,
            &[plain_contact],
            &[0],
            &mut plain_impulses,
            &mut plain_fractions,
            1.0 / 60.0,
            SolveOptions {
                angular_friction: false,
                ..SolveOptions::default()
            },
        );
        assert_eq!(legacy_impulses, plain_impulses);
        assert_eq!(legacy_fractions, plain_fractions);
        assert_eq!(legacy_bodies, plain_bodies);
    }

    #[test]
    fn angular_friction_reduces_spin_and_slide() {
        let solver = Solver::default();
        let (mut legacy_bodies, legacy_contact) = spinning_bodies();
        let mut legacy_impulses = vec![ContactImpulse::default(); 1];
        let mut legacy_fractions = vec![-1.0; 1];
        solver.solve_contacts_subset_with_options(
            &mut legacy_bodies,
            &[legacy_contact],
            &[0],
            &mut legacy_impulses,
            &mut legacy_fractions,
            1.0 / 60.0,
            SolveOptions::default(),
        );

        let (mut angular_bodies, angular_contact) = spinning_bodies();
        let mut angular_impulses = vec![ContactImpulse::default(); 1];
        let mut angular_fractions = vec![-1.0; 1];
        solver.solve_contacts_subset_with_options(
            &mut angular_bodies,
            &[angular_contact],
            &[0],
            &mut angular_impulses,
            &mut angular_fractions,
            1.0 / 60.0,
            SolveOptions {
                angular_friction: true,
                circular_cone: true,
                ..SolveOptions::default()
            },
        );
        assert!(angular_bodies[0].angular_velocity.y < legacy_bodies[0].angular_velocity.y);
        assert!(angular_fractions[0] < 1.0);
    }

    fn solve_with_rhs(
        enabled: bool,
        rhs: f32,
    ) -> (
        Vec<ContactImpulse>,
        Vec<SolverBody>,
        Vec<f32>,
        Vec<FrictionFeedback>,
    ) {
        let solver = Solver::default();
        let (mut bodies, mut contact) = ground_and_falling();
        bodies[0].linear_velocity = Vec4::from_xyz(1.0, -1.0, 0.0);
        contact.friction = 0.2;
        contact.friction_rhs_1 = rhs;
        let mut impulses = vec![ContactImpulse::default(); 1];
        let mut fractions = vec![-1.0; 1];
        let mut feedbacks = vec![FrictionFeedback::default(); 1];
        solver.solve_contacts_subset_with_feedback(
            &mut bodies,
            &[contact],
            &[0],
            &mut impulses,
            &mut fractions,
            &mut feedbacks,
            1.0 / 60.0,
            SolveOptions {
                velocity_friction_switch: enabled,
                ..SolveOptions::default()
            },
        );
        (impulses, bodies, fractions, feedbacks)
    }

    #[test]
    fn velocity_friction_feedback_is_exported_from_solved_velocities() {
        let (_, _, fractions, feedbacks) = solve_with_rhs(true, 0.0);
        assert!(fractions[0] > 0.0);
        assert!(
            feedbacks[0].tangent_1.abs() + feedbacks[0].tangent_2.abs() > 0.0,
            "expected nonzero exported RHS, got {feedbacks:?}"
        );
    }

    #[test]
    fn velocity_friction_rhs_changes_the_solve_only_when_enabled() {
        let (off_impulses, off_bodies, _, _) = solve_with_rhs(false, 1.0);
        let (on_impulses, on_bodies, _, _) = solve_with_rhs(true, 1.0);
        assert_ne!(off_impulses, on_impulses);
        assert_ne!(off_bodies, on_bodies);
    }

    #[test]
    fn velocity_friction_rhs_is_ignored_when_disabled() {
        let (zero_impulses, zero_bodies, zero_fractions, mut zero_feedbacks) =
            solve_with_rhs(false, 0.0);
        let (rhs_impulses, rhs_bodies, rhs_fractions, rhs_feedbacks) = solve_with_rhs(false, 5.0);
        assert_eq!(zero_impulses, rhs_impulses);
        assert_eq!(zero_bodies, rhs_bodies);
        assert_eq!(zero_fractions, rhs_fractions);
        // The exporter still fills the slice, but with zeros: the opt-in is off.
        zero_feedbacks.fill(FrictionFeedback::default());
        assert_eq!(zero_feedbacks, rhs_feedbacks);
    }
}
