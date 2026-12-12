//! Joint constraints solved with sequential impulses.
//!
//! Subset of `original/Physics/Source/Physics/Physics/Dynamics/Constraint/Data/`
//! as solver-level constraints (migration follow-up to Phase 8, README §4):
//! ball-and-socket, hinge, fixed, ragdoll (cone/twist + optional plane),
//! 6DOF limits (distance/twist/swing + optional per-axis translations),
//! prismatic, spring, point-to-plane and wheel.
//!
//! Unlike the SDK's constraint-atom system, these joints are solved directly
//! from world-space data computed by the world each step: pivots and axes are
//! already transformed, and orientation errors are supplied as world-space
//! axis-angle vectors. The solver applies plain sequential impulses:
//!
//! * **Linear** (all joints): the two pivots are pulled together along the
//!   world `X`/`Y`/`Z` axes with a Baumgarte position bias derived from the
//!   current pivot separation.
//! * **Angular** ([`HingeJoint`]): the two hinge axes are kept aligned by
//!   constraining relative angular velocity about two axes perpendicular to
//!   the hinge, biased by the current axis misalignment.
//! * **Angular** ([`FixedJoint`]): relative angular velocity is zeroed about
//!   the world axes, biased by the supplied orientation-error vector.
//! * **Hinge limits** ([`HingeJoint::limits`]): a unilateral constraint that
//!   only pushes the relative angular velocity back when the hinge angle is
//!   outside `[min_angle, max_angle]` (Baumgarte bias on the violated bound).
//! * **Hinge motors** ([`HingeJoint::motor`]): velocity, position and spring
//!   motors about the hinge axis applied once per solve as a clamped impulse.
//! * **Prismatic motors** ([`PrismaticJoint::motor`]): position and spring
//!   motors along the slider axis, also applied once per solve.
//! * **Ragdoll** ([`RagdollJoint`]): point-to-point plus a cone limit on the
//!   swing angle between the twist axes and a twist-angle limit about the
//!   twist axis (the SDK's separate plane limits are not ported).
//! * **Prismatic** ([`PrismaticJoint`]): locked rotation and two locked
//!   translation directions plus a limited slider travel.
//! * **Stiff spring** ([`SpringJoint`]): a single distance row driving the
//!   pivot distance toward the rest length.
//! * **Point-to-plane** ([`PointToPlaneJoint`]): one signed-distance row along
//!   the plane normal, bilateral when the range collapses to a value.
//! * **Wheel** ([`WheelJoint`]): lateral translation lock, a limited suspension
//!   slider, an optional suspension spring-damper and drive motor (the
//!   `hknpWheelConstraintData` subset; the vehicle friction-solver route is not
//!   ported). Steering is expressed by rotating the chassis axle; the axle
//!   alignment rows pull the wheel onto it.
//!
//! Rotation about a hinge axis and free spinning of a ball-and-socket remain
//! unconstrained. Constraint islands are not ported; the SDK's constraint-atom
//! pipeline is a separate opt-in path (see
//! [`crate::phys_solver::constraint_atom`]), where this module stays the
//! default direct row solver.
//!
//! # Joint warm starting
//!
//! Every joint owns a fixed set of solver rows documented per variant (the
//! maximum is [`MAX_JOINT_ROWS`]). [`JointImpulse`] stores the accumulated
//! impulse of each row; [`crate::phys_solver::solver::Solver::solve_joints_with_impulses`] replays the
//! cached impulses before the first sweep — bilateral rows unconditionally,
//! unilateral rows only while they are violated — and writes the new
//! accumulation back, mirroring the contact warm starting. Unilateral rows
//! clamp their accumulated impulse to the restoring half-space during the
//! sweeps, so a replayed overshoot is pulled back instead of injecting energy.
//! Because the rows in this subset solve exactly, the replay is absorbed and
//! the final velocities match a cold start; the cache keeps the warm-start
//! structure in place for future clamped/relaxed rows. Motors are applied
//! once per solve and are never cached.
//!
//! # Determinism
//!
//! Joints are processed in slice order and constraint rows in the fixed order
//! documented above, matching the contact solver's insertion-order sweep.
//!
//! # Modules
//!
//! | Module | Contents |
//! |---|---|
//! | `types` | joint structs, [`JointConstraint`], [`JointImpulse`], [`JointSolverStats`], [`MAX_JOINT_ROWS`] |
//! | `math` | row-axis helpers: index validation, normalization, perpendicular basis, effective masses, angle wrapping |
//! | `rows` | generic bilateral/unilateral linear and angular row kernels |
//! | `ball_socket`, `hinge`, `fixed`, `ragdoll`, `six_dof`, `prismatic`, `spring`, `point_to_plane`, `wheel` | per-variant row builders, limits and motors |
//! | `solve` | `Solver::solve_joints*` entry points and the sweep dispatch |
//! | `warm_start` | cached-impulse replay before the first sweep |
//! | `tests` | unit tests |

mod ball_socket;
mod fixed;
mod hinge;
mod math;
mod point_to_plane;
mod prismatic;
mod ragdoll;
mod rows;
mod six_dof;
mod solve;
mod spring;
mod types;
mod warm_start;
mod wheel;

#[cfg(test)]
mod tests;

pub use self::types::{
    BallAndSocketJoint, FixedJoint, HingeJoint, HingeLimits, HingeMotor, JointConstraint,
    JointImpulse, JointSolverStats, PointToPlaneJoint, PrismaticJoint, PrismaticMotor,
    RagdollJoint, SixDofJoint, SpringJoint, WheelDrive, WheelJoint, WheelSuspension,
    MAX_JOINT_ROWS,
};
