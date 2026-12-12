//! Atom solver bodies, velocity accumulator, and (P4) the setup/iterate/export phases.

pub mod body;

#[doc(inline)]
pub use body::{AtomSolverBody, AtomSolverBodyType, VelocityAccumulator};
