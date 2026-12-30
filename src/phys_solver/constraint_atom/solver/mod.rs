//! Atom solver bodies, velocity accumulator, and (P4) the setup/iterate/export phases.

pub mod body;

pub(crate) mod angular;
pub(crate) mod export;
pub(crate) mod internal;
pub(crate) mod iterate;
pub(crate) mod limits;
pub(crate) mod linear;
pub(crate) mod setup;
pub(crate) mod stable;

#[cfg(test)]
mod tests;

#[doc(inline)]
pub use body::{AtomSolverBody, AtomSolverBodyType, SolverBodyState, VelocityAccumulator};
