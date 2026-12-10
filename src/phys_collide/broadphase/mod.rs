//! Deterministic grid broad phase.
//!
//! Port of the grid layer of `hknpBroadPhase` (CsGrid / SIMD tree in the SDK).
//! Bodies are inserted into uniform grid cells derived from their world AABBs;
//! candidate pairs are produced per cell and deduplicated, so the result only
//! depends on the input order and the cell size.
//!
//! | Module | Contents |
//! |---|---|
//! | `types` | public input/output types and the [`BroadPhaseConfig`] / [`BroadPhase`] API |
//! | `scratch` | reusable buffers, input snapshots and run diagnostics |
//! | `cell` | cell keying (sign-biased `[u32; 3]`) and the radix sort over entries |
//! | `pairs` | per-cell pair generation and sorted pair merging |
//! | `envelope` | widened-AABB envelope cache and its candidate list |
//! | `run` | `find_pairs` / `find_pairs_scratch` and their incremental paths |

mod cell;
mod envelope;
mod pairs;
mod run;
mod scratch;
mod types;

#[cfg(test)]
mod tests;

pub use self::scratch::BroadPhaseRunStats;
pub use self::scratch::BroadPhaseScratch;
pub use self::types::{BodyAabb, BodyPair, BroadPhase, BroadPhaseConfig};
