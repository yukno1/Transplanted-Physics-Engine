//! Broad-phase input/output types, configuration and the stateless phase.

use crate::base_math::Aabb;
use crate::phys_types::BodyId;

/// One body and its current world AABB (the broad phase input).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyAabb {
    /// Body identifier.
    pub body: BodyId,
    /// World-space AABB (typically `hknpBody::m_aabb`).
    pub aabb: Aabb,
}

impl BodyAabb {
    /// Construct a broad-phase entry.
    pub fn new(body: BodyId, aabb: Aabb) -> Self {
        Self { body, aabb }
    }
}

/// A candidate overlapping pair, ordered by id so `(a, b)` is canonical.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BodyPair {
    /// Lower id.
    pub a: BodyId,
    /// Higher id.
    pub b: BodyId,
}

impl BodyPair {
    /// Construct a canonical pair (`a <= b`).
    pub fn new(a: BodyId, b: BodyId) -> Self {
        if a <= b {
            Self { a, b }
        } else {
            Self { a: b, b: a }
        }
    }
}

/// Grid broad-phase configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BroadPhaseConfig {
    /// Uniform cell edge length in world units.
    pub cell_size: f32,
    /// Optional AABB envelope margin, expressed in cells. When set, the
    /// scratch caches a widened AABB per slot and the cell-sharing candidate
    /// pairs of that envelope; a run whose inputs still fit the envelope can
    /// reuse those candidates instead of rebuilding the grid. `None` keeps
    /// the original exact-match / partial / full paths only.
    pub envelope_margin_cells: Option<f32>,
}

impl Default for BroadPhaseConfig {
    fn default() -> Self {
        Self {
            cell_size: 2.0,
            envelope_margin_cells: None,
        }
    }
}

impl BroadPhaseConfig {
    /// Construct a config with the given cell size.
    ///
    /// # Panics
    ///
    /// Panics in debug builds for a non-positive/non-finite cell size.
    pub fn with_cell_size(cell_size: f32) -> Self {
        debug_assert!(
            cell_size > 0.0 && cell_size.is_finite(),
            "invalid broad-phase cell size"
        );
        Self {
            cell_size,
            envelope_margin_cells: None,
        }
    }

    /// Enable the envelope fast path with a margin of `margin_cells` cells.
    ///
    /// # Panics
    ///
    /// Panics in debug builds for a negative or non-finite margin.
    pub fn with_envelope_margin_cells(mut self, margin_cells: f32) -> Self {
        debug_assert!(
            margin_cells >= 0.0 && margin_cells.is_finite(),
            "invalid broad-phase envelope margin"
        );
        self.envelope_margin_cells = Some(margin_cells);
        self
    }
}

/// Uniform-grid broad phase (`hknpBroadPhase` grid subset).
#[derive(Clone, Debug, Default)]
pub struct BroadPhase {
    pub(super) config: BroadPhaseConfig,
}

impl BroadPhase {
    /// Construct a broad phase with the given config.
    pub fn new(config: BroadPhaseConfig) -> Self {
        Self { config }
    }

    /// Current config.
    pub fn config(&self) -> BroadPhaseConfig {
        self.config
    }
}
