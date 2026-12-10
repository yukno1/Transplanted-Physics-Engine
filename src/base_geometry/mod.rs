//! `base-geometry` — Havok geometry utilities.
//!
//! Rust subset of `original/Common/Source/Common/GeometryUtilities/` and the
//! deterministic hull algorithms used by the SDK:
//!
//! - [`convex_hull`]: point-cloud 3D hull construction with deterministic
//!   QuickHull-style tie-breaking, lower-dimensional fallbacks, and an explicit
//!   deterministic simplification subset (near-coplanar plane merging and
//!   conservative vertex subset reduction).
//! - [`deflected_cast`]: plane-set sphere cast that slides/deflects a sphere
//!   towards a target (`hkGeometryUtils::deflectedSphereCast` plus the
//!   `hkGeometryProcessing` line/plane helpers it uses).
//! - [`inner_sphere`]: largest inscribed sphere of a convex polytope plane set
//!   (`hkGeometryUtils::calculateInnerSphere` rolling-point subset).
//! - [`weld`]: vertex welding with remaps, degenerate-triangle removal and
//!   optional duplicate-triangle removal.
//!
//! # Scope and determinism
//!
//! This crate implements only the geometry needed to construct shapes from
//! point clouds plus an explicit deterministic simplification subset. It does
//! not port `hkgpConvexHull` random/QEM simplification, `volumeSimplify`,
//! Boolean operations or mesh decimation, and it does not depend on any
//! `phys-*` crate.
//!
//! All predicates use f32 with fixed evaluation order. Sorting uses explicit
//! total orders with original indices as the final tie-break; no `RandomState`,
//! parallel iteration or floating-point reassociation is used. Results are
//! therefore reproducible across runs. The subset is not claimed to be
//! bit-identical to C++ internal hull coordinates.

pub mod convex_hull;
pub mod deflected_cast;
pub mod inner_sphere;
pub mod weld;

pub use convex_hull::{
    ConvexHull3D, DEFAULT_HULL_TOLERANCE, HullDimension, HullError, HullSimplifyConfig,
    INNER_SPHERE_SIMPLIFICATION_PERCENTAGE, build_convex_hull, build_convex_hull_with_tolerance,
    hull_face_planes, inner_sphere_radius, merge_coplanar_planes, shrink_hull,
    simplify_convex_hull,
};
pub use deflected_cast::{
    deflected_sphere_cast, intersect_line_with_plane, squared_distance_from_point_to_inf_line,
};
pub use inner_sphere::{InnerSphereError, calculate_inner_sphere};
pub use weld::{WeldError, WeldOptions, WeldResult, weld_vertices};
