//! `phys-collide` — collision detection.
//!
//! Rust port of `original/Physics/Source/Physics/Physics/Collide/`
//! (migration Phase 7, README §4).
//!
//! | Rust item | Original C++ | Notes |
//! |---|---|---|
//! | [`BroadPhase`] | `hknpBroadPhase` (grid subset) | uniform grid over world AABBs, deterministic canonical [`BodyPair`]s |
//! | [`ConnectivityGraph`] / [`ConnectivityGraphMask`] | `hknpConnectivityGraph` / `hknpConnectivityGraphMask` | immutable undirected node/edge graph, editable edge/node mask, union-find disjoint sets |
//! | [`gjk`] | `hkcdGsk::getClosestPoint` (GJK) | world-space closest points/intersection for convex shapes |
//! | `epa` | `hkcdGsk` penetration branch | penetration depth/normal from the GJK tetrahedron |
//! | [`Manifold`] / [`ContactPoint`] | `hknpManifold` / `hkcdManifold4` | normal B → A, positions on B, negative distance = penetration |
//! | [`collide`] / [`collide_with_tolerance`] | `hknpConvexConvexCollisionDetector` | analytic sphere-sphere, `hkLineSegmentUtil::capsuleCapsuleManifold` port for capsule-capsule (≤ 3 points) and the face-clip generator (`face_clip` module) with a GJK/EPA single-point fallback for general convex pairs |
//! | [`raycast`] / [`ray_aabb`] / [`point_distance`] | `hknpCollisionQuery` (ray/point subset) | conservative-advancement ray cast, AABB slab test and GJK point distance |
//! | [`shape_cast()`] | `hknpShapeCastFuncs` / `hknpFullCast` | conservative-advancement shape cast with composite leaf traversal |
//! | [`CollisionFilter`] / [`GroupCollisionFilter`] / [`PairCollisionFilter`] | `Collide/Filter` subset | info/body-pair/query collision decisions |
//!
//! # Supported pairs
//!
//! Convex-convex only: sphere, box, capsule, cylinder, triangle and convex hull.
//! Sphere-sphere uses an analytic contact, capsule-capsule a direct port of
//! `hkLineSegmentUtil::capsuleCapsuleManifold` and every other convex pair the
//! face-clip manifold generator (up to four points) with GJK/EPA single-point
//! fallback for edge/vertex contacts and face-less shapes. Composite shapes
//! (mesh/height field/compound) have no support function, so [`collide`]
//! returns `None` for them; their leaf traversal is Phase 8+ work together
//! with the world collision pipeline.
//!
//! # Conventions
//!
//! The manifold normal points from B to A, contact positions are stored on B,
//! and a negative distance means penetration. The surface point on A is
//! `position + normal * distance`. This mirrors `hkcdManifold4`.
//!
//! # Not ported in this phase
//!
//! SIMD-tree/CsGrid broad-phase layers and `hknpBroadPhaseConfig` layer
//! semantics, collision caches/welding, composite/height-field/mesh narrow
//! phase (only their queries are traversed), SDF and particle collision paths,
//! rotating shape casts and continuous collision detection.
//!
//! The connectivity graph ports the graph and mask only: `PackedManifold`
//! pack/unpack and the manifold payload, `hknpConnectivityGraphBuilder`, the
//! shape-property wrapper `hknpShapeConnectivityGraph`, and the solver-side
//! `Buffer`/`LocalBuffer` plumbing are not ported.

pub mod broadphase;
pub mod connectivity_graph;
pub(crate) mod epa;
pub(crate) mod face_cache;
pub(crate) mod face_clip;
pub mod filter;
pub mod gjk;
pub mod manifold;
pub mod narrowphase;
pub mod query;
pub mod shape_cast;
pub(crate) mod welding;

pub(crate) mod support;

pub use broadphase::{
    BodyAabb, BodyPair, BroadPhase, BroadPhaseConfig, BroadPhaseRunStats, BroadPhaseScratch,
};
pub use connectivity_graph::{
    ConnectivityGraph, ConnectivityGraphError, ConnectivityGraphMask, DisjointInput,
    DisjointResult, DisjointSet, Edge, EdgeId, NodeId,
};
pub(crate) use face_cache::ShapeFaceCacheSnapshot;
pub use filter::{CollisionFilter, GroupCollisionFilter, PairCollisionFilter};
pub use gjk::{GjkResult, closest_points, intersects};
pub use manifold::{ContactPoint, Manifold};
pub(crate) use narrowphase::collide_with_tolerance_cached;
pub use narrowphase::{collide, collide_with_tolerance};
pub use query::{
    RayHit, ShapeKeyLayout, leaf_key::height_field_shape_keys, leaf_key::mesh_shape_keys,
    leaf_key::mesh_triangle_index, leaf_key_at_local_point, leaf_key_at_local_point_with_layout,
    point_distance, ray_aabb, raycast, raycast_with_layout,
};
pub use shape_cast::{
    DEFAULT_SHAPE_CAST_TOLERANCE, ShapeCastHit, shape_cast, shape_cast_with_layout,
};
