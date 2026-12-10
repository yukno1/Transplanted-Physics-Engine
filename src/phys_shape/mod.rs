//! `phys-shape` — shape hierarchy and shape interfaces.
//!
//! Rust port of `original/Physics/Source/Physics/Physics/Collide/Shape/`
//! (migration Phase 5, README §4).
//!
//! The C++ hierarchy has a base `hknpShape` with a `hknpShapeFunctions` virtual
//! table for collision dispatch. This port uses a single [`Shape`]
//! trait (`Send + Sync`) and concrete structs per shape:
//!
//! | Rust type | Original C++ | Kind |
//! |---|---|---|
//! | [`SphereShape`] | `hknpSphereShape` | convex |
//! | [`BoxShape`] | `hknpBoxShape` | convex (axis-aligned local frame; OBB transform is carried by the body) |
//! | [`CapsuleShape`] | `hknpCapsuleShape` | convex |
//! | [`CylinderShape`] | `hknpCylinderShape` | convex |
//! | [`TriangleShape`] | `hknpTriangleShape` | convex (triangle; quad form deferred) |
//! | [`ConvexHullShape`] | `hknpConvexHull` / `hknpConvexPolytopeShape` | convex |
//! | [`CompoundShape`] | `hknpCompoundShape` | composite |
//! | [`MeshShape`] | `hknpMeshShape` | composite, with a simple BVH |
//! | [`HeightFieldShape`] | `hknpHeightFieldShape` | composite height grid |
//!
//! # Shape interface
//!
//! [`Shape::aabb`] is the local-space AABB (including the convex radius), [`Shape::calc_aabb`]
//! maps it through a [`proton::math::Transform`], [`Shape::support`] is the local support
//! point (convex shapes only) and [`Shape::volume`] is the analytic volume where
//! available (`None` for composites/meshes). [`Shape::mass_properties`] builds full
//! volume/COM/inertia data from a [`MassConfig`], using analytic formulas for
//! solid primitives and deterministic aggregation/approximation for composites.
//! [`polytope_faces`] exposes the nominal polygon faces of convex shapes
//! (boxes, cylinders, triangles, face-carrying hulls) for the face-clip
//! manifold generator. [`ScaledConvexShape`] is an explicit convex decorator
//! that applies a scale/offset to vertices, AABB, support and mass properties.
//!
//! The default [`Shape::dispatch_type`]/[`Shape::flags`] implementations mirror
//! the C++ `hknpShape::getDispatchType()`/`FlagsEnum` mapping: convex shapes
//! dispatch as `CONVEX`, meshes/compounds/height fields as `COMPOSITE`.
//!
//! # Convex radius
//!
//! `HKNP_SHAPE_DEFAULT_CONVEX_RADIUS` is `0.015f`. Boxes/capsules/cylinders/
//! triangles/convex hulls carry a convex radius that inflates their AABB and
//! support point, exactly like the SDK's "surface plus rounding" model. Volumes
//! are reported for the nominal solid (without the rounding), matching how the
//! SDK separates geometry from convex radius.
//!
//! # Not ported in this phase
//!
//! `hknpCompressedMeshShape`, `hknpExternMeshShape`, `hknpBreakableCompoundShape`,
//! `hknpLodShape`, transformed/masked decorators, shape tag codecs, shape key masks/
//! iterators, attached `hknpShapeMassProperties` and the full `hknpShapeFunctions`
//! surface (queries/GSK). Mass-property building is available through
//! [`Shape::mass_properties`], with a portable compressed representation and
//! deterministic principal-axis solver in [`mass`]; exact SDK packed-byte
//! compatibility and attached-property caches remain unverified.

use core::any::Any;

use glam::{Mat3, Vec4};

use crate::base_math::{Aabb, Mat3Ext, Transform, Vec4Ext};
use crate::phys_types::{CollisionDispatchType, ShapeFlags, ShapeType};

pub mod box_shape;
pub mod capsule;
pub mod compound;
pub mod convex_hull;
pub mod cylinder;
pub mod height_field;
pub mod height_field_min_max_tree;
pub mod mass;
pub mod mesh;
pub mod scaled;
pub mod sphere;
pub mod triangle;

pub use box_shape::BoxShape;
pub use capsule::CapsuleShape;
pub use compound::{CompoundShape, ShapeInstance};
pub use convex_hull::{ConvexBuildConfig, ConvexHullBuildError, ConvexHullShape};
pub use cylinder::CylinderShape;
pub use height_field::{HeightFieldShape, QuadType};
pub use height_field_min_max_tree::{MinMaxLevel, MinMaxQuadTree};
pub use mass::{
    CompressedMassProperties, MassConfig, MassDistribution, MassError, MassProperties,
    MassPropertiesTree, MassQuality, PackedUnitVector4, PackedVector3, ShapeCacheKey,
    ShapeMassCache, diagonalize_symmetric,
};
pub use mesh::{BvhNode, MeshShape};
pub use scaled::{ScaleMode, ScaledConvexShape, ScaledShapeError};
pub use sphere::SphereShape;
pub use triangle::TriangleShape;

/// `HKNP_SHAPE_DEFAULT_CONVEX_RADIUS` (`hknpBoxShape.h`).
pub const DEFAULT_CONVEX_RADIUS: f32 = 0.015;

/// A planar polygon face of a convex shape (`hknpConvexShape` face subset).
///
/// Nominal geometry: the convex radius is **not** included. `normal` is the
/// unit outward normal and `vertices` wind counter-clockwise around it
/// (right-hand rule), which is what the face-clip manifold generator
/// (`phys_collide::face_clip`) relies on.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ShapeFace {
    /// Unit outward face normal.
    pub normal: Vec4,
    /// Face vertices in winding order.
    pub vertices: Vec<Vec4>,
}

/// Enumerate the nominal polygon faces of a convex shape.
///
/// Returns `None` for shapes without polygon faces (spheres, capsules,
/// face-less convex hulls). The face order is deterministic per shape type:
/// boxes enumerate their six faces in the fixed (+x, -x, +y, -y, +z, -z)
/// order, cylinders their caps plus tessellated side quads in ring order and
/// convex hulls their stored triangle faces.
pub fn polytope_faces(shape: &dyn Shape) -> Option<Vec<ShapeFace>> {
    let mut faces = Vec::new();
    polytope_faces_into(shape, &mut faces).then_some(faces)
}

/// Fill `out` with the nominal faces of `shape`, reusing every slot already
/// present in the buffer. Returns `false` when the shape has no usable faces;
/// `out` is cleared first in every case.
///
/// This is the allocation-reuse counterpart of [`polytope_faces`] used by the
/// face-clip manifold generator. Face order and per-vertex values are exactly
/// the same as the allocating path.
pub fn polytope_faces_into(shape: &dyn Shape, out: &mut Vec<ShapeFace>) -> bool {
    out.clear();
    match shape.shape_type() {
        ShapeType::Box => shape
            .as_any()
            .downcast_ref::<BoxShape>()
            .is_some_and(|box_| {
                box_.write_faces_into(out);
                !out.is_empty()
            }),
        ShapeType::Cylinder => shape
            .as_any()
            .downcast_ref::<CylinderShape>()
            .is_some_and(|cylinder| cylinder.write_faces_into(out)),
        ShapeType::Triangle => {
            let Some(triangle) = shape.as_any().downcast_ref::<TriangleShape>() else {
                return false;
            };
            out.resize_with(1, ShapeFace::default);
            if triangle.write_face_into(&mut out[0]) {
                true
            } else {
                out.clear();
                false
            }
        }
        ShapeType::Convex => shape
            .as_any()
            .downcast_ref::<ConvexHullShape>()
            .is_some_and(|hull| {
                hull.write_polytope_faces_into(out);
                !out.is_empty()
            }),
        ShapeType::ScaledConvex => shape
            .as_any()
            .downcast_ref::<ScaledConvexShape>()
            .is_some_and(|scaled| scaled::write_scaled_faces_into(scaled, out) && !out.is_empty()),
        _ => false,
    }
}

/// Build the [`crate::base_geometry::calculate_inner_sphere`] plane set of a convex
/// shape from its polygon faces.
///
/// Each face becomes `plane = (outward_normal, -dot3(normal, first_vertex))`,
/// matching the inward-test convention where a point is inside when
/// `-(center·plane) >= 0`. Returns `None` for shapes without polygon faces
/// (same precondition as [`polytope_faces`]).
pub fn inner_sphere_planes(shape: &dyn Shape) -> Option<Vec<Vec4>> {
    if !has_polytope_faces(shape) {
        return None;
    }
    let faces = polytope_faces(shape)?;
    Some(
        faces
            .iter()
            .map(|face| {
                let offset = face.normal.dot3(face.vertices[0]);
                Vec4::new(face.normal.x, face.normal.y, face.normal.z, -offset)
            })
            .collect(),
    )
}

/// Allocation-free check for whether [`polytope_faces`] would return faces.
///
/// Callers that only want to reject face-less shapes cheaply (e.g. the
/// face-clip manifold generator declining sphere pairs) should use this first
/// and enumerate the actual faces afterwards.
pub fn has_polytope_faces(shape: &dyn Shape) -> bool {
    match shape.shape_type() {
        ShapeType::Box | ShapeType::Triangle => true,
        ShapeType::Cylinder => {
            shape
                .as_any()
                .downcast_ref::<CylinderShape>()
                .is_some_and(|cylinder| {
                    let segment = cylinder.point_b - cylinder.point_a;
                    segment.dot3(segment) > 0.0
                })
        }
        ShapeType::Convex => shape
            .as_any()
            .downcast_ref::<ConvexHullShape>()
            .is_some_and(|hull| !hull.faces().is_empty()),
        ShapeType::ScaledConvex => shape
            .as_any()
            .downcast_ref::<ScaledConvexShape>()
            .is_some_and(|scaled| has_polytope_faces(scaled.child())),
        _ => false,
    }
}

/// Convex radius of a shape (`0.0` when the shape carries none).
pub fn convex_radius_of(shape: &dyn Shape) -> f32 {
    match shape.shape_type() {
        ShapeType::Sphere => shape
            .as_any()
            .downcast_ref::<SphereShape>()
            .map_or(0.0, |sphere| sphere.radius),
        ShapeType::Capsule => shape
            .as_any()
            .downcast_ref::<CapsuleShape>()
            .map_or(0.0, |capsule| capsule.radius),
        ShapeType::Box => shape
            .as_any()
            .downcast_ref::<BoxShape>()
            .map_or(0.0, |box_| box_.convex_radius),
        ShapeType::Cylinder => shape
            .as_any()
            .downcast_ref::<CylinderShape>()
            .map_or(0.0, |cylinder| cylinder.convex_radius),
        ShapeType::Triangle => shape
            .as_any()
            .downcast_ref::<TriangleShape>()
            .map_or(0.0, |triangle| triangle.convex_radius),
        ShapeType::Convex => shape
            .as_any()
            .downcast_ref::<ConvexHullShape>()
            .map_or(0.0, ConvexHullShape::convex_radius),
        ShapeType::ScaledConvex => shape
            .as_any()
            .downcast_ref::<ScaledConvexShape>()
            .map_or(0.0, ScaledConvexShape::convex_radius),
        _ => 0.0,
    }
}

/// Common interface of all shapes (`hknpShape`).
pub trait Shape: Send + Sync + core::fmt::Debug {
    /// Concrete shape type (`hknpShape::getType()`).
    fn shape_type(&self) -> ShapeType;

    /// Narrow-phase dispatch type (`hknpShape::getDispatchType()`).
    fn dispatch_type(&self) -> CollisionDispatchType {
        match self.shape_type() {
            ShapeType::Convex
            | ShapeType::Sphere
            | ShapeType::Capsule
            | ShapeType::Cylinder
            | ShapeType::Triangle
            | ShapeType::Box => CollisionDispatchType::Convex,
            ShapeType::Composite
            | ShapeType::Mesh
            | ShapeType::Compound
            | ShapeType::HeightField => CollisionDispatchType::Composite,
            _ => CollisionDispatchType::None,
        }
    }

    /// Internal shape flags (`hknpShape::getFlags()`).
    fn flags(&self) -> ShapeFlags {
        match self.shape_type() {
            ShapeType::Convex
            | ShapeType::Sphere
            | ShapeType::Capsule
            | ShapeType::Cylinder
            | ShapeType::Triangle
            | ShapeType::Box => ShapeFlags::IS_CONVEX_SHAPE,
            ShapeType::Mesh | ShapeType::Compound => ShapeFlags::IS_COMPOSITE_SHAPE,
            ShapeType::HeightField => {
                ShapeFlags::IS_COMPOSITE_SHAPE | ShapeFlags::IS_HEIGHT_FIELD_SHAPE
            }
            _ => ShapeFlags::NONE,
        }
    }

    /// Local-space AABB, including the convex radius.
    fn aabb(&self) -> Aabb;

    /// Bounding radius around the shape origin (`hknpShape::calcBoundingRadius`).
    fn bounding_radius(&self) -> f32;

    /// World-space AABB for a shape placed by `transform`
    /// (`hknpShape::calcAabb(transform, aabbOut)`).
    fn calc_aabb(&self, transform: &Transform) -> Aabb {
        transform_aabb(transform, &self.aabb())
    }

    /// Analytic volume, when the shape has one (`None` for meshes/composites).
    fn volume(&self) -> Option<f32>;

    /// Build full mass properties from `config` (`hknpShape::buildMassProperties`).
    ///
    /// The default implementation uses the local AABB, matching the SDK's
    /// null-function fallback. Primitives override this with analytic tensors.
    fn mass_properties(&self, config: MassConfig) -> Result<MassProperties, MassError> {
        mass::mass_from_aabb(&self.aabb(), config)
    }

    /// Local support point in `direction` (convex shapes only).
    fn support(&self, direction: Vec4) -> Option<Vec4> {
        let _ = direction;
        None
    }

    /// Whether this shape is convex (`hknpShape::isConvexShape`).
    fn is_convex(&self) -> bool {
        self.flags().contains(ShapeFlags::IS_CONVEX_SHAPE)
    }

    /// Downcast hook (`hknpShape::asConvexShape` style casts).
    fn as_any(&self) -> &dyn Any;
}

/// Transform a local AABB by a rigid transform, returning the world AABB
/// (`hknpShape::calcAabb` for an axis-aligned box).
///
/// The result is exact for a rotated box: the extents are the absolute values of
/// the rotation rows dotted with the half extents.
pub fn transform_aabb(transform: &Transform, local: &Aabb) -> Aabb {
    let half = local.half_extents();
    let center = local.center();
    let center = transform.transform_point(Vec4::from_xyz(center.x, center.y, center.z));

    let rotation = &transform.rotation;
    let extent_x = rotation.element_sdk(0, 0).abs() * half.x
        + rotation.element_sdk(0, 1).abs() * half.y
        + rotation.element_sdk(0, 2).abs() * half.z;
    let extent_y = rotation.element_sdk(1, 0).abs() * half.x
        + rotation.element_sdk(1, 1).abs() * half.y
        + rotation.element_sdk(1, 2).abs() * half.z;
    let extent_z = rotation.element_sdk(2, 0).abs() * half.x
        + rotation.element_sdk(2, 1).abs() * half.y
        + rotation.element_sdk(2, 2).abs() * half.z;

    Aabb::new(
        Vec4::from_xyz(
            center.x - extent_x,
            center.y - extent_y,
            center.z - extent_z,
        ),
        Vec4::from_xyz(
            center.x + extent_x,
            center.y + extent_y,
            center.z + extent_z,
        ),
    )
}

/// Write a convex shape's nominal vertices (convex radius excluded) into
/// `out` in a deterministic order.
///
/// This is the vertex-level counterpart of [`polytope_faces_into`]. It is used
/// by scaling (`hknpShapeUtil::calcScalingParameters` consumes vertices) and
/// by bounding-radius computation. Duplicate ring vertices on cylinders are
/// harmless for maxima and keep the face enumeration order unchanged.
pub(crate) fn convex_vertices_into(shape: &dyn Shape, out: &mut Vec<Vec4>) -> bool {
    out.clear();
    match shape.shape_type() {
        ShapeType::Sphere => shape
            .as_any()
            .downcast_ref::<SphereShape>()
            .is_some_and(|sphere| {
                out.push(sphere.center);
                true
            }),
        ShapeType::Capsule => {
            shape
                .as_any()
                .downcast_ref::<CapsuleShape>()
                .is_some_and(|capsule| {
                    out.push(capsule.point_a);
                    out.push(capsule.point_b);
                    true
                })
        }
        ShapeType::Box => shape
            .as_any()
            .downcast_ref::<BoxShape>()
            .is_some_and(|box_| {
                let h = box_.half_extents;
                for x in [-h.x, h.x] {
                    for y in [-h.y, h.y] {
                        for z in [-h.z, h.z] {
                            out.push(Vec4::from_xyz(x, y, z));
                        }
                    }
                }
                true
            }),
        ShapeType::Cylinder | ShapeType::Triangle => {
            let mut faces = Vec::new();
            if !polytope_faces_into(shape, &mut faces) {
                return false;
            }
            out.extend(faces.iter().flat_map(|face| face.vertices.iter().copied()));
            true
        }
        ShapeType::Convex => shape
            .as_any()
            .downcast_ref::<ConvexHullShape>()
            .is_some_and(|hull| {
                out.extend(hull.vertices().iter().copied());
                true
            }),
        ShapeType::ScaledConvex => shape
            .as_any()
            .downcast_ref::<ScaledConvexShape>()
            .is_some_and(|scaled| scaled.write_vertices_into(out)),
        _ => false,
    }
}

/// Bounding radius of an AABB around the origin.
pub(crate) fn aabb_bounding_radius(aabb: &Aabb) -> f32 {
    let min = aabb.min;
    let max = aabb.max;
    let x = min.x.abs().max(max.x.abs());
    let y = min.y.abs().max(max.y.abs());
    let z = min.z.abs().max(max.z.abs());
    (x * x + y * y + z * z).sqrt()
}

/// Unit direction, or `None` for a zero direction (`hkVector4f::normalize<3>`
/// with an explicit zero-length check; same scalar order as legacy
/// `unit_direction`, `mod.rs:210-221`).
pub(crate) fn unit_direction(direction: Vec4) -> Option<Vec4> {
    let length = direction.dot3(direction).sqrt();
    if length > 0.0 {
        Some(Vec4::new(
            direction.x / length,
            direction.y / length,
            direction.z / length,
            0.0,
        ))
    } else {
        None
    }
}

/// Union of two AABBs (empty boxes are handled by `Aabb::include_aabb`).
pub(crate) fn aabb_union(a: &Aabb, b: &Aabb) -> Aabb {
    let mut result = *a;
    result.include_aabb(b);
    result
}

/// 外积矩阵（legacy `mass.rs::matrix_outer(a, b)`：列 `i` = `a * b[i]`，
/// 分量逐位一致；`a` 的 `w` 为填充位恒零）。
#[inline]
pub(crate) fn outer_product(a: Vec4, b: Vec4) -> Mat3 {
    Mat3::from_cols(
        glam::Vec3::new(a.x * b.x, a.y * b.x, a.z * b.x),
        glam::Vec3::new(a.x * b.y, a.y * b.y, a.z * b.y),
        glam::Vec3::new(a.x * b.z, a.y * b.z, a.z * b.z),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base_math::QuatExt;

    #[test]
    fn dispatch_and_flags_defaults() {
        let sphere = SphereShape::new(Vec4::ZERO, 1.0);
        assert_eq!(sphere.dispatch_type(), CollisionDispatchType::Convex);
        assert!(sphere.is_convex());
        assert!(sphere.flags().contains(ShapeFlags::IS_CONVEX_SHAPE));

        let compound = CompoundShape::new(Vec::new());
        assert_eq!(compound.dispatch_type(), CollisionDispatchType::Composite);
        assert!(!compound.is_convex());
        assert!(compound.flags().contains(ShapeFlags::IS_COMPOSITE_SHAPE));

        let heightfield = HeightFieldShape::new(2, 2, Vec4::ONE, vec![0.0; 4]).unwrap();
        assert!(
            heightfield
                .flags()
                .contains(ShapeFlags::IS_HEIGHT_FIELD_SHAPE)
        );
    }

    #[test]
    fn transform_aabb_matches_rotated_box_extents() {
        use crate::base_math::Quat;
        use core::f32::consts::FRAC_PI_2;

        let local = Aabb::new(
            Vec4::from_xyz(-1.0, -2.0, -3.0),
            Vec4::from_xyz(1.0, 2.0, 3.0),
        );
        let rotation = Quat::from_axis_angle_sdk(Vec4::Z, FRAC_PI_2);
        let transform = Transform::from_quat(rotation, Vec4::from_xyz(5.0, 0.0, 0.0));
        let world = transform_aabb(&transform, &local);

        // 90° about Z swaps the x/y extents (2, 1) and translates by +5.
        assert!((world.min.x - 3.0).abs() < 1e-5);
        assert!((world.max.x - 7.0).abs() < 1e-5);
        assert!((world.min.y - -1.0).abs() < 1e-5);
        assert!((world.max.y - 1.0).abs() < 1e-5);
        assert!((world.min.z - -3.0).abs() < 1e-5);
        assert!((world.max.z - 3.0).abs() < 1e-5);
    }

    #[test]
    fn aabb_bounding_radius_uses_far_corner() {
        let aabb = Aabb::new(
            Vec4::from_xyz(-1.0, -1.0, -1.0),
            Vec4::from_xyz(2.0, 2.0, 2.0),
        );
        let radius = aabb_bounding_radius(&aabb);
        assert!((radius - (12.0f32).sqrt()).abs() < 1e-6);
    }

    #[test]
    fn polytope_faces_dispatches_by_shape_type() {
        let box_ = BoxShape::with_convex_radius(Vec4::splat(1.0), 0.0);
        let faces = polytope_faces(&box_).expect("box faces");
        assert_eq!(faces.len(), 6);

        let sphere = SphereShape::new(Vec4::ZERO, 1.0);
        assert!(polytope_faces(&sphere).is_none());

        let capsule = CapsuleShape::new(Vec4::ZERO, Vec4::from_xyz(0.0, 1.0, 0.0), 0.5);
        assert!(polytope_faces(&capsule).is_none());

        let triangle = TriangleShape::new(Vec4::ZERO, Vec4::X, Vec4::Z);
        let faces = polytope_faces(&triangle).expect("triangle face");
        assert_eq!(faces.len(), 1);

        // Face-less hull declines.
        let hull = ConvexHullShape::from_vertices(vec![Vec4::ZERO, Vec4::X, Vec4::Y, Vec4::ONE]);
        assert!(polytope_faces(&hull).is_none());
    }

    #[test]
    fn polytope_faces_into_matches_allocating_path_and_reuses_slots() {
        let box_ = BoxShape::with_convex_radius(Vec4::splat(1.0), 0.0);
        let cylinder = CylinderShape::with_params(
            Vec4::from_xyz(0.0, -0.5, 0.0),
            Vec4::from_xyz(0.0, 0.5, 0.0),
            0.5,
            8,
            0.0,
        );
        let degenerate_cylinder = CylinderShape::with_params(Vec4::ZERO, Vec4::ZERO, 0.5, 8, 0.0);
        let triangle = TriangleShape::new(Vec4::ZERO, Vec4::X, Vec4::Z);
        let degenerate_triangle = TriangleShape::new(Vec4::ZERO, Vec4::X, Vec4::X * 2.0);
        let hull = ConvexHullShape::new(
            vec![Vec4::ZERO, Vec4::X, Vec4::Y, Vec4::Z],
            vec![[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]],
            0.0,
        );
        let face_less_hull =
            ConvexHullShape::from_vertices(vec![Vec4::ZERO, Vec4::X, Vec4::Y, Vec4::ONE]);
        let sphere = SphereShape::new(Vec4::ZERO, 1.0);

        let shapes: Vec<&dyn Shape> = vec![
            &box_,
            &cylinder,
            &degenerate_cylinder,
            &triangle,
            &degenerate_triangle,
            &hull,
            &face_less_hull,
            &sphere,
        ];
        for shape in shapes {
            let expected = polytope_faces(shape);
            // Pre-filled buffer exercises slot clearing/truncation as well as
            // the first allocation-free reuse on the second call.
            let mut reused = vec![ShapeFace::default(); 24];
            for _ in 0..2 {
                assert_eq!(polytope_faces_into(shape, &mut reused), expected.is_some());
                match &expected {
                    Some(faces) => assert_eq!(&reused, faces),
                    None => assert!(reused.is_empty()),
                }
            }
        }
    }

    #[test]
    fn convex_radius_of_matches_shape_type() {
        assert_eq!(
            convex_radius_of(&BoxShape::with_convex_radius(Vec4::splat(1.0), 0.25)),
            0.25
        );
        assert_eq!(convex_radius_of(&SphereShape::new(Vec4::ZERO, 2.0)), 2.0);
        assert_eq!(
            convex_radius_of(&CapsuleShape::new(Vec4::ZERO, Vec4::Y, 1.5)),
            1.5
        );
    }
}
