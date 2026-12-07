//! Scaled convex decorator (`hknpScaledConvexShape`).
//!
//! Port of `Collide/Shape/Decorator/Scaled/hknpScaledConvexShape.{h,inl,cpp}`
//! and `hknpShapeUtil::calcScalingParameters`. A scaled convex shape wraps a
//! convex child with a scale and an offset applied to every vertex. The convex
//! radius is carried separately and scaled by the derived parameters.
//!
//! The decorator is constructed explicitly. It never changes an existing
//! shape or world default; the deterministic golden trace and all other
//! shape paths are untouched.

use core::any::Any;
use core::fmt;
use std::sync::Arc;

use glam::{Mat3, Vec3A, Vec4};

use crate::base_math::{Aabb, Mat3Ext, Transform, Vec4Ext};
use crate::phys_types::{CollisionDispatchType, ShapeFlags, ShapeType};

use crate::phys_shape::{
    MassConfig, MassError, MassProperties, Shape, convex_vertices_into, transform_aabb,
};

/// How the scale applies to the child's convex radius
/// (`hknpShape::ScaleMode`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ScaleMode {
    /// Scale the collision surface, taking both vertices and convex radius
    /// into account (`hknpShape::SCALE_SURFACE`, the SDK default).
    #[default]
    ScaleSurface,
    /// Scale vertices only, leaving the radius untouched
    /// (`hknpShape::SCALE_VERTICES`).
    ScaleVertices,
}

/// Construction failure for [`ScaledConvexShape`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScaledShapeError {
    /// The wrapped shape is not convex.
    NonConvexChild,
    /// The scale contains a non-finite component.
    InvalidScale,
    /// The child's convex radius is negative or non-finite.
    InvalidRadius,
    /// The child's vertices are invalid for scaling.
    InvalidChild,
}

impl fmt::Display for ScaledShapeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonConvexChild => f.write_str("scaled shape requires a convex child"),
            Self::InvalidScale => f.write_str("scale must be finite"),
            Self::InvalidRadius => f.write_str("convex radius must be finite and non-negative"),
            Self::InvalidChild => f.write_str("child shape has invalid vertices"),
        }
    }
}

impl std::error::Error for ScaledShapeError {}

/// Derived scaling parameters (`hknpScaledConvexShapeBase::m_scale`,
/// `m_translation` and `m_convexRadius`).
#[derive(Clone, Copy, Debug, PartialEq)]
struct ScalingParameters {
    scale: Vec4,
    translation: Vec4,
    radius: f32,
    uniform_positive: bool,
    mirroring: bool,
}

/// Compute the SDK scale, offset and radius from a child vertex list.
///
/// Port of `hknpShapeUtil.cpp:1758-1854`. The vertex list is the child's nominal
/// geometry (convex radius excluded). Spheres and capsules have at most two
/// vertices and are always uniformly scaled by the X component.
fn calc_scaling_parameters(
    vertices: &[Vec4],
    mode: ScaleMode,
    requested_scale: Vec4,
    radius: f32,
) -> Result<ScalingParameters, ScaledShapeError> {
    if !requested_scale.x.is_finite()
        || !requested_scale.y.is_finite()
        || !requested_scale.z.is_finite()
    {
        return Err(ScaledShapeError::InvalidScale);
    }
    if !radius.is_finite() || radius < 0.0 {
        return Err(ScaledShapeError::InvalidRadius);
    }
    if vertices.is_empty()
        || vertices
            .iter()
            .any(|v| !v.x.is_finite() || !v.y.is_finite() || !v.z.is_finite())
    {
        return Err(ScaledShapeError::InvalidChild);
    }

    // Ensure non-zero scale while preserving the sign (hkVector4 minScale).
    let min_scale = 0.001f32;
    let scale_abs = Vec4::from_xyz(
        requested_scale.x.abs().max(min_scale),
        requested_scale.y.abs().max(min_scale),
        requested_scale.z.abs().max(min_scale),
    );
    let mut scale = Vec4::from_xyz(
        if requested_scale.x < 0.0 {
            -scale_abs.x
        } else {
            scale_abs.x
        },
        if requested_scale.y < 0.0 {
            -scale_abs.y
        } else {
            scale_abs.y
        },
        if requested_scale.z < 0.0 {
            -scale_abs.z
        } else {
            scale_abs.z
        },
    );
    let mut scaled_radius = radius;
    let mut translation = Vec4::ZERO;

    if vertices.len() <= 2 {
        // Spheres/capsules: uniform scale from X, radius scaled directly.
        scaled_radius *= scale_abs.x;
        scale = Vec4::splat(scale.x);
    } else if mode == ScaleMode::ScaleSurface
        && radius != 0.0
        && !scale.all_equal3(Vec4::ONE, f32::EPSILON)
    {
        let mut nominal = Aabb::from_point(vertices[0]);
        for &vertex in &vertices[1..] {
            nominal.include_point(vertex);
        }
        let half = nominal.half_extents();
        let center = nominal.center();

        let surface_half_extents_abs = Vec3A::new(
            (half.x + radius) * scale_abs.x,
            (half.y + radius) * scale_abs.y,
            (half.z + radius) * scale_abs.z,
        );
        let surface_inset_abs = if radius >= surface_half_extents_abs.x
            || radius >= surface_half_extents_abs.y
            || radius >= surface_half_extents_abs.z
        {
            surface_half_extents_abs
                .x
                .min(surface_half_extents_abs.y)
                .min(surface_half_extents_abs.z)
        } else {
            radius
        };

        let vertex_half_extents_abs = Vec3A::new(
            surface_half_extents_abs.x - surface_inset_abs,
            surface_half_extents_abs.y - surface_inset_abs,
            surface_half_extents_abs.z - surface_inset_abs,
        );
        let vertex_scale_abs = Vec4::from_xyz(
            (vertex_half_extents_abs.x / half.x).max(min_scale),
            (vertex_half_extents_abs.y / half.y).max(min_scale),
            (vertex_half_extents_abs.z / half.z).max(min_scale),
        );
        let vertex_scale = Vec4::from_xyz(
            if scale.x < 0.0 {
                -vertex_scale_abs.x
            } else {
                vertex_scale_abs.x
            },
            if scale.y < 0.0 {
                -vertex_scale_abs.y
            } else {
                vertex_scale_abs.y
            },
            if scale.z < 0.0 {
                -vertex_scale_abs.z
            } else {
                vertex_scale_abs.z
            },
        );
        let scale_diff = scale - vertex_scale;
        translation = Vec4::from_xyz(
            center.x * scale_diff.x,
            center.y * scale_diff.y,
            center.z * scale_diff.z,
        );
        scale = vertex_scale;
        scaled_radius = surface_inset_abs;
    }

    // hknpScaledConvexShape caches these on construction.
    let uniform_positive = scale.x == scale.y && scale.y == scale.z && scale.x >= 0.0;
    let negative_axes =
        usize::from(scale.x < 0.0) + usize::from(scale.y < 0.0) + usize::from(scale.z < 0.0);

    Ok(ScalingParameters {
        scale,
        translation,
        radius: scaled_radius,
        uniform_positive,
        mirroring: negative_axes % 2 == 1,
    })
}

/// A convex shape with a scale and offset applied to its vertices
/// (`hknpScaledConvexShape`).
#[derive(Clone, Debug)]
pub struct ScaledConvexShape {
    child: Arc<dyn Shape>,
    scale: Vec4,
    translation: Vec4,
    convex_radius: f32,
    uniform_positive: bool,
    mirroring: bool,
}

impl ScaledConvexShape {
    /// Build a scaled convex decorator.
    ///
    /// `ScaleSurface` is the SDK default. The wrapper is immutable: changing
    /// the scale requires constructing a new shape.
    pub fn new(
        child: Arc<dyn Shape>,
        scale: Vec4,
        mode: ScaleMode,
    ) -> Result<Self, ScaledShapeError> {
        if child.dispatch_type() != CollisionDispatchType::Convex {
            return Err(ScaledShapeError::NonConvexChild);
        }
        let radius = convex_radius_of_child(child.as_ref())?;
        let mut vertices = Vec::new();
        if !convex_vertices_into(child.as_ref(), &mut vertices) {
            return Err(ScaledShapeError::InvalidChild);
        }
        let derived = calc_scaling_parameters(&vertices, mode, scale, radius)?;
        Ok(Self {
            child,
            scale: derived.scale,
            translation: derived.translation,
            convex_radius: derived.radius,
            uniform_positive: derived.uniform_positive,
            mirroring: derived.mirroring,
        })
    }

    /// The wrapped convex shape.
    pub fn child(&self) -> &dyn Shape {
        self.child.as_ref()
    }

    /// Effective vertex scale after applying the SDK scaling parameters.
    pub fn scale(&self) -> Vec4 {
        self.scale
    }

    /// Offset applied after scaling vertices.
    pub fn translation(&self) -> Vec4 {
        self.translation
    }

    /// Convex radius after scaling (`getConvexRadius`).
    pub fn convex_radius(&self) -> f32 {
        self.convex_radius
    }

    /// Whether the effective scale is uniform and positive
    /// (`isScaleUniformPositive`).
    pub fn is_scale_uniform_positive(&self) -> bool {
        self.uniform_positive
    }

    /// Whether the effective scale mirrors the shape (`isScaleMirroring`).
    pub fn is_scale_mirroring(&self) -> bool {
        self.mirroring
    }

    /// `m_translation + m_scale * vertex` (`scaleVertex`).
    pub(crate) fn scale_vertex(&self, vertex: Vec4) -> Vec4 {
        Vec4::from_xyz(
            self.translation.x + self.scale.x * vertex.x,
            self.translation.y + self.scale.y * vertex.y,
            self.translation.z + self.scale.z * vertex.z,
        )
    }

    /// Write the scaled child vertices into `out` (no convex radius).
    pub(crate) fn write_vertices_into(&self, out: &mut Vec<Vec4>) -> bool {
        if !convex_vertices_into(self.child.as_ref(), out) {
            return false;
        }
        for vertex in out.iter_mut() {
            *vertex = self.scale_vertex(*vertex);
        }
        true
    }

    /// Child AABB without its convex radius, in child-local space.
    fn child_nominal_aabb(&self) -> Aabb {
        let child_radius = convex_radius_of_child(self.child.as_ref()).unwrap_or(0.0);
        let child_aabb = self.child.aabb();
        let center = child_aabb.center();
        let min = Vec4::from_xyz(
            (child_aabb.min.x + child_radius).min(center.x),
            (child_aabb.min.y + child_radius).min(center.y),
            (child_aabb.min.z + child_radius).min(center.z),
        );
        let max = Vec4::from_xyz(
            (child_aabb.max.x - child_radius).max(center.x),
            (child_aabb.max.y - child_radius).max(center.y),
            (child_aabb.max.z - child_radius).max(center.z),
        );
        Aabb::new(min, max)
    }
}

fn convex_radius_of_child(shape: &dyn Shape) -> Result<f32, ScaledShapeError> {
    let radius = crate::phys_shape::convex_radius_of(shape);
    if !radius.is_finite() || radius < 0.0 {
        Err(ScaledShapeError::InvalidRadius)
    } else {
        Ok(radius)
    }
}

/// Transform a plane normal by the inverse-transpose of `scale` and normalize.
fn inverse_scale_normal(normal: Vec4, scale: Vec4) -> Vec4 {
    let transformed = Vec4::from_xyz(normal.x / scale.x, normal.y / scale.y, normal.z / scale.z);
    transformed.normalize_or_zero3()
}

/// Apply `hkMassProperties::applyScale` to mass properties.
///
/// Port of `hkInertiaTensorComputer.cpp:1733-1795`, including the separate
/// uniform and non-uniform inertia branches and the zero-divisor fallbacks
/// used by the SDK's AABB-derived `massScale`.
fn apply_scale(
    volume: f32,
    mass: f32,
    center_of_mass: Vec4,
    inertia: Mat3,
    scale: Vec4,
) -> (f32, f32, Vec4, Mat3) {
    let scale_factor = (scale.x * scale.y * scale.z).abs();
    let scaled_center = Vec4::from_xyz(
        center_of_mass.x * scale.x,
        center_of_mass.y * scale.y,
        center_of_mass.z * scale.z,
    );

    let scaled_inertia = if scale.x == scale.y && scale.y == scale.z {
        inertia * (scale_factor * scale.x * scale.x)
    } else {
        let ix = inertia.element_sdk(0, 0);
        let iy = inertia.element_sdk(1, 1);
        let iz = inertia.element_sdk(2, 2);
        let dx_no_mass = 0.5 * (iy + iz - ix);
        let dy_no_mass = 0.5 * (ix + iz - iy);
        let dz_no_mass = 0.5 * (ix + iy - iz);
        let sx2 = scale.x * scale.x;
        let sy2 = scale.y * scale.y;
        let sz2 = scale.z * scale.z;

        let sxx = scale_factor * (sy2 * dy_no_mass + sz2 * dz_no_mass);
        let syy = scale_factor * (sx2 * dx_no_mass + sz2 * dz_no_mass);
        let szz = scale_factor * (sx2 * dx_no_mass + sy2 * dy_no_mass);
        let sxy = scale_factor * scale.x * scale.y * inertia.element_sdk(0, 1);
        let sxz = scale_factor * scale.x * scale.z * inertia.element_sdk(0, 2);
        let syz = scale_factor * scale.y * scale.z * inertia.element_sdk(1, 2);

        let mut result = inertia;
        result.set_element_sdk(0, 0, sxx);
        result.set_element_sdk(1, 1, syy);
        result.set_element_sdk(2, 2, szz);
        result.set_element_sdk(0, 1, sxy);
        result.set_element_sdk(1, 0, sxy);
        result.set_element_sdk(0, 2, sxz);
        result.set_element_sdk(2, 0, sxz);
        result.set_element_sdk(1, 2, syz);
        result.set_element_sdk(2, 1, syz);
        result
    };

    (
        volume * scale_factor,
        mass * scale_factor,
        scaled_center,
        scaled_inertia,
    )
}

impl Shape for ScaledConvexShape {
    fn shape_type(&self) -> ShapeType {
        ShapeType::ScaledConvex
    }

    fn dispatch_type(&self) -> CollisionDispatchType {
        CollisionDispatchType::Convex
    }

    fn flags(&self) -> ShapeFlags {
        let mut flags = ShapeFlags::IS_CONVEX_SHAPE
            | ShapeFlags::USE_SINGLE_POINT_MANIFOLD
            | ShapeFlags::HAS_SURFACE_VELOCITY;
        if self
            .child
            .flags()
            .contains(ShapeFlags::IS_CONVEX_POLYTOPE_SHAPE)
        {
            flags |= ShapeFlags::IS_CONVEX_POLYTOPE_SHAPE;
        }
        flags
    }

    fn aabb(&self) -> Aabb {
        let child_aabb = self.child_nominal_aabb();
        let mut result = Aabb::EMPTY;
        for x in [child_aabb.min.x, child_aabb.max.x] {
            for y in [child_aabb.min.y, child_aabb.max.y] {
                for z in [child_aabb.min.z, child_aabb.max.z] {
                    result.include_point(self.scale_vertex(Vec4::from_xyz(x, y, z)));
                }
            }
        }
        result.expand_by(self.convex_radius);
        result
    }

    fn calc_aabb(&self, transform: &Transform) -> Aabb {
        // hkTransformUtil::_mulTransformWithScale: columns of the rotation are
        // scaled, and the shape offset is rotated by the original rotation.
        let rotation = transform.rotation;
        let scaled_rotation = Mat3Ext::from_cols_sdk(
            (rotation.x_axis * self.scale.x).extend(0.0),
            (rotation.y_axis * self.scale.y).extend(0.0),
            (rotation.z_axis * self.scale.z).extend(0.0),
        );
        let scaled_transform = Transform::new(
            scaled_rotation,
            transform.translation + rotation.rotate_sdk(self.translation),
        );
        let mut result = transform_aabb(&scaled_transform, &self.child_nominal_aabb());
        result.expand_by(self.convex_radius);
        result
    }

    fn bounding_radius(&self) -> f32 {
        // The public Shape trait has no pivot argument; SDK's calcBoundingRadius
        // accepts one, so this is the origin-pivot specialisation.
        let mut vertices = Vec::new();
        let mut max_distance_squared = 0.0f32;
        if self.write_vertices_into(&mut vertices) {
            for vertex in vertices {
                let diff = vertex - Vec4::ZERO;
                max_distance_squared = max_distance_squared.max(diff.dot3(diff));
            }
        }
        max_distance_squared.sqrt() + self.convex_radius
    }

    fn volume(&self) -> Option<f32> {
        self.child
            .volume()
            .map(|volume| volume * (self.scale.x * self.scale.y * self.scale.z).abs())
    }

    fn mass_properties(&self, config: MassConfig) -> Result<MassProperties, MassError> {
        let child_properties = self.child.mass_properties(config)?;

        // Derive the AABB scale/offset used by hknpScaledConvexShapeFunctions::
        // buildMassProperties (cpp:842-880). This differs from m_scale when a
        // convex radius is present.
        let child_nominal = self.child_nominal_aabb();
        let mut child_expanded = child_nominal;
        child_expanded.expand_by(convex_radius_of_child(self.child.as_ref()).unwrap_or(0.0));
        let mut scaled = child_nominal;
        scaled.expand_by(self.convex_radius);

        // Recompute the scaled AABB from the actual scaled nominal vertices.
        let mut scaled_vertices = Vec::new();
        if self.write_vertices_into(&mut scaled_vertices) {
            let mut rebuilt = Aabb::from_point(scaled_vertices[0]);
            for &vertex in &scaled_vertices[1..] {
                rebuilt.include_point(vertex);
            }
            rebuilt.expand_by(self.convex_radius);
            scaled = rebuilt;
        }

        let child_min = Vec4::from_xyz(
            child_expanded.min.x,
            child_expanded.min.y,
            child_expanded.min.z,
        );
        let child_max = Vec4::from_xyz(
            child_expanded.max.x,
            child_expanded.max.y,
            child_expanded.max.z,
        );
        let scaled_min = Vec4::from_xyz(scaled.min.x, scaled.min.y, scaled.min.z);
        let scaled_max = Vec4::from_xyz(scaled.max.x, scaled.max.y, scaled.max.z);
        let divisor = child_max - child_min;
        let mass_scale = Vec4::from_xyz(
            if divisor.x == 0.0 {
                0.0
            } else {
                (scaled_max.x - scaled_min.x) / divisor.x
            },
            if divisor.y == 0.0 {
                0.0
            } else {
                (scaled_max.y - scaled_min.y) / divisor.y
            },
            if divisor.z == 0.0 {
                0.0
            } else {
                (scaled_max.z - scaled_min.z) / divisor.z
            },
        );
        let offset_dividend = Vec4::from_xyz(
            child_max.x * scaled_min.x - child_min.x * scaled_max.x,
            child_max.y * scaled_min.y - child_min.y * scaled_max.y,
            child_max.z * scaled_min.z - child_min.z * scaled_max.z,
        );
        let mass_translation = Vec4::from_xyz(
            if divisor.x == 0.0 {
                0.0
            } else {
                offset_dividend.x / divisor.x
            },
            if divisor.y == 0.0 {
                0.0
            } else {
                offset_dividend.y / divisor.y
            },
            if divisor.z == 0.0 {
                0.0
            } else {
                offset_dividend.z / divisor.z
            },
        );

        let (volume, mass, center, inertia) = apply_scale(
            child_properties.volume,
            child_properties.mass,
            child_properties.center_of_mass,
            child_properties.inertia_tensor,
            mass_scale,
        );
        let center = center + mass_translation;

        // The child already validated `config`. Rebuilding through
        // `from_geometry` would overwrite an explicit mass with its original
        // value, whereas the SDK scales the resolved mass by the determinant.
        Ok(MassProperties {
            volume,
            mass,
            center_of_mass: center,
            inertia_tensor: inertia,
            major_axis_space: child_properties.major_axis_space,
        })
    }

    fn support(&self, direction: Vec4) -> Option<Vec4> {
        let local_direction = Vec4::from_xyz(
            direction.x * self.scale.x,
            direction.y * self.scale.y,
            direction.z * self.scale.z,
        );
        let vertex = self.child.support(local_direction)?;
        Some(self.scale_vertex(vertex))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Scale the child's nominal faces into the wrapper's local space.
pub(crate) fn write_scaled_faces_into(
    scaled: &ScaledConvexShape,
    out: &mut Vec<crate::phys_shape::ShapeFace>,
) -> bool {
    let child_faces = crate::phys_shape::polytope_faces_into(scaled.child(), out);
    if !child_faces {
        return false;
    }
    for face in out.iter_mut() {
        if scaled.is_scale_mirroring() {
            face.vertices.reverse();
        }
        for vertex in face.vertices.iter_mut() {
            *vertex = scaled.scale_vertex(*vertex);
        }
        if scaled.is_scale_uniform_positive() {
            // Uniform positive scaling leaves the outward direction unchanged.
        } else {
            face.normal = inverse_scale_normal(face.normal, scaled.scale());
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::phys_shape::{BoxShape, CapsuleShape, ShapeFace, SphereShape};

    fn scaled_box(half: Vec4, radius: f32, scale: Vec4, mode: ScaleMode) -> ScaledConvexShape {
        ScaledConvexShape::new(
            Arc::new(BoxShape::with_convex_radius(half, radius)),
            scale,
            mode,
        )
        .expect("scaled box")
    }

    #[test]
    fn surface_mode_scales_surface_and_keeps_radius_in_range() {
        let shape = scaled_box(
            Vec4::from_xyz(2.0, 1.0, 4.0),
            0.5,
            Vec4::from_xyz(2.0, 0.5, 1.0),
            ScaleMode::ScaleSurface,
        );
        // surface half extents: (2.5*2, 1.5*0.5, 4.5*1) = (5, .75, 4.5)
        // radius .5 fits every axis, so inset stays .5; vertex half extents
        // become (4.5, .25, 4) and the derived scale is (2.25, .25, 1).
        assert!((shape.convex_radius() - 0.5).abs() < 1e-6);
        assert!((shape.scale().x - 2.25).abs() < 1e-6);
        assert!((shape.scale().y - 0.25).abs() < 1e-6);
        assert!((shape.scale().z - 1.0).abs() < 1e-6);
        // center=(0,0,0), so translation is zero for this symmetric box.
        assert_eq!(shape.translation(), Vec4::ZERO);
    }

    #[test]
    fn vertices_mode_scales_vertices_only() {
        let shape = scaled_box(
            Vec4::from_xyz(2.0, 1.0, 4.0),
            0.5,
            Vec4::from_xyz(2.0, 0.5, 1.0),
            ScaleMode::ScaleVertices,
        );
        assert_eq!(shape.scale(), Vec4::from_xyz(2.0, 0.5, 1.0));
        assert_eq!(shape.convex_radius(), 0.5);
        assert_eq!(shape.translation(), Vec4::ZERO);
    }

    #[test]
    fn scale_is_clamped_and_mirroring_is_cached() {
        let shape = scaled_box(
            Vec4::ONE,
            0.0,
            Vec4::from_xyz(0.0, -2.0, -3.0),
            ScaleMode::ScaleVertices,
        );
        assert_eq!(shape.scale().x, 0.001);
        assert!(shape.scale().y < 0.0 && shape.scale().z < 0.0);
        assert!(!shape.is_scale_mirroring()); // two negative axes
        let mirrored = scaled_box(
            Vec4::ONE,
            0.0,
            Vec4::from_xyz(-1.0, 1.0, 1.0),
            ScaleMode::ScaleVertices,
        );
        assert!(mirrored.is_scale_mirroring());
        assert!(!mirrored.is_scale_uniform_positive());
    }

    #[test]
    fn sphere_scales_uniformly_from_x() {
        let shape = ScaledConvexShape::new(
            Arc::new(SphereShape::new(Vec4::ZERO, 2.0)),
            Vec4::from_xyz(3.0, -1.0, 0.5),
            ScaleMode::ScaleVertices,
        )
        .unwrap();
        assert_eq!(shape.scale(), Vec4::splat(3.0));
        assert_eq!(shape.convex_radius(), 6.0);
        assert!(shape.is_scale_uniform_positive());
    }

    #[test]
    fn capsule_scales_uniformly_from_x() {
        let shape = ScaledConvexShape::new(
            Arc::new(CapsuleShape::new(
                Vec4::ZERO,
                Vec4::from_xyz(0.0, 2.0, 0.0),
                1.0,
            )),
            Vec4::from_xyz(0.5, 4.0, 4.0),
            ScaleMode::ScaleSurface,
        )
        .unwrap();
        assert_eq!(shape.scale(), Vec4::splat(0.5));
        assert_eq!(shape.convex_radius(), 0.5);
    }

    #[test]
    fn rejects_non_convex_child_and_non_finite_scale() {
        assert_eq!(
            ScaledConvexShape::new(
                Arc::new(crate::phys_shape::CompoundShape::new(Vec::new())),
                Vec4::ONE,
                ScaleMode::ScaleSurface,
            )
            .err(),
            Some(ScaledShapeError::NonConvexChild)
        );
        assert_eq!(
            ScaledConvexShape::new(
                Arc::new(BoxShape::new(Vec4::ONE)),
                Vec4::new(f32::NAN, 1.0, 1.0, 0.0),
                ScaleMode::ScaleSurface,
            )
            .err(),
            Some(ScaledShapeError::InvalidScale)
        );
    }

    #[test]
    fn aabb_is_scaled_extents_expanded_by_radius() {
        let shape = scaled_box(
            Vec4::from_xyz(2.0, 1.0, 4.0),
            0.0,
            Vec4::from_xyz(2.0, 3.0, 0.5),
            ScaleMode::ScaleVertices,
        );
        let aabb = shape.aabb();
        assert!((aabb.min.x + 4.0).abs() < 1e-6);
        assert!((aabb.max.x - 4.0).abs() < 1e-6);
        assert!((aabb.min.y + 3.0).abs() < 1e-6);
        assert!((aabb.max.z - 2.0).abs() < 1e-6);
    }

    #[test]
    fn negative_scale_swaps_aabb_corners() {
        let shape = scaled_box(
            Vec4::from_xyz(1.0, 1.0, 1.0),
            0.0,
            Vec4::from_xyz(-2.0, 1.0, 1.0),
            ScaleMode::ScaleVertices,
        );
        let aabb = shape.aabb();
        assert!((aabb.min.x + 2.0).abs() < 1e-6);
        assert!((aabb.max.x - 2.0).abs() < 1e-6);
    }

    #[test]
    fn support_matches_scaled_child_support() {
        let shape = scaled_box(
            Vec4::from_xyz(1.0, 2.0, 3.0),
            0.0,
            Vec4::from_xyz(2.0, 0.5, -1.0),
            ScaleMode::ScaleVertices,
        );
        let direction = Vec4::new(1.0, -1.0, 1.0, 0.0);
        let point = shape.support(direction).unwrap();
        let expected = Vec4::from_xyz(2.0, -1.0, 3.0);
        assert_eq!(point, expected);
    }

    #[test]
    fn volume_and_radius_scale_with_the_shape() {
        let shape = scaled_box(
            Vec4::from_xyz(1.0, 2.0, 3.0),
            0.0,
            Vec4::from_xyz(2.0, 0.5, 1.0),
            ScaleMode::ScaleVertices,
        );
        assert_eq!(shape.volume(), Some(48.0));
        let radius = shape.bounding_radius();
        assert!((radius - (4.0f32 + 1.0 + 9.0).sqrt()).abs() < 1e-5);
    }

    #[test]
    fn mass_properties_match_directly_built_scaled_box() {
        let config = MassConfig::from_density(2.0);
        let shape = scaled_box(
            Vec4::from_xyz(1.0, 1.0, 1.0),
            0.0,
            Vec4::from_xyz(2.0, 3.0, 4.0),
            ScaleMode::ScaleVertices,
        );
        let direct = BoxShape::with_convex_radius(Vec4::from_xyz(2.0, 3.0, 4.0), 0.0)
            .mass_properties(config)
            .unwrap();
        let scaled = shape.mass_properties(config).unwrap();
        assert!((scaled.mass - direct.mass).abs() < 1e-4);
        assert!((scaled.volume - direct.volume).abs() < 1e-4);
        assert!(
            (scaled.inertia_tensor.element_sdk(0, 0) - direct.inertia_tensor.element_sdk(0, 0))
                .abs()
                < 1e-3
        );
    }

    #[test]
    fn scaled_faces_scale_vertices_and_reverse_mirror_winding() {
        let plain = scaled_box(
            Vec4::ONE,
            0.0,
            Vec4::from_xyz(2.0, 3.0, 4.0),
            ScaleMode::ScaleVertices,
        );
        let mut faces = Vec::new();
        assert!(write_scaled_faces_into(&plain, &mut faces));
        assert_eq!(faces.len(), 6);
        assert_eq!(faces[0].normal, Vec4::X);
        assert!(faces[0].vertices.contains(&Vec4::from_xyz(2.0, -3.0, -4.0)));

        let mirrored = scaled_box(
            Vec4::ONE,
            0.0,
            Vec4::from_xyz(-2.0, 3.0, 4.0),
            ScaleMode::ScaleVertices,
        );
        let mut mirrored_faces: Vec<ShapeFace> = Vec::new();
        assert!(write_scaled_faces_into(&mirrored, &mut mirrored_faces));
        assert_eq!(mirrored_faces[0].normal, Vec4::from_xyz(-1.0, 0.0, 0.0));
        assert!(
            mirrored_faces[0]
                .vertices
                .contains(&Vec4::from_xyz(-2.0, -3.0, -4.0))
        );
    }
}
