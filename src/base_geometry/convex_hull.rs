//! Deterministic point-cloud convex hull construction.
//!
//! The original SDK builds hulls through `hkgpConvexHull` (whose implementation
//! is not shipped in the source distribution) and uses
//! `hkcdPlanarGeometryConvexHullUtil` as a robust fixed-precision model. This
//! module ports the needed subset: deduplicate inputs, derive a deterministic
//! initial simplex, then run a QuickHull-style visible-facet/horizon loop with
//! explicit index-order tie-breaks. Random simplification, plane merging,
//! Boolean operations and mesh decimation are intentionally not ported.
//!
//! Lower-dimensional inputs are supported: [`HullDimension::Point`] and
//! [`HullDimension::Line`] return extremal vertices with no faces, while
//! [`HullDimension::Plane`] returns the ordered 2D hull vertices and no faces.
//! Those results still drive `Aabb`/`support` correctly in `phys-shape`, but
//! have no closed volume.

use std::collections::BTreeSet;

use crate::base_math::{Vec4, Vec4Ext};

use crate::base_geometry::inner_sphere::calculate_inner_sphere;
use crate::base_geometry::weld::{WeldError, WeldOptions, weld_vertices};

/// Default weld tolerance applied before hull construction.
pub const DEFAULT_HULL_TOLERANCE: f32 = 1e-6;

/// Percentage of the hull inner-sphere radius used to cap both simplification
/// tolerance and convex radius (`hknpConvexShape.cpp:1294`, hardcoded in SDK).
pub const INNER_SPHERE_SIMPLIFICATION_PERCENTAGE: f32 = 0.05;

/// Maximum number of planes handled by the deterministic plane-merge subset.
const MAX_SIMPLIFY_PLANES: usize = 128;

const PLANE_DETERMINANT_EPSILON: f32 = 1e-6;

/// Deterministic subset of `hkgpConvexHull` simplification.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HullSimplifyConfig {
    /// Distance tolerance used for plane merging, rebuilding and decimation.
    pub tolerance: f32,
    /// Minimum normal dot product for two neighbouring faces to be merged.
    pub min_cos_angle: f32,
    /// Optional maximum vertex count. `None` keeps all vertices.
    pub max_vertices: Option<usize>,
    /// Merge near-coplanar faces before optional vertex decimation.
    pub merge_near_coplanar: bool,
    /// When non-negative, cap both the effective simplification tolerance and
    /// the convex radius to 5% of the hull inner-sphere radius
    /// (`hknpConvexShapeBuildConfig::m_limitSimplificationsBasedOnInnerSphereRadius`).
    /// The SDK treats the field as an enable flag only; the 5% ratio is fixed.
    /// Negative values disable the cap. Default: `-1.0`.
    pub limit_simplifications_based_on_inner_sphere_radius: f32,
}

impl Default for HullSimplifyConfig {
    fn default() -> Self {
        Self {
            tolerance: DEFAULT_HULL_TOLERANCE,
            min_cos_angle: 0.999,
            max_vertices: None,
            merge_near_coplanar: true,
            limit_simplifications_based_on_inner_sphere_radius: -1.0,
        }
    }
}

/// Dimension of the constructed hull.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HullDimension {
    Point,
    Line,
    Plane,
    Volume,
}

/// Errors from hull construction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HullError {
    EmptyInput,
    NonFinitePoint,
    Degenerate,
    InvalidConfig,
}

impl From<WeldError> for HullError {
    fn from(error: WeldError) -> Self {
        match error {
            WeldError::NonFinitePoint => HullError::NonFinitePoint,
            WeldError::InvalidThreshold | WeldError::IndexOutOfRange => HullError::Degenerate,
        }
    }
}

impl core::fmt::Display for HullError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for HullError {}

/// Vertices and outward-facing triangle faces of a convex hull.
#[derive(Clone, Debug, PartialEq)]
pub struct ConvexHull3D {
    vertices: Vec<Vec4>,
    faces: Vec<[u32; 3]>,
    dimension: HullDimension,
}

impl ConvexHull3D {
    #[inline]
    pub fn vertices(&self) -> &[Vec4] {
        &self.vertices
    }

    #[inline]
    pub fn faces(&self) -> &[[u32; 3]] {
        &self.faces
    }

    #[inline]
    pub fn dimension(&self) -> HullDimension {
        self.dimension
    }
}

/// Build a hull with [`DEFAULT_HULL_TOLERANCE`].
pub fn build_convex_hull(points: &[Vec4]) -> Result<ConvexHull3D, HullError> {
    build_convex_hull_with_tolerance(points, DEFAULT_HULL_TOLERANCE)
}

/// Build a hull after welding points within `tolerance`.
pub fn build_convex_hull_with_tolerance(
    points: &[Vec4],
    tolerance: f32,
) -> Result<ConvexHull3D, HullError> {
    let options = WeldOptions {
        threshold: tolerance,
        keep_vertex_order: true,
        ..WeldOptions::default()
    };
    let welded = weld_vertices(points, &[], options)?;
    let points = welded.vertices;
    if points.is_empty() {
        return Err(HullError::EmptyInput);
    }
    if points.len() == 1 {
        return Ok(ConvexHull3D {
            vertices: points,
            faces: Vec::new(),
            dimension: HullDimension::Point,
        });
    }

    let mut minimum = points[0];
    let mut maximum = points[0];
    for point in &points[1..] {
        minimum = minimum.min(*point);
        maximum = maximum.max(*point);
    }
    let extents = [
        maximum.x - minimum.x,
        maximum.y - minimum.y,
        maximum.z - minimum.z,
    ];
    let scale = extents[0].max(extents[1]).max(extents[2]);
    if scale <= f32::EPSILON {
        return Ok(ConvexHull3D {
            vertices: vec![points[0]],
            faces: Vec::new(),
            dimension: HullDimension::Point,
        });
    }
    let epsilon = scale * 1e-6;

    let axis = if extents[0] >= extents[1] && extents[0] >= extents[2] {
        0
    } else if extents[1] >= extents[2] {
        1
    } else {
        2
    };
    let (first, last) = extremes(&points, axis);
    if first == last {
        return Err(HullError::Degenerate);
    }
    let origin = points[first];
    let line = points[last] - origin;
    let line_length_sq = line.length_squared3();
    let unit_line = line.normalize_or_zero3();

    let mut farthest_index = 0usize;
    let mut farthest_distance_sq = -1.0f32;
    for (index, point) in points.iter().enumerate() {
        let distance_sq = line.cross3(*point - origin).length_squared3();
        if distance_sq > farthest_distance_sq {
            farthest_distance_sq = distance_sq;
            farthest_index = index;
        }
    }
    if farthest_distance_sq <= epsilon * epsilon * line_length_sq {
        return Ok(ConvexHull3D {
            vertices: vec![points[first], points[last]],
            faces: Vec::new(),
            dimension: HullDimension::Line,
        });
    }
    let second = farthest_index;
    let plane_normal = line.cross3(points[second] - origin).normalize_or_zero3();

    let mut third = 0usize;
    let mut plane_distance = -1.0f32;
    for (index, point) in points.iter().enumerate() {
        let distance = (plane_normal.dot3(*point - origin)).abs();
        if distance > plane_distance {
            plane_distance = distance;
            third = index;
        }
    }
    if plane_distance <= epsilon {
        let plane_v = plane_normal.cross3(unit_line).normalize_or_zero3();
        return Ok(convex_hull_2d(&points, origin, unit_line, plane_v));
    }

    let simplex = [first as u32, last as u32, second as u32, third as u32];
    let mut interior = Vec4::ZERO;
    for &index in &simplex {
        interior += points[index as usize];
    }
    interior *= 0.25;

    let mut facets = Vec::new();
    for face in [
        [simplex[0], simplex[1], simplex[2]],
        [simplex[0], simplex[1], simplex[3]],
        [simplex[0], simplex[2], simplex[3]],
        [simplex[1], simplex[2], simplex[3]],
    ] {
        if let Some(facet) = make_facet(&points, face, interior) {
            facets.push(facet);
        }
    }
    if facets.len() != 4 {
        return Err(HullError::Degenerate);
    }

    let mut centroid = Vec4::ZERO;
    for point in &points {
        centroid += *point;
    }
    centroid *= 1.0 / points.len() as f32;

    let mut processed = vec![false; points.len()];
    let mut guard = 0usize;
    let guard_limit = points.len() * 4 + 16;
    loop {
        rebuild_outside(&mut facets, &points, &processed, epsilon);
        let Some(facet_index) = facets.iter().position(|facet| !facet.outside.is_empty()) else {
            break;
        };
        let apex = facets[facet_index].outside[0];
        if processed[apex] {
            return Err(HullError::Degenerate);
        }

        let point = points[apex];
        let mut visible = vec![false; facets.len()];
        for (index, facet) in facets.iter().enumerate() {
            visible[index] = signed_distance(facet, point) > epsilon;
        }

        let mut horizon = BTreeSet::new();
        for (index, facet) in facets
            .iter()
            .enumerate()
            .filter(|(index, _)| visible[*index])
        {
            let vertices = facet.vertices;
            for edge in [
                (vertices[0], vertices[1]),
                (vertices[1], vertices[2]),
                (vertices[2], vertices[0]),
            ] {
                let shared_with_visible = facets.iter().enumerate().any(|(other, neighbor)| {
                    other != index && visible[other] && has_reversed_edge(neighbor.vertices, edge)
                });
                if !shared_with_visible {
                    horizon.insert(edge);
                }
            }
        }
        if horizon.is_empty() {
            processed[apex] = true;
            continue;
        }

        let mut next_facets: Vec<Facet> = facets
            .iter()
            .enumerate()
            .filter(|(index, _)| !visible[*index])
            .map(|(_, facet)| facet.clone())
            .collect();
        for (a, b) in horizon {
            if let Some(facet) = make_facet(&points, [a, b, apex as u32], centroid) {
                next_facets.push(facet);
            }
        }
        facets = next_facets;
        processed[apex] = true;
        guard += 1;
        if guard > guard_limit {
            return Err(HullError::Degenerate);
        }
    }

    if facets.is_empty() {
        return Err(HullError::Degenerate);
    }
    let mut used = BTreeSet::new();
    for facet in &facets {
        for &index in &facet.vertices {
            used.insert(index);
        }
    }
    let mut old_to_new = vec![u32::MAX; points.len()];
    let mut vertices = Vec::with_capacity(used.len());
    for (new_index, &old_index) in used.iter().enumerate() {
        old_to_new[old_index as usize] = new_index as u32;
        vertices.push(points[old_index as usize]);
    }
    let faces = facets
        .iter()
        .map(|facet| {
            [
                old_to_new[facet.vertices[0] as usize],
                old_to_new[facet.vertices[1] as usize],
                old_to_new[facet.vertices[2] as usize],
            ]
        })
        .collect();

    Ok(ConvexHull3D {
        vertices,
        faces,
        dimension: HullDimension::Volume,
    })
}

fn validate_simplify_config(config: &HullSimplifyConfig) -> Result<(), HullError> {
    if !config.tolerance.is_finite()
        || config.tolerance < 0.0
        || !config.min_cos_angle.is_finite()
        || config.min_cos_angle < -1.0
        || config.min_cos_angle > 1.0
        || config.max_vertices.is_some_and(|max| max < 4)
        || !config
            .limit_simplifications_based_on_inner_sphere_radius
            .is_finite()
    {
        return Err(HullError::InvalidConfig);
    }
    Ok(())
}

/// Merge adjacent near-coplanar faces by rebuilding from supporting planes.
///
/// The merged plane uses the original hull's maximum support distance along the
/// group's representative normal, so the resulting half-space intersection
/// does not cut off any original vertex.
pub fn merge_coplanar_planes(
    hull: &ConvexHull3D,
    tolerance: f32,
    min_cos_angle: f32,
) -> Result<ConvexHull3D, HullError> {
    let merged = merged_hull_planes(hull, tolerance, min_cos_angle)?;

    if merged.len() < 4 || merged.len() > MAX_SIMPLIFY_PLANES {
        return Err(HullError::Degenerate);
    }
    let candidates = intersect_planes(&merged, tolerance)?;
    build_convex_hull_with_tolerance(&candidates, tolerance)
}

/// Face planes of a volumetric hull, with coplanar adjacent triangles merged
/// back into one polygon plane.
///
/// This is the query-side counterpart of [`merge_coplanar_planes`]: the same
/// adjacency/union-find merge rule, but returning only the support planes
/// instead of rebuilding a hull. A plane is `Vec4(normal, w)` with `xyz` = unit
/// outward normal and `w = -normal·vertex`; a point is inside when
/// `dot4xyz1 = normal·p + w <= 0`. That is the plane convention expected by
/// [`deflected_sphere_cast`](crate::base_geometry::deflected_cast::deflected_sphere_cast)
/// and by [`calculate_inner_sphere`].
///
/// `tolerance` and `min_cos_angle` have the same meaning as in
/// [`HullSimplifyConfig`]; non-finite or out-of-range values report
/// [`HullError::InvalidConfig`]. Lower-dimensional hulls report
/// [`HullError::Degenerate`], as does a result outside the 4..=128 plane range.
pub fn hull_face_planes(
    hull: &ConvexHull3D,
    tolerance: f32,
    min_cos_angle: f32,
) -> Result<Vec<Vec4>, HullError> {
    let merged = merged_hull_planes(hull, tolerance, min_cos_angle)?;
    if merged.len() < 4 || merged.len() > MAX_SIMPLIFY_PLANES {
        return Err(HullError::Degenerate);
    }
    Ok(merged
        .into_iter()
        .map(|plane| Vec4::new(plane.normal.x, plane.normal.y, plane.normal.z, plane.offset))
        .collect())
}

/// Group triangle face planes into merged polygon planes (shared by
/// [`merge_coplanar_planes`] and [`hull_face_planes`]).
fn merged_hull_planes(
    hull: &ConvexHull3D,
    tolerance: f32,
    min_cos_angle: f32,
) -> Result<Vec<HullPlane>, HullError> {
    validate_simplify_config(&HullSimplifyConfig {
        tolerance,
        min_cos_angle,
        ..HullSimplifyConfig::default()
    })?;
    if hull.dimension() != HullDimension::Volume || hull.faces().len() > MAX_SIMPLIFY_PLANES {
        return Err(HullError::Degenerate);
    }

    let planes = planes_from_hull(hull)?;
    let mut parent: Vec<usize> = (0..planes.len()).collect();
    for left in 0..planes.len() {
        for right in (left + 1)..planes.len() {
            if !faces_share_edge(hull.faces()[left], hull.faces()[right]) {
                continue;
            }
            let cos_angle = planes[left].normal.dot3(planes[right].normal);
            let distance = (planes[left].offset - planes[right].offset * cos_angle).abs();
            if cos_angle >= min_cos_angle && distance <= tolerance {
                union_planes(&mut parent, left, right);
            }
        }
    }

    let mut groups: Vec<Vec<usize>> = vec![Vec::new(); planes.len()];
    for index in 0..planes.len() {
        let root = find_plane_root(&mut parent, index);
        groups[root].push(index);
    }

    let mut merged = Vec::new();
    for group in groups.into_iter().filter(|group| !group.is_empty()) {
        let normal = planes[group[0]].normal;
        let support = hull
            .vertices()
            .iter()
            .copied()
            .map(|vertex| normal.dot3(vertex))
            .fold(f32::NEG_INFINITY, f32::max);
        if !support.is_finite() {
            return Err(HullError::Degenerate);
        }
        let offset = -support;
        if merged.iter().any(|plane: &HullPlane| {
            plane.normal.dot3(normal) >= min_cos_angle && (plane.offset - offset).abs() <= tolerance
        }) {
            continue;
        }
        merged.push(HullPlane { normal, offset });
    }

    Ok(merged)
}

/// Move every face plane of a volumetric hull inward by `distance` and rebuild
/// the vertices (`hkgpConvexHull::absoluteScale(-distance, SKM_CLAMPED_PLANES)`
/// subset used by `hknpConvexShape::BuildConfig::m_shrinkByRadius`).
///
/// The hull-plane convention is `normal·p + offset <= 0`
/// inside, so shrinking moves the boundary to `offset + distance`. The result
/// is exact for boxes and axis-aligned half-extent hulls; general polytopes are
/// approximated by the plane-offset intersection. Lower-dimensional hulls and
/// zero distance return the original vertices. A distance that collapses the
/// hull reports [`HullError::Degenerate`] so callers can keep the input.
pub fn shrink_hull(hull: &ConvexHull3D, distance: f32) -> Result<ConvexHull3D, HullError> {
    if hull.dimension() != HullDimension::Volume {
        return Ok(hull.clone());
    }
    if !distance.is_finite() {
        return Err(HullError::InvalidConfig);
    }
    if distance == 0.0 {
        return Ok(hull.clone());
    }
    let mut planes = planes_from_hull(hull)?;
    for plane in &mut planes {
        plane.offset += distance;
        if !plane.offset.is_finite() {
            return Err(HullError::Degenerate);
        }
    }
    let candidates = intersect_planes(&planes, DEFAULT_HULL_TOLERANCE)?;
    build_convex_hull_with_tolerance(&candidates, DEFAULT_HULL_TOLERANCE)
}

/// Simplify a hull with the deterministic `base_geometry` subset.
///
/// Lower-dimensional hulls are returned unchanged. Degenerate intermediate
/// results are reported as [`HullError::Degenerate`]; callers may keep the
/// original hull when that happens.
pub fn simplify_convex_hull(
    hull: &ConvexHull3D,
    config: HullSimplifyConfig,
) -> Result<ConvexHull3D, HullError> {
    validate_simplify_config(&config)?;
    if hull.dimension() != HullDimension::Volume {
        return Ok(hull.clone());
    }

    let tolerance = if config.limit_simplifications_based_on_inner_sphere_radius >= 0.0 {
        config
            .tolerance
            .min(inner_sphere_radius(hull) * INNER_SPHERE_SIMPLIFICATION_PERCENTAGE)
    } else {
        config.tolerance
    };

    let mut current = hull.clone();
    if config.merge_near_coplanar && tolerance > 0.0 {
        current = merge_coplanar_planes(&current, tolerance, config.min_cos_angle)?;
    }
    if let Some(max_vertices) = config.max_vertices {
        current = decimate_vertices(&current, max_vertices, tolerance)?;
    }
    Ok(current)
}

#[derive(Clone, Copy, Debug)]
struct HullPlane {
    normal: Vec4,
    offset: f32,
}

fn planes_from_hull(hull: &ConvexHull3D) -> Result<Vec<HullPlane>, HullError> {
    let mut planes = Vec::with_capacity(hull.faces().len());
    for &[a_index, b_index, c_index] in hull.faces() {
        let (Some(&a), Some(&b), Some(&c)) = (
            hull.vertices().get(a_index as usize),
            hull.vertices().get(b_index as usize),
            hull.vertices().get(c_index as usize),
        ) else {
            return Err(HullError::Degenerate);
        };
        let cross = (b - a).cross3(c - a);
        if cross.length_squared3() <= f32::EPSILON {
            return Err(HullError::Degenerate);
        }
        let normal = cross.normalize_or_zero3();
        if !vec4_is_finite(normal) {
            return Err(HullError::Degenerate);
        }
        let plane = HullPlane {
            normal: Vec4::new(normal.x, normal.y, normal.z, 0.0),
            offset: -normal.dot3(a),
        };
        if !plane.offset.is_finite() {
            return Err(HullError::Degenerate);
        }
        planes.push(plane);
    }
    if planes.is_empty() {
        Err(HullError::Degenerate)
    } else {
        Ok(planes)
    }
}

/// Radius of the largest sphere inside `hull` (`getInnerSphereRadius` in
/// `hknpConvexShape.cpp:1223-1258`).
///
/// Face planes are converted to the inward-test convention used by
/// [`calculate_inner_sphere`] and the hull vertex centroid is used as the
/// initial center. Degenerate/low-dimensional hulls and solver failures fall
/// back to half of the smallest AABB extent, matching the SDK's
/// `calcInnerSphereAabb` fallback.
pub fn inner_sphere_radius(hull: &ConvexHull3D) -> f32 {
    let fallback = aabb_inner_sphere_radius(hull.vertices());
    let Ok(planes) = planes_from_hull(hull) else {
        return fallback;
    };
    if planes.len() < 4 {
        return fallback;
    }
    let mut center = Vec4::ZERO;
    center.w = 1.0;
    for &vertex in hull.vertices() {
        center.x += vertex.x;
        center.y += vertex.y;
        center.z += vertex.z;
    }
    let count = hull.vertices().len() as f32;
    center.x /= count;
    center.y /= count;
    center.z /= count;
    let planes: Vec<Vec4> = planes
        .iter()
        .map(|plane| Vec4::new(plane.normal.x, plane.normal.y, plane.normal.z, plane.offset))
        .collect();
    match calculate_inner_sphere(&planes, center) {
        Ok((_, radius)) if radius.is_finite() && radius > 0.0 => radius,
        _ => fallback,
    }
}

fn aabb_inner_sphere_radius(vertices: &[Vec4]) -> f32 {
    if vertices.is_empty() {
        return 0.0;
    }
    let mut min = Vec4::splat(f32::MAX);
    let mut max = Vec4::splat(f32::MIN);
    for &vertex in vertices {
        min.x = min.x.min(vertex.x);
        min.y = min.y.min(vertex.y);
        min.z = min.z.min(vertex.z);
        max.x = max.x.max(vertex.x);
        max.y = max.y.max(vertex.y);
        max.z = max.z.max(vertex.z);
    }
    let extent = (max.x - min.x).min(max.y - min.y).min(max.z - min.z);
    if extent.is_finite() && extent > 0.0 {
        extent * 0.5
    } else {
        0.0
    }
}

fn faces_share_edge(a: [u32; 3], b: [u32; 3]) -> bool {
    for index in 0..3 {
        let (u, v) = (a[index], a[(index + 1) % 3]);
        for other in 0..3 {
            if (b[other], b[(other + 1) % 3]) == (v, u) {
                return true;
            }
        }
    }
    false
}

fn find_plane_root(parent: &mut [usize], index: usize) -> usize {
    let mut root = index;
    while parent[root] != root {
        root = parent[root];
    }
    let mut cursor = index;
    while parent[cursor] != cursor {
        let next = parent[cursor];
        parent[cursor] = root;
        cursor = next;
    }
    root
}

fn union_planes(parent: &mut [usize], a: usize, b: usize) {
    let root_a = find_plane_root(parent, a);
    let root_b = find_plane_root(parent, b);
    if root_a < root_b {
        parent[root_b] = root_a;
    } else if root_b < root_a {
        parent[root_a] = root_b;
    }
}

fn intersect_planes(planes: &[HullPlane], tolerance: f32) -> Result<Vec<Vec4>, HullError> {
    let dedup_epsilon = tolerance.max(1e-6);
    let dedup_epsilon_sq = dedup_epsilon * dedup_epsilon;
    let inside_epsilon = tolerance + 1e-5;
    let mut points: Vec<Vec4> = Vec::new();

    for first in 0..planes.len() {
        for second in (first + 1)..planes.len() {
            for third in (second + 1)..planes.len() {
                let Some(point) = intersect_three(planes[first], planes[second], planes[third])
                else {
                    continue;
                };
                if !vec4_is_finite(point) {
                    continue;
                }
                if planes
                    .iter()
                    .any(|plane| plane.normal.dot3(point) + plane.offset > inside_epsilon)
                {
                    continue;
                }
                if points
                    .iter()
                    .any(|existing| (point - *existing).length_squared3() <= dedup_epsilon_sq)
                {
                    continue;
                }
                points.push(point);
            }
        }
    }

    if points.len() < 4 {
        Err(HullError::Degenerate)
    } else {
        Ok(points)
    }
}

fn intersect_three(a: HullPlane, b: HullPlane, c: HullPlane) -> Option<Vec4> {
    let cross_bc = b.normal.cross3(c.normal);
    let determinant = a.normal.dot3(cross_bc);
    if determinant.abs() <= PLANE_DETERMINANT_EPSILON {
        return None;
    }
    let cross_ca = c.normal.cross3(a.normal);
    let cross_ab = a.normal.cross3(b.normal);
    let point = (-a.offset * cross_bc - b.offset * cross_ca - c.offset * cross_ab) / determinant;
    Some(Vec4::new(point.x, point.y, point.z, 0.0))
}

fn decimate_vertices(
    hull: &ConvexHull3D,
    max_vertices: usize,
    tolerance: f32,
) -> Result<ConvexHull3D, HullError> {
    let mut current = hull.clone();
    while current.vertices().len() > max_vertices {
        let volume_before = (signed_volume6(&current) / 6.0).abs();
        let allowance = tolerance * surface_area(&current) + f32::EPSILON;
        let mut best: Option<(f32, usize, ConvexHull3D)> = None;

        for removed in 0..current.vertices().len() {
            let points: Vec<Vec4> = current
                .vertices()
                .iter()
                .enumerate()
                .filter(|(index, _)| *index != removed)
                .map(|(_, point)| *point)
                .collect();
            if points.len() < 4 {
                continue;
            }
            let Ok(candidate) = build_convex_hull_with_tolerance(&points, tolerance) else {
                continue;
            };
            if candidate.dimension() != HullDimension::Volume {
                continue;
            }
            let volume_after = (signed_volume6(&candidate) / 6.0).abs();
            if !volume_after.is_finite() || volume_after <= 0.0 {
                continue;
            }
            let loss = volume_before - volume_after;
            if loss < 0.0 || loss > allowance {
                continue;
            }
            if best.as_ref().is_none_or(|(best_loss, best_index, _)| {
                (loss, removed) < (*best_loss, *best_index)
            }) {
                best = Some((loss, removed, candidate));
            }
        }

        let Some((_, _, next)) = best else {
            break;
        };
        current = next;
    }
    Ok(current)
}

fn signed_volume6(hull: &ConvexHull3D) -> f32 {
    let mut sum = 0.0f32;
    for &[a, b, c] in hull.faces() {
        let (Some(&a), Some(&b), Some(&c)) = (
            hull.vertices().get(a as usize),
            hull.vertices().get(b as usize),
            hull.vertices().get(c as usize),
        ) else {
            return 0.0;
        };
        sum += a.dot3(b.cross3(c));
    }
    if sum.is_finite() { sum } else { 0.0 }
}

fn surface_area(hull: &ConvexHull3D) -> f32 {
    let mut sum = 0.0f32;
    for &[a, b, c] in hull.faces() {
        let (Some(&a), Some(&b), Some(&c)) = (
            hull.vertices().get(a as usize),
            hull.vertices().get(b as usize),
            hull.vertices().get(c as usize),
        ) else {
            return 0.0;
        };
        sum += (b - a).cross3(c - a).length3() * 0.5;
    }
    if sum.is_finite() { sum } else { 0.0 }
}

fn vec4_is_finite(point: Vec4) -> bool {
    point.x.is_finite() && point.y.is_finite() && point.z.is_finite() && point.w.is_finite()
}

#[derive(Clone, Debug)]
struct Facet {
    vertices: [u32; 3],
    normal: Vec4,
    offset: f32,
    outside: Vec<usize>,
}

fn make_facet(points: &[Vec4], vertices: [u32; 3], interior: Vec4) -> Option<Facet> {
    let a = points[vertices[0] as usize];
    let b = points[vertices[1] as usize];
    let c = points[vertices[2] as usize];
    let normal = (b - a).cross3(c - a);
    if normal.length_squared3() <= f32::EPSILON {
        return None;
    }
    let vertices = if normal.dot3(a - interior) < 0.0 {
        [vertices[0], vertices[2], vertices[1]]
    } else {
        vertices
    };
    let a = points[vertices[0] as usize];
    let b = points[vertices[1] as usize];
    let c = points[vertices[2] as usize];
    let mut normal = (b - a).cross3(c - a).normalize_or_zero3();
    normal.w = 0.0;
    Some(Facet {
        vertices,
        offset: -normal.dot3(a),
        normal,
        outside: Vec::new(),
    })
}

fn signed_distance(facet: &Facet, point: Vec4) -> f32 {
    facet.normal.dot3(point) + facet.offset
}

fn has_reversed_edge(vertices: [u32; 3], edge: (u32, u32)) -> bool {
    (vertices[0] == edge.1 && vertices[1] == edge.0)
        || (vertices[1] == edge.1 && vertices[2] == edge.0)
        || (vertices[2] == edge.1 && vertices[0] == edge.0)
}

fn rebuild_outside(facets: &mut [Facet], points: &[Vec4], processed: &[bool], epsilon: f32) {
    for facet in facets.iter_mut() {
        facet.outside.clear();
    }
    for (index, point) in points.iter().enumerate() {
        if processed[index] {
            continue;
        }
        let mut best = epsilon;
        let mut best_facet = None;
        for (facet_index, facet) in facets.iter().enumerate() {
            let distance = signed_distance(facet, *point);
            if distance > best {
                best = distance;
                best_facet = Some(facet_index);
            }
        }
        if let Some(facet_index) = best_facet {
            facets[facet_index].outside.push(index);
            continue;
        }
        for (facet_index, facet) in facets.iter().enumerate() {
            if signed_distance(facet, *point).abs() <= epsilon
                && point_outside_triangle(points, facet, *point, epsilon)
            {
                facets[facet_index].outside.push(index);
                break;
            }
        }
    }
}

fn point_outside_triangle(points: &[Vec4], facet: &Facet, point: Vec4, epsilon: f32) -> bool {
    let a = points[facet.vertices[0] as usize];
    let b = points[facet.vertices[1] as usize];
    let c = points[facet.vertices[2] as usize];
    let n = facet.normal;
    let ab = n.dot3((b - a).cross3(point - a));
    let bc = n.dot3((c - b).cross3(point - b));
    let ca = n.dot3((a - c).cross3(point - c));
    ab < -epsilon || bc < -epsilon || ca < -epsilon
}

fn extremes(points: &[Vec4], axis: usize) -> (usize, usize) {
    let component = |point: Vec4| match axis {
        0 => point.x,
        1 => point.y,
        _ => point.z,
    };
    let mut minimum = 0usize;
    let mut maximum = 0usize;
    for (index, &point) in points.iter().enumerate().skip(1) {
        let value = component(point);
        if value < component(points[minimum]) {
            minimum = index;
        }
        if value > component(points[maximum]) {
            maximum = index;
        }
    }
    (minimum, maximum)
}

fn convex_hull_2d(points: &[Vec4], origin: Vec4, u: Vec4, v: Vec4) -> ConvexHull3D {
    let mut projected: Vec<(f32, f32, usize)> = points
        .iter()
        .enumerate()
        .map(|(index, point)| {
            let relative = *point - origin;
            (u.dot3(relative), v.dot3(relative), index)
        })
        .collect();
    projected.sort_by(|a, b| {
        a.0.partial_cmp(&b.0)
            .unwrap()
            .then_with(|| a.1.partial_cmp(&b.1).unwrap())
            .then_with(|| a.2.cmp(&b.2))
    });
    if projected.len() <= 2 {
        return ConvexHull3D {
            vertices: projected
                .into_iter()
                .map(|(_, _, index)| points[index])
                .collect(),
            faces: Vec::new(),
            dimension: HullDimension::Plane,
        };
    }

    let mut lower = Vec::new();
    for index in 0..projected.len() {
        while lower.len() >= 2
            && cross2(
                projected[lower[lower.len() - 2]],
                projected[lower[lower.len() - 1]],
                projected[index],
            ) <= 0.0
        {
            lower.pop();
        }
        lower.push(index);
    }
    let mut upper = Vec::new();
    for index in (0..projected.len()).rev() {
        while upper.len() >= 2
            && cross2(
                projected[upper[upper.len() - 2]],
                projected[upper[upper.len() - 1]],
                projected[index],
            ) <= 0.0
        {
            upper.pop();
        }
        upper.push(index);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    let vertices = lower
        .into_iter()
        .map(|position| points[projected[position].2])
        .collect();
    ConvexHull3D {
        vertices,
        faces: Vec::new(),
        dimension: HullDimension::Plane,
    }
}

fn cross2(a: (f32, f32, usize), b: (f32, f32, usize), c: (f32, f32, usize)) -> f32 {
    (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base_math::Vec4Ext;

    fn cube() -> Vec<Vec4> {
        let h = 1.0;
        vec![
            Vec4::from_xyz(-h, -h, -h),
            Vec4::from_xyz(h, -h, -h),
            Vec4::from_xyz(h, h, -h),
            Vec4::from_xyz(-h, h, -h),
            Vec4::from_xyz(-h, -h, h),
            Vec4::from_xyz(h, -h, h),
            Vec4::from_xyz(h, h, h),
            Vec4::from_xyz(-h, h, h),
        ]
    }

    #[test]
    fn rejects_empty_input() {
        assert_eq!(build_convex_hull(&[]), Err(HullError::EmptyInput));
    }

    #[test]
    fn shrink_hull_moves_box_vertices_inward() {
        let hull = build_convex_hull(&cube()).unwrap();
        let shrunk = shrink_hull(&hull, 0.25).unwrap();
        let mut max_abs = 0.0f32;
        for vertex in shrunk.vertices() {
            max_abs = max_abs.max(vertex.x.abs());
            max_abs = max_abs.max(vertex.y.abs());
            max_abs = max_abs.max(vertex.z.abs());
        }
        assert!((max_abs - 0.75).abs() < 1e-4, "max_abs {max_abs}");
        assert_eq!(shrunk.vertices().len(), 8);
    }

    #[test]
    fn shrink_hull_zero_and_lower_dimension_are_noops() {
        let hull = build_convex_hull(&cube()).unwrap();
        assert_eq!(shrink_hull(&hull, 0.0).unwrap(), hull);
        let point = build_convex_hull(&[Vec4::ZERO]).unwrap();
        assert_eq!(shrink_hull(&point, 0.5).unwrap(), point);
        assert_eq!(shrink_hull(&hull, f32::NAN), Err(HullError::InvalidConfig));
    }

    #[test]
    fn handles_lower_dimensions() {
        let single = build_convex_hull(&[Vec4::from_xyz(0.0, 0.0, 0.0)]).unwrap();
        assert_eq!(single.dimension(), HullDimension::Point);
        assert_eq!(single.vertices().len(), 1);

        let line = build_convex_hull(&[
            Vec4::from_xyz(0.0, 0.0, 0.0),
            Vec4::from_xyz(2.0, 0.0, 0.0),
            Vec4::from_xyz(1.0, 0.0, 0.0),
        ])
        .unwrap();
        assert_eq!(line.dimension(), HullDimension::Line);
        assert_eq!(line.vertices().len(), 2);

        let plane = build_convex_hull(&[
            Vec4::from_xyz(0.0, 0.0, 0.0),
            Vec4::from_xyz(2.0, 0.0, 0.0),
            Vec4::from_xyz(2.0, 1.0, 0.0),
            Vec4::from_xyz(0.0, 1.0, 0.0),
            Vec4::from_xyz(1.0, 0.5, 0.0),
        ])
        .unwrap();
        assert_eq!(plane.dimension(), HullDimension::Plane);
        assert_eq!(plane.vertices().len(), 4);
        assert!(plane.faces().is_empty());
    }

    #[test]
    fn builds_cube_with_outward_faces() {
        let hull = build_convex_hull(&cube()).unwrap();
        assert_eq!(hull.dimension(), HullDimension::Volume);
        assert_eq!(hull.vertices().len(), 8);
        assert_eq!(hull.faces().len(), 12);
        let mut six_volume = 0.0f32;
        for &[a, b, c] in hull.faces() {
            let pa = hull.vertices()[a as usize];
            let pb = hull.vertices()[b as usize];
            let pc = hull.vertices()[c as usize];
            six_volume += pa.dot3(pb.cross3(pc));
        }
        assert!((six_volume / 6.0 - 8.0).abs() < 1e-3);
    }

    #[test]
    fn ignores_duplicates_and_interior_points() {
        let mut points = cube();
        points.push(Vec4::from_xyz(0.0, 0.0, 0.0));
        points.extend(cube());
        let hull = build_convex_hull(&points).unwrap();
        assert_eq!(hull.dimension(), HullDimension::Volume);
        assert_eq!(hull.vertices().len(), 8);
        assert_eq!(hull.faces().len(), 12);
    }

    #[test]
    fn inner_sphere_radius_matches_cube_half_extent() {
        let hull = build_convex_hull(&cube()).unwrap();
        let radius = inner_sphere_radius(&hull);
        assert!((radius - 1.0).abs() <= 0.01, "radius {radius}");
    }

    #[test]
    fn inner_sphere_radius_falls_back_for_lower_dimensions() {
        let line =
            build_convex_hull(&[Vec4::from_xyz(0.0, 0.0, 0.0), Vec4::from_xyz(2.0, 0.0, 0.0)])
                .unwrap();
        assert_eq!(inner_sphere_radius(&line), 0.0);
    }

    #[test]
    fn inner_sphere_limit_caps_simplification_tolerance() {
        let mut points = cube();
        points.push(Vec4::from_xyz(0.0, 0.0, 1.01));
        let hull = build_convex_hull(&points).unwrap();
        let radius = inner_sphere_radius(&hull);
        assert!(radius > 0.0 && radius <= 1.0 + 1e-3, "radius {radius}");
        let config = HullSimplifyConfig {
            tolerance: 0.1,
            max_vertices: Some(8),
            ..HullSimplifyConfig::default()
        };
        let limited = simplify_convex_hull(
            &hull,
            HullSimplifyConfig {
                limit_simplifications_based_on_inner_sphere_radius: 0.05,
                ..config
            },
        )
        .unwrap();
        let capped_tolerance = config
            .tolerance
            .min(radius * INNER_SPHERE_SIMPLIFICATION_PERCENTAGE);
        let explicit = simplify_convex_hull(
            &hull,
            HullSimplifyConfig {
                tolerance: capped_tolerance,
                ..config
            },
        )
        .unwrap();
        assert_eq!(limited, explicit);
    }

    #[test]
    fn nan_inner_sphere_limit_is_rejected() {
        let hull = build_convex_hull(&cube()).unwrap();
        let config = HullSimplifyConfig {
            limit_simplifications_based_on_inner_sphere_radius: f32::NAN,
            ..HullSimplifyConfig::default()
        };
        assert_eq!(
            simplify_convex_hull(&hull, config),
            Err(HullError::InvalidConfig)
        );
    }

    #[test]
    fn builds_tetrahedron() {
        let hull = build_convex_hull(&[
            Vec4::from_xyz(0.0, 0.0, 0.0),
            Vec4::from_xyz(1.0, 0.0, 0.0),
            Vec4::from_xyz(0.0, 1.0, 0.0),
            Vec4::from_xyz(0.0, 0.0, 1.0),
        ])
        .unwrap();
        assert_eq!(hull.dimension(), HullDimension::Volume);
        assert_eq!(hull.faces().len(), 4);
    }

    #[test]
    fn is_deterministic() {
        assert_eq!(build_convex_hull(&cube()), build_convex_hull(&cube()));
    }

    fn octagonal_prism(radius: f32, half_z: f32) -> Vec<Vec4> {
        let mut points = Vec::new();
        for index in 0..8 {
            let angle = index as f32 * core::f32::consts::TAU / 8.0;
            let x = radius * angle.cos();
            let y = radius * angle.sin();
            points.push(Vec4::from_xyz(x, y, -half_z));
            points.push(Vec4::from_xyz(x, y, half_z));
        }
        points
    }

    #[test]
    fn merges_near_coplanar_top_faces() {
        let mut points = cube();
        points.push(Vec4::from_xyz(0.0, 0.0, 1.01));
        let hull = build_convex_hull(&points).unwrap();
        assert_eq!(hull.vertices().len(), 9);

        let merged = merge_coplanar_planes(&hull, 0.02, 0.999).unwrap();
        assert_eq!(merged.dimension(), HullDimension::Volume);
        assert_eq!(merged.vertices().len(), 8);
        let original_volume = (signed_volume6(&hull) / 6.0).abs();
        let merged_volume = (signed_volume6(&merged) / 6.0).abs();
        assert!(merged_volume >= original_volume - 1e-4);
    }

    #[test]
    fn decimates_vertex_subset_deterministically() {
        let hull = build_convex_hull(&octagonal_prism(1.0, 1.0)).unwrap();
        let original_vertices = hull.vertices().len();
        let original_volume = (signed_volume6(&hull) / 6.0).abs();
        let config = HullSimplifyConfig {
            tolerance: 0.1,
            max_vertices: Some(8),
            merge_near_coplanar: false,
            ..HullSimplifyConfig::default()
        };

        let first = simplify_convex_hull(&hull, config).unwrap();
        assert_eq!(first, simplify_convex_hull(&hull, config).unwrap());
        assert!(first.vertices().len() <= 8);
        assert!(first.vertices().len() < original_vertices);
        let simplified_volume = (signed_volume6(&first) / 6.0).abs();
        assert!(simplified_volume <= original_volume + 1e-4);
        assert!(simplified_volume > 0.0);
    }

    #[test]
    fn simplify_rejects_invalid_config() {
        let hull = build_convex_hull(&cube()).unwrap();
        for config in [
            HullSimplifyConfig {
                tolerance: -0.1,
                ..HullSimplifyConfig::default()
            },
            HullSimplifyConfig {
                min_cos_angle: 1.1,
                ..HullSimplifyConfig::default()
            },
            HullSimplifyConfig {
                max_vertices: Some(3),
                ..HullSimplifyConfig::default()
            },
        ] {
            assert_eq!(
                simplify_convex_hull(&hull, config),
                Err(HullError::InvalidConfig)
            );
        }
    }

    #[test]
    fn simplify_leaves_lower_dimensions_unchanged() {
        let line =
            build_convex_hull(&[Vec4::from_xyz(0.0, 0.0, 0.0), Vec4::from_xyz(2.0, 0.0, 0.0)])
                .unwrap();
        let config = HullSimplifyConfig {
            max_vertices: Some(4),
            ..HullSimplifyConfig::default()
        };
        assert_eq!(simplify_convex_hull(&line, config).unwrap(), line);
    }

    #[test]
    fn merging_all_faces_is_reported_as_degenerate() {
        let hull = build_convex_hull(&cube()).unwrap();
        assert_eq!(
            merge_coplanar_planes(&hull, 0.02, -1.0).unwrap_err(),
            HullError::Degenerate
        );
    }
}
