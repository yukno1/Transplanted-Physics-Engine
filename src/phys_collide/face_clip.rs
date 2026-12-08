//! Face-clip contact manifold generation (`hknpFaceClipConvexConvexManifoldGenerator` subset).
//!
//! The SDK's default convex-convex manifold generator is
//! `hknpFaceClipConvexConvexManifoldGenerator`: it picks a reference face on
//! one shape, clips the incident face of the other shape against the reference
//! face's side planes and emits up to four contact points into an
//! `hknpManifold`. Its implementation is not part of the SDK source
//! distribution, so this port implements the algorithm directly and matches
//! the SDK's observable conventions:
//!
//! - at most [`MAX_MANIFOLD_POINTS`] (= 4) points per manifold
//!   (`GenerateManifoldOutput::m_positionsAndDistances[4]`),
//! - the manifold normal points from B to A and positions lie on B
//!   (`hkcdManifold4` convention, see [`crate::phys_collide::Manifold`]),
//! - points farther than the collision tolerance are dropped.
//!
//! # Deviations from the SDK (documented in README)
//!
//! - Convex-radius rounding is applied along the manifold normal
//!   (`position += normal * radius_b`, `distance -= radius_a + radius_b`)
//!   instead of along each shape's own incident-face normal.
//! - When clipping yields more than four candidates, the reduction keeps the
//!   deepest point plus the extreme points along the manifold tangents, with
//!   deterministic tie-breaking; the SDK's `hkcdManifold4` quad reduction is
//!   not available for comparison.
//! - Pairs where no face aligns with the contact direction (edge/vertex
//!   contacts) fall back to the single-point GJK/EPA path in
//!   [`crate::phys_collide::narrowphase`].

use std::cell::RefCell;

use glam::Vec4;

use crate::base_math::{Mat3Ext, Transform, Vec4Ext};
use crate::phys_shape::{
    Shape, ShapeFace, convex_radius_of, has_polytope_faces, polytope_faces_into,
};

use crate::phys_collide::face_cache::ShapeFaceCacheSnapshot;
use crate::phys_collide::manifold::{ContactPoint, Manifold};

/// A face normal must align with the contact direction at least this closely
/// to serve as the reference face (about 5.7 degrees). Edge/vertex contacts
/// fall below the threshold and keep the single-point fallback.
const REFERENCE_DOT_MIN: f32 = 0.995;
/// Incident-face alignment threshold (about 11.5 degrees; keeps tessellated
/// cylinder sides eligible while excluding edge-ish face pairs).
const INCIDENT_DOT_MIN: f32 = 0.98;
/// Maximum manifold points (`hknpManifold` / `hkcdManifold4`).
pub(crate) const MAX_MANIFOLD_POINTS: usize = 4;
/// Squared distance below which consecutive clipped vertices are merged.
const DEDUP_EPSILON_SQ: f32 = 1e-18;
/// Denominator below which a clipping-plane intersection is skipped.
const CLIP_DENOM_EPSILON: f32 = 1e-12;

/// World-space face kept in a scratch slot (`normal`, plane offset, vertices).
#[derive(Default)]
struct WorldFace {
    normal: Vec4,
    offset: f32,
    vertices: Vec<Vec4>,
}

/// Ping-pong buffers for Sutherland-Hodgman clipping plus the dedup output.
#[derive(Default)]
struct ClipBuffers {
    current: Vec<Vec4>,
    next: Vec<Vec4>,
    dedup: Vec<Vec4>,
}

/// Reusable buffers for one face-clip query. Every vector keeps its capacity
/// across calls; only the final `Manifold.points` Vec is owned by the result.
#[derive(Default)]
struct FaceClipScratch {
    faces_a: Vec<ShapeFace>,
    faces_b: Vec<ShapeFace>,
    world_a: Vec<WorldFace>,
    world_b: Vec<WorldFace>,
    clip: ClipBuffers,
    points: Vec<ContactPoint>,
    keep: Vec<usize>,
}

// One scratch per thread: parallel narrow phase workers never share buffers,
// and the public narrow-phase API keeps its existing `&self` signatures.
thread_local! {
    static FACE_CLIP_SCRATCH: RefCell<FaceClipScratch> = RefCell::new(FaceClipScratch::default());
}

/// Generate a multi-point contact manifold by clipping the incident face of
/// one shape against the reference face of the other.
///
/// `contact_direction` is the approximate B→A direction from GJK/EPA (need
/// not be unit length). Returns `None` when either shape has no polygon
/// faces, no face pair aligns closely enough with the contact direction, or
/// the clip produces no point within `tolerance`; the caller falls back to
/// its single-point path in those cases.
#[cfg(test)]
pub(crate) fn face_clip_manifold(
    shape_a: &dyn Shape,
    transform_a: &Transform,
    shape_b: &dyn Shape,
    transform_b: &Transform,
    contact_direction: Vec4,
    tolerance: f32,
) -> Option<Manifold> {
    face_clip_manifold_cached(
        shape_a,
        transform_a,
        shape_b,
        transform_b,
        contact_direction,
        tolerance,
        0,
        0,
        None,
    )
}

/// Cached variant used by the opt-in world path. `version_a`/`version_b` are
/// the body shape versions used to build [`ShapeFaceCacheSnapshot`]; a miss
/// falls back to the unchanged per-query face enumeration.
#[allow(clippy::too_many_arguments)]
pub(crate) fn face_clip_manifold_cached(
    shape_a: &dyn Shape,
    transform_a: &Transform,
    shape_b: &dyn Shape,
    transform_b: &Transform,
    contact_direction: Vec4,
    tolerance: f32,
    version_a: u64,
    version_b: u64,
    cache: Option<&ShapeFaceCacheSnapshot>,
) -> Option<Manifold> {
    FACE_CLIP_SCRATCH.with(|cell| {
        face_clip_manifold_with(
            &mut cell.borrow_mut(),
            shape_a,
            transform_a,
            shape_b,
            transform_b,
            contact_direction,
            tolerance,
            version_a,
            version_b,
            cache,
        )
    })
}

/// Reference path for tests: a fresh scratch exercises the allocating
/// branches so they can be compared bit-for-bit with the thread-local path.
#[cfg(test)]
fn face_clip_manifold_fresh(
    shape_a: &dyn Shape,
    transform_a: &Transform,
    shape_b: &dyn Shape,
    transform_b: &Transform,
    contact_direction: Vec4,
    tolerance: f32,
) -> Option<Manifold> {
    let mut scratch = FaceClipScratch::default();
    face_clip_manifold_with(
        &mut scratch,
        shape_a,
        transform_a,
        shape_b,
        transform_b,
        contact_direction,
        tolerance,
        0,
        0,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn face_clip_manifold_with(
    scratch: &mut FaceClipScratch,
    shape_a: &dyn Shape,
    transform_a: &Transform,
    shape_b: &dyn Shape,
    transform_b: &Transform,
    contact_direction: Vec4,
    tolerance: f32,
    version_a: u64,
    version_b: u64,
    cache: Option<&ShapeFaceCacheSnapshot>,
) -> Option<Manifold> {
    let FaceClipScratch {
        faces_a,
        faces_b,
        world_a,
        world_b,
        clip,
        points,
        keep,
    } = scratch;

    if let Some(cache) = cache {
        if let (Some(a), Some(b)) = (
            cache.faces_for(shape_a, version_a),
            cache.faces_for(shape_b, version_b),
        ) {
            return face_clip_manifold_impl(
                world_a,
                world_b,
                clip,
                points,
                keep,
                shape_a,
                transform_a,
                shape_b,
                transform_b,
                contact_direction,
                tolerance,
                a,
                b,
            );
        }
    }

    // Allocation-free decline for face-less shapes (spheres, capsules,
    // face-less hulls) before enumerating either side.
    if !has_polytope_faces(shape_a) || !has_polytope_faces(shape_b) {
        return None;
    }
    if !polytope_faces_into(shape_a, faces_a) || !polytope_faces_into(shape_b, faces_b) {
        return None;
    }
    face_clip_manifold_impl(
        world_a,
        world_b,
        clip,
        points,
        keep,
        shape_a,
        transform_a,
        shape_b,
        transform_b,
        contact_direction,
        tolerance,
        faces_a.as_slice(),
        faces_b.as_slice(),
    )
}

#[allow(clippy::too_many_arguments)]
fn face_clip_manifold_impl(
    world_a: &mut Vec<WorldFace>,
    world_b: &mut Vec<WorldFace>,
    clip: &mut ClipBuffers,
    points: &mut Vec<ContactPoint>,
    keep: &mut Vec<usize>,
    shape_a: &dyn Shape,
    transform_a: &Transform,
    shape_b: &dyn Shape,
    transform_b: &Transform,
    contact_direction: Vec4,
    tolerance: f32,
    faces_a: &[ShapeFace],
    faces_b: &[ShapeFace],
) -> Option<Manifold> {
    if faces_a.is_empty() || faces_b.is_empty() {
        return None;
    }
    if contact_direction.dot3(contact_direction) < 1e-12 {
        return None;
    }
    let direction = contact_direction.normalize_or_zero3();
    let toward_b = -direction;

    fill_world_faces(faces_a, transform_a, world_a);
    fill_world_faces(faces_b, transform_b, world_b);

    // Reference candidates: on A the contact face points toward B
    // (`toward_b`), on B it points toward A (`direction`).
    let best_a = best_aligned_face(world_a, toward_b);
    let best_b = best_aligned_face(world_b, direction);
    if best_a.is_none_or(|(_, dot)| dot < REFERENCE_DOT_MIN)
        && best_b.is_none_or(|(_, dot)| dot < REFERENCE_DOT_MIN)
    {
        return None;
    }

    // Higher alignment wins; ties keep A as the reference.
    let reference_is_a = match (best_a, best_b) {
        (Some((_, dot_a)), Some((_, dot_b))) => dot_a >= dot_b,
        (Some(_), None) => true,
        (None, Some(_)) => false,
        (None, None) => return None,
    };

    let radius_a = convex_radius_of(shape_a);
    let radius_b = convex_radius_of(shape_b);
    points.clear();

    if reference_is_a {
        let WorldFace {
            normal: ref_normal,
            offset: ref_offset,
            vertices: ref_vertices,
        } = &world_a[best_a?.0];
        // Manifold normal points from B to A: opposite of A's outward normal.
        let normal = -*ref_normal;
        let incident = best_aligned_face(world_b, normal)?;
        if incident.1 < INCIDENT_DOT_MIN {
            return None;
        }
        let incident_vertices = &world_b[incident.0].vertices;
        let clipped = clip_against_reference(ref_vertices, *ref_normal, incident_vertices, clip)?;
        for &vertex in clipped {
            // Signed separation along the normal between B's incident point
            // and A's reference plane (negative = penetrating).
            let nominal = ref_normal.dot3(vertex) - *ref_offset;
            let distance = nominal - radius_a - radius_b;
            if distance <= tolerance {
                // Position on B's rounded surface: offset along the manifold
                // normal by B's convex radius.
                points.push(ContactPoint {
                    position: vertex + normal * radius_b,
                    distance,
                });
            }
        }
        Some(Manifold::new(normal, reduce_points(points, normal, keep)))
    } else {
        let WorldFace {
            normal: ref_normal,
            offset: ref_offset,
            vertices: ref_vertices,
        } = &world_b[best_b?.0];
        // B's outward contact face normal already points from B to A.
        let normal = *ref_normal;
        let incident = best_aligned_face(world_a, -normal)?;
        if incident.1 < INCIDENT_DOT_MIN {
            return None;
        }
        let incident_vertices = &world_a[incident.0].vertices;
        let clipped = clip_against_reference(ref_vertices, *ref_normal, incident_vertices, clip)?;
        for &vertex in clipped {
            let nominal = ref_normal.dot3(vertex) - *ref_offset;
            let distance = nominal - radius_a - radius_b;
            if distance <= tolerance {
                // Project the incident point on A onto B's reference plane and
                // offset by B's convex radius.
                points.push(ContactPoint {
                    position: vertex - normal * (nominal - radius_b),
                    distance,
                });
            }
        }
        Some(Manifold::new(normal, reduce_points(points, normal, keep)))
    }
}

/// Rotate a direction by the transform's rotation (unit vector stays unit).
fn rotate_direction(transform: &Transform, direction: Vec4) -> Vec4 {
    let rotated =
        transform
            .rotation
            .mul_vec_sdk(glam::Vec3::new(direction.x, direction.y, direction.z));
    Vec4::new(rotated.x, rotated.y, rotated.z, 0.0)
}

/// Fill reusable world-face slots: unit normal, plane offset
/// (`normal·v0`) and transformed vertices, in the same order as the local
/// face list.
fn fill_world_faces(faces: &[ShapeFace], transform: &Transform, out: &mut Vec<WorldFace>) {
    out.resize_with(faces.len(), WorldFace::default);
    for (slot, face) in out.iter_mut().zip(faces) {
        let normal = rotate_direction(transform, face.normal);
        slot.normal = normal;
        slot.vertices.clear();
        for vertex in &face.vertices {
            slot.vertices
                .push(crate::phys_collide::support::transform_point(
                    transform,
                    transform.rotation,
                    *vertex,
                ));
        }
        slot.offset = normal.dot3(slot.vertices[0]);
    }
}

/// Face whose world normal best matches `direction` (strictly greater wins,
/// so the first face of a tie is kept — deterministic).
fn best_aligned_face(world: &[WorldFace], direction: Vec4) -> Option<(usize, f32)> {
    let mut best: Option<(usize, f32)> = None;
    for (index, face) in world.iter().enumerate() {
        let dot = face.normal.dot3(direction);
        match best {
            Some((_, best_dot)) if dot <= best_dot => {}
            _ => best = Some((index, dot)),
        }
    }
    best
}

/// Clip `polygon` against the side planes of the reference face and drop
/// duplicate vertices. Returns `None` when the clip empties the polygon; the
/// returned slice lives in `buffers.dedup` until the next call.
fn clip_against_reference<'s>(
    ref_vertices: &[Vec4],
    ref_normal: Vec4,
    polygon: &[Vec4],
    buffers: &'s mut ClipBuffers,
) -> Option<&'s [Vec4]> {
    buffers.current.clear();
    buffers.current.extend_from_slice(polygon);
    let count = ref_vertices.len();
    for i in 0..count {
        if buffers.current.is_empty() {
            return None;
        }
        let edge = ref_vertices[(i + 1) % count] - ref_vertices[i];
        // Outward side-plane normal of a counter-clockwise face.
        let side_normal = edge.cross3(ref_normal);
        if side_normal.dot3(side_normal) < 1e-12 {
            continue;
        }
        let side_normal = side_normal.normalize_or_zero3();
        clip_polygon(
            &buffers.current,
            side_normal,
            ref_vertices[i],
            &mut buffers.next,
        );
        std::mem::swap(&mut buffers.current, &mut buffers.next);
    }
    if buffers.current.is_empty() {
        return None;
    }
    dedup_ring(&buffers.current, &mut buffers.dedup);
    Some(&buffers.dedup)
}

/// Sutherland-Hodgman polygon clip against one half plane
/// (`plane_normal·(p - plane_point) <= 0` is inside). Writes into reusable
/// `output` without changing the push order of the allocating path.
fn clip_polygon(polygon: &[Vec4], plane_normal: Vec4, plane_point: Vec4, output: &mut Vec<Vec4>) {
    output.clear();
    let count = polygon.len();
    if count == 0 {
        return;
    }
    for i in 0..count {
        let current = polygon[i];
        let next = polygon[(i + 1) % count];
        let current_distance = plane_normal.dot3(current - plane_point);
        let next_distance = plane_normal.dot3(next - plane_point);
        if current_distance <= 0.0 {
            output.push(current);
        }
        if (current_distance > 0.0) != (next_distance > 0.0) {
            let edge = next - current;
            let denom = plane_normal.dot3(edge);
            if denom.abs() > CLIP_DENOM_EPSILON {
                let t = -current_distance / denom;
                output.push(current + edge * t);
            }
        }
    }
}

/// Merge consecutive duplicate vertices (and a duplicated closing vertex)
/// into reusable `output`.
fn dedup_ring(vertices: &[Vec4], output: &mut Vec<Vec4>) {
    output.clear();
    for &vertex in vertices {
        if let Some(last) = output.last() {
            let delta = *last - vertex;
            if delta.dot3(delta) < DEDUP_EPSILON_SQ {
                continue;
            }
        }
        output.push(vertex);
    }
    if output.len() > 1 {
        let first = output[0];
        let last = output[output.len() - 1];
        let delta = first - last;
        if delta.dot3(delta) < DEDUP_EPSILON_SQ {
            output.pop();
        }
    }
}

/// Deterministic reduction to at most [`MAX_MANIFOLD_POINTS`]: the deepest
/// point plus the extreme points along the manifold tangents
/// ([`tangent_1`, `tangent_2`, `-tangent_1`, `-tangent_2`] preference order,
/// lowest index wins ties). `keep` is a reusable index buffer; the returned
/// point Vec is owned by the resulting manifold as before.
fn reduce_points(
    points: &[ContactPoint],
    normal: Vec4,
    keep: &mut Vec<usize>,
) -> Vec<ContactPoint> {
    if points.len() <= MAX_MANIFOLD_POINTS {
        return points.to_vec();
    }
    let (tangent_1, tangent_2) = contact_tangents(normal);
    let mut deepest = 0;
    for (index, point) in points.iter().enumerate() {
        if point.distance < points[deepest].distance {
            deepest = index;
        }
    }
    let reference = points[deepest].position;
    keep.clear();
    keep.push(deepest);
    for axis in [tangent_1, tangent_2, -tangent_1, -tangent_2] {
        let mut best: Option<(usize, f32)> = None;
        for (index, point) in points.iter().enumerate() {
            let dot = (point.position - reference).dot3(axis);
            match best {
                Some((_, best_dot)) if dot <= best_dot => {}
                _ => best = Some((index, dot)),
            }
        }
        if let Some((index, _)) = best {
            if !keep.contains(&index) {
                keep.push(index);
            }
        }
        if keep.len() == MAX_MANIFOLD_POINTS {
            break;
        }
    }
    keep.iter().map(|&index| points[index]).collect::<Vec<_>>()
}

/// Orthonormal tangent basis of `normal` (same fixed construction as
/// `phys_solver::contact_tangents`; duplicated here to keep the
/// `phys_collide` → `phys_solver` dependency direction one-way).
fn contact_tangents(normal: Vec4) -> (Vec4, Vec4) {
    let reference = if normal.x.abs() < 0.9 {
        Vec4::X
    } else {
        Vec4::Y
    };
    let tangent_1 = normal.cross3(reference).normalize_or_zero3();
    let tangent_2 = normal.cross3(tangent_1);
    (tangent_1, tangent_2)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::base_math::{Quat, QuatExt};
    use crate::phys_shape::{BoxShape, CylinderShape, Shape, SphereShape};

    fn translation(x: f32, y: f32, z: f32) -> Transform {
        Transform::from_quat(Quat::IDENTITY, Vec4::from_xyz(x, y, z))
    }

    fn box_shape(half: f32) -> BoxShape {
        BoxShape::with_convex_radius(Vec4::splat(half), 0.0)
    }

    #[test]
    fn parallel_boxes_produce_four_point_manifold() {
        let a = box_shape(1.0);
        let b = box_shape(1.0);
        let manifold = face_clip_manifold(
            &a,
            &Transform::IDENTITY,
            &b,
            &translation(1.5, 0.0, 0.0),
            Vec4::from_xyz(-1.0, 0.0, 0.0),
            0.0,
        )
        .expect("face-clip manifold");
        assert_eq!(manifold.num_points(), 4);
        // Normal B → A along -x, penetration 0.5.
        assert!((manifold.normal.x + 1.0).abs() < 1e-6);
        assert!((manifold.minimum_distance() + 0.5).abs() < 1e-6);
        // All four points sit on B's face at x = 0.5.
        for point in &manifold.points {
            assert!((point.position.x - 0.5).abs() < 1e-6);
        }
        // The points cover the corners of the (2 x 2) incident face.
        let mut ys: Vec<f32> = manifold.points.iter().map(|p| p.position.y).collect();
        let mut zs: Vec<f32> = manifold.points.iter().map(|p| p.position.z).collect();
        ys.sort_by(|a, b| a.partial_cmp(b).unwrap());
        zs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert!((ys[0] + 1.0).abs() < 1e-6 && (ys[3] - 1.0).abs() < 1e-6);
        assert!((zs[0] + 1.0).abs() < 1e-6 && (zs[3] - 1.0).abs() < 1e-6);
        // Point on A reconstructs onto A's face at x = 1.0.
        for index in 0..manifold.num_points() {
            let on_a = manifold.point_on_a(index).unwrap();
            assert!((on_a.x - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn box_face_vs_tilted_box_stays_multi_point() {
        let a = box_shape(1.0);
        let mut b = box_shape(1.0);
        b.convex_radius = 0.0;
        let rotation = Quat::from_axis_angle_sdk(Vec4::Z, 0.05);
        let transform = Transform::from_quat(rotation, Vec4::from_xyz(1.5, 0.3, 0.0));
        let manifold = face_clip_manifold(
            &a,
            &Transform::IDENTITY,
            &b,
            &transform,
            Vec4::from_xyz(-1.0, 0.0, 0.0),
            0.0,
        )
        .expect("tilted face contact");
        assert!(manifold.num_points() >= 2);
    }

    #[test]
    fn convex_radius_shifts_positions_and_distances() {
        let a = BoxShape::with_convex_radius(Vec4::splat(1.0), 0.1);
        let b = BoxShape::with_convex_radius(Vec4::splat(1.0), 0.2);
        let manifold = face_clip_manifold(
            &a,
            &Transform::IDENTITY,
            &b,
            &translation(1.5, 0.0, 0.0),
            Vec4::from_xyz(-1.0, 0.0, 0.0),
            0.0,
        )
        .expect("rounded face contact");
        // Nominal face separation is -0.5; rounding removes radius_a + radius_b.
        assert!((manifold.minimum_distance() + 0.8).abs() < 1e-5);
        for point in &manifold.points {
            // Position sits on B's rounded surface: 0.5 offset outward along
            // the B→A normal (-x).
            assert!((point.position.x - 0.3).abs() < 1e-5);
            let on_a = point.position + manifold.normal * point.distance;
            // A's rounded surface: nominal face at 1.0 offset by 0.1 outward.
            assert!((on_a.x - 1.1).abs() < 1e-5);
        }
    }

    #[test]
    fn edge_contact_falls_back_to_none() {
        // Two boxes touching edge to edge: no face aligns with the contact
        // direction, so the generator declines and the caller falls back.
        let a = box_shape(1.0);
        let b = box_shape(1.0);
        let rotation = Quat::from_axis_angle_sdk(Vec4::Z, core::f32::consts::FRAC_PI_4);
        let transform = Transform::from_quat(rotation, Vec4::from_xyz(2.0, 0.0, 0.0));
        let manifold = face_clip_manifold(
            &a,
            &Transform::IDENTITY,
            &b,
            &transform,
            Vec4::from_xyz(-1.0, 0.0, 0.0),
            0.0,
        );
        assert!(manifold.is_none());
    }

    #[test]
    fn separated_within_tolerance_gives_speculative_points() {
        let a = box_shape(1.0);
        let b = box_shape(1.0);
        // Gap of 0.05, within the 0.1 tolerance.
        let manifold = face_clip_manifold(
            &a,
            &Transform::IDENTITY,
            &b,
            &translation(2.05, 0.0, 0.0),
            Vec4::from_xyz(-1.0, 0.0, 0.0),
            0.1,
        )
        .expect("speculative face contact");
        assert!(manifold.num_points() >= 2);
        assert!((manifold.minimum_distance() - 0.05).abs() < 1e-5);
    }

    #[test]
    fn sphere_has_no_faces_and_declines() {
        let a = box_shape(1.0);
        let b = SphereShape::new(Vec4::ZERO, 1.0);
        let manifold = face_clip_manifold(
            &a,
            &Transform::IDENTITY,
            &b,
            &translation(1.5, 0.0, 0.0),
            Vec4::from_xyz(-1.0, 0.0, 0.0),
            0.0,
        );
        assert!(manifold.is_none());
    }

    #[test]
    fn cylinder_side_on_ground_face_is_multi_point() {
        // Horizontal cylinder resting on top of a large box, sunk 0.05 into it
        // (A = ground, normal B → A points down).
        let ground = BoxShape::with_convex_radius(Vec4::from_xyz(10.0, 0.5, 10.0), 0.0);
        let cylinder = CylinderShape::with_params(
            Vec4::from_xyz(0.0, 0.45, -0.5),
            Vec4::from_xyz(0.0, 0.45, 0.5),
            0.5,
            16,
            0.0,
        );
        let manifold = face_clip_manifold(
            &ground,
            &translation(0.0, -0.5, 0.0),
            &cylinder,
            &Transform::IDENTITY,
            Vec4::from_xyz(0.0, -1.0, 0.0),
            0.0,
        )
        .expect("cylinder side contact");
        assert_eq!(manifold.num_points(), 4);
        // Normal from B (cylinder) to A (ground) points down.
        assert!((manifold.normal.y + 1.0).abs() < 1e-5);
        for point in &manifold.points {
            // Contact positions lie on the cylinder's tessellated side, at or
            // below the ground plane (y = 0).
            assert!(point.position.y < 1e-3);
            assert!(point.distance < 0.0);
        }
        assert!((manifold.minimum_distance() + 0.05).abs() < 2e-2);
    }

    #[test]
    fn reduction_is_deterministic_and_capped() {
        let normal = Vec4::from_xyz(0.0, 1.0, 0.0);
        let points: Vec<ContactPoint> = (0..8)
            .map(|i| ContactPoint {
                position: Vec4::from_xyz(i as f32, 0.0, (i % 3) as f32),
                distance: -(i as f32),
            })
            .collect();
        let mut keep = Vec::new();
        let reduced = reduce_points(&points, normal, &mut keep);
        assert!(reduced.len() <= MAX_MANIFOLD_POINTS);
        assert!(!reduced.is_empty());
        let reduced_again = reduce_points(&points, normal, &mut keep);
        assert_eq!(reduced, reduced_again);
        // Deepest point (distance -7) is kept.
        assert!(reduced.iter().any(|point| point.distance == -7.0));
    }

    type ClipCase<'a> = (
        &'a dyn Shape,
        Transform,
        &'a dyn Shape,
        Transform,
        Vec4,
        f32,
    );

    fn bits(vector: Vec4) -> [u32; 4] {
        [
            vector.x.to_bits(),
            vector.y.to_bits(),
            vector.z.to_bits(),
            vector.w.to_bits(),
        ]
    }

    fn assert_bitwise_equal(expected: Option<&Manifold>, actual: Option<&Manifold>) {
        assert_eq!(expected.is_some(), actual.is_some());
        let (Some(expected), Some(actual)) = (expected, actual) else {
            return;
        };
        assert_eq!(bits(expected.normal), bits(actual.normal));
        assert_eq!(expected.num_points(), actual.num_points());
        for (left, right) in expected.points.iter().zip(&actual.points) {
            assert_eq!(bits(left.position), bits(right.position));
            assert_eq!(left.distance.to_bits(), right.distance.to_bits());
        }
    }

    #[test]
    fn scratch_path_matches_fresh_path_bitwise() {
        let box_ = box_shape(1.0);
        let tilted = Transform::from_quat(
            Quat::from_axis_angle_sdk(Vec4::Z, 0.05),
            Vec4::from_xyz(1.5, 0.3, 0.0),
        );
        let rounded_a = BoxShape::with_convex_radius(Vec4::splat(1.0), 0.1);
        let rounded_b = BoxShape::with_convex_radius(Vec4::splat(1.0), 0.2);
        let ground = BoxShape::with_convex_radius(Vec4::from_xyz(10.0, 0.5, 10.0), 0.0);
        let cylinder = CylinderShape::with_params(
            Vec4::from_xyz(0.0, 0.45, -0.5),
            Vec4::from_xyz(0.0, 0.45, 0.5),
            0.5,
            16,
            0.0,
        );
        let sphere = SphereShape::new(Vec4::ZERO, 1.0);
        let edge = Transform::from_quat(
            Quat::from_axis_angle_sdk(Vec4::Z, core::f32::consts::FRAC_PI_4),
            Vec4::from_xyz(2.0, 0.0, 0.0),
        );

        let cases: Vec<ClipCase<'_>> = vec![
            (
                &box_,
                Transform::IDENTITY,
                &box_,
                translation(1.5, 0.0, 0.0),
                Vec4::from_xyz(-1.0, 0.0, 0.0),
                0.0,
            ),
            (
                &box_,
                Transform::IDENTITY,
                &box_,
                tilted,
                Vec4::from_xyz(-1.0, 0.0, 0.0),
                0.0,
            ),
            (
                &rounded_a,
                Transform::IDENTITY,
                &rounded_b,
                translation(1.5, 0.0, 0.0),
                Vec4::from_xyz(-1.0, 0.0, 0.0),
                0.0,
            ),
            (
                &ground,
                translation(0.0, -0.5, 0.0),
                &cylinder,
                Transform::IDENTITY,
                Vec4::from_xyz(0.0, -1.0, 0.0),
                0.0,
            ),
            (
                &box_,
                Transform::IDENTITY,
                &box_,
                translation(2.05, 0.0, 0.0),
                Vec4::from_xyz(-1.0, 0.0, 0.0),
                0.1,
            ),
            (
                &box_,
                Transform::IDENTITY,
                &box_,
                edge,
                Vec4::from_xyz(-1.0, 0.0, 0.0),
                0.0,
            ),
            (
                &box_,
                Transform::IDENTITY,
                &sphere,
                translation(1.5, 0.0, 0.0),
                Vec4::from_xyz(-1.0, 0.0, 0.0),
                0.0,
            ),
            (
                &box_,
                Transform::IDENTITY,
                &box_,
                translation(1.5, 0.0, 0.0),
                Vec4::ZERO,
                0.0,
            ),
        ];

        for (shape_a, transform_a, shape_b, transform_b, direction, tolerance) in cases {
            for _ in 0..2 {
                let warm = face_clip_manifold(
                    shape_a,
                    &transform_a,
                    shape_b,
                    &transform_b,
                    direction,
                    tolerance,
                );
                let fresh = face_clip_manifold_fresh(
                    shape_a,
                    &transform_a,
                    shape_b,
                    &transform_b,
                    direction,
                    tolerance,
                );
                assert_bitwise_equal(fresh.as_ref(), warm.as_ref());
            }
        }
    }

    #[test]
    fn cached_path_matches_fresh_path_bitwise() {
        let box_a = Arc::new(box_shape(1.0)) as Arc<dyn Shape>;
        let box_b = Arc::new(box_shape(1.0)) as Arc<dyn Shape>;
        let cylinder = Arc::new(CylinderShape::with_params(
            Vec4::from_xyz(0.0, 0.45, -0.5),
            Vec4::from_xyz(0.0, 0.45, 0.5),
            0.5,
            16,
            0.0,
        )) as Arc<dyn Shape>;
        let sphere = Arc::new(SphereShape::new(Vec4::ZERO, 1.0)) as Arc<dyn Shape>;
        let snapshot = ShapeFaceCacheSnapshot::from_shapes([
            (Arc::clone(&box_a), 1),
            (Arc::clone(&box_b), 1),
            (Arc::clone(&cylinder), 2),
            (Arc::clone(&sphere), 3),
        ]);
        let tilted = Transform::from_quat(
            Quat::from_axis_angle_sdk(Vec4::Z, 0.05),
            Vec4::from_xyz(1.5, 0.3, 0.0),
        );
        let cases = [
            (
                box_a.as_ref(),
                box_b.as_ref(),
                1,
                1,
                Transform::IDENTITY,
                translation(1.5, 0.0, 0.0),
                Vec4::from_xyz(-1.0, 0.0, 0.0),
                0.0,
            ),
            (
                box_a.as_ref(),
                box_b.as_ref(),
                1,
                1,
                Transform::IDENTITY,
                tilted,
                Vec4::from_xyz(-1.0, 0.0, 0.0),
                0.0,
            ),
            (
                box_a.as_ref(),
                cylinder.as_ref(),
                1,
                2,
                Transform::IDENTITY,
                Transform::IDENTITY,
                Vec4::from_xyz(-1.0, 0.0, 0.0),
                0.0,
            ),
            // Faceless shape: the cache has no entry, so this exercises the
            // fallback path while the other side is cached.
            (
                box_a.as_ref(),
                sphere.as_ref(),
                1,
                3,
                Transform::IDENTITY,
                translation(1.5, 0.0, 0.0),
                Vec4::from_xyz(-1.0, 0.0, 0.0),
                0.0,
            ),
            // Version mismatch on B also falls back to enumeration.
            (
                box_a.as_ref(),
                box_b.as_ref(),
                1,
                9,
                Transform::IDENTITY,
                translation(1.5, 0.0, 0.0),
                Vec4::from_xyz(-1.0, 0.0, 0.0),
                0.0,
            ),
        ];
        for (shape_a, shape_b, version_a, version_b, transform_a, transform_b, direction, tol) in
            cases
        {
            let cached = face_clip_manifold_cached(
                shape_a,
                &transform_a,
                shape_b,
                &transform_b,
                direction,
                tol,
                version_a,
                version_b,
                Some(&snapshot),
            );
            let fresh = face_clip_manifold_fresh(
                shape_a,
                &transform_a,
                shape_b,
                &transform_b,
                direction,
                tol,
            );
            assert_bitwise_equal(fresh.as_ref(), cached.as_ref());
        }
    }
}
