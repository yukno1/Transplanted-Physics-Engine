//! Deflected sphere cast over a convex plane set
//! (`hkGeometryUtils::deflectedSphereCast`).
//!
//! Port of `original/Common/Source/Common/GeometryUtilities/Misc/
//! hkGeometryUtils.cpp:2360-2447` plus the two line/plane helpers it uses from
//! `original/Common/Source/Common/Internal/GeometryProcessing/
//! hkGeometryProcessing.inl:365-375`.
//!
//! The cast slides a sphere center towards a target point: at every iteration
//! the closest supporting plane is found along the current direction, the
//! center is moved up to (but not onto) that plane, the travel direction is
//! reflected about the plane and the remaining cast distance is recomputed.
//! It stops at the target, at a plane corner where the reflected direction
//! degenerates, or after `max_iterations`.
//!
//! Planes use the half-space convention `normal·p + w <= 0` = inside, with
//! `normal` a unit outward normal; that is the convention of
//! [`hull_face_planes`](crate::base_geometry::hull_face_planes) and of
//! [`calculate_inner_sphere`](crate::base_geometry::calculate_inner_sphere).
//!
//! Operation order follows the C++ source; results are deterministic per input
//! but not claimed to be bit-identical to a specific C++ build (the SDK
//! compiles the same formulas with SIMD opcodes).

use crate::base_math::{Vec4, Vec4Ext};

/// Distance kept between the cast sphere and any plane
/// (`c_planeConvexRadius = 0.0001f`).
const PLANE_CONVEX_RADIUS: f32 = 0.0001;

/// Squared-length / denominator threshold (`hkSimdReal_Eps`, `FLT_EPSILON`).
const SIMD_EPSILON: f32 = f32::EPSILON;

/// `hkGeometryProcessing::intersectLineWithPlane`: intersect the infinite line
/// `x0 + toi * (x1 - x0)` with `plane` and write the line parameter `toi`.
///
/// The C++ helper is an *infinite line* intersection: `toi` is not clamped to
/// `[0, 1]` (the cast itself filters hits by `toi < cast_dist && toi >= 0`).
/// Returns `false` when the line is parallel to the plane (the C++ version only
/// writes `toi` on success, so a caller that pre-initialised `toi` keeps its
/// value).
pub fn intersect_line_with_plane(x0: Vec4, x1: Vec4, plane: Vec4, toi: &mut f32) -> bool {
    let d = x1 - x0;
    let den = plane.dot3(d);
    if den * den > SIMD_EPSILON {
        *toi = -(plane.dot3(x0) + plane.w) / den;
        true
    } else {
        false
    }
}

/// `hkGeometryProcessing::squaredDistanceFromPointToInfLine`: squared distance
/// from `p` to the infinite line through `p0` in direction `p1 - p0`.
///
/// Writes `toi`, the distance from `p0` along that line to the closest point
/// (i.e. the projection length). The C++ implementation is not shipped in the
/// source distribution; this port uses the scalar projection formula, which the
/// cast only consumes through `toi` for its refreshed cast distance.
pub fn squared_distance_from_point_to_inf_line(p: Vec4, p0: Vec4, p1: Vec4, toi: &mut f32) -> f32 {
    let d = p1 - p0;
    let squared_length = d.dot3(d);
    if squared_length <= SIMD_EPSILON {
        *toi = 0.0;
        return (p - p0).length_squared3();
    }
    let t = (p - p0).dot3(d) / squared_length;
    *toi = t * squared_length.sqrt();
    let closest = p0 + d * t;
    (p - closest).length_squared3()
}

/// `hkGeometryUtils::deflectedSphereCast`: slide the sphere (`initial_position`,
/// `radius`) towards `target_position`, deflecting off `planes`.
///
/// Returns the resulting sphere center. `planes` is a convex plane set in the
/// `normal·p + w <= 0`-inside convention; `max_iterations` caps the deflection
/// loop (the SDK test uses 20).
///
/// The returned center has `w = 0`; the C++ path leaves the evolving cast
/// radius in `w`, but every xyz consumer ignores it.
///
/// # Panics
///
/// Panics if `radius` is not finite; a negative radius is propagated the same
/// way as the C++ scalar path.
pub fn deflected_sphere_cast(
    planes: &[Vec4],
    initial_position: Vec4,
    radius: f32,
    target_position: Vec4,
    max_iterations: usize,
) -> Vec4 {
    assert!(radius.is_finite(), "deflected cast radius must be finite");

    let initial_position = Vec4::new(
        initial_position.x,
        initial_position.y,
        initial_position.z,
        0.0,
    );
    let cast_radius = radius - PLANE_CONVEX_RADIUS;

    // Planes indented for the cast sphere radius: shift the offset inwards when
    // the start point is inside that half-space (`offset.setFlipSign` in C++:
    // `dist > 0` flips to `-radius`, otherwise `+radius`).
    let indented_planes: Vec<Vec4> = planes
        .iter()
        .map(|plane| {
            let distance = plane.dot3(initial_position) + plane.w;
            let offset = if distance > 0.0 {
                -cast_radius
            } else {
                cast_radius
            };
            Vec4::new(plane.x, plane.y, plane.z, plane.w + offset)
        })
        .collect();

    let mut position = initial_position;
    let mut direction = target_position - position;
    let mut max_cast_dist = direction.length3();
    let mut direction_n = direction.normalize_or_zero3();

    for _ in 0..max_iterations {
        // Stop if further casting is not possible.
        if max_cast_dist <= 0.0 {
            break;
        }

        let mut cast_dist = max_cast_dist;
        let mut plane = Vec4::ZERO;

        // Closest plane along the current direction (`hkSimdReal_Max` when the
        // line is parallel to a plane, exactly like the C++ initialisation).
        for &indented_plane in &indented_planes {
            let mut toi = f32::MAX;
            if intersect_line_with_plane(position, position + direction_n, indented_plane, &mut toi)
                && toi < cast_dist
                && toi >= 0.0
            {
                cast_dist = toi;
                plane = indented_plane;
            }
        }

        // Do not land the point on the plane; keep the convex-radius gap.
        let denominator = plane.dot3(direction_n);
        if denominator != 0.0 {
            let remaining = (PLANE_CONVEX_RADIUS / denominator).abs();
            cast_dist = (cast_dist - remaining).max(0.0);
        }

        if cast_dist != 0.0 {
            position += direction_n * cast_dist;
        }

        // Stop if the whole sphere can be moved to the goal position.
        if cast_dist >= max_cast_dist {
            break;
        }

        // Update the direction: remove the component into the hit plane.
        let plane_velocity = direction.dot3(plane);
        direction -= plane * plane_velocity;
        direction_n = direction.normalize_or_zero3();

        // `!dirN.isNormalized<3>()` with the C++ default norm epsilon (1e-4): a
        // degenerate reflected direction ends the cast (a zero vector is not a
        // unit direction).
        let direction_length_squared = direction_n.length_squared3();
        if !direction_length_squared.is_finite() || (direction_length_squared - 1.0).abs() > 1.0e-4
        {
            break;
        }

        // Refresh the remaining cast distance along the new direction.
        let mut toi = 0.0;
        squared_distance_from_point_to_inf_line(
            target_position,
            position,
            position + direction_n,
            &mut toi,
        );
        max_cast_dist = toi;
    }

    position
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_plane_intersection_hits_and_reports_parallel() {
        // Plane z = 0 (normal +z): a segment travelling inside the plane is
        // parallel and reports no hit.
        let plane = Vec4::new(0.0, 0.0, 1.0, 0.0);
        let mut toi = f32::MAX;
        assert!(!intersect_line_with_plane(
            Vec4::new(0.0, 0.0, 2.0, 0.0),
            Vec4::new(1.0, 0.0, 2.0, 0.0),
            plane,
            &mut toi
        ));
        assert_eq!(toi, f32::MAX);

        assert!(intersect_line_with_plane(
            Vec4::new(0.0, 0.0, 2.0, 0.0),
            Vec4::new(0.0, 0.0, 0.0, 0.0),
            plane,
            &mut toi
        ));
        assert!((toi - 1.0).abs() < 1e-6);

        // Plane z = -1 (normal -z, offset -1); ray from z = 1 through z = 0 hits
        // it at t = 2 (the intersection lies beyond the segment end).
        let plane = Vec4::new(0.0, 0.0, -1.0, -1.0);
        assert!(intersect_line_with_plane(
            Vec4::new(0.0, 0.0, 1.0, 0.0),
            Vec4::new(0.0, 0.0, 0.0, 0.0),
            plane,
            &mut toi
        ));
        assert!((toi - 2.0).abs() < 1e-6);
    }

    #[test]
    fn point_to_infinite_line_distance() {
        let p = Vec4::new(1.0, 2.0, 3.0, 0.0);
        let p0 = Vec4::new(0.0, 0.0, 0.0, 0.0);
        let p1 = Vec4::new(0.0, 0.0, 1.0, 0.0);
        let mut toi = 0.0;
        let squared = squared_distance_from_point_to_inf_line(p, p0, p1, &mut toi);
        assert!((squared - 5.0).abs() < 1e-5);
        assert!((toi - 3.0).abs() < 1e-6);
    }

    #[test]
    fn single_plane_cast_stops_at_sphere_offset() {
        // Plane z = -1 (inside z >= -1); cast a unit sphere from z = 8 to z = -8.
        let planes = [Vec4::new(0.0, 0.0, -1.0, -1.0)];
        let position = deflected_sphere_cast(
            &planes,
            Vec4::new(0.0, 0.0, 8.0, 0.0),
            1.0,
            Vec4::new(0.0, 0.0, -8.0, 0.0),
            20,
        );
        assert!(position.all_equal3(Vec4::ZERO, 1.0e-3));
    }
}
