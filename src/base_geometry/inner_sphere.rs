//! Inner sphere of a convex polytope
//! (`hkGeometryUtils::calculateInnerSphere` subset).
//!
//! Port of `original/Common/Source/Common/GeometryUtilities/Misc/
//! hkGeometryUtils.cpp:2028-2358`. The shape is given as a plane set
//! (`xyz` = inward-facing test normal, `w` = offset such that a point is
//! inside when `distance = -(center·plane) >= 0`). The algorithm "rolls" a
//! point from an initial center: it repeatedly finds the next plane it would
//! touch under the current velocity, moves to the plane, shrinks every plane
//! by the travelled time and accumulates contact velocities; when no further
//! plane can be hit and at least three planes are trapped, the sphere radius
//! is the minimum distance from the final center to the *original* planes.
//!
//! Operation order follows the C++ source (scalar `dot3`/`dot4` formulas);
//! results are deterministic per input and not claimed to be bit-identical to
//! a specific C++ build (the SDK compiles these with SIMD opcodes).

use core::fmt;

use crate::base_math::{Vec4, Vec4Ext};

/// Maximum number of velocities active in the algorithm (`maxNumVelocities`).
const MAX_NUM_VELOCITIES: usize = 4;

/// Tolerance in `findNextPlane` (`hkSimdReal::fromFloat(0.00001f)`).
const FIND_TOLERANCE: f32 = 0.000_01;
/// Tolerance in the two-velocity combination (`fromFloat(0.001f)`).
const COMBINE_TOLERANCE: f32 = 0.001;
/// Determinant tolerance in the three-velocity combination
/// (`fromFloat(0.00001f)`).
const DET_TOLERANCE: f32 = 0.000_01;

/// Errors from [`calculate_inner_sphere`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InnerSphereError {
    /// Fewer than four planes were supplied; the SDK asserts this case.
    TooFewPlanes,
    /// The initial center lies outside the shape, or the plane set cannot trap
    /// a sphere (fewer than three touching planes; `HK_FAILURE`).
    NoInnerSphere,
}

impl fmt::Display for InnerSphereError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooFewPlanes => f.write_str("at least 4 planes are required"),
            Self::NoInnerSphere => {
                f.write_str("the center is outside the shape or no inner sphere exists")
            }
        }
    }
}

impl std::error::Error for InnerSphereError {}

/// `calculateResultingVelocity(v1, v2)`: sum renormalized by its projection on
/// `v1`, or zero when the pair opposes (`hkGeometryUtils.cpp:2055-2071`).
fn calculate_resulting_velocity_pair(velocity1: Vec4, velocity2: Vec4) -> Vec4 {
    let mut velocity = velocity1 + velocity2;
    let dot_prod = velocity.dot3(velocity1);
    if dot_prod <= COMBINE_TOLERANCE {
        Vec4::ZERO
    } else {
        velocity /= dot_prod;
        velocity
    }
}

/// `calculateResultingVelocity(velocities)`: 1/2/3-velocity reductions
/// (`hkGeometryUtils.cpp:2082-2120`).
fn calculate_resulting_velocity(velocities: &[Vec4]) -> Vec4 {
    debug_assert!(
        !velocities.is_empty() && velocities.len() < MAX_NUM_VELOCITIES,
        "Calculating resulting velocity works only for 1-3 velocities!"
    );
    match velocities.len() {
        1 => velocities[0],
        2 => calculate_resulting_velocity_pair(velocities[0], velocities[1]),
        _ => {
            let r1 = velocities[1].cross3(velocities[2]);
            let r2 = velocities[2].cross3(velocities[0]);
            let r3 = velocities[0].cross3(velocities[1]);
            let det = r1.dot3(velocities[0]);
            if det.abs() < DET_TOLERANCE {
                Vec4::ZERO
            } else {
                // `getVelocityFromMatrix`: `_setRotatedDir(m, (1,1,1)) / det`.
                // Only the xyz lanes are consumed downstream (`dot3`, and the
                // center's `w` is reset after every move), and `cross3`
                // zeroes `w`.
                (r1 + r2 + r3) / det
            }
        }
    }
}

/// `findNextPlane` (`hkGeometryUtils.cpp:2122-2173`): the next untouched plane
/// the center would touch under `velocity`, and the travel time. `None` also
/// covers a center found outside the shape (negative distance breaks the scan
/// exactly like the C++ early `break`).
fn find_next_plane(
    working_planes: &[Vec4],
    visited_planes: &[bool],
    center: Vec4,
    velocity: Vec4,
) -> (Option<usize>, f32) {
    let mut min_time = f32::MAX;
    let mut plane_index = None;
    for (i, &plane) in working_planes.iter().enumerate() {
        if visited_planes[i] {
            continue;
        }
        // Relative velocity of the point and plane.
        let rel_vel = velocity.dot3(plane) + 1.0;
        if rel_vel < FIND_TOLERANCE {
            // Center is not approaching the plane, just skip.
            continue;
        }
        // Distance of point to the plane.
        let distance = center.dot(-plane);
        if distance < -FIND_TOLERANCE {
            // Negative distance, center is outside the shape.
            plane_index = None;
            break;
        }
        // Time needed for point and plane to meet.
        let temp_time = distance / rel_vel;
        if temp_time < min_time {
            min_time = temp_time;
            plane_index = Some(i);
        }
    }
    (plane_index, min_time)
}

/// `findNextTouchingPlane` (`hkGeometryUtils.cpp:2175-2237`). May mutate the
/// velocity (three-velocity recombinations) and drop one accumulated velocity.
fn find_next_touching_plane(
    working_planes: &[Vec4],
    visited_planes: &[bool],
    center: Vec4,
    velocity_in_out: &mut Vec4,
    velocities: &mut Vec<Vec4>,
) -> (Option<usize>, f32) {
    if velocities.len() < MAX_NUM_VELOCITIES {
        find_next_plane(working_planes, visited_planes, center, *velocity_in_out)
    } else {
        // Try to drop velocities 0, 1 or 2 (never the last velocity, since we
        // have just hit that plane).
        let mut plane_index = None;
        let mut vel_to_drop = None;
        let mut velocity = Vec4::ZERO;
        let mut min_time = -f32::MAX;

        for i in 0..velocities.len() - 1 {
            let vels: Vec<Vec4> = velocities
                .iter()
                .enumerate()
                .filter(|&(j, _)| j != i)
                .map(|(_, &v)| v)
                .collect();
            let resulting_velocity = calculate_resulting_velocity(&vels);
            if resulting_velocity.dot3(velocities[i]) > 1.0 {
                let (temp_plane_index, temp_min_time) =
                    find_next_plane(working_planes, visited_planes, center, resulting_velocity);
                if temp_plane_index.is_some() && temp_min_time > min_time {
                    plane_index = temp_plane_index;
                    min_time = temp_min_time;
                    // Set resulting velocity and remember the one not needed.
                    velocity = resulting_velocity;
                    vel_to_drop = Some(i);
                }
            }
        }

        if let Some(i) = vel_to_drop {
            velocities.remove(i);
        }
        *velocity_in_out = velocity;
        (plane_index, min_time)
    }
}

/// `shrinkPlanes` (`hkGeometryUtils.cpp:2239-2249`).
fn shrink_planes(working_planes: &mut [Vec4], time: f32) {
    for plane in working_planes.iter_mut() {
        plane.w += time;
    }
}

/// `hkGeometryUtils_step` (`hkGeometryUtils.cpp:2251-2299`): one iteration of
/// find-touch, move, shrink and velocity accumulation.
fn step(
    working_planes: &mut [Vec4],
    visited_planes: &mut [bool],
    center: &mut Vec4,
    velocity: &mut Vec4,
    velocities: &mut Vec<Vec4>,
) -> Result<(), InnerSphereError> {
    let (plane_index, min_time) = find_next_touching_plane(
        working_planes,
        visited_planes,
        *center,
        velocity,
        velocities,
    );

    // Can't hit another plane.
    let Some(plane_index) = plane_index else {
        if velocities.len() < 3 {
            // If we hit less than 3 planes, it's an error.
            return Err(InnerSphereError::NoInnerSphere);
        }
        // If we hit at least 3 planes, then we are done.
        *velocity = Vec4::ZERO;
        return Ok(());
    };

    // Mark plane as visited.
    visited_planes[plane_index] = true;

    // Move the point to the new position.
    *center += *velocity * min_time;
    center.w = 1.0;

    // Shrink the planes.
    shrink_planes(working_planes, min_time);

    // New velocity of the point (only for up to 3 planes).
    velocities.push(-working_planes[plane_index]);
    if velocities.len() < MAX_NUM_VELOCITIES {
        *velocity = calculate_resulting_velocity(velocities);
    }

    Ok(())
}

/// Calculate the largest sphere inside the convex polytope defined by
/// `planes`, grown from `initial_center` (`hkGeometryUtils::calculateInnerSphere`,
/// `hkGeometryUtils.cpp:2301-2358`).
///
/// Plane convention: `xyz` is the inward test direction and a point is inside
/// when `-(center·plane) >= 0`. For a shape with outward face normals this is
/// `plane = (normal, -dot3(normal, face_vertex))`. Returns the sphere center
/// (its `w` lane is `1`, mirroring the C++ center vector) and its radius.
pub fn calculate_inner_sphere(
    planes: &[Vec4],
    initial_center: Vec4,
) -> Result<(Vec4, f32), InnerSphereError> {
    // At least 4 planes form a shape.
    if planes.len() < 4 {
        return Err(InnerSphereError::TooFewPlanes);
    }

    let mut working_planes = planes.to_vec();
    let mut visited_planes = vec![false; planes.len()];

    let mut center = initial_center;
    center.w = 1.0;

    let mut velocities: Vec<Vec4> = Vec::with_capacity(MAX_NUM_VELOCITIES);
    let mut velocity = Vec4::ZERO;

    // Allow only one more plane hit after the initial 4.
    let mut tried_to_drop_one_plane = false;
    while !tried_to_drop_one_plane {
        if velocities.len() == MAX_NUM_VELOCITIES {
            tried_to_drop_one_plane = true;
        }

        step(
            &mut working_planes,
            &mut visited_planes,
            &mut center,
            &mut velocity,
            &mut velocities,
        )?;

        // A zero resulting velocity wraps up the algorithm.
        if velocity.x == 0.0 && velocity.y == 0.0 && velocity.z == 0.0 {
            break;
        }
    }

    // Find min distance of the center to the *original* planes (the radius).
    let mut min_distance = f32::MAX;
    for &plane in planes {
        min_distance = min_distance.min(-center.dot(plane));
    }

    if min_distance < -f32::EPSILON {
        return Err(InnerSphereError::NoInnerSphere);
    }
    let radius = min_distance.max(f32::EPSILON);

    Ok((center, radius))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Axis-aligned box planes for the given half extents (centered origin).
    fn box_planes(half_extents: Vec4) -> Vec<Vec4> {
        [
            Vec4::new(1.0, 0.0, 0.0, -half_extents.x),
            Vec4::new(-1.0, 0.0, 0.0, -half_extents.x),
            Vec4::new(0.0, 1.0, 0.0, -half_extents.y),
            Vec4::new(0.0, -1.0, 0.0, -half_extents.y),
            Vec4::new(0.0, 0.0, 1.0, -half_extents.z),
            Vec4::new(0.0, 0.0, -1.0, -half_extents.z),
        ]
        .into_iter()
        .collect()
    }

    #[test]
    fn box_inner_sphere_matches_smallest_half_extent() {
        // The original testBasicShape only asserts the radius; the final
        // rolling center is a touch point, not the polytope incenter.
        let planes = box_planes(Vec4::from_xyz(5.0, 2.5, 3.5));
        let (_center, radius) =
            calculate_inner_sphere(&planes, Vec4::from_xyz(1.0, 1.0, 1.0)).unwrap();
        assert!((radius - 2.5).abs() <= 2.5 * 0.01, "radius {radius}");
    }

    #[test]
    fn repeated_calls_are_bitwise_identical() {
        let planes = box_planes(Vec4::from_xyz(5.0, 2.5, 3.5));
        let first = calculate_inner_sphere(&planes, Vec4::from_xyz(1.0, 1.0, 1.0)).unwrap();
        let second = calculate_inner_sphere(&planes, Vec4::from_xyz(1.0, 1.0, 1.0)).unwrap();
        assert_eq!(
            first.0.x.to_bits(),
            second.0.x.to_bits(),
            "center x must be bit-identical"
        );
        assert_eq!(first.0.y.to_bits(), second.0.y.to_bits());
        assert_eq!(first.0.z.to_bits(), second.0.z.to_bits());
        assert_eq!(first.1.to_bits(), second.1.to_bits());
    }

    #[test]
    fn too_few_planes_are_rejected() {
        let planes = box_planes(Vec4::ONE);
        assert_eq!(
            calculate_inner_sphere(&planes[..3], Vec4::ZERO),
            Err(InnerSphereError::TooFewPlanes)
        );
    }

    #[test]
    fn center_outside_the_shape_fails() {
        let planes = box_planes(Vec4::ONE);
        assert_eq!(
            calculate_inner_sphere(&planes, Vec4::from_xyz(5.0, 0.0, 0.0)),
            Err(InnerSphereError::NoInnerSphere)
        );
    }

    #[test]
    fn parallel_plane_slab_cannot_trap_a_sphere() {
        let planes = vec![
            Vec4::new(0.0, 1.0, 0.0, -1.0),
            Vec4::new(0.0, -1.0, 0.0, 0.5),
            Vec4::new(0.0, 1.0, 0.0, -0.5),
            Vec4::new(0.0, -1.0, 0.0, 0.0),
        ];
        assert_eq!(
            calculate_inner_sphere(&planes, Vec4::ZERO),
            Err(InnerSphereError::NoInnerSphere)
        );
    }
}
