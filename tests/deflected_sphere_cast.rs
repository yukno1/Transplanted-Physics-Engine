//! Port of `NpDeflectedSphereCastTest`
//! (`original/Physics/Test/UnitTest/Physics/Physics/NpDeflectedSphereCastTest.cpp`).
//!
//! Exercises [`proton::geometry::deflected_sphere_cast`]
//! (`hkGeometryUtils::deflectedSphereCast`) against hand-built plane sets and
//! against 16 deterministic random convex hulls. For a hull, the cast starts at
//! the hull's inner-sphere center with half the inner-sphere radius and targets
//! `(1, 1, 1)`; afterwards the farthest face plane must be exactly one cast
//! radius away (`maxPlaneDistance + castRadius ≈ 0`).
//!
//! The original draws the 64 hull vertices from `hkUnitTest::
//! PseudoRandomGenerator`; this port uses a fixed-seed LCG so the input stream
//! is deterministic (the shapes differ from the C++ stream, the geometric
//! assertion is the same). Plane sets come from
//! [`proton::geometry::hull_face_planes`] (coplanar triangle faces merged back
//! into polygon planes, like `hknpConvexShape::getNumPlanes()`). The vertex
//! stream differs from C++, so the plane count is not expected to match the
//! C++ run exactly; only the geometric assertion is inherited.

use proton::geometry::{
    ConvexHull3D, build_convex_hull, calculate_inner_sphere, deflected_sphere_cast,
    hull_face_planes,
};
use proton::math::{Vec4, Vec4Ext};

/// `c_numIterations`.
const NUM_ITERATIONS: usize = 20;
/// `c_accuracy = 0.001f`.
const ACCURACY: f32 = 0.001;

/// `hkVector4::setXYZ(x, y, z).normalize<3>()`.
fn normalized(x: f32, y: f32, z: f32) -> Vec4 {
    Vec4::new(x, y, z, 0.0).normalize_or_zero3()
}

/// `plane.setXYZ_W(normal, w)`.
fn plane(normal: Vec4, w: f32) -> Vec4 {
    Vec4::new(normal.x, normal.y, normal.z, w)
}

/// `HK_TEST(positionOut.allEqual<3>(expectedPos, c_accuracy))`.
fn assert_position(actual: Vec4, expected: Vec4, what: &str) {
    assert!(
        actual.all_equal3(expected, ACCURACY),
        "{what}: expected {expected:?}, got {actual:?}"
    );
}

/// `hkRefPtr<hknpConvexShape> makeConvexShape(rng, scaleIn = 0.25f)`.
fn make_convex_hull(rng: &mut Lcg) -> ConvexHull3D {
    let mut points = Vec::with_capacity(64);
    for _ in 0..64 {
        let scale = 0.25;
        points.push(Vec4::from_xyz(
            rng.next_vector11() * scale,
            rng.next_vector11() * scale,
            rng.next_vector11() * scale,
        ));
    }
    build_convex_hull(&points).expect("64 random points must build a volumetric hull")
}

/// `shape->calcInnerSphere(sphere)` subset: roll the inner sphere from the
/// vertex centroid (the same initial center used by
/// `hknpConvexShape::calcInnerSphere`).
fn calc_inner_sphere(hull: &ConvexHull3D, planes: &[Vec4]) -> (Vec4, f32) {
    let mut center = Vec4::ZERO;
    center.w = 1.0;
    for vertex in hull.vertices() {
        center.x += vertex.x;
        center.y += vertex.y;
        center.z += vertex.z;
    }
    let count = hull.vertices().len() as f32;
    center.x /= count;
    center.y /= count;
    center.z /= count;
    calculate_inner_sphere(planes, center).expect("hull must have an inner sphere")
}

/// Deterministic `getRandomVector11`-style stream: uniform values in `[-1, 1]`.
struct Lcg(u32);

impl Lcg {
    fn next_vector11(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let unit = (self.0 >> 8) as f32 / (1u32 << 24) as f32;
        unit * 2.0 - 1.0
    }
}

#[test]
fn cast_against_one_plane() {
    let planes = [Vec4::new(0.0, 0.0, -1.0, -1.0)];
    let position = deflected_sphere_cast(
        &planes,
        Vec4::new(0.0, 0.0, 8.0, 0.0),
        1.0,
        Vec4::new(0.0, 0.0, -8.0, 0.0),
        NUM_ITERATIONS,
    );
    assert_position(position, Vec4::ZERO, "one plane");
}

#[test]
fn cast_against_two_planes() {
    let n1 = normalized(0.0, -1.0, -1.0);
    let planes = [Vec4::new(0.0, 0.0, -1.0, -1.0), plane(n1, -3.0)];
    let position = deflected_sphere_cast(
        &planes,
        Vec4::new(0.0, -8.0, 8.0, 0.0),
        1.0,
        Vec4::new(0.0, 0.0, -8.0, 0.0),
        NUM_ITERATIONS,
    );
    assert_position(position, Vec4::ZERO, "two planes");
}

/// `cast through edge of two planes` and the two sliding variants below share
/// the same wedge built from `n0 = normalize(0, -1, -1)` / `n1 = normalize(0, 1, -1)`.
fn wedge() -> [Vec4; 2] {
    [
        plane(normalized(0.0, -1.0, -1.0), -1.0),
        plane(normalized(0.0, 1.0, -1.0), -1.0),
    ]
}

#[test]
fn cast_through_edge_of_two_planes() {
    let planes = wedge();
    let position = deflected_sphere_cast(
        &planes,
        Vec4::new(0.0, 0.0, 8.0, 0.0),
        1.0,
        Vec4::new(0.0, 0.0, -8.0, 0.0),
        NUM_ITERATIONS,
    );
    assert_position(position, Vec4::ZERO, "edge of two planes");
}

#[test]
fn cast_slides_between_two_planes() {
    let planes = wedge();
    let position = deflected_sphere_cast(
        &planes,
        Vec4::new(0.0, 0.0, 8.0, 0.0),
        1.0,
        Vec4::new(-8.0, 0.0, -8.0, 0.0),
        NUM_ITERATIONS,
    );
    assert_position(
        position,
        Vec4::new(-8.0, 0.0, 0.0, 0.0),
        "sliding between planes",
    );
}

#[test]
fn cast_slides_until_third_plane_stops_it() {
    let mut planes = wedge().to_vec();
    planes.push(plane(normalized(-1.0, 0.0, 0.0), -7.0));
    let position = deflected_sphere_cast(
        &planes,
        Vec4::new(0.0, 0.0, 8.0, 0.0),
        1.0,
        Vec4::new(-8.0, 0.0, -8.0, 0.0),
        NUM_ITERATIONS,
    );
    assert_position(
        position,
        Vec4::new(-6.0, 0.0, 0.0, 0.0),
        "stopped by third plane",
    );
}

#[test]
fn cast_slides_into_corner_of_two_planes() {
    let mut planes = wedge().to_vec();
    planes.push(plane(normalized(0.0, -1.0, 0.0), -1.0));
    let position = deflected_sphere_cast(
        &planes,
        Vec4::new(0.0, 0.0, 8.0, 0.0),
        1.0,
        Vec4::new(-8.0, -1.0, -8.0, 0.0),
        NUM_ITERATIONS,
    );
    assert_position(
        position,
        Vec4::new(-8.0, 0.0, 0.0, 0.0),
        "stopped by corner",
    );
}

#[test]
fn cast_against_random_convex_hulls() {
    let mut rng = Lcg(0x1234_5678);
    for shape_index in 0..16 {
        let hull = make_convex_hull(&mut rng);
        let planes = hull_face_planes(&hull, 1.0e-4, 0.999)
            .unwrap_or_else(|error| panic!("shape {shape_index}: hull faces: {error:?}"));
        let (center, radius) = calc_inner_sphere(&hull, &planes);

        let cast_radius = 0.5 * radius;
        let target = Vec4::new(1.0, 1.0, 1.0, 0.0);
        let position = deflected_sphere_cast(&planes, center, cast_radius, target, NUM_ITERATIONS);
        let repeated = deflected_sphere_cast(&planes, center, cast_radius, target, NUM_ITERATIONS);
        assert_eq!(
            position, repeated,
            "shape {shape_index}: repeated cast must be bit-identical"
        );

        let max_plane_distance = planes
            .iter()
            .map(|plane| plane.dot3(position) + plane.w)
            .fold(f32::MIN, f32::max);
        let difference = max_plane_distance + cast_radius;
        assert!(
            difference > -ACCURACY && difference < ACCURACY,
            "shape {shape_index}: max plane distance {max_plane_distance}, \
             cast radius {cast_radius}, difference {difference}"
        );
    }
}
