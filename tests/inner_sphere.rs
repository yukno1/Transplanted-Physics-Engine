//! Port of `NpInnerSphereTest`
//! (`original/Physics/Test/UnitTest/Physics/Physics/NpInnerSphereTest.cpp`).
//!
//! `hkGeometryUtils::calculateInnerSphere` is ported as
//! `proton::geometry::calculate_inner_sphere`; the shape plane sets come from
//! `proton::shape::inner_sphere_planes`. The test-local hill-climbing
//! fine-tune and the deterministic pseudo-random generator are ported here
//! with the same iteration order as the C++.

use std::sync::Arc;

use proton::geometry::calculate_inner_sphere;
use proton::math::{Vec4, Vec4Ext};
use proton::np_types::ShapeType;
use proton::shape::{BoxShape, ConvexHullShape, Shape, SphereShape, inner_sphere_planes};

/// `hkUnitTest::PseudoRandomGenerator` subset: deterministic LCG over
/// unsigned values, mapped into a float range per component.
struct PseudoRandomGenerator {
    state: u32,
}

impl PseudoRandomGenerator {
    fn new() -> Self {
        // hkUnitTest seeds the generator internally; any fixed seed keeps the
        // test deterministic.
        Self { state: 0x5D7B_3B27 }
    }

    fn next_u32(&mut self) -> u32 {
        self.state = self
            .state
            .wrapping_mul(1_664_525)
            .wrapping_add(1_013_904_223);
        self.state
    }

    fn next_unit(&mut self) -> f32 {
        // 24-bit mantissa for a uniform [0, 1) draw.
        (self.next_u32() >> 8) as f32 / 16_777_216.0
    }

    /// `getRandomVectorRange(min, max, out)`: per-component lerp.
    fn random_in_range(&mut self, min: f32, max: f32) -> Vec4 {
        Vec4::new(
            min + (max - min) * self.next_unit(),
            min + (max - min) * self.next_unit(),
            min + (max - min) * self.next_unit(),
            0.0,
        )
    }
}

/// Port of `fineTuneInnerSphere`: axis-aligned hill climbing with the given
/// step, returning the best `(center, radius)` pair seen (the pre-improvement
/// state when the last improvement round replaced both).
fn fine_tune_inner_sphere(
    planes: &[Vec4],
    accuracy: f32,
    mut center: Vec4,
    mut radius: f32,
) -> (Vec4, f32) {
    loop {
        let prev_radius = radius;
        let prev_center = center;

        let x = Vec4::new(accuracy, 0.0, 0.0, 0.0);
        let y = Vec4::new(0.0, accuracy, 0.0, 0.0);
        let z = Vec4::new(0.0, 0.0, accuracy, 0.0);
        let mut new_centers = [
            center - x,
            center + x,
            center - y,
            center + y,
            center - z,
            center + z,
            center - x - y,
            center + x + y,
            center - y - z,
            center + y + z,
            center - z - x,
            center + z + x,
        ];

        for candidate in &mut new_centers {
            candidate.w = 1.0;
            let mut new_distance = f32::MAX;
            let mut new_center = *candidate;
            for &plane in planes {
                let distance = -candidate.dot(plane);
                if distance < new_distance {
                    new_distance = distance;
                    new_center = *candidate;
                }
            }
            if new_distance > radius {
                radius = new_distance;
                center = new_center;
            }
        }

        // C++ `while (prevRadius.isLess(radius))`: keep iterating only on a
        // strict improvement (NaN exits, like `isLess`).
        if !matches!(
            prev_radius.partial_cmp(&radius),
            Some(core::cmp::Ordering::Less)
        ) {
            return (prev_center, prev_radius);
        }
    }
}

#[test]
fn np_inner_sphere_test_basic_shape() {
    // Port of testBasicShape: box (5, 2.5, 3.5), initial center (1, 1, 1),
    // radius within 1% of the smallest half extent. The original asserts the
    // radius only; the rolling center is a touch point, not the incenter.
    let shape = BoxShape::with_convex_radius(Vec4::from_xyz(5.0, 2.5, 3.5), 0.0);
    let planes = inner_sphere_planes(&shape).expect("box must expose planes");
    let (sphere_center, radius) =
        calculate_inner_sphere(&planes, Vec4::from_xyz(1.0, 1.0, 1.0)).expect("inner sphere");

    let expected_radius = 2.5f32;
    assert!(
        (radius - expected_radius).abs() <= expected_radius * 0.01,
        "radius {radius} vs expected {expected_radius} (center {sphere_center:?})"
    );
}

#[test]
fn np_inner_sphere_test_random_valid_shapes() {
    // Port of testRandomValidShapes: 8/16/32/64 random vertices × 10 shapes,
    // initial center = center of mass; the calculated radius must stay within
    // 2% of the locally fine-tuned radius.
    let mut rnd = PseudoRandomGenerator::new();
    for &num_vertices in &[8usize, 16, 32, 64] {
        for _ in 0..10 {
            let mut vertices = Vec::with_capacity(num_vertices);
            for _ in 0..num_vertices {
                vertices.push(rnd.random_in_range(-10.0, 10.0));
            }

            let shape = ConvexHullShape::try_from_points(vertices, 0.0)
                .expect("random cloud must build a hull");
            let planes = inner_sphere_planes(&shape)
                .expect("random 3D clouds must produce faces for the hull");
            let properties = shape
                .mass_properties(Default::default())
                .expect("hull mass properties");
            let initial_center = properties.center_of_mass;

            let (sphere_center, radius) = calculate_inner_sphere(&planes, initial_center)
                .unwrap_or_else(|err| panic!("inner sphere failed: {err}"));

            let (tuned_center, tuned_radius) =
                fine_tune_inner_sphere(&planes, 0.001, sphere_center, radius);
            assert!(
                (radius - tuned_radius).abs() <= 0.02 * tuned_radius,
                "{num_vertices} vertices: radius {radius} vs tuned {tuned_radius} \
                 (center {sphere_center:?} -> {tuned_center:?})"
            );
        }
    }
}

#[test]
fn np_inner_sphere_test_invalid_shapes() {
    // Port of testInvalidShapes: initial center outside the shape fails.
    let shape = BoxShape::with_convex_radius(Vec4::from_xyz(0.5, 0.5, 0.5), 0.0);
    let planes = inner_sphere_planes(&shape).expect("box must expose planes");
    assert!(
        calculate_inner_sphere(&planes, Vec4::from_xyz(1.0, 1.0, 1.0)).is_err(),
        "an initial center outside the shape must fail"
    );

    // Face-less shapes have no plane set at all.
    let sphere = SphereShape::new(Vec4::ZERO, 1.0);
    let shape_ref: &dyn Shape = &sphere;
    assert_eq!(shape_ref.shape_type(), ShapeType::Sphere);
    assert!(inner_sphere_planes(shape_ref).is_none());
}

#[test]
fn deterministic_clouds_produce_bitwise_identical_spheres() {
    // Same seed and clouds must yield bit-identical results on every run.
    let mut rnd = PseudoRandomGenerator::new();
    let mut vertices = Vec::with_capacity(16);
    for _ in 0..16 {
        vertices.push(rnd.random_in_range(-10.0, 10.0));
    }
    let shape = ConvexHullShape::try_from_points(vertices, 0.0).unwrap();
    let planes = inner_sphere_planes(&shape).unwrap();
    let properties = shape.mass_properties(Default::default()).unwrap();
    let center = properties.center_of_mass;

    let first = calculate_inner_sphere(&planes, center).unwrap();
    let second = calculate_inner_sphere(&planes, center).unwrap();
    assert_eq!(first.0.x.to_bits(), second.0.x.to_bits());
    assert_eq!(first.0.y.to_bits(), second.0.y.to_bits());
    assert_eq!(first.0.z.to_bits(), second.0.z.to_bits());
    assert_eq!(first.1.to_bits(), second.1.to_bits());
}

#[test]
fn sphere_shapes_have_no_plane_set() {
    // Guards the wrapper's face-less precondition with an owned shape.
    let sphere: Arc<dyn Shape> = Arc::new(SphereShape::new(Vec4::ZERO, 2.0));
    assert!(inner_sphere_planes(sphere.as_ref()).is_none());
}
