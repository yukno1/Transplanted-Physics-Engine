use std::sync::Arc;

use proton::body::BodyCinfo;
use proton::extensions::hash_world;
use proton::geometry::HullSimplifyConfig;
use proton::math::{Vec4, Vec4Ext};
use proton::np_types::MotionType;
use proton::shape::{ConvexHullShape, MassConfig, Shape};
use proton::world::{World, WorldCinfo};

fn cube_points(half: f32) -> Vec<Vec4> {
    vec![
        Vec4::from_xyz(-half, -half, -half),
        Vec4::from_xyz(half, -half, -half),
        Vec4::from_xyz(half, half, -half),
        Vec4::from_xyz(-half, half, -half),
        Vec4::from_xyz(-half, -half, half),
        Vec4::from_xyz(half, -half, half),
        Vec4::from_xyz(half, half, half),
        Vec4::from_xyz(-half, half, half),
    ]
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
fn default_point_cloud_constructor_stays_unchanged() {
    let mut points = cube_points(1.0);
    points.extend(cube_points(1.0));
    points.push(Vec4::ZERO);

    let shape = ConvexHullShape::from_points(points, 0.1);
    assert_eq!(shape.vertices().len(), 8);
    assert_eq!(shape.faces().len(), 12);
    assert!((shape.volume().unwrap() - 8.0).abs() < 1e-3);
}

#[test]
fn simplified_constructor_keeps_queryable_geometry() {
    let config = HullSimplifyConfig {
        tolerance: 0.1,
        max_vertices: Some(8),
        merge_near_coplanar: true,
        ..HullSimplifyConfig::default()
    };
    let shape = ConvexHullShape::try_from_points_simplified(octagonal_prism(1.0, 1.0), 0.0, config)
        .unwrap();

    assert!(shape.vertices().len() <= 8);
    assert!(shape.volume().unwrap() > 0.0);
    let support = shape
        .support(Vec4::new(1.0, 0.0, 0.0, 0.0))
        .expect("support point");
    assert!(support.x.is_finite() && support.x > 0.0);

    let mass = shape
        .mass_properties(MassConfig::from_density(2.0))
        .expect("mass properties");
    assert!(mass.mass.is_finite() && mass.mass > 0.0);
}

#[test]
fn inner_sphere_limit_disabled_keeps_requested_convex_radius() {
    // Port of NpConvexHullSimplificationLimitTest::testBox (first block):
    // m_limitSimplificationsBasedOnInnerSphereRadius = -1 keeps boxRadius.
    let config = HullSimplifyConfig::default();
    let shape = ConvexHullShape::try_from_points_simplified(cube_points(0.01), 0.01, config)
        .expect("box hull");
    assert!(
        (shape.convex_radius() - 0.01).abs() <= 0.01 * 0.001,
        "convex radius {}",
        shape.convex_radius()
    );
}

#[test]
fn inner_sphere_limit_caps_convex_radius_to_five_percent() {
    // testBox second block: enabling the limit caps the radius at
    // innerSphereRadius * 0.05; the SDK treats the config value as an enable
    // flag and hardcodes the 5% ratio.
    let config = HullSimplifyConfig {
        limit_simplifications_based_on_inner_sphere_radius: 0.05,
        ..HullSimplifyConfig::default()
    };
    let shape = ConvexHullShape::try_from_points_simplified(cube_points(0.01), 0.01, config)
        .expect("limited box hull");
    assert!(
        shape.convex_radius() <= 0.01 * 0.05,
        "convex radius {}",
        shape.convex_radius()
    );
}

#[test]
fn invalid_simplify_config_is_reported() {
    let config = HullSimplifyConfig {
        limit_simplifications_based_on_inner_sphere_radius: f32::NAN,
        ..HullSimplifyConfig::default()
    };
    assert!(ConvexHullShape::try_from_points_simplified(cube_points(1.0), 0.0, config,).is_err());
}

#[test]
fn invalid_tolerance_simplify_config_is_reported() {
    let config = HullSimplifyConfig {
        tolerance: -0.1,
        ..HullSimplifyConfig::default()
    };
    assert!(ConvexHullShape::try_from_points_simplified(cube_points(1.0), 0.0, config,).is_err());
}

fn falling_simplified_world() -> World {
    let config = HullSimplifyConfig {
        tolerance: 0.1,
        max_vertices: Some(8),
        ..HullSimplifyConfig::default()
    };
    let shape = ConvexHullShape::try_from_points_simplified(octagonal_prism(0.5, 0.5), 0.0, config)
        .unwrap();
    let mut world = World::new(WorldCinfo::new());
    world.set_gravity(Vec4::from_xyz(0.0, -9.81, 0.0));
    world.create_body(
        &BodyCinfo::new(Arc::new(shape) as Arc<dyn Shape>)
            .with_motion_type(MotionType::Dynamic)
            .with_mass(1.0)
            .with_position(Vec4::from_xyz(0.0, 10.0, 0.0)),
    );
    for _ in 0..120 {
        world.step(1.0 / 60.0);
    }
    world
}

#[test]
fn simplified_hull_world_is_bitwise_deterministic() {
    assert_eq!(
        hash_world(&falling_simplified_world()),
        hash_world(&falling_simplified_world())
    );
}
