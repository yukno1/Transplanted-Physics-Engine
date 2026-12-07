//! End-to-end coverage of the opt-in `hknpScaledConvexShape` subset.
//!
//! The shape never changes an existing default path: these tests exercise the
//! explicit constructor, world simulation with scaled shapes, deterministic
//! threaded stepping and the generic hkx record bridge.

use std::collections::BTreeMap;
use std::sync::Arc;

use glam::{Quat, Vec3};
use proton::body::BodyCinfo;
use proton::convert::shape_from_item;
use proton::math::{Transform, Vec4, Vec4Ext};
use proton::np_types::{BodyId, MotionType, ShapeType};
use proton::serialize::{Bundle, Record, TypeId, TypeInfo, TypeMeta, Value};
use proton::shape::{BoxShape, ScaleMode, ScaledConvexShape, Shape, polytope_faces};
use proton::world::{World, WorldCinfo};

const STEP: f32 = 1.0 / 60.0;

fn scaled_box(half: Vec4, radius: f32, scale: Vec4, mode: ScaleMode) -> Arc<dyn Shape> {
    Arc::new(
        ScaledConvexShape::new(
            Arc::new(BoxShape::with_convex_radius(half, radius)),
            scale,
            mode,
        )
        .expect("scaled box"),
    ) as Arc<dyn Shape>
}

fn falling_scene() -> (World, BodyId) {
    let mut world = World::new(WorldCinfo::new());
    world.create_body(
        &BodyCinfo::new(Arc::new(BoxShape::with_convex_radius(
            Vec4::from_xyz(6.0, 0.5, 6.0),
            0.0,
        )))
        .with_position(Vec4::from_xyz(0.0, -0.5, 0.0)),
    );
    let falling = world.create_body(
        &BodyCinfo::new(scaled_box(
            Vec4::from_xyz(0.5, 0.5, 0.5),
            0.0,
            Vec4::from_xyz(2.0, 1.0, 1.5),
            ScaleMode::ScaleVertices,
        ))
        .with_motion_type(MotionType::Dynamic)
        .with_mass(1.0)
        .with_position(Vec4::from_xyz(0.0, 3.0, 0.0)),
    );
    (world, falling)
}

#[test]
fn scaled_aabb_matches_manual_column_scaling() {
    let shape = scaled_box(
        Vec4::from_xyz(1.0, 0.5, 2.0),
        0.0,
        Vec4::from_xyz(2.0, 3.0, 0.5),
        ScaleMode::ScaleVertices,
    );
    let rotation = Quat::from_axis_angle(Vec3::Z, core::f32::consts::FRAC_PI_2);
    let transform = Transform::from_quat(rotation, Vec4::from_xyz(10.0, 0.0, 0.0));
    let aabb = shape.calc_aabb(&transform);

    // Scaled local extents are (2, 1.5, 1); a 90-degree Z rotation swaps x/y,
    // so world extents are (1.5, 2, 1) around translation (10, 0, 0).
    assert!((aabb.min.x - 8.5).abs() < 1e-5, "min.x = {}", aabb.min.x);
    assert!((aabb.max.x - 11.5).abs() < 1e-5, "max.x = {}", aabb.max.x);
    assert!((aabb.min.y - -2.0).abs() < 1e-5, "min.y = {}", aabb.min.y);
    assert!((aabb.max.y - 2.0).abs() < 1e-5, "max.y = {}", aabb.max.y);
    assert!((aabb.min.z - -1.0).abs() < 1e-5, "min.z = {}", aabb.min.z);
    assert!((aabb.max.z - 1.0).abs() < 1e-5, "max.z = {}", aabb.max.z);
}

#[test]
fn scaled_box_falls_and_rests_on_ground() {
    let (mut world, falling) = falling_scene();
    for _ in 0..180 {
        world.step(STEP);
    }
    let position = world
        .body(falling)
        .expect("falling body")
        .transform
        .translation;
    assert!(
        position.y > 0.35 && position.y < 0.9,
        "scaled box should rest above the ground, y = {}",
        position.y
    );
    assert!(
        world.last_manifold_count() > 0,
        "scaled convex box must produce contacts"
    );
}

#[test]
fn scaled_box_is_bitwise_stable_across_thread_counts() {
    let (mut serial, _) = falling_scene();
    let (mut parallel, _) = falling_scene();
    for _ in 0..120 {
        serial.step(STEP);
        parallel.step_with_threads(STEP, 4);
    }
    assert_eq!(
        serial.snapshot().to_text(),
        parallel.snapshot().to_text(),
        "1-thread and 4-thread traces must be bit-identical"
    );
}

#[test]
fn scaled_faces_are_transformed_and_kept_in_face_clip() {
    let shape = scaled_box(
        Vec4::ONE,
        0.0,
        Vec4::from_xyz(2.0, 3.0, 4.0),
        ScaleMode::ScaleVertices,
    );
    let faces = polytope_faces(shape.as_ref()).expect("scaled box faces");
    assert_eq!(faces.len(), 6);
    assert!(faces[0].vertices.contains(&Vec4::from_xyz(2.0, -3.0, -4.0)));
    assert_eq!(faces[0].normal, Vec4::X);

    let (mut world, _) = falling_scene();
    for _ in 0..60 {
        world.step(STEP);
    }
    assert!(world.last_manifold_count() > 0);
}

fn type_meta(id: TypeId, name: &str) -> TypeMeta {
    TypeMeta {
        id,
        parent: 0,
        name: Some(name.to_string()),
        format: None,
        subtype: None,
        version: None,
        size: 32,
        align: 8,
        flags: 0,
        fields: Vec::new(),
        interfaces: Vec::new(),
    }
}

fn vec4_value(v: Vec4) -> Value {
    Value::Array(vec![
        Value::Float(v.x as f64),
        Value::Float(v.y as f64),
        Value::Float(v.z as f64),
        Value::Float(v.w as f64),
    ])
}

#[test]
fn hkx_record_bridge_builds_scaled_convex_shape() {
    let child = Record {
        type_id: 1,
        fields: vec![
            (
                "m_halfExtents".to_string(),
                vec4_value(Vec4::from_xyz(1.0, 2.0, 3.0)),
            ),
            ("m_convexRadius".to_string(), Value::Float(0.0)),
        ],
    };
    let scaled = Record {
        type_id: 2,
        fields: vec![
            ("m_shape".to_string(), Value::Record(child.clone())),
            (
                "m_scale".to_string(),
                vec4_value(Vec4::from_xyz(2.0, 0.5, 1.0)),
            ),
            ("m_scaleMode".to_string(), Value::Int(1)),
        ],
    };
    let bundle = Bundle {
        sdk_version: None,
        type_info: TypeInfo {
            identities: Vec::new(),
            types: vec![
                None,
                Some(type_meta(1, "hknpBoxShape")),
                Some(type_meta(2, "hknpScaledConvexShape")),
            ],
        },
        items: Vec::new(),
        data: Vec::new(),
        fixups: BTreeMap::new(),
        objects: vec![Value::Void, Value::Record(child), Value::Record(scaled)],
    };

    let shape = shape_from_item(&bundle, 2).expect("scaled shape from record");
    let scaled = shape
        .as_any()
        .downcast_ref::<ScaledConvexShape>()
        .expect("downcast to ScaledConvexShape");
    assert_eq!(scaled.scale(), Vec4::from_xyz(2.0, 0.5, 1.0));
    assert_eq!(scaled.convex_radius(), 0.0);
    assert_eq!(scaled.child().shape_type(), ShapeType::Box);
}
