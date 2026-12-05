//! Integration tests for the opt-in SDK-style shape-key layout.
//!
//! The default world keeps the portable leaf-key encoding. With the switch
//! enabled, query and trigger leaf keys use SDK-style left-aligned paths while
//! geometry, event ordering and multi-thread trajectories stay deterministic.

use std::sync::{Arc, Mutex};

use proton::body::BodyCinfo;
use proton::collide::query::leaf_key;
use proton::extensions::WorldTriggerEvent;
use proton::math::{Quat, Transform, Vec4, Vec4Ext};
use proton::np_types::{MotionType, ShapeKey, ShapeKeyPath};
use proton::shape::{
    CompoundShape, ConvexHullShape, HeightFieldShape, MeshShape, Shape, ShapeInstance, SphereShape,
};
use proton::world::{QueryFilter, World, WorldCinfo};

const MESH_KEY_BITS: u8 = 25;
const HULL_FACE_KEY_BITS: u8 = 9;

fn bit_width(value: usize) -> u8 {
    if value == 0 {
        0
    } else {
        (usize::BITS - value.leading_zeros()) as u8
    }
}

fn mesh_sdk_key(index: u32) -> ShapeKey {
    ShapeKeyPath::from_local_key(index, MESH_KEY_BITS).get_key()
}

fn height_field_sdk_key(size: usize, cell_z: usize, cell_x: usize, sub: usize) -> ShapeKey {
    let bits_x = bit_width(size - 1);
    let bits = bits_x + bit_width(size - 1) + 2;
    let local = ((cell_z as u32) << (1 + bits_x)) | ((cell_x as u32) << 1) | (sub as u32 & 1);
    ShapeKeyPath::from_local_key(local, bits).get_key()
}

fn compound_sdk_child_key(child_index: u32, child_bits: u8) -> ShapeKey {
    let mut path = ShapeKeyPath::new();
    path.extend_key(child_index, child_bits);
    path.get_key()
}

fn quad_mesh() -> Arc<dyn Shape> {
    Arc::new(MeshShape::new(
        vec![
            Vec4::from_xyz(-2.0, 0.0, -2.0),
            Vec4::from_xyz(2.0, 0.0, -2.0),
            Vec4::from_xyz(2.0, 0.0, 2.0),
            Vec4::from_xyz(-2.0, 0.0, 2.0),
        ],
        vec![[0, 1, 2], [0, 2, 3]],
    )) as Arc<dyn Shape>
}

fn world_with(shape: Arc<dyn Shape>, sdk: bool) -> World {
    let cinfo = if sdk {
        WorldCinfo::new().with_sdk_shape_keys()
    } else {
        WorldCinfo::new()
    };
    let mut world = World::new(cinfo);
    world.set_gravity(Vec4::ZERO);
    world.create_body(&BodyCinfo::new(shape).with_motion_type(MotionType::Static));
    world
}

fn trigger_events(shape: Arc<dyn Shape>, sdk: bool, threads: usize) -> Vec<WorldTriggerEvent> {
    let cinfo = if sdk {
        WorldCinfo::new().with_sdk_shape_keys()
    } else {
        WorldCinfo::new()
    };
    let mut world = World::new(cinfo);
    world.set_gravity(Vec4::ZERO);
    let trigger = world.create_body(
        &BodyCinfo::new(Arc::new(SphereShape::new(Vec4::ZERO, 0.3)) as Arc<dyn Shape>)
            .with_motion_type(MotionType::Static)
            .with_position(Vec4::from_xyz(1.5, 0.0, -1.5)),
    );
    let other = world.create_body(
        &BodyCinfo::new(shape)
            .with_motion_type(MotionType::Static)
            .with_position(Vec4::ZERO),
    );
    assert!(trigger < other);
    world.set_body_trigger(trigger, true);

    let events = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&events);
    world.subscribe_trigger_events(move |event| sink.lock().unwrap().push(*event));
    if threads == 1 {
        world.step(0.0);
    } else {
        world.step_with_threads(0.0, threads);
    }
    events.lock().unwrap().clone()
}

#[test]
fn default_world_keeps_portable_shape_keys() {
    let world = world_with(quad_mesh(), false);
    assert_eq!(
        world.cinfo().shape_key_layout,
        proton::world::ShapeKeyLayout::Portable
    );
    let hit = world
        .raycast(Vec4::from_xyz(0.0, 5.0, 0.0), -Vec4::Y, 10.0)
        .expect("mesh ray must hit");
    assert_eq!(hit.shape_key, leaf_key::new(leaf_key::MESH, 0));
}

#[test]
fn sdk_layout_changes_query_leaf_keys_without_moving_hits() {
    let portable = world_with(quad_mesh(), false);
    let sdk = world_with(quad_mesh(), true);
    let filter = QueryFilter::default();
    let a = portable
        .raycast_filtered(Vec4::from_xyz(0.0, 5.0, 0.0), -Vec4::Y, 10.0, &filter)
        .expect("mesh ray must hit");
    let b = sdk
        .raycast_filtered(Vec4::from_xyz(0.0, 5.0, 0.0), -Vec4::Y, 10.0, &filter)
        .expect("mesh ray must hit");
    assert_eq!(a.hit_fraction, b.hit_fraction);
    assert_eq!(a.position, b.position);
    assert_eq!(a.normal, b.normal);
    assert_eq!(a.shape_key, leaf_key::new(leaf_key::MESH, 0));
    assert_eq!(b.shape_key, mesh_sdk_key(0));

    let heightfield: Arc<dyn Shape> = Arc::new(
        HeightFieldShape::new(4, 4, Vec4::ONE, vec![0.0; 16]).expect("valid height field"),
    );
    let sdk = world_with(heightfield, true);
    let hit = sdk
        .raycast(Vec4::from_xyz(1.5, 5.0, 1.5), -Vec4::Y, 10.0)
        .expect("height-field ray must hit");
    assert_eq!(hit.shape_key, height_field_sdk_key(4, 1, 1, 0));
}

#[test]
fn sdk_layout_covers_compound_and_hull_face_keys() {
    let compound: Arc<dyn Shape> = Arc::new(CompoundShape::new(vec![
        ShapeInstance::new(
            Transform::IDENTITY,
            Arc::new(SphereShape::new(Vec4::ZERO, 0.5)),
        ),
        ShapeInstance::new(
            Transform::from_quat(Quat::IDENTITY, Vec4::from_xyz(5.0, 0.0, 0.0)),
            Arc::new(SphereShape::new(Vec4::ZERO, 0.5)),
        ),
    ]));
    let sdk = world_with(compound, true);
    let hit = sdk
        .raycast(Vec4::from_xyz(0.0, -5.0, 0.0), Vec4::Y, 10.0)
        .expect("compound ray must hit");
    assert_eq!(hit.shape_key, compound_sdk_child_key(0, 2));

    let hull: Arc<dyn Shape> = Arc::new(ConvexHullShape::new(
        vec![
            Vec4::ZERO,
            Vec4::from_xyz(1.0, 0.0, 0.0),
            Vec4::from_xyz(0.0, 1.0, 0.0),
        ],
        vec![[0, 1, 2]],
        0.0,
    ));
    let sdk = world_with(hull, true);
    let hit = sdk
        .raycast(Vec4::from_xyz(1.0 / 3.0, 1.0 / 3.0, 5.0), -Vec4::Z, 10.0)
        .expect("hull face ray must hit");
    assert_eq!(
        hit.shape_key,
        ShapeKeyPath::from_local_key(0, HULL_FACE_KEY_BITS).get_key()
    );
}

#[test]
fn sdk_trigger_events_are_deterministic_across_thread_counts() {
    let serial = trigger_events(quad_mesh(), true, 1);
    let parallel = trigger_events(quad_mesh(), true, 4);
    assert_eq!(serial.len(), 1);
    assert_eq!(serial, parallel);
    assert_eq!(serial[0].shape_key_b, mesh_sdk_key(0));

    let portable = trigger_events(quad_mesh(), false, 1);
    assert_eq!(portable[0].shape_key_b, leaf_key::new(leaf_key::MESH, 0));
}
