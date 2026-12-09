//! Integration tests for the material library: friction combine policies,
//! per-body material ids, fallback for invalid ids and modifier precedence.
//! Mirrors the scenario style of `collision_filters.rs`.

use std::sync::Arc;

use proton::body::BodyCinfo;
use proton::body::material::{CombinePolicy, Material, MaterialLibrary};
use proton::math::{Vec4, Vec4Ext};
use proton::np_types::{BodyId, MaterialId, MotionType};
use proton::shape::{BoxShape, Shape};
use proton::world::{ContactEditAction, ContactModifier, EditableContact, World, WorldCinfo};

fn box_shape(half_extents: Vec4) -> Arc<dyn Shape> {
    Arc::new(BoxShape::with_convex_radius(half_extents, 0.0)) as Arc<dyn Shape>
}

fn ground() -> BodyCinfo {
    // Static ground plate with the default material.
    BodyCinfo::new(box_shape(Vec4::from_xyz(20.0, 0.5, 20.0)))
        .with_position(Vec4::from_xyz(0.0, -0.5, 0.0))
}

fn slider(material_id: MaterialId) -> BodyCinfo {
    BodyCinfo::new(box_shape(Vec4::from_xyz(0.25, 0.25, 0.25)))
        .with_motion_type(MotionType::Dynamic)
        .with_mass(1.0)
        .with_position(Vec4::from_xyz(0.0, 0.26, 0.0))
        .with_linear_velocity(Vec4::from_xyz(5.0, 0.0, 0.0))
        .with_material(material_id)
}

/// Slide distance after 240 steps for a world with the given library.
fn slide_distance(material_id: MaterialId, library: MaterialLibrary) -> f32 {
    let mut world = World::new(WorldCinfo::new());
    world.set_material_library(library);
    world.create_body(&ground());
    let body = world.create_body(&slider(material_id));
    for _ in 0..240 {
        world.step(1.0 / 60.0);
    }
    world.body_position(body).unwrap().x
}

/// Bitwise equality of two world positions.
fn positions_bitwise_equal(a: Vec4, b: Vec4) -> bool {
    a.x.to_bits() == b.x.to_bits()
        && a.y.to_bits() == b.y.to_bits()
        && a.z.to_bits() == b.z.to_bits()
}

#[test]
fn default_library_resolves_presets() {
    let world = World::new(WorldCinfo::new());
    let library = world.material_library();
    let default = library.get(MaterialId::PRESET_DEFAULT);
    assert_eq!(default.dynamic_friction, 0.5);
    assert_eq!(default.restitution, 0.0);
    assert_eq!(default.friction_combine_policy, CombinePolicy::Min);
    assert_eq!(
        library.get(MaterialId::PRESET_CONTACT_SOLVER_TRIGGER),
        default
    );
}

#[test]
fn lower_friction_material_slides_farther() {
    // Slider materials use the MIN policy, so the pair friction is
    // min(slider, ground 0.5): ice (0.05) slides farther than rubber (1.0).
    let mut library = MaterialLibrary::new();
    library.set(
        MaterialId::new(5),
        Material::DEFAULT
            .with_dynamic_friction(0.05)
            .with_friction_combine_policy(CombinePolicy::Min),
    );
    library.set(
        MaterialId::new(6),
        Material::DEFAULT
            .with_dynamic_friction(1.0)
            .with_friction_combine_policy(CombinePolicy::Min),
    );
    let ice = slide_distance(MaterialId::new(5), library.clone());
    let rubber = slide_distance(MaterialId::new(6), library);
    assert!(
        ice > rubber + 1.0,
        "ice slide {ice} should exceed rubber slide {rubber}"
    );
}

#[test]
fn max_policy_out_friction_stops_sooner_than_min_policy() {
    // Same slider friction value, different combine policy against the 0.5
    // ground: Max(1.0, 0.5) = 1.0 brakes harder than Min(1.0, 0.5) = 0.5.
    let mut min_library = MaterialLibrary::new();
    min_library.set(
        MaterialId::new(7),
        Material::DEFAULT
            .with_dynamic_friction(1.0)
            .with_friction_combine_policy(CombinePolicy::Min),
    );
    let mut max_library = MaterialLibrary::new();
    max_library.set(
        MaterialId::new(7),
        Material::DEFAULT
            .with_dynamic_friction(1.0)
            .with_friction_combine_policy(CombinePolicy::Max),
    );
    let with_min = slide_distance(MaterialId::new(7), min_library);
    let with_max = slide_distance(MaterialId::new(7), max_library);
    assert!(
        with_max < with_min,
        "MAX policy slide {with_max} should be shorter than MIN policy slide {with_min}"
    );
}

#[test]
fn invalid_material_id_falls_back_to_default_preset() {
    // Two identical worlds: one uses an explicit invalid id, one the default
    // preset; both must stay bitwise identical.
    let mut world_a = World::new(WorldCinfo::new());
    world_a.create_body(&ground());
    let a = world_a.create_body(&slider(MaterialId::INVALID));
    let mut world_b = World::new(WorldCinfo::new());
    world_b.create_body(&ground());
    let b = world_b.create_body(&slider(MaterialId::PRESET_DEFAULT));
    for _ in 0..120 {
        world_a.step(1.0 / 60.0);
        world_b.step(1.0 / 60.0);
    }
    assert!(positions_bitwise_equal(
        world_a.body_position(a).unwrap(),
        world_b.body_position(b).unwrap()
    ));
}

/// Zero-friction override: cancels the material's friction.
struct ZeroFriction;

impl ContactModifier for ZeroFriction {
    fn modify(&self, contact: &mut EditableContact) -> ContactEditAction {
        contact.friction = 0.0;
        ContactEditAction::Keep
    }
}

#[test]
fn contact_modifier_overrides_material_friction() {
    let mut frictionless = World::new(WorldCinfo::new());
    frictionless.register_contact_modifier(Arc::new(ZeroFriction));
    frictionless.create_body(&ground());
    let body = frictionless.create_body(&slider(MaterialId::PRESET_DEFAULT));

    // A high-friction world for comparison.
    let mut grippy = World::new(WorldCinfo::new());
    let mut library = MaterialLibrary::new();
    library.set(
        MaterialId::new(5),
        Material::DEFAULT
            .with_dynamic_friction(2.0)
            .with_friction_combine_policy(CombinePolicy::Max),
    );
    grippy.set_material_library(library);
    grippy.create_body(&ground());
    let grippy_body = grippy.create_body(&slider(MaterialId::new(5)));

    for _ in 0..120 {
        frictionless.step(1.0 / 60.0);
        grippy.step(1.0 / 60.0);
    }
    let frictionless_x = frictionless.body_position(body).unwrap().x;
    let grippy_x = grippy.body_position(grippy_body).unwrap().x;
    assert!(
        frictionless_x > grippy_x + 2.0,
        "frictionless slide {frictionless_x} should exceed high-friction slide {grippy_x}"
    );
}

#[test]
fn deterministic_slide_run_vs_run() {
    let mut library = MaterialLibrary::new();
    library.set(
        MaterialId::new(5),
        Material::DEFAULT
            .with_dynamic_friction(0.05)
            .with_friction_combine_policy(CombinePolicy::Min),
    );
    let run_a = slide_distance(MaterialId::new(5), library.clone());
    let run_b = slide_distance(MaterialId::new(5), library);
    assert_eq!(run_a.to_bits(), run_b.to_bits());
}

const STEP: f32 = 1.0 / 60.0;
const SLIP_SPEED: f32 = 0.05;

/// Ground and slider share a low dynamic friction; `slider_static` controls
/// only the static value, so the extra friction is the sole difference.
fn static_friction_library(slider_static: f32) -> MaterialLibrary {
    let mut library = MaterialLibrary::new();
    let low_dynamic = Material::DEFAULT
        .with_dynamic_friction(0.05)
        .with_static_friction(0.05)
        .with_friction_combine_policy(CombinePolicy::Min);
    library.set(MaterialId::PRESET_DEFAULT, low_dynamic);
    library.set(
        MaterialId::new(5),
        low_dynamic.with_static_friction(slider_static),
    );
    library
}

fn resting_slider() -> BodyCinfo {
    BodyCinfo::new(box_shape(Vec4::from_xyz(0.25, 0.25, 0.25)))
        .with_motion_type(MotionType::Dynamic)
        .with_mass(1.0)
        .with_position(Vec4::from_xyz(0.0, 0.25, 0.0))
        .with_material(MaterialId::new(5))
}

fn settled_world(library: MaterialLibrary, warm_starting: bool, threads: usize) -> (World, BodyId) {
    let mut world = World::new(WorldCinfo::new().with_warm_starting(warm_starting));
    world.set_material_library(library);
    world.create_body(&ground());
    let body = world.create_body(&resting_slider());
    // Two resting steps establish a non-saturated friction feedback for the
    // persistent contact; a fresh contact starts with zero feedback.
    for _ in 0..2 {
        if threads == 1 {
            world.step(STEP);
        } else {
            world.step_with_threads(STEP, threads);
        }
    }
    (world, body)
}

fn inject_slip(world: &mut World, body: BodyId) {
    let velocity = world.body_linear_velocity(body).unwrap();
    world.set_body_linear_velocity(body, Vec4::from_xyz(SLIP_SPEED, velocity.y, velocity.z));
}

fn slip_distance(world: &mut World, body: BodyId, threads: usize, steps: usize) -> f32 {
    for _ in 0..steps {
        if threads == 1 {
            world.step(STEP);
        } else {
            world.step_with_threads(STEP, threads);
        }
    }
    world.body_position(body).unwrap().x
}

#[test]
fn static_friction_extra_stops_small_slip_after_settling() {
    let (mut static_world, static_body) = settled_world(static_friction_library(0.9), true, 1);
    let (mut dynamic_world, dynamic_body) = settled_world(static_friction_library(0.05), true, 1);
    inject_slip(&mut static_world, static_body);
    inject_slip(&mut dynamic_world, dynamic_body);

    let static_x = slip_distance(&mut static_world, static_body, 1, 30);
    let dynamic_x = slip_distance(&mut dynamic_world, dynamic_body, 1, 30);
    assert!(
        static_x.abs() < 1e-4,
        "static friction should stop {SLIP_SPEED} m/s slip, got {static_x}"
    );
    assert!(
        dynamic_x > 1e-3,
        "dynamic-only friction should leave measurable slide, got {dynamic_x}"
    );
}

#[test]
fn intermediate_static_friction_gives_intermediate_slide() {
    let (mut low_world, low_body) = settled_world(static_friction_library(0.05), true, 1);
    let (mut mid_world, mid_body) = settled_world(static_friction_library(0.2), true, 1);
    let (mut high_world, high_body) = settled_world(static_friction_library(0.9), true, 1);
    inject_slip(&mut low_world, low_body);
    inject_slip(&mut mid_world, mid_body);
    inject_slip(&mut high_world, high_body);

    let low_x = slip_distance(&mut low_world, low_body, 1, 30);
    let mid_x = slip_distance(&mut mid_world, mid_body, 1, 30);
    let high_x = slip_distance(&mut high_world, high_body, 1, 30);
    assert!(
        low_x > mid_x && mid_x > high_x,
        "slide distances should be ordered by static friction: {low_x}, {mid_x}, {high_x}"
    );
}

#[test]
fn disabling_warm_starting_disables_static_friction_extra() {
    let (mut warm_world, warm_body) = settled_world(static_friction_library(0.9), true, 1);
    let (mut cold_world, cold_body) = settled_world(static_friction_library(0.9), false, 1);
    inject_slip(&mut warm_world, warm_body);
    inject_slip(&mut cold_world, cold_body);

    let warm_x = slip_distance(&mut warm_world, warm_body, 1, 30);
    let cold_x = slip_distance(&mut cold_world, cold_body, 1, 30);
    assert!(warm_x.abs() < 1e-4);
    assert!(
        cold_x > 1e-3,
        "without warm start there is no stored feedback, got {cold_x}"
    );
}

#[test]
fn static_friction_is_bitwise_identical_across_thread_counts() {
    let (mut serial, serial_body) = settled_world(static_friction_library(0.9), true, 1);
    let (mut parallel, parallel_body) = settled_world(static_friction_library(0.9), true, 4);
    inject_slip(&mut serial, serial_body);
    inject_slip(&mut parallel, parallel_body);

    let _ = slip_distance(&mut serial, serial_body, 1, 30);
    let _ = slip_distance(&mut parallel, parallel_body, 4, 30);
    assert_eq!(serial.snapshot().to_text(), parallel.snapshot().to_text());
}

fn oblique_slide_world(circular_cone: bool, threads: usize) -> (World, BodyId) {
    let cinfo = WorldCinfo::new().with_circular_friction_cone(circular_cone);
    let mut world = World::new(cinfo);
    world.set_material_library(static_friction_library(0.05));
    world.create_body(&ground());
    let body = world.create_body(&resting_slider());
    for _ in 0..2 {
        if threads == 1 {
            world.step(STEP);
        } else {
            world.step_with_threads(STEP, threads);
        }
    }
    let velocity = world.body_linear_velocity(body).unwrap();
    world.set_body_linear_velocity(body, Vec4::from_xyz(SLIP_SPEED, velocity.y, SLIP_SPEED));
    (world, body)
}

fn advance_oblique(world: &mut World, body: BodyId, threads: usize, steps: usize) -> Vec4 {
    for _ in 0..steps {
        if threads == 1 {
            world.step(STEP);
        } else {
            world.step_with_threads(STEP, threads);
        }
    }
    world.body_position(body).unwrap()
}

#[test]
fn circular_cone_allows_more_diagonal_slide_than_box_cone() {
    let (mut box_world, box_body) = oblique_slide_world(false, 1);
    let (mut cone_world, cone_body) = oblique_slide_world(true, 1);
    let box_position = advance_oblique(&mut box_world, box_body, 1, 30);
    let cone_position = advance_oblique(&mut cone_world, cone_body, 1, 30);
    assert!(
        cone_position.x > box_position.x + 1e-4 && cone_position.z > box_position.z + 1e-4,
        "box {box_position:?} cone {cone_position:?}"
    );
}

#[test]
fn circular_cone_is_bitwise_identical_across_thread_counts() {
    let (mut serial, serial_body) = oblique_slide_world(true, 1);
    let (mut parallel, parallel_body) = oblique_slide_world(true, 4);
    let _ = advance_oblique(&mut serial, serial_body, 1, 30);
    let _ = advance_oblique(&mut parallel, parallel_body, 4, 30);
    assert_eq!(serial.snapshot().to_text(), parallel.snapshot().to_text());
}

fn velocity_switch_world(enabled: bool, threads: usize) -> (World, BodyId) {
    let cinfo = WorldCinfo::new().with_velocity_friction_switch(enabled);
    let mut world = World::new(cinfo);
    world.set_material_library(static_friction_library(0.2));
    world.create_body(&ground());
    let body = world.create_body(&resting_slider());
    for _ in 0..2 {
        if threads == 1 {
            world.step(STEP);
        } else {
            world.step_with_threads(STEP, threads);
        }
    }
    inject_slip(&mut world, body);
    (world, body)
}

#[test]
fn velocity_friction_switch_reduces_small_slip() {
    let (mut plain, plain_body) = velocity_switch_world(false, 1);
    let (mut switched, switched_body) = velocity_switch_world(true, 1);
    let plain_x = slip_distance(&mut plain, plain_body, 1, 30);
    let switched_x = slip_distance(&mut switched, switched_body, 1, 30);
    assert!(
        switched_x < plain_x,
        "velocity RHS should resist slip: plain {plain_x}, switched {switched_x}"
    );
}

#[test]
fn velocity_friction_switch_is_bitwise_identical_across_thread_counts() {
    let (mut serial, serial_body) = velocity_switch_world(true, 1);
    let (mut parallel, parallel_body) = velocity_switch_world(true, 4);
    let _ = slip_distance(&mut serial, serial_body, 1, 30);
    let _ = slip_distance(&mut parallel, parallel_body, 4, 30);
    assert_eq!(serial.snapshot().to_text(), parallel.snapshot().to_text());
}
