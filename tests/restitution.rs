//! Integration tests for restitution: the `hknpRestitutionModifier` subset
//! (bounce via the previous-step velocity criteria), energy non-gain, resting
//! stability and thread-order bit-exactness.

use std::sync::Arc;

use proton::body::BodyCinfo;
use proton::body::material::{CombinePolicy, Material, MaterialLibrary};
use proton::math::{Vec4, Vec4Ext};
use proton::np_types::{MaterialId, MotionType};
use proton::shape::{BoxShape, Shape, SphereShape};
use proton::world::{World, WorldCinfo};

const DT: f32 = 1.0 / 60.0;

fn box_ground_shape() -> Arc<dyn Shape> {
    Arc::new(BoxShape::with_convex_radius(
        Vec4::from_xyz(20.0, 0.5, 20.0),
        0.0,
    )) as Arc<dyn Shape>
}

/// Ground plate carrying the given material.
fn material_ground(material_id: MaterialId) -> BodyCinfo {
    BodyCinfo::new(box_ground_shape())
        .with_position(Vec4::from_xyz(0.0, -0.5, 0.0))
        .with_material(material_id)
}

fn bouncing_ball() -> BodyCinfo {
    let shape = Arc::new(SphereShape::new(Vec4::ZERO, 0.5)) as Arc<dyn Shape>;
    BodyCinfo::new(shape)
        .with_motion_type(MotionType::Dynamic)
        .with_mass(1.0)
        .with_position(Vec4::from_xyz(0.0, 4.0, 0.0))
}

/// Bounce world with the given ground material id and library.
fn bounce_world(material_id: MaterialId, library: MaterialLibrary) -> World {
    let mut world = World::new(WorldCinfo::new());
    world.set_material_library(library);
    world.create_body(&material_ground(material_id));
    world.create_body(&bouncing_ball());
    world
}

/// Velocity samples of the ball (the last body) over `steps` steps.
fn ball_velocity_trace(world: &mut World, steps: usize) -> Vec<f32> {
    let id = world.bodies().map(|body| body.id).last().unwrap();
    let mut trace = Vec::with_capacity(steps);
    for _ in 0..steps {
        world.step(DT);
        trace.push(world.body_linear_velocity(id).unwrap().y);
    }
    trace
}

#[test]
fn ball_bounces_on_restitution_ground() {
    // Ground restitution 0.8 combines (MAX policy) with the ball's 0.0.
    let mut library = MaterialLibrary::new();
    library.set(MaterialId::new(1), Material::DEFAULT.with_restitution(0.8));
    let mut world = bounce_world(MaterialId::new(1), library);
    let trace = ball_velocity_trace(&mut world, 240);

    let impact = trace.iter().copied().fold(f32::MIN, f32::min);
    let bounce = trace.iter().copied().fold(0.0f32, f32::max);
    assert!(
        impact < -5.0,
        "ball should fall fast, min velocity {impact}"
    );
    assert!(
        bounce > 2.0,
        "ball should bounce upward after impact, max velocity {bounce}"
    );
    // Bounce speed must not exceed restitution x impact speed (plus slack for
    // the gravity reference term).
    assert!(
        bounce <= impact.abs() * 0.8 + 0.6,
        "bounce {bounce} exceeds restitution estimate of impact {impact}"
    );
}

#[test]
fn zero_restitution_never_bounces() {
    // Default library: restitution 0 everywhere; the ball must never move up.
    let mut world = bounce_world(MaterialId::PRESET_DEFAULT, MaterialLibrary::new());
    let trace = ball_velocity_trace(&mut world, 240);
    let impact = trace.iter().copied().fold(f32::MIN, f32::min);
    assert!(
        impact < -5.0,
        "ball should fall fast, min velocity {impact}"
    );
    let bounce = trace.iter().copied().fold(0.0f32, f32::max);
    // Baumgarte recovery alone can push up to `max_recovery_speed` (1 m/s);
    // restitution would clearly exceed that.
    assert!(
        bounce <= 1.05,
        "ball must never gain restitution velocity, max {bounce}"
    );
}

#[test]
fn resting_body_stays_at_rest() {
    // After settling on the restitution ground, the criteria must stop
    // producing restitution (no perpetual jitter).
    let mut library = MaterialLibrary::new();
    library.set(
        MaterialId::new(1),
        Material::DEFAULT
            .with_restitution(0.8)
            .with_restitution_combine_policy(CombinePolicy::Min),
    );
    let mut world = bounce_world(MaterialId::new(1), library);
    let id = world.bodies().map(|body| body.id).last().unwrap();
    for _ in 0..600 {
        world.step(DT);
    }
    let settled_y = world.body_position(id).unwrap().y;
    for _ in 0..60 {
        world.step(DT);
        let velocity = world.body_linear_velocity(id).unwrap();
        let position = world.body_position(id).unwrap();
        assert!(
            velocity.y.abs() <= 0.05,
            "resting ball velocity jittered: {}",
            velocity.y
        );
        assert!(
            (position.y - settled_y).abs() <= 0.05,
            "resting ball position drifted: {} -> {}",
            settled_y,
            position.y
        );
    }
}

#[test]
fn restitution_trace_is_deterministic() {
    let mut library = MaterialLibrary::new();
    library.set(MaterialId::new(1), Material::DEFAULT.with_restitution(0.8));
    let mut world_a = bounce_world(MaterialId::new(1), library.clone());
    let mut world_b = bounce_world(MaterialId::new(1), library);
    let trace_a = ball_velocity_trace(&mut world_a, 120);
    let trace_b = ball_velocity_trace(&mut world_b, 120);
    for (a, b) in trace_a.iter().zip(&trace_b) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}

#[test]
fn restitution_matches_across_thread_counts() {
    let mut library = MaterialLibrary::new();
    library.set(MaterialId::new(1), Material::DEFAULT.with_restitution(0.8));
    let mut serial = bounce_world(MaterialId::new(1), library.clone());
    let mut parallel = bounce_world(MaterialId::new(1), library);
    let id_serial = serial.bodies().map(|body| body.id).last().unwrap();
    let id_parallel = parallel.bodies().map(|body| body.id).last().unwrap();
    for _ in 0..120 {
        serial.step(DT);
        parallel.step_with_threads(DT, 4);
    }
    assert!(
        serial.body_position(id_serial).unwrap().x.to_bits()
            == parallel.body_position(id_parallel).unwrap().x.to_bits()
            && serial.body_position(id_serial).unwrap().y.to_bits()
                == parallel.body_position(id_parallel).unwrap().y.to_bits()
            && serial.body_position(id_serial).unwrap().z.to_bits()
                == parallel.body_position(id_parallel).unwrap().z.to_bits(),
        "restitution must produce bit-identical results for 1 and 4 threads"
    );
}
