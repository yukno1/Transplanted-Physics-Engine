//! Integration tests for the opt-in SolverData block-stream row view.
//!
//! The default world keeps the old per-point `SolverDataView` path and never
//! builds a block stream. With the switch enabled, hooks see all prepared rows
//! in stable order before final row construction and may append immediate
//! single-step contacts.

use std::sync::{Arc, Mutex};

use proton::body::BodyCinfo;
use proton::math::{Vec4, Vec4Ext};
use proton::np_types::{BodyId, MotionType};
use proton::shape::{BoxShape, Shape};
use proton::world::{
    ImmediateContactDesc, ImmediateContactPoint, SolverBlockContext, SolverBlockStream,
    SolverDataHook, SolverDataView, World, WorldCinfo,
};

const STEP: f32 = 1.0 / 60.0;

fn box_shape(half_extents: Vec4) -> Arc<dyn Shape> {
    Arc::new(BoxShape::with_convex_radius(half_extents, 0.0)) as Arc<dyn Shape>
}

fn ground_box_world(enabled: bool) -> (World, BodyId) {
    let mut world = World::new(WorldCinfo::new().with_solver_block_stream(enabled));
    world.create_body(
        &BodyCinfo::new(box_shape(Vec4::from_xyz(10.0, 0.5, 10.0)))
            .with_position(Vec4::from_xyz(0.0, -0.5, 0.0)),
    );
    let body = world.create_body(
        &BodyCinfo::new(box_shape(Vec4::splat(0.5)))
            .with_motion_type(MotionType::Dynamic)
            .with_mass(1.0)
            .with_position(Vec4::from_xyz(0.0, 0.6, 0.0)),
    );
    (world, body)
}

fn separated_world(enabled: bool) -> (World, BodyId, BodyId) {
    let mut world = World::new(WorldCinfo::new().with_solver_block_stream(enabled));
    let body_a = world.create_body(
        &BodyCinfo::new(box_shape(Vec4::from_xyz(1.0, 0.5, 1.0)))
            .with_position(Vec4::from_xyz(0.0, -0.5, 0.0)),
    );
    let body_b = world.create_body(
        &BodyCinfo::new(box_shape(Vec4::splat(0.5)))
            .with_motion_type(MotionType::Dynamic)
            .with_mass(1.0)
            .with_position(Vec4::from_xyz(20.0, 5.0, 20.0)),
    );
    (world, body_a, body_b)
}

struct SetFriction(f32);

impl SolverDataHook for SetFriction {
    fn modify(&self, _view: &mut SolverDataView<'_>) {}

    fn modify_block(&self, stream: &mut SolverBlockStream, _ctx: &SolverBlockContext<'_>) {
        for index in 0..stream.len() {
            if let Some(row) = stream.row_mut(index) {
                row.friction = self.0;
                row.normal_impulse = 1.0;
            }
        }
    }
}

struct AddFriction(f32);

impl SolverDataHook for AddFriction {
    fn modify(&self, _view: &mut SolverDataView<'_>) {}

    fn modify_block(&self, stream: &mut SolverBlockStream, _ctx: &SolverBlockContext<'_>) {
        for index in 0..stream.len() {
            if let Some(row) = stream.row_mut(index) {
                row.friction += self.0;
            }
        }
    }
}

struct AddImmediate {
    body_a: BodyId,
    body_b: BodyId,
}

impl SolverDataHook for AddImmediate {
    fn modify(&self, _view: &mut SolverDataView<'_>) {}

    fn modify_block(&self, stream: &mut SolverBlockStream, ctx: &SolverBlockContext<'_>) {
        let desc = ImmediateContactDesc {
            body_a: self.body_a,
            body_b: self.body_b,
            points: vec![ImmediateContactPoint {
                position: Vec4::ZERO,
                normal: Vec4::Y,
                penetration: 0.1,
            }],
            friction: ctx.friction_for_pair(self.body_a, self.body_b),
            ..ImmediateContactDesc::default()
        };
        stream.add_immediate_contact(&desc, ctx);
    }
}

struct AddInvalidImmediate {
    body_a: BodyId,
    body_b: BodyId,
}

impl SolverDataHook for AddInvalidImmediate {
    fn modify(&self, _view: &mut SolverDataView<'_>) {}

    fn modify_block(&self, stream: &mut SolverBlockStream, ctx: &SolverBlockContext<'_>) {
        let empty = ImmediateContactDesc {
            body_a: self.body_a,
            body_b: self.body_b,
            ..ImmediateContactDesc::default()
        };
        assert!(stream.add_immediate_contact(&empty, ctx).is_none());

        let non_finite = ImmediateContactDesc {
            body_a: self.body_a,
            body_b: self.body_b,
            points: vec![ImmediateContactPoint {
                position: Vec4::ZERO,
                normal: Vec4::new(f32::NAN, 0.0, 0.0, 0.0),
                penetration: 0.1,
            }],
            ..ImmediateContactDesc::default()
        };
        assert!(stream.add_immediate_contact(&non_finite, ctx).is_none());
    }
}

#[test]
fn block_stream_is_off_by_default() {
    let (mut world, _) = ground_box_world(false);
    world.register_solver_data_hook(Arc::new(SetFriction(0.9)));
    for _ in 0..10 {
        world.step(STEP);
    }

    assert!(!world.cinfo().enable_solver_block_stream);
    assert_eq!(world.last_solver_block_row_count(), 0);
    assert_eq!(world.last_immediate_contact_row_count(), 0);
}

#[test]
fn block_hook_edits_rows_before_constraints() {
    let (mut world, _) = ground_box_world(true);
    let observed = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&observed);
    world.subscribe_post_collide(move |event| {
        for point in &event.points {
            sink.lock().unwrap().push(point.friction);
        }
    });
    world.register_solver_data_hook(Arc::new(SetFriction(0.9)));
    for _ in 0..10 {
        world.step(STEP);
    }

    let frictions = observed.lock().unwrap().clone();
    assert!(!frictions.is_empty());
    assert!(frictions.iter().all(|friction| *friction == 0.9));
    assert!(world.last_solver_block_row_count() > 0);
    assert_eq!(world.last_immediate_contact_row_count(), 0);
}

#[test]
fn block_hooks_run_in_registration_order() {
    let (mut world, _) = ground_box_world(true);
    let observed = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&observed);
    world.subscribe_post_collide(move |event| {
        for point in &event.points {
            sink.lock().unwrap().push(point.friction);
        }
    });
    world.register_solver_data_hook(Arc::new(SetFriction(0.1)));
    world.register_solver_data_hook(Arc::new(AddFriction(0.2)));
    for _ in 0..10 {
        world.step(STEP);
    }

    let frictions = observed.lock().unwrap().clone();
    assert!(!frictions.is_empty());
    assert!(frictions.iter().all(|friction| *friction == 0.3));
}

#[test]
fn block_stream_runs_are_bitwise_identical_across_thread_counts() {
    fn simulate(threads: usize) -> String {
        let (mut world, _) = ground_box_world(true);
        world.register_solver_data_hook(Arc::new(SetFriction(0.75)));
        for _ in 0..30 {
            if threads == 1 {
                world.step(STEP);
            } else {
                world.step_with_threads(STEP, threads);
            }
        }
        world.snapshot().to_text()
    }

    assert_eq!(simulate(1), simulate(4));
}

#[test]
fn immediate_contacts_are_solved_in_the_same_step() {
    let (mut world, body_a, body_b) = separated_world(true);
    world.register_solver_data_hook(Arc::new(AddImmediate { body_a, body_b }));
    assert_eq!(world.last_contact_count(), 0);

    world.step(STEP);
    assert!(world.last_immediate_contact_row_count() > 0);
    assert!(world.last_contact_count() > 0);
}

#[test]
fn invalid_immediate_contacts_are_ignored() {
    let (mut world, body_a, body_b) = separated_world(true);
    world.register_solver_data_hook(Arc::new(AddInvalidImmediate { body_a, body_b }));

    world.step(STEP);
    assert_eq!(world.last_immediate_contact_row_count(), 0);
    assert_eq!(world.last_contact_count(), 0);
}
