//! Port of `NpBodyToConstraintsMapTest` (single-threaded `_st` subset).
//!
//! For every live body, `World::constraints_of_body` (the
//! `hknpBodyToConstraintsMap` subset) must list exactly the constraints found
//! by a full scan over `World::constraints` (`getConstraints`). The check runs
//! after creation and after every destruction batch. The original's `_mt`
//! variant allocates constraints from multiple threads through `hkTaskGraph`;
//! this port's `create_*_constraint` takes `&mut World`, so the concurrent
//! path is not expressible and stays documented as skipped.

use std::sync::Arc;

use proton::body::BodyCinfo;
use proton::math::{Vec4, Vec4Ext};
use proton::np_types::BodyId;
use proton::shape::{Shape, SphereShape};
use proton::world::{BallAndSocketCinfo, World, WorldCinfo};

fn static_sphere(radius: f32) -> BodyCinfo {
    let mut info = BodyCinfo::new(Arc::new(SphereShape::new(Vec4::ZERO, radius)) as Arc<dyn Shape>);
    info.position = Vec4::from_xyz(0.0, 10.0, 0.0);
    info
}

/// Port of `validateBodyToConstraintsMap`: for each live body the per-body
/// view must equal the full-scan view, element for element.
fn validate_body_to_constraints(world: &World) {
    let all_ids: Vec<_> = world.constraints().map(|(id, _)| id).collect();
    for body in world.bodies() {
        let body_id: BodyId = body.id;
        let mut attached: Vec<_> = world
            .constraints_of_body(body_id)
            .map(|(id, _)| id)
            .collect();
        let expected: Vec<_> = all_ids
            .iter()
            .copied()
            .filter(|id| {
                let joint = world
                    .constraint(*id)
                    .unwrap_or_else(|| panic!("constraint {id:?} must resolve"));
                let (a, b) = joint.bodies();
                a == body_id || b == body_id
            })
            .collect();
        attached.sort();
        let mut expected = expected;
        expected.sort();
        assert_eq!(
            attached, expected,
            "body {body_id:?}: per-body view must match the full scan"
        );
    }
}

#[test]
fn np_body_to_constraints_map_test_st() {
    // Port of NpBodyToConstraintsMapTest_st: 100 static bodies, i attaches
    // body i to i+1..i (5050 ball-and-socket constraints), then destroys them
    // in batches of 100 (reversed), re-validating after every batch.
    const NUM_BODIES: usize = 100;
    // The original declares capacity n(n+1)/2 but actually creates
    // sum(i) = n(n-1)/2 constraints (body i attaches i constraints).
    const NUM_CONSTRAINTS: usize = NUM_BODIES * (NUM_BODIES - 1) / 2;

    let mut world = World::new(WorldCinfo::new());
    let mut body_ids: Vec<BodyId> = Vec::with_capacity(NUM_BODIES);
    for index in 0..NUM_BODIES {
        let mut info = static_sphere(0.5);
        info.position = Vec4::from_xyz(index as f32 * 2.0, 10.0, 0.0);
        body_ids.push(world.create_body(&info));
    }
    assert_eq!(world.body_count(), NUM_BODIES);

    let mut constraint_ids: Vec<_> = Vec::with_capacity(NUM_CONSTRAINTS);
    // The original increments numConstraintsToAttach after body_index's inner
    // loop, so body i attaches exactly i constraints.
    for (num_constraints_to_attach, body_index) in (0..NUM_BODIES).enumerate() {
        for constraint_index in 0..num_constraints_to_attach {
            let info = BallAndSocketCinfo::new(
                body_ids[body_index],
                body_ids[(body_index + constraint_index + 1) % NUM_BODIES],
                Vec4::ZERO,
                Vec4::ZERO,
            );
            let id = world.create_ball_socket_constraint(&info);
            assert!(id.is_valid(), "constraint creation must succeed");
            constraint_ids.push(id);
        }
    }
    assert_eq!(constraint_ids.len(), NUM_CONSTRAINTS);
    assert_eq!(world.constraint_count(), NUM_CONSTRAINTS);
    validate_body_to_constraints(&world);

    // Incidence sanity: every constraint contributes exactly two endpoints,
    // so the per-body view must sum to 2 * NUM_CONSTRAINTS across all bodies.
    let total_endpoints: usize = body_ids
        .iter()
        .map(|body_id| world.constraints_of_body(*body_id).count())
        .sum();
    assert_eq!(total_endpoints, 2 * NUM_CONSTRAINTS);

    // Destroy in reversed batches of 100, re-validating after each batch
    // (including the final empty batch).
    while !constraint_ids.is_empty() {
        let num_to_remove = NUM_BODIES.min(constraint_ids.len());
        for index in (constraint_ids.len() - num_to_remove..constraint_ids.len()).rev() {
            let id = constraint_ids.swap_remove(index);
            assert!(world.destroy_constraint(id), "destroy must succeed");
        }
        validate_body_to_constraints(&world);
    }
    assert_eq!(world.constraint_count(), 0);
    for body_id in &body_ids {
        assert_eq!(
            world.constraints_of_body(*body_id).count(),
            0,
            "no constraints may remain"
        );
    }
}
