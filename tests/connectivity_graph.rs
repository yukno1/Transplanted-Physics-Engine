//! Port of `NpConnectivityGraphTest`
//! (`original/Physics/Test/UnitTest/Physics/Physics/NpConnectivityGraphTest.cpp`).
//!
//! Each C++ sub-test (listed at `NpConnectivityGraphTest.cpp:572-591`) has one
//! Rust test below. `check_sets` replicates `checkDisjointResultSets`: it
//! compares the set count and then resolves every expected set through
//! `find_set_containing_node(expected[0])`, so set order does not matter.

use proton::collide::{
    ConnectivityGraph, ConnectivityGraphMask, DisjointInput, DisjointResult, Edge, NodeId,
};

fn node(id: u16) -> NodeId {
    NodeId::new(id)
}

fn edge(a: u16, b: u16) -> Edge {
    Edge::new(node(a), node(b))
}

/// `createTestConnectivity`: the 10-node, 10-edge graph drawn in the C++ test.
fn create_test_connectivity() -> ConnectivityGraph {
    let edges = [
        edge(1, 3),
        edge(9, 5),
        edge(5, 0),
        edge(9, 6),
        edge(5, 6),
        edge(0, 6),
        edge(4, 0),
        edge(4, 8),
        edge(8, 0),
        edge(8, 2),
    ];
    let mut graph = ConnectivityGraph::new();
    graph.initialize(10, &edges).unwrap();
    graph
}

/// `createLargeTestConnectivity`: 1000 nodes, node 0 connected to every node.
fn create_large_test_connectivity() -> ConnectivityGraph {
    const N: u16 = 1000;
    let edges: Vec<Edge> = (0..N).map(|i| edge(0, i)).collect();
    let mut graph = ConnectivityGraph::new();
    graph.initialize(N as usize, &edges).unwrap();
    graph
}

/// `createVeryLargeTestConnectivity`: 4000 nodes and 120000 edges.
fn create_very_large_test_connectivity() -> ConnectivityGraph {
    const N: u32 = 4000;
    const E: u32 = 120_000;
    const EDGES_PER_NODE: u32 = E / N;
    let edges: Vec<Edge> = (0..E)
        .map(|i| edge((i / EDGES_PER_NODE) as u16, (i % N) as u16))
        .collect();
    let mut graph = ConnectivityGraph::new();
    graph.initialize(N as usize, &edges).unwrap();
    graph
}

/// `checkDisjointResultSets`: every expected set must exist with exactly the
/// listed nodes, in ascending order.
fn check_sets(result: &DisjointResult, expected: &[&[u16]]) {
    assert_eq!(result.sets.len(), expected.len(), "set count");
    for expected_nodes in expected {
        let first = node(expected_nodes[0]);
        let set_index = result
            .find_set_containing_node(first)
            .unwrap_or_else(|| panic!("no set contains node {}", expected_nodes[0]));
        let actual: Vec<u16> = result.sets[set_index]
            .enabled_nodes
            .iter()
            .map(|n| n.raw())
            .collect();
        assert_eq!(
            actual.as_slice(),
            *expected_nodes,
            "contents of set containing node {}",
            expected_nodes[0]
        );
    }
}

/// `recursivelyCreateMasksDisableEdgesFindDisjointSets`.
fn recursively_check_sets(graph: &ConnectivityGraph, result: &DisjointResult) {
    for (set_index, set) in result.sets.iter().enumerate() {
        for &node_id in &set.enabled_nodes {
            assert_eq!(
                result.find_set_containing_node(node_id),
                Some(set_index),
                "set lookup for node {}",
                node_id.raw()
            );
        }
    }

    for set in &result.sets {
        let nodes = set.enabled_nodes.clone();
        let edges = set.enabled_edges.clone();
        let mut mask = set.make_mask();
        assert_eq!(mask.enabled_node_count(), nodes.len());

        let mask_result = graph.find_disjoint_sets(&DisjointInput::with_mask(&mask));
        assert_eq!(mask_result.sets.len(), 1);
        assert_eq!(mask_result.sets[0].enabled_nodes, nodes);
        assert_eq!(mask_result.sets[0].enabled_edges, edges);

        if !edges.is_empty() {
            mask.disable_edge(edges[0]);
            let split = graph.find_disjoint_sets(&DisjointInput::with_mask(&mask));
            recursively_check_sets(graph, &split);
        }
    }
}

/// `testEmpty`.
#[test]
fn np_connectivity_graph_empty() {
    let graph = ConnectivityGraph::new();
    assert_eq!(graph.node_count(), 0);
    assert_eq!(graph.edge_count(), 0);
    assert!(graph.edges().is_empty());
    assert!(!graph.has_edge_manifolds());
    assert!(graph.edge_manifolds().is_empty());

    let mask = ConnectivityGraphMask::new(&graph);
    let result = graph.find_disjoint_sets(&DisjointInput::with_mask(&mask));
    check_sets(&result, &[]);
    assert_eq!(result.anchored_set_index, None);
}

/// `testEmptyNoMask`.
#[test]
fn np_connectivity_graph_empty_no_mask() {
    let graph = ConnectivityGraph::new();
    let result = graph.find_disjoint_sets_all();
    check_sets(&result, &[]);
    assert_eq!(result.anchored_set_index, None);
}

/// `testNoEdgeInitialization`.
#[test]
fn np_connectivity_graph_no_edge_initialization() {
    const NODE_COUNT: usize = 50;
    let mut graph = ConnectivityGraph::new();
    graph.initialize(NODE_COUNT, &[]).unwrap();

    assert_eq!(graph.edge_count(), 0);
    assert!(graph.edges().is_empty());
    assert!(graph.edge_manifolds().is_empty());
    assert_eq!(graph.node_count(), NODE_COUNT);

    for i in 0..NODE_COUNT {
        assert!(graph.node_edges(node(i as u16)).is_empty());
    }
    assert!(graph.boundary_edges(&[node(0), node(1)]).is_empty());

    let edge_ids = graph.initialize_with_edge_ids(NODE_COUNT, &[]).unwrap();
    assert!(edge_ids.is_empty());
}

/// `testEdgeSorting`: edges sort by node A, then node B.
#[test]
fn np_connectivity_graph_edge_sorting() {
    let mut edges = [
        edge(1, 3),
        edge(9, 5),
        edge(5, 0),
        edge(9, 6),
        edge(5, 6),
        edge(0, 6),
        edge(4, 0),
        edge(8, 0),
        edge(8, 2),
    ];
    edges.sort();

    let expected = [
        edge(0, 4),
        edge(0, 5),
        edge(0, 6),
        edge(0, 8),
        edge(1, 3),
        edge(2, 8),
        edge(5, 6),
        edge(5, 9),
        edge(6, 9),
    ];
    assert_eq!(edges, expected);
}

/// `testFindNodeEdges`.
#[test]
fn np_connectivity_graph_find_node_edges() {
    let graph = create_test_connectivity();

    let expected = [
        edge(0, 5),
        edge(0, 6),
        edge(0, 4),
        edge(0, 8),
        edge(3, 1),
        edge(9, 5),
        edge(9, 6),
    ];

    let mut actual = Vec::new();
    for node_id in [node(0), node(3), node(7), node(9)] {
        for edge_id in graph.node_edges(node_id) {
            actual.push(*graph.edge(edge_id).unwrap());
        }
    }
    let mut expected = expected;
    expected.sort();
    actual.sort();
    assert_eq!(actual, expected);

    assert!(graph.node_edges(node(7)).is_empty());
    // Boundary edges of a two-node set: (1,3) and every edge crossing out of
    // node 0 is not part of the boundary when both endpoints are inside.
    let boundary = graph.boundary_edges(&[node(0)]);
    let boundary_edges: Vec<Edge> = boundary
        .iter()
        .map(|&id| *graph.edge(id).unwrap())
        .collect();
    assert_eq!(
        boundary_edges,
        vec![edge(0, 4), edge(0, 5), edge(0, 6), edge(0, 8)]
    );
}

/// `testFindDisjointSetsNoMask`.
#[test]
fn np_connectivity_graph_disjoint_sets_no_mask() {
    let graph = create_test_connectivity();
    let result = graph.find_disjoint_sets_all();

    check_sets(&result, &[&[1, 3], &[0, 2, 4, 5, 6, 8, 9], &[7]]);
    // The biggest set is always at index 0.
    assert_eq!(result.sets[0].enabled_nodes.len(), 7);
    for (set_index, set) in result.sets.iter().enumerate() {
        for &node_id in &set.enabled_nodes {
            assert_eq!(result.find_set_containing_node(node_id), Some(set_index));
        }
    }
}

/// `testDisableEdge`.
#[test]
fn np_connectivity_graph_disable_edge() {
    let graph = create_test_connectivity();
    let mut mask = ConnectivityGraphMask::new(&graph);

    let edge_1_3 = graph.find_edge(node(1), node(3)).unwrap();
    mask.disable_edge(edge_1_3);
    mask.disable_edge(edge_1_3); // disabling twice does nothing

    let result = graph.find_disjoint_sets(&DisjointInput::with_mask(&mask));
    check_sets(&result, &[&[1], &[3], &[0, 2, 4, 5, 6, 8, 9], &[7]]);

    graph.for_each_node_edge(node(0), |edge_id| mask.disable_edge(edge_id));
    let result = graph.find_disjoint_sets(&DisjointInput::with_mask(&mask));
    check_sets(&result, &[&[1], &[3], &[0], &[5, 6, 9], &[2, 4, 8], &[7]]);
}

/// `testDisableAllEdges`.
#[test]
fn np_connectivity_graph_disable_all_edges() {
    let graph = create_test_connectivity();
    let mut mask = ConnectivityGraphMask::new(&graph);
    mask.disable_all_edges();

    let result = graph.find_disjoint_sets(&DisjointInput::with_mask(&mask));
    check_sets(
        &result,
        &[&[0], &[1], &[2], &[3], &[4], &[5], &[6], &[7], &[8], &[9]],
    );
    assert!(result.sets.iter().all(|set| set.enabled_edges.is_empty()));
}

/// `testAnchoredNodes`.
#[test]
fn np_connectivity_graph_anchored_nodes() {
    let graph = create_test_connectivity();
    let mut mask = ConnectivityGraphMask::new(&graph);
    mask.anchor_nodes(&[node(1), node(2), node(7)]);

    assert!(mask.is_node_anchored(node(1)));
    assert!(mask.is_node_anchored(node(2)));
    assert!(mask.is_node_anchored(node(7)));

    let result = graph.find_disjoint_sets(&DisjointInput::with_mask(&mask));
    check_sets(&result, &[&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]]);
    let anchored_set = result.anchored_set_index.expect("anchored set");
    assert_eq!(result.sets[anchored_set].anchored_nodes.bit_count(), 3);

    mask.unanchor_node(node(2));
    assert!(mask.is_node_anchored(node(1)));
    assert!(!mask.is_node_anchored(node(2)));
    assert!(mask.is_node_anchored(node(7)));

    let result = graph.find_disjoint_sets(&DisjointInput::with_mask(&mask));
    check_sets(&result, &[&[1, 3, 7], &[0, 2, 4, 5, 6, 8, 9]]);
    let anchored_set = result.anchored_set_index.expect("anchored set");
    assert_eq!(result.sets[anchored_set].anchored_nodes.bit_count(), 2);

    let edge_1_3 = graph.find_edge(node(1), node(3)).unwrap();
    mask.disable_edge(edge_1_3);
    let result = graph.find_disjoint_sets(&DisjointInput::with_mask(&mask));
    check_sets(&result, &[&[1, 7], &[3], &[0, 2, 4, 5, 6, 8, 9]]);

    mask.unanchor_node(node(1));
    assert!(!mask.is_node_anchored(node(1)));
    assert!(!mask.is_node_anchored(node(2)));
    assert!(mask.is_node_anchored(node(7)));

    let result = graph.find_disjoint_sets(&DisjointInput::with_mask(&mask));
    check_sets(&result, &[&[1], &[3], &[7], &[0, 2, 4, 5, 6, 8, 9]]);
}

/// `testAppendAnchoredNodes`.
#[test]
fn np_connectivity_graph_append_anchored_nodes() {
    let graph = create_large_test_connectivity();

    let mut mask = ConnectivityGraphMask::new(&graph);
    for i in 0..graph.node_count() {
        mask.anchor_nodes(&[node(i as u16)]);
    }
    assert_eq!(mask.anchored_nodes().bit_count(), graph.node_count());

    let mut mask = ConnectivityGraphMask::new(&graph);
    for i in (0..graph.node_count()).rev() {
        mask.anchor_nodes(&[node(i as u16)]);
    }
    assert_eq!(mask.anchored_nodes().bit_count(), graph.node_count());
}

/// `testSetEmptyAnchoredNodes`.
#[test]
fn np_connectivity_graph_set_empty_anchored_nodes() {
    let graph = create_test_connectivity();
    let mut mask = ConnectivityGraphMask::new(&graph);
    mask.anchor_nodes(&[]);
    assert!(!mask.anchored_nodes().any_is_set());
}

/// `testCreateConnectivity`.
#[test]
fn np_connectivity_graph_create_from_sets() {
    let graph = create_test_connectivity();
    let mask = ConnectivityGraphMask::new(&graph);
    let result = graph.find_disjoint_sets(&DisjointInput::with_mask(&mask));
    recursively_check_sets(&graph, &result);
}

/// `testCreateConnectivityNoMask`.
#[test]
fn np_connectivity_graph_create_from_sets_no_mask() {
    let graph = create_test_connectivity();
    let result = graph.find_disjoint_sets_all();
    recursively_check_sets(&graph, &result);
}

/// `testCreateConnectivityExternalEdges`.
#[test]
fn np_connectivity_graph_create_from_sets_with_anchors() {
    let graph = create_test_connectivity();
    let mut mask = ConnectivityGraphMask::new(&graph);
    mask.anchor_nodes(&[node(1), node(2), node(7)]);
    let result = graph.find_disjoint_sets(&DisjointInput::with_mask(&mask));
    recursively_check_sets(&graph, &result);
}

/// `testVeryLargeConnectivity`.
#[test]
fn np_connectivity_graph_very_large() {
    let graph = create_very_large_test_connectivity();
    assert_eq!(graph.node_count(), 4000);
    assert_eq!(graph.edge_count(), 120_000);

    let mask = ConnectivityGraphMask::new(&graph);
    let result = graph.find_disjoint_sets(&DisjointInput::with_mask(&mask));
    assert!(!result.sets.is_empty());
    let total_nodes: usize = result.sets.iter().map(|set| set.enabled_nodes.len()).sum();
    assert_eq!(total_nodes, 4000);
    assert_eq!(result.find_set_containing_node(node(0)), Some(0));
    assert_eq!(result.anchored_set_index, None);
}

/// Invalid input is rejected before the graph is mutated.
#[test]
fn np_connectivity_graph_invalid_node_returns_error() {
    let mut graph = ConnectivityGraph::new();
    graph.initialize(2, &[edge(0, 1)]).unwrap();
    let before = graph.clone();

    assert!(graph.initialize(2, &[edge(0, 2)]).is_err());
    assert_eq!(graph, before);
    assert!(graph.initialize(0x1_0000, &[]).is_err());
}

/// Duplicate edges and self-loops are tolerated, like the C++ graph.
#[test]
fn np_connectivity_graph_duplicate_edges_and_self_loops() {
    let edges = [edge(0, 0), edge(0, 1), edge(0, 1), edge(1, 1)];
    let mut graph = ConnectivityGraph::new();
    graph.initialize(2, &edges).unwrap();

    assert_eq!(graph.edge_count(), 4);
    let first = graph.find_edge(node(0), node(1)).unwrap();
    assert_eq!(graph.edge(first), Some(&edge(0, 1)));

    let result = graph.find_disjoint_sets_all();
    assert_eq!(result.sets.len(), 1);
    assert_eq!(result.sets[0].enabled_nodes, vec![node(0), node(1)]);

    let mut mask = ConnectivityGraphMask::new(&graph);
    mask.disable_edge(first);
    // The duplicate edge still connects the two nodes.
    let result = graph.find_disjoint_sets(&DisjointInput::with_mask(&mask));
    assert_eq!(result.sets.len(), 1);
}
