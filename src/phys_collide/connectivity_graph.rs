//! Connectivity graph and connectivity mask
//! (`hknpConnectivityGraph` / `hknpConnectivityGraphMask`).
//!
//! Port of
//! `original/Physics/Source/Physics/Physics/Base/ConnectivityGraph/`
//! `hknpConnectivityGraph.{h,inl,cpp}` and `hknpConnectivityGraphMask.{h,cpp}`.
//!
//! The graph is an undirected graph over contiguous node ids `0..node_count`.
//! It is immutable after [`ConnectivityGraph::initialize`]; a
//! [`ConnectivityGraphMask`] is a view that can disable edges and anchor nodes
//! without touching the graph. [`ConnectivityGraph::find_disjoint_sets`] runs a
//! union-find over the enabled edges and returns the connected groups, with the
//! largest group first.
//!
//! # Faithfulness notes
//!
//! * Edges are canonicalised to `node_a <= node_b` and sorted by that pair.
//!   `edge_ids_b` holds edge ids sorted by `(node_b, node_a)`, and
//!   `node_to_edge_indexes` stores two compressed indexes per node using the
//!   C++ `first_index + 1` encoding (`0` means "no edge").
//! * The union-find runs over `node_count + 1` indices; the extra index is the
//!   internal anchor node that links every anchored node. It is not a
//!   [`NodeId`] and is appended last inside its group.
//! * Disabled-edge-only masks take the C++ shortcut that skips union-find and
//!   emits one singleton set per enabled node.
//! * Duplicate edges and self-loops are tolerated. The C++ per-set edge
//!   assignment leaves a size-1 set's self-loop unconsumed and therefore does
//!   not advance the block cursor; that quirk is reproduced rather than fixed.
//!
//! # Not ported
//!
//! `PackedManifold::pack`/`unpack` and the `m_manifolds` payload (the #9 unit
//! test only asserts that manifolds are absent), the caller-managed
//! `Buffer`/`LocalBuffer` plumbing (results are owned), `hknpConnectivityGraphBuilder`,
//! and the `hknpShapeConnectivityGraph` shape-property wrapper. Queries return
//! `Option` instead of the C++ invalid sentinel, and [`ConnectivityGraph::initialize`]
//! validates input and returns a [`ConnectivityGraphError`] instead of asserting.

use crate::base_container::{BitSet, CompressedIntArray, IntSize, UnionFind};
pub use crate::phys_types::{ConnectivityEdgeId as EdgeId, ConnectivityNodeId as NodeId};

/// Error returned by [`ConnectivityGraph::initialize`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConnectivityGraphError {
    /// An edge references a node id at or above `node_count`.
    NodeOutOfRange { node: u16, node_count: usize },
    /// `node_count` exceeds the `NodeId` range (`0xFFFF`).
    NodeCountTooLarge { node_count: usize },
    /// More edges than the `EdgeId` range can address.
    TooManyEdges { edge_count: usize },
}

impl core::fmt::Display for ConnectivityGraphError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NodeOutOfRange { node, node_count } => write!(
                f,
                "connectivity edge references node {node}, but node_count is {node_count}"
            ),
            Self::NodeCountTooLarge { node_count } => write!(
                f,
                "connectivity node_count {node_count} exceeds the u16 handle range"
            ),
            Self::TooManyEdges { edge_count } => write!(
                f,
                "connectivity edge_count {edge_count} exceeds the u32 handle range"
            ),
        }
    }
}

impl std::error::Error for ConnectivityGraphError {}

/// An undirected edge between two nodes, stored with `node_a <= node_b`.
///
/// The field order of the derived ordering matches the C++ little-endian
/// packed-`hkUint32` comparison: `node_a` first, then `node_b`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Edge {
    node_a: NodeId,
    node_b: NodeId,
}

impl Edge {
    /// Create an edge, swapping the endpoints so `node_a <= node_b`.
    #[inline]
    pub const fn new(node_a: NodeId, node_b: NodeId) -> Self {
        if node_a.raw() <= node_b.raw() {
            Self { node_a, node_b }
        } else {
            Self {
                node_a: node_b,
                node_b: node_a,
            }
        }
    }

    /// The lower endpoint.
    #[inline]
    pub const fn node_a(self) -> NodeId {
        self.node_a
    }

    /// The higher endpoint.
    #[inline]
    pub const fn node_b(self) -> NodeId {
        self.node_b
    }

    /// Return the endpoint opposite `from`, or `None` when `from` is not on the
    /// edge (`getOppositeNode` returns the invalid sentinel in that case).
    #[inline]
    pub const fn opposite(self, from: NodeId) -> Option<NodeId> {
        if self.node_a.raw() == from.raw() {
            Some(self.node_b)
        } else if self.node_b.raw() == from.raw() {
            Some(self.node_a)
        } else {
            None
        }
    }
}

/// Opaque placeholder for `hknpConnectivityGraph::PackedManifold`.
///
/// The packed-manifold payload is not ported, so this type carries no data. The
/// graph never produces one; it exists so the empty-manifold accessors match
/// the SDK surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PackedManifold {
    _private: (),
}

/// An immutable undirected connectivity graph (`hknpConnectivityGraph`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ConnectivityGraph {
    node_count: usize,
    /// Flat edge list sorted by `(node_a, node_b)`.
    edges_a: Vec<Edge>,
    /// Edge ids sorted by `(node_b, node_a)`.
    edge_ids_b: CompressedIntArray,
    /// Two entries per node: first index in `edges_a` and in `edge_ids_b`,
    /// stored as `index + 1` with `0` meaning absent.
    node_to_edge_indexes: CompressedIntArray,
    /// Surface-intersection payload is not ported; always empty.
    manifolds: Vec<PackedManifold>,
}

impl ConnectivityGraph {
    /// Empty graph (`hknpConnectivityGraph()`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Reset the graph, keeping no payload (`clear`).
    pub fn clear(&mut self) {
        self.node_count = 0;
        self.edges_a.clear();
        self.edge_ids_b.clear();
        self.node_to_edge_indexes.clear();
        self.manifolds.clear();
    }

    /// Build the graph from `node_count` nodes and `edges`
    /// (`initialize`).
    ///
    /// Validation happens before any mutation: an error leaves the previous
    /// contents untouched.
    pub fn initialize(
        &mut self,
        node_count: usize,
        edges: &[Edge],
    ) -> Result<(), ConnectivityGraphError> {
        self.build(node_count, edges, false).map(|_| ())
    }

    /// Build the graph and return the sorted edge id of each input edge
    /// (`initialize` with `edgeIdsOut`).
    ///
    /// `result[i]` is the index of `edges[i]` in the sorted edge list.
    pub fn initialize_with_edge_ids(
        &mut self,
        node_count: usize,
        edges: &[Edge],
    ) -> Result<Vec<EdgeId>, ConnectivityGraphError> {
        self.build(node_count, edges, true)
            .map(|ids| ids.unwrap_or_default())
    }

    fn build(
        &mut self,
        node_count: usize,
        edges: &[Edge],
        want_edge_ids: bool,
    ) -> Result<Option<Vec<EdgeId>>, ConnectivityGraphError> {
        validate(node_count, edges)?;

        let edge_count = edges.len();
        let sorted_ids = if want_edge_ids {
            let mut order: Vec<usize> = (0..edge_count).collect();
            order.sort_by_key(|&input_index| edges[input_index]);
            let mut ids = vec![EdgeId::new(0); edge_count];
            for (rank, &input_index) in order.iter().enumerate() {
                ids[input_index] = EdgeId::new(rank as u32);
            }
            Some(ids)
        } else {
            None
        };

        self.clear();
        self.node_count = node_count;
        self.edges_a = edges.to_vec();
        self.edges_a.sort();

        // Edge ids sorted by node B, then node A.
        let mut ids_b: Vec<u32> = (0..edge_count as u32).collect();
        ids_b.sort_by_key(|&edge_id| {
            let edge = self.edges_a[edge_id as usize];
            (edge.node_b.raw(), edge.node_a.raw())
        });
        self.edge_ids_b
            .set_bits_and_size(IntSize::from_value(edge_count as u32), edge_count);
        for (index, &edge_id) in ids_b.iter().enumerate() {
            self.edge_ids_b.set(index, edge_id);
        }

        self.build_node_to_edge_indexes(edge_count);
        Ok(sorted_ids)
    }

    /// Rebuild the two compressed start indexes per node, mirroring the C++
    /// `while` loop in `initialize`. Values are stored as `first + 1`; `0`
    /// means the node has no incident edge.
    fn build_node_to_edge_indexes(&mut self, edge_count: usize) {
        self.node_to_edge_indexes.set_bits_and_size(
            IntSize::from_value(edge_count as u32 + 1),
            self.node_count * 2,
        );

        let mut index_a = 0usize;
        let mut index_b = 0usize;
        let mut node = 0usize;
        let mut first_a = 0u32;
        let mut first_b = 0u32;

        while node < self.node_count {
            let a_matches =
                index_a < edge_count && self.edges_a[index_a].node_a.raw() as usize == node;
            if !a_matches {
                let b_matches = index_b < edge_count
                    && self.edges_a[self.edge_ids_b.get(index_b) as usize]
                        .node_b
                        .raw() as usize
                        == node;
                if !b_matches {
                    self.node_to_edge_indexes.set(node * 2, first_a);
                    self.node_to_edge_indexes.set(node * 2 + 1, first_b);
                    node += 1;
                    first_a = 0;
                    first_b = 0;
                } else {
                    if first_b == 0 {
                        first_b = (index_b + 1) as u32;
                    }
                    index_b += 1;
                }
            } else {
                if first_a == 0 {
                    first_a = (index_a + 1) as u32;
                }
                index_a += 1;
            }
        }
    }

    /// Total number of nodes (`getNodeCount`).
    #[inline]
    pub fn node_count(&self) -> usize {
        self.node_count
    }

    /// Total number of edges (`getEdgeCount`).
    #[inline]
    pub fn edge_count(&self) -> usize {
        self.edges_a.len()
    }

    /// Get an edge by id (`getEdge`); `None` for an invalid or out-of-range id.
    #[inline]
    pub fn edge(&self, edge_id: EdgeId) -> Option<&Edge> {
        self.edges_a.get(edge_id.raw() as usize)
    }

    /// All edges, sorted by `(node_a, node_b)` (`getEdges`).
    #[inline]
    pub fn edges(&self) -> &[Edge] {
        &self.edges_a
    }

    /// Find the first edge connecting `node_a` and `node_b` (`findEdge`);
    /// `None` when absent.
    pub fn find_edge(&self, node_a: NodeId, node_b: NodeId) -> Option<EdgeId> {
        let probe = Edge::new(node_a, node_b);
        let index = self.edges_a.partition_point(|edge| *edge < probe);
        (self.edges_a.get(index) == Some(&probe)).then_some(EdgeId::new(index as u32))
    }

    /// Call `func` for each edge incident to `node`, in edge-id order of the
    /// two adjacency lists (`forEachNodeEdge`).
    ///
    /// A self-loop is visited once from each list, matching the C++ traversal.
    /// Out-of-range nodes have no edges.
    pub fn for_each_node_edge(&self, node: NodeId, mut func: impl FnMut(EdgeId)) {
        let node_index = node.raw() as usize;
        if node_index >= self.node_count {
            return;
        }

        let stored_a = self.node_to_edge_indexes.get(node_index * 2);
        if stored_a != 0 {
            let start = stored_a as usize - 1;
            for (edge_index, edge) in self.edges_a.iter().enumerate().skip(start) {
                if edge.node_a != node {
                    break;
                }
                func(EdgeId::new(edge_index as u32));
            }
        }

        let stored_b = self.node_to_edge_indexes.get(node_index * 2 + 1);
        if stored_b != 0 {
            let start = stored_b as usize - 1;
            for index in start..self.edges_a.len() {
                let edge_id = self.edge_ids_b.get(index);
                if self.edges_a[edge_id as usize].node_b != node {
                    break;
                }
                func(EdgeId::new(edge_id));
            }
        }
    }

    /// Collect the edge ids incident to `node` (`findNodeEdges`).
    pub fn node_edges(&self, node: NodeId) -> Vec<EdgeId> {
        let mut ids = Vec::new();
        self.for_each_node_edge(node, |edge_id| ids.push(edge_id));
        ids
    }

    /// Edges with exactly one endpoint in `nodes` (`findBoundaryEdges`).
    ///
    /// # Panics
    ///
    /// Panics when a node id is at or above [`Self::node_count`].
    pub fn boundary_edges(&self, nodes: &[NodeId]) -> Vec<EdgeId> {
        let mut node_set = BitSet::new(0, self.node_count, false);
        for &node in nodes {
            let index = node.raw() as usize;
            assert!(
                index < self.node_count,
                "boundary node {index} out of range (node_count {})",
                self.node_count
            );
            node_set.set(index);
        }

        let mut node_edges = Vec::new();
        for &node in nodes {
            self.for_each_node_edge(node, |edge_id| node_edges.push(edge_id));
        }

        let mut boundary = Vec::new();
        for edge_id in node_edges {
            let edge = self.edges_a[edge_id.raw() as usize];
            let in_a = node_set.get(edge.node_a.raw() as usize);
            let in_b = node_set.get(edge.node_b.raw() as usize);
            if in_a != in_b {
                boundary.push(edge_id);
            }
        }
        boundary
    }

    /// The edge's other node, opposite `from` (`getOppositeNode`);
    /// `None` when `from` is not on the edge or the id is invalid.
    pub fn opposite_node(&self, from: NodeId, edge_id: EdgeId) -> Option<NodeId> {
        self.edge(edge_id).and_then(|edge| edge.opposite(from))
    }

    /// True when the graph carries edge manifolds (`hasEdgeManifolds`).
    ///
    /// The manifold payload is not ported, so this is always `false`.
    #[inline]
    pub fn has_edge_manifolds(&self) -> bool {
        !self.manifolds.is_empty()
    }

    /// All edge manifolds (`getEdgeManifolds`); always empty in this subset.
    #[inline]
    pub fn edge_manifolds(&self) -> &[PackedManifold] {
        &self.manifolds
    }

    /// One edge manifold (`getEdgeManifold`); always `None` in this subset.
    #[inline]
    pub fn edge_manifold(&self, edge_id: EdgeId) -> Option<&PackedManifold> {
        self.manifolds.get(edge_id.raw() as usize)
    }

    /// Approximate memory footprint (`getMemoryFootprint`).
    pub fn memory_footprint(&self) -> usize {
        core::mem::size_of::<Self>()
            + self.edges_a.capacity() * core::mem::size_of::<Edge>()
            + self.edge_ids_b.storage_len() * core::mem::size_of::<u32>()
            + self.node_to_edge_indexes.storage_len() * core::mem::size_of::<u32>()
            + self.manifolds.capacity() * core::mem::size_of::<PackedManifold>()
    }

    /// Run the connectivity analysis and return the disjoint sets
    /// (`findDisjointSets`).
    pub fn find_disjoint_sets(&self, input: &DisjointInput<'_>) -> DisjointResult {
        let mut result = DisjointResult::default();
        let node_count = self.node_count;
        let anchor = node_count;
        let mut set_of_node = vec![-1i32; node_count];

        // Fast path: every edge is disabled and no node is anchored, so every
        // enabled node is its own set.
        if let Some(mask) = input.mask {
            if !mask.enabled_edges.any_is_set() && !mask.anchored_nodes.any_is_set() {
                let mut index = 0i32;
                mask.enabled_nodes.for_each_set_bit(|node| {
                    let mut set = DisjointSet::default();
                    set.enabled_nodes.push(NodeId::new(node as u16));
                    result.sets.push(set);
                    set_of_node[node] = index;
                    index += 1;
                });
                result.set_of_node = set_of_node;
                return result;
            }
        }

        let mut union_find = UnionFind::new(node_count + 1);
        if let Some(mask) = input.mask {
            mask.enabled_edges.for_each_set_bit(|edge_index| {
                let edge = self.edges_a[edge_index];
                union_find.add_edge(edge.node_a.raw() as usize, edge.node_b.raw() as usize);
            });
            mask.anchored_nodes.for_each_set_bit(|node| {
                union_find.add_edge(anchor, node);
            });
        } else {
            for edge in &self.edges_a {
                union_find.add_edge(edge.node_a.raw() as usize, edge.node_b.raw() as usize);
            }
        }

        let mut group_sizes = union_find.assign_groups();
        union_find.move_biggest_group_to_index_zero(&mut group_sizes);
        let ordered_nodes = union_find.sort_by_group_id(&group_sizes);
        let group_of_node = union_find.parents().to_vec();

        // Turn each group into a set, removing the internal anchor node (the
        // largest id, hence the last entry of its group) and skipping nodes
        // that the mask does not enable.
        let mut group_to_set = vec![-1i32; group_sizes.len()];
        let mut read = 0usize;
        for group in 0..group_sizes.len() {
            let next_read = read + group_sizes[group];
            let mut count = group_sizes[group];
            if ordered_nodes[next_read - 1] == anchor {
                count -= 1;
            }

            if count <= 1 {
                let node = ordered_nodes[read];
                let skip = count == 0
                    || input
                        .mask
                        .is_some_and(|mask| !mask.is_node_enabled(NodeId::new(node as u16)));
                if skip {
                    group_to_set[group] = -1;
                    read = next_read;
                    continue;
                }
            }

            group_to_set[group] = result.sets.len() as i32;
            let set = DisjointSet {
                enabled_nodes: ordered_nodes[read..read + count]
                    .iter()
                    .map(|&node| NodeId::new(node as u16))
                    .collect(),
                ..DisjointSet::default()
            };
            result.sets.push(set);
            read = next_read;
        }

        if let Some(mask) = input.mask {
            mask.enabled_nodes.for_each_set_bit(|node| {
                let group = group_of_node[node] as usize;
                let set_index = group_to_set[group];
                debug_assert!(set_index >= 0, "enabled node must belong to a set");
                set_of_node[node] = set_index;
            });
            let anchored_group = group_of_node[anchor] as usize;
            let anchored_set = group_to_set[anchored_group];
            result.anchored_set_index = (anchored_set >= 0).then_some(anchored_set as usize);
            if let Some(set_index) = result.anchored_set_index {
                result.sets[set_index].anchored_nodes = mask.anchored_nodes.clone();
            }
        } else {
            for (node, &group) in group_of_node.iter().take(node_count).enumerate() {
                set_of_node[node] = group_to_set[group as usize];
            }
        }

        if input.calculate_enabled_edges {
            let mut edge_ids: Vec<u32> = if let Some(mask) = input.mask {
                let mut ids = Vec::new();
                mask.enabled_edges.for_each_set_bit(|edge_index| {
                    ids.push(edge_index as u32);
                });
                ids
            } else {
                (0..self.edges_a.len() as u32).collect()
            };
            edge_ids.sort_by_key(|&edge_id| {
                let node_a = self.edges_a[edge_id as usize].node_a.raw() as usize;
                (set_of_node[node_a], edge_id)
            });

            let mut start = 0usize;
            for (set_index, set) in result.sets.iter_mut().enumerate() {
                if set.enabled_nodes.len() > 1 {
                    let mut end = start;
                    while end < edge_ids.len() {
                        let node_a = self.edges_a[edge_ids[end] as usize].node_a.raw() as usize;
                        if set_of_node[node_a] != set_index as i32 {
                            break;
                        }
                        end += 1;
                    }
                    if end > start {
                        set.enabled_edges = edge_ids[start..end]
                            .iter()
                            .map(|&edge_id| EdgeId::new(edge_id))
                            .collect();
                        start = end;
                    }
                }
            }
        }

        result.set_of_node = set_of_node;
        result
    }

    /// [`Self::find_disjoint_sets`] without a mask.
    pub fn find_disjoint_sets_all(&self) -> DisjointResult {
        self.find_disjoint_sets(&DisjointInput::new())
    }
}

fn validate(node_count: usize, edges: &[Edge]) -> Result<(), ConnectivityGraphError> {
    if node_count > 0xFFFF {
        return Err(ConnectivityGraphError::NodeCountTooLarge { node_count });
    }
    if edges.len() > u32::MAX as usize - 1 {
        return Err(ConnectivityGraphError::TooManyEdges {
            edge_count: edges.len(),
        });
    }
    for edge in edges {
        let node_a = edge.node_a.raw() as usize;
        if node_a >= node_count {
            return Err(ConnectivityGraphError::NodeOutOfRange {
                node: edge.node_a.raw(),
                node_count,
            });
        }
        let node_b = edge.node_b.raw() as usize;
        if node_b >= node_count {
            return Err(ConnectivityGraphError::NodeOutOfRange {
                node: edge.node_b.raw(),
                node_count,
            });
        }
    }
    Ok(())
}

/// A view on a [`ConnectivityGraph`] that can disable edges and anchor nodes
/// (`hknpConnectivityGraphMask`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ConnectivityGraphMask {
    enabled_nodes: BitSet,
    enabled_node_count: usize,
    enabled_edges: BitSet,
    anchored_nodes: BitSet,
}

impl ConnectivityGraphMask {
    /// Mask with every node and edge enabled (`hknpConnectivityGraphMask(connectivity)`).
    pub fn new(graph: &ConnectivityGraph) -> Self {
        Self {
            enabled_nodes: BitSet::new(0, graph.node_count(), true),
            enabled_node_count: graph.node_count(),
            enabled_edges: BitSet::new(0, graph.edge_count(), true),
            anchored_nodes: BitSet::new(0, 0, false),
        }
    }

    /// True when the edge is enabled (`isEdgeEnabled`); out-of-range ids are
    /// disabled.
    pub fn is_edge_enabled(&self, edge_id: EdgeId) -> bool {
        let index = edge_id.raw() as usize;
        self.enabled_edges.is_bit_in_range(index) && self.enabled_edges.get(index)
    }

    /// Disable an edge (`disableEdge`); disabling twice or passing an
    /// out-of-range id does nothing.
    pub fn disable_edge(&mut self, edge_id: EdgeId) {
        let index = edge_id.raw() as usize;
        if self.enabled_edges.is_bit_in_range(index) {
            self.enabled_edges.clear(index);
        }
    }

    /// Disable every edge (`disableAllEdges`).
    pub fn disable_all_edges(&mut self) {
        self.enabled_edges.assign_all(false);
    }

    /// Bit set of enabled edges (`getEnabledEdges`).
    #[inline]
    pub fn enabled_edges(&self) -> &BitSet {
        &self.enabled_edges
    }

    /// True when the node is enabled (`isNodeEnabled`); out-of-range ids are
    /// disabled.
    pub fn is_node_enabled(&self, node: NodeId) -> bool {
        let index = node.raw() as usize;
        self.enabled_nodes.is_bit_in_range(index) && self.enabled_nodes.get(index)
    }

    /// Number of enabled nodes (`getEnabledNodeCount`).
    #[inline]
    pub fn enabled_node_count(&self) -> usize {
        self.enabled_node_count
    }

    /// Bit set of enabled nodes (`getEnabledNodes`).
    #[inline]
    pub fn enabled_nodes(&self) -> &BitSet {
        &self.enabled_nodes
    }

    /// True when the node is anchored (`isNodeAnchored`); out-of-range ids are
    /// not anchored.
    pub fn is_node_anchored(&self, node: NodeId) -> bool {
        let index = node.raw() as usize;
        self.anchored_nodes.is_bit_in_range(index) && self.anchored_nodes.get(index)
    }

    /// Anchor nodes (`anchorNodes`). Disabled nodes are ignored.
    ///
    /// The anchored bit set grows to cover the new ids, preserving existing
    /// anchors. An empty input is a no-op.
    pub fn anchor_nodes(&mut self, nodes: &[NodeId]) {
        let mut min_node = usize::MAX;
        let mut max_node = 0usize;
        for &node in nodes {
            if self.is_node_enabled(node) {
                let index = node.raw() as usize;
                min_node = min_node.min(index);
                max_node = max_node.max(index);
            }
        }
        if min_node == usize::MAX {
            return;
        }

        let needs_grow = self.anchored_nodes.size() == 0
            || min_node < self.anchored_nodes.start_bit()
            || max_node + 1 > self.anchored_nodes.end_bit();
        if needs_grow {
            let start = if self.anchored_nodes.size() == 0 {
                min_node
            } else {
                min_node.min(self.anchored_nodes.start_bit())
            };
            let end = if self.anchored_nodes.size() == 0 {
                max_node + 1
            } else {
                (max_node + 1).max(self.anchored_nodes.end_bit())
            };
            let mut grown = BitSet::new(start, end - start, false);
            grown.or_with(&self.anchored_nodes);
            self.anchored_nodes = grown;
        }

        for &node in nodes {
            if self.is_node_enabled(node) {
                self.anchored_nodes.set(node.raw() as usize);
            }
        }
    }

    /// Remove one anchor (`unanchorNode`); out-of-range ids do nothing.
    pub fn unanchor_node(&mut self, node: NodeId) {
        let index = node.raw() as usize;
        if self.anchored_nodes.is_bit_in_range(index) {
            self.anchored_nodes.clear(index);
        }
    }

    /// Remove every anchor (`unanchorAllNodes`).
    pub fn unanchor_all_nodes(&mut self) {
        self.anchored_nodes.assign_all(false);
    }

    /// Bit set of anchored nodes (`getAnchoredNodes`).
    #[inline]
    pub fn anchored_nodes(&self) -> &BitSet {
        &self.anchored_nodes
    }

    /// Approximate memory footprint (`getMemoryFootprint`).
    pub fn memory_footprint(&self) -> usize {
        core::mem::size_of::<Self>()
            + (self.enabled_nodes.words().len()
                + self.enabled_edges.words().len()
                + self.anchored_nodes.words().len())
                * core::mem::size_of::<u32>()
    }
}

/// Input to [`ConnectivityGraph::find_disjoint_sets`] (`DisjointInput`).
#[derive(Clone, Copy, Debug)]
pub struct DisjointInput<'a> {
    /// Optional mask restricting enabled edges and marking anchored nodes.
    pub mask: Option<&'a ConnectivityGraphMask>,
    /// Whether to fill [`DisjointSet::enabled_edges`].
    pub calculate_enabled_edges: bool,
}

impl<'a> Default for DisjointInput<'a> {
    fn default() -> Self {
        Self {
            mask: None,
            calculate_enabled_edges: true,
        }
    }
}

impl<'a> DisjointInput<'a> {
    /// No mask, with enabled edges calculated.
    pub fn new() -> Self {
        Self::default()
    }

    /// Use `mask`.
    pub fn with_mask(mask: &'a ConnectivityGraphMask) -> Self {
        Self {
            mask: Some(mask),
            calculate_enabled_edges: true,
        }
    }

    /// Skip [`DisjointSet::enabled_edges`] calculation.
    pub fn without_enabled_edges(mut self) -> Self {
        self.calculate_enabled_edges = false;
        self
    }
}

/// One disjoint set of nodes and edges (`DisjointResult::Set`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DisjointSet {
    /// Enabled nodes in ascending id order.
    pub enabled_nodes: Vec<NodeId>,
    /// Enabled edges of this set, sorted by edge id.
    pub enabled_edges: Vec<EdgeId>,
    /// Anchored nodes; only filled for the anchored set.
    pub anchored_nodes: BitSet,
}

impl DisjointSet {
    /// True when the set has no enabled nodes (`isEmpty`).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.enabled_nodes.is_empty()
    }

    /// Clear the set (`clear`); `is_empty` becomes true.
    pub fn clear(&mut self) {
        self.enabled_nodes.clear();
        self.enabled_edges.clear();
        self.anchored_nodes = BitSet::default();
    }

    /// Build a mask that reproduces this set (`makeMask`).
    ///
    /// The node/edge bit sets cover exactly the id range of their contents, and
    /// anchors are copied when present.
    ///
    /// # Panics
    ///
    /// Panics when the set is empty.
    pub fn make_mask(&self) -> ConnectivityGraphMask {
        assert!(
            !self.is_empty(),
            "cannot create a mask from an empty disjoint set"
        );

        let first_node = self.enabled_nodes[0].raw() as usize;
        let last_node = self.enabled_nodes[self.enabled_nodes.len() - 1].raw() as usize;
        let mut enabled_nodes = BitSet::new(first_node, last_node + 1 - first_node, false);
        for &node in &self.enabled_nodes {
            enabled_nodes.set(node.raw() as usize);
        }

        let mut enabled_edges = BitSet::default();
        if !self.enabled_edges.is_empty() {
            let first_edge = self.enabled_edges[0].raw() as usize;
            let last_edge = self.enabled_edges[self.enabled_edges.len() - 1].raw() as usize;
            enabled_edges = BitSet::new(first_edge, last_edge + 1 - first_edge, false);
            for &edge in &self.enabled_edges {
                enabled_edges.set(edge.raw() as usize);
            }
        }

        let anchored_nodes = if self.anchored_nodes.any_is_set() {
            self.anchored_nodes.clone()
        } else {
            BitSet::default()
        };

        ConnectivityGraphMask {
            enabled_nodes,
            enabled_node_count: self.enabled_nodes.len(),
            enabled_edges,
            anchored_nodes,
        }
    }
}

/// Result of [`ConnectivityGraph::find_disjoint_sets`] (`DisjointResult`).
#[derive(Clone, Debug, Default)]
pub struct DisjointResult {
    /// Disjoint sets; the largest set is always at index 0.
    pub sets: Vec<DisjointSet>,
    /// Index of the set containing every anchored node (`-1` in C++).
    pub anchored_set_index: Option<usize>,
    /// Set index for every node, or `-1` when the node was not enabled.
    set_of_node: Vec<i32>,
}

impl DisjointResult {
    /// Index of the set containing `node`, or `None` when the node had no set
    /// at the time of the query (`findSetContainingNode`).
    pub fn find_set_containing_node(&self, node: NodeId) -> Option<usize> {
        let set_index = *self.set_of_node.get(node.raw() as usize)?;
        (set_index >= 0).then_some(set_index as usize)
    }

    /// Reset to the empty state (`clear`).
    pub fn clear(&mut self) {
        self.sets.clear();
        self.anchored_set_index = None;
        self.set_of_node.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn edge(a: u16, b: u16) -> Edge {
        Edge::new(NodeId::new(a), NodeId::new(b))
    }

    #[test]
    fn edge_canonicalizes_and_orders_by_node_a_then_b() {
        assert_eq!(edge(3, 1), edge(1, 3));
        assert!(edge(0, 4) < edge(0, 5));
        assert!(edge(0, 9) < edge(1, 2));
    }

    #[test]
    fn compressed_index_widths_use_edge_count_plus_one() {
        let mut graph = ConnectivityGraph::new();
        graph.initialize(50, &[]).unwrap();
        assert_eq!(graph.node_to_edge_indexes.int_size(), IntSize::U8);
        assert_eq!(graph.edge_ids_b.int_size(), IntSize::U8);

        let edges: Vec<Edge> = (0..255).map(|_| edge(0, 1)).collect();
        let mut graph = ConnectivityGraph::new();
        graph.initialize(2, &edges).unwrap();
        assert_eq!(graph.edge_ids_b.int_size(), IntSize::U8);
        // E + 1 = 256 crosses the 8-bit boundary.
        assert_eq!(graph.node_to_edge_indexes.int_size(), IntSize::U16);
    }

    #[test]
    fn node_index_stores_first_plus_one_and_zero_for_absent() {
        let mut graph = ConnectivityGraph::new();
        graph
            .initialize(3, &[edge(0, 2), edge(0, 1), edge(1, 2)])
            .unwrap();
        // Sorted edges: (0,1), (0,2), (1,2); edge_ids_b: [0, 2, 1].
        assert_eq!(graph.node_to_edge_indexes.get(0), 1); // node 0, A-list
        assert_eq!(graph.node_to_edge_indexes.get(1), 0); // node 0, B-list absent
        assert_eq!(graph.node_to_edge_indexes.get(2), 3); // node 1, A-list
        assert_eq!(graph.node_to_edge_indexes.get(3), 1); // node 1, B-list
        assert_eq!(graph.node_to_edge_indexes.get(4), 0); // node 2, A-list absent
        assert_eq!(graph.node_to_edge_indexes.get(5), 2); // node 2, B-list
    }

    #[test]
    fn edge_ids_follow_sorted_input_positions() {
        let edges = [edge(2, 3), edge(0, 1), edge(1, 2)];
        let mut graph = ConnectivityGraph::new();
        let ids = graph.initialize_with_edge_ids(4, &edges).unwrap();
        assert_eq!(ids, vec![EdgeId::new(2), EdgeId::new(0), EdgeId::new(1)]);
        assert_eq!(graph.edges(), &[edge(0, 1), edge(1, 2), edge(2, 3)]);
    }

    #[test]
    fn initialize_rejects_bad_input_without_mutating() {
        let mut graph = ConnectivityGraph::new();
        graph.initialize(2, &[edge(0, 1)]).unwrap();
        let before = graph.clone();

        assert_eq!(
            graph.initialize(2, &[edge(0, 2)]),
            Err(ConnectivityGraphError::NodeOutOfRange {
                node: 2,
                node_count: 2
            })
        );
        assert_eq!(graph, before);
        assert_eq!(
            graph.initialize(0x1_0000, &[]),
            Err(ConnectivityGraphError::NodeCountTooLarge {
                node_count: 0x1_0000
            })
        );
    }

    #[test]
    fn duplicate_edges_tolerated_and_find_edge_returns_first() {
        let edges = [edge(0, 1), edge(0, 1), edge(0, 0), edge(1, 1)];
        let mut graph = ConnectivityGraph::new();
        graph.initialize(2, &edges).unwrap();
        assert_eq!(graph.edge_count(), 4);
        // Sorted edges: (0,0), (0,1), (0,1), (1,1): the first (0,1) is index 1.
        assert_eq!(
            graph.find_edge(NodeId::new(0), NodeId::new(1)),
            Some(EdgeId::new(1))
        );
        let result = graph.find_disjoint_sets_all();
        assert_eq!(result.sets.len(), 1);
        assert_eq!(
            result.sets[0].enabled_nodes,
            vec![NodeId::new(0), NodeId::new(1)]
        );
    }
}
