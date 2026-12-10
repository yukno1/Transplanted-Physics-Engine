//! Union-find partitioning (`hkUnionFind`).
//!
//! Port of `original/Common/Source/Common/Base/Algorithm/UnionFind/
//! hkUnionFind.{h,inl,cpp}`. The C++ class stores a signed parent array: a
//! negative value marks a root and its magnitude is the set size, while a
//! non-negative value points at the parent node. Unions always make the lower
//! node index the root, which keeps group discovery deterministic.
//!
//! `assign_groups` replaces the parent entries with group ids and returns the
//! member count of every group in ascending root order; `move_biggest_group_to_index_zero`
//! then reindexes so the largest group is group 0 (ties keep the first group);
//! `sort_by_group_id` flattens the groups in ascending node order.
//!
//! `hkUnionFind::merge` / `reindex` / `isOneGroup` are not ported; the
//! connectivity graph does not use them.
//!
//! Note: the algorithm directory has no `base-algorithm` module in this crate,
//! so the helper lives here next to the bit field container it is used with.
//! The island union-find in `phys_world::island` is deliberately left separate:
//! its `usize` parent array and island ordering are behavior-bearing.

/// Union-find over `0..num_nodes` (`hkUnionFind`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnionFind {
    parents: Vec<i32>,
}

impl UnionFind {
    /// Create `num_nodes` singleton sets (`hkUnionFind` + `clear`).
    pub fn new(num_nodes: usize) -> Self {
        Self {
            parents: vec![-1; num_nodes],
        }
    }

    /// Number of nodes (`m_numNodes`).
    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.parents.len()
    }

    /// Signed parent array (`m_parents`): negative = root and set size,
    /// non-negative = parent index or, after [`Self::assign_groups`], group id.
    #[inline]
    pub fn parents(&self) -> &[i32] {
        &self.parents
    }

    /// Root of `node` with path compression (`findRootOfNode`).
    ///
    /// # Panics
    ///
    /// Panics when `node` is out of range.
    pub fn find_root(&mut self, mut node: usize) -> usize {
        assert!(
            node < self.parents.len(),
            "UnionFind node {node} out of range (len {})",
            self.parents.len()
        );
        let mut root = node;
        while self.parents[root] >= 0 {
            root = self.parents[root] as usize;
        }
        while self.parents[node] >= 0 {
            let next = self.parents[node] as usize;
            self.parents[node] = root as i32;
            node = next;
        }
        root
    }

    /// Join two sets (`addEdge`); an edge inside one set is a no-op.
    ///
    /// # Panics
    ///
    /// Panics when either node is out of range.
    pub fn add_edge(&mut self, a: usize, b: usize) {
        let root_a = self.find_root(a);
        let root_b = self.find_root(b);
        if root_a != root_b {
            self.union_roots(root_a, root_b);
        }
    }

    /// Merge two roots, making the lower index the new root (`unionRoots`).
    fn union_roots(&mut self, root_a: usize, root_b: usize) {
        debug_assert!(root_a != root_b);
        debug_assert!(self.parents[root_a] < 0 && self.parents[root_b] < 0);
        if root_a < root_b {
            self.parents[root_a] += self.parents[root_b];
            self.parents[root_b] = root_a as i32;
        } else {
            self.parents[root_b] += self.parents[root_a];
            self.parents[root_a] = root_b as i32;
        }
    }

    /// Flatten the trees and return the number of roots (`collapseTree`).
    pub fn collapse_tree(&mut self) -> usize {
        let mut roots = self.parents.len();
        for index in 0..self.parents.len() {
            if self.parents[index] >= 0 {
                roots -= 1;
                let mut parent = self.parents[index] as usize;
                while self.parents[parent] >= 0 {
                    parent = self.parents[parent] as usize;
                }
                self.parents[index] = parent as i32;
            }
        }
        roots
    }

    /// Replace parents with group ids and return the member count of every
    /// group in ascending root order (`assignGroups`).
    ///
    /// Must be called after all edges have been added; calling it twice
    /// reinterprets the group ids as parents and is not supported.
    pub fn assign_groups(&mut self) -> Vec<usize> {
        self.collapse_tree();
        let mut sizes = Vec::new();
        for index in 0..self.parents.len() {
            let parent = self.parents[index];
            if parent < 0 {
                sizes.push((-parent) as usize);
                self.parents[index] = (sizes.len() - 1) as i32;
            } else {
                let parent_index = parent as usize;
                debug_assert!(parent_index < index, "root must precede its children");
                let group = self.parents[parent_index];
                debug_assert!(group >= 0);
                self.parents[index] = group;
            }
        }
        sizes
    }

    /// Swap the largest group with group 0 and reindex every node
    /// (`moveBiggestGroupToIndexZero`). Returns the previous index of the
    /// largest group.
    ///
    /// Ties keep the first group: only a strictly larger count replaces the
    /// current candidate.
    pub fn move_biggest_group_to_index_zero(&mut self, sizes: &mut [usize]) -> usize {
        if sizes.is_empty() {
            return 0;
        }
        let mut biggest_index = 0;
        for (index, &size) in sizes.iter().enumerate().skip(1) {
            if size > sizes[biggest_index] {
                biggest_index = index;
            }
        }
        if biggest_index == 0 {
            return 0;
        }
        sizes.swap(0, biggest_index);
        for parent in &mut self.parents {
            if *parent == 0 {
                *parent = biggest_index as i32;
            } else if *parent == biggest_index as i32 {
                *parent = 0;
            }
        }
        biggest_index
    }

    /// Flatten groups into node ids, in ascending node order within each group
    /// (`sortByGroupId`).
    ///
    /// `sizes` is the vector returned by [`Self::assign_groups`] after the
    /// optional [`Self::move_biggest_group_to_index_zero`].
    pub fn sort_by_group_id(&self, sizes: &[usize]) -> Vec<usize> {
        let mut current: Vec<usize> = Vec::with_capacity(sizes.len());
        let mut index = 0;
        for &size in sizes {
            current.push(index);
            index += size;
        }
        let mut ordered = vec![0; self.parents.len()];
        for (node, &parent) in self.parents.iter().enumerate() {
            let group = parent as usize;
            debug_assert!(group < current.len());
            let out = current[group];
            current[group] = out + 1;
            ordered[out] = node;
        }
        ordered
    }
}

impl Default for UnionFind {
    fn default() -> Self {
        Self::new(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lower_root_union_and_group_sizes() {
        let mut uf = UnionFind::new(5);
        uf.add_edge(0, 1);
        uf.add_edge(2, 3);
        uf.add_edge(1, 3);
        let sizes = uf.assign_groups();
        assert_eq!(sizes, vec![4, 1]);
        assert_eq!(uf.parents(), &[0, 0, 0, 0, 1]);

        assert_eq!(uf.sort_by_group_id(&sizes), vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn self_edge_is_a_no_op() {
        let mut uf = UnionFind::new(3);
        uf.add_edge(1, 1);
        assert_eq!(uf.assign_groups(), vec![1, 1, 1]);
    }

    #[test]
    fn biggest_group_moves_to_zero_and_reindexes() {
        let mut uf = UnionFind::new(5);
        uf.add_edge(1, 2);
        uf.add_edge(2, 3);
        uf.add_edge(3, 4);
        let mut sizes = uf.assign_groups();
        assert_eq!(sizes, vec![1, 4]);
        assert_eq!(uf.move_biggest_group_to_index_zero(&mut sizes), 1);
        assert_eq!(sizes, vec![4, 1]);
        assert_eq!(uf.parents(), &[1, 0, 0, 0, 0]);
        assert_eq!(uf.sort_by_group_id(&sizes), vec![1, 2, 3, 4, 0]);
    }

    #[test]
    fn biggest_group_tie_keeps_first() {
        let mut uf = UnionFind::new(4);
        uf.add_edge(0, 1);
        uf.add_edge(2, 3);
        let mut sizes = uf.assign_groups();
        assert_eq!(sizes, vec![2, 2]);
        assert_eq!(uf.move_biggest_group_to_index_zero(&mut sizes), 0);
        assert_eq!(sizes, vec![2, 2]);
    }

    #[test]
    fn empty_union_find() {
        let mut uf = UnionFind::new(0);
        assert_eq!(uf.assign_groups(), Vec::<usize>::new());
        let mut sizes = Vec::new();
        assert_eq!(uf.move_biggest_group_to_index_zero(&mut sizes), 0);
        assert!(uf.sort_by_group_id(&sizes).is_empty());
    }
}
