use super::Hnsw;
use crate::Index;

impl Hnsw {
    /// Checks that the graph is well formed, and describes the first problem.
    ///
    /// This visits every link, so it is meant for tests and for checking a
    /// finished build.
    pub fn check_invariants(&self) -> Result<(), String> {
        if self.vectors.len() != self.len() * self.dim {
            return Err("vector storage does not match the node count".into());
        }
        let top = self.links.iter().map(|layers| layers.len()).max();
        match (self.entry, top) {
            (None, None) => return Ok(()),
            (Some(entry), Some(top)) => {
                let entry_layers = self.links.get(entry as usize).map(|layers| layers.len());
                if entry_layers != Some(top) || self.max_level + 1 != top {
                    return Err(format!("entry point {entry} is not on the top layer"));
                }
            }
            _ => return Err("only an empty graph has no entry point".into()),
        }
        for (node, layers) in self.links.iter().enumerate() {
            if layers.is_empty() {
                return Err(format!("node {node} is on no layer"));
            }
            for (layer, links) in layers.iter().enumerate() {
                self.check_links(node, layer, links)
                    .map_err(|problem| format!("node {node}, layer {layer}: {problem}"))?;
            }
        }
        Ok(())
    }

    fn check_links(&self, node: usize, layer: usize, links: &[u32]) -> Result<(), String> {
        let max = self.max_links(layer);
        if links.len() > max {
            return Err(format!("{} links, more than {max}", links.len()));
        }
        for (i, &id) in links.iter().enumerate() {
            if id as usize == node {
                return Err("links to itself".into());
            }
            if links[..i].contains(&id) {
                return Err(format!("links to {id} twice"));
            }
            match self.links.get(id as usize) {
                None => return Err(format!("links to {id}, which does not exist")),
                Some(layers) if layers.len() <= layer => {
                    return Err(format!("links to {id}, which is not on this layer"));
                }
                Some(_) => {}
            }
        }
        Ok(())
    }

    /// Counts nodes that no path on layer 0 reaches from the entry point.
    ///
    /// HNSW does not promise zero: when a full node drops a link, the other end
    /// can lose its last incoming one. Searches cannot find such a node.
    pub fn unreachable_count(&self) -> usize {
        let Some(entry) = self.entry else {
            return 0;
        };
        let mut reached = vec![false; self.len()];
        reached[entry as usize] = true;
        let mut count = 1;
        let mut stack = vec![entry];
        while let Some(node) = stack.pop() {
            for &id in &self.links[node as usize][0] {
                if !reached[id as usize] {
                    reached[id as usize] = true;
                    count += 1;
                    stack.push(id);
                }
            }
        }
        self.len() - count
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Params;

    /// Nodes on a line, with at most 2 links on upper layers and 4 on layer 0.
    fn line(n: u32) -> Hnsw {
        let params = Params {
            m: 2,
            ..Params::default()
        };
        let mut index = Hnsw::new(1, params).unwrap();
        for i in 0..n {
            index.insert(&[i as f32]).unwrap();
        }
        assert_eq!(index.check_invariants(), Ok(()));
        index
    }

    fn problem(index: &Hnsw) -> String {
        index.check_invariants().unwrap_err()
    }

    #[test]
    fn an_empty_graph_is_valid() {
        assert_eq!(line(0).check_invariants(), Ok(()));
        assert_eq!(line(0).unreachable_count(), 0);
    }

    #[test]
    fn detects_too_many_links() {
        let mut index = line(10);
        index.links[0][0] = vec![1, 2, 3, 4, 5];
        assert_eq!(problem(&index), "node 0, layer 0: 5 links, more than 4");
    }

    #[test]
    fn detects_self_links() {
        let mut index = line(10);
        index.links[3][0] = vec![3];
        assert_eq!(problem(&index), "node 3, layer 0: links to itself");
    }

    #[test]
    fn detects_duplicate_links() {
        let mut index = line(10);
        index.links[3][0] = vec![1, 1];
        assert_eq!(problem(&index), "node 3, layer 0: links to 1 twice");
    }

    #[test]
    fn detects_links_to_missing_nodes() {
        let mut index = line(10);
        index.links[3][0] = vec![10];
        assert_eq!(
            problem(&index),
            "node 3, layer 0: links to 10, which does not exist"
        );
    }

    #[test]
    fn detects_links_to_nodes_below_the_layer() {
        // With seed 42 and m = 2, nodes 1 and 4 reach layer 1 and node 0 does not.
        let mut index = line(10);
        index.links[1][1] = vec![0];
        assert_eq!(
            problem(&index),
            "node 1, layer 1: links to 0, which is not on this layer"
        );
    }

    #[test]
    fn detects_an_entry_point_below_the_top_layer() {
        let mut index = line(10);
        index.entry = Some(0);
        assert_eq!(problem(&index), "entry point 0 is not on the top layer");
        index.entry = None;
        assert_eq!(problem(&index), "only an empty graph has no entry point");
    }

    #[test]
    fn counts_unreachable_nodes() {
        let mut index = line(10);
        assert_eq!(index.unreachable_count(), 0);
        for layers in &mut index.links {
            layers[0].retain(|&id| id != 7);
        }
        assert_eq!(
            index.unreachable_count(),
            usize::from(index.entry != Some(7))
        );
    }
}
