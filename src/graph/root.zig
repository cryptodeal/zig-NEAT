//! Graph data structure.

const std = @import("std");
const utils = @import("utils.zig");
const paths_helpers = @import("paths.zig");

const getInfValue = utils.getInfValue;
const FifoQueue = utils.FifoQueue;

const Shortest = paths_helpers.Shortest;
const AllShortest = paths_helpers.AllShortest;

/// Error values for `Graph` operations.
pub const GraphError = error{
    VertexNotFound,
    EdgeNotFound,
    NegativeWeightCycle,
    NegativePathWeight,
};

/// GraphNode represents a node in the Graph structure.
pub fn GraphNode(comptime IdType: type, comptime DType: type) type {
    return struct {
        const Self = @This();
        id: IdType,
        data: DType,

        // TODO (@cryptodeal): why does this not just return `!*Self`?
        pub fn init(n: IdType, d: DType) Self {
            return .{ .id = n, .data = d };
        }

        // TODO (@cryptodeal): why not just add a `deinit` function?

    };
}

/// Graph data structure.
pub fn Graph(comptime IdType: type, comptime DType: type, comptime WeightType: type) type {
    const inf_val = getInfValue(WeightType);

    return struct {
        pub const VerticesMap = if (IdType == []const u8) std.StringHashMapUnmanaged(*Node) else std.AutoHashMapUnmanaged(IdType, *Node);

        /// Shortest-path tree created by the `dijkstraAllPaths`, `floydWarshall` or `johnsonAllPaths`
        /// all-pairs shortest paths functions.
        pub const AllShortestPaths = AllShortest(IdType, WeightType, Node);
        /// Shortest-path tree created by the `mooreBellmanFord`, `bellmanFord`, `dijkstraShortestPath`,
        /// or AStar (not yet implemented) single-source shortest path functions.
        pub const ShortestPaths = Shortest(WeightType, IdType, Node);

        /// The number of Vertices (`Node`s) in the `Graph`.
        N: usize,
        connected: usize,
        /// The root Vertex (`Node`) of the Graph.
        root: ?*Node,
        /// Hashmap of all Vertices (`Node`s) in the Graph.
        vertices: VerticesMap,
        /// Hashmap of all Vertices in Map where the value is an ArrayList of all outgoing connections (`Edge`s).
        graph: std.AutoHashMapUnmanaged(*Node, std.ArrayList(*Edge)),

        const Self = @This();

        /// Holds data for a given `Graph` Node.
        pub const Node = GraphNode(IdType, DType);

        pub const empty: Self = .{
            .N = 0,
            .connected = 0,
            .root = null,
            .vertices = .empty,
            .graph = .empty,
        };

        /// Holds data for a given `Graph` Edge.
        pub const Edge = struct {
            node: *Node,
            weight: WeightType,

            /// Initializes a new Edge.
            pub fn init(n1: *Node, w: WeightType) Edge {
                // TODO (@cryptodeal): why does this not just return `!*Edge`?
                return .{ .node = n1, .weight = w };
            }

            // TODO (@cryptodeal): why not just add a `deinit` function?

            /// Initializes a new Edge by copying from existing instance.
            pub fn clone(self: *Edge, allocator: std.mem.Allocator) !*Edge {
                const cloned: *Edge = try allocator.create(Edge);
                cloned.* = .{
                    .node = self.node,
                    .weight = self.weight,
                };
                return cloned;
            }
        };

        /// Initializes a new `Graph`, copying from existing instance.
        pub fn clone(self: *Self, allocator: std.mem.Allocator) !Self {
            var cloned_graph = try self.graph.clone(allocator);
            var graph_it = self.graph.iterator();
            while (graph_it.next()) |v| {
                const cloned_edges_out = cloned_graph.getPtr(v.key_ptr.*).?;
                for (v.value_ptr.*.items, 0..) |e, i| {
                    cloned_edges_out.items[i] = try e.clone(allocator);
                }
            }
            return .{
                .N = self.N,
                .connected = self.connected,
                .root = self.root,
                .vertices = try self.vertices.clone(allocator),
                .graph = cloned_graph,
            };
        }

        /// Frees all associated memory.
        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            var graph_it = self.graph.iterator();
            while (graph_it.next()) |entry| {
                // TODO (@cryptodeal): we might need to handle freeing keys in future
                // allocator.destroy(entry.key_ptr);
                for (entry.value_ptr.*.items) |v| allocator.destroy(v);
                entry.value_ptr.deinit(allocator);
            }
            self.graph.deinit(allocator);
            var vertices_it = self.vertices.iterator();
            while (vertices_it.next()) |entry| {
                // TODO (@cryptodeal): we might need to handle freeing keys in future
                // allocator.destroy(entry.key_ptr);
                allocator.destroy(entry.value_ptr.*);
            }
            self.vertices.deinit(allocator);
            self.N = 0;
        }

        /// Add a Vertex (`Node`) to the `Graph`.
        pub fn addVertex(self: *Self, allocator: std.mem.Allocator, n: IdType, d: DType) !void {
            if (self.N == 0) {
                const rt = try allocator.create(Node);
                errdefer allocator.destroy(rt);
                rt.* = Node.init(n, d);
                self.root = rt;
                try self.vertices.put(allocator, rt.id, rt);
                try self.graph.put(allocator, rt, .empty);
                self.N += 1;
                return;
            }

            const vertice_entry = try self.vertices.getOrPut(allocator, n);
            if (!vertice_entry.found_existing) {
                const node = try allocator.create(Node);
                errdefer allocator.destroy(node);
                node.* = Node.init(n, d);
                vertice_entry.value_ptr.* = node;
                try self.graph.put(allocator, node, .empty);
                self.N += 1;
            }
        }

        /// Remove a Vertex (`Node`) from the `Graph`.
        pub fn removeVertex(self: *Self, allocator: std.mem.Allocator, n: IdType) ?DType {
            var node_data: ?DType = null;
            if (self.vertices.fetchRemove(n)) |nodes_kv| {
                // TODO (@cryptodeal): might need to free the key in future.
                const node = nodes_kv.value;
                node_data = node.data;
                if (self.graph.fetchRemove(node)) |edges_kv| {
                    // TODO (@cryptodeal): might need to free the key in future.
                    var edges = edges_kv.value;
                    for (edges.items) |edge| allocator.destroy(edge);
                    edges.deinit(allocator);
                }
                allocator.destroy(node);
                self.N -= 1;
            }
            return node_data;
        }

        /// Add an `Edge` to the `Graph` between the two specified Vertices (`Node`s).
        pub fn addEdge(self: *Self, allocator: std.mem.Allocator, n1: IdType, d1: DType, n2: IdType, d2: DType, w: WeightType) !void {
            try self.addVertex(allocator, n1, d1);
            try self.addVertex(allocator, n2, d2);

            const node1: *Node = self.vertices.get(n1).?;
            const node2: *Node = self.vertices.get(n2).?;

            const arr = self.graph.getPtr(node1).?;
            const edge = try allocator.create(Edge);
            errdefer allocator.destroy(edge);
            edge.* = Edge.init(node2, w);
            try arr.append(allocator, edge);
        }

        // TODO (@cryptodeal): replace with custom fmt function
        /// Print `Graph` to stdout.
        pub fn print(self: *Self) void {
            std.log.debug("\r\n", .{});
            std.log.debug("Size: {d}\r\n", .{self.N});
            std.log.debug("\r\n", .{});
            std.log.debug("Root: {any}\r\n", .{self.root});
            std.log.debug("\r\n", .{});
            std.log.debug("Vertices:\r\n", .{});
            var vertices_it = self.vertices.iterator();
            while (vertices_it.next()) |entry| {
                std.log.debug("\r\n{any}\r\n", .{entry.key_ptr.*});
            }
            std.log.debug("\r\n", .{});
            std.log.debug("Graph:\r\n", .{});
            var graph_it = self.graph.iterator();
            while (graph_it.next()) |entry| {
                std.log.debug("\r\nConnections: {any}  =>", .{entry.key_ptr.*});
                for (entry.value_ptr.*.items) |v| {
                    std.log.debug("  {}  =>", .{v.*});
                }
                std.log.debug("|| \r\n", .{});
            }
            std.log.debug("\r\n", .{});
        }

        fn topoDriver(self: *Self, allocator: std.mem.Allocator, node: IdType, visited: anytype, stack: *std.ArrayList(*Node)) !bool {
            // In the process of visiting this vertex, we reach the same vertex again.
            // Return to stop the process. (#cond1)
            const node_visited = visited.get(node).?;
            if (node_visited == 1) return false;

            // Finished visiting this vertex, it is now marked 2. (#cond2)
            if (node_visited == 2) return true;

            // Color the node 1, indicating that it is being processed, and initiate a loop
            // to visit all its neighbors. If we reach the same vertex again, return (#cond1)
            _ = try visited.put(allocator, node, 1);

            const node_ptr = self.vertices.get(node).?;
            const neighbors = self.graph.get(node_ptr).?;
            for (neighbors.items) |n| if (visited.get(n.node.id).? == 0) {
                if (!try self.topoDriver(allocator, n.node.id, visited, stack)) return false;
            };

            // Finish processing the current node and mark it 2.
            _ = try visited.put(allocator, node, 2);

            // Add node to stack of visited nodes.
            try stack.append(allocator, node_ptr);
            return true;
        }

        /// Returns an ArrayList of `Node`s where each node appears before all the nodes it points to.
        pub fn topoSort(self: *Self, allocator: std.mem.Allocator) !std.ArrayList(*Node) {
            var visited: if (IdType == []const u8) std.StringHashMapUnmanaged(i32) else std.AutoHashMapUnmanaged(IdType, i32) = .empty;
            defer visited.deinit(allocator);

            var stack: std.ArrayList(*Node) = .empty;
            defer stack.deinit(allocator);

            var result: std.ArrayList(*Node) = .empty;

            // Initially, color all the nodes 0, to mark them unvisited.
            var vertices_it = self.vertices.iterator();
            while (vertices_it.next()) |entry| _ = try visited.put(allocator, entry.key_ptr.*, 0);
            vertices_it = self.vertices.iterator();
            while (vertices_it.next()) |entry| {
                if (visited.get(entry.key_ptr.*).? == 0) {
                    if (!try self.topoDriver(allocator, entry.key_ptr.*, &visited, &stack)) {
                        for (stack.items) |n| try result.append(allocator, n);
                        return result;
                    }
                    self.connected += 1;
                }
            }
            self.connected -= 1;
            for (stack.items) |n| try result.append(allocator, n);
            return result;
        }

        /// Depth First Search (DFS) implements stateful depth-first `Graph` traversal.
        pub fn dfs(self: *Self, allocator: std.mem.Allocator) !std.ArrayList(*Node) {
            var visited: if (IdType == []const u8) std.StringHashMapUnmanaged(i32) else std.AutoHashMapUnmanaged(IdType, i32) = .empty;
            defer visited.deinit(allocator);

            var result: std.ArrayList(*Node) = .empty;

            // Initially, color all the nodes 0, to mark them unvisited.
            var vertices_it = self.vertices.iterator();
            while (vertices_it.next()) |entry| _ = try visited.put(allocator, entry.key_ptr.*, 0);

            var stack: std.ArrayList(*Node) = .empty;
            defer stack.deinit(allocator);
            try stack.append(allocator, self.root.?);
            while (stack.pop()) |current| {
                const neighbors = self.graph.get(current).?;
                for (neighbors.items) |n| if (visited.get(n.node.id).? == 0) {
                    try stack.append(allocator, n.node);
                    _ = try visited.put(allocator, n.node.id, 1);
                    try result.append(allocator, n.node);
                };
            }
            return result;
        }

        /// Breadth First Search (BFS) implements stateful breadth-first `Graph` traversal.
        pub fn bfs(self: *Self, allocator: std.mem.Allocator) !std.ArrayList(*Node) {
            var visited: if (IdType == []const u8) std.StringHashMapUnmanaged(i32) else std.AutoHashMapUnmanaged(IdType, i32) = .empty;
            defer visited.deinit(allocator);

            var result: std.ArrayList(*Node) = .empty;

            // Initially, color all the nodes 0, to mark them unvisited.
            var vertices_it = self.vertices.iterator();
            while (vertices_it.next()) |entry| _ = try visited.put(allocator, entry.key_ptr.*, 0);

            var qu: std.ArrayList(*Node) = .empty;
            defer qu.deinit(allocator);
            try qu.append(allocator, self.root.?);

            while (qu.items.len > 0) {
                const current: *Node = qu.orderedRemove(0);
                const neighbors = self.graph.get(current).?;
                for (neighbors.items) |n| if (visited.get(n.node.id).? == 0) {
                    try qu.append(allocator, n.node);
                    _ = try visited.put(allocator, n.node.id, 1);
                    try result.append(allocator, n.node);
                };
            }
            return result;
        }

        const Element = struct { id: IdType, distance: WeightType };

        fn minCompare(_: void, a: Element, b: Element) std.math.Order {
            return std.math.order(a.distance, b.distance);
        }

        /// Returns a shortest-path tree for a shortest path from `src` to all nodes in the graph.
        pub fn dijkstraShortestPath(self: *Self, allocator: std.mem.Allocator, src: IdType) !*ShortestPaths {
            if (self.vertices.get(src)) |source| {
                var pq: std.PriorityQueue(Element, void, minCompare) = .empty;
                defer pq.deinit(allocator);

                var visited: if (IdType == []const u8) std.StringHashMapUnmanaged(i32) else std.AutoHashMapUnmanaged(IdType, i32) = .empty;
                defer visited.deinit(allocator);

                var distances: if (IdType == []const u8) std.StringHashMapUnmanaged(WeightType) else std.AutoHashMapUnmanaged(IdType, WeightType) = .empty;
                var prev: if (IdType == []const u8) std.StringHashMapUnmanaged(*Node) else std.AutoHashMapUnmanaged(IdType, *Node) = .empty;

                // Initially, push all the nodes into the distances hashmap with a distance of infinity.
                var vertices_it = self.vertices.iterator();
                while (vertices_it.next()) |entry| {
                    const equality = if (IdType == []const u8) std.mem.eql(u8, source.id, entry.key_ptr.*) else std.meta.eql(entry.key_ptr.*, src);
                    if (!equality) {
                        _ = try distances.put(allocator, entry.key_ptr.*, std.math.maxInt(i32));
                        try pq.push(allocator, .{ .id = entry.key_ptr.*, .distance = std.math.maxInt(i32) });
                    }
                }

                _ = try distances.put(allocator, src, 0);
                try pq.push(allocator, .{ .id = source.id, .distance = 0 });

                while (pq.pop()) |current| {
                    if (!visited.contains(current.id)) {
                        const current_ptr = self.vertices.get(current.id).?;
                        const neighbors = self.graph.get(current_ptr).?;
                        for (neighbors.items) |n| {
                            // Update the distance values from all neighbors, to the current node
                            // and obtain the shortest distance to the current node from all of its neighbors.
                            const best_dist = distances.get(n.node.id).?;
                            const n_dist = current.distance + n.weight;
                            if (n_dist < best_dist) {
                                // Shortest way to reach current node is through this neighbor.
                                // Update the node's distance from source, and add it to prev.
                                _ = try distances.put(allocator, n.node.id, n_dist);
                                _ = try prev.put(allocator, n.node.id, current_ptr);
                                // Update the priority queue with the new, shorter distance.
                                var modIndex: usize = 0;
                                for (pq.items, 0..) |item, i| {
                                    const equality = if (IdType == []const u8) std.mem.eql(u8, item.id, n.node.id) else std.meta.eql(item.id, n.node.id);
                                    if (equality) {
                                        modIndex = i;
                                        break;
                                    }
                                }
                                _ = pq.popIndex(modIndex);
                                try pq.push(allocator, .{ .id = n.node.id, .distance = n_dist });
                            }
                        }
                        _ = try visited.put(allocator, current.id, 1);
                    }
                }

                return ShortestPaths.init(allocator, source, distances, prev, self.vertices);
            } else return error.VertexNotFound;
        }

        fn arrayContains(arr: std.ArrayList(*Node), node: *Node) bool {
            for (arr.items) |item| {
                const equality = if (IdType == []const u8) std.mem.eql(u8, item.id, node.id) else std.meta.eql(item.id, node.id);
                if (equality) {
                    return true;
                }
            }
            return false;
        }

        fn min(a: i32, b: i32) i32 {
            if (a < b) {
                return a;
            }
            return b;
        }

        fn tarjanDriver(self: *Self, allocator: std.mem.Allocator, current: *Node, globalIndexCounter: *i32, index: anytype, low: anytype, stack: *std.ArrayList(*Node), result: *std.ArrayList(std.ArrayList(*Node))) !void {
            // Set the indices for the current recursion, increment the global index, mark the index
            // for the node, mark low, and append the node to the recursion stack.
            _ = try index.put(allocator, current.id, globalIndexCounter.*);
            _ = try low.put(allocator, current.id, globalIndexCounter.*);
            try stack.append(allocator, current);
            globalIndexCounter.* += 1;

            // Get the neighbors of the current node.
            const neighbors = self.graph.get(current).?;

            for (neighbors.items) |n| {
                if (index.contains(n.node.id) == false) {
                    try self.tarjanDriver(allocator, n.node, globalIndexCounter, index, low, stack, result);
                    // Update the low index after the recursion, set low index to the min of
                    // prev and current recursive calls.
                    const currLow: i32 = low.get(current.id).?;
                    const nLow: i32 = low.get(n.node.id).?;
                    _ = try low.put(allocator, current.id, min(currLow, nLow));
                } else if (arrayContains(stack.*, current)) {
                    // Update the low index after the recursion, set low index to the min of
                    // prev and current recursive calls.
                    const currLow: i32 = low.get(current.id).?;
                    // IMP: notice that 'index' is being used here, not low.
                    const nIndex: i32 = index.get(n.node.id).?;
                    _ = try low.put(allocator, current.id, min(currLow, nIndex));
                }
            }

            const currentLow: i32 = low.get(current.id).?;
            const currentIndex: i32 = index.get(current.id).?;
            if (currentLow == currentIndex) {
                var scc: std.ArrayList(*Node) = .empty;
                while (true) {
                    const successor: *Node = stack.pop().?;
                    try scc.append(allocator, successor);
                    const equality = if (IdType == []const u8) std.mem.eql(u8, successor.id, current.id) else std.meta.eql(successor.id, current.id);
                    if (equality) {
                        try result.append(allocator, scc);
                        break;
                    }
                }
            }
        }

        /// Tarjan uses `dfs` in order to traverse a graph, and return all the strongly connected components in it.
        /// The algorithm uses two markers called index and low. Index marks the order in which the node has been visited. The
        /// count of nodes from the start vertex. The other marker, low, marks the lowest index value
        /// seen by the algorithm so far. Once the recursion unwraps, the key of this algorithm
        /// is to compare the current stack 'low' (c1) with the previous stack 'low' (c0)
        /// while it collapses the stacks. If c1 < c0, then the low for the previous node is updated
        /// to low[prev] = c1, if c1 > c0 then we have found a min-cut edge for the graph. These edges
        /// separate the strongly connected components from each other.
        pub fn tarjan(self: *Self, allocator: std.mem.Allocator) !std.ArrayList(std.ArrayList(*Node)) {
            var result: std.ArrayList(std.ArrayList(*Node)) = .empty;
            var globalIndexCounter: i32 = 0;

            var stack: std.ArrayList(*Node) = .empty;
            defer stack.deinit(allocator);

            var index: if (IdType == []const u8) std.StringHashMapUnmanaged(i32) else std.AutoHashMapUnmanaged(IdType, i32) = .empty;
            defer index.deinit(allocator);

            var low: if (IdType == []const u8) std.StringHashMapUnmanaged(i32) else std.AutoHashMapUnmanaged(IdType, i32) = .empty;
            defer low.deinit(allocator);
            var vertices_it = self.vertices.iterator();
            while (vertices_it.next()) |entry| if (index.contains(entry.value_ptr.*.id) == false) {
                try self.tarjanDriver(allocator, entry.value_ptr.*, &globalIndexCounter, &index, &low, &stack, &result);
            };
            return result;
        }

        /// Returns a shortest-path tree for shortest paths in the graph.
        pub fn dijkstraAllPaths(self: *Self, allocator: std.mem.Allocator, paths: *AllShortestPaths, adjust_by: *ShortestPaths) !void {
            var pq: std.PriorityQueue(Element, void, minCompare) = .empty;
            defer pq.deinit(allocator);

            for (paths.nodes, 0..) |u, i| {
                try pq.push(allocator, .{ .id = u.id, .distance = 0 });
                while (pq.pop()) |mid| {
                    const k = paths.index_of.get(mid.id).?;
                    if (mid.distance < paths.dist[i][k]) {
                        paths.dist[i][k] = mid.distance;
                    }
                    const edges_to = self.graph.get(self.vertices.get(mid.id).?).?;
                    for (edges_to.items) |e| {
                        const j = paths.index_of.get(e.node.id).?;
                        const w = e.weight + adjust_by.weightTo(mid.id) - adjust_by.weightTo(e.node.id);
                        if (w < 0) {
                            std.log.debug("dijkstra: negative edge weight\n", .{});
                            return error.NegativePathWeight;
                        }
                        const joint = paths.dist[i][k] + w;
                        if (joint < paths.dist[i][j]) {
                            try pq.push(allocator, .{ .id = e.node.id, .distance = joint });
                            paths.set(allocator, i, j, joint, try allocator.dupe(usize, &.{k}));
                        } else if (joint == paths.dist[i][j]) {
                            try paths.add(allocator, i, j, &.{k});
                        }
                    }
                }
            }
        }

        /// Returns a shortest-path tree for shortest paths in the graph.
        pub fn johnsonAllPaths(self: *Self, allocator: std.mem.Allocator, rand: std.Random) !*AllShortestPaths {
            var paths = try AllShortestPaths.init(allocator, self.N, false);
            var idx: usize = 0;
            var vertices_it = self.vertices.valueIterator();
            while (vertices_it.next()) |node| : (idx += 1) {
                try paths.index_of.put(allocator, node.*.id, idx);
                paths.nodes[idx] = node.*;
            }

            var q: IdType = undefined;
            var sign: IdType = if (IdType == []const u8) "" else -1;
            while (true) {
                // choose random node ID until finding one
                // not already in graph
                if (IdType == []const u8) {
                    const id_buffer: []u8 = try allocator.alloc(u8, 16);
                    rand.bytes(id_buffer);
                    q = id_buffer;
                } else {
                    q = sign * rand.int(IdType);
                    sign *= -1;
                }
                if (paths.index_of.get(q) == null) break;
            }
            const data: DType = undefined;
            for (paths.nodes) |n| {
                try self.addEdge(allocator, q, data, n.id, n.data, 0);
            }

            var adjust_by = try self.mooreBellmanFord(allocator, q);
            defer adjust_by.deinit(allocator);
            _ = self.removeVertex(allocator, q);

            try self.dijkstraAllPaths(allocator, paths, adjust_by);
            for (paths.nodes, 0..) |u, i| {
                const hu = adjust_by.weightTo(u.id);
                for (paths.nodes, 0..) |v, j| if (i != j) {
                    const hv = adjust_by.weightTo(v.id);
                    paths.dist[i][j] = paths.dist[i][j] - hu + hv;
                };
            }

            return paths;
        }

        /// Returns a shortest-path tree for the graph.
        pub fn floydWarshall(self: *Self, allocator: std.mem.Allocator) !*AllShortestPaths {
            var paths = try AllShortestPaths.init(allocator, self.N, true);
            var idx: usize = 0;
            var vertices_it = self.vertices.valueIterator();
            while (vertices_it.next()) |node| : (idx += 1) {
                try paths.index_of.put(allocator, node.*.id, idx);
                paths.nodes[idx] = node.*;
            }

            for (paths.nodes, 0..) |n, i| {
                paths.dist[i][i] = 0;
                const edges = self.graph.get(n).?;
                for (edges.items) |e| {
                    const dst_id: IdType = e.node.id;
                    const j: usize = paths.index_of.get(dst_id).?;
                    var p: std.ArrayList(usize) = .empty;
                    try p.append(allocator, j);
                    paths.set(allocator, i, j, e.weight, try p.toOwnedSlice(allocator));
                }
            }

            for (paths.nodes, 0..) |_, k| {
                for (paths.nodes, 0..) |_, i| {
                    for (paths.nodes, 0..) |_, j| {
                        const ij = paths.dist[i][j];
                        const joint = paths.dist[i][k] + paths.dist[k][j];
                        if (ij > joint) {
                            paths.set(allocator, i, j, joint, try paths.at(allocator, i, k));
                        } else if (ij - joint == 0) {
                            const mid = try paths.at(allocator, i, k);
                            defer allocator.free(mid);
                            try paths.add(allocator, i, j, mid);
                        }
                    }
                }
            }

            var ok = true;
            for (0..paths.nodes.len) |i| if (paths.dist[i][i] < 0) {
                ok = false;
                break;
            };

            if (!ok) {
                for (0..paths.nodes.len) |i| {
                    for (0..paths.nodes.len) |j| {
                        for (0..paths.nodes.len) |k| {
                            if (std.math.isInf(paths.dist[i][k]) or std.math.isInf(paths.dist[k][j])) continue;
                            if (paths.dist[k][k] < 0) {
                                paths.dist[k][k] = -inf_val;
                                paths.dist[i][j] = -inf_val;
                            }
                        }
                    }
                }
            }

            return paths;
        }

        /// Returns a shortest-path tree for a shortest path from `src` to all nodes in the graph;
        /// if negative cycle exists in the graph, returns an error. This is optimized compared to `bellmanFord` as
        /// it exits early if no change is observed during main loop of algorithm.
        pub fn mooreBellmanFord(self: *Self, allocator: std.mem.Allocator, src: IdType) !*ShortestPaths {
            if (self.vertices.get(src)) |source| {
                var distances: if (IdType == []const u8) std.StringHashMapUnmanaged(WeightType) else std.AutoHashMapUnmanaged(IdType, WeightType) = .empty;
                var prev: if (IdType == []const u8) std.StringHashMapUnmanaged(*Node) else std.AutoHashMapUnmanaged(IdType, *Node) = .empty;
                var queue: *FifoQueue(IdType, Node) = try .init(allocator);
                defer queue.deinit(allocator);

                // Initially, push all the nodes into the distances hashmap with a distance of infinity.
                var vertices_it = self.vertices.iterator();
                while (vertices_it.next()) |entry| {
                    const equality = if (IdType == []const u8) std.mem.eql(u8, source.id, entry.key_ptr.*) else std.meta.eql(entry.key_ptr.*, src);
                    if (!equality) {
                        _ = try distances.put(allocator, entry.key_ptr.*, inf_val);
                    }
                }
                // initialize src distance to `0`
                _ = try distances.put(allocator, src, 0);
                try queue.push(allocator, source);

                while (queue.pop()) |src_node| {
                    const edges = self.graph.get(src_node).?;
                    if (edges.items.len != 0) {
                        const source_dist = distances.get(src_node.id).?;
                        for (edges.items) |e| {
                            if (source_dist + e.weight < distances.get(e.node.id).?) {
                                try distances.put(allocator, e.node.id, source_dist + e.weight);
                                // TODO (@cryptodeal): we can avoid looking up once per edge if we move out of loop,
                                // but when the conditional is not met we incur one lookup when we need not have.
                                try prev.put(allocator, e.node.id, self.vertices.get(src_node.*.id).?);
                                try queue.push(allocator, e.node);
                            }
                        }
                    }
                }

                // check for negative cycles
                var edge_it = self.graph.iterator();
                while (edge_it.next()) |entry| {
                    const edges = entry.value_ptr.*;
                    if (edges.items.len != 0) {
                        const source_dist = distances.get(entry.key_ptr.*.id).?;
                        for (edges.items) |e| {
                            const dst_dist = distances.get(e.node.id).?;
                            if (source_dist + e.weight < dst_dist) {
                                std.log.debug("Graph contains negative weight cycle\n", .{});
                                return GraphError.NegativeWeightCycle;
                            }
                        }
                    }
                }

                return .init(allocator, source, distances, prev, self.vertices);
            } else return error.VertexNotFound;
        }

        /// Returns a shortest-path tree for a shortest path from `src` to all nodes in the graph;
        /// if negative cycle exists in the graph, returns an error.
        pub fn bellmanFord(self: *Self, allocator: std.mem.Allocator, src: IdType) !*ShortestPaths {
            if (self.vertices.get(src)) |source| {
                var distances: if (IdType == []const u8) std.StringHashMapUnmanaged(WeightType) else std.AutoHashMapUnmanaged(IdType, WeightType) = .empty;
                var prev: if (IdType == []const u8) std.StringHashMapUnmanaged(*Node) else std.AutoHashMapUnmanaged(IdType, *Node) = .empty;

                // Initially, push all the nodes into the distances hashmap with a distance of infinity.
                var vertices_it = self.vertices.iterator();
                while (vertices_it.next()) |entry| {
                    const equality = if (IdType == []const u8) std.mem.eql(u8, source.id, entry.key_ptr.*) else std.meta.eql(entry.key_ptr.*, src);
                    if (!equality) {
                        _ = try distances.put(allocator, entry.key_ptr.*, inf_val);
                    }
                }

                // init distance to `src` as `0`
                _ = try distances.put(allocator, src, 0);

                // repeat N - 1 times
                var i: usize = 0;
                while (i < self.N - 1) : (i += 1) {
                    var edge_it = self.graph.iterator();
                    while (edge_it.next()) |entry| {
                        const source_id = entry.key_ptr.*.id;
                        const edges = entry.value_ptr.*;
                        if (edges.items.len != 0) {
                            const source_dist = distances.get(source_id).?;
                            for (edges.items) |e| {
                                if (source_dist + e.weight < distances.get(e.node.id).?) {
                                    try distances.put(allocator, e.node.id, source_dist + e.weight);
                                    // TODO (@cryptodeal): we can avoid looking up once per edge if we move out of loop,
                                    // but when the conditional is not met we incur one lookup when we need not have.
                                    try prev.put(allocator, e.node.id, self.vertices.get(source_id).?);
                                }
                            }
                        }
                    }
                }

                // check for negative cycles
                var edge_it = self.graph.iterator();
                while (edge_it.next()) |entry| {
                    const source_id = entry.key_ptr.*.id;
                    const edges = entry.value_ptr.*;
                    if (edges.items.len != 0) {
                        const source_dist = distances.get(source_id).?;
                        for (edges.items) |e| {
                            const dst_dist = distances.get(e.node.id).?;
                            if (source_dist + e.weight < dst_dist) {
                                std.log.debug("Graph contains negative weight cycle\n", .{});
                                return GraphError.NegativeWeightCycle;
                            }
                        }
                    }
                }

                return .init(allocator, source, distances, prev, self.vertices);
            } else return error.VertexNotFound;
        }
    };
}

test "basic graph insertion" {
    const allocator = std.testing.allocator;
    var graph: Graph(i64, i32, f64) = .empty;
    defer graph.deinit(allocator);

    try graph.addEdge(allocator, 1, 10, 2, 20, 1);
    try graph.addEdge(allocator, 2, 20, 3, 40, 2);
    try graph.addEdge(allocator, 3, 110, 1, 10, 3);
    try graph.addEdge(allocator, 1, 10, 1, 10, 0);
    try graph.addEdge(allocator, 4, 1, 5, 1, 1);
}

test "basic graph toposort" {
    const allocator = std.testing.allocator;
    var graph: Graph(i64, i32, f64) = .empty;
    defer graph.deinit(allocator);

    try graph.addEdge(allocator, 1, 10, 2, 20, 1);
    try graph.addEdge(allocator, 2, 20, 3, 40, 2);
    try graph.addEdge(allocator, 3, 110, 1, 10, 3);
    try graph.addEdge(allocator, 1, 10, 1, 10, 0);
    try graph.addEdge(allocator, 4, 1, 5, 1, 1);

    var res = try graph.topoSort(allocator);
    defer res.deinit(allocator);
}

test "basic graph bfs" {
    const allocator = std.testing.allocator;
    var graph: Graph(i64, i32, f64) = .empty;
    defer graph.deinit(allocator);

    try graph.addEdge(allocator, 1, 10, 2, 20, 1);
    try graph.addEdge(allocator, 2, 20, 3, 40, 2);
    try graph.addEdge(allocator, 3, 110, 1, 10, 3);
    try graph.addEdge(allocator, 1, 10, 1, 10, 0);
    try graph.addEdge(allocator, 4, 1, 5, 1, 1);

    var res1 = try graph.bfs(allocator);
    defer res1.deinit(allocator);
}

test "basic graph dfs" {
    const allocator = std.testing.allocator;
    var graph: Graph(i64, i32, f64) = .empty;
    defer graph.deinit(allocator);

    try graph.addEdge(allocator, 1, 10, 2, 20, 1);
    try graph.addEdge(allocator, 2, 20, 3, 40, 2);
    try graph.addEdge(allocator, 3, 110, 1, 10, 3);
    try graph.addEdge(allocator, 1, 10, 1, 10, 0);
    try graph.addEdge(allocator, 4, 1, 5, 1, 1);

    var res1 = try graph.dfs(allocator);
    defer res1.deinit(allocator);
}

test "basic graph dijkstraShortestPath" {
    // Graph with no self loops for dijiksta.
    const allocator = std.testing.allocator;
    var graph2: Graph(i64, void, f64) = .empty;
    defer graph2.deinit(allocator);

    try graph2.addEdge(allocator, 1, {}, 2, {}, 1);
    try graph2.addEdge(allocator, 1, {}, 3, {}, -10);
    try graph2.addEdge(allocator, 3, {}, 5, {}, -2);
    try graph2.addEdge(allocator, 2, {}, 3, {}, 2);
    try graph2.addEdge(allocator, 3, {}, 4, {}, 5);
    try graph2.addEdge(allocator, 4, {}, 5, {}, 4);

    var res3 = try graph2.dijkstraShortestPath(allocator, 1);
    defer res3.deinit(allocator);

    var res4 = try res3.pathTo(allocator, 5);
    defer res4.deinit(allocator);
}

test "basic graph tarjan" {
    // Graph for tarjan.
    const allocator = std.testing.allocator;
    var graph4: Graph([]const u8, i32, f64) = .empty;
    defer graph4.deinit(allocator);

    try graph4.addEdge(allocator, "A", 1, "B", 1, 1);
    try graph4.addEdge(allocator, "B", 1, "A", 1, 1);
    try graph4.addEdge(allocator, "B", 1, "C", 1, 2);
    try graph4.addEdge(allocator, "C", 1, "B", 1, 1);
    try graph4.addEdge(allocator, "C", 1, "D", 1, 5);
    try graph4.addEdge(allocator, "D", 1, "E", 1, 4);
    try graph4.addEdge(allocator, "B", 1, "E", 1, 1);
    try graph4.addEdge(allocator, "J", 1, "K", 1, 1);
    try graph4.addEdge(allocator, "M", 1, "N", 1, 1);

    var res5 = try graph4.tarjan(allocator);
    defer res5.deinit(allocator);

    for (res5.items) |*n| {
        n.deinit(allocator);
    }
}

test "basic bellman ford" {
    const allocator = std.testing.allocator;
    var graph: Graph(i64, void, f64) = .empty;
    defer graph.deinit(allocator);

    try graph.addEdge(allocator, 1, {}, 2, {}, 6);
    try graph.addEdge(allocator, 1, {}, 3, {}, 4);
    try graph.addEdge(allocator, 1, {}, 4, {}, 5);
    try graph.addEdge(allocator, 2, {}, 5, {}, -1);
    try graph.addEdge(allocator, 3, {}, 2, {}, -2);
    try graph.addEdge(allocator, 3, {}, 5, {}, 3);
    try graph.addEdge(allocator, 4, {}, 3, {}, -2);
    try graph.addEdge(allocator, 4, {}, 6, {}, -1);
    try graph.addEdge(allocator, 5, {}, 6, {}, 3);

    var res5 = try graph.bellmanFord(allocator, 1);
    defer res5.deinit(allocator);

    var path = try res5.pathTo(allocator, 2);
    defer path.deinit(allocator);
}

test "basic moore bellman ford" {
    const allocator = std.testing.allocator;
    var graph: Graph(i64, void, f64) = .empty;
    defer graph.deinit(allocator);

    try graph.addEdge(allocator, 1, {}, 2, {}, 6);
    try graph.addEdge(allocator, 1, {}, 3, {}, 4);
    try graph.addEdge(allocator, 1, {}, 4, {}, 5);
    try graph.addEdge(allocator, 2, {}, 5, {}, -1);
    try graph.addEdge(allocator, 3, {}, 2, {}, -2);
    try graph.addEdge(allocator, 3, {}, 5, {}, 3);
    try graph.addEdge(allocator, 4, {}, 3, {}, -2);
    try graph.addEdge(allocator, 4, {}, 6, {}, -1);
    try graph.addEdge(allocator, 5, {}, 6, {}, 3);

    var res5 = try graph.mooreBellmanFord(allocator, 1);
    defer res5.deinit(allocator);

    var path = try res5.pathTo(allocator, 2);
    defer path.deinit(allocator);
}

test "basic floyd warshall" {
    const allocator = std.testing.allocator;
    var graph: Graph(i64, void, f64) = .empty;
    defer graph.deinit(allocator);

    try graph.addEdge(allocator, 1, {}, 4, {}, 10);
    try graph.addEdge(allocator, 1, {}, 2, {}, 5);
    try graph.addEdge(allocator, 2, {}, 3, {}, 3);
    try graph.addEdge(allocator, 3, {}, 4, {}, 1);

    var paths = try graph.floydWarshall(allocator);
    defer paths.deinit(allocator);

    var prng = std.Random.DefaultPrng.init(std.testing.random_seed);
    const rand = prng.random();

    var path = try paths.between(allocator, rand, 1, 3);
    defer path.deinit(allocator);
}

test "basic johnson" {
    const allocator = std.testing.allocator;
    var graph: Graph(i64, void, f64) = .empty;
    defer graph.deinit(allocator);

    try graph.addEdge(allocator, 1, {}, 2, {}, 6);
    try graph.addEdge(allocator, 1, {}, 3, {}, 4);
    try graph.addEdge(allocator, 1, {}, 4, {}, 5);
    try graph.addEdge(allocator, 2, {}, 5, {}, -1);
    try graph.addEdge(allocator, 3, {}, 2, {}, -2);
    try graph.addEdge(allocator, 3, {}, 5, {}, 3);
    try graph.addEdge(allocator, 4, {}, 3, {}, -2);
    try graph.addEdge(allocator, 4, {}, 6, {}, -1);
    try graph.addEdge(allocator, 5, {}, 6, {}, 3);

    var prng = std.Random.DefaultPrng.init(std.testing.random_seed);
    const rand = prng.random();

    var paths = try graph.johnsonAllPaths(allocator, rand);
    defer paths.deinit(allocator);

    var path = try paths.between(allocator, rand, 3, 6);
    defer path.deinit(allocator);

    var all_paths = try paths.allBetween(allocator, 1, 6);
    defer all_paths.deinit(allocator);
}

test {
    _ = @import("linear_fifo.zig");
    // std.testing.refAllDecls(@This());
}
