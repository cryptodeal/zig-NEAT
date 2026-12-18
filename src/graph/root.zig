//! Graph data structure.

const std = @import("std");
const neat_log = @import("../log.zig");
const utils = @import("utils.zig");
const paths_helpers = @import("paths.zig");

const getInfValue = utils.getInfValue;

const Shortest = paths_helpers.Shortest;
const AllShortest = paths_helpers.AllShortest;

/// Error values for `Graph` operations.
pub const GraphError = error{
    VertexNotFound,
    EdgeNotFound,
    NegativeWeightCycle,
    /// A shortest-path algorithm that requires non-negative edge weights (Dijkstra) met a
    /// negative one.
    NegativePathWeight,
    /// `topoSort` was given a graph with a cycle, which has no topological order.
    CycleDetected,
};

/// GraphNode represents a node in the Graph structure.
pub fn GraphNode(comptime IdType: type, comptime DType: type) type {
    return struct {
        const Self = @This();
        /// The node's id.
        id: IdType,
        /// The data stored in the node.
        data: DType,
        /// Position of the node in the dense node storage of the `Graph` that owns it
        /// (`Graph.nodes` and `Graph.edges`); maintained by the `Graph`.
        index: usize = 0,

        /// Initializes a new node with id `n` and data `d`.
        pub fn init(n: IdType, d: DType) Self {
            return .{ .id = n, .data = d };
        }
    };
}

/// Graph data structure.
///
/// Every vertex gets a dense index (`Node.index`) on insertion: the algorithms keep their
/// per-vertex state (visited flags, distances, predecessors, ...) in slices indexed by it
/// rather than in hash maps keyed by vertex id, and the outgoing edges of each vertex are
/// stored by value in `edges`, at the vertex's index. `vertices` maps ids to nodes; the
/// algorithms that visit every vertex iterate it, so their result order is that of the map.
pub fn Graph(comptime IdType: type, comptime DType: type, comptime WeightType: type) type {
    const inf_val = getInfValue(WeightType);

    return struct {
        /// The type of the map of a Graph's vertices by id.
        pub const VerticesMap = if (IdType == []const u8) std.StringHashMapUnmanaged(*Node) else std.AutoHashMapUnmanaged(IdType, *Node);

        /// Shortest-path tree created by the `dijkstraAllPaths`, `floydWarshall` or `johnsonAllPaths`
        /// all-pairs shortest paths functions.
        pub const AllShortestPaths = AllShortest(IdType, WeightType, Node);
        /// Shortest-path tree created by the `mooreBellmanFord`, `bellmanFord`, `dijkstraShortestPath`,
        /// or AStar (not yet implemented) single-source shortest path functions.
        pub const ShortestPaths = Shortest(WeightType, IdType, Node);

        /// The number of Vertices (`Node`s) in the `Graph`.
        N: usize,
        /// The number of DFS trees minus one, as set by `topoSort` (0 until then).
        connected: usize,
        /// The root Vertex (`Node`) of the Graph.
        root: ?*Node,
        /// Hashmap of all Vertices (`Node`s) in the Graph.
        vertices: VerticesMap,
        /// All Vertices (`Node`s) in the Graph, indexed by `Node.index`.
        nodes: std.ArrayList(*Node),
        /// The outgoing connections (`Edge`s) of every Vertex, indexed by `Node.index`.
        edges: std.ArrayList(std.ArrayList(Edge)),

        const Self = @This();

        /// Holds data for a given `Graph` Node.
        pub const Node = GraphNode(IdType, DType);

        /// An empty `Graph`.
        pub const empty: Self = .{
            .N = 0,
            .connected = 0,
            .root = null,
            .vertices = .empty,
            .nodes = .empty,
            .edges = .empty,
        };

        /// Holds data for a given `Graph` Edge.
        pub const Edge = struct {
            /// The node the edge leads to.
            node: *Node,
            /// The edge's weight.
            weight: WeightType,

            /// Returns an Edge to the node `n1` with the weight `w`.
            pub fn init(n1: *const Node, w: WeightType) Edge {
                return .{ .node = n1, .weight = w };
            }

            /// Initializes a new Edge by copying from existing instance.
            pub fn clone(self: *const Edge, allocator: std.mem.Allocator) !*Edge {
                const cloned: *Edge = try allocator.create(Edge);
                cloned.* = .{
                    .node = self.node,
                    .weight = self.weight,
                };
                return cloned;
            }
        };

        /// Initializes a new `Graph`, copying from existing instance. The copy owns new copies
        /// of all `Node`s and `Edge`s (and iterates its vertices in the same order).
        pub fn clone(self: *const Self, allocator: std.mem.Allocator) !Self {
            var cloned: Self = .empty;
            errdefer cloned.deinit(allocator);
            try cloned.nodes.ensureTotalCapacityPrecise(allocator, self.nodes.items.len);
            try cloned.edges.ensureTotalCapacityPrecise(allocator, self.nodes.items.len);
            for (self.nodes.items) |node| {
                const copy = try allocator.create(Node);
                copy.* = node.*;
                cloned.nodes.appendAssumeCapacity(copy);
            }
            for (self.edges.items) |list| {
                var copy: std.ArrayList(Edge) = .empty;
                errdefer copy.deinit(allocator);
                try copy.ensureTotalCapacityPrecise(allocator, list.items.len);
                for (list.items) |e| copy.appendAssumeCapacity(.{ .node = cloned.nodes.items[e.node.index], .weight = e.weight });
                cloned.edges.appendAssumeCapacity(copy);
            }
            // cloning the map keeps its layout, hence its iteration order
            cloned.vertices = try self.vertices.clone(allocator);
            var it = cloned.vertices.valueIterator();
            while (it.next()) |v| v.* = cloned.nodes.items[v.*.index];
            cloned.N = self.N;
            cloned.connected = self.connected;
            cloned.root = if (self.root) |r| cloned.nodes.items[r.index] else null;
            return cloned;
        }

        /// Frees the Graph's nodes and edges, and resets it to `empty`.
        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            for (self.edges.items) |*list| list.deinit(allocator);
            self.edges.deinit(allocator);
            for (self.nodes.items) |node| allocator.destroy(node);
            self.nodes.deinit(allocator);
            self.vertices.deinit(allocator);
            self.* = .empty;
        }

        /// Returns the `Node` with id `n`, adding it (with data `d`) if not yet in the `Graph`.
        fn getOrAddVertex(self: *Self, allocator: std.mem.Allocator, n: IdType, d: DType) !*Node {
            const entry = try self.vertices.getOrPut(allocator, n);
            if (entry.found_existing) return entry.value_ptr.*;
            errdefer self.vertices.removeByPtr(entry.key_ptr);
            try self.nodes.ensureUnusedCapacity(allocator, 1);
            try self.edges.ensureUnusedCapacity(allocator, 1);
            const node = try allocator.create(Node);
            node.* = .{ .id = n, .data = d, .index = self.nodes.items.len };
            entry.value_ptr.* = node;
            self.nodes.appendAssumeCapacity(node);
            self.edges.appendAssumeCapacity(.empty);
            if (self.N == 0) self.root = node;
            self.N += 1;
            return node;
        }

        /// Add a Vertex (`Node`) to the `Graph`.
        pub fn addVertex(self: *Self, allocator: std.mem.Allocator, n: IdType, d: DType) !void {
            _ = try self.getOrAddVertex(allocator, n, d);
        }

        /// Remove a Vertex (`Node`) from the `Graph`, with its outgoing edges and the edges of
        /// other vertices that point to it. If it was the `root`, the root becomes the vertex
        /// with dense index 0 (or null when the `Graph` is left empty).
        pub fn removeVertex(self: *Self, allocator: std.mem.Allocator, n: IdType) ?DType {
            const kv = self.vertices.fetchRemove(n) orelse return null;
            const node = kv.value;
            const idx = node.index;
            self.edges.items[idx].deinit(allocator);
            _ = self.edges.swapRemove(idx);
            _ = self.nodes.swapRemove(idx);
            // the last vertex was moved into the freed slot (its edge list with it)
            if (idx < self.nodes.items.len) self.nodes.items[idx].index = idx;
            // drop the edges pointing to the removed vertex, keeping the others in order
            for (self.edges.items) |*list| {
                var kept: usize = 0;
                for (list.items) |e| if (e.node != node) {
                    list.items[kept] = e;
                    kept += 1;
                };
                list.shrinkRetainingCapacity(kept);
            }
            if (self.root == node) self.root = if (self.nodes.items.len > 0) self.nodes.items[0] else null;
            const node_data = node.data;
            allocator.destroy(node);
            self.N -= 1;
            return node_data;
        }

        /// Add an `Edge` to the `Graph` between the two specified Vertices (`Node`s).
        pub fn addEdge(self: *Self, allocator: std.mem.Allocator, n1: IdType, d1: DType, n2: IdType, d2: DType, w: WeightType) !void {
            const node1 = try self.getOrAddVertex(allocator, n1, d1);
            const node2 = try self.getOrAddVertex(allocator, n2, d2);
            try self.edges.items[node1.index].append(allocator, .{ .node = node2, .weight = w });
        }

        /// Returns the outgoing edges of `node`.
        pub fn edgesFrom(self: *const Self, node: *const Node) []Edge {
            return self.edges.items[node.index].items;
        }

        /// Print `Graph` to stdout.
        pub fn print(self: *const Self) void {
            neat_log.debug("\r\n", .{});
            neat_log.debug("Size: {d}\r\n", .{self.N});
            neat_log.debug("\r\n", .{});
            neat_log.debug("Root: {any}\r\n", .{self.root});
            neat_log.debug("\r\n", .{});
            neat_log.debug("Vertices:\r\n", .{});
            var vertices_it = self.vertices.iterator();
            while (vertices_it.next()) |entry| {
                neat_log.debug("\r\n{any}\r\n", .{entry.key_ptr.*});
            }
            neat_log.debug("\r\n", .{});
            neat_log.debug("Graph:\r\n", .{});
            for (self.nodes.items) |node| {
                neat_log.debug("\r\nConnections: {any}  =>", .{node});
                for (self.edgesFrom(node)) |v| {
                    neat_log.debug("  {any}  =>", .{v});
                }
                neat_log.debug("|| \r\n", .{});
            }
            neat_log.debug("\r\n", .{});
        }

        /// Allocates a slice of `len` items, all set to `value`.
        fn allocFilled(allocator: std.mem.Allocator, comptime T: type, len: usize, value: T) ![]T {
            const slice = try allocator.alloc(T, len);
            @memset(slice, value);
            return slice;
        }

        /// DFS colors used by `topoSort`.
        const TopoColor = enum(u8) { white, grey, black };

        fn topoDriver(self: *const Self, node: *Node, color: []TopoColor, stack: *std.ArrayList(*Node)) GraphError!void {
            // Grey: the vertex is on the current DFS path.
            color[node.index] = .grey;
            for (self.edgesFrom(node)) |n| {
                // a self loop does not make the graph unorderable
                if (n.node == node) continue;
                switch (color[n.node.index]) {
                    .white => try self.topoDriver(n.node, color, stack),
                    // reached a vertex of the current DFS path again: the graph has a cycle
                    .grey => return GraphError.CycleDetected,
                    .black => {},
                }
            }
            // Black: the vertex and everything reachable from it are done.
            color[node.index] = .black;
            stack.appendAssumeCapacity(node);
        }

        /// Returns the `Node`s in reverse topological order: each node appears after all the nodes it points to (DFS
        /// post-order). Returns `error.CycleDetected` if the graph has a cycle (self loops are ignored). On success,
        /// sets `connected` to the number of DFS trees minus one (0 for an empty graph).
        pub fn topoSort(self: *Self, allocator: std.mem.Allocator) !std.ArrayList(*Node) {
            const color = try allocFilled(allocator, TopoColor, self.nodes.items.len, .white);
            defer allocator.free(color);

            // every node is added at most once
            var result: std.ArrayList(*Node) = try .initCapacity(allocator, self.nodes.items.len);
            errdefer result.deinit(allocator);

            var trees: usize = 0;
            var vertices_it = self.vertices.valueIterator();
            while (vertices_it.next()) |node| {
                if (color[node.*.index] == .white) {
                    try self.topoDriver(node.*, color, &result);
                    trees += 1;
                }
            }
            self.connected = trees -| 1;
            return result;
        }

        /// Depth First Search (DFS) implements stateful depth-first `Graph` traversal.
        pub fn dfs(self: *const Self, allocator: std.mem.Allocator) !std.ArrayList(*Node) {
            // Initially, color all the nodes 0, to mark them unvisited.
            const visited = try allocFilled(allocator, bool, self.nodes.items.len, false);
            defer allocator.free(visited);

            // every node is added at most once
            var result: std.ArrayList(*Node) = try .initCapacity(allocator, self.nodes.items.len);
            errdefer result.deinit(allocator);

            // every node is pushed at most once, after the root
            const root = self.root orelse return result;
            var stack: std.ArrayList(*Node) = try .initCapacity(allocator, self.nodes.items.len + 1);
            defer stack.deinit(allocator);
            stack.appendAssumeCapacity(root);
            while (stack.pop()) |current| {
                for (self.edgesFrom(current)) |n| if (!visited[n.node.index]) {
                    stack.appendAssumeCapacity(n.node);
                    visited[n.node.index] = true;
                    result.appendAssumeCapacity(n.node);
                };
            }
            return result;
        }

        /// Breadth First Search (BFS) implements stateful breadth-first `Graph` traversal.
        pub fn bfs(self: *const Self, allocator: std.mem.Allocator) !std.ArrayList(*Node) {
            // Initially, color all the nodes 0, to mark them unvisited.
            const visited = try allocFilled(allocator, bool, self.nodes.items.len, false);
            defer allocator.free(visited);

            // every node is added at most once
            var result: std.ArrayList(*Node) = try .initCapacity(allocator, self.nodes.items.len);
            errdefer result.deinit(allocator);

            // every node is enqueued at most once, after the root, so the queue never wraps
            const root = self.root orelse return result;
            const queue = try allocator.alloc(*Node, self.nodes.items.len + 1);
            defer allocator.free(queue);
            queue[0] = root;
            var head: usize = 0;
            var tail: usize = 1;

            while (head < tail) {
                const current: *Node = queue[head];
                head += 1;
                for (self.edgesFrom(current)) |n| if (!visited[n.node.index]) {
                    queue[tail] = n.node;
                    tail += 1;
                    visited[n.node.index] = true;
                    result.appendAssumeCapacity(n.node);
                };
            }
            return result;
        }

        /// Priority queue element: a vertex (dense or path index) and its distance.
        const Element = struct { idx: usize, distance: WeightType };

        fn minCompare(_: void, a: Element, b: Element) std.math.Order {
            return std.math.order(a.distance, b.distance);
        }

        /// `a + b`, saturating for integer weights (so that adding to a large distance cannot
        /// overflow; a saturated sum never compares below a real distance).
        inline fn addWeight(a: WeightType, b: WeightType) WeightType {
            return if (@typeInfo(WeightType) == .float) a + b else a +| b;
        }

        inline fn isNegative(w: WeightType) bool {
            return switch (@typeInfo(WeightType)) {
                .float => w < 0,
                .int => |info| if (info.signedness == .signed) w < 0 else false,
                else => @compileError("unsupported WeightType"),
            };
        }

        /// Returns a shortest-path tree for a shortest path from `src` to all nodes in the graph. Unreachable nodes are
        /// at the "infinite" distance (`utils.getInfValue`). It requires non-negative weights: returns
        /// `error.NegativePathWeight` if it meets a negative edge.
        // gonum's `DijkstraFrom` panics on a negative weight instead of returning an error.
        pub fn dijkstraShortestPath(self: *const Self, allocator: std.mem.Allocator, src: IdType) !*ShortestPaths {
            const source = self.vertices.get(src) orelse return error.VertexNotFound;
            const n_nodes = self.nodes.items.len;

            // Lazy deletion: a vertex is pushed again whenever its distance improves, and the
            // stale (longer) entries left in the queue are skipped when popped.
            var pq: std.PriorityQueue(Element, void, minCompare) = .empty;
            defer pq.deinit(allocator);
            try pq.ensureTotalCapacity(allocator, n_nodes);

            const visited = try allocFilled(allocator, bool, n_nodes, false);
            defer allocator.free(visited);

            const distances = try allocFilled(allocator, WeightType, n_nodes, inf_val);
            errdefer allocator.free(distances);
            const prev = try allocFilled(allocator, ?*Node, n_nodes, null);
            errdefer allocator.free(prev);

            distances[source.index] = 0;
            try pq.push(allocator, .{ .idx = source.index, .distance = 0 });

            while (pq.pop()) |current| {
                if (visited[current.idx]) continue;
                visited[current.idx] = true;
                const current_ptr = self.nodes.items[current.idx];
                for (self.edgesFrom(current_ptr)) |n| {
                    if (isNegative(n.weight)) {
                        neat_log.debug("dijkstra: negative edge weight\n", .{});
                        return GraphError.NegativePathWeight;
                    }
                    // Shortest way to reach the neighbor is through the current node: update
                    // its distance from source and its predecessor, and queue it again.
                    const n_idx = n.node.index;
                    const n_dist = addWeight(current.distance, n.weight);
                    if (n_dist < distances[n_idx]) {
                        distances[n_idx] = n_dist;
                        prev[n_idx] = current_ptr;
                        try pq.push(allocator, .{ .idx = n_idx, .distance = n_dist });
                    }
                }
            }

            return ShortestPaths.init(allocator, source, distances, prev, self.vertices);
        }

        fn tarjanDriver(self: *const Self, allocator: std.mem.Allocator, current: *Node, globalIndexCounter: *i32, index: []i32, low: []i32, on_stack: []bool, stack: *std.ArrayList(*Node), result: *std.ArrayList(std.ArrayList(*Node))) !void {
            // Set the indices for the current recursion, increment the global index, mark the index
            // for the node, mark low, and append the node to the recursion stack.
            const ci = current.index;
            index[ci] = globalIndexCounter.*;
            low[ci] = globalIndexCounter.*;
            stack.appendAssumeCapacity(current);
            on_stack[ci] = true;
            globalIndexCounter.* += 1;

            for (self.edgesFrom(current)) |n| {
                const ni = n.node.index;
                if (index[ni] < 0) {
                    try self.tarjanDriver(allocator, n.node, globalIndexCounter, index, low, on_stack, stack, result);
                    // Update the low index after the recursion, set low index to the min of
                    // prev and current recursive calls.
                    low[ci] = @min(low[ci], low[ni]);
                } else if (on_stack[ci]) {
                    // Update the low index after the recursion, set low index to the min of
                    // prev and current recursive calls.
                    // IMP: notice that 'index' is being used here, not low.
                    low[ci] = @min(low[ci], index[ni]);
                }
            }

            if (low[ci] == index[ci]) {
                var scc: std.ArrayList(*Node) = .empty;
                errdefer scc.deinit(allocator);
                while (true) {
                    const successor: *Node = stack.pop().?;
                    on_stack[successor.index] = false;
                    try scc.append(allocator, successor);
                    if (successor == current) {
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
        pub fn tarjan(self: *const Self, allocator: std.mem.Allocator) !std.ArrayList(std.ArrayList(*Node)) {
            const n_nodes = self.nodes.items.len;
            var result: std.ArrayList(std.ArrayList(*Node)) = .empty;
            errdefer {
                for (result.items) |*scc| scc.deinit(allocator);
                result.deinit(allocator);
            }
            var globalIndexCounter: i32 = 0;

            var stack: std.ArrayList(*Node) = try .initCapacity(allocator, n_nodes);
            defer stack.deinit(allocator);

            // a negative index marks a vertex not visited yet
            const index = try allocFilled(allocator, i32, n_nodes, -1);
            defer allocator.free(index);
            const low = try allocFilled(allocator, i32, n_nodes, -1);
            defer allocator.free(low);
            const on_stack = try allocFilled(allocator, bool, n_nodes, false);
            defer allocator.free(on_stack);

            var vertices_it = self.vertices.valueIterator();
            while (vertices_it.next()) |node| if (index[node.*.index] < 0) {
                try self.tarjanDriver(allocator, node.*, &globalIndexCounter, index, low, on_stack, &stack, &result);
            };
            return result;
        }

        /// Returns a shortest-path tree for shortest paths in the graph.
        pub fn dijkstraAllPaths(self: *const Self, allocator: std.mem.Allocator, paths: *const AllShortestPaths, adjust_by: *const ShortestPaths) !void {
            const h = try allocator.alloc(WeightType, paths.nodes.len);
            defer allocator.free(h);
            for (paths.nodes, h) |node, *hv| hv.* = adjust_by.weightTo(node.id);
            return self.dijkstraAllPathsAdjusted(allocator, paths, h);
        }

        /// `dijkstraAllPaths` with the potential of every node of `paths` given in `h`
        /// (indexed like `paths.nodes`).
        fn dijkstraAllPathsAdjusted(self: *const Self, allocator: std.mem.Allocator, paths: *AllShortestPaths, h: []const WeightType) !void {
            // position of each graph node in `paths.nodes`
            const pos = try allocator.alloc(usize, self.nodes.items.len);
            defer allocator.free(pos);
            for (paths.nodes, 0..) |node, p| pos[node.index] = p;

            var pq: std.PriorityQueue(Element, void, minCompare) = .empty;
            defer pq.deinit(allocator);

            for (0..paths.nodes.len) |i| {
                const dist_i = paths.dist[i];
                pq.clearRetainingCapacity();
                try pq.push(allocator, .{ .idx = i, .distance = 0 });
                while (pq.pop()) |mid| {
                    const k = mid.idx;
                    if (mid.distance < dist_i[k]) {
                        dist_i[k] = mid.distance;
                    } else if (mid.distance > dist_i[k]) {
                        // stale entry: `k` was already settled with a shorter distance, and
                        // relaxing its edges again would change nothing
                        continue;
                    }
                    for (self.edgesFrom(paths.nodes[k])) |e| {
                        const j = pos[e.node.index];
                        const w = e.weight + h[k] - h[j];
                        if (w < 0) {
                            neat_log.debug("dijkstra: negative edge weight\n", .{});
                            return error.NegativePathWeight;
                        }
                        const joint = dist_i[k] + w;
                        if (joint < dist_i[j]) {
                            try pq.push(allocator, .{ .idx = j, .distance = joint });
                            try paths.setSingle(allocator, i, j, joint, k);
                        } else if (joint == dist_i[j]) {
                            try paths.add(allocator, i, j, &.{k});
                        }
                    }
                }
            }
        }

        /// Returns a shortest-path tree for shortest paths in the graph.
        pub fn johnsonAllPaths(self: *const Self, allocator: std.mem.Allocator, rand: std.Random) !*AllShortestPaths {
            var paths = try self.initAllShortest(allocator, false);
            errdefer paths.deinit(allocator);

            // Johnson's algorithm adds a node `q` with a zero weight edge to every node and runs
            // Bellman-Ford from it. Here `q` is virtual (the graph is not modified), but a random
            // id not already in the graph is still drawn for it, so that `rand` is consumed
            // exactly as when `q` was added to the graph.
            if (IdType == []const u8) {
                var id_buffer: [16]u8 = undefined;
                while (true) {
                    rand.bytes(&id_buffer);
                    if (paths.index_of.get(&id_buffer) == null) break;
                }
            } else {
                var sign: IdType = -1;
                while (true) {
                    const q: IdType = sign *% rand.int(IdType);
                    sign *= -1;
                    if (paths.index_of.get(q) == null) break;
                }
            }

            // Bellman-Ford from `q`: relaxing the edges of `q` sets every distance to 0 and
            // enqueues every node, in `paths.nodes` order.
            const n_nodes = self.nodes.items.len;
            const h_dense = try allocFilled(allocator, WeightType, n_nodes, 0);
            defer allocator.free(h_dense);
            const initial = try allocator.alloc(usize, paths.nodes.len);
            defer allocator.free(initial);
            for (paths.nodes, initial) |node, *idx| idx.* = node.index;
            // the graph with `q` has one vertex more
            try self.relaxFifo(allocator, h_dense, null, initial, n_nodes + 1);
            try self.checkNegativeCycle(h_dense);

            const h = try allocator.alloc(WeightType, paths.nodes.len);
            defer allocator.free(h);
            for (paths.nodes, h) |node, *hv| hv.* = h_dense[node.index];

            try self.dijkstraAllPathsAdjusted(allocator, paths, h);
            for (paths.dist, h, 0..) |row, hu, i| {
                for (row, h, 0..) |*d, hv, j| if (i != j) {
                    d.* = d.* - hu + hv;
                };
            }

            return paths;
        }

        /// Creates the all-pairs shortest-path tree, with the graph's nodes in `vertices` order.
        fn initAllShortest(self: *const Self, allocator: std.mem.Allocator, forward: bool) !*AllShortestPaths {
            var paths = try AllShortestPaths.init(allocator, self.N, forward);
            errdefer paths.deinit(allocator);
            try paths.index_of.ensureTotalCapacity(allocator, @intCast(self.N));
            var idx: usize = 0;
            var vertices_it = self.vertices.valueIterator();
            while (vertices_it.next()) |node| : (idx += 1) {
                paths.index_of.putAssumeCapacity(node.*.id, idx);
                paths.nodes[idx] = node.*;
            }
            return paths;
        }

        /// Returns a shortest-path tree for the graph.
        ///
        /// Requires a floating-point `WeightType`: unreachable pairs are kept at `inf` and
        /// recognized with `std.math.isInf`, which integer weights cannot express. Calling it
        /// on a graph with integer weights is a compile error (only when it is called: the
        /// check is in the function body, which Zig analyzes lazily).
        pub fn floydWarshall(self: *const Self, allocator: std.mem.Allocator) !*AllShortestPaths {
            comptime if (@typeInfo(WeightType) != .float) @compileError(
                "floydWarshall requires a floating-point weight type (f16/f32/f64); got '" ++
                    @typeName(WeightType) ++
                    "'. It uses std.math.inf/isInf to represent unreachable pairs, which integer " ++
                    "weights cannot express. Use bellmanFord, johnsonAllPaths or dijkstraAllPaths " ++
                    "for integer-weighted graphs.",
            );
            var paths = try self.initAllShortest(allocator, true);
            errdefer paths.deinit(allocator);
            const n = paths.nodes.len;

            const pos = try allocator.alloc(usize, self.nodes.items.len);
            defer allocator.free(pos);
            for (paths.nodes, 0..) |node, p| pos[node.index] = p;

            for (paths.nodes, 0..) |node, i| {
                paths.dist[i][i] = 0;
                for (self.edgesFrom(node)) |e| {
                    const j = pos[e.node.index];
                    try paths.setSingle(allocator, i, j, e.weight, j);
                }
            }

            for (0..n) |k| {
                const dist_k = paths.dist[k];
                for (0..n) |i| {
                    const dist_i = paths.dist[i];
                    const ik = dist_i[k];
                    // `inf + x` is `inf` (or NaN), which neither improves nor ties any distance
                    if (ik == inf_val) continue;
                    for (0..n) |j| {
                        const ij = dist_i[j];
                        const joint = ik + dist_k[j];
                        if (ij > joint) {
                            try paths.setCopy(allocator, i, j, joint, i, k);
                        } else if (ij - joint == 0) {
                            try paths.addFrom(allocator, i, j, i, k);
                        }
                    }
                }
            }

            var ok = true;
            for (0..n) |i| if (paths.dist[i][i] < 0) {
                ok = false;
                break;
            };

            if (!ok) {
                for (0..n) |i| {
                    for (0..n) |j| {
                        for (0..n) |k| {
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

        /// Bellman-Ford with a FIFO queue of the vertices to relax (only the vertices whose
        /// distance changed need to be relaxed again). `dist` and `prev` are indexed by
        /// `Node.index`; `initial` holds the vertices to relax first, in order. In a graph
        /// without negative cycles a vertex is enqueued at most once per pass, so at most
        /// `num_vertices` times: more than that means there is a negative cycle.
        fn relaxFifo(self: *const Self, allocator: std.mem.Allocator, dist: []WeightType, prev: ?[]?*Node, initial: []const usize, num_vertices: usize) !void {
            const n_nodes = self.nodes.items.len;
            // a vertex is never in the queue twice, so the queue holds at most `n_nodes` vertices
            const queue = try allocator.alloc(usize, n_nodes);
            defer allocator.free(queue);
            const in_queue = try allocFilled(allocator, bool, n_nodes, false);
            defer allocator.free(in_queue);
            const enqueued = try allocFilled(allocator, usize, n_nodes, 0);
            defer allocator.free(enqueued);

            var head: usize = 0;
            var count: usize = 0;
            for (initial) |idx| {
                if (in_queue[idx]) continue;
                in_queue[idx] = true;
                enqueued[idx] += 1;
                queue[(head + count) % n_nodes] = idx;
                count += 1;
            }

            while (count > 0) {
                const u = queue[head];
                head = (head + 1) % n_nodes;
                count -= 1;
                in_queue[u] = false;

                const u_node = self.nodes.items[u];
                const source_dist = dist[u];
                for (self.edgesFrom(u_node)) |e| {
                    const v = e.node.index;
                    if (source_dist + e.weight < dist[v]) {
                        dist[v] = source_dist + e.weight;
                        if (prev) |p| p[v] = u_node;
                        if (!in_queue[v]) {
                            enqueued[v] += 1;
                            if (enqueued[v] > num_vertices) {
                                neat_log.debug("Graph contains negative weight cycle\n", .{});
                                return GraphError.NegativeWeightCycle;
                            }
                            in_queue[v] = true;
                            queue[(head + count) % n_nodes] = v;
                            count += 1;
                        }
                    }
                }
            }
        }

        /// Returns `error.NegativeWeightCycle` if any edge can still be relaxed.
        fn checkNegativeCycle(self: *const Self, dist: []const WeightType) !void {
            for (self.edges.items, 0..) |list, u| {
                const source_dist = dist[u];
                for (list.items) |e| {
                    if (source_dist + e.weight < dist[e.node.index]) {
                        neat_log.debug("Graph contains negative weight cycle\n", .{});
                        return GraphError.NegativeWeightCycle;
                    }
                }
            }
        }

        /// Returns a shortest-path tree for a shortest path from `src` to all nodes in the graph;
        /// if negative cycle exists in the graph, returns an error. This is optimized compared to `bellmanFord` as
        /// it exits early if no change is observed during main loop of algorithm.
        pub fn mooreBellmanFord(self: *const Self, allocator: std.mem.Allocator, src: IdType) !*ShortestPaths {
            const source = self.vertices.get(src) orelse return error.VertexNotFound;
            const n_nodes = self.nodes.items.len;

            // Initially, all the nodes are at a distance of infinity, except `src`.
            const distances = try allocFilled(allocator, WeightType, n_nodes, inf_val);
            errdefer allocator.free(distances);
            const prev = try allocFilled(allocator, ?*Node, n_nodes, null);
            errdefer allocator.free(prev);
            distances[source.index] = 0;

            try self.relaxFifo(allocator, distances, prev, &.{source.index}, n_nodes);
            try self.checkNegativeCycle(distances);

            return .init(allocator, source, distances, prev, self.vertices);
        }

        /// Returns a shortest-path tree for a shortest path from `src` to all nodes in the graph;
        /// if negative cycle exists in the graph, returns an error.
        pub fn bellmanFord(self: *const Self, allocator: std.mem.Allocator, src: IdType) !*ShortestPaths {
            const source = self.vertices.get(src) orelse return error.VertexNotFound;
            const n_nodes = self.nodes.items.len;

            // Initially, all the nodes are at a distance of infinity, except `src`.
            const distances = try allocFilled(allocator, WeightType, n_nodes, inf_val);
            errdefer allocator.free(distances);
            const prev = try allocFilled(allocator, ?*Node, n_nodes, null);
            errdefer allocator.free(prev);
            distances[source.index] = 0;

            // repeat N - 1 times (stopping early once a pass changes nothing, since every
            // following pass would then change nothing either)
            var i: usize = 0;
            while (i < self.N - 1) : (i += 1) {
                var changed = false;
                for (self.edges.items, self.nodes.items) |list, node| {
                    const source_dist = distances[node.index];
                    for (list.items) |e| {
                        if (source_dist + e.weight < distances[e.node.index]) {
                            distances[e.node.index] = source_dist + e.weight;
                            prev[e.node.index] = node;
                            changed = true;
                        }
                    }
                }
                if (!changed) break;
            }

            // check for negative cycles
            try self.checkNegativeCycle(distances);

            return .init(allocator, source, distances, prev, self.vertices);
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

    // 1 -> 2 -> 3 -> 1 is a cycle
    try std.testing.expectError(error.CycleDetected, graph.topoSort(allocator));
}

test "graph toposort order" {
    const allocator = std.testing.allocator;
    var graph: Graph(i64, void, f64) = .empty;
    defer graph.deinit(allocator);

    try graph.addEdge(allocator, 1, {}, 2, {}, 1);
    try graph.addEdge(allocator, 1, {}, 3, {}, 1);
    try graph.addEdge(allocator, 2, {}, 4, {}, 1);
    try graph.addEdge(allocator, 3, {}, 4, {}, 1);
    try graph.addEdge(allocator, 4, {}, 4, {}, 1); // self loops are ignored
    try graph.addEdge(allocator, 5, {}, 6, {}, 1);

    var res = try graph.topoSort(allocator);
    defer res.deinit(allocator);
    try std.testing.expectEqual(6, res.items.len);
    // reverse topological order: every node comes after the nodes it points to
    var pos: [7]usize = undefined;
    for (res.items, 0..) |node, i| pos[@intCast(node.id)] = i;
    for (graph.nodes.items) |node| {
        for (graph.edgesFrom(node)) |e| if (e.node != node) {
            try std.testing.expect(pos[@intCast(e.node.id)] < pos[@intCast(node.id)]);
        };
    }
    // two DFS trees at most ({1, 2, 3, 4} and {5, 6}), depending on the visiting order
    try std.testing.expect(graph.connected <= 2);

    // calling it again does not accumulate `connected`
    const connected = graph.connected;
    var res2 = try graph.topoSort(allocator);
    defer res2.deinit(allocator);
    try std.testing.expectEqual(connected, graph.connected);
}

test "graph toposort cycle without back edge to the start" {
    const allocator = std.testing.allocator;
    var graph: Graph(i64, void, f64) = .empty;
    defer graph.deinit(allocator);

    // 2 -> 3 -> 4 -> 2 is reachable from 1, but 1 itself is not on it
    try graph.addEdge(allocator, 1, {}, 2, {}, 1);
    try graph.addEdge(allocator, 2, {}, 3, {}, 1);
    try graph.addEdge(allocator, 3, {}, 4, {}, 1);
    try graph.addEdge(allocator, 4, {}, 2, {}, 1);
    try std.testing.expectError(error.CycleDetected, graph.topoSort(allocator));
}

test "graph toposort empty graph" {
    const allocator = std.testing.allocator;
    var graph: Graph(i64, void, f64) = .empty;
    defer graph.deinit(allocator);

    var res = try graph.topoSort(allocator);
    defer res.deinit(allocator);
    try std.testing.expectEqual(0, res.items.len);
    try std.testing.expectEqual(0, graph.connected);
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

    // Dijkstra requires non-negative weights (gonum's `DijkstraFrom` panics on them)
    try std.testing.expectError(error.NegativePathWeight, graph2.dijkstraShortestPath(allocator, 1));
}

test "graph dijkstraShortestPath distances" {
    const allocator = std.testing.allocator;
    var graph: Graph(i64, void, f64) = .empty;
    defer graph.deinit(allocator);

    try graph.addEdge(allocator, 1, {}, 2, {}, 7);
    try graph.addEdge(allocator, 1, {}, 3, {}, 9);
    try graph.addEdge(allocator, 1, {}, 6, {}, 14);
    try graph.addEdge(allocator, 2, {}, 3, {}, 10);
    try graph.addEdge(allocator, 2, {}, 4, {}, 15);
    try graph.addEdge(allocator, 3, {}, 4, {}, 11);
    try graph.addEdge(allocator, 3, {}, 6, {}, 2);
    try graph.addEdge(allocator, 6, {}, 5, {}, 9);
    try graph.addEdge(allocator, 4, {}, 5, {}, 6);
    // distances beyond `maxInt(i32)` (the old "infinity")
    try graph.addEdge(allocator, 5, {}, 7, {}, 3e9);
    // 8 is unreachable from 1
    try graph.addEdge(allocator, 8, {}, 1, {}, 1);

    var sp = try graph.dijkstraShortestPath(allocator, 1);
    defer sp.deinit(allocator);
    var bf = try graph.bellmanFord(allocator, 1);
    defer bf.deinit(allocator);

    const expected = [_]struct { i64, f64 }{ .{ 1, 0 }, .{ 2, 7 }, .{ 3, 9 }, .{ 4, 20 }, .{ 5, 20 }, .{ 6, 11 }, .{ 7, 3e9 + 20 } };
    for (expected) |e| {
        try std.testing.expectEqual(e[1], sp.weightTo(e[0]));
        try std.testing.expectEqual(bf.weightTo(e[0]), sp.weightTo(e[0]));
    }
    try std.testing.expect(std.math.isPositiveInf(sp.weightTo(8)));
    // not in the graph
    try std.testing.expect(std.math.isPositiveInf(sp.weightTo(42)));

    var path = try sp.pathTo(allocator, 5);
    defer path.deinit(allocator);
    try std.testing.expectEqual(@as(f64, 20), path.weight);
    var ids: [4]i64 = undefined;
    for (path.path.items, 0..) |node, i| ids[i] = node.id;
    try std.testing.expectEqualSlices(i64, &.{ 1, 3, 6, 5 }, ids[0..path.path.items.len]);

    // unreachable: empty path at infinite weight
    var none = try sp.pathTo(allocator, 8);
    defer none.deinit(allocator);
    try std.testing.expectEqual(0, none.path.items.len);
    try std.testing.expect(std.math.isPositiveInf(none.weight));
    try std.testing.expectError(error.VertexNotFound, sp.pathTo(allocator, 42));
    try std.testing.expectError(error.VertexNotFound, graph.dijkstraShortestPath(allocator, 42));
}

test "graph dijkstraShortestPath negative edge not at the start" {
    const allocator = std.testing.allocator;
    var graph: Graph(i64, void, f64) = .empty;
    defer graph.deinit(allocator);

    // the negative edge would lower the distance of the already settled vertex 2
    try graph.addEdge(allocator, 1, {}, 2, {}, 1);
    try graph.addEdge(allocator, 1, {}, 3, {}, 5);
    try graph.addEdge(allocator, 3, {}, 2, {}, -10);
    try std.testing.expectError(error.NegativePathWeight, graph.dijkstraShortestPath(allocator, 1));
}

test "graph dijkstraShortestPath integer weights do not overflow" {
    const allocator = std.testing.allocator;
    var graph: Graph(i64, void, i64) = .empty;
    defer graph.deinit(allocator);

    const big = std.math.maxInt(i64) - 1;
    try graph.addEdge(allocator, 1, {}, 2, {}, 5);
    try graph.addEdge(allocator, 2, {}, 3, {}, big);
    try graph.addEdge(allocator, 3, {}, 4, {}, big);

    var sp = try graph.dijkstraShortestPath(allocator, 1);
    defer sp.deinit(allocator);
    try std.testing.expectEqual(5, sp.weightTo(2));
    // saturated sums exceed the "infinity" of `i64`, so these stay unreachable
    try std.testing.expectEqual(utils.getInfValue(i64), sp.weightTo(3));
    try std.testing.expectEqual(utils.getInfValue(i64), sp.weightTo(4));
}

test "graph removeVertex" {
    const allocator = std.testing.allocator;
    var graph: Graph(i64, i32, f64) = .empty;
    defer graph.deinit(allocator);

    try graph.addEdge(allocator, 1, 10, 2, 20, 1);
    try graph.addEdge(allocator, 2, 20, 3, 30, 2);
    try graph.addEdge(allocator, 3, 30, 1, 10, 3);
    try graph.addEdge(allocator, 3, 30, 4, 40, 4);
    try graph.addEdge(allocator, 4, 40, 2, 20, 5);
    try graph.addEdge(allocator, 4, 40, 1, 10, 6);

    // removing the root also removes every edge pointing to it
    try std.testing.expectEqual(10, graph.removeVertex(allocator, 1));
    try std.testing.expectEqual(null, graph.removeVertex(allocator, 1));
    try std.testing.expectEqual(3, graph.N);
    try std.testing.expect(graph.root != null);
    try std.testing.expect(graph.root.?.id != 1);

    // dense indices stay consistent, and no remaining edge points to a removed vertex
    try std.testing.expectEqual(graph.N, graph.nodes.items.len);
    try std.testing.expectEqual(graph.N, graph.edges.items.len);
    var num_edges: usize = 0;
    for (graph.nodes.items, 0..) |node, i| {
        try std.testing.expectEqual(i, node.index);
        try std.testing.expectEqual(node, graph.vertices.get(node.id).?);
        for (graph.edgesFrom(node)) |e| {
            try std.testing.expect(e.node.id != 1);
            try std.testing.expectEqual(e.node, graph.nodes.items[e.node.index]);
        }
        num_edges += graph.edgesFrom(node).len;
    }
    // 2 -> 3, 3 -> 4, 4 -> 2 are left
    try std.testing.expectEqual(3, num_edges);

    // the algorithms work on what is left
    var sp = try graph.dijkstraShortestPath(allocator, 2);
    defer sp.deinit(allocator);
    try std.testing.expectEqual(6, sp.weightTo(4));
    var res = try graph.bfs(allocator);
    defer res.deinit(allocator);
    try std.testing.expectEqual(3, res.items.len);

    _ = graph.removeVertex(allocator, 2);
    _ = graph.removeVertex(allocator, 3);
    _ = graph.removeVertex(allocator, 4);
    try std.testing.expectEqual(0, graph.N);
    try std.testing.expectEqual(null, graph.root);
    var empty_bfs = try graph.bfs(allocator);
    defer empty_bfs.deinit(allocator);
    try std.testing.expectEqual(0, empty_bfs.items.len);
    var empty_dfs = try graph.dfs(allocator);
    defer empty_dfs.deinit(allocator);
    try std.testing.expectEqual(0, empty_dfs.items.len);

    // a new vertex becomes the root again
    try graph.addVertex(allocator, 9, 90);
    try std.testing.expectEqual(9, graph.root.?.id);
}

test "graph shortest paths with unknown ids" {
    const allocator = std.testing.allocator;
    var graph: Graph(i64, void, f64) = .empty;
    defer graph.deinit(allocator);

    try graph.addEdge(allocator, 1, {}, 2, {}, 1);
    try graph.addEdge(allocator, 2, {}, 3, {}, 1);

    var prng = std.Random.DefaultPrng.init(std.testing.random_seed);
    const rand = prng.random();

    var paths = try graph.floydWarshall(allocator);
    defer paths.deinit(allocator);

    // unknown source or target
    var bt1 = try paths.between(allocator, rand, 42, 3);
    defer bt1.deinit(allocator);
    try std.testing.expectEqual(null, bt1.path);
    try std.testing.expect(std.math.isPositiveInf(bt1.weight));
    try std.testing.expect(!bt1.unique);
    var bt2 = try paths.between(allocator, rand, 1, 42);
    defer bt2.deinit(allocator);
    try std.testing.expectEqual(null, bt2.path);
    // the same unknown id as source and target: gonum's zero weight, unique, but no node
    var bt3 = try paths.between(allocator, rand, 42, 42);
    defer bt3.deinit(allocator);
    try std.testing.expectEqual(null, bt3.path);
    try std.testing.expectEqual(0, bt3.weight);
    try std.testing.expect(bt3.unique);
    // unreachable
    var bt4 = try paths.between(allocator, rand, 3, 1);
    defer bt4.deinit(allocator);
    try std.testing.expectEqual(null, bt4.path);
    try std.testing.expect(std.math.isPositiveInf(bt4.weight));
    // a known node to itself
    var bt5 = try paths.between(allocator, rand, 2, 2);
    defer bt5.deinit(allocator);
    try std.testing.expectEqual(1, bt5.path.?.items.len);
    try std.testing.expectEqual(0, bt5.weight);
    // reachable
    var bt6 = try paths.between(allocator, rand, 1, 3);
    defer bt6.deinit(allocator);
    try std.testing.expectEqual(3, bt6.path.?.items.len);
    try std.testing.expectEqual(2, bt6.weight);

    var all = try paths.allBetween(allocator, 42, 3);
    defer all.deinit(allocator);
    try std.testing.expectEqual(null, all.paths);
    try std.testing.expect(std.math.isPositiveInf(paths.weight(42, 3)));

    var sp = try graph.mooreBellmanFord(allocator, 1);
    defer sp.deinit(allocator);
    try std.testing.expect(std.math.isPositiveInf(sp.weightTo(42)));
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
    _ = utils;
}
