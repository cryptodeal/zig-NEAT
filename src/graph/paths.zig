const std = @import("std");
const neat_log = @import("../log.zig");
const utils = @import("utils.zig");

const getInfValue = utils.getInfValue;
const IdxMapType = utils.IdxMapType;
const idEql = utils.idEql;

/// Returns the type of a shortest path between two nodes, as returned by `AllShortest.between`.
pub fn Between(comptime WeightType: type, comptime NodeType: type) type {
    return struct {
        /// The nodes of the path, from the source to the destination; null if there is no path.
        path: ?std.ArrayList(*NodeType) = null,
        /// The total weight of the path.
        weight: WeightType,
        /// Whether this is the only shortest path between the two nodes.
        unique: bool,

        const Self = @This();

        /// Initializes a new path, taking ownership of `path`. The caller owns the result.
        pub fn init(allocator: std.mem.Allocator, path: ?std.ArrayList(*NodeType), wt: WeightType, unique: bool) !*Self {
            const self: *Self = try allocator.create(Self);
            self.* = .{
                .path = path,
                .weight = wt,
                .unique = unique,
            };
            return self;
        }

        /// Frees the path and the struct itself.
        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            if (self.path) |*path| path.deinit(allocator);
            allocator.destroy(self);
        }
    };
}

/// Returns the type of all the shortest paths between two nodes, as returned by `AllShortest.allBetween`.
pub fn AllBetween(comptime WeightType: type, comptime NodeType: type) type {
    const Inf_Val = comptime getInfValue(WeightType);

    return struct {
        /// The paths, each listing the nodes from the source to the destination; null if there are none.
        paths: ?std.ArrayList(std.ArrayList(*NodeType)) = null,
        /// The total weight of each path (all shortest paths have the same weight).
        weight: WeightType = Inf_Val,

        const Self = @This();

        /// Initializes an empty set of paths. The caller owns the result.
        pub fn init(allocator: std.mem.Allocator) !*Self {
            const self: *Self = try allocator.create(Self);
            self.* = .{};
            return self;
        }

        /// Frees the paths and the struct itself.
        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            if (self.paths) |*paths| {
                for (paths.items) |*p| p.deinit(allocator);
                paths.deinit(allocator);
            }
            allocator.destroy(self);
        }

        /// Adds a path, taking ownership of its list.
        pub fn addPath(self: *Self, allocator: std.mem.Allocator, path: *const std.ArrayList(*NodeType)) !void {
            if (self.paths == null) self.paths = .empty;
            try self.paths.?.append(allocator, path.*);
        }
    };
}

/// Returns the type of the shortest path to a node, as returned by `Shortest.pathTo`.
pub fn PathTo(comptime WeightType: type, comptime NodeType: type) type {
    return struct {
        /// The total weight of the path.
        weight: WeightType,
        /// The nodes of the path, from the source to the destination.
        path: std.ArrayList(*NodeType),

        const Self = @This();

        /// Initializes a new path, taking ownership of the list in `path`. The caller owns the result.
        pub fn init(allocator: std.mem.Allocator, path: *const std.ArrayList(*NodeType), weight: WeightType) !*Self {
            const self: *Self = try allocator.create(Self);
            self.* = .{
                .path = path.*,
                .weight = weight,
            };
            return self;
        }

        /// Frees the path and the struct itself.
        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            self.path.deinit(allocator);
            allocator.destroy(self);
        }
    };
}

/// Single-source shortest-path tree. `dist` and `prev` are indexed by the nodes' dense index
/// (`Node.index`) in the graph that created it; `nodes` (borrowed from that graph, not owned)
/// maps ids to nodes.
pub fn Shortest(comptime WeightType: type, comptime IdType: type, comptime NodeType: type) type {
    const Inf_Val = getInfValue(WeightType);

    return struct {
        const VerticesMap = if (IdType == []const u8) ?std.StringHashMapUnmanaged(*NodeType) else ?std.AutoHashMapUnmanaged(IdType, *NodeType);

        /// The source node of the shortest-path tree.
        src: *NodeType,
        /// The graph's nodes by id (borrowed from the graph).
        nodes: VerticesMap,
        /// Distance from `src` to each node, indexed by `Node.index`.
        dist: []WeightType,
        /// Predecessor of each node on its shortest path from `src`, indexed by `Node.index`.
        prev: []?*NodeType,
        /// Whether a negative cycle was found, which makes some shortest paths undefined.
        has_negative_cycle: bool = false,

        const Self = @This();

        /// Takes ownership of `dist` and `prev`.
        pub fn init(allocator: std.mem.Allocator, src: *NodeType, dist: []WeightType, prev: []?*NodeType, vertices: VerticesMap) !*Self {
            const self: *Self = try allocator.create(Self);
            self.* = .{
                .src = src,
                .nodes = vertices,
                .dist = dist,
                .prev = prev,
            };
            return self;
        }

        /// Frees the distances, the predecessors and the struct itself.
        pub fn deinit(self: *const Self, allocator: std.mem.Allocator) void {
            allocator.free(self.dist);
            allocator.free(self.prev);
            allocator.destroy(self);
        }

        /// Returns the source node of the shortest-path tree.
        pub fn from(self: *const Self) *NodeType {
            return self.src;
        }

        /// Returns the weight of the shortest path from `src` to `dst`; "infinity"
        /// (`utils.getInfValue`) if `dst` is unreachable or not in the graph.
        pub fn weightTo(self: *const Self, dst: IdType) WeightType {
            const node = self.nodes.?.get(dst) orelse return Inf_Val;
            return self.dist[node.index];
        }

        /// Returns the shortest path from the source to `dst`, with an infinite weight and an empty path if `dst` is
        /// unreachable. Returns `error.VertexNotFound` if `dst` is not in the graph. The caller owns the result.
        pub fn pathTo(self: *const Self, allocator: std.mem.Allocator, dst: IdType) !*PathTo(WeightType, NodeType) {
            var dest = self.nodes.?.get(dst) orelse {
                neat_log.debug("Vertice not found in graph\n", .{});
                return error.VertexNotFound;
            };
            const dst_index = dest.index;
            var path: std.ArrayList(*NodeType) = .empty;
            // unreachable: no path, at an infinite weight
            if (dest != self.src and self.prev[dst_index] == null) return .init(allocator, &path, Inf_Val);
            errdefer path.deinit(allocator);
            try path.append(allocator, dest);
            var n: i64 = @intCast(self.nodes.?.count());
            while (dest != self.src) {
                dest = self.prev[dest.index].?;
                try path.append(allocator, dest);
                if (n < 0) {
                    neat_log.debug("path: unexpected negative cycle\n", .{});
                    return error.NegativeWeightCycle;
                }
                n -= 1;
            }
            std.mem.reverse(*NodeType, path.items);
            return .init(allocator, &path, self.dist[dst_index]);
        }
    };
}

/// Returns the type of a single-source shortest-path tree that keeps every alternative predecessor, so all the shortest
/// paths can be found.
pub fn ShortestAlts(comptime IdType: type, comptime WeightType: type, comptime NodeType: type) type {
    const Inf_Val = getInfValue(WeightType);

    return struct {
        /// The source node.
        src: *NodeType,
        /// The nodes, by their index in this struct.
        nodes: []*NodeType,
        /// Maps a node id to its index in `nodes`.
        index_of: IdxMapType(IdType),
        /// The number of nodes.
        N: usize,
        /// The distance from `src` to each node, by index.
        dist: []WeightType,
        /// The alternative next nodes on the shortest paths through each node, by index.
        next: []?std.ArrayList(usize),
        /// Whether a negative cycle was found, which makes some shortest paths undefined.
        has_negative_cycle: bool = false,

        const Self = @This();

        /// Initializes the struct for `N` nodes, with every distance infinite. The caller owns the result.
        pub fn init(allocator: std.mem.Allocator, src: *const NodeType, N: usize) !*Self {
            const alt = try allocator.create(Self);
            errdefer allocator.destroy(alt);
            alt.* = .{
                .src = src,
                .nodes = try allocator.alloc(*NodeType, N),
                .next = try allocator.alloc(?std.ArrayList(usize), N),
                .dist = try allocator.alloc(WeightType, N),
                .N = N,
                .index_of = .empty,
            };
            @memset(alt.next, null);
            @memset(alt.dist, Inf_Val);
            return alt;
        }

        /// Frees the shortest-path tree.
        pub fn deinit(self: *const Self, allocator: std.mem.Allocator) void {
            self.index_of.deinit(allocator);
            allocator.free(self.nodes);
            allocator.free(self.dist);
            for (0..self.next.len) |i| if (self.next[i]) |*a| a.deinit(allocator);
            allocator.free(self.next);
            allocator.destroy(self);
        }
    };
}

/// Returns the type of the shortest paths between every pair of nodes, as found by the Floyd-Warshall and Johnson
/// algorithms.
pub fn AllShortest(comptime IdType: type, comptime WeightType: type, comptime NodeType: type) type {
    const Inf_Val = comptime getInfValue(WeightType);

    return struct {
        /// The number of nodes.
        N: usize,
        /// The nodes, by their index in this struct.
        nodes: []*NodeType,
        /// `dist[i][j]` is the weight of the shortest path from `nodes[i]` to `nodes[j]`
        /// (the rows are slices of one contiguous buffer).
        dist: [][]WeightType,
        /// Maps a node id to its index in `nodes`.
        index_of: IdxMapType(IdType),
        /// Intermediate nodes of the shortest paths from `nodes[src]` to `nodes[dst]`, at
        /// `src + dst * N`. The lists are allocated from `arena`.
        next: []?std.ArrayList(usize),
        /// Whether the paths are built from the source forward (otherwise from the destination backward).
        forward: bool,
        /// Backs the lists in `next`: there can be one list per pair of nodes, so allocating
        /// them from an arena is much cheaper than one allocation (and free) each.
        arena: std.heap.ArenaAllocator.State = .init,

        const Self = @This();

        /// Initializes the struct for `N` nodes, with every distance infinite. The caller owns the result.
        pub fn init(allocator: std.mem.Allocator, N: usize, forward: bool) !*Self {
            const self: *Self = try allocator.create(Self);
            errdefer allocator.destroy(self);
            const nodes = try allocator.alloc(*NodeType, N);
            errdefer allocator.free(nodes);
            const dist = try allocator.alloc([]WeightType, N);
            errdefer allocator.free(dist);
            const dist_buf = try allocator.alloc(WeightType, N * N);
            errdefer allocator.free(dist_buf);
            const next = try allocator.alloc(?std.ArrayList(usize), N * N);
            @memset(dist_buf, Inf_Val);
            for (dist, 0..) |*d, i| d.* = dist_buf[i * N ..][0..N];
            @memset(next, null);
            self.* = .{
                .nodes = nodes,
                .dist = dist,
                .N = N,
                .index_of = .empty,
                .next = next,
                .forward = forward,
            };
            return self;
        }

        /// Frees the shortest paths.
        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            if (self.dist.len > 0) allocator.free(self.dist[0].ptr[0 .. self.N * self.N]);
            allocator.free(self.dist);
            self.arena.promote(allocator).deinit();
            allocator.free(self.next);
            allocator.free(self.nodes);
            self.index_of.deinit(allocator);
            allocator.destroy(self);
        }

        /// Returns the intermediate nodes stored for `src` -> `dst` (borrowed, not copied).
        fn nextAt(self: *const Self, src: usize, dst: usize) []usize {
            return if (self.next[src + dst * self.nodes.len]) |og| og.items else &.{};
        }

        /// Returns a copy of the intermediate nodes stored for `src` -> `dst`; owned by the caller.
        pub fn at(self: *const Self, allocator: std.mem.Allocator, src: usize, dst: usize) ![]usize {
            if (self.next[src + dst * self.nodes.len]) |og| {
                return allocator.dupe(usize, og.items);
            } else return &.{};
        }

        /// Takes ownership of `mid`, which must have been allocated with `allocator`.
        pub fn set(self: *const Self, allocator: std.mem.Allocator, src: usize, dst: usize, wt: WeightType, mid: []const usize) !void {
            defer allocator.free(mid);
            try self.replaceNext(allocator, src + dst * self.nodes.len, mid);
            self.dist[src][dst] = wt;
        }

        /// Replaces the contents of the list at `next[idx]` (created if needed) with `mid`.
        /// `mid` must not be the list's own items.
        fn replaceNext(self: *Self, allocator: std.mem.Allocator, idx: usize, mid: []const usize) !void {
            var arena = self.arena.promote(allocator);
            defer self.arena = arena.state;
            const entry = &self.next[idx];
            if (entry.* == null) entry.* = .empty;
            const list = &entry.*.?;
            list.clearRetainingCapacity();
            try list.ensureTotalCapacityPrecise(arena.allocator(), mid.len);
            list.appendSliceAssumeCapacity(mid);
        }

        /// Same as `set(allocator, src, dst, wt, &.{k})` with a newly allocated `{k}`, but
        /// reuses the memory already held for `src` -> `dst`.
        pub fn setSingle(self: *Self, allocator: std.mem.Allocator, src: usize, dst: usize, wt: WeightType, k: usize) !void {
            try self.replaceNext(allocator, src + dst * self.nodes.len, &.{k});
            self.dist[src][dst] = wt;
        }

        /// Same as `set(allocator, src, dst, wt, try at(allocator, from_src, from_dst))`, but
        /// reuses the memory already held for `src` -> `dst`.
        pub fn setCopy(self: *Self, allocator: std.mem.Allocator, src: usize, dst: usize, wt: WeightType, from_src: usize, from_dst: usize) !void {
            const idx = src + dst * self.nodes.len;
            const from_idx = from_src + from_dst * self.nodes.len;
            // copying a list onto itself changes nothing
            if (idx != from_idx) try self.replaceNext(allocator, idx, self.nextAt(from_src, from_dst));
            self.dist[src][dst] = wt;
        }

        /// Adds the nodes of `mid` not yet in the list for `src` -> `dst` to it. `mid` must not
        /// be that list's own items.
        pub fn add(self: *Self, allocator: std.mem.Allocator, src: usize, dst: usize, mid: []const usize) !void {
            var arena = self.arena.promote(allocator);
            defer self.arena = arena.state;
            loop: for (mid) |k| {
                for (self.next[src + dst * self.nodes.len].?.items) |v| {
                    if (k == v) continue :loop;
                }
                try self.next[src + dst * self.nodes.len].?.append(arena.allocator(), k);
            }
        }

        /// Same as `add(allocator, src, dst, try at(allocator, from_src, from_dst))`, without
        /// copying the intermediate nodes of `from_src` -> `from_dst`.
        pub fn addFrom(self: *Self, allocator: std.mem.Allocator, src: usize, dst: usize, from_src: usize, from_dst: usize) !void {
            // adding a list to itself changes nothing
            if (src == from_src and dst == from_dst) return;
            const from_list = self.next[from_src + from_dst * self.nodes.len] orelse return;
            // `from_list` is a copy of the list header, so its items stay valid while
            // appending to the (distinct) destination list
            try self.add(allocator, src, dst, from_list.items);
        }

        /// Returns the weight of the shortest path from `src` to `dst`, or infinity if either node is unknown.
        pub fn weight(self: *const Self, src: IdType, dst: IdType) WeightType {
            const from = self.index_of.get(src);
            const to = self.index_of.get(dst);
            if (from == null or to == null) return Inf_Val;
            return self.dist[from.?][to.?];
        }

        /// Returns a shortest path from `src` to `dst`, picking at random (with `rand`) where there are several, and
        /// whether it is the only one. A node's path to itself is that node, and unknown or unreachable nodes give a
        /// null path. The caller owns the result.
        pub fn between(self: *const Self, allocator: std.mem.Allocator, rand: std.Random, src: IdType, dst: IdType) !*Between(WeightType, NodeType) {
            var from = self.index_of.get(src);
            var to = self.index_of.get(dst);
            if (from == null or to == null or self.nextAt(from.?, to.?).len == 0) {
                if (idEql(IdType, src, dst)) {
                    // gonum returns a path of a new node for an id not in the graph; there is no
                    // node to return here, so the path is null (with gonum's weight and uniqueness)
                    if (from == null) return .init(allocator, null, 0, true);
                    var path: std.ArrayList(*NodeType) = .empty;
                    errdefer path.deinit(allocator);
                    try path.append(allocator, self.nodes[from.?]);
                    return .init(allocator, path, 0, true);
                }
                return .init(allocator, null, Inf_Val, false);
            }

            const wt = self.dist[from.?][to.?];
            if (wt == -Inf_Val) return .init(allocator, null, wt, false);

            var seen = try allocator.alloc(i64, self.nodes.len);
            defer allocator.free(seen);
            @memset(seen, -1);

            var n: *NodeType = undefined;
            if (self.forward) {
                n = self.nodes[from.?];
                seen[from.?] = 0;
            } else {
                n = self.nodes[to.?];
                seen[to.?] = 0;
            }

            var path: std.ArrayList(*NodeType) = .empty;
            errdefer path.deinit(allocator);
            try path.append(allocator, n);
            var unique = true;

            var next: usize = undefined;
            while (from.? != to.?) {
                const c = self.nextAt(from.?, to.?);
                if (c.len != 1) {
                    unique = false;
                    next = c[rand.uintLessThan(usize, c.len)];
                } else {
                    next = c[0];
                }
                if (seen[next] >= 0) try path.resize(allocator, @as(usize, @intCast(seen[next])));
                seen[next] = @as(i64, @intCast(path.items.len));
                try path.append(allocator, self.nodes[next]);
                if (self.forward) {
                    from = next;
                } else {
                    to = next;
                }
            }
            if (!self.forward) std.mem.reverse(*NodeType, path.items);
            return .init(allocator, path, wt, unique);
        }

        /// Returns all shortest paths from `src` to `dst`.
        /// Each path is listed from `src` to `dst`.
        pub fn allBetween(self: *Self, allocator: std.mem.Allocator, src: IdType, dst: IdType) !*AllBetween(WeightType, NodeType) {
            var res: *AllBetween(WeightType, NodeType) = try .init(allocator);
            errdefer res.deinit(allocator);
            const from = self.index_of.get(src);
            const to = self.index_of.get(dst);
            if (from == null or to == null) return res;
            if (self.nextAt(from.?, to.?).len == 0) {
                if (idEql(IdType, src, dst)) {
                    var path: std.ArrayList(*NodeType) = .empty;
                    errdefer path.deinit(allocator);
                    try path.append(allocator, self.nodes[from.?]);
                    try res.addPath(allocator, &path);
                    res.weight = 0;
                }
                return res;
            }
            res.weight = self.dist[from.?][to.?];
            const n: *NodeType = if (self.forward) self.nodes[from.?] else self.nodes[to.?];
            const seen = try allocator.alloc(bool, self.N);
            defer allocator.free(seen);
            @memset(seen, false);

            // a path visits every node at most once
            var path: std.ArrayList(*NodeType) = try .initCapacity(allocator, self.N);
            defer path.deinit(allocator);
            path.appendAssumeCapacity(n);
            if (self.forward) {
                seen[from.?] = true;
            } else {
                seen[to.?] = true;
            }

            try self.allBetweenImpl(allocator, from.?, to.?, seen, &path, res);

            return res;
        }

        /// Depth-first walk over the intermediate nodes from `from` to `to`. `path` holds the
        /// nodes walked so far and `seen` marks them; both are restored before returning, so
        /// every branch sees the same state, as with per-branch copies. Complete paths are
        /// copied into `res`.
        fn allBetweenImpl(self: *Self, allocator: std.mem.Allocator, from: usize, to: usize, seen: []bool, path: *std.ArrayList(*NodeType), res: *AllBetween(WeightType, NodeType)) !void {
            if (from == to) {
                var found: std.ArrayList(*NodeType) = try .initCapacity(allocator, path.items.len);
                errdefer found.deinit(allocator);
                found.appendSliceAssumeCapacity(path.items);
                if (!self.forward) std.mem.reverse(*NodeType, found.items);
                try res.addPath(allocator, &found);
                return;
            }

            for (self.nextAt(from, to)) |n| {
                if (seen[n]) continue;
                const src: usize = if (self.forward) n else from;
                const dst: usize = if (self.forward) to else n;
                seen[n] = true;
                path.appendAssumeCapacity(self.nodes[n]);
                defer {
                    _ = path.pop();
                    seen[n] = false;
                }
                try self.allBetweenImpl(allocator, src, dst, seen, path, res);
            }
        }
    };
}
