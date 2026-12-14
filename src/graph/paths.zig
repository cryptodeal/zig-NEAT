const std = @import("std");
const utils = @import("utils.zig");

const getInfValue = utils.getInfValue;
const IdxMapType = utils.IdxMapType;

pub fn Between(comptime WeightType: type, comptime NodeType: type) type {
    return struct {
        path: ?std.ArrayList(*NodeType) = null,
        weight: WeightType,
        unique: bool,

        const Self = @This();

        // TODO (@cryptodeal): maybe there's a more ergonomic way to pass `std.ArrayList`?
        pub fn init(allocator: std.mem.Allocator, path: ?std.ArrayList(*NodeType), wt: WeightType, unique: bool) !*Self {
            const self: *Self = try allocator.create(Self);
            self.* = .{
                .path = path,
                .weight = wt,
                .unique = unique,
            };
            return self;
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            if (self.path) |*path| path.deinit(allocator);
            allocator.destroy(self);
        }
    };
}

pub fn AllBetween(comptime WeightType: type, comptime NodeType: type) type {
    const Inf_Val = comptime getInfValue(WeightType);

    return struct {
        paths: ?std.ArrayList(std.ArrayList(*NodeType)) = null,
        weight: WeightType = Inf_Val,

        const Self = @This();

        pub fn init(allocator: std.mem.Allocator) !*Self {
            const self: *Self = try allocator.create(Self);
            self.* = .{};
            return self;
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            if (self.paths) |*paths| {
                for (paths.items) |*p| p.deinit(allocator);
                paths.deinit(allocator);
            }
            allocator.destroy(self);
        }

        pub fn addPath(self: *Self, allocator: std.mem.Allocator, path: *std.ArrayList(*NodeType)) !void {
            if (self.paths == null) {
                self.paths = .empty;
            }
            try self.paths.?.append(allocator, path.*);
        }
    };
}

pub fn PathTo(comptime WeightType: type, comptime NodeType: type) type {
    return struct {
        weight: WeightType,
        path: std.ArrayList(*NodeType),

        const Self = @This();

        // TODO (@cryptodeal): maybe there's a more ergonomic way to pass `std.ArrayList`?
        pub fn init(allocator: std.mem.Allocator, path: *std.ArrayList(*NodeType), weight: WeightType) !*Self {
            const self: *Self = try allocator.create(Self);
            self.* = .{
                .path = path.*,
                .weight = weight,
            };
            return self;
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            self.path.deinit(allocator);
            allocator.destroy(self);
        }
    };
}

pub fn Shortest(comptime WeightType: type, comptime IdType: type, comptime NodeType: type) type {
    return struct {
        const DistType = if (IdType == []const u8) std.StringHashMapUnmanaged(WeightType) else std.AutoHashMapUnmanaged(IdType, WeightType);
        const PrevType = if (IdType == []const u8) std.StringHashMapUnmanaged(*NodeType) else std.AutoHashMapUnmanaged(IdType, *NodeType);
        const VerticesMap = if (IdType == []const u8) ?std.StringHashMapUnmanaged(*NodeType) else ?std.AutoHashMapUnmanaged(IdType, *NodeType);

        src: *NodeType,
        nodes: VerticesMap,
        dist: DistType,
        prev: PrevType,
        has_negative_cycle: bool = false,

        const Self = @This();

        pub fn init(allocator: std.mem.Allocator, src: *NodeType, dist: DistType, prev: PrevType, vertices: VerticesMap) !*Self {
            const self: *Self = try allocator.create(Self);
            self.* = .{
                .src = src,
                .nodes = vertices,
                .dist = dist,
                .prev = prev,
            };
            return self;
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            self.dist.deinit(allocator);
            self.prev.deinit(allocator);
            allocator.destroy(self);
        }

        pub fn from(self: *Self) *NodeType {
            return self.src;
        }

        pub fn weightTo(self: *Self, dst: IdType) WeightType {
            return self.dist.get(dst).?;
        }

        pub fn pathTo(self: *Self, allocator: std.mem.Allocator, dst: IdType) !*PathTo(WeightType, NodeType) {
            var path: std.ArrayList(*NodeType) = .empty;
            if (!self.nodes.?.contains(dst)) {
                std.log.debug("Vertice not found in graph\n", .{});
                return error.VertexNotFound;
            }
            var dest = self.nodes.?.get(dst).?;
            const from_n = self.nodes.?.get(self.src.id).?;
            try path.append(allocator, dest);
            // var weight: WeightType = 99999999;
            // TODO (@cryptodeal): verify that we actually need to check for negative cycles
            // previously implementation typed `n: u32`, which makes `n < 0` impossible. Fixed
            // this bug, but the `n < 0` check might be unreachable?
            var n: i64 = @intCast(self.nodes.?.count());
            while (dest.id != from_n.id) {
                dest = self.prev.get(dest.id).?;
                try path.append(allocator, dest);
                if (n < 0) {
                    std.log.debug("path: unexpected negative cycle\n", .{});
                    return error.NegativeWeightCycle;
                }
                n -= 1;
            }
            std.mem.reverse(*NodeType, path.items);
            return .init(allocator, &path, self.dist.get(dst).?);
        }
    };
}

pub fn ShortestAlts(comptime IdType: type, comptime WeightType: type, comptime NodeType: type) type {
    const Inf_Val = getInfValue(WeightType);

    return struct {
        src: *NodeType,
        nodes: []*NodeType,
        index_of: IdxMapType(IdType),
        N: usize,
        dist: []WeightType,
        next: []?std.ArrayList(usize),
        has_negative_cycle: bool = false,

        const Self = @This();

        pub fn init(allocator: std.mem.Allocator, src: *NodeType, N: usize) !*Self {
            const alt = try allocator.create(Self);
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

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            self.index_of.deinit(allocator);
            allocator.free(self.nodes);
            allocator.free(self.dist);
            for (0..self.next.len) |i| if (self.next[i]) |*a| a.deinit(allocator);
            allocator.free(self.next);
            allocator.destroy(self);
        }
    };
}

pub fn AllShortest(comptime IdType: type, comptime WeightType: type, comptime NodeType: type) type {
    const Inf_Val = comptime getInfValue(WeightType);

    return struct {
        N: usize,
        nodes: []*NodeType,
        dist: [][]WeightType,
        index_of: IdxMapType(IdType),
        next: []?std.ArrayList(usize),
        forward: bool,

        const Self = @This();

        pub fn init(allocator: std.mem.Allocator, N: usize, forward: bool) !*Self {
            const self: *Self = try allocator.create(Self);
            self.* = .{
                .nodes = try allocator.alloc(*NodeType, N),
                .dist = try allocator.alloc([]WeightType, N),
                .N = N,
                .index_of = .empty,
                .next = try allocator.alloc(?std.ArrayList(usize), N * N),
                .forward = forward,
            };
            for (self.dist) |*d| {
                d.* = try allocator.alloc(WeightType, N);
                @memset(d.*, Inf_Val);
            }
            @memset(self.next, null);
            return self;
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            for (self.dist) |arr| allocator.free(arr);
            allocator.free(self.dist);
            for (0..self.next.len) |i| if (self.next[i]) |*arr| arr.deinit(allocator);
            allocator.free(self.next);
            allocator.free(self.nodes);
            self.index_of.deinit(allocator);
            allocator.destroy(self);
        }

        pub fn at(self: *Self, allocator: std.mem.Allocator, src: usize, dst: usize) ![]usize {
            if (self.next[src + dst * self.nodes.len]) |og| {
                return allocator.dupe(usize, og.items);
            } else return &.{};
        }

        pub fn set(self: *Self, allocator: std.mem.Allocator, src: usize, dst: usize, wt: WeightType, mid: []usize) void {
            self.dist[src][dst] = wt;
            if (self.next[src + dst * self.nodes.len]) |*v| {
                v.deinit(allocator);
            }
            self.next[src + dst * self.nodes.len] = .fromOwnedSlice(mid);
        }

        pub fn add(self: *Self, allocator: std.mem.Allocator, src: usize, dst: usize, mid: []const usize) !void {
            loop: for (mid) |k| {
                for (self.next[src + dst * self.nodes.len].?.items) |v| {
                    if (k == v) continue :loop;
                }
                try self.next[src + dst * self.nodes.len].?.append(allocator, k);
            }
        }

        pub fn weight(self: *Self, src: IdType, dst: IdType) WeightType {
            const from = self.index_of.get(src);
            const to = self.index_of.get(dst);
            if (from == null or to == null) {
                return Inf_Val;
            }
            return self.dist[from.?][to.?];
        }

        pub fn between(self: *Self, allocator: std.mem.Allocator, rand: std.Random, src: IdType, dst: IdType) !*Between(WeightType, NodeType) {
            var from = self.index_of.get(src);
            var to = self.index_of.get(dst);
            const test_path = try self.at(allocator, from.?, to.?);
            defer allocator.free(test_path);
            if (from == null or to == null or test_path.len == 0) {
                if (src == dst) {
                    var path: std.ArrayList(*NodeType) = .empty;
                    try path.append(allocator, self.nodes[from.?]);
                    return .init(allocator, path, 0, true);
                }
                return .init(allocator, null, Inf_Val, false);
            }

            const wt = self.dist[from.?][to.?];
            if (wt == -Inf_Val) {
                return .init(allocator, null, wt, false);
            }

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
            try path.append(allocator, n);
            var unique = true;

            var next: usize = undefined;
            while (from.? != to.?) {
                const c = try self.at(allocator, from.?, to.?);
                defer allocator.free(c);
                if (c.len != 1) {
                    unique = false;
                    next = c[rand.uintLessThan(usize, c.len)];
                } else {
                    next = c[0];
                }
                if (seen[next] >= 0) {
                    try path.resize(allocator, @as(usize, @intCast(seen[next])));
                    // TODO: verify next line is not necessary
                    // path.items = path.items[0..seen[next]];
                }
                seen[next] = @as(i64, @intCast(path.items.len));
                try path.append(allocator, self.nodes[next]);
                if (self.forward) {
                    from = next;
                } else {
                    to = next;
                }
            }
            if (!self.forward) {
                std.mem.reverse(*NodeType, path.items);
            }
            return .init(allocator, path, wt, unique);
        }

        fn allBetweenCb(allocator: std.mem.Allocator, res: *AllBetween(WeightType, NodeType), path: *std.ArrayList(*NodeType)) !void {
            try res.addPath(allocator, path);
        }

        pub fn allBetween(self: *Self, allocator: std.mem.Allocator, src: IdType, dst: IdType) !*AllBetween(WeightType, NodeType) {
            var res: *AllBetween(WeightType, NodeType) = try .init(allocator);
            const from = self.index_of.get(src);
            const to = self.index_of.get(dst);
            const test_path = try self.at(allocator, from.?, to.?);
            defer allocator.free(test_path);
            if (from == null or to == null or test_path.len == 0) {
                if (src == dst) {
                    var path: std.ArrayList(*NodeType) = .empty;
                    try path.append(allocator, self.nodes[from.?]);
                    try res.addPath(allocator, &path);
                    res.weight = 0;
                    return res;
                }
                return res;
            }
            res.weight = self.dist[from.?][to.?];
            var n: *NodeType = undefined;
            if (self.forward) {
                n = self.nodes[from.?];
            } else {
                n = self.nodes[to.?];
            }
            const seen = try allocator.alloc(bool, self.N);
            defer allocator.free(seen);

            var path: std.ArrayList(*NodeType) = .empty;
            try path.append(allocator, n);

            try self.allBetweenImpl(allocator, from.?, to.?, seen, &path, res, allBetweenCb);

            return res;
        }

        fn allBetweenImpl(self: *Self, allocator: std.mem.Allocator, from: usize, to: usize, seen: []bool, path: ?*std.ArrayList(*NodeType), res: *AllBetween(WeightType, NodeType), func: *const fn (std.mem.Allocator, *AllBetween(WeightType, NodeType), *std.ArrayList(*NodeType)) std.mem.Allocator.Error!void) !void {
            if (self.forward) {
                seen[from] = true;
            } else {
                seen[to] = true;
            }
            if (from == to) {
                if (path) |p| {
                    if (!self.forward) std.mem.reverse(*NodeType, p.items);
                    try func(allocator, res, p);
                    if (!self.forward) std.mem.reverse(*NodeType, p.items);
                    return;
                } else return;
            }
            var first = true;
            var seen_work: []bool = &.{};
            defer allocator.free(seen_work);
            const p_at = try self.at(allocator, from, to);
            defer allocator.free(p_at);
            var used_path: std.ArrayList(*NodeType) = .empty;
            var src: usize = from;
            var dst: usize = to;
            for (p_at) |n| {
                if (seen[n]) continue;
                if (first) {
                    used_path = try path.?.*.clone(allocator);
                    seen_work = try allocator.alloc(bool, self.N);
                    first = false;
                }
                if (self.forward) {
                    src = n;
                } else {
                    dst = n;
                }
                @memcpy(seen_work, seen);
                try used_path.append(allocator, self.nodes[n]);
                try self.allBetweenImpl(allocator, src, dst, seen_work, &used_path, res, func);
            }
            path.?.*.deinit(allocator);
        }
    };
}
