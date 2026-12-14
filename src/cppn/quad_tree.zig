const std = @import("std");

pub const PointFContext = struct {
    /// Bit pattern used for hashing and equality.
    /// -0.0 is folded into 0.0 so both find the same entry.
    fn bits(v: f64) u64 {
        const n: f64 = if (v == 0.0) 0.0 else v;
        return @bitCast(n);
    }

    pub fn hash(_: PointFContext, p: PointF) u64 {
        const key = [2]u64{ bits(p.x), bits(p.y) };
        return std.hash.Wyhash.hash(0, std.mem.asBytes(&key));
    }

    pub fn eql(_: PointFContext, a: PointF, b: PointF) bool {
        return bits(a.x) == bits(b.x) and bits(a.y) == bits(b.y);
    }
};

pub fn PointFMap(comptime V: type) type {
    return std.HashMapUnmanaged(PointF, V, PointFContext, std.hash_map.default_max_load_percentage);
}

/// PointF defines a point with `f64` precision coordinates.
pub const PointF = struct {
    /// The X coordinate of this point.
    x: f64,
    /// The Y coordinate of this point.
    y: f64,

    /// Initializes a new PointF with the given coordinates.
    pub fn init(allocator: std.mem.Allocator, x: f64, y: f64) !*PointF {
        const self = try allocator.create(PointF);
        self.* = .{
            .x = x,
            .y = y,
        };
        return self;
    }

    /// Frees all associated memory.
    pub fn deinit(self: *PointF, allocator: std.mem.Allocator) void {
        allocator.destroy(self);
    }

    /// Formats PointF for printing to writer.
    pub fn format(self: PointF, writer: *std.Io.Writer) !void {
        try writer.print("({d}, {d})", .{ self.x, self.y });
    }
};

/// QuadPoint defines the quad-point in the 4 dimensional hypercube.
pub const QuadPoint = struct {
    /// associated x1 coordinate.
    x1: f64,
    /// associated x2 coordinate.
    x2: f64,
    /// associated y1 coordinate.
    y1: f64,
    /// associated y2 coordinate.
    y2: f64,
    /// The value for this point.
    cppn_out: []f64,

    /// Initializes a new QuadPoint with the given coordinates and node's CPPN outputs.
    pub fn init(allocator: std.mem.Allocator, x1: f64, y1: f64, x2: f64, y2: f64, node: *QuadNode) !*QuadPoint {
        const self = try allocator.create(QuadPoint);
        self.* = .{
            .x1 = x1,
            .y1 = y1,
            .x2 = x2,
            .y2 = y2,
            .cppn_out = try allocator.alloc(f64, node.cppn_out.len),
        };
        @memcpy(self.cppn_out, node.cppn_out);
        return self;
    }

    /// Frees all associated memory.
    pub fn deinit(self: *QuadPoint, allocator: std.mem.Allocator) void {
        allocator.free(self.cppn_out);
        allocator.destroy(self);
    }

    /// Returns the weight for this QuadPoint (weight derived from Point's CPPN outputs).
    pub fn weight(self: *QuadPoint) f64 {
        return self.cppn_out[0];
    }

    /// Formats QuadPoint for printing to writer.
    pub fn format(self: QuadPoint, writer: *std.Io.Writer) !void {
        try writer.print("(({d}, {d}),({d}, {d})) = {d}", .{ self.x1, self.y1, self.x2, self.y2, self.weight() });
        if (self.cppn_out.len > 1) {
            try writer.print(" [{s}]", .{if (self.cppn_out[1] > 0) "enabled" else "disabled"});
        }
    }
};

/// QuadNode defines a quad-tree node to model 4 dimensional hypercube.
pub const QuadNode = struct {
    /// The X coordinates of center of this quad-tree node's square.
    x: f64,
    /// The Y coordinates of center of this quad-tree node's square.
    y: f64,
    /// The width of this quad-tree node's square.
    width: f64,
    // The CPPN outputs for this node.
    cppn_out: []f64,
    /// The level of this node in the quad-tree.
    level: usize,
    /// The children of this node.
    nodes: std.ArrayList(*QuadNode),
    node: std.DoublyLinkedList.Node = .{},

    /// Initializes a new QuadNode with the given coordinates, width, and level.
    pub fn init(allocator: std.mem.Allocator, x: f64, y: f64, width: f64, level: usize) !*QuadNode {
        const self = try allocator.create(QuadNode);
        self.* = .{
            .x = x,
            .y = y,
            .width = width,
            .cppn_out = try allocator.alloc(f64, 1),
            .level = level,
            .nodes = .empty,
        };
        self.cppn_out[0] = 0;
        return self;
    }

    /// Returns the weight for this QuadNode (weight derived from QuadNode's CPPN outputs).
    pub fn weight(self: *QuadNode) f64 {
        return self.cppn_out[0];
    }

    /// Frees all associated memory.
    pub fn deinit(self: *QuadNode, allocator: std.mem.Allocator) void {
        allocator.free(self.cppn_out);
        for (self.nodes.items) |n| n.deinit(allocator);
        self.nodes.deinit(allocator);
        allocator.destroy(self);
    }

    /// Formats QuadNode for printing to writer.
    pub fn format(self: QuadNode, writer: *std.Io.Writer) !void {
        try writer.print("(({d}, {d}), {d}) = {any} at {d}", .{ self.x, self.y, self.width, self.cppn_out, self.level });
    }
};
