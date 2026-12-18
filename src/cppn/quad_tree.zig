const std = @import("std");

/// The hash map context for `PointF` keys: points are equal when their coordinates are, with -0 and 0 the same.
pub const PointFContext = struct {
    /// Bit pattern used for hashing and equality.
    /// -0 is folded into 0 so both find the same entry.
    fn bits(v: f64) u64 {
        const n: f64 = if (v == 0) 0 else v;
        return @bitCast(n);
    }

    /// Hashes the point's coordinates, with -0 hashed as 0.
    pub fn hash(_: PointFContext, p: PointF) u64 {
        const key = [3]u64{ bits(p.x), bits(p.y), bits(p.z) };
        return std.hash.Wyhash.hash(0, std.mem.asBytes(&key));
    }

    /// Returns whether the points have the same coordinates.
    pub fn eql(_: PointFContext, a: PointF, b: PointF) bool {
        return bits(a.x) == bits(b.x) and bits(a.y) == bits(b.y) and bits(a.z) == bits(b.z);
    }
};

/// A hash map keyed by PointF value (x, y and z).
pub fn PointFMap(comptime V: type) type {
    return std.HashMapUnmanaged(PointF, V, PointFContext, std.hash_map.default_max_load_percentage);
}

/// PointF defines a point with `f64` precision coordinates.
pub const PointF = struct {
    /// The X coordinate of this point.
    x: f64,
    /// The Y coordinate of this point.
    y: f64,
    /// The Z coordinate of this point.
    z: f64 = 0,

    /// Allocates a new PointF with the given X and Y coordinates (Z is 0). The caller owns it.
    pub fn init(allocator: std.mem.Allocator, x: f64, y: f64) !*PointF {
        return initZ(allocator, x, y, 0);
    }

    /// Allocates a new PointF with the given X, Y and Z coordinates. The caller owns it.
    pub fn initZ(allocator: std.mem.Allocator, x: f64, y: f64, z: f64) !*PointF {
        const self = try allocator.create(PointF);
        self.* = .{
            .x = x,
            .y = y,
            .z = z,
        };
        return self;
    }

    /// Frees the PointF.
    pub fn deinit(self: *const PointF, allocator: std.mem.Allocator) void {
        allocator.destroy(self);
    }

    /// Writes the point as `(x, y, z)`.
    pub fn format(self: PointF, writer: *std.Io.Writer) !void {
        try writer.print("({d}, {d}, {d})", .{ self.x, self.y, self.z });
    }
};

/// A connection between two points of the substrate, a point in the 6 dimensional hypercube of the source (x1, y1, z1)
/// and target (x2, y2, z2) coordinates, with the CPPN outputs for it.
pub const QuadPoint = struct {
    /// The X coordinate of the source point.
    x1: f64,
    /// The X coordinate of the target point.
    x2: f64,
    /// The Y coordinate of the source point.
    y1: f64,
    /// The Y coordinate of the target point.
    y2: f64,
    /// The Z coordinate of the source point.
    z1: f64,
    /// The Z coordinate of the target point.
    z2: f64,
    /// The connection weight (the node's first CPPN output).
    weight: f64,
    /// The Link Expression Output value (the node's second CPPN output, or 1 when the CPPN has no LEO output).
    leo: f64,

    /// Allocates a new QuadPoint with the given source (x1, y1, z1) and target (x2, y2, z2) coordinates, taking the
    /// weight and LEO values from the node's CPPN outputs. The caller owns it.
    pub fn init(allocator: std.mem.Allocator, x1: f64, y1: f64, z1: f64, x2: f64, y2: f64, z2: f64, node: *const QuadNode) !*QuadPoint {
        const self = try allocator.create(QuadPoint);
        self.* = .{
            .x1 = x1,
            .y1 = y1,
            .z1 = z1,
            .x2 = x2,
            .y2 = y2,
            .z2 = z2,
            .weight = node.weight(),
            .leo = node.leo(),
        };
        return self;
    }

    /// Frees the QuadPoint.
    pub fn deinit(self: *const QuadPoint, allocator: std.mem.Allocator) void {
        allocator.destroy(self);
    }

    /// Writes the source and target coordinates and the weight, followed by `[enabled]` or `[disabled]` when the LEO
    /// value is not negative.
    pub fn format(self: QuadPoint, writer: *std.Io.Writer) !void {
        try writer.print("(({d}, {d}, {d}),({d}, {d}, {d})) = {d}", .{ self.x1, self.y1, self.z1, self.x2, self.y2, self.z2, self.weight });
        if (self.leo >= 0) {
            try writer.print(" [{s}]", .{if (self.leo > 0) "enabled" else "disabled"});
        }
    }
};

/// A node of the quad-tree that divides the substrate's hypercube: a square region, its CPPN outputs, and its four
/// children once divided.
pub const QuadNode = struct {
    /// The X coordinates of center of this quad-tree node's square.
    x: f64,
    /// The Y coordinates of center of this quad-tree node's square.
    y: f64,
    /// The Z coordinates of center of this quad-tree node's square.
    z: f64 = 0,
    /// The width of this quad-tree node's square.
    width: f64,
    /// The height of this quad-tree node's square.
    height: f64,
    /// The CPPN outputs for this node.
    cppn_out: []f64,
    /// The level of this node in the quad-tree.
    level: usize,
    /// The children of this node.
    nodes: std.ArrayList(*QuadNode),
    /// The node's link in the queue of the breadth-first traversal of the quad-tree.
    node: std.DoublyLinkedList.Node = .{},

    /// Allocates a new QuadNode centered at (`x`, `y`) (Z is 0), with the given width, height and level in the
    /// quad-tree, and a CPPN output of 0. The caller owns it.
    pub fn init(allocator: std.mem.Allocator, x: f64, y: f64, width: f64, height: f64, level: usize) !*QuadNode {
        return initZ(allocator, x, y, 0, width, height, level);
    }

    /// Allocates a new QuadNode centered at (`x`, `y`, `z`), with the given width, height and level in the quad-tree,
    /// and a CPPN output of 0. The caller owns it.
    pub fn initZ(allocator: std.mem.Allocator, x: f64, y: f64, z: f64, width: f64, height: f64, level: usize) !*QuadNode {
        const self = try allocator.create(QuadNode);
        errdefer allocator.destroy(self);
        self.* = .{
            .x = x,
            .y = y,
            .z = z,
            .width = width,
            .height = height,
            .cppn_out = try allocator.alloc(f64, 1),
            .level = level,
            .nodes = .empty,
        };
        self.cppn_out[0] = 0;
        return self;
    }

    /// Returns the weight for this QuadNode (weight derived from QuadNode's CPPN outputs).
    pub fn weight(self: *const QuadNode) f64 {
        return self.cppn_out[0];
    }

    /// Returns the Link Expression Output (LEO) value of this QuadNode, or 1 (link always enabled) when the
    /// CPPN has no LEO output.
    pub fn leo(self: *const QuadNode) f64 {
        return if (self.cppn_out.len > 1) self.cppn_out[1] else 1;
    }

    /// Returns true when the CPPN outputs of this QuadNode include a LEO value.
    pub fn hasLeo(self: *const QuadNode) bool {
        return self.cppn_out.len > 1;
    }

    /// Frees the CPPN outputs, the children and the QuadNode itself.
    pub fn deinit(self: *QuadNode, allocator: std.mem.Allocator) void {
        allocator.free(self.cppn_out);
        for (self.nodes.items) |n| n.deinit(allocator);
        self.nodes.deinit(allocator);
        allocator.destroy(self);
    }

    /// Writes the center, size, CPPN outputs and level of the QuadNode.
    pub fn format(self: QuadNode, writer: *std.Io.Writer) !void {
        try writer.print("(({d}, {d}, {d}), {d} x {d}) = {any} at {d}", .{ self.x, self.y, self.z, self.width, self.height, self.cppn_out, self.level });
    }
};

test "PointF hashes and compares by x, y and z" {
    var map: PointFMap(usize) = .empty;
    defer map.deinit(std.testing.allocator);
    try map.put(std.testing.allocator, .{ .x = 0.5, .y = -0.5 }, 1);
    try map.put(std.testing.allocator, .{ .x = 0.5, .y = -0.5, .z = 1 }, 2);
    try std.testing.expectEqual(@as(usize, 2), map.count());
    try std.testing.expectEqual(@as(usize, 1), map.get(.{ .x = 0.5, .y = -0.5, .z = -0.0 }).?);
    try std.testing.expectEqual(@as(usize, 2), map.get(.{ .x = 0.5, .y = -0.5, .z = 1 }).?);
}

test "QuadPoint takes weight and LEO from the QuadNode" {
    const allocator = std.testing.allocator;
    var node = try QuadNode.initZ(allocator, 0.25, -0.25, 0.5, 0.5, 0.5, 2);
    defer node.deinit(allocator);
    try std.testing.expect(!node.hasLeo());
    try std.testing.expectEqual(@as(f64, 1), node.leo());

    allocator.free(node.cppn_out);
    node.cppn_out = try allocator.dupe(f64, &.{ 0.7, 0 });
    try std.testing.expect(node.hasLeo());

    var qp = try QuadPoint.init(allocator, 1, 2, 3, node.x, node.y, node.z, node);
    defer qp.deinit(allocator);
    try std.testing.expectEqual(@as(f64, 0.7), qp.weight);
    try std.testing.expectEqual(@as(f64, 0), qp.leo);
    try std.testing.expectEqual(@as(f64, 3), qp.z1);
    try std.testing.expectEqual(@as(f64, 0.5), qp.z2);

    var buf: [128]u8 = undefined;
    const str = try std.fmt.bufPrint(&buf, "{f}", .{qp.*});
    try std.testing.expectEqualStrings("((1, 2, 3),(0.25, -0.25, 0.5)) = 0.7 [disabled]", str);
}
