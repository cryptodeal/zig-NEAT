const std = @import("std");
const neat_log = @import("../log.zig");

const NodeNeuronType = @import("../network/root.zig").NodeNeuronType;
const PointFMap = @import("quad_tree.zig").PointFMap;
const PointF = @import("quad_tree.zig").PointF;

/// The standard EvolvableSubstrateLayout interface.
pub const EvolvableSubstrateLayout = struct {
    const Self = @This();
    /// The type erased pointer to the layout implementation.
    ptr: *anyopaque,
    /// The layout implementation's functions.
    vtable: *const VTable,

    /// The functions a layout implements; see the methods of `EvolvableSubstrateLayout` that call them.
    pub const VTable = struct {
        /// Returns the coordinates of the neuron with the given index and type.
        nodePosition: *const fn (*anyopaque, allocator: std.mem.Allocator, index: usize, n_type: NodeNeuronType) anyerror!*PointF,
        /// Adds a hidden node at the position and returns its index.
        addHiddenNode: *const fn (*anyopaque, allocator: std.mem.Allocator, position: *PointF) anyerror!usize,
        /// Returns the index of the hidden node at the position.
        indexOfHidden: *const fn (*anyopaque, position: *PointF) anyerror!usize,
        /// Returns the number of input neurons.
        inputCount: *const fn (*anyopaque) usize,
        /// Returns the number of hidden neurons.
        hiddenCount: *const fn (*anyopaque) usize,
        /// Returns the number of output neurons.
        outputCount: *const fn (*anyopaque) usize,
        /// Frees the layout and all associated memory.
        deinit: *const fn (*anyopaque, allocator: std.mem.Allocator) void,
    };

    /// Returns coordinates of the neuron with specified index [0; count) and type.
    pub fn nodePosition(self: Self, allocator: std.mem.Allocator, index: usize, n_type: NodeNeuronType) anyerror!*PointF {
        return try self.vtable.nodePosition(self.ptr, allocator, index, n_type);
    }

    /// Adds new hidden node to the substrate.
    /// Returns the index of added hidden neuron or error if failed.
    pub fn addHiddenNode(self: Self, allocator: std.mem.Allocator, position: *PointF) anyerror!usize {
        return try self.vtable.addHiddenNode(self.ptr, allocator, position);
    }

    /// Returns index of hidden node at specified position or error if not found.
    pub fn indexOfHidden(self: Self, position: *PointF) !usize {
        return self.vtable.indexOfHidden(self.ptr, position);
    }

    /// Returns number of INPUT neurons in the layout.
    pub fn inputCount(self: Self) usize {
        return self.vtable.inputCount(self.ptr);
    }

    /// Returns number of HIDDEN neurons in the layout.
    pub fn hiddenCount(self: Self) usize {
        return self.vtable.hiddenCount(self.ptr);
    }

    /// Returns number of OUTPUT neurons in the layout.
    pub fn outputCount(self: Self) usize {
        return self.vtable.outputCount(self.ptr);
    }

    /// Frees the layout implementation (calls its `deinit`).
    pub fn deinit(self: Self, allocator: std.mem.Allocator) void {
        return self.vtable.deinit(self.ptr, allocator);
    }

    /// Initializes a new EvolvableSubstrateLayout from the provided pointer to implementation.
    pub fn init(es_layout: anytype) Self {
        const Ptr = @TypeOf(es_layout);
        const PtrInfo = @typeInfo(Ptr);
        std.debug.assert(PtrInfo == .pointer); // Must be a pointer
        std.debug.assert(PtrInfo.pointer.size == .one); // Must be a single-item pointer
        std.debug.assert(@typeInfo(PtrInfo.pointer.child) == .@"struct"); // Must point to a struct
        const impl = struct {
            fn nodePosition(ctx: *anyopaque, allocator: std.mem.Allocator, index: usize, n_type: NodeNeuronType) !*PointF {
                const self: Ptr = @ptrCast(@alignCast(ctx));
                return self.nodePosition(allocator, index, n_type);
            }

            fn addHiddenNode(ctx: *anyopaque, allocator: std.mem.Allocator, position: *PointF) !usize {
                const self: Ptr = @ptrCast(@alignCast(ctx));
                return self.addHiddenNode(allocator, position);
            }

            fn indexOfHidden(ctx: *anyopaque, position: *const PointF) !usize {
                const self: Ptr = @ptrCast(@alignCast(ctx));
                return self.indexOfHidden(position);
            }

            fn inputCount(ctx: *anyopaque) usize {
                const self: Ptr = @ptrCast(@alignCast(ctx));
                return self.inputCount();
            }

            fn hiddenCount(ctx: *anyopaque) usize {
                const self: Ptr = @ptrCast(@alignCast(ctx));
                return self.hiddenCount();
            }

            fn outputCount(ctx: *anyopaque) usize {
                const self: Ptr = @ptrCast(@alignCast(ctx));
                return self.outputCount();
            }

            fn deinit(ctx: *anyopaque, allocator: std.mem.Allocator) void {
                const self: Ptr = @ptrCast(@alignCast(ctx));
                return self.deinit(allocator);
            }
        };
        return .{
            .ptr = es_layout,
            .vtable = &.{
                .nodePosition = impl.nodePosition,
                .addHiddenNode = impl.addHiddenNode,
                .indexOfHidden = impl.indexOfHidden,
                .inputCount = impl.inputCount,
                .hiddenCount = impl.hiddenCount,
                .outputCount = impl.outputCount,
                .deinit = impl.deinit,
            },
        };
    }
};

/// MappedEvolvableSubstrateLayout implements the EvolvableSubstrateLayout interface.
pub const MappedEvolvableSubstrateLayout = struct {
    /// The map to hold binding between hidden node and its index for fast search.
    h_nodes_map: PointFMap(usize), // stores pointer as usize and index
    /// The list of all known hidden nodes in specific order.
    h_nodes_list: std.ArrayList(*PointF),
    /// The number of input nodes encoded in this substrate.
    in_count: usize,
    /// The number of output nodes encoded in this substrate.
    out_count: usize,
    /// The input coordinates increment.
    input_delta: f64,
    /// The output coordinates increment.
    output_delta: f64,

    /// Creates new instance with given input and output neurons count.
    pub fn init(allocator: std.mem.Allocator, in_count: usize, out_count: usize) !*MappedEvolvableSubstrateLayout {
        if (in_count == 0) {
            neat_log.debug("the number of input neurons can not be ZERO\n", .{});
            return error.InvalidInputCount;
        }
        if (out_count == 0) {
            neat_log.debug("the number of output neurons can not be ZERO\n", .{});
            return error.InvalidOutputCount;
        }
        const l = try allocator.create(MappedEvolvableSubstrateLayout);
        l.* = .{
            .h_nodes_map = .empty,
            .h_nodes_list = .empty,
            .in_count = in_count,
            .out_count = out_count,
            .input_delta = 2 / @as(f64, @floatFromInt(in_count)),
            .output_delta = 2 / @as(f64, @floatFromInt(out_count)),
        };
        return l;
    }

    /// Frees the hidden nodes, the map of their positions and the layout itself.
    pub fn deinit(self: *MappedEvolvableSubstrateLayout, allocator: std.mem.Allocator) void {
        self.h_nodes_map.deinit(allocator);
        for (self.h_nodes_list.items) |n| n.deinit(allocator);
        self.h_nodes_list.deinit(allocator);
        allocator.destroy(self);
    }

    /// Returns coordinates of the neuron with specified index [0; count) and type.
    pub fn nodePosition(self: *const MappedEvolvableSubstrateLayout, allocator: std.mem.Allocator, index: usize, n_type: NodeNeuronType) !*PointF {
        var y: f64 = 0;
        var delta: f64 = 0;
        var count: usize = 0;

        switch (n_type) {
            .bias => {
                neat_log.debug("the BIAS neurons is not supported by Evolvable Substrate\n", .{});
                return error.BiasNeuronsNotSupported;
            },
            .hidden => count = self.h_nodes_list.items.len,
            .input => {
                delta = self.input_delta;
                count = self.in_count;
                y = -1;
            },
            .output => {
                delta = self.output_delta;
                count = self.out_count;
                y = 1;
            },
        }

        if (index >= count) {
            neat_log.debug("neuron index is out of range\n", .{});
            return error.NeuronIndexOutOfRange;
        } else if (n_type == .hidden) {
            // return stored hidden neuron position
            return self.h_nodes_list.items[index];
        }

        var point = try PointF.init(allocator, 0, y);

        // calculate X position
        point.x = -1 + delta / 2; // the initial position with half delta shift
        point.x += @as(f64, @floatFromInt(index)) * delta;
        return point;
    }

    /// Adds new hidden node to the substrate.
    /// Returns the index of added hidden neuron or error if failed.
    pub fn addHiddenNode(self: *MappedEvolvableSubstrateLayout, allocator: std.mem.Allocator, position: *PointF) !usize {
        _ = self.indexOfHidden(position) catch {
            // add to the list and map it
            try self.h_nodes_list.append(allocator, position);
            const index = self.h_nodes_list.items.len - 1;
            try self.h_nodes_map.put(allocator, position.*, index);
            return index;
        };

        neat_log.debug("hidden node already exists at the position: {f}\n", .{position});
        return error.HiddenNodeAlreadyExists;
    }

    /// Returns index of hidden node at specified position or error if not found.
    pub fn indexOfHidden(self: *const MappedEvolvableSubstrateLayout, position: *const PointF) !usize {
        return self.h_nodes_map.get(position.*) orelse error.HiddenNodeNotFound;
    }

    /// Returns number of BIAS neurons in the layout.
    pub fn bias_count(_: *const MappedEvolvableSubstrateLayout) usize {
        // No BIAS nodes
        return 0;
    }

    /// Returns number of INPUT neurons in the layout.
    pub fn inputCount(self: *const MappedEvolvableSubstrateLayout) usize {
        return self.in_count;
    }

    /// Returns number of HIDDEN neurons in the layout.
    pub fn hiddenCount(self: *const MappedEvolvableSubstrateLayout) usize {
        return self.h_nodes_list.items.len;
    }

    /// Returns number of OUTPUT neurons in the layout.
    pub fn outputCount(self: *const MappedEvolvableSubstrateLayout) usize {
        return self.out_count;
    }

    /// Writes the number of input, hidden and output neurons of the layout.
    pub fn format(self: MappedEvolvableSubstrateLayout, writer: *std.Io.Writer) !void {
        try writer.print("MappedEvolvableSubstrateLayout:\n\tINPT: {d}\n\tHIDN: {d}\n\tOUTP: {d}", .{ self.inputCount(), self.hiddenCount(), self.outputCount() });
    }
};

/// Checks that the layout's neurons of type `n_type` are at `positions`, given as X and Y coordinates for each neuron
/// in index order (a test helper).
pub fn checkNeuronLayoutPositions(allocator: std.mem.Allocator, positions: []const f64, n_type: NodeNeuronType, layout: EvolvableSubstrateLayout) !void {
    const count = positions.len / 2;
    var i: usize = 0;
    while (i < count) : (i += 1) {
        var pos = try layout.nodePosition(allocator, i, n_type);
        defer pos.deinit(allocator);
        try std.testing.expectEqual(positions[i * 2], pos.x);
        try std.testing.expectEqual(positions[i * 2 + 1], pos.y);
    }
}

test "MappedEvolvableSubstrateLayout node position" {
    const allocator = std.testing.allocator;
    const input_count: usize = 4;
    const output_count: usize = 2;
    var layout: EvolvableSubstrateLayout = .init(try MappedEvolvableSubstrateLayout.init(allocator, input_count, output_count));
    defer layout.deinit(allocator);

    // check INPUT
    var d1 = [_]f64{ -0.75, -1, -0.25, -1, 0.25, -1, 0.75, -1 };
    try checkNeuronLayoutPositions(allocator, &d1, .input, layout);
    try std.testing.expectError(error.NeuronIndexOutOfRange, layout.nodePosition(allocator, input_count, .input));

    // check OUTPUT
    var d2 = [_]f64{ -0.5, 1, 0.5, 1 };
    try checkNeuronLayoutPositions(allocator, &d2, .output, layout);
    try std.testing.expectError(error.NeuronIndexOutOfRange, layout.nodePosition(allocator, output_count, .output));
}

test "MappedEvolvableSubstrateLayout add hidden node" {
    const allocator = std.testing.allocator;
    const input_count: usize = 4;
    const output_count: usize = 2;

    var layout: EvolvableSubstrateLayout = .init(try MappedEvolvableSubstrateLayout.init(allocator, input_count, output_count));
    defer layout.deinit(allocator);

    var index: usize = 0;
    var x: f64 = -0.7;
    while (x < 0.8) : (x += 0.1) {
        const point = try PointF.init(allocator, x, 0);
        const h_index = try layout.addHiddenNode(allocator, point);
        try std.testing.expectEqual(index, h_index);
        index += 1;
    }
    try std.testing.expectEqual(index, layout.hiddenCount());

    // test get hidden
    const delta: f64 = 0.0000000001;
    var i: usize = 0;
    while (i < index) : (i += 1) {
        x = -0.7 + @as(f64, @floatFromInt(i)) * 0.1;
        const h_point = try layout.nodePosition(allocator, i, .hidden);
        try std.testing.expectApproxEqAbs(x, h_point.x, delta);
        try std.testing.expectApproxEqAbs(@as(f64, 0), h_point.y, delta);
    }

    // test index of
    index = 0;
    x = -0.7;
    while (x < 0.8) : (x += 0.1) {
        var point = try PointF.init(allocator, x, 0);
        defer point.deinit(allocator);
        const h_index = try layout.indexOfHidden(point);
        try std.testing.expectEqual(index, h_index);
        index += 1;
    }
}
