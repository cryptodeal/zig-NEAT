const std = @import("std");
const neat_log = @import("../log.zig");

const NodeNeuronType = @import("../network/root.zig").NodeNeuronType;
const PointF = @import("quad_tree.zig").PointF;

/// The standard SubstrateLayout interface.
pub const SubstrateLayout = struct {
    const Self = @This();
    /// The type erased pointer to the layout implementation.
    ptr: *anyopaque,
    /// The layout implementation's functions.
    vtable: *const VTable,

    /// The functions a layout implements; see the methods of `SubstrateLayout` that call them.
    pub const VTable = struct {
        /// Returns the coordinates of the neuron with the given index and type.
        nodePosition: *const fn (*anyopaque, allocator: std.mem.Allocator, index: usize, n_type: NodeNeuronType) anyerror!*PointF,
        /// Returns the number of bias neurons.
        bias_count: *const fn (*anyopaque) usize,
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

    /// Return number of BIAS neurons in the layout.
    pub fn bias_count(self: Self) usize {
        return self.vtable.bias_count(self.ptr);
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

    /// Initializes a new SubstrateLayout from the provided pointer to implementation.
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

            fn bias_count(ctx: *anyopaque) usize {
                const self: Ptr = @ptrCast(@alignCast(ctx));
                return self.bias_count();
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
                .bias_count = impl.bias_count,
                .inputCount = impl.inputCount,
                .hiddenCount = impl.hiddenCount,
                .outputCount = impl.outputCount,
                .deinit = impl.deinit,
            },
        };
    }
};

/// GridSubstrateLayout defines grid substrate layout.
pub const GridSubstrateLayout = struct {
    /// The number of bias nodes encoded in this substrate.
    num_bias: usize,
    /// The number of input nodes encoded in this substrate.
    num_input: usize,
    /// The number of hidden nodes encoded in this substrate.
    num_hidden: usize,
    /// The number of output nodes encoded in this substrate.
    num_output: usize,

    /// The input coordinates increment.
    input_delta: f64 = 0,
    /// The hidden coordinates increment.
    hidden_delta: f64 = 0,
    /// The output coordinates increment.
    output_delta: f64 = 0,

    /// Initializes a new GridSubstrateLayout with specified number of nodes to create layout for.
    pub fn init(allocator: std.mem.Allocator, num_bias: usize, num_input: usize, num_output: usize, num_hidden: usize) !*GridSubstrateLayout {
        var self = try allocator.create(GridSubstrateLayout);
        self.* = .{
            .num_bias = num_bias,
            .num_input = num_input,
            .num_hidden = num_hidden,
            .num_output = num_output,
        };
        if (num_input != 0) {
            self.input_delta = 2 / @as(f64, @floatFromInt(num_input));
        }
        if (num_hidden != 0) {
            self.hidden_delta = 2 / @as(f64, @floatFromInt(num_hidden));
        }
        if (num_output != 0) {
            self.output_delta = 2 / @as(f64, @floatFromInt(num_output));
        }
        return self;
    }

    /// Frees the GridSubstrateLayout.
    pub fn deinit(self: *const GridSubstrateLayout, allocator: std.mem.Allocator) void {
        allocator.destroy(self);
    }

    /// Returns coordinates of the neuron with specified index [0; count) and type.
    pub fn nodePosition(self: *const GridSubstrateLayout, allocator: std.mem.Allocator, index: usize, n_type: NodeNeuronType) !*PointF {
        var point = try PointF.init(allocator, 0, 0);
        errdefer point.deinit(allocator);
        var delta: f64 = undefined;
        var count: usize = undefined;
        switch (n_type) {
            .bias => {
                if (index < self.num_bias) {
                    return point; // BIAS always located at (0, 0)
                } else {
                    neat_log.debug("the BIAS index is out of range\n", .{});
                    return error.BiasIndexOutOfRange;
                }
            },
            .hidden => {
                delta = self.hidden_delta;
                count = self.num_hidden;
            },
            .input => {
                delta = self.input_delta;
                count = self.num_input;
                point.y = -1;
            },
            .output => {
                delta = self.output_delta;
                count = self.num_output;
                point.y = 1;
            },
        }

        if (index >= count) {
            neat_log.debug("neuron index is out of range\n", .{});
            return error.NeuronIndexOutOfRange;
        }
        // calculate X position
        point.x = -1 + delta / 2; // the initial position with half delta shift
        point.x += @as(f64, @floatFromInt(index)) * delta;
        return point;
    }

    /// Return number of BIAS neurons in the layout.
    pub fn bias_count(self: *const GridSubstrateLayout) usize {
        return self.num_bias;
    }

    /// Return number of INPUT neurons in the layout.
    pub fn inputCount(self: *const GridSubstrateLayout) usize {
        return self.num_input;
    }

    /// Return number of HIDDEN neurons in the layout.
    pub fn hiddenCount(self: *const GridSubstrateLayout) usize {
        return self.num_hidden;
    }

    /// Return number of OUTPUT neurons in the layout.
    pub fn outputCount(self: *const GridSubstrateLayout) usize {
        return self.num_output;
    }
};

// test utils/unit tests

fn checkNeuronLayoutPositions(allocator: std.mem.Allocator, positions: []const f64, n_type: NodeNeuronType, layout: SubstrateLayout) !void {
    const count = positions.len / 2;
    var i: usize = 0;
    while (i < count) : (i += 1) {
        var pos = try layout.nodePosition(allocator, i, n_type);
        defer pos.deinit(allocator);
        try std.testing.expectEqual(positions[i * 2], pos.x);
        try std.testing.expectEqual(positions[i * 2 + 1], pos.y);
    }
}

test "SubstrateLayout node position" {
    const allocator = std.testing.allocator;
    const bias_count: usize = 1;
    const input_count: usize = 4;
    const hidden_count: usize = 2;
    const output_count: usize = 2;

    var layout: SubstrateLayout = .init(try GridSubstrateLayout.init(allocator, bias_count, input_count, output_count, hidden_count));
    defer layout.deinit(allocator);

    // check BIAS
    try checkNeuronLayoutPositions(allocator, &.{ 0, 0 }, .bias, layout);
    try std.testing.expectError(error.BiasIndexOutOfRange, layout.nodePosition(allocator, 1, .bias));

    // check INPUT
    try checkNeuronLayoutPositions(allocator, &.{ -0.75, -1, -0.25, -1, 0.25, -1, 0.75, -1 }, .input, layout);
    try std.testing.expectError(error.NeuronIndexOutOfRange, layout.nodePosition(allocator, input_count, .input));

    // check HIDDEN
    try checkNeuronLayoutPositions(allocator, &.{ -0.5, 0, 0.5, 0 }, .hidden, layout);
    try std.testing.expectError(error.NeuronIndexOutOfRange, layout.nodePosition(allocator, hidden_count, .hidden));

    // check OUTPUT
    try checkNeuronLayoutPositions(allocator, &.{ -0.5, 1, 0.5, 1 }, .output, layout);
    try std.testing.expectError(error.NeuronIndexOutOfRange, layout.nodePosition(allocator, output_count, .output));
}
