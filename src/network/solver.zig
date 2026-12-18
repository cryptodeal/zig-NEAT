//! The standard Solver interface.

const std = @import("std");

/// The Solver interface type.
pub const Self = @This();

/// The type erased pointer to the Solver implementation.
ptr: *anyopaque,
/// The Solver implementation's functions.
vtable: *const VTable,

/// The functions a Solver implements; see the methods that call them.
pub const VTable = struct {
    /// Propagates activation wave through all Network nodes by the provided number of steps in forward direction.
    /// Normally the number of steps should be equal to the activation depth of the Network.
    /// Returns true if activation wave passed from all inputs to the output nodes.
    forwardSteps: *const fn (*anyopaque, allocator: std.mem.Allocator, steps: usize) anyerror!bool,

    /// Propagates activation wave through all Network nodes by the provided number of steps by recursion from output nodes
    /// Returns true if activation wave passed from all inputs to the output nodes.
    recursiveSteps: *const fn (*anyopaque, allocator: std.mem.Allocator) anyerror!bool,

    /// Attempts to relax Network given number of steps until giving up. The Network is considered relaxed when absolute
    /// value of the change at any given point is less than `max_allowed_signal_delta` during activation waves propagation.
    /// If `max_allowed_signal_delta` value is less than or equal to 0, the method will return true without checking for relaxation.
    relax: *const fn (*anyopaque, allocator: std.mem.Allocator, max_steps: usize, max_allowed_signal_delta: f64) anyerror!bool,

    /// Flushes Network state by removing all current activations. Returns true if Network flushed successfully or
    /// error.
    flush: *const fn (*anyopaque) anyerror!bool,

    /// Loads the sensor values into the network's input nodes.
    loadSensors: *const fn (*anyopaque, inputs: []f64) anyerror!void,

    /// Read output values from the output nodes of the Network.
    readOutputs: *const fn (*anyopaque, allocator: std.mem.Allocator) anyerror![]f64,

    /// Returns the total number of neural units in the Network.
    nodeCount: *const fn (*anyopaque) usize,

    /// Returns the total number of links between nodes in the Network.
    linkCount: *const fn (*anyopaque) usize,

    /// Frees the solver implementation.
    deinit: *const fn (*anyopaque, allocator: std.mem.Allocator) void,
};

// define interface methods wrapping vtable calls

/// Propagates activation wave through all Network nodes by the provided number of steps in forward direction.
/// Normally the number of steps should be equal to the activation depth of the Network.
/// Returns true if activation wave passed from all inputs to the output nodes.
pub fn forwardSteps(self: Self, allocator: std.mem.Allocator, steps: usize) !bool {
    return self.vtable.forwardSteps(self.ptr, allocator, steps);
}

/// Propagates activation wave through all Network nodes by the provided number of steps by recursion from output nodes
/// Returns true if activation wave passed from all inputs to the output nodes.
pub fn recursiveSteps(self: Self, allocator: std.mem.Allocator) !bool {
    return self.vtable.recursiveSteps(self.ptr, allocator);
}

/// Attempts to relax Network a given number of steps until giving up. The Network is considered relaxed when absolute
/// value of the change at any given point is less than `max_allowed_signal_delta` during activation waves propagation.
/// If `max_allowed_signal_delta` value is less than or equal to 0, the method will return true without checking for relaxation.
pub fn relax(self: Self, allocator: std.mem.Allocator, max_steps: usize, max_allowed_signal_delta: f64) !bool {
    return self.vtable.relax(self.ptr, allocator, max_steps, max_allowed_signal_delta);
}

/// Flushes Network state by removing all current activations. Returns true if Network flushed successfully or
/// error.
pub fn flush(self: Self) !bool {
    return self.vtable.flush(self.ptr);
}

/// Loads the sensor values into the network's input nodes. See the implementation for how bias values are handled.
pub fn loadSensors(self: Self, inputs: []f64) !void {
    return self.vtable.loadSensors(self.ptr, inputs);
}

/// Returns the activation values of the network's output nodes. The caller owns the result.
pub fn readOutputs(self: Self, allocator: std.mem.Allocator) ![]f64 {
    return self.vtable.readOutputs(self.ptr, allocator);
}

/// Returns the total number of neural units in the Network.
pub fn nodeCount(self: Self) usize {
    return self.vtable.nodeCount(self.ptr);
}

/// Returns the total number of links between nodes in the Network.
pub fn linkCount(self: Self) usize {
    return self.vtable.linkCount(self.ptr);
}

/// Frees the solver implementation (calls its `deinit`).
pub fn deinit(self: Self, allocator: std.mem.Allocator) void {
    return self.vtable.deinit(self.ptr, allocator);
}

/// Initializes a new Solver from the provided pointer to implementation.
pub fn init(network_solver: anytype) Self {
    const Ptr = @TypeOf(network_solver);
    const PtrInfo = @typeInfo(Ptr);
    std.debug.assert(PtrInfo == .pointer); // Must be a pointer
    std.debug.assert(PtrInfo.pointer.size == .one); // Must be a single-item pointer
    std.debug.assert(@typeInfo(PtrInfo.pointer.child) == .@"struct"); // Must point to a struct
    const impl = struct {
        fn forwardSteps(ctx: *anyopaque, allocator: std.mem.Allocator, steps: usize) !bool {
            const self: Ptr = @ptrCast(@alignCast(ctx));
            return self.forwardSteps(allocator, steps);
        }

        fn recursiveSteps(ctx: *anyopaque, allocator: std.mem.Allocator) !bool {
            const self: Ptr = @ptrCast(@alignCast(ctx));
            return self.recursiveSteps(allocator);
        }

        fn relax(ctx: *anyopaque, allocator: std.mem.Allocator, max_steps: usize, max_allowed_signal_delta: f64) !bool {
            const self: Ptr = @ptrCast(@alignCast(ctx));
            return self.relax(allocator, max_steps, max_allowed_signal_delta);
        }

        fn flush(ctx: *anyopaque) !bool {
            const self: Ptr = @ptrCast(@alignCast(ctx));
            return self.flush();
        }

        fn loadSensors(ctx: *anyopaque, inputs: []const f64) !void {
            const self: Ptr = @ptrCast(@alignCast(ctx));
            try self.loadSensors(inputs);
        }

        fn readOutputs(ctx: *anyopaque, allocator: std.mem.Allocator) ![]f64 {
            const self: Ptr = @ptrCast(@alignCast(ctx));
            return self.readOutputs(allocator);
        }

        fn nodeCount(ctx: *anyopaque) usize {
            const self: Ptr = @ptrCast(@alignCast(ctx));
            return self.nodeCount();
        }

        fn linkCount(ctx: *anyopaque) usize {
            const self: Ptr = @ptrCast(@alignCast(ctx));
            return self.linkCount();
        }

        fn deinit(ctx: *anyopaque, allocator: std.mem.Allocator) void {
            const self: Ptr = @ptrCast(@alignCast(ctx));
            self.deinit(allocator);
        }
    };

    return .{
        .ptr = network_solver,
        .vtable = &.{
            .forwardSteps = impl.forwardSteps,
            .recursiveSteps = impl.recursiveSteps,
            .relax = impl.relax,
            .flush = impl.flush,
            .loadSensors = impl.loadSensors,
            .readOutputs = impl.readOutputs,
            .nodeCount = impl.nodeCount,
            .linkCount = impl.linkCount,
            .deinit = impl.deinit,
        },
    };
}
