//! The standard GenerationEvaluator interface.

const std = @import("std");

const Trial = @import("trial.zig").Trial;
const Generation = @import("generation.zig").Generation;
const Options = @import("../opts.zig").Options;
const Population = @import("../genetics/population.zig").Population;

const Self = @This();

/// The type erased pointer to the GenerationEvaluator implementation.
ptr: *anyopaque,
/// The GenerationEvaluator implementation's functions.
vtable: *const VTable,

/// The functions a GenerationEvaluator implements.
pub const VTable = struct {
    /// Invoked to evaluate one generation of population of organisms
    /// within given execution context.
    generationEvaluate: *const fn (*anyopaque, allocator: std.mem.Allocator, io: std.Io, rand: std.Random, opts: *Options, pop: *Population, epoch: *Generation) anyerror!void,
};

/// Invoked to evaluate one generation of population of organisms within given execution context.
pub fn generationEvaluate(self: Self, allocator: std.mem.Allocator, io: std.Io, rand: std.Random, opts: *Options, pop: *Population, epoch: *Generation) !void {
    try self.vtable.generationEvaluate(self.ptr, allocator, io, rand, opts, pop, epoch);
}

/// Initializes a new GenerationEvaluator from the provided pointer to implementation.
pub fn init(generation_evaluator: anytype) Self {
    const Ptr = @TypeOf(generation_evaluator);
    const PtrInfo = @typeInfo(Ptr);
    std.debug.assert(PtrInfo == .pointer); // Must be a pointer
    std.debug.assert(PtrInfo.pointer.size == .one); // Must be a single-item pointer
    std.debug.assert(@typeInfo(PtrInfo.pointer.child) == .@"struct"); // Must point to a struct
    const impl = struct {
        fn generationEvaluate(ctx: *anyopaque, allocator: std.mem.Allocator, io: std.Io, rand: std.Random, opts: *Options, pop: *Population, epoch: *Generation) !void {
            const self: Ptr = @ptrCast(@alignCast(ctx));
            try self.generationEvaluate(allocator, io, rand, opts, pop, epoch);
        }
    };
    return .{
        .ptr = generation_evaluator,
        .vtable = &.{
            .generationEvaluate = impl.generationEvaluate,
        },
    };
}
