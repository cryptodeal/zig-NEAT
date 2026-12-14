const builtin = @import("builtin");
const std = @import("std");

fn customLog(
    comptime level: std.log.Level,
    comptime scope: @TypeOf(.EnumLiteral),
    comptime format: []const u8,
    args: anytype,
) void {
    // logging to `stderr` from tests causes test to not exit cleanly regardless of test outcome
    if (builtin.is_test) return;
    std.log.defaultLog(level, scope, "[" ++ level.asText() ++ "] " ++ format ++ "\n", args) catch {};
}

pub const std_options: std.Options = .{
    .logFn = customLog,
};

const options = @import("opts.zig");
const trait = @import("trait.zig");

/// Experiment data structures and functions, which
/// are used to evaluate NEAT against a given problem.
pub const experiment = @import("experiment/root.zig");

/// Graph data structure and utility functions.
pub const graph = @import("graph/root.zig");

/// Compositional Pattern Producing Network (CPPN) implementation,
/// which is utilized for Hypercube-based NEAT algorithms.
pub const cppn = @import("cppn/root.zig");

/// Genetic Evolution data structures and utility functions.
pub const genetics = @import("genetics/root.zig");

/// Activation functions and math utility functions.
pub const math = @import("math/root.zig");

/// Artificial Neural Network data structures and functions.
pub const network = @import("network/root.zig");

/// Novelty Search data structures and functions.
pub const ns = @import("ns/root.zig");

/// File IO utility functions.
pub const utils = @import("utils/utils.zig");

/// Defines the type of Epoch Executor to use.
pub const EpochExecutorType = options.EpochExecutorType;
/// Defines the method used to calculate Genome compatability.
pub const GenomeCompatibilityMethod = options.GenomeCompatibilityMethod;
/// The NEAT algorithm options.
pub const Options = options.Options;
/// The HyperNEAT algorithm execution options.
pub const HyperNEATContext = options.HyperNEATContext;
/// The ES-HyperNEAT algorithm execution options.
pub const ESHyperNEATContext = options.ESHyperNEATContext;

/// Wraps `std.log` to provide granulated control of logging outputs.
pub const NeatLogger = @import("log.zig");

/// Grouped parameters shared by varying structures during genetic evolution.
pub const Trait = trait.Trait;

test {
    std.testing.refAllDecls(@This());
}
