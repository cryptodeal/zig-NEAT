const std = @import("std");

// exports

/// An Experiment is a collection of trials for one experiment.
pub const Experiment = @import("experiment.zig").Experiment;
/// Holds the average number of nodes, genes, organisms evaluations,
/// and species diversity of winners among all trials in the experiment.
pub const AvgWinnerStats = @import("experiment.zig").AvgWinnerStats;
/// Utility functions for statistical analysis of floating point slices.
pub const floats = @import("floats.zig");
/// Returns the random seed for an experiment: the given one, or one from the current time when negative.
pub const resolveRandSeed = @import("experiment.zig").resolveRandSeed;
/// Data structure representing the execution results of one generation.
pub const Generation = @import("generation.zig").Generation;
/// Data structure that holds the average statistics of one `Generation`.
pub const GenerationAvg = @import("generation.zig").GenerationAvg;
/// Data structure that holds statistics for one experiment run.
pub const Trial = @import("trial.zig").Trial;
/// Holds statistics about the winner genome of a trial.
pub const WinnerStats = @import("trial.zig").WinnerStats;
/// Holds the average fitness, age, and complexity of the best organisms per species for each epoch in a given.
pub const TrialAvg = @import("trial.zig").TrialAvg;
/// Utility function that creates the output directory when writing the results of a given trial.
pub const createOutDirForTrial = @import("utils.zig").createOutDirForTrial;
/// Backs up an existing output directory to `<out dir>-<timestamp>` and creates a new one.
pub const backupOutDir = @import("utils.zig").backupOutDir;
/// Writes an Organism's genome to a trial's output directory in the plain text format.
pub const writeGenomePlain = @import("utils.zig").writeGenomePlain;
/// Writes an Experiment's results as a NumPy NPZ file.
pub const writeNpz = @import("npz.zig").writeNpz;
/// Writes an Experiment's results to `<out dir>/<experiment name>.npz` (see `Experiment.writeNpz`).
pub const writeExperimentNpz = @import("utils.zig").writeExperimentNpz;
/// Writes an Experiment's data to `<out dir>/<experiment name>.dat` (see `Experiment.binary.write`).
pub const writeExperimentData = @import("utils.zig").writeExperimentData;
/// Writes an Organism's phenotype to a trial's output directory in the GraphViz DOT format.
pub const writeGenomeDot = @import("utils.zig").writeGenomeDot;
/// Writes an Organism's phenotype to a trial's output directory in the Cytoscape JSON format.
pub const writeGenomeCytoscapeJson = @import("utils.zig").writeGenomeCytoscapeJson;
/// Writes a Population, Species by Species, to a trial's output directory in the plain text format.
pub const writePopulationPlain = @import("utils.zig").writePopulationPlain;
/// Logs the maximal activation depth (and optionally the activation paths) of an Organism's phenotype.
pub const printActivationDepth = @import("utils.zig").printActivationDepth;
/// The standard TrialRunObserver interface.
pub const TrialRunObserver = @import("trial_run_observer.zig");
/// The standard GenerationEvaluator interface.
pub const GenerationEvaluator = @import("generation_evaluator.zig");

const SequentialPopulationEpochExecutor = @import("../genetics/population_epoch.zig").SequentialPopulationEpochExecutor;
const ParallelPopulationEpochExecutor = @import("../genetics/population_epoch.zig").ParallelPopulationEpochExecutor;
const Options = @import("../opts.zig").Options;
const EpochExecutorType = @import("../opts.zig").EpochExecutorType;
const Population = @import("../genetics/population.zig").Population;

/// Union of Epoch Executors (Generics).
pub const EpochExecutor = union(enum) {
    /// The sequential epoch executor.
    sequential: *SequentialPopulationEpochExecutor,
    /// The parallel epoch executor.
    parallel: *ParallelPopulationEpochExecutor,

    /// Frees the epoch executor.
    pub fn deinit(self: EpochExecutor, allocator: std.mem.Allocator) void {
        switch (self) {
            inline else => |s| s.deinit(allocator),
        }
    }

    /// Runs the next epoch (generation) of the Population with the epoch executor.
    pub fn nextEpoch(self: EpochExecutor, allocator: std.mem.Allocator, io: std.Io, rand: std.Random, opts: *Options, generation: usize, population: *Population) !void {
        return switch (self) {
            inline else => |s| s.nextEpoch(allocator, io, rand, opts, generation, population),
        };
    }
};

/// Returns the appropriate executor type from given Options.
pub fn epochExecutorForCtx(allocator: std.mem.Allocator, ctx: *const Options) !EpochExecutor {
    return switch (ctx.epoch_executor_type) {
        .sequential => {
            const executor = try SequentialPopulationEpochExecutor.init(allocator);
            return EpochExecutor{ .sequential = executor };
        },
        .parallel => {
            const executor = try ParallelPopulationEpochExecutor.init(allocator);
            return EpochExecutor{ .parallel = executor };
        },
    };
}

test "epochExecutorForCtx" {
    const allocator = std.testing.allocator;
    for ([_]EpochExecutorType{ .sequential, .parallel }) |tc| {
        var options = Options{ .epoch_executor_type = tc };
        const executor = try epochExecutorForCtx(allocator, &options);
        defer executor.deinit(allocator);
        switch (tc) {
            .sequential => try std.testing.expect(executor == .sequential),
            .parallel => try std.testing.expect(executor == .parallel),
        }
    }
}

test {
    _ = @import("experiment.zig");
    _ = @import("generation.zig");
    _ = @import("npz.zig");
    _ = @import("trial.zig");
    _ = @import("utils.zig");
}
