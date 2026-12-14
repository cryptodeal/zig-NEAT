const std = @import("std");

const TrialRunObserver = @import("trial_run_observer.zig");
const mean = @import("floats.zig").mean;
const Trial = @import("trial.zig").Trial;
const Organism = @import("../genetics/organism.zig").Organism;
const Population = @import("../genetics/population.zig").Population;
const Genome = @import("../genetics/genome.zig").Genome;
const EpochExecutor = @import("root.zig").EpochExecutor;
const Options = @import("../opts.zig").Options;
// const logger = @constCast(@import("../opts.zig").logger);
const GenerationEvaluator = @import("generation_evaluator.zig");
const Generation = @import("generation.zig").Generation;
const fitnessComparison = @import("../genetics/organism.zig").fitnessComparison;
const epochExecutorForCtx = @import("root.zig").epochExecutorForCtx;

/// An Experiment is a collection of trials for one experiment.
/// It's helpful for analysis of a series of experiments.
pub const Experiment = struct {
    /// The Experiment's Id.
    id: usize,
    /// The Experiment's name.
    name: []const u8 = undefined,
    /// The list of all Trials comprising the Experiment.
    trials: std.ArrayList(*Trial),
    /// The maximal allowed fitness score as defined by fitness function of experiment.
    /// It is used to normalize fitness score value used in efficiency score calculation. If this value
    /// is not set, the fitness score will not be normalized during efficiency score estimation.
    max_fitness_score: ?f64 = null,

    /// Initializes a new Experiment.
    pub fn init(allocator: std.mem.Allocator, id: usize) !*Experiment {
        const self = try allocator.create(Experiment);
        self.* = .{
            .id = id,
            .trials = .empty,
        };
        return self;
    }

    /// Frees all associated memory.
    pub fn deinit(self: *Experiment, allocator: std.mem.Allocator) void {
        for (self.trials.items) |t| t.deinit(allocator);
        self.trials.deinit(allocator);
        allocator.destroy(self);
    }

    /// Calculates average duration of the Experiment's Trials. Returns `-1` for Experiment with no trials.
    /// N.B. most Trials finish after solution has been found, so this metric can be used to represent how efficiently
    /// the solvers were generated
    pub fn avgTrialDuration(self: *Experiment) f64 {
        var total: u64 = 0;
        for (self.trials.items) |t| total += t.duration;
        if (self.trials.items.len > 0) {
            return @as(f64, @floatFromInt(total)) / @as(f64, @floatFromInt(self.trials.items.len));
        } else {
            return -1;
        }
    }

    /// Calculates average duration of evaluations among all Generations of organism populations in this experiment.
    pub fn avgEpochDuration(self: *Experiment) f64 {
        var total: i64 = 0;
        for (self.trials.items) |t| total += t.avgEpochDuration();
        if (self.trials.items.len > 0) {
            return @as(f64, @floatFromInt(total)) / @as(f64, @floatFromInt(self.trials.items.len));
        } else return -1;
    }

    /// Calculates average number of Generations evaluated per trial during this experiment.
    /// This can be helpful when estimating algorithm efficiency, because when winner organism is found the trial is
    /// terminated, i.e. less evaluations - more fast convergence.
    pub fn avgGenerationsPerTrial(self: *Experiment) f64 {
        var total: f64 = 0;
        for (self.trials.items) |t| total += @as(f64, @floatFromInt(t.generations.items.len));
        if (self.trials.items.len > 0) {
            return total / @as(f64, @floatFromInt(self.trials.items.len));
        } else return 0;
    }

    /// Returns the time of evaluation of the most recent trial.
    pub fn mostRecentTrialEvalTime(self: *Experiment) ?std.Io.Clock.Timestamp {
        if (self.trials.items.len == 0) return null;
        var u: std.Io.Clock.Timestamp = undefined;
        for (self.trials.items, 0..) |t, i| {
            const ut = t.recentEpochEvalTime();
            if (i == 0) {
                u = ut;
                continue;
            }
            if (std.math.order(u.toNanoseconds(), ut.toNanoseconds()) == .lt) {
                u = ut;
            }
        }
        return u;
    }

    /// Finds the most fit organism among all trials in this experiment. It's also possible to get the best organism
    /// only among the ones which was able to solve the experiment's problem. Returns the best fit organism in this experiment
    /// among with Id of trial where it was found and boolean value to indicate if search was successful.
    pub fn bestOrganism(self: *Experiment, allocator: std.mem.Allocator, only_solvers: bool) !?*Organism {
        var orgs: std.ArrayList(*Organism) = .empty;
        defer orgs.deinit(allocator);
        for (self.trials.items, 0..) |t, i| if (try t.bestOrganism(allocator, only_solvers)) |org| {
            try orgs.append(allocator, org);
            org.flag = i;
        };

        if (orgs.items.len > 0) {
            std.mem.sort(*Organism, orgs.items, {}, fitnessComparison);
            std.mem.reverse(*Organism, orgs.items);
            return orgs.items[0];
        } else return null;
    }

    /// Checks whether solution was found in at least one trial.
    pub fn solved(self: *Experiment) bool {
        for (self.trials.items) |t| {
            if (t.solved()) return true;
        }
        return false;
    }

    /// Finds the fitness values of the best organisms for each trial.
    pub fn bestFitness(self: *Experiment, allocator: std.mem.Allocator) ![]f64 {
        const x = try allocator.alloc(f64, self.trials.items.len);
        for (self.trials.items, 0..) |t, i| if (try t.bestOrganism(allocator, false)) |org| {
            x[i] = org.fitness;
        };
        return x;
    }

    /// Finds the age values of the species with the best organisms for each trial.
    pub fn bestSpeciesAge(self: *Experiment, allocator: std.mem.Allocator) ![]f64 {
        const x = try allocator.alloc(f64, self.trials.items.len);
        for (self.trials.items, 0..) |t, i| if (try t.bestOrganism(allocator, false)) |org| {
            x[i] = @as(f64, @floatFromInt(org.?.species.age));
        };

        return x;
    }

    /// Finds the complexity values of the best organisms for each trial.
    pub fn bestComplexity(self: *Experiment, allocator: std.mem.Allocator) ![]f64 {
        const x = try allocator.alloc(f64, self.trials.items.len);
        for (self.trials.items, 0..) |t, i| if (try t.bestOrganism(allocator, false)) |org| {
            x[i] = @as(f64, @floatFromInt(org.?.phenotype.?.complexity()));
        };
        return x;
    }

    /// Returns the average number of species in each trial.
    pub fn avgDiversity(self: *Experiment, allocator: std.mem.Allocator) ![]f64 {
        const x = try allocator.alloc(f64, self.trials.items.len);
        for (self.trials.items, 0..) |t, i| {
            // TODO (@cryptodeal): arena allocator (w free and retain capacity, might be faster)
            const diversity = try t.diversity(allocator);
            defer allocator.free(diversity);
            x[i] = mean(f64, diversity);
        }
        return x;
    }

    /// Calculates the number of epochs per trial.
    pub fn epochsPerTrial(self: *Experiment, allocator: std.mem.Allocator) ![]f64 {
        const x = try allocator.alloc(f64, self.trials.items.len);
        for (self.trials.items, 0..) |t, i| x[i] = @as(f64, @floatFromInt(t.generations.items.len));
        return x;
    }

    /// Calculates the number of trials solved.
    pub fn trialsSolved(self: *Experiment) u64 {
        var count: u64 = 0;
        for (self.trials.items) |t| {
            if (t.solved()) count += 1;
        }
        return count;
    }

    /// Calculates the success rate of the experiment as ratio
    /// of trials with successful solvers per total number of trials executed.
    pub fn successRate(self: *Experiment) f64 {
        if (self.trials.items.len > 0) {
            return @as(f64, @floatFromInt(self.trialsSolved())) / @as(f64, @floatFromInt(self.trials.items.len));
        } else return 0;
    }

    /// Calculates the average number of nodes, genes, organisms evaluations,
    /// and species diversity of winners among all trials, i.e. for all trials where winning solution was found.
    pub fn avgWinnerStats(self: *Experiment) AvgWinnerStats {
        var count: f64 = 0;
        var total_nodes: i64 = 0;
        var total_genes: i64 = 0;
        var total_evals: i64 = 0;
        var total_diversity: i64 = 0;
        for (self.trials.items) |t| {
            if (t.solved()) {
                // TODO: arena allocator (w free and retain capacity, might be faster)
                const t_stats = t.winnerStats();
                total_nodes += t_stats.nodes;
                total_genes += t_stats.genes;
                total_evals += t_stats.evals;
                total_diversity += t_stats.diversity;
                count += 1;
            }
        }
        if (count > 0) {
            return .{
                .avg_nodes = @as(f64, @floatFromInt(total_nodes)) / count,
                .avg_genes = @as(f64, @floatFromInt(total_genes)) / count,
                .avg_evals = @as(f64, @floatFromInt(total_evals)) / count,
                .avg_diversity = @as(f64, @floatFromInt(total_diversity)) / count,
            };
        } else return .{};
    }

    /// Calculates the efficiency score of the found solution.
    ///
    /// We are interested in efficient solver solution that take less time per epoch, fewer generations per trial,
    /// and produce less complicated winner genomes. At the same time it should have maximal fitness score and maximal
    /// success rate among trials.
    ///
    /// This value can only be compared against values obtained for the same type of experiments.
    pub fn efficiencyScore(self: *Experiment) f64 {
        var mean_complexity: f64 = 0;
        var mean_fitness: f64 = 0;
        if (self.trials.items.len > 0) {
            var count: f64 = 0;
            for (self.trials.items) |t| {
                if (t.solved()) {
                    if (t.winner_generation == null) {
                        // find winner
                        _ = t.winnerStats();
                    }
                    mean_complexity += @as(f64, @floatFromInt(t.winner_generation.?.champion.?.phenotype.?.complexity()));
                    mean_fitness += t.winner_generation.?.champion.?.fitness;

                    count += 1;
                }
            }
            mean_complexity /= count;
            mean_fitness /= count;
        }

        // normalize and scale fitness score if appropriate
        var fitness_score = mean_fitness;
        if (self.max_fitness_score) |max_fitness_score| {
            if (max_fitness_score > 0) fitness_score = (fitness_score / max_fitness_score) * 100;
        }

        var score = self.penaltyScore(mean_complexity);
        if (score > 0) {
            // calculate normalized score
            const succeed_rate = self.successRate();
            const log_penalty_score = @log(score);
            score = succeed_rate * fitness_score / log_penalty_score;
        }
        return score;
    }

    fn penaltyScore(self: *Experiment, mean_complexity: f64) f64 {
        return (self.avgEpochDuration() / @as(f64, std.time.ns_per_ms)) * self.avgGenerationsPerTrial() * mean_complexity;
    }

    /// Used to run specific experiment using provided `start_genome` and specific evaluator for each epoch of the experiment.
    pub fn execute(self: *Experiment, allocator: std.mem.Allocator, io: std.Io, rand: std.Random, opts: *Options, start_genome: *Genome, evaluator: GenerationEvaluator, trial_observer: ?TrialRunObserver) !void {
        var run: usize = 0;
        while (run < opts.num_runs) : (run += 1) {
            const trial_start_time = std.Io.Clock.real.now(io);
            std.log.info(">>>>> Spawning new population: {}\n", .{@src()});
            // logger.info(">>>>> Spawning new population: ", .{}, @src());
            var pop = Population.init(allocator, rand, start_genome, opts) catch |err| {
                std.log.info("Failed to spawn new population from start genome\n", .{});
                // logger.info("Failed to spawn new population from start genome\n", .{}, @src());
                return err;
            };
            defer pop.deinit(allocator);
            std.log.debug("OK <<<<<\n>>>>> Verifying spawned population:", .{});
            _ = pop.verify() catch |err| {
                std.log.debug("\n!!!!! Population verification failed !!!!!", .{});
                return err;
            };
            std.log.debug("OK <<<<<", .{});

            // create appropriate population's epoch executor
            var epoch_executor = try epochExecutorForCtx(allocator, opts);
            defer epoch_executor.deinit(allocator);

            // start new trial
            var trial = try Trial.init(allocator, run);

            if (trial_observer) |to| to.trialRunStarted(allocator, io, trial);

            var generation_id: usize = 0;
            while (generation_id < opts.num_generations) : (generation_id += 1) {
                std.log.debug("\n>>>>> Generation:{d}\tRun: {d}\n", .{ generation_id, run });
                var generation = try Generation.init(allocator, generation_id, run);
                const gen_start_time = std.Io.Clock.real.now(io);
                evaluator.generationEvaluate(allocator, io, rand, opts, pop, generation) catch |err| {
                    std.log.debug("!!!!! Generation [{d}] evaluation failed !!!!!\n", .{generation_id});
                    generation.deinitEarly(allocator);
                    return err;
                };

                generation.executed = std.Io.Clock.real.now(io);

                // Turnover population of organisms to the next epoch if appropriate
                if (!generation.solved) {
                    // std.log.debug(">>>>> start next generation\n", .{});
                    std.log.debug("\n\nNEXT EPOCH:\n\n", .{});
                    epoch_executor.nextEpoch(allocator, io, rand, opts, generation_id, pop) catch |err| {
                        std.log.debug("!!!!! Epoch execution failed in generation [{d}] !!!!!\n", .{generation_id});
                        return err;
                    };
                }

                // Set generation duration, which also includes preparation for the next epoch
                generation.duration = @intCast(gen_start_time.durationTo(generation.executed).toNanoseconds());
                try trial.generations.append(allocator, generation);

                if (trial_observer) |to| to.epochEvaluated(trial, generation);

                if (generation.solved) {
                    // stop further evaluation if already solved
                    std.log.debug(">>>>> The winner organism found in [{d}] generation, fitness: {d} <<<<<\n", .{ generation_id, generation.champion.?.fitness });
                    // TODO: implement/notify TrialObserver
                    break;
                }
            }
            // holds trial duration
            trial.duration = @intCast(trial_start_time.durationTo(std.Io.Clock.real.now(io)).toNanoseconds());

            // store trial into experiment
            self.trials.appendAssumeCapacity(trial);

            if (trial_observer) |to| to.trialRunFinished(allocator, io, trial);
        }
    }
};

/// Holds the average number of nodes, genes, organisms evaluations,
/// and species diversity of winners among all trials in the experiment.
pub const AvgWinnerStats = struct {
    avg_nodes: f64 = -1,
    avg_genes: f64 = -1,
    avg_evals: f64 = -1,
    avg_diversity: f64 = -1,
};

test "Experiment avg Trial duration" {
    const allocator = std.testing.allocator;
    var exp = try Experiment.init(allocator, 1);
    defer exp.deinit(allocator);
    var trial1 = try Trial.init(allocator, 1);
    trial1.duration = 3;
    try exp.trials.append(allocator, trial1);
    var trial2 = try Trial.init(allocator, 2);
    trial2.duration = 10;
    try exp.trials.append(allocator, trial2);
    var trial3 = try Trial.init(allocator, 3);
    trial3.duration = 2;
    try exp.trials.append(allocator, trial3);

    try std.testing.expectEqual(@as(f64, 5), exp.avgTrialDuration());
}

// Regression test for audit bug #10: the penalty score must use the average epoch
// duration in milliseconds (goNEAT: `avgEpochDuration / time.Millisecond`).
test "Experiment penalty score uses milliseconds (regression #10)" {
    const allocator = std.testing.allocator;
    var exp = try Experiment.init(allocator, 1);
    defer exp.deinit(allocator);
    const trial = try Trial.init(allocator, 1);
    try exp.trials.append(allocator, trial);
    var gen_id: usize = 0;
    while (gen_id < 2) : (gen_id += 1) {
        const gen = try Generation.init(allocator, gen_id, 1);
        gen.fitness = &.{};
        gen.age = &.{};
        gen.complexity = &.{};
        gen.duration = 2 * std.time.ns_per_ms;
        try trial.generations.append(allocator, gen);
    }

    // 2 ms average epoch * 2 generations per trial * mean complexity 3
    try std.testing.expectApproxEqAbs(@as(f64, 12.0), exp.penaltyScore(3.0), 1e-9);
}
