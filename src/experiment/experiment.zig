const std = @import("std");
const neat_log = @import("../log.zig");

const TrialRunObserver = @import("trial_run_observer.zig");
const mean = @import("floats.zig").mean;
const Trial = @import("trial.zig").Trial;
const Organism = @import("../genetics/organism.zig").Organism;
const Population = @import("../genetics/population.zig").Population;
const Genome = @import("../genetics/genome.zig").Genome;
const EpochExecutor = @import("root.zig").EpochExecutor;
const Options = @import("../opts.zig").Options;
const GenerationEvaluator = @import("generation_evaluator.zig");
const Generation = @import("generation.zig").Generation;
const fitnessComparison = @import("../genetics/organism.zig").fitnessComparison;
const epochExecutorForCtx = @import("root.zig").epochExecutorForCtx;
const data_io = @import("data_io.zig");
const utils = @import("../utils/utils.zig");
const writeNpz = @import("npz.zig").writeNpz;

/// Returns the random seed to use for an experiment, as for the examples' `-seed` flag: `seed` itself when it is zero
/// or more, otherwise one taken from the current time (`-seed -1`). Seed whichever `std.Random` implementation you like
/// with it (e.g. `std.Random.DefaultPrng`), pass its `random()` to `Experiment.execute`, and store the seed in
/// `Experiment.rand_seed` so `printStatistics` reports it.
pub fn resolveRandSeed(io: std.Io, seed: i64) u64 {
    if (seed >= 0) return @intCast(seed);
    const now: i96 = std.Io.Clock.real.now(io).toNanoseconds();
    return @truncate(@as(u96, @bitCast(now)));
}

/// The bytes that start an encoded Experiment (see `Experiment.binary.write`).
pub const dat_magic = "ZNEATEXP";
/// The version of the encoded Experiment format.
pub const dat_version: u8 = 1;

/// A series of Trials (independent runs) of one experiment, with the statistics used to analyze them.
pub const Experiment = struct {
    /// The Experiment's id.
    id: usize,
    /// The Experiment's name, which also names its data files.
    name: []const u8 = undefined,
    /// The Experiment's Trials, owned by the Experiment.
    trials: std.ArrayList(*Trial),
    /// The maximal allowed fitness score as defined by fitness function of experiment.
    /// It is used to normalize fitness score value used in efficiency score calculation. If this value
    /// is not set, the fitness score will not be normalized during efficiency score estimation.
    max_fitness_score: ?f64 = null,
    /// The random seed used for this Experiment (printed by `printStatistics`).
    rand_seed: u64 = 0,
    /// Whether this Experiment owns (and frees on `deinit`) its name, as a decoded one does.
    owns_name: bool = false,

    /// The NumPy NPZ format of an Experiment's results.
    pub const npz = struct {
        /// Writes this Experiment's results to `writer` as a NumPy NPZ file; see `npz.writeNpz` for the arrays it
        /// holds.
        pub fn write(self: *const Experiment, writer: *std.Io.Writer) !void {
            return writeNpz(writer, self);
        }
    };

    /// The zig-NEAT binary experiment data format (the `.dat` file).
    pub const binary = struct {
        /// Encodes this Experiment to the file at `path` (see `write`), creating any missing directories. The examples
        /// write it to `<out dir>/<experiment name>.dat`.
        pub fn writeFile(self: *const Experiment, io: std.Io, path: []const u8) !void {
            var file = try utils.getWritableFile(io, path);
            defer file.close(io);
            var buf: [4096]u8 = undefined;
            var writer = file.writer(io, &buf);
            try write(self, &writer.interface);
            try writer.interface.flush();
        }

        /// Encodes this Experiment and its Trials to `writer` in zig-NEAT's binary experiment data format.
        ///
        /// The format starts with the `dat_magic` bytes and a version byte, then the id, random seed, maximal fitness
        /// score (if set) and name, then the Trials (see `Trial.binary.write`). Numbers are little-endian, and floats
        /// keep their exact bits.
        // goNEAT's `Experiment.Write` uses Go's gob encoding instead, so the files of one can't be read by the other.
        pub fn write(self: *const Experiment, writer: *std.Io.Writer) std.Io.Writer.Error!void {
            try writer.writeAll(dat_magic);
            try writer.writeByte(dat_version);
            try data_io.writeU64(writer, self.id);
            try data_io.writeU64(writer, self.rand_seed);
            try data_io.writeBool(writer, self.max_fitness_score != null);
            if (self.max_fitness_score) |score| try data_io.writeF64(writer, score);
            try data_io.writeBytes(writer, self.name);
            try data_io.writeU64(writer, self.trials.items.len);
            for (self.trials.items) |t| try Trial.binary.write(t, writer);
        }

        /// Decodes an Experiment from the file at `path` (see `read`).
        pub fn readFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !*Experiment {
            var file = try utils.getReadableFile(io, path);
            defer file.close(io);
            var buf: [4096]u8 = undefined;
            var reader = file.reader(io, &buf);
            return read(allocator, &reader.interface);
        }

        /// Decodes an Experiment written by `write` from `reader`. It owns its name and its Generations own their
        /// champions. Returns `error.MalformedExperimentData` for data that wasn't written by `write`.
        pub fn read(allocator: std.mem.Allocator, reader: *std.Io.Reader) !*Experiment {
            var magic: [dat_magic.len]u8 = undefined;
            try reader.readSliceAll(&magic);
            if (!std.mem.eql(u8, &magic, dat_magic)) return error.MalformedExperimentData;
            if (try data_io.readInt(u8, reader) != dat_version) return error.UnsupportedExperimentDataVersion;

            var self = try Experiment.init(allocator, try data_io.readUsize(reader));
            errdefer self.deinit(allocator);
            self.name = "";
            self.owns_name = true;
            self.rand_seed = try data_io.readU64(reader);
            if (try data_io.readBool(reader)) self.max_fitness_score = try data_io.readF64(reader);
            self.name = try data_io.readBytes(allocator, reader);
            const count = try data_io.readUsize(reader);
            for (0..count) |_| {
                const trial = try Trial.binary.read(allocator, reader);
                self.trials.append(allocator, trial) catch |err| {
                    trial.deinit(allocator);
                    return err;
                };
            }
            return self;
        }
    };

    /// Allocates a new Experiment with the given id and no Trials. The caller owns it.
    pub fn init(allocator: std.mem.Allocator, id: usize) !*Experiment {
        const self = try allocator.create(Experiment);
        self.* = .{
            .id = id,
            .trials = .empty,
        };
        return self;
    }

    /// Frees the Experiment's Trials, its name if it owns it, and the Experiment itself.
    pub fn deinit(self: *Experiment, allocator: std.mem.Allocator) void {
        if (self.owns_name) allocator.free(self.name);
        for (self.trials.items) |t| t.deinit(allocator);
        self.trials.deinit(allocator);
        allocator.destroy(self);
    }

    /// Returns the average duration of the Experiment's Trials, in nanoseconds, or -1 if there are no Trials. Most
    /// Trials end when a solution is found, so this shows how quickly solvers are produced.
    pub fn avgTrialDuration(self: *const Experiment) f64 {
        var total: u64 = 0;
        for (self.trials.items) |t| total += t.duration;
        if (self.trials.items.len > 0) {
            return @as(f64, @floatFromInt(total)) / @as(f64, @floatFromInt(self.trials.items.len));
        } else {
            return -1;
        }
    }

    /// Returns the average over the Trials of their average epoch (Generation) duration, in nanoseconds, or -1 if there
    /// are no Trials.
    pub fn avgEpochDuration(self: *const Experiment) f64 {
        var total: i64 = 0;
        for (self.trials.items) |t| total += t.avgEpochDuration();
        if (self.trials.items.len > 0) {
            return @as(f64, @floatFromInt(total)) / @as(f64, @floatFromInt(self.trials.items.len));
        } else return -1;
    }

    /// Returns the average number of Generations evaluated per Trial, or 0 if there are no Trials. A Trial ends when a
    /// winner is found, so fewer Generations mean faster convergence.
    pub fn avgGenerationsPerTrial(self: *const Experiment) f64 {
        var total: f64 = 0;
        for (self.trials.items) |t| total += @as(f64, @floatFromInt(t.generations.items.len));
        if (self.trials.items.len > 0) {
            return total / @as(f64, @floatFromInt(self.trials.items.len));
        } else return 0;
    }

    /// Returns the time of evaluation of the most recent trial. Returns `std.Io.Timestamp.zero` if there are no trials.
    pub fn mostRecentTrialEvalTime(self: *const Experiment) std.Io.Timestamp {
        var u: std.Io.Timestamp = .zero;
        for (self.trials.items) |t| {
            const ut = t.recentEpochEvalTime();
            if (u.toNanoseconds() < ut.toNanoseconds()) {
                u = ut;
            }
        }
        return u;
    }

    /// Returns the fittest Organism of all the Trials (only among the solvers if `only_solvers` is set), or null if
    /// there is none. Its `flag` is set to the index of the Trial it was found in.
    pub fn bestOrganism(self: *const Experiment, allocator: std.mem.Allocator, only_solvers: bool) !?*Organism {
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

    /// Returns true if at least one Trial found a solution.
    pub fn solved(self: *const Experiment) bool {
        for (self.trials.items) |t| {
            if (t.solved()) return true;
        }
        return false;
    }

    /// Returns the fitness of each Trial's best Organism (0 for a Trial without one). The caller owns the result.
    pub fn bestFitness(self: *const Experiment, allocator: std.mem.Allocator) ![]f64 {
        const x = try allocator.alloc(f64, self.trials.items.len);
        errdefer allocator.free(x);
        @memset(x, 0);
        for (self.trials.items, 0..) |t, i| if (try t.bestOrganism(allocator, false)) |org| {
            x[i] = org.fitness;
        };
        return x;
    }

    /// Returns the age of the Species of each Trial's best Organism (0 for a Trial without one). The caller owns the
    /// result.
    pub fn bestSpeciesAge(self: *const Experiment, allocator: std.mem.Allocator) ![]f64 {
        const x = try allocator.alloc(f64, self.trials.items.len);
        errdefer allocator.free(x);
        @memset(x, 0);
        for (self.trials.items, 0..) |t, i| if (try t.bestOrganism(allocator, false)) |org| {
            x[i] = @as(f64, @floatFromInt(org.species.age));
        };

        return x;
    }

    /// Returns the complexity of each Trial's best Organism (0 for a Trial without one). The caller owns the result.
    pub fn bestComplexity(self: *const Experiment, allocator: std.mem.Allocator) ![]f64 {
        const x = try allocator.alloc(f64, self.trials.items.len);
        errdefer allocator.free(x);
        @memset(x, 0);
        for (self.trials.items, 0..) |t, i| if (try t.bestOrganism(allocator, false)) |org| {
            x[i] = @as(f64, @floatFromInt(org.genotype.complexity()));
        };
        return x;
    }

    /// Returns the average number of Species over the Generations of each Trial. The caller owns the result.
    pub fn avgDiversity(self: *const Experiment, allocator: std.mem.Allocator) ![]f64 {
        const x = try allocator.alloc(f64, self.trials.items.len);
        errdefer allocator.free(x);
        for (self.trials.items, 0..) |t, i| {
            // TODO (@cryptodeal): arena allocator (w free and retain capacity, might be faster)
            const diversity = try t.diversity(allocator);
            defer allocator.free(diversity);
            x[i] = mean(f64, diversity);
        }
        return x;
    }

    /// Returns the number of epochs (Generations) of each Trial. The caller owns the result.
    pub fn epochsPerTrial(self: *const Experiment, allocator: std.mem.Allocator) ![]f64 {
        const x = try allocator.alloc(f64, self.trials.items.len);
        for (self.trials.items, 0..) |t, i| x[i] = @as(f64, @floatFromInt(t.generations.items.len));
        return x;
    }

    /// Returns the number of Trials that found a solution.
    pub fn trialsSolved(self: *const Experiment) u64 {
        var count: u64 = 0;
        for (self.trials.items) |t| {
            if (t.solved()) count += 1;
        }
        return count;
    }

    /// Returns the fraction of the Trials that found a solution, or 0 if there are no Trials.
    pub fn successRate(self: *const Experiment) f64 {
        if (self.trials.items.len > 0) {
            return @as(f64, @floatFromInt(self.trialsSolved())) / @as(f64, @floatFromInt(self.trials.items.len));
        } else return 0;
    }

    /// Returns the average number of nodes, genes, evaluations and Species of the winners, over the Trials that found
    /// one.
    pub fn avgWinnerStats(self: *const Experiment) AvgWinnerStats {
        var count: f64 = 0;
        var total_nodes: i64 = 0;
        var total_genes: i64 = 0;
        var total_evals: i64 = 0;
        var total_diversity: i64 = 0;
        for (self.trials.items) |t| {
            if (t.solved()) {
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
    pub fn efficiencyScore(self: *const Experiment) f64 {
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
                    mean_complexity += @as(f64, @floatFromInt(t.winner_generation.?.champion.?.genotype.complexity()));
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

    fn penaltyScore(self: *const Experiment, mean_complexity: f64) f64 {
        return (self.avgEpochDuration() / @as(f64, std.time.ns_per_ms)) * self.avgGenerationsPerTrial() * mean_complexity;
    }

    /// Writes the Experiment's statistics to `w`: the success rate, random seed, average durations, the winners'
    /// statistics, the best Organism's and the averages of the champions, and the efficiency score. Flushes `w`.
    pub fn printStatistics(self: *Experiment, allocator: std.mem.Allocator, w: *std.Io.Writer) !void {
        try w.print("\nSolved {d} trials from {d}, success rate: {d:.6}\n", .{ self.trialsSolved(), self.trials.items.len, self.successRate() });
        try w.print("Random seed: {d}\n", .{self.rand_seed});
        try w.writeAll("Average\n\tTrial duration:\t\t");
        try writeDuration(w, self.avgTrialDuration());
        try w.writeAll("\n\tEpoch duration:\t\t");
        try writeDuration(w, self.avgEpochDuration());
        try w.print("\n\tGenerations/trial:\t{d:.1}\n", .{self.avgGenerationsPerTrial()});

        // Print absolute champion statistics
        if (try self.bestOrganism(allocator, true)) |org| {
            // `bestOrganism` stores the index of the trial the organism was found in into `flag`
            const trid = org.flag;
            const stats = self.trials.items[trid].winnerStats();
            try w.print("\nChampion found in {d} trial run\n\tNodes:\t\t\t{d}\n\tGenes:\t\t\t{d}\n\tEvaluations:\t\t{d}\n\n\tDiversity:\t\t{d}", .{ trid, stats.nodes, stats.genes, stats.evals, stats.diversity });
            try w.print("\n\tComplexity:\t\t{d}\n\tAge:\t\t\t{d}\n\tFitness:\t\t{d:.6}\n", .{ org.genotype.complexity(), org.species.age, org.fitness });
        } else {
            try w.writeAll("\nNo winner found in the experiment!!!\n");
        }

        // Print average winner statistics
        if (self.trials.items.len > 1) {
            var avg_nodes: f64 = 0;
            var avg_genes: f64 = 0;
            var avg_evals: f64 = 0;
            var avg_divers: f64 = 0;
            var avg_generations: f64 = 0;
            var mean_complexity: f64 = 0;
            var mean_age: f64 = 0;
            var mean_fitness: f64 = 0;
            var count: f64 = 0;
            for (self.trials.items) |t| {
                if (t.solved()) {
                    const stats = t.winnerStats();
                    avg_nodes += @floatFromInt(stats.nodes);
                    avg_genes += @floatFromInt(stats.genes);
                    avg_evals += @floatFromInt(stats.evals);
                    avg_divers += @floatFromInt(stats.diversity);
                    avg_generations += @floatFromInt(t.generations.items.len);

                    const champion = t.winner_generation.?.champion.?;
                    mean_complexity += @floatFromInt(champion.genotype.complexity());
                    mean_age += @floatFromInt(champion.species.age);
                    mean_fitness += champion.fitness;

                    count += 1;
                }
            }
            avg_nodes /= count;
            avg_genes /= count;
            avg_evals /= count;
            avg_divers /= count;
            avg_generations /= count;
            try w.print("\nAverages among winners (successful solvers)\n\tAvg Nodes:\t\t{d:.1}\n\tAvg Genes:\t\t{d:.1}\n\tAvg Evaluations:\t{d:.1}\n\tGenerations/trial:\t{d:.1}\n\n\tDiversity:\t\t{d:.6}\n", .{ avg_nodes, avg_genes, avg_evals, avg_generations, avg_divers });

            mean_complexity /= count;
            mean_age /= count;
            mean_fitness /= count;
            try w.print("\tComplexity:\t\t{d:.6}\n\tAge:\t\t\t{d:.6}\n\tFitness:\t\t{d:.6}\n", .{ mean_complexity, mean_age, mean_fitness });
        }

        // Print the average values for each population of organisms evaluated.
        // N.B. goNEAT keeps adding to the winner averages above here; zig-NEAT starts from zero.
        var mean_complexity: f64 = 0;
        var mean_diversity: f64 = 0;
        var mean_age: f64 = 0;
        var mean_fitness: f64 = 0;
        const count: f64 = @floatFromInt(self.trials.items.len);
        for (self.trials.items) |t| {
            const avg = try t.average(allocator);
            defer avg.deinit(allocator);
            const diversity = try t.diversity(allocator);
            defer allocator.free(diversity);

            mean_complexity += mean(f64, avg.complexity);
            mean_diversity += mean(f64, diversity);
            mean_age += mean(f64, avg.age);
            mean_fitness += mean(f64, avg.fitness);
        }
        mean_complexity /= count;
        mean_diversity /= count;
        mean_age /= count;
        mean_fitness /= count;
        try w.print("\nAverages of the best organisms evaluated during experiment\n\tDiversity:\t\t{d:.6}\n\tComplexity:\t\t{d:.6}\n\tAge:\t\t\t{d:.6}\n\tFitness:\t\t{d:.6}\n", .{ mean_diversity, mean_complexity, mean_age, mean_fitness });

        try w.print("\nEfficiency score:\t\t{d:.6}\n\n", .{self.efficiencyScore()});
        try w.flush();
    }

    /// Runs `opts.num_runs` Trials, each spawning a new Population from `start_genome` and running up to
    /// `opts.num_generations` epochs. Each epoch the `evaluator` evaluates the Population into a new Generation, and
    /// the Population moves to its next epoch unless the Generation is solved, which ends the Trial. The
    /// `trial_observer`, if any, is told when each Trial starts and finishes and when each epoch is evaluated. The
    /// Trials are added to this Experiment.
    pub fn execute(self: *Experiment, allocator: std.mem.Allocator, io: std.Io, rand: std.Random, opts: *Options, start_genome: *const Genome, evaluator: GenerationEvaluator, trial_observer: ?TrialRunObserver) !void {
        var run: usize = 0;
        while (run < opts.num_runs) : (run += 1) {
            // Durations are measured with the monotonic clock: the wall clock can jump, and on macOS it only ticks in
            // whole microseconds, too coarse for a fast generation evaluation.
            const trial_start_time = std.Io.Clock.awake.now(io);
            neat_log.info("\n>>>>> Spawning new population ", .{});
            var pop = Population.init(allocator, rand, start_genome, opts) catch |err| {
                neat_log.info("Failed to spawn new population from start genome", .{});
                return err;
            };
            defer pop.deinit(allocator);
            neat_log.info("OK <<<<<", .{});
            neat_log.info(">>>>> Verifying spawned population ", .{});
            _ = pop.verify() catch |err| {
                neat_log.err("\n!!!!! Population verification failed !!!!!", .{});
                return err;
            };
            neat_log.info("OK <<<<<", .{});

            // create appropriate population's epoch executor
            var epoch_executor = try epochExecutorForCtx(allocator, opts);
            defer epoch_executor.deinit(allocator);

            // start new trial
            var trial = try Trial.init(allocator, run);
            // freed here only if this run fails before the trial is stored into the experiment
            errdefer trial.deinit(allocator);

            if (trial_observer) |to| to.trialRunStarted(allocator, io, trial);

            var generation_id: usize = 0;
            while (generation_id < opts.num_generations) : (generation_id += 1) {
                neat_log.info(">>>>> Generation:{d:3}\tRun: {d}\n", .{ generation_id, run });
                var generation = try Generation.init(allocator, generation_id, run);
                // freed here only if this generation fails before it is stored into the trial
                errdefer generation.deinit(allocator);
                const gen_start_time = std.Io.Clock.awake.now(io);
                evaluator.generationEvaluate(allocator, io, rand, opts, pop, generation) catch |err| {
                    neat_log.info("!!!!! Generation [{d}] evaluation failed !!!!!\n", .{generation_id});
                    return err;
                };

                const gen_end_time = std.Io.Clock.awake.now(io);
                generation.executed = std.Io.Clock.real.now(io);

                // copy the champion before the next epoch changes the Population (and the trial's end frees it)
                try generation.ownChampion(allocator);

                // Turnover population of organisms to the next epoch if appropriate
                if (!generation.solved) {
                    neat_log.debug(">>>>> start next generation", .{});
                    epoch_executor.nextEpoch(allocator, io, rand, opts, generation_id, pop) catch |err| {
                        neat_log.info("!!!!! Epoch execution failed in generation [{d}] !!!!!\n", .{generation_id});
                        return err;
                    };
                }

                // Set generation duration, which also includes preparation for the next epoch
                generation.duration = @intCast(gen_start_time.durationTo(gen_end_time).toNanoseconds());
                try trial.generations.append(allocator, generation);

                if (trial_observer) |to| to.epochEvaluated(trial, generation);

                if (generation.solved) {
                    // stop further evaluation if already solved
                    neat_log.info(">>>>> The winner organism found in [{d}] generation, fitness: {d:.6} <<<<<\n", .{ generation_id, generation.champion.?.fitness });
                    break;
                }
            }
            // holds trial duration
            trial.duration = @intCast(trial_start_time.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds());

            // store trial into experiment
            try self.trials.append(allocator, trial);

            if (trial_observer) |to| to.trialRunFinished(allocator, io, trial);
        }
    }
};

/// Writes a duration given in nanoseconds in a human readable form, such as `850ns`, `1.500ms`, `12.250s` or
/// `1h2m3.000s`.
fn writeDuration(w: *std.Io.Writer, ns: f64) !void {
    if (ns < 0) return w.writeAll("n/a");
    if (ns < std.time.ns_per_us) return w.print("{d}ns", .{@round(ns)});
    if (ns < std.time.ns_per_ms) return w.print("{d:.3}µs", .{ns / std.time.ns_per_us});
    if (ns < std.time.ns_per_s) return w.print("{d:.3}ms", .{ns / std.time.ns_per_ms});
    if (ns < std.time.ns_per_min) return w.print("{d:.3}s", .{ns / std.time.ns_per_s});
    const total_s = ns / std.time.ns_per_s;
    const hours = @floor(total_s / 3600);
    const minutes = @floor((total_s - hours * 3600) / 60);
    const seconds = total_s - hours * 3600 - minutes * 60;
    if (hours > 0) try w.print("{d}h", .{hours});
    return w.print("{d}m{d:.3}s", .{ minutes, seconds });
}

/// Holds the average number of nodes, genes, organisms evaluations,
/// and species diversity of winners among all trials in the experiment.
pub const AvgWinnerStats = struct {
    /// The average number of nodes in the winners' genomes, or -1 if no trial was solved.
    avg_nodes: f64 = -1,
    /// The average number of genes in the winners' genomes, or -1 if no trial was solved.
    avg_genes: f64 = -1,
    /// The average number of organism evaluations it took to find the winners, or -1 if no trial was solved.
    avg_evals: f64 = -1,
    /// The average number of species when the winners were found, or -1 if no trial was solved.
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

// Regression test for audit bug #10: the penalty score must use the average epoch duration in milliseconds.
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

test "Experiment printStatistics without winner" {
    const allocator = std.testing.allocator;
    var exp = try Experiment.init(allocator, 1);
    defer exp.deinit(allocator);
    exp.rand_seed = 42;
    const trial = try Trial.init(allocator, 0);
    trial.duration = 3 * std.time.ns_per_s;
    try exp.trials.append(allocator, trial);
    const gen = try Generation.init(allocator, 0, 0);
    gen.fitness = try allocator.dupe(f64, &.{ 1, 3 });
    gen.age = try allocator.dupe(f64, &.{ 2, 4 });
    gen.complexity = try allocator.dupe(f64, &.{ 5, 7 });
    gen.diversity = 2;
    gen.duration = 2 * std.time.ns_per_ms;
    try trial.generations.append(allocator, gen);

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try exp.printStatistics(allocator, &out.writer);
    const text = out.written();

    try std.testing.expect(std.mem.indexOf(u8, text, "Solved 0 trials from 1, success rate: 0.000000") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "Random seed: 42") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "Trial duration:\t\t3.000s") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "Epoch duration:\t\t2.000ms") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "No winner found in the experiment!!!") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "Averages among winners") == null);
    try std.testing.expect(std.mem.indexOf(u8, text, "\tDiversity:\t\t2.000000\n\tComplexity:\t\t6.000000\n\tAge:\t\t\t3.000000\n\tFitness:\t\t2.000000") != null);
}

test "Experiment printStatistics with winner" {
    const allocator = std.testing.allocator;
    const buildTestSpeciesWithOrganisms = @import("../genetics/species.zig").buildTestSpeciesWithOrganisms;
    var sp = try buildTestSpeciesWithOrganisms(allocator, 1);
    defer sp.deinit(allocator);
    sp.age = 3;
    const champion = sp.organisms.items[2];
    champion.species = sp;

    var exp = try Experiment.init(allocator, 1);
    defer exp.deinit(allocator);
    var i: usize = 0;
    while (i < 2) : (i += 1) {
        const trial = try Trial.init(allocator, i);
        trial.duration = std.time.ns_per_s;
        try exp.trials.append(allocator, trial);
        const gen = try Generation.init(allocator, 0, i);
        gen.fitness = try allocator.dupe(f64, &.{champion.fitness});
        gen.age = try allocator.dupe(f64, &.{3});
        gen.complexity = try allocator.dupe(f64, &.{@floatFromInt(champion.genotype.complexity())});
        gen.diversity = 1;
        gen.duration = std.time.ns_per_ms;
        gen.solved = i == 1;
        gen.champion = champion;
        gen.winner_nodes = 4;
        gen.winner_genes = 3;
        gen.winner_evals = 10;
        try trial.generations.append(allocator, gen);
    }

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try exp.printStatistics(allocator, &out.writer);
    const text = out.written();

    try std.testing.expect(std.mem.indexOf(u8, text, "Solved 1 trials from 2, success rate: 0.500000") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "Champion found in 1 trial run\n\tNodes:\t\t\t4\n\tGenes:\t\t\t3\n\tEvaluations:\t\t10") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "\tAge:\t\t\t3\n\tFitness:\t\t15.000000") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "Averages among winners (successful solvers)\n\tAvg Nodes:\t\t4.0") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "Efficiency score:") != null);
}

const test_utils = @import("test_utils.zig");
const Species = @import("../genetics/species.zig").Species;
const buildTestGenome = @import("../genetics/genome.zig").buildTestGenome;

fn emptyTestExperiment(allocator: std.mem.Allocator) !*Experiment {
    return Experiment.init(allocator, 1);
}

test "Experiment avg Trial duration with empty trials" {
    const allocator = std.testing.allocator;
    var exp = try emptyTestExperiment(allocator);
    defer exp.deinit(allocator);
    try std.testing.expectEqual(@as(f64, -1), exp.avgTrialDuration());
}

test "Experiment avg epoch duration" {
    const allocator = std.testing.allocator;
    var exp = try Experiment.init(allocator, 1);
    defer test_utils.deinitTestExperiment(allocator, exp);
    try exp.trials.append(allocator, try test_utils.buildTestTrialWithGenerationsDuration(allocator, &.{ 3, 10, 2 }));
    try exp.trials.append(allocator, try test_utils.buildTestTrialWithGenerationsDuration(allocator, &.{ 1, 1, 1 }));
    try std.testing.expectEqual(@as(f64, 3), exp.avgEpochDuration());
}

test "Experiment avg epoch duration with empty trials" {
    const allocator = std.testing.allocator;
    var exp = try emptyTestExperiment(allocator);
    defer exp.deinit(allocator);
    try std.testing.expectEqual(-1, exp.avgEpochDuration());
}

test "Experiment avg generations per trial" {
    const allocator = std.testing.allocator;
    var exp = try Experiment.init(allocator, 1);
    defer test_utils.deinitTestExperiment(allocator, exp);
    for ([_]usize{ 5, 8, 6, 1 }, 0..) |n, i| try exp.trials.append(allocator, try test_utils.buildTestTrial(allocator, i, n));
    try std.testing.expectEqual(5, exp.avgGenerationsPerTrial());
}

test "Experiment avg generations per trial with empty trials" {
    const allocator = std.testing.allocator;
    var exp = try emptyTestExperiment(allocator);
    defer exp.deinit(allocator);
    try std.testing.expectEqual(0, exp.avgGenerationsPerTrial());
}

test "Experiment most recent trial eval time" {
    const allocator = std.testing.allocator;
    var exp = try Experiment.init(allocator, 1);
    defer exp.deinit(allocator);
    const now: i96 = 1_000_000;
    for ([_]i96{ 0, -1, -2 }, 0..) |offset, i| {
        const trial = try Trial.init(allocator, i);
        try exp.trials.append(allocator, trial);
        const gen = try Generation.init(allocator, 0, i);
        gen.executed = std.Io.Timestamp.fromNanoseconds(now + offset);
        try trial.generations.append(allocator, gen);
    }
    try std.testing.expectEqual(now, exp.mostRecentTrialEvalTime().toNanoseconds());
}

test "Experiment most recent trial eval time with empty trials" {
    const allocator = std.testing.allocator;
    var exp = try emptyTestExperiment(allocator);
    defer exp.deinit(allocator);
    try std.testing.expectEqual(std.Io.Timestamp.zero, exp.mostRecentTrialEvalTime());
}

test "Experiment best organism" {
    const allocator = std.testing.allocator;
    var exp = try Experiment.init(allocator, 1);
    defer test_utils.deinitTestExperiment(allocator, exp);
    const fitness_multipliers = [_]f64{ 1.0, 2.0, 3.0 };
    for (fitness_multipliers, 0..) |fm, i| try exp.trials.append(allocator, try test_utils.buildTestTrialWithFitnessMultiplier(allocator, i, i + 2, fm));
    const best_org = try exp.bestOrganism(allocator, true);
    try std.testing.expect(best_org != null);
    // the last trial
    try std.testing.expectEqual(@as(usize, 2), best_org.?.flag);
    // the best organism of last generation of last trial
    try std.testing.expectEqual(test_utils.fitnessScore(2 + 2) * fitness_multipliers[2], best_org.?.fitness);
}

test "Experiment best organism with empty trials" {
    const allocator = std.testing.allocator;
    var exp = try emptyTestExperiment(allocator);
    defer exp.deinit(allocator);
    try std.testing.expect((try exp.bestOrganism(allocator, true)) == null);
}

test "Experiment solved" {
    const allocator = std.testing.allocator;
    var exp = try Experiment.init(allocator, 1);
    defer test_utils.deinitTestExperiment(allocator, exp);
    for ([_]usize{ 2, 3, 5 }, 0..) |n, i| try exp.trials.append(allocator, try test_utils.buildTestTrial(allocator, i + 1, n));
    try std.testing.expect(exp.solved());
}

test "Experiment solved with empty trials" {
    const allocator = std.testing.allocator;
    var exp = try emptyTestExperiment(allocator);
    defer exp.deinit(allocator);
    try std.testing.expect(!exp.solved());
}

test "Experiment best fitness" {
    const allocator = std.testing.allocator;
    var exp = try Experiment.init(allocator, 1);
    defer test_utils.deinitTestExperiment(allocator, exp);
    const fitness_multipliers = [_]f64{ 1.0, 2.0, 3.0 };
    var expected: [fitness_multipliers.len]f64 = undefined;
    for (fitness_multipliers, 0..) |fm, i| {
        try exp.trials.append(allocator, try test_utils.buildTestTrialWithFitnessMultiplier(allocator, i, i + 2, fm));
        expected[i] = test_utils.fitnessScore(i + 2) * fm;
    }
    const best_fitness = try exp.bestFitness(allocator);
    defer allocator.free(best_fitness);
    try std.testing.expectEqualSlices(f64, &expected, best_fitness);
}

test "Experiment best fitness with empty trials" {
    const allocator = std.testing.allocator;
    var exp = try emptyTestExperiment(allocator);
    defer exp.deinit(allocator);
    const best_fitness = try exp.bestFitness(allocator);
    defer allocator.free(best_fitness);
    try std.testing.expectEqual(@as(usize, 0), best_fitness.len);
}

test "Experiment best species age" {
    const allocator = std.testing.allocator;
    var exp = try Experiment.init(allocator, 1);
    defer test_utils.deinitTestExperiment(allocator, exp);
    for ([_]usize{ 10, 20, 30 }, 0..) |id, i| try exp.trials.append(allocator, try test_utils.buildTestTrial(allocator, id, i + 1));
    // assign species to the best organisms
    const expected = [_]f64{ 10, 15, 1 };
    var species: [expected.len]*Species = undefined;
    var species_count: usize = 0;
    defer for (species[0..species_count]) |sp| sp.deinit(allocator);
    for (exp.trials.items, 0..) |t, i| {
        if (try t.bestOrganism(allocator, false)) |org| {
            species[i] = try Species.init(allocator, @intCast(i));
            species_count += 1;
            species[i].age = @intFromFloat(expected[i]);
            org.species = species[i];
        }
    }
    const best_age = try exp.bestSpeciesAge(allocator);
    defer allocator.free(best_age);
    try std.testing.expectEqualSlices(f64, &expected, best_age);
}

test "Experiment best species age with empty trials" {
    const allocator = std.testing.allocator;
    var exp = try emptyTestExperiment(allocator);
    defer exp.deinit(allocator);
    const best_age = try exp.bestSpeciesAge(allocator);
    defer allocator.free(best_age);
    try std.testing.expectEqual(0, best_age.len);
}

test "Experiment best complexity" {
    const allocator = std.testing.allocator;
    var exp = try Experiment.init(allocator, 1);
    defer test_utils.deinitTestExperiment(allocator, exp);
    for ([_]usize{ 3, 4, 2 }, 0..) |n, i| try exp.trials.append(allocator, try test_utils.buildTestTrialWithBestOrganismGenesis(allocator, i + 1, n));
    const best_complexity = try exp.bestComplexity(allocator);
    defer allocator.free(best_complexity);
    try std.testing.expectEqualSlices(f64, &.{ 7.0, 7.0, 7.0 }, best_complexity);
}

test "Experiment best complexity with empty trials" {
    const allocator = std.testing.allocator;
    var exp = try emptyTestExperiment(allocator);
    defer exp.deinit(allocator);
    const best_complexity = try exp.bestComplexity(allocator);
    defer allocator.free(best_complexity);
    try std.testing.expectEqual(0, best_complexity.len);
}

test "Experiment avg diversity" {
    const allocator = std.testing.allocator;
    var exp = try Experiment.init(allocator, 1);
    defer test_utils.deinitTestExperiment(allocator, exp);
    for ([_]usize{ 2, 3, 5 }) |n| try exp.trials.append(allocator, try test_utils.buildTestTrial(allocator, 1, n));
    const avg_diversity = try exp.avgDiversity(allocator);
    defer allocator.free(avg_diversity);
    const d: f64 = @floatFromInt(test_utils.test_diversity);
    try std.testing.expectEqualSlices(f64, &.{ d, d, d }, avg_diversity);
}

test "Experiment avg diversity with empty trials" {
    const allocator = std.testing.allocator;
    var exp = try emptyTestExperiment(allocator);
    defer exp.deinit(allocator);
    const avg_diversity = try exp.avgDiversity(allocator);
    defer allocator.free(avg_diversity);
    try std.testing.expectEqual(0, avg_diversity.len);
}

test "Experiment epochs per trial" {
    const allocator = std.testing.allocator;
    var exp = try Experiment.init(allocator, 1);
    defer test_utils.deinitTestExperiment(allocator, exp);
    const expected = [_]f64{ 2, 3, 5 };
    for (expected) |n| try exp.trials.append(allocator, try test_utils.buildTestTrial(allocator, 1, @intFromFloat(n)));
    const epochs = try exp.epochsPerTrial(allocator);
    defer allocator.free(epochs);
    try std.testing.expectEqualSlices(f64, &expected, epochs);
}

test "Experiment epochs per trial with empty trials" {
    const allocator = std.testing.allocator;
    var exp = try emptyTestExperiment(allocator);
    defer exp.deinit(allocator);
    const epochs = try exp.epochsPerTrial(allocator);
    defer allocator.free(epochs);
    try std.testing.expectEqual(0, epochs.len);
}

test "Experiment trials solved" {
    const allocator = std.testing.allocator;
    var exp = try Experiment.init(allocator, 1);
    defer test_utils.deinitTestExperiment(allocator, exp);
    try test_utils.createTrialsWithNSolved(allocator, exp, &.{ 2, 3, 5 }, 2, false);
    try std.testing.expectEqual(2, exp.trialsSolved());
}

test "Experiment trials solved with empty trials" {
    const allocator = std.testing.allocator;
    var exp = try emptyTestExperiment(allocator);
    defer exp.deinit(allocator);
    try std.testing.expectEqual(0, exp.trialsSolved());
}

test "Experiment success rate" {
    const allocator = std.testing.allocator;
    var exp = try Experiment.init(allocator, 1);
    defer test_utils.deinitTestExperiment(allocator, exp);
    try test_utils.createTrialsWithNSolved(allocator, exp, &.{ 2, 3, 5 }, 2, false);
    try std.testing.expectEqual(@as(f64, 2.0) / 3.0, exp.successRate());
}

test "Experiment success rate with empty trials" {
    const allocator = std.testing.allocator;
    var exp = try emptyTestExperiment(allocator);
    defer exp.deinit(allocator);
    try std.testing.expectEqual(0, exp.successRate());
}

test "Experiment avg winner statistics" {
    const allocator = std.testing.allocator;
    var exp = try Experiment.init(allocator, 1);
    defer test_utils.deinitTestExperiment(allocator, exp);
    for ([_]usize{ 2, 3, 5 }) |n| try exp.trials.append(allocator, try test_utils.buildTestTrial(allocator, 1, n));
    const stats = exp.avgWinnerStats();
    try std.testing.expectEqual(@as(f64, @floatFromInt(test_utils.test_winner_nodes)), stats.avg_nodes);
    try std.testing.expectEqual(@as(f64, @floatFromInt(test_utils.test_winner_genes)), stats.avg_genes);
    try std.testing.expectEqual(@as(f64, @floatFromInt(test_utils.test_winner_evals)), stats.avg_evals);
    try std.testing.expectEqual(@as(f64, @floatFromInt(test_utils.test_diversity)), stats.avg_diversity);
}

test "Experiment avg winner statistics not solved" {
    const allocator = std.testing.allocator;
    var exp = try Experiment.init(allocator, 1);
    defer test_utils.deinitTestExperiment(allocator, exp);
    try test_utils.createTrialsWithNSolved(allocator, exp, &.{ 2, 3, 5 }, 0, false);
    const stats = exp.avgWinnerStats();
    try std.testing.expectEqual(-1, stats.avg_nodes);
    try std.testing.expectEqual(-1, stats.avg_genes);
    try std.testing.expectEqual(-1, stats.avg_evals);
    try std.testing.expectEqual(-1, stats.avg_diversity);
}

test "Experiment avg winner statistics with empty trials" {
    const allocator = std.testing.allocator;
    var exp = try emptyTestExperiment(allocator);
    defer exp.deinit(allocator);
    const stats = exp.avgWinnerStats();
    try std.testing.expectEqual(-1, stats.avg_nodes);
    try std.testing.expectEqual(-1, stats.avg_genes);
    try std.testing.expectEqual(-1, stats.avg_evals);
    try std.testing.expectEqual(-1, stats.avg_diversity);
}

test "Experiment efficiency score" {
    const allocator = std.testing.allocator;
    var exp = try Experiment.init(allocator, 1);
    defer test_utils.deinitTestExperiment(allocator, exp);
    try test_utils.createTrialsWithNSolved(allocator, exp, &.{ 2, 3, 5 }, 2, true);
    const mean_complexity: f64 = 7.0;
    const mean_fitness: f64 = std.math.e;
    const success_rate = exp.successRate();
    const log_penalty_score = @log(exp.penaltyScore(mean_complexity));
    const score = success_rate * mean_fitness / log_penalty_score;
    try std.testing.expectApproxEqAbs(score, exp.efficiencyScore(), 1e-12);
}

test "Experiment efficiency score with max fitness" {
    const allocator = std.testing.allocator;
    var exp = try Experiment.init(allocator, 1);
    defer test_utils.deinitTestExperiment(allocator, exp);
    exp.max_fitness_score = std.math.e * 2.0;
    try test_utils.createTrialsWithNSolved(allocator, exp, &.{ 2, 3, 5 }, 2, true);
    const mean_complexity: f64 = 7.0;
    var mean_fitness: f64 = std.math.e;
    const success_rate = exp.successRate();
    const log_penalty_score = @log(exp.penaltyScore(mean_complexity));
    mean_fitness = (mean_fitness / exp.max_fitness_score.?) * 100;
    const score = success_rate * mean_fitness / log_penalty_score;
    try std.testing.expectApproxEqAbs(score, exp.efficiencyScore(), 1e-12);
}

test "Experiment efficiency score with empty trials" {
    const allocator = std.testing.allocator;
    var exp = try emptyTestExperiment(allocator);
    defer exp.deinit(allocator);
    try std.testing.expectEqual(0, exp.efficiencyScore());
}

const MockGenerationEvaluator = struct {
    calls: usize = 0,
    fail: bool = false,

    /// Counts the call, and fails if `fail` is set.
    pub fn generationEvaluate(self: *MockGenerationEvaluator, _: std.mem.Allocator, _: std.Io, _: std.Random, _: *const Options, _: *const Population, _: *const Generation) !void {
        self.calls += 1;
        if (self.fail) return error.EvaluationError;
    }
};

const MockTrialRunObserver = struct {
    started: usize = 0,
    finished: usize = 0,
    evaluated: usize = 0,

    /// Counts the trial runs started.
    pub fn trialRunStarted(self: *MockTrialRunObserver, _: std.mem.Allocator, _: std.Io, _: *const Trial) void {
        self.started += 1;
    }

    /// Counts the trial runs finished.
    pub fn trialRunFinished(self: *MockTrialRunObserver, _: std.mem.Allocator, _: std.Io, _: *const Trial) void {
        self.finished += 1;
    }

    /// Counts the epochs evaluated.
    pub fn epochEvaluated(self: *MockTrialRunObserver, _: *const Trial, _: *const Generation) void {
        self.evaluated += 1;
    }
};

test "Experiment execute" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(std.testing.random_seed);
    var opts = try Options.json.readFile(allocator, std.testing.io, "data/basic_opts.json");
    defer opts.deinit(allocator);
    opts.num_runs = 10;
    opts.num_generations = 10;
    // a small population keeps the test fast
    opts.pop_size = 50;

    var genome = try buildTestGenome(allocator, 1);
    defer genome.deinit(allocator);

    var exp = try Experiment.init(allocator, 0);
    defer exp.deinit(allocator);

    var gen_evaluator = MockGenerationEvaluator{};
    var trials_observer = MockTrialRunObserver{};
    try exp.execute(allocator, std.testing.io, prng.random(), opts, genome, GenerationEvaluator.init(&gen_evaluator), TrialRunObserver.init(&trials_observer));

    try std.testing.expectEqual(opts.num_runs, exp.trials.items.len);
    try std.testing.expect(exp.avgTrialDuration() > 0);
    try std.testing.expect(exp.avgEpochDuration() > 0);
    try std.testing.expectEqual(@as(f64, @floatFromInt(opts.num_generations)), exp.avgGenerationsPerTrial());
    try std.testing.expect(!exp.solved());

    try std.testing.expectEqual(opts.num_runs * opts.num_generations, gen_evaluator.calls);
    try std.testing.expectEqual(opts.num_runs, trials_observer.started);
    try std.testing.expectEqual(opts.num_runs, trials_observer.finished);
    try std.testing.expectEqual(opts.num_runs * opts.num_generations, trials_observer.evaluated);
}

test "Experiment execute evaluation error" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(std.testing.random_seed);
    var opts = try Options.json.readFile(allocator, std.testing.io, "data/basic_opts.json");
    defer opts.deinit(allocator);
    opts.num_runs = 10;
    opts.num_generations = 10;
    opts.pop_size = 50;

    var genome = try buildTestGenome(allocator, 1);
    defer genome.deinit(allocator);

    var exp = try Experiment.init(allocator, 0);
    defer exp.deinit(allocator);

    var gen_evaluator = MockGenerationEvaluator{ .fail = true };
    try std.testing.expectError(error.EvaluationError, exp.execute(allocator, std.testing.io, prng.random(), opts, genome, GenerationEvaluator.init(&gen_evaluator), null));
    try std.testing.expectEqual(1, gen_evaluator.calls);
    try std.testing.expectEqual(0, exp.trials.items.len);
}

test "resolveRandSeed keeps a given seed" {
    try std.testing.expectEqual(0, resolveRandSeed(std.testing.io, 0));
    try std.testing.expectEqual(42, resolveRandSeed(std.testing.io, 42));
    try std.testing.expectEqual(std.math.maxInt(i64), resolveRandSeed(std.testing.io, std.math.maxInt(i64)));
}

test "resolveRandSeed uses the current time for a negative seed" {
    const before: u64 = @intCast(std.Io.Clock.real.now(std.testing.io).toNanoseconds());
    const seed = resolveRandSeed(std.testing.io, -1);
    const after: u64 = @intCast(std.Io.Clock.real.now(std.testing.io).toNanoseconds());
    try std.testing.expect(seed >= before and seed <= after);
}

fn buildEncodeTestExperiment(allocator: std.mem.Allocator) !*Experiment {
    var exp = try Experiment.init(allocator, 1);
    errdefer test_utils.deinitTestExperiment(allocator, exp);
    exp.name = "Test Encode Decode";
    exp.rand_seed = 42;
    exp.max_fitness_score = 16.0;
    for (0..3) |i| {
        const trial = try test_utils.buildTestTrial(allocator, i + 1, 10);
        exp.trials.append(allocator, trial) catch |err| {
            test_utils.deinitTestTrial(allocator, trial);
            return err;
        };
    }
    return exp;
}

fn expectExperimentsEqual(expected: *const Experiment, actual: *const Experiment) !void {
    try std.testing.expectEqual(expected.id, actual.id);
    try std.testing.expectEqualStrings(expected.name, actual.name);
    try std.testing.expectEqual(expected.rand_seed, actual.rand_seed);
    try std.testing.expectEqual(expected.max_fitness_score, actual.max_fitness_score);
    try std.testing.expectEqual(expected.trials.items.len, actual.trials.items.len);
    for (expected.trials.items, actual.trials.items) |et, at| {
        try std.testing.expectEqual(et.id, at.id);
        try std.testing.expectEqual(et.duration, at.duration);
        try std.testing.expectEqual(et.generations.items.len, at.generations.items.len);
        for (et.generations.items, at.generations.items) |eg, ag| try test_utils.expectGenerationsEqual(eg, ag);
    }
}

test "Experiment.binary.write then binary.read" {
    const allocator = std.testing.allocator;
    var exp = try buildEncodeTestExperiment(allocator);
    defer test_utils.deinitTestExperiment(allocator, exp);

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try Experiment.binary.write(exp, &out.writer);
    try std.testing.expect(std.mem.startsWith(u8, out.written(), dat_magic));

    var reader: std.Io.Reader = .fixed(out.written());
    var decoded = try Experiment.binary.read(allocator, &reader);
    defer decoded.deinit(allocator);
    try expectExperimentsEqual(exp, decoded);
    try std.testing.expectEqual(@as(usize, 0), reader.bufferedLen());

    // without a maximal fitness score
    exp.max_fitness_score = null;
    var out_no_max: std.Io.Writer.Allocating = .init(allocator);
    defer out_no_max.deinit();
    try Experiment.binary.write(exp, &out_no_max.writer);
    var reader_no_max: std.Io.Reader = .fixed(out_no_max.written());
    var decoded_no_max = try Experiment.binary.read(allocator, &reader_no_max);
    defer decoded_no_max.deinit(allocator);
    try expectExperimentsEqual(exp, decoded_no_max);
}

test "Experiment.binary.write error" {
    const allocator = std.testing.allocator;
    const exp = try buildEncodeTestExperiment(allocator);
    defer test_utils.deinitTestExperiment(allocator, exp);

    var failing: std.Io.Writer = .failing;
    try std.testing.expectError(error.WriteFailed, Experiment.binary.write(exp, &failing));
}

test "Experiment.binary.read error" {
    const allocator = std.testing.allocator;
    var failing: std.Io.Reader = .failing;
    try std.testing.expectError(error.ReadFailed, Experiment.binary.read(allocator, &failing));

    var not_dat: std.Io.Reader = .fixed("not an experiment");
    try std.testing.expectError(error.MalformedExperimentData, Experiment.binary.read(allocator, &not_dat));
    var wrong_version: std.Io.Reader = .fixed(dat_magic ++ [_]u8{dat_version + 1});
    try std.testing.expectError(error.UnsupportedExperimentDataVersion, Experiment.binary.read(allocator, &wrong_version));

    // the data ends early (everything decoded so far is freed)
    const exp = try buildEncodeTestExperiment(allocator);
    defer test_utils.deinitTestExperiment(allocator, exp);
    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try Experiment.binary.write(exp, &out.writer);
    var truncated: std.Io.Reader = .fixed(out.written()[0 .. out.written().len / 2]);
    try std.testing.expect(std.meta.isError(Experiment.binary.read(allocator, &truncated)));
}

test "Experiment.binary.writeFile then binary.readFile" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}/out/Test.dat", .{tmp.sub_path});
    defer allocator.free(path);

    var exp = try buildEncodeTestExperiment(allocator);
    defer test_utils.deinitTestExperiment(allocator, exp);
    try Experiment.binary.writeFile(exp, io, path);

    var decoded = try Experiment.binary.readFile(allocator, io, path);
    defer decoded.deinit(allocator);
    try expectExperimentsEqual(exp, decoded);
    // statistics work on the decoded data
    try std.testing.expectEqual(exp.avgTrialDuration(), decoded.avgTrialDuration());
    try std.testing.expectEqual(exp.efficiencyScore(), decoded.efficiencyScore());
}
