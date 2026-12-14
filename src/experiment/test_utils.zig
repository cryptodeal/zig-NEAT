//! Test fixtures shared by the experiment unit tests (ports of goNEAT's experiment test helpers).

const std = @import("std");

const Generation = @import("generation.zig").Generation;
const Trial = @import("trial.zig").Trial;
const Experiment = @import("experiment.zig").Experiment;
const Organism = @import("../genetics/organism.zig").Organism;
const buildTestGenome = @import("../genetics/genome.zig").buildTestGenome;

pub const test_diversity: usize = 32;
pub const test_winner_evals: usize = 12423;
pub const test_winner_nodes: usize = 7;
pub const test_winner_genes: usize = 5;

pub const test_age = [_]f64{ 1.0, 3.0, 4.0, 10.0 };
pub const test_complexity = [_]f64{ 34.0, 21.0, 56.0, 15.0 };
pub const test_fitness = [_]f64{ 10.0, 30.0, 40.0 };

pub fn fitnessScore(index: usize) f64 {
    return @as(f64, @floatFromInt(index)) * std.math.e;
}

/// Builds a solved test Generation with a champion Organism (owned by the caller, see `freeChampions`).
/// goNEAT sets `Executed` to the current time; here the Generation id (in seconds) is used to keep tests deterministic.
pub fn buildTestGenerationWithDuration(allocator: std.mem.Allocator, gen_id: usize, fitness: f64, duration: u64) !*Generation {
    const epoch = try Generation.init(allocator, gen_id, 0);
    errdefer epoch.deinit(allocator);
    epoch.executed = std.Io.Timestamp.fromNanoseconds(@as(i96, @intCast(gen_id)) * std.time.ns_per_s);
    epoch.solved = true;
    epoch.fitness = try allocator.alloc(f64, test_fitness.len + 1);
    @memcpy(epoch.fitness[0..test_fitness.len], &test_fitness);
    epoch.fitness[test_fitness.len] = fitness;
    epoch.age = try allocator.dupe(f64, &test_age);
    epoch.complexity = try allocator.dupe(f64, &test_complexity);
    epoch.diversity = test_diversity;
    epoch.winner_evals = test_winner_evals;
    epoch.winner_nodes = test_winner_nodes;
    epoch.winner_genes = test_winner_genes;
    epoch.duration = duration;

    const genome = try buildTestGenome(allocator, gen_id);
    const org = Organism.init(allocator, fitness, genome, gen_id) catch |err| {
        genome.deinit(allocator);
        return err;
    };
    org.is_winner = true;
    epoch.champion = org;
    return epoch;
}

/// goNEAT uses a random duration of 0-9 seconds; a deterministic one is used here.
pub fn buildTestGeneration(allocator: std.mem.Allocator, gen_id: usize, fitness: f64) !*Generation {
    return buildTestGenerationWithDuration(allocator, gen_id, fitness, (@as(u64, gen_id % 10) + 1) * std.time.ns_per_s);
}

pub fn buildTestTrialWithFitnessMultiplier(allocator: std.mem.Allocator, id: usize, num_generations: usize, fitness_multiplier: f64) !*Trial {
    const trial = try Trial.init(allocator, id);
    errdefer deinitTestTrial(allocator, trial);
    var i: usize = 0;
    while (i < num_generations) : (i += 1) {
        const gen = try buildTestGeneration(allocator, i + 1, fitnessScore(i + 1) * fitness_multiplier);
        trial.generations.append(allocator, gen) catch |err| {
            if (gen.champion) |c| c.deinit(allocator);
            gen.deinit(allocator);
            return err;
        };
    }
    return trial;
}

pub fn buildTestTrial(allocator: std.mem.Allocator, id: usize, num_generations: usize) !*Trial {
    return buildTestTrialWithFitnessMultiplier(allocator, id, num_generations, 1.0);
}

pub fn buildTestTrialWithGenerationsDuration(allocator: std.mem.Allocator, durations: []const u64) !*Trial {
    const trial = try Trial.init(allocator, 1);
    errdefer deinitTestTrial(allocator, trial);
    for (durations, 0..) |d, i| {
        const gen = try buildTestGenerationWithDuration(allocator, i, fitnessScore(i), d);
        trial.generations.append(allocator, gen) catch |err| {
            if (gen.champion) |c| c.deinit(allocator);
            gen.deinit(allocator);
            return err;
        };
    }
    return trial;
}

pub fn buildTestTrialWithBestOrganismGenesis(allocator: std.mem.Allocator, id: usize, num_generations: usize) !*Trial {
    const trial = try buildTestTrial(allocator, id, num_generations);
    errdefer deinitTestTrial(allocator, trial);
    // do genesis of best organisms
    for (trial.generations.items) |gen| _ = try gen.champion.?.getPhenotype(allocator);
    return trial;
}

/// Appends Trials with the given numbers of generations to the Experiment; only the first `solved_number` are solved.
pub fn createTrialsWithNSolved(allocator: std.mem.Allocator, exp: *Experiment, generations: []const usize, solved_number: usize, enable_genesis: bool) !void {
    var solved_left = solved_number;
    for (generations, 0..) |num_gens, i| {
        const trial = if (enable_genesis) try buildTestTrialWithBestOrganismGenesis(allocator, i, num_gens) else try buildTestTrial(allocator, i, num_gens);
        exp.trials.append(allocator, trial) catch |err| {
            deinitTestTrial(allocator, trial);
            return err;
        };
        const solved = solved_left > 0;
        if (solved_left > 0) solved_left -= 1;
        for (trial.generations.items) |gen| gen.solved = solved;
    }
}

/// Frees the champion Organisms of the Trial's Generations (not owned by Generation).
pub fn freeChampions(allocator: std.mem.Allocator, trial: *Trial) void {
    for (trial.generations.items) |gen| {
        if (gen.champion) |c| c.deinit(allocator);
        gen.champion = null;
    }
}

pub fn deinitTestTrial(allocator: std.mem.Allocator, trial: *Trial) void {
    freeChampions(allocator, trial);
    trial.deinit(allocator);
}

pub fn deinitTestExperiment(allocator: std.mem.Allocator, exp: *Experiment) void {
    for (exp.trials.items) |t| freeChampions(allocator, t);
    exp.deinit(allocator);
}
