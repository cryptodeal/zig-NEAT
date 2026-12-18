//! Test fixtures shared by the experiment unit tests.

const std = @import("std");

const Generation = @import("generation.zig").Generation;
const Trial = @import("trial.zig").Trial;
const Experiment = @import("experiment.zig").Experiment;
const Organism = @import("../genetics/organism.zig").Organism;
const buildTestGenome = @import("../genetics/genome.zig").buildTestGenome;

/// The diversity of each test Generation.
pub const test_diversity = 32;
/// The winner's number of evaluations in each test Generation.
pub const test_winner_evals = 12423;
/// The winner's number of nodes in each test Generation.
pub const test_winner_nodes = 7;
/// The winner's number of genes in each test Generation.
pub const test_winner_genes = 5;

/// The Species ages of each test Generation.
pub const test_age = [_]f64{ 1.0, 3.0, 4.0, 10.0 };
/// The Organism complexities of each test Generation.
pub const test_complexity = [_]f64{ 34.0, 21.0, 56.0, 15.0 };
/// The Organism fitness values of each test Generation, before the champion's.
pub const test_fitness = [_]f64{ 10.0, 30.0, 40.0 };

/// Returns the champion's fitness for the Generation at `index` (`index` times e).
pub fn fitnessScore(index: usize) f64 {
    return @as(f64, @floatFromInt(index)) * std.math.e;
}

/// Builds a solved test Generation with a champion Organism (owned by the caller, see `freeChampions`).
/// Its `executed` time is the Generation id (in seconds), to keep tests deterministic.
// goNEAT sets `Executed` to the current time; the Generation id is used instead to keep tests deterministic.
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

/// Builds a solved test Generation with a champion Organism (see `buildTestGenerationWithDuration`), taking 1 to 10
/// seconds depending on `gen_id`.
// goNEAT uses a random duration of 0-9 seconds; a deterministic one is used here.
pub fn buildTestGeneration(allocator: std.mem.Allocator, gen_id: usize, fitness: f64) !*Generation {
    return buildTestGenerationWithDuration(allocator, gen_id, fitness, (@as(u64, gen_id % 10) + 1) * std.time.ns_per_s);
}

/// Builds a test Trial with id `id` and `num_generations` solved Generations, whose champions' fitness is multiplied by
/// `fitness_multiplier`. Free it with `deinitTestTrial`.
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

/// Builds a test Trial with id `id` and `num_generations` solved Generations. Free it with `deinitTestTrial`.
pub fn buildTestTrial(allocator: std.mem.Allocator, id: usize, num_generations: usize) !*Trial {
    return buildTestTrialWithFitnessMultiplier(allocator, id, num_generations, 1.0);
}

/// Builds a test Trial with one solved Generation for each of the `durations` (in nanoseconds). Free it with
/// `deinitTestTrial`.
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

/// Builds a test Trial (see `buildTestTrial`) whose champions' phenotypes are already built. Free it with
/// `deinitTestTrial`.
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
pub fn freeChampions(allocator: std.mem.Allocator, trial: *const Trial) void {
    for (trial.generations.items) |gen| {
        if (gen.champion) |c| c.deinit(allocator);
        gen.champion = null;
    }
}

/// Frees a test Trial and the champions of its Generations.
pub fn deinitTestTrial(allocator: std.mem.Allocator, trial: *Trial) void {
    freeChampions(allocator, trial);
    trial.deinit(allocator);
}

/// Frees a test Experiment and the champions of its Trials' Generations.
pub fn deinitTestExperiment(allocator: std.mem.Allocator, exp: *Experiment) void {
    for (exp.trials.items) |t| freeChampions(allocator, t);
    exp.deinit(allocator);
}

/// Checks that two Generations hold the same data, champion included (compared by its encoded fields).
pub fn expectGenerationsEqual(expected: *const Generation, actual: *const Generation) !void {
    try std.testing.expectEqual(expected.id, actual.id);
    try std.testing.expectEqual(expected.executed.toNanoseconds(), actual.executed.toNanoseconds());
    try std.testing.expectEqual(expected.duration, actual.duration);
    try std.testing.expectEqual(expected.solved, actual.solved);
    try std.testing.expectEqualSlices(f64, expected.fitness, actual.fitness);
    try std.testing.expectEqualSlices(f64, expected.age, actual.age);
    try std.testing.expectEqualSlices(f64, expected.complexity, actual.complexity);
    try std.testing.expectEqual(expected.diversity, actual.diversity);
    try std.testing.expectEqual(expected.winner_evals, actual.winner_evals);
    try std.testing.expectEqual(expected.winner_nodes, actual.winner_nodes);
    try std.testing.expectEqual(expected.winner_genes, actual.winner_genes);
    try std.testing.expectEqual(expected.trial_id, actual.trial_id);

    try std.testing.expectEqual(expected.champion == null, actual.champion == null);
    const exp_org = expected.champion orelse return;
    const act_org = actual.champion.?;
    try std.testing.expectEqual(exp_org.fitness, act_org.fitness);
    try std.testing.expectEqual(exp_org.is_winner, act_org.is_winner);
    try std.testing.expectEqual(exp_org.generation, act_org.generation);
    try std.testing.expectEqual(exp_org.expected_offspring, act_org.expected_offspring);
    try std.testing.expectEqual(exp_org.error_value, act_org.error_value);
    try std.testing.expectEqual(exp_org.genotype.id, act_org.genotype.id);
    try std.testing.expect(try exp_org.genotype.isEql(act_org.genotype));
}
