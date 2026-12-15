const std = @import("std");

const fitnessComparison = @import("../genetics/organism.zig").fitnessComparison;
const Generation = @import("generation.zig").Generation;
const Organism = @import("../genetics/organism.zig").Organism;

// Trial holds statistics about one experiment run.
pub const Trial = struct {
    /// The trial number.
    id: u64,
    /// The results per generation in this trial.
    generations: std.ArrayList(*Generation),
    /// The winner generation.
    winner_generation: ?*Generation = null,

    /// The elapsed time between trial start and finish.
    duration: u64 = 0,

    /// Initializes a new Trial.
    pub fn init(allocator: std.mem.Allocator, id: u64) !*Trial {
        const self = try allocator.create(Trial);
        self.* = .{
            .id = id,
            .generations = .empty,
        };
        return self;
    }

    /// Frees all associated memory.
    pub fn deinit(self: *Trial, allocator: std.mem.Allocator) void {
        for (self.generations.items) |gen| gen.deinit(allocator);
        self.generations.deinit(allocator);
        allocator.destroy(self);
    }

    /// Calculates average duration of evaluations among all
    /// generations of organism populations in this trial.
    pub fn avgEpochDuration(self: *Trial) i64 {
        var total: u64 = 0;
        for (self.generations.items) |generation| total += generation.duration;
        if (self.generations.items.len > 0) {
            return @as(i64, @intCast(total / @as(u64, @intCast(self.generations.items.len))));
        } else return -1;
    }

    /// Used to get time of the epoch executed most recently within this trial.
    /// Returns `std.Io.Timestamp.zero` if there are no epochs (goNEAT returns the zero `time.Time`).
    pub fn recentEpochEvalTime(self: *Trial) std.Io.Timestamp {
        var u: std.Io.Timestamp = .zero;
        for (self.generations.items) |gen| {
            if (u.toNanoseconds() < gen.executed.toNanoseconds()) {
                u = gen.executed;
            }
        }
        return u;
    }

    /// Finds the most fit organism among all epochs in this trial. It's also possible to
    /// get the best organism only among successful solvers of the experiment's problem.
    pub fn bestOrganism(self: *Trial, allocator: std.mem.Allocator, only_solvers: bool) !?*Organism {
        var orgs: std.ArrayList(*Organism) = .empty;
        defer orgs.deinit(allocator);
        for (self.generations.items) |e| {
            if (!only_solvers) {
                try orgs.append(allocator, e.champion.?);
            } else if (e.solved) {
                try orgs.append(allocator, e.champion.?);
            }
        }
        if (orgs.items.len > 0) {
            std.mem.sort(*Organism, orgs.items, {}, fitnessComparison);
            std.mem.reverse(*Organism, orgs.items);
            return orgs.items[0];
        } else return null;
    }

    /// Check whether any of the generations in this trial has solved the problem.
    pub fn solved(self: *Trial) bool {
        for (self.generations.items) |e| {
            if (e.solved) return true;
        }
        return false;
    }

    /// Returns the fitness values of the champion organisms per generation in this trial.
    pub fn championsFitness(self: *Trial, allocator: std.mem.Allocator) ![]f64 {
        const x = try allocator.alloc(f64, self.generations.items.len);
        for (self.generations.items, 0..) |e, i| {
            x[i] = e.champion.?.fitness;
        }
        return x;
    }

    /// Returns the age of the species of the champion per generation in this trial.
    pub fn championSpeciesAges(self: *Trial, allocator: std.mem.Allocator) ![]f64 {
        const x = try allocator.alloc(f64, self.generations.items.len);
        for (self.generations.items, 0..) |e, i| {
            x[i] = @as(f64, @floatFromInt(e.champion.?.species.age));
        }
        return x;
    }

    /// Returns the complexities of the champion organisms per generation in this trial.
    pub fn championsComplexities(self: *Trial, allocator: std.mem.Allocator) ![]f64 {
        const x = try allocator.alloc(f64, self.generations.items.len);
        for (self.generations.items, 0..) |e, i| {
            x[i] = @as(f64, @floatFromInt(e.champion.?.genotype.complexity()));
        }
        return x;
    }

    /// Returns number of species for each epoch.
    pub fn diversity(self: *Trial, allocator: std.mem.Allocator) ![]f64 {
        const x = try allocator.alloc(f64, self.generations.items.len);
        for (self.generations.items, 0..) |e, i| {
            x[i] = @as(f64, @floatFromInt(e.diversity));
        }
        return x;
    }

    /// Average the average fitness, age, and complexity of the best organisms per species for each epoch in this trial.
    pub fn average(self: *Trial, allocator: std.mem.Allocator) !*TrialAvg {
        var self_avg = try TrialAvg.init(allocator, self.generations.items.len);
        for (self.generations.items, 0..) |e, i| {
            const gen_avg = e.average();
            self_avg.fitness[i] = gen_avg.fitness;
            self_avg.age[i] = gen_avg.age;
            self_avg.complexity[i] = gen_avg.complexity;
        }
        return self_avg;
    }

    /// Finds the number of nodes, genes of the winner genome as well as number of winner
    /// organism evaluations and species diversity in the population with successful solver.
    pub fn winnerStats(self: *Trial) WinnerStats {
        var stats: WinnerStats = .{};
        if (self.winner_generation) |wg| {
            stats.nodes = @as(i64, @intCast(wg.winner_nodes));
            stats.genes = @as(i64, @intCast(wg.winner_genes));
            stats.evals = @as(i64, @intCast(wg.winner_evals));
            stats.diversity = @as(i64, @intCast(wg.diversity));
        } else if (self.generations.items.len > 0) {
            for (self.generations.items) |e| {
                if (e.solved) {
                    stats.nodes = @as(i64, @intCast(e.winner_nodes));
                    stats.genes = @as(i64, @intCast(e.winner_genes));
                    stats.evals = @as(i64, @intCast(e.winner_evals));
                    stats.diversity = @as(i64, @intCast(e.diversity));
                    // store winner
                    self.winner_generation = e;
                    break;
                }
            }
        }
        return stats;
    }
};

/// Holds statistics about the winner genome of a trial.
pub const WinnerStats = struct {
    nodes: i64 = -1,
    genes: i64 = -1,
    evals: i64 = -1,
    diversity: i64 = -1,
};

/// Holds the average fitness, age, and complexity of the best organisms per species for each epoch in a given.
pub const TrialAvg = struct {
    fitness: []f64,
    complexity: []f64,
    age: []f64,

    pub fn init(allocator: std.mem.Allocator, count: usize) !*TrialAvg {
        const self = try allocator.create(TrialAvg);
        self.* = .{
            .fitness = try allocator.alloc(f64, count),
            .complexity = try allocator.alloc(f64, count),
            .age = try allocator.alloc(f64, count),
        };
        return self;
    }

    pub fn deinit(self: *TrialAvg, allocator: std.mem.Allocator) void {
        allocator.free(self.fitness);
        allocator.free(self.complexity);
        allocator.free(self.age);
        allocator.destroy(self);
    }
};

const test_utils = @import("test_utils.zig");
const Species = @import("../genetics/species.zig").Species;
const floats_mean = @import("floats.zig").mean;

test "Trial avg epoch duration" {
    const allocator = std.testing.allocator;
    const trial = try test_utils.buildTestTrialWithGenerationsDuration(allocator, &.{ 3, 10, 2 });
    defer test_utils.deinitTestTrial(allocator, trial);
    try std.testing.expectEqual(@as(i64, 5), trial.avgEpochDuration());
}

test "Trial avg epoch duration with empty epochs" {
    const allocator = std.testing.allocator;
    const trial = try Trial.init(allocator, 1);
    defer trial.deinit(allocator);
    try std.testing.expectEqual(@as(i64, -1), trial.avgEpochDuration());
}

test "Trial recent epoch eval time" {
    const allocator = std.testing.allocator;
    const trial = try test_utils.buildTestTrial(allocator, 1, 3);
    defer test_utils.deinitTestTrial(allocator, trial);
    // the test generations are executed at their id in seconds
    try std.testing.expectEqual(@as(i96, 3 * std.time.ns_per_s), trial.recentEpochEvalTime().toNanoseconds());
}

test "Trial recent epoch eval time with empty epochs" {
    const allocator = std.testing.allocator;
    const trial = try Trial.init(allocator, 1);
    defer trial.deinit(allocator);
    try std.testing.expectEqual(std.Io.Timestamp.zero, trial.recentEpochEvalTime());
}

test "Trial best organism" {
    const allocator = std.testing.allocator;
    const trial = try test_utils.buildTestTrial(allocator, 1, 3);
    defer test_utils.deinitTestTrial(allocator, trial);
    const org = try trial.bestOrganism(allocator, true);
    try std.testing.expect(org != null);
    try std.testing.expectEqual(test_utils.fitnessScore(3), org.?.fitness);
}

test "Trial best organism with empty epochs" {
    const allocator = std.testing.allocator;
    const trial = try Trial.init(allocator, 1);
    defer trial.deinit(allocator);
    try std.testing.expect((try trial.bestOrganism(allocator, true)) == null);
}

test "Trial solved" {
    const allocator = std.testing.allocator;
    const trial = try test_utils.buildTestTrial(allocator, 1, 5);
    defer test_utils.deinitTestTrial(allocator, trial);
    try std.testing.expect(trial.solved());
}

test "Trial solved with empty epochs" {
    const allocator = std.testing.allocator;
    const trial = try Trial.init(allocator, 1);
    defer trial.deinit(allocator);
    try std.testing.expect(!trial.solved());
}

test "Trial champions fitness" {
    const allocator = std.testing.allocator;
    const num_gen: usize = 4;
    const trial = try test_utils.buildTestTrial(allocator, 1, num_gen);
    defer test_utils.deinitTestTrial(allocator, trial);
    const fitness = try trial.championsFitness(allocator);
    defer allocator.free(fitness);
    try std.testing.expectEqual(num_gen, fitness.len);
    for (fitness, 0..) |f, i| try std.testing.expectEqual(test_utils.fitnessScore(i + 1), f);
}

test "Trial champions fitness with empty epochs" {
    const allocator = std.testing.allocator;
    const trial = try Trial.init(allocator, 1);
    defer trial.deinit(allocator);
    const fitness = try trial.championsFitness(allocator);
    defer allocator.free(fitness);
    try std.testing.expectEqual(@as(usize, 0), fitness.len);
}

test "Trial champion species ages" {
    const allocator = std.testing.allocator;
    const num_gen: usize = 4;
    const trial = try test_utils.buildTestTrial(allocator, 1, num_gen);
    defer test_utils.deinitTestTrial(allocator, trial);
    // assign species to the best organisms
    const expected = [_]f64{ 10, 15, 1, 5 };
    var species: [num_gen]*Species = undefined;
    for (trial.generations.items, 0..) |g, i| {
        species[i] = try Species.init(allocator, @intCast(i));
        species[i].age = @intFromFloat(expected[i]);
        g.champion.?.species = species[i];
    }
    defer for (species) |sp| sp.deinit(allocator);

    const age = try trial.championSpeciesAges(allocator);
    defer allocator.free(age);
    try std.testing.expectEqual(num_gen, age.len);
    try std.testing.expectEqualSlices(f64, &expected, age);
}

test "Trial champion species ages with empty epochs" {
    const allocator = std.testing.allocator;
    const trial = try Trial.init(allocator, 1);
    defer trial.deinit(allocator);
    const age = try trial.championSpeciesAges(allocator);
    defer allocator.free(age);
    try std.testing.expectEqual(@as(usize, 0), age.len);
}

test "Trial champions complexities" {
    const allocator = std.testing.allocator;
    const num_gen: usize = 4;
    const trial = try test_utils.buildTestTrialWithBestOrganismGenesis(allocator, 1, num_gen);
    defer test_utils.deinitTestTrial(allocator, trial);
    const compl = try trial.championsComplexities(allocator);
    defer allocator.free(compl);
    try std.testing.expectEqual(num_gen, compl.len);
    for (compl) |c| try std.testing.expectEqual(@as(f64, 7), c);
}

test "Trial champions complexities with empty epochs" {
    const allocator = std.testing.allocator;
    const trial = try Trial.init(allocator, 1);
    defer trial.deinit(allocator);
    const compl = try trial.championsComplexities(allocator);
    defer allocator.free(compl);
    try std.testing.expectEqual(@as(usize, 0), compl.len);
}

test "Trial diversity" {
    const allocator = std.testing.allocator;
    const num_gen: usize = 4;
    const trial = try test_utils.buildTestTrial(allocator, 1, num_gen);
    defer test_utils.deinitTestTrial(allocator, trial);
    const div = try trial.diversity(allocator);
    defer allocator.free(div);
    try std.testing.expectEqual(num_gen, div.len);
    for (div) |d| try std.testing.expectEqual(@as(f64, @floatFromInt(test_utils.test_diversity)), d);
}

test "Trial diversity with empty epochs" {
    const allocator = std.testing.allocator;
    const trial = try Trial.init(allocator, 1);
    defer trial.deinit(allocator);
    const div = try trial.diversity(allocator);
    defer allocator.free(div);
    try std.testing.expectEqual(@as(usize, 0), div.len);
}

test "Trial average" {
    const allocator = std.testing.allocator;
    const num_gen: usize = 4;
    const trial = try test_utils.buildTestTrial(allocator, 1, num_gen);
    defer test_utils.deinitTestTrial(allocator, trial);
    const avg = try trial.average(allocator);
    defer avg.deinit(allocator);
    try std.testing.expectEqual(num_gen, avg.fitness.len);
    try std.testing.expectEqual(num_gen, avg.age.len);
    try std.testing.expectEqual(num_gen, avg.complexity.len);

    var test_age = test_utils.test_age;
    var test_complexity = test_utils.test_complexity;
    for (0..num_gen) |i| {
        try std.testing.expectEqual(floats_mean(f64, &test_age), avg.age[i]);
        try std.testing.expectEqual(floats_mean(f64, &test_complexity), avg.complexity[i]);
        var fit_slice: [test_utils.test_fitness.len + 1]f64 = undefined;
        @memcpy(fit_slice[0..test_utils.test_fitness.len], &test_utils.test_fitness);
        fit_slice[test_utils.test_fitness.len] = test_utils.fitnessScore(i + 1);
        try std.testing.expectEqual(floats_mean(f64, &fit_slice), avg.fitness[i]);
    }
}

test "Trial average with empty epochs" {
    const allocator = std.testing.allocator;
    const trial = try Trial.init(allocator, 1);
    defer trial.deinit(allocator);
    const avg = try trial.average(allocator);
    defer avg.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 0), avg.fitness.len);
    try std.testing.expectEqual(@as(usize, 0), avg.age.len);
    try std.testing.expectEqual(@as(usize, 0), avg.complexity.len);
}

test "Trial winner statistics" {
    const allocator = std.testing.allocator;
    const trial = try test_utils.buildTestTrial(allocator, 1, 4);
    defer test_utils.deinitTestTrial(allocator, trial);
    const stats = trial.winnerStats();
    try std.testing.expectEqual(@as(i64, test_utils.test_winner_nodes), stats.nodes);
    try std.testing.expectEqual(@as(i64, test_utils.test_winner_genes), stats.genes);
    try std.testing.expectEqual(@as(i64, test_utils.test_winner_evals), stats.evals);
    try std.testing.expectEqual(@as(i64, test_utils.test_diversity), stats.diversity);
    try std.testing.expect(trial.winner_generation != null);
}

test "Trial winner statistics with empty epochs" {
    const allocator = std.testing.allocator;
    const trial = try Trial.init(allocator, 1);
    defer trial.deinit(allocator);
    const stats = trial.winnerStats();
    try std.testing.expectEqual(@as(i64, -1), stats.nodes);
    try std.testing.expectEqual(@as(i64, -1), stats.genes);
    try std.testing.expectEqual(@as(i64, -1), stats.evals);
    try std.testing.expectEqual(@as(i64, -1), stats.diversity);
    try std.testing.expect(trial.winner_generation == null);
}
