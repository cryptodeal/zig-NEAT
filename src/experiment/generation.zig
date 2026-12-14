const std = @import("std");

const fitnessComparison = @import("../genetics/organism.zig").fitnessComparison;
const Population = @import("../genetics/population.zig").Population;
const Organism = @import("../genetics/organism.zig").Organism;
const mean = @import("floats.zig").mean;
const Options = @import("../opts.zig").Options;
const NodeActivationType = @import("../math/activations.zig").NodeActivationType;

/// Generation represents execution results of one generation.
pub const Generation = struct {
    /// The generation Id for this epoch.
    id: usize,
    /// The time when epoch was evaluated.
    executed: std.Io.Timestamp = .zero,
    /// The elapsed time between generation execution start and finish.
    duration: u64 = 0,
    /// The best organism of the best species (probably successful solver if Solved flag set).
    champion: ?*Organism = null,
    /// The flag to indicate whether experiment was solved in this epoch.
    solved: bool = false,

    /// The list of the best organisms' fitness values per species in population.
    fitness: []f64 = &.{},
    /// The age of the best organisms' per species in population.
    age: []f64 = &.{},
    /// The list of the best organisms' complexities per species in population.
    complexity: []f64 = &.{},

    /// The number of species in population at the end of this epoch.
    diversity: usize = 0,

    /// The number of evaluations done before winner (champion solver) found.
    winner_evals: usize = 0,
    /// The number of nodes in the genome of the winner (champion solver) or zero if not solved.
    winner_nodes: usize = 0,
    /// The numbers of genes (links) in the genome of the winner (champion solver) or zero if not solved.
    winner_genes: usize = 0,

    /// The Id of Trial this Generation was evaluated in.
    trial_id: usize,

    /// Initializes a new Generation.
    pub fn init(allocator: std.mem.Allocator, id: usize, trial_id: usize) !*Generation {
        const self: *Generation = try allocator.create(Generation);
        self.* = .{
            .id = id,
            .trial_id = trial_id,
        };
        return self;
    }

    /// Frees all associated memory.
    pub fn deinit(self: *Generation, allocator: std.mem.Allocator) void {
        allocator.free(self.fitness);
        allocator.free(self.age);
        allocator.free(self.complexity);
        allocator.destroy(self);
    }

    /// Frees all associated memory if experiment fails with error.
    pub fn deinitEarly(self: *Generation, allocator: std.mem.Allocator) void {
        allocator.destroy(self);
    }

    /// Collects statistics about given population.
    pub fn fillPopulationStatistics(self: *Generation, allocator: std.mem.Allocator, pop: *Population) !void {
        var max_fitness: f64 = @as(f64, @floatFromInt(std.math.minInt(i64)));
        self.diversity = pop.species.items.len;
        // since these set Generation struct fields, alloc using Generation allocator
        self.age = try allocator.alloc(f64, self.diversity);
        self.complexity = try allocator.alloc(f64, self.diversity);
        self.fitness = try allocator.alloc(f64, self.diversity);
        for (pop.species.items, 0..) |curr_species, i| {
            self.age[i] = @as(f64, @floatFromInt(curr_species.age));
            // sort organisms from current species by fitness to have most fit first
            std.mem.sort(*Organism, curr_species.organisms.items, {}, fitnessComparison);
            std.mem.reverse(*Organism, curr_species.organisms.items);
            self.complexity[i] = @as(f64, @floatFromInt(curr_species.organisms.items[0].genotype.complexity()));
            self.fitness[i] = curr_species.organisms.items[0].fitness;

            // finds the best organism in epoch if not solved
            if (!self.solved and curr_species.organisms.items[0].fitness > max_fitness) {
                max_fitness = curr_species.organisms.items[0].fitness;
                self.champion = curr_species.organisms.items[0];
            }
        }
    }

    /// Returns the complexity of the champion Organism, or `std.math.maxInt(usize)` if there is no champion
    /// (goNEAT `Generation.ChampionComplexity`).
    pub fn championComplexity(self: *Generation) usize {
        if (self.champion) |champion| return champion.genotype.complexity();
        return std.math.maxInt(usize);
    }

    /// Average the average fitness, age, and complexity among the best organisms
    /// of each species in the population at the end of this epoch.
    pub fn average(self: *Generation) GenerationAvg {
        return .{
            .fitness = mean(f64, self.fitness),
            .age = mean(f64, self.age),
            .complexity = mean(f64, self.complexity),
        };
    }
};

/// Data structure that holds the average statistics of one `Generation`.
pub const GenerationAvg = struct {
    fitness: f64,
    age: f64,
    complexity: f64,
};

test "Generation average" {
    const allocator = std.testing.allocator;
    var gen = try Generation.init(allocator, 1, 1);
    defer gen.deinit(allocator);
    gen.fitness = try allocator.dupe(f64, &.{ 1.0, 4.0, 4.0 });
    gen.age = try allocator.dupe(f64, &.{ 10.0, 40.0, 40.0 });
    gen.complexity = try allocator.dupe(f64, &.{ 2.0, 3.0, 4.0 });
    const avg = gen.average();
    try std.testing.expectEqual(@as(f64, 3.0), avg.fitness);
    try std.testing.expectEqual(@as(f64, 30.0), avg.age);
    try std.testing.expectEqual(@as(f64, 3.0), avg.complexity);
}

fn buildTestPopulation(allocator: std.mem.Allocator, rand: std.Random, opts: *Options) !struct { pop: *Population, max_fitness: f64 } {
    const pop = try Population.initRandom(allocator, rand, 3, 2, 5, false, 0.9, opts);
    var max_fitness: f64 = -1.0;
    for (pop.species.items) |sp| {
        for (sp.organisms.items) |org| {
            const fitness = rand.float(f64) * 100;
            org.fitness = fitness;
            if (fitness > max_fitness) max_fitness = fitness;
        }
    }
    return .{ .pop = pop, .max_fitness = max_fitness };
}

fn testPopulationOptions(activators: []NodeActivationType, activators_prob: []f64) Options {
    return .{
        .disjoint_coeff = 0.5,
        .excess_coeff = 0.5,
        .mut_diff_coeff = 0.5,
        .compat_threshold = 5.0,
        .pop_size = 100,
        .node_activators = activators,
        .node_activators_prob = activators_prob,
    };
}

// goNEAT asserts exact per-species values that depend on its random seed; this checks the same invariants.
test "Generation fill population statistics" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(42);
    var activators = [_]NodeActivationType{.gaussian_bipolar};
    var activators_prob = [_]f64{1.0};
    var opts = testPopulationOptions(&activators, &activators_prob);
    const res = try buildTestPopulation(allocator, prng.random(), &opts);
    defer res.pop.deinit(allocator);

    var gen = try Generation.init(allocator, 1, 1);
    defer gen.deinit(allocator);
    try gen.fillPopulationStatistics(allocator, res.pop);

    const expected_species = res.pop.species.items.len;
    try std.testing.expect(expected_species > 0);
    try std.testing.expectEqual(expected_species, gen.diversity);
    try std.testing.expectEqual(expected_species, gen.fitness.len);
    try std.testing.expectEqual(expected_species, gen.age.len);
    for (gen.age) |a| try std.testing.expectEqual(@as(f64, 1), a);
    try std.testing.expectEqual(expected_species, gen.complexity.len);
    for (res.pop.species.items, 0..) |sp, i| {
        try std.testing.expectEqual(@as(f64, @floatFromInt(sp.organisms.items[0].genotype.complexity())), gen.complexity[i]);
    }
    try std.testing.expect(gen.champion != null);
    try std.testing.expectEqual(res.max_fitness, gen.champion.?.fitness);
}

test "Generation champion complexity" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(42);
    var activators = [_]NodeActivationType{.gaussian_bipolar};
    var activators_prob = [_]f64{1.0};
    var opts = testPopulationOptions(&activators, &activators_prob);
    const res = try buildTestPopulation(allocator, prng.random(), &opts);
    defer res.pop.deinit(allocator);

    var gen = try Generation.init(allocator, 1, 1);
    defer gen.deinit(allocator);
    try gen.fillPopulationStatistics(allocator, res.pop);
    try std.testing.expect(gen.champion != null);
    try std.testing.expectEqual(res.max_fitness, gen.champion.?.fitness);
    try std.testing.expectEqual(gen.champion.?.genotype.complexity(), gen.championComplexity());

    // remove champion and check that proper value returned
    gen.champion = null;
    try std.testing.expectEqual(std.math.maxInt(usize), gen.championComplexity());
}
