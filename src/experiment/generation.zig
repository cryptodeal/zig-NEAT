const std = @import("std");

const fitnessComparison = @import("../genetics/organism.zig").fitnessComparison;
const Population = @import("../genetics/population.zig").Population;
const Organism = @import("../genetics/organism.zig").Organism;
const Species = @import("../genetics/species.zig").Species;
const mean = @import("floats.zig").mean;
const Options = @import("../opts.zig").Options;
const NodeActivationType = @import("../math/activations.zig").NodeActivationType;
const data_io = @import("data_io.zig");

/// How a Generation's champion is encoded (see `Generation.binary.write`).
const ChampionTag = enum(u8) {
    none,
    without_species,
    with_species,
};

/// Generation represents execution results of one generation.
pub const Generation = struct {
    /// The generation Id for this epoch.
    id: usize,
    /// The time when epoch was evaluated.
    executed: std.Io.Timestamp = .zero,
    /// The elapsed time between generation execution start and finish.
    duration: u64 = 0,
    /// The best organism of the best species (probably successful solver if Solved flag set).
    /// The evaluator sets it to an Organism of the Population; `Experiment.execute` then replaces it with a copy
    /// owned by this Generation (see `ownChampion`), so it stays valid after the Population is freed.
    champion: ?*Organism = null,
    /// Whether this Generation owns (and frees on `deinit`) the champion and its Species snapshot.
    owns_champion: bool = false,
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

    /// Allocates a new Generation with the given id, in the Trial with id `trial_id`. The caller owns it.
    pub fn init(allocator: std.mem.Allocator, id: usize, trial_id: usize) !*Generation {
        const self: *Generation = try allocator.create(Generation);
        self.* = .{
            .id = id,
            .trial_id = trial_id,
        };
        return self;
    }

    /// Frees the Generation's statistics, its champion if it owns it, and the Generation itself.
    pub fn deinit(self: *Generation, allocator: std.mem.Allocator) void {
        self.freeOwnedChampion(allocator);
        allocator.free(self.fitness);
        allocator.free(self.age);
        allocator.free(self.complexity);
        allocator.destroy(self);
    }

    /// Frees a Generation whose statistics were never filled: its champion if it owns it, and the Generation itself.
    pub fn deinitEarly(self: *Generation, allocator: std.mem.Allocator) void {
        self.freeOwnedChampion(allocator);
        allocator.destroy(self);
    }

    fn freeOwnedChampion(self: *Generation, allocator: std.mem.Allocator) void {
        if (!self.owns_champion) return;
        if (self.champion) |champion| {
            champion.species.deinit(allocator); // the snapshot holds no organisms
            champion.deinit(allocator);
        }
        self.champion = null;
        self.owns_champion = false;
    }

    /// Replaces the champion, an Organism of the Population, with a copy owned by this Generation.
    /// The Population (and with it the original champion) is freed when the trial ends, or changed by the next
    /// epoch, while the Generation lives as long as its Trial; `Trial.bestOrganism` and
    /// `Experiment.printStatistics` read the champion afterwards. The copy gets a duplicate of the genotype
    /// (the phenotype is rebuilt from it on demand) and a snapshot of the champion's Species without its
    /// organisms. Does nothing if there is no champion or it is already owned.
    pub fn ownChampion(self: *Generation, allocator: std.mem.Allocator) !void {
        if (self.owns_champion) return;
        const original = self.champion orelse return;

        const species = try Species.init(allocator, original.species.id);
        errdefer species.deinit(allocator);
        species.age = original.species.age;
        species.max_fitness_ever = original.species.max_fitness_ever;
        species.expected_offspring = original.species.expected_offspring;
        species.is_novel = original.species.is_novel;
        species.age_of_last_improvement = original.species.age_of_last_improvement;

        const genotype = try original.genotype.duplicate(allocator, original.genotype.id);
        errdefer genotype.deinit(allocator);

        const champion = try allocator.create(Organism);
        champion.* = original.*;
        champion.genotype = genotype;
        champion.phenotype = null;
        champion.species = species;
        // implementation specific data (e.g. a novelty item) belongs to the Population
        champion.data = null;

        self.champion = champion;
        self.owns_champion = true;
    }

    /// The zig-NEAT binary experiment data format (the `.dat` file).
    pub const binary = struct {
        /// Encodes this Generation to `writer` in zig-NEAT's binary experiment data format. The champion, if any, is
        /// written with its Species' statistics when this Generation owns it, and its genome in the plain text format
        /// (see `Organism.binary.write`).
        // goNEAT's `Generation.Encode` uses Go's gob encoding instead, so the files of one can't be read by the other.
        pub fn write(self: *const Generation, writer: *std.Io.Writer) std.Io.Writer.Error!void {
            try data_io.writeU64(writer, self.id);
            try writer.writeInt(i96, self.executed.toNanoseconds(), .little);
            try data_io.writeU64(writer, self.duration);
            try data_io.writeBool(writer, self.solved);
            try data_io.writeF64Slice(writer, self.fitness);
            try data_io.writeF64Slice(writer, self.age);
            try data_io.writeF64Slice(writer, self.complexity);
            try data_io.writeU64(writer, self.diversity);
            try data_io.writeU64(writer, self.winner_evals);
            try data_io.writeU64(writer, self.winner_nodes);
            try data_io.writeU64(writer, self.winner_genes);
            try data_io.writeU64(writer, self.trial_id);

            const champion = self.champion orelse return writer.writeByte(@backingInt(ChampionTag.none));
            // a champion not owned by this Generation may have no Species (e.g. in tests), so it is only written for an
            // owned one, whose Species snapshot always exists
            if (self.owns_champion) {
                try writer.writeByte(@backingInt(ChampionTag.with_species));
                const sp = champion.species;
                try data_io.writeI64(writer, sp.id);
                try data_io.writeI64(writer, sp.age);
                try data_io.writeF64(writer, sp.max_fitness_ever);
                try data_io.writeI64(writer, sp.expected_offspring);
                try data_io.writeBool(writer, sp.is_novel);
                try data_io.writeI64(writer, sp.age_of_last_improvement);
            } else {
                try writer.writeByte(@backingInt(ChampionTag.without_species));
            }
            try data_io.writeBool(writer, champion.is_winner);
            try data_io.writeF64(writer, champion.expected_offspring);
            try data_io.writeF64(writer, champion.error_value);
            try Organism.binary.write(champion, writer);
        }

        /// Decodes a Generation written by `write` from `reader`. The decoded champion is owned by the Generation, with
        /// a Species snapshot (default statistics if none was written).
        pub fn read(allocator: std.mem.Allocator, reader: *std.Io.Reader) !*Generation {
            const id = try data_io.readUsize(reader);
            const executed = std.Io.Timestamp.fromNanoseconds(try data_io.readInt(i96, reader));
            const duration = try data_io.readU64(reader);
            const solved = try data_io.readBool(reader);

            var self = try Generation.init(allocator, id, 0);
            errdefer self.deinit(allocator);
            self.executed = executed;
            self.duration = duration;
            self.solved = solved;
            self.fitness = try data_io.readF64Slice(allocator, reader);
            self.age = try data_io.readF64Slice(allocator, reader);
            self.complexity = try data_io.readF64Slice(allocator, reader);
            self.diversity = try data_io.readUsize(reader);
            self.winner_evals = try data_io.readUsize(reader);
            self.winner_nodes = try data_io.readUsize(reader);
            self.winner_genes = try data_io.readUsize(reader);
            self.trial_id = try data_io.readUsize(reader);

            const tag = std.enums.fromInt(ChampionTag, try data_io.readInt(u8, reader)) orelse return error.MalformedExperimentData;
            if (tag == .none) return self;

            const species = try Species.init(allocator, 0);
            errdefer species.deinit(allocator);
            species.max_fitness_ever = 0;
            species.expected_offspring = 0;
            species.age_of_last_improvement = 0;
            if (tag == .with_species) {
                species.id = try data_io.readI64(reader);
                species.age = try data_io.readI64(reader);
                species.max_fitness_ever = try data_io.readF64(reader);
                species.expected_offspring = try data_io.readI64(reader);
                species.is_novel = try data_io.readBool(reader);
                species.age_of_last_improvement = try data_io.readI64(reader);
            }
            const is_winner = try data_io.readBool(reader);
            const expected_offspring = try data_io.readF64(reader);
            const error_value = try data_io.readF64(reader);
            const champion = try Organism.binary.read(allocator, reader);
            champion.is_winner = is_winner;
            champion.expected_offspring = expected_offspring;
            champion.error_value = error_value;
            champion.species = species;
            self.champion = champion;
            self.owns_champion = true;
            return self;
        }
    };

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

    /// Returns the complexity of the champion Organism, or `std.math.maxInt(usize)` if there is no champion.
    pub fn championComplexity(self: *const Generation) usize {
        if (self.champion) |champion| return champion.genotype.complexity();
        return std.math.maxInt(usize);
    }

    /// Average the average fitness, age, and complexity among the best organisms
    /// of each species in the population at the end of this epoch.
    pub fn average(self: *const Generation) GenerationAvg {
        return .{
            .fitness = mean(f64, self.fitness),
            .age = mean(f64, self.age),
            .complexity = mean(f64, self.complexity),
        };
    }
};

/// Data structure that holds the average statistics of one `Generation`.
pub const GenerationAvg = struct {
    /// The average fitness of the Generation's Organisms.
    fitness: f64,
    /// The average age of the Generation's Species.
    age: f64,
    /// The average complexity of the Generation's Organisms.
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
    try std.testing.expectEqual(3, avg.fitness);
    try std.testing.expectEqual(30, avg.age);
    try std.testing.expectEqual(3, avg.complexity);
}

fn buildTestPopulation(allocator: std.mem.Allocator, rand: std.Random, opts: *const Options) !struct { pop: *Population, max_fitness: f64 } {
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
    for (gen.age) |a| try std.testing.expectEqual(1, a);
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

test "Generation owns a copy of its champion that outlives the Population" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(42);
    var activators = [_]NodeActivationType{.gaussian_bipolar};
    var activators_prob = [_]f64{1.0};
    var opts = testPopulationOptions(&activators, &activators_prob);
    const res = try buildTestPopulation(allocator, prng.random(), &opts);
    var pop_freed = false;
    defer if (!pop_freed) res.pop.deinit(allocator);

    var gen = try Generation.init(allocator, 1, 1);
    defer gen.deinit(allocator);
    try gen.fillPopulationStatistics(allocator, res.pop);
    const original = gen.champion.?;
    original.species.age = 7;
    const complexity = original.genotype.complexity();
    const genome_id = original.genotype.id;

    try gen.ownChampion(allocator);
    try std.testing.expect(gen.owns_champion);
    try std.testing.expect(gen.champion.? != original);
    try std.testing.expect(gen.champion.?.genotype != original.genotype);
    try std.testing.expect(gen.champion.?.species != original.species);
    // a second call keeps the owned copy
    const copy = gen.champion.?;
    try gen.ownChampion(allocator);
    try std.testing.expectEqual(copy, gen.champion.?);

    // free the Population: the copy must stay readable (and is freed by `Generation.deinit`)
    res.pop.deinit(allocator);
    pop_freed = true;
    try std.testing.expectEqual(res.max_fitness, gen.champion.?.fitness);
    try std.testing.expectEqual(complexity, gen.champion.?.genotype.complexity());
    try std.testing.expectEqual(complexity, gen.championComplexity());
    try std.testing.expectEqual(genome_id, gen.champion.?.genotype.id);
    try std.testing.expectEqual(7, gen.champion.?.species.age);
    // the phenotype is rebuilt from the copied genotype
    const net = try gen.champion.?.getPhenotype(allocator);
    try std.testing.expect(net.nodeCount() > 0);
}

test "Generation.binary.write then binary.read" {
    const allocator = std.testing.allocator;
    const test_utils = @import("test_utils.zig");
    var gen = try test_utils.buildTestGeneration(allocator, 10, 23.0);
    defer {
        gen.champion.?.deinit(allocator);
        gen.champion = null;
        gen.deinit(allocator);
    }
    gen.trial_id = 10101;
    gen.champion.?.expected_offspring = 2.5;
    gen.champion.?.error_value = 0.125;

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try Generation.binary.write(gen, &out.writer);

    var reader: std.Io.Reader = .fixed(out.written());
    var decoded = try Generation.binary.read(allocator, &reader);
    defer decoded.deinit(allocator);
    try test_utils.expectGenerationsEqual(gen, decoded);
    // the decoded champion is owned, with a default Species snapshot
    try std.testing.expect(decoded.owns_champion);
    try std.testing.expectEqual(0, decoded.champion.?.species.id);
    try std.testing.expectEqual(0, reader.bufferedLen());
}

test "Generation.binary.write then binary.read with an owned champion and no champion" {
    const allocator = std.testing.allocator;
    const test_utils = @import("test_utils.zig");
    var gen = try test_utils.buildTestGeneration(allocator, 3, 7.5);
    defer gen.deinit(allocator);
    // own a copy of the champion, with a snapshot of its Species
    const original = gen.champion.?;
    var sp = try Species.init(allocator, 42);
    sp.age = 7;
    sp.max_fitness_ever = 9.5;
    sp.expected_offspring = 3;
    sp.is_novel = true;
    sp.age_of_last_improvement = 4;
    original.species = sp;
    try gen.ownChampion(allocator);
    original.deinit(allocator);
    sp.deinit(allocator);

    var empty = try Generation.init(allocator, 4, 1);
    defer empty.deinit(allocator);

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try Generation.binary.write(gen, &out.writer);
    try Generation.binary.write(empty, &out.writer);

    var reader: std.Io.Reader = .fixed(out.written());
    var decoded = try Generation.binary.read(allocator, &reader);
    defer decoded.deinit(allocator);
    try test_utils.expectGenerationsEqual(gen, decoded);
    const decoded_sp = decoded.champion.?.species;
    try std.testing.expectEqual(42, decoded_sp.id);
    try std.testing.expectEqual(7, decoded_sp.age);
    try std.testing.expectEqual(9.5, decoded_sp.max_fitness_ever);
    try std.testing.expectEqual(3, decoded_sp.expected_offspring);
    try std.testing.expect(decoded_sp.is_novel);
    try std.testing.expectEqual(4, decoded_sp.age_of_last_improvement);

    var decoded_empty = try Generation.binary.read(allocator, &reader);
    defer decoded_empty.deinit(allocator);
    try test_utils.expectGenerationsEqual(empty, decoded_empty);
    try std.testing.expect(!decoded_empty.owns_champion);
}

test "Generation.binary.read error" {
    const allocator = std.testing.allocator;
    const test_utils = @import("test_utils.zig");
    var gen = try test_utils.buildTestGeneration(allocator, 10, 23.0);
    defer {
        gen.champion.?.deinit(allocator);
        gen.champion = null;
        gen.deinit(allocator);
    }
    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try Generation.binary.write(gen, &out.writer);

    // the data ends early (everything read so far is freed)
    const data = out.written();
    for ([_]usize{ 0, 8, 30, 60, 200, data.len - 20 }) |len| {
        var reader: std.Io.Reader = .fixed(data[0..len]);
        try std.testing.expect(std.meta.isError(Generation.binary.read(allocator, &reader)));
    }

    var failing: std.Io.Reader = .failing;
    try std.testing.expectError(error.ReadFailed, Generation.binary.read(allocator, &failing));
    var failing_writer: std.Io.Writer = .failing;
    try std.testing.expectError(error.WriteFailed, Generation.binary.write(gen, &failing_writer));
}
