const std = @import("std");
const Network = @import("../network/network.zig").Network;
const neat_genome = @import("genome.zig");
const Species = @import("species.zig").Species;

const Genome = neat_genome.Genome;

/// Organism is Genotypes (Genomes) and Phenotypes (Networks) with fitness information,
/// i.e. the genotype and phenotype together.
pub const Organism = struct {
    /// Measure of fitness for the organism.
    fitness: f64,
    /// The error value indicating how far organism's performance is from ideal task goal (e.g. MSE).
    error_value: f64 = undefined,
    /// Win marker (if needed for particular task).
    is_winner: bool = false,

    /// The organism's phenotype (Network).
    phenotype: ?*Network = null,
    // The organism's genotype (Genome).
    genotype: *Genome,
    // The organism's Species.
    species: *Species = undefined,

    /// The number of offspring this organism may have.
    expected_offspring: f64 = 0,
    /// Indicates which generation this organism is from.
    generation: usize,

    /// Utility data transfer object to be used by different GA implementations to hold
    /// any additional data; implemented as any to allow implementation specific objects.
    data: ?*anyopaque = null,

    /// Fitness measure that won't change during fitness adjustments of Population's epoch evaluation.
    og_fitness: f64 = undefined,

    /// Marker denoting whether organism should be eliminated while removing inferior organisms
    to_eliminate: bool = false,
    /// Marks the Species' champion.
    is_champion: bool = false,

    /// The number of reserved offspring for a Population leader.
    super_champ_offspring: usize = 0,
    /// Marks whether organism was the best in its Population.
    is_population_champion: bool = false,
    /// Marks the duplicate child of a champion (for tracking purposes).
    is_population_champion_child: bool = false,

    /// DEBUG variable - highest fitness of champ.
    highest_fitness: f64 = 0,

    // track its origin - for debugging or analysis - specifies how the organism was created.

    /// Indicates whether organism was created via mutation (for debugging/analysis).
    mutation_struct_baby: bool = false,
    /// Indicates whether organism was created via mating (for debugging/analysis).
    mate_baby: bool = false,

    /// Flag to be used as utility value.
    flag: usize = undefined,

    /// Initializes a new Organism.
    pub fn init(allocator: std.mem.Allocator, fit: f64, g: *Genome, generation: usize) !*Organism {
        const res = try allocator.create(Organism);
        res.* = .{
            .fitness = fit,
            .genotype = g,
            // the phenotype is built lazily (see `getPhenotype`), as in goNEAT
            .phenotype = g.phenotype,
            .generation = generation,
        };
        return res;
    }

    /// Frees all associated memory.
    pub fn deinit(self: *Organism, allocator: std.mem.Allocator) void {
        self.genotype.deinit(allocator);
        allocator.destroy(self);
    }

    /// Returns the phenotype (Network) of this Organism, building it from the genotype first if it doesn't exist yet.
    /// The Network is owned by the genotype (freed with it).
    pub fn getPhenotype(self: *Organism, allocator: std.mem.Allocator) !*Network {
        if (self.phenotype) |phenotype| return phenotype;
        self.phenotype = self.genotype.phenotype orelse try self.genotype.genesis(allocator, self.genotype.id);
        return self.phenotype.?;
    }

    /// Regenerates the underlying network graph based on a change in the genotype.
    pub fn updatePhenotype(self: *Organism, allocator: std.mem.Allocator) !void {
        // `genesis` frees the genotype's old phenotype (which this Organism shares) before building the new one
        self.phenotype = null;
        self.phenotype = try self.genotype.genesis(allocator, self.genotype.id);
    }

    /// Checks if this organism is a child of the champion, but has the fitness score less than of the parent.
    /// This can be used to check if champion's offsprings degraded.
    pub fn checkChampionChildDamaged(self: *Organism) bool {
        if (self.is_population_champion_child and self.highest_fitness > self.fitness) {
            return true;
        }
        return false;
    }

    /// Formats Organism for printing to writer.
    pub fn format(self: Organism, writer: *std.Io.Writer) std.Io.Writer.Error!void {
        try writer.print("[Organism generation: {d}, fitness: {d:.3}, original fitness: {d:.3}", .{ self.generation, self.fitness, self.og_fitness });
        if (self.is_champion) {
            try writer.writeAll(" - CHAMPION - ");
        }
        if (self.to_eliminate) {
            try writer.writeAll(" - TO BE ELIMINATED - ");
        }
        try writer.writeByte(']');
    }
};

/// Compares the fitness of two organisms; used to sort Slice of Organisms by fitness.
/// If fitness is equal, ties are broken on highest_fitness, which promotes children
/// of the population champion (as in goNEAT's `Organisms.Less`).
pub fn fitnessComparison(_: void, a: *Organism, b: *Organism) bool {
    if (a.fitness < b.fitness) {
        // try to promote most fit organisms
        return true; // lower fitness is less
    } else if (a.fitness == b.fitness) {
        // try to promote children of the population champion
        return a.highest_fitness < b.highest_fitness;
    }
    return false;
}

test "Organisms sorting" {
    var allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(std.testing.random_seed);
    const rand = prng.random();
    var gnome = try neat_genome.buildTestGenome(allocator, 1);
    defer gnome.deinit(allocator);
    const count: usize = 100;
    var i: usize = 0;
    var orgs = try allocator.alloc(*Organism, count);
    defer allocator.free(orgs);
    while (i < count) : (i += 1) {
        const new_genome = try gnome.duplicate(allocator, @as(i64, @intCast(count)));
        orgs[i] = try Organism.init(allocator, rand.float(f64), new_genome, 1);
    }
    // sort ascending
    std.mem.sort(*Organism, orgs, {}, fitnessComparison);
    var fit: f64 = 0.0;
    for (orgs) |o| {
        try std.testing.expect(o.fitness > fit);
        fit = o.fitness;
        o.deinit(allocator);
    }

    // sort descending
    i = 0;
    while (i < count) : (i += 1) {
        const new_genome = try gnome.duplicate(allocator, @as(i64, @intCast(count)));
        orgs[i] = try Organism.init(allocator, rand.float(f64), new_genome, 1);
    }
    std.mem.sort(*Organism, orgs, {}, fitnessComparison);
    std.mem.reverse(*Organism, orgs);
    fit = std.math.inf(f64);
    for (orgs) |o| {
        try std.testing.expect(o.fitness < fit);
        fit = o.fitness;
        o.deinit(allocator);
    }
}

test "Organism champion child damaged" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(std.testing.random_seed);
    const rand = prng.random();
    const gnome = try neat_genome.buildTestGenome(allocator, 1);
    var org = try Organism.init(allocator, rand.float(f64), gnome, 1);
    defer org.deinit(allocator);

    org.is_population_champion_child = true;
    org.highest_fitness = 100;
    org.fitness = 1000;

    var res = org.checkChampionChildDamaged();
    try std.testing.expect(!res);

    org.fitness = 10;
    res = org.checkChampionChildDamaged();
    try std.testing.expect(res);
}

test "Organism update phenotype" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(std.testing.random_seed);
    const rand = prng.random();
    const gnome = try neat_genome.buildTestGenome(allocator, 1);
    var org = try Organism.init(allocator, rand.float(f64), gnome, 1);
    defer org.deinit(allocator);

    // the phenotype is built lazily (goNEAT parity)
    try std.testing.expect(org.phenotype == null);
    const net = try org.getPhenotype(allocator);
    try std.testing.expect(org.phenotype == net);
    try std.testing.expect(org.genotype.phenotype == net);
    // calling again returns the same network
    try std.testing.expect((try org.getPhenotype(allocator)) == net);

    // regenerating a phenotype that already exists must not double free it
    try org.updatePhenotype(allocator);
    try std.testing.expect(org.phenotype != null);
    try org.updatePhenotype(allocator);
    try std.testing.expect(org.phenotype == org.genotype.phenotype);
}

test "Organism phenotype" {
    const allocator = std.testing.allocator;
    const gnome = try neat_genome.buildTestGenome(allocator, 1);
    var org = try Organism.init(allocator, 0.5, gnome, 1);
    defer org.deinit(allocator);

    const phenotype = try org.getPhenotype(allocator);
    try std.testing.expectEqual(@as(usize, 4), phenotype.nodeCount());
    try std.testing.expectEqual(@as(usize, 3), phenotype.linkCount());

    // check that phenotype not created twice
    const other = try org.getPhenotype(allocator);
    try std.testing.expect(phenotype == other);
}
