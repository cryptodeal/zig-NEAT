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
    error_value: f64 = 0,
    /// Win marker (if needed for particular task).
    is_winner: bool = false,

    /// The organism's phenotype (Network).
    phenotype: ?*Network = null,
    /// The organism's genotype (Genome).
    genotype: *Genome,
    /// The organism's Species.
    species: *Species = undefined,

    /// The number of offspring this organism may have.
    expected_offspring: f64 = 0,
    /// Indicates which generation this organism is from.
    generation: usize,

    /// Utility data transfer object to be used by different GA implementations to hold
    /// any additional data; implemented as any to allow implementation specific objects.
    data: ?*anyopaque = null,

    /// Fitness measure that won't change during fitness adjustments of Population's epoch evaluation.
    og_fitness: f64 = 0,

    /// Whether the Organism is to be removed with the inferior Organisms of its Species.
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

    /// Allocates a new Organism with the given fitness, generation and Genome, taking ownership of the Genome. Its
    /// phenotype is built on first use (see `getPhenotype`). The caller owns it.
    pub fn init(allocator: std.mem.Allocator, fit: f64, g: *Genome, generation: usize) !*Organism {
        const res = try allocator.create(Organism);
        res.* = .{
            .fitness = fit,
            .genotype = g,
            // the phenotype is built lazily (see `getPhenotype`)
            .phenotype = g.phenotype,
            .generation = generation,
        };
        return res;
    }

    /// Frees the Organism's Genome (and its phenotype) and the Organism itself.
    pub fn deinit(self: *const Organism, allocator: std.mem.Allocator) void {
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
    pub fn checkChampionChildDamaged(self: *const Organism) bool {
        return self.is_population_champion_child and self.highest_fitness > self.fitness;
    }

    /// The encoding stored in zig-NEAT's binary experiment data (`.dat`) files.
    pub const binary = struct {
        /// Encodes this Organism to `writer` so it can be sent elsewhere and read with `read`. The format is plain
        /// text: one line with the fitness, generation, highest fitness, population champion child flag and genome id,
        /// separated by spaces, followed by the genome in the plain text format (see `Genome.neat.write`).
        pub fn write(self: *const Organism, writer: *std.Io.Writer) std.Io.Writer.Error!void {
            try writer.print("{d} {d} {d} {s} {d}\n", .{
                self.fitness,
                self.generation,
                self.highest_fitness,
                if (self.is_population_champion_child) "true" else "false",
                self.genotype.id,
            });
            try Genome.neat.write(self.genotype, writer);
        }

        /// Decodes an Organism written by `write` from `reader`. Reading stops after the genome's `genomeend` line.
        /// Fields not in the format keep their defaults, and the phenotype is built lazily, as for any new Organism.
        ///
        /// The genome id on the first line must match the genome that follows, else `error.MalformedOrganism` is
        /// returned.
        // goNEAT ignores the genome id on the first line; it is checked here.
        pub fn read(allocator: std.mem.Allocator, reader: *std.Io.Reader) !*Organism {
            const line = try reader.takeDelimiter('\n') orelse return error.MalformedOrganism;
            var values = std.mem.tokenizeScalar(u8, std.mem.trimEnd(u8, line, "\r"), ' ');
            const fitness = try std.fmt.parseFloat(f64, values.next() orelse return error.MalformedOrganism);
            const generation = try std.fmt.parseInt(usize, values.next() orelse return error.MalformedOrganism, 10);
            const highest_fitness = try std.fmt.parseFloat(f64, values.next() orelse return error.MalformedOrganism);
            const champion_child_str = values.next() orelse return error.MalformedOrganism;
            const is_population_champion_child = if (std.mem.eql(u8, champion_child_str, "true"))
                true
            else if (std.mem.eql(u8, champion_child_str, "false"))
                false
            else
                return error.MalformedOrganism;
            const genome_id = try std.fmt.parseInt(i64, values.next() orelse return error.MalformedOrganism, 10);
            if (values.next()) |_| return error.MalformedOrganism;

            // the line above points into the reader's buffer, so it is parsed before the genome is read
            const genome = try Genome.neat.read(allocator, reader);
            errdefer genome.deinit(allocator);
            if (genome.id != genome_id) return error.MalformedOrganism;

            var self = try Organism.init(allocator, fitness, genome, generation);
            self.highest_fitness = highest_fitness;
            self.is_population_champion_child = is_population_champion_child;
            return self;
        }
    };

    /// Writes the Organism's generation, fitness and original fitness, and whether it is a champion or to be
    /// eliminated.
    pub fn format(self: Organism, writer: *std.Io.Writer) std.Io.Writer.Error!void {
        try writer.print("[Organism generation: {d}, fitness: {d:.3}, original fitness: {d:.3}", .{ self.generation, self.fitness, self.og_fitness });
        if (self.is_champion) try writer.writeAll(" - CHAMPION - ");
        if (self.to_eliminate) try writer.writeAll(" - TO BE ELIMINATED - ");
        try writer.writeByte(']');
    }
};

/// Compares the fitness of two organisms; used to sort Slice of Organisms by fitness. If fitness is equal, ties are
/// broken on highest_fitness, which promotes children of the population champion.
pub fn fitnessComparison(_: void, a: *const Organism, b: *const Organism) bool {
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

    // the phenotype is built lazily
    try std.testing.expectEqual(null, org.phenotype);
    const net = try org.getPhenotype(allocator);
    try std.testing.expectEqual(net, org.phenotype);
    try std.testing.expectEqual(net, org.genotype.phenotype);
    // calling again returns the same network
    try std.testing.expectEqual(net, try org.getPhenotype(allocator));

    // regenerating a phenotype that already exists must not double free it
    try org.updatePhenotype(allocator);
    try std.testing.expect(org.phenotype != null);
    try org.updatePhenotype(allocator);
    try std.testing.expectEqual(org.phenotype, org.genotype.phenotype);
}

test "Organism phenotype" {
    const allocator = std.testing.allocator;
    const gnome = try neat_genome.buildTestGenome(allocator, 1);
    var org = try Organism.init(allocator, 0.5, gnome, 1);
    defer org.deinit(allocator);

    const phenotype = try org.getPhenotype(allocator);
    try std.testing.expectEqual(4, phenotype.nodeCount());
    try std.testing.expectEqual(3, phenotype.linkCount());

    // check that phenotype not created twice
    const other = try org.getPhenotype(allocator);
    try std.testing.expectEqual(phenotype, other);
}

test "Organism.binary.write then binary.read" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(std.testing.random_seed);
    const gnome = try neat_genome.buildTestGenome(allocator, 1);
    var org = try Organism.init(allocator, prng.random().float(f64), gnome, 1);
    defer org.deinit(allocator);
    org.highest_fitness = 100.25;
    org.is_population_champion_child = true;

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try Organism.binary.write(org, &out.writer);

    // read it back and check that it is the same
    var reader: std.Io.Reader = .fixed(out.written());
    var read_org = try Organism.binary.read(allocator, &reader);
    defer read_org.deinit(allocator);
    try std.testing.expectEqual(org.fitness, read_org.fitness);
    try std.testing.expectEqual(org.generation, read_org.generation);
    try std.testing.expectEqual(org.highest_fitness, read_org.highest_fitness);
    try std.testing.expect(read_org.is_population_champion_child);
    try std.testing.expectEqual(gnome.id, read_org.genotype.id);
    try std.testing.expect(try gnome.isEql(read_org.genotype));
    try std.testing.expectEqual(null, read_org.phenotype);

    // and encodes the same again
    var out_again: std.Io.Writer.Allocating = .init(allocator);
    defer out_again.deinit();
    try Organism.binary.write(read_org, &out_again.writer);
    try std.testing.expectEqualStrings(out.written(), out_again.written());
}

test "Organism.binary.write header" {
    const allocator = std.testing.allocator;
    const gnome = try neat_genome.buildTestGenome(allocator, 7);
    var org = try Organism.init(allocator, 0.5, gnome, 3);
    defer org.deinit(allocator);

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try Organism.binary.write(org, &out.writer);
    try std.testing.expect(std.mem.startsWith(u8, out.written(), "0.5 3 0 false 7\ngenomestart 7\n"));

    var failing: std.Io.Writer = .failing;
    try std.testing.expectError(error.WriteFailed, Organism.binary.write(org, &failing));
}

test "Organism.binary.read error" {
    const allocator = std.testing.allocator;
    var failing: std.Io.Reader = .failing;
    try std.testing.expectError(error.ReadFailed, Organism.binary.read(allocator, &failing));

    const bad_headers = [_][]const u8{
        "",
        "0.5 1 0 false\n",
        "0.5 1 0 maybe 1\n",
        "0.5 1 0 false 1 extra\n",
    };
    for (bad_headers) |header| {
        var reader: std.Io.Reader = .fixed(header);
        try std.testing.expectError(error.MalformedOrganism, Organism.binary.read(allocator, &reader));
    }
    var not_a_number: std.Io.Reader = .fixed("fit 1 0 false 1\n");
    try std.testing.expectError(error.InvalidCharacter, Organism.binary.read(allocator, &not_a_number));

    // the genome id doesn't match the header (the read genome is freed)
    const gnome = try neat_genome.buildTestGenome(allocator, 2);
    defer gnome.deinit(allocator);
    var genome_out: std.Io.Writer.Allocating = .init(allocator);
    defer genome_out.deinit();
    try genome_out.writer.writeAll("0.5 1 0 false 1\n");
    try Genome.neat.write(gnome, &genome_out.writer);
    var mismatch: std.Io.Reader = .fixed(genome_out.written());
    try std.testing.expectError(error.MalformedOrganism, Organism.binary.read(allocator, &mismatch));
}
