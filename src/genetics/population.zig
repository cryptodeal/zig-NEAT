const std = @import("std");
const NodeActivationType = @import("../math/activations.zig").NodeActivationType;

const Species = @import("species.zig").Species;
const createFirstSpecies = @import("species.zig").createFirstSpecies;
const Organism = @import("organism.zig").Organism;
const Innovation = @import("innovation.zig").Innovation;
const Options = @import("../opts.zig").Options;
const Genome = @import("genome.zig").Genome;
const MutatorType = @import("root.zig").MutatorType;

/// Data structure representing a group of Organisms and the Species they belong to.
pub const Population = struct {
    /// List of all species in the Population; N.B. the species should comprise all the Genomes.
    species: std.ArrayList(*Species),
    /// List of all Organisms in the Population.
    organisms: std.ArrayList(*Organism),
    /// The highest Species number.
    last_species: i64 = 0,
    /// An integer that, when greater than 0, indicates when the first winner appeared.
    winner_gen: usize = 0,
    /// The last generation run.
    final_gen: usize = undefined,

    /// Records the greatest fitness observed in the Population;
    /// used to detect Population stagnation.
    highest_fitness: f64 = 0.0,
    /// The number of epochs since the highest fitness was recorded for this Population.
    /// If it was too long ago, delta coding will be applied to prevent the population's
    /// fitness from stagnating.
    epoch_highest_last_changed: usize = 0,

    // fitness characteristics

    /// The average fitness of the Population.
    mean_fitness: f64 = undefined,
    /// The variance of the Population's fitness.
    variance: f64 = undefined,
    /// The standard deviation of the Population's fitness.
    standard_deviation: f64 = undefined,

    /// Holds the genetic innovations of the most recent Generation.
    innovations: std.ArrayList(*Innovation),
    // The next innovation number for the Population.
    next_innov_number: std.atomic.Value(i64) = undefined,
    // The next node Id for the Population.
    next_node_id: std.atomic.Value(i64) = undefined,

    // The Mutex used to guard against concurrent modifications.
    mutex: std.Io.Mutex = .init,

    /// Initializes a new empty Population.
    pub fn rawInit(allocator: std.mem.Allocator) !*Population {
        const self = try allocator.create(Population);
        self.* = .{
            .species = .empty,
            .organisms = .empty,
            .innovations = .empty,
        };
        return self;
    }

    /// Initializes a new Population from a single Genome, which is used to spawn the
    /// Organisms which comprise the Population. The resulting Organisms are then speciated
    /// to form the initial Species of the Population.
    pub fn init(allocator: std.mem.Allocator, rand: std.Random, g: *Genome, opts: *Options) !*Population {
        if (opts.pop_size <= 0) {
            std.log.debug("wrong population size in the context: {d}\n", .{opts.pop_size});
            return error.InvalidPopulationSize;
        }
        var self = try Population.rawInit(allocator);
        try self.spawn(allocator, rand, g, opts);
        return self;
    }

    /// Initializes a new Population of random topologies by spawning Organisms created from
    /// random Genomes. The resulting Organisms are then speciated to form the initial Species
    /// of the Population.
    pub fn initRandom(allocator: std.mem.Allocator, rand: std.Random, in: usize, out: usize, max_hidden: usize, recurrent: bool, link_prob: f64, opts: *Options) !*Population {
        if (opts.pop_size <= 0) {
            std.log.debug("wrong population size in the options: {d}\n", .{opts.pop_size});
            return error.InvalidPopulationSize;
        }

        var self = try Population.rawInit(allocator);
        var count: usize = 0;
        while (count < opts.pop_size) : (count += 1) {
            const gen = try Genome.initRand(allocator, rand, @as(i64, @intCast(count)), @as(i64, @intCast(in)), @as(i64, @intCast(out)), rand.intRangeLessThan(i64, 0, @as(i64, @intCast(max_hidden))), @as(i64, @intCast(max_hidden)), recurrent, link_prob, opts);
            const org = try Organism.init(allocator, 0.0, gen, 1);
            try self.organisms.append(allocator, org);
        }
        self.next_node_id = .init(@as(i64, @intCast(in + out + max_hidden + 1)));
        self.next_innov_number = .init(@as(i64, @intCast((in + out + max_hidden) * (in + out + max_hidden) + 1)));
        try self.speciate(allocator, opts, self.organisms.items);
        return self;
    }

    /// Frees all associated memory.
    pub fn deinit(self: *Population, allocator: std.mem.Allocator) void {
        // may need to iterate through each list to free items
        for (self.species.items) |s| s.deinit(allocator);
        self.species.deinit(allocator);
        self.organisms.deinit(allocator);
        for (self.innovations.items) |i| i.deinit(allocator);
        self.innovations.deinit(allocator);
        allocator.destroy(self);
    }

    /// Runs verification on all Genomes in this Population (Debugging).
    pub fn verify(self: *Population) !bool {
        for (self.organisms.items) |o| {
            _ = try o.genotype.verify();
        }
        return true;
    }

    /// Get the next Node Id of the Population and increment.
    pub fn getNextNodeId(self: *Population) i64 {
        const res = self.next_node_id.fetchAdd(1, .monotonic);
        return res + 1;
    }

    /// Get the next Innovation number of the Population and increment.
    pub fn getNextInnovationNumber(self: *Population) i64 {
        const res = self.next_innov_number.fetchAdd(1, .monotonic);
        return res + 1;
    }

    /// Stores the given Innovation in the Population.
    pub fn storeInnovation(self: *Population, allocator: std.mem.Allocator, io: std.Io, innovation: *Innovation) !void {
        try self.mutex.lock(io);
        defer self.mutex.unlock(io);
        try self.innovations.append(allocator, innovation);
    }

    /// Get all current Innovations of the Population.
    pub fn getInnovations(self: *Population) []*Innovation {
        return self.innovations.items;
    }

    /// Returns a copy of the current Innovations, taken under the Population's mutex.
    /// Safe to call while other workers append via `storeInnovation`. Caller owns the returned slice
    /// (but not the Innovations themselves, which stay owned by the Population).
    pub fn innovationsCopy(self: *Population, allocator: std.mem.Allocator, io: std.Io) ![]*Innovation {
        try self.mutex.lock(io);
        defer self.mutex.unlock(io);
        return allocator.dupe(*Innovation, self.innovations.items);
    }

    /// Creates a population from Genome g. The new Population will have the same topology as g
    /// with link weights slightly perturbed from g's.
    pub fn spawn(self: *Population, allocator: std.mem.Allocator, rand: std.Random, g: *Genome, opts: *Options) !void {
        var count: usize = 0;
        while (count < opts.pop_size) : (count += 1) {
            // make genome duplicate for new organism
            var new_genome = try g.duplicate(allocator, @as(i64, @intCast(count)));
            // introduce initial mutations
            _ = try new_genome.mutateLinkWeights(rand, 1.0, 1.0, .gaussian);
            // create organism for new genome
            const new_organism = try Organism.init(allocator, 0, new_genome, 1);
            try self.organisms.append(allocator, new_organism);
        }
        // keep track of innovation and node number
        const next_node_id = try g.getLastNodeId();
        self.next_node_id = .init(next_node_id + 1);
        self.next_innov_number = .init(try g.getNextGeneInnovNum());
        _ = self.next_innov_number.fetchSub(1, .monotonic);

        try self.speciate(allocator, opts, self.organisms.items);
    }

    /// Check to see if the best Species died somehow. (This is undesirable) N.B. the mutated
    /// offspring of the best species may be added to other more compatible species and as result
    /// the best species from the previous generation will be removed, but their offspring will
    /// still be alive. Returns an error if the best Species died.
    pub fn checkBestSpeciesAlive(self: *Population, best_species_id: i64, best_species_reproduced: bool) !void {
        var best_ok = false;
        var best_sp_max_fitness: f64 = undefined;
        for (self.species.items) |curr_species| {
            if (curr_species.id == best_species_id) {
                best_ok = true;
                best_sp_max_fitness = curr_species.max_fitness_ever;
            }
        }
        if (!best_ok and !best_species_reproduced) {
            std.log.debug("best species died without offspring\n", .{});
            return error.BestSpeciesDiedWithoutOffspring;
        }
    }

    /// Separates given Organisms into Species of this Population by checking compatibilities against a threshold.
    /// Any Organism that is not compatible with the first Organism in any existing Species becomes a new Species.
    pub fn speciate(self: *Population, allocator: std.mem.Allocator, opts: *Options, organisms: []*Organism) !void {
        if (organisms.len == 0) {
            std.log.debug("no organisms to speciate from\n", .{});
            return error.NoOrganismsToSpeciateFrom;
        }

        // step through all given organisms and speciate them within population
        for (organisms) |curr_org| {
            if (self.species.items.len == 0) {
                // create the first species
                try createFirstSpecies(allocator, self, curr_org);
            } else {
                if (opts.compat_threshold == 0) {
                    std.log.debug("compatibility threshold is set to ZERO; will not find any compatible species\n", .{});
                    return error.CompatibilityThresholdIsZero;
                }
                // for each organism, search for a species it is compatible with
                var done = false;
                var best_compatible: ?*Species = null;
                var best_compat_value = std.math.inf(f64);
                for (self.species.items) |curr_species| {
                    const comp_org = curr_species.firstOrganism();
                    // compare current organism with first organism in current species
                    if (comp_org != null) {
                        const curr_compat = curr_org.genotype.compatability(comp_org.?.genotype, opts);
                        if (curr_compat < opts.compat_threshold and curr_compat < best_compat_value) {
                            best_compatible = curr_species;
                            best_compat_value = curr_compat;
                            done = true;
                        }
                    }
                }
                if (best_compatible != null and done) {
                    // found compatible species, so add the current organism to it
                    try best_compatible.?.addOrganism(allocator, curr_org);
                    // point organism to its species
                    curr_org.species = best_compatible.?;
                } else {
                    // if we didn't find a match, create a new species
                    try createFirstSpecies(allocator, self, curr_org);
                }
            }
        }
    }

    /// Removes zero offspring Species from this population, i.e. Species which will not have any offspring
    /// Organisms belonging to it after reproduction cycle has ended due to its fitness stagnation.
    pub fn purgeZeroOffspringSpecies(self: *Population, allocator: std.mem.Allocator, _: usize) !void {
        // used to compute avg fitness over all Organisms
        var total: f64 = 0.0;
        const total_organisms: i64 = @as(i64, @intCast(self.organisms.items.len));

        // go through organisms, adding fitness to compute avg
        for (self.organisms.items) |o| {
            total += o.fitness;
        }

        // avg modified fitness amonst ALL organisms
        const overall_avg = total / @as(f64, @floatFromInt(total_organisms));

        // compute expected number of offspring that can be used only when they accumulate above 1
        if (overall_avg != 0) {
            for (self.organisms.items) |o| {
                o.expected_offspring = o.fitness / overall_avg;
            }
        }

        // The fractional parts of expected offspring that can be used only when they accumulate above 1 for the purposes
        // of counting Offspring
        var skim: f64 = 0.0;
        // precision checking
        var total_expected: i64 = 0;
        for (self.species.items) |sp| {
            const offspring_count = try sp.countOffspring(skim);
            sp.expected_offspring = offspring_count.expected;
            skim = offspring_count.skim;
            total_expected += sp.expected_offspring;
        }

        // Need to make up for lost floating point precision in offspring assignment.
        // If we lost precision, give an extra baby to the best Species
        if (total_expected < total_organisms) {
            // find the species expecting the most
            var best_species: ?*Species = null;
            var max_expected: i64 = 0;
            var final_expected: i64 = 0;
            for (self.species.items) |sp| {
                if (sp.expected_offspring >= max_expected) {
                    max_expected = sp.expected_offspring;
                    best_species = sp;
                }
                final_expected += sp.expected_offspring;
            }
            // give the extra offspring to the best species
            if (best_species != null) {
                best_species.?.expected_offspring += 1;
            }
            final_expected += 1;

            // If we still aren't at total, there is a problem. Note that this can happen if a stagnant Species
            // dominates the population and then gets killed off by its age. Then the whole population plummets in
            // fitness. If the average fitness is allowed to hit 0, then we no longer have an average we can use to
            // assign offspring.
            if (final_expected < total_organisms) {
                for (self.species.items) |sp| {
                    sp.expected_offspring = 0;
                }
                if (best_species != null) {
                    best_species.?.expected_offspring = @as(i64, @intCast(total_organisms));
                }
            }
        }
        // Remove stagnated species which can not produce any offspring
        var species_to_keep: std.ArrayList(*Species) = .empty;
        for (self.species.items) |sp| {
            if (sp.expected_offspring > 0) {
                try species_to_keep.append(allocator, sp);
            } else {
                // TODO: ensure this frees memory of extinct species
                var new_orgs: std.ArrayList(*Organism) = .empty;
                for (self.organisms.items) |o| {
                    if (o.species.id != sp.id) {
                        try new_orgs.append(allocator, o);
                    }
                }
                sp.deinit(allocator);
                self.organisms.deinit(allocator);
                self.organisms = new_orgs;
            }
        }
        self.species.deinit(allocator);
        self.species = species_to_keep;
    }

    /// When Population stagnation is detected, delta coding will be performed in attempt to fix this.
    pub fn deltaCoding(self: *Population, sorted_species: []*Species, opts: *Options) void {
        self.epoch_highest_last_changed = 0;
        const half_pop = opts.pop_size / 2;

        var curr_species = sorted_species[0];
        if (sorted_species.len > 1) {
            // Assign population to first two species
            curr_species.organisms.items[0].super_champ_offspring = half_pop;
            curr_species.expected_offspring = @as(i64, @intCast(half_pop));
            curr_species.age_of_last_improvement = curr_species.age;

            // process the 2nd species
            curr_species = sorted_species[1];
            // NOTE: PopSize can be odd. That's why we use subtraction below
            curr_species.organisms.items[0].super_champ_offspring = opts.pop_size - half_pop;
            curr_species.expected_offspring = @as(i64, @intCast(opts.pop_size - half_pop));
            curr_species.age_of_last_improvement = curr_species.age;
            // Get rid of all species after the first two
            var i: usize = 2;
            while (i < sorted_species.len) : (i += 1) {
                sorted_species[i].expected_offspring = 0;
            }
        } else {
            curr_species.organisms.items[0].super_champ_offspring = opts.pop_size;
            curr_species.expected_offspring = @as(i64, @intCast(opts.pop_size));
            curr_species.age_of_last_improvement = curr_species.age;
        }
    }

    /// The system can take expected offspring away from an inferior Species and give them to a superior
    /// Species depending on the system parameter `babies_stolen` (when `babies_stolen` > 0).
    pub fn giveBabiesToTheBest(rand: std.Random, sorted_species: []*Species, opts: *Options) !void {
        // Babies taken from the bad species and given to the champs
        var stolen_babies: usize = 0;

        // Take away a constant number of expected offspring from the worst few species
        var i: i64 = @as(i64, @intCast(sorted_species.len - 1));
        while (i >= 0 and stolen_babies < opts.babies_stolen) : (i -= 1) {
            var curr_species = sorted_species[@as(usize, @intCast(i))];
            if (curr_species.age > 5 and curr_species.expected_offspring > 2) {
                if (curr_species.expected_offspring - 1 >= opts.babies_stolen - stolen_babies) {
                    // This species has enough to finish off the stolen pool
                    curr_species.expected_offspring -= @as(i64, @intCast(opts.babies_stolen - stolen_babies));
                    stolen_babies = opts.babies_stolen;
                } else {
                    // Not enough here to complete the pool of stolen
                    stolen_babies += @as(usize, @intCast(curr_species.expected_offspring - 1));
                    curr_species.expected_offspring = 1;
                }
            }
        }

        // Mark the best champions of the top species to be the super champs who will take on the extra
        // offspring for cloning or mutant cloning.
        // Determine the exact number that will be given to the top three.
        // They will get, in order, 1/5 1/5 and 1/10 of the stolen babies
        const stolen_blocks = [3]usize{ opts.babies_stolen / 5, opts.babies_stolen / 5, opts.babies_stolen / 10 };
        var block_idx: usize = 0;
        for (sorted_species) |curr_species| {
            if (curr_species.lastImproved() > opts.dropoff_age) {
                // Don't give a chance to dying species even if they are champs
                continue;
            }

            if (block_idx < 3 and stolen_babies >= stolen_blocks[block_idx]) {
                // Give stolen babies to the top three in 1/5 1/5 and 1/10 ratios
                curr_species.organisms.items[0].super_champ_offspring = stolen_blocks[block_idx];
                curr_species.expected_offspring += @as(i64, @intCast(stolen_blocks[block_idx]));
                stolen_babies -= stolen_blocks[block_idx];
            } else if (block_idx >= 3) {
                // Give stolen to the rest in random ratios
                if (rand.float(f64) > 0.1) {
                    // Randomize a little which species get boosted by a super champ
                    if (stolen_babies > 3) {
                        curr_species.organisms.items[0].super_champ_offspring = 3;
                        curr_species.expected_offspring += 3;
                        stolen_babies -= 3;
                    } else {
                        curr_species.organisms.items[0].super_champ_offspring = stolen_babies;
                        curr_species.expected_offspring += @as(i64, @intCast(stolen_babies));
                        stolen_babies = 0;
                    }
                }
            }
            if (stolen_babies <= 0) {
                break;
            }
            block_idx += 1;
        }
        // If any stolen babies aren't taken, give them to species #1's champ
        if (stolen_babies > 0) {
            var curr_species = sorted_species[0];
            curr_species.organisms.items[0].super_champ_offspring += stolen_babies;
            curr_species.expected_offspring += @as(i64, @intCast(stolen_babies));
        }
    }

    // Purge all Organisms marked to be eliminated from this Population.
    pub fn purgeOrganisms(self: *Population, allocator: std.mem.Allocator) !void {
        var org_to_keep: std.ArrayList(*Organism) = .empty;
        for (self.organisms.items) |org| {
            if (org.to_eliminate) {
                // Remove the organism from its Species
                try org.species.removeOrganism(allocator, org);
            } else {
                try org_to_keep.append(allocator, org);
            }
        }
        self.organisms.deinit(allocator);
        self.organisms = org_to_keep;
    }

    /// Destroy and remove the old Generation of Organisms and Species.
    pub fn purgeOldGeneration(self: *Population, allocator: std.mem.Allocator) !void {
        for (self.organisms.items) |org| {
            // Remove the organism from its Species
            try org.species.removeOrganism(allocator, org);
        }

        self.organisms.deinit(allocator);
        self.organisms = .empty;
    }

    /// Removes all empty Species and age the ones that survive.
    /// As this happens, create the master Organism list for the new Generation.
    pub fn purgeOrAgeSpecies(self: *Population, allocator: std.mem.Allocator) !void {
        var org_count: usize = 0;
        var species_to_keep: std.ArrayList(*Species) = .empty;
        for (self.species.items) |curr_species| {
            if (curr_species.organisms.items.len > 0) {
                // Age surviving Species
                if (curr_species.is_novel) {
                    curr_species.is_novel = false;
                } else {
                    curr_species.age += 1;
                }
                // Rebuild master Organism list of population: NUMBER THEM as they are added to the list
                for (curr_species.organisms.items) |org| {
                    org.genotype.id = @as(i64, @intCast(org_count));
                    try self.organisms.append(allocator, org);
                    org_count += 1;
                }
                // keep this species
                try species_to_keep.append(allocator, curr_species);
            } else {
                // free the species
                curr_species.deinit(allocator);
            }
        }
        // Keep only survived species
        self.species.deinit(allocator);
        self.species = species_to_keep;
    }
};

test "Population init random" {
    const allocator = std.testing.allocator;
    const in: usize = 3;
    const out: usize = 2;
    const nmax: usize = 5;
    const link_prob: f64 = 0.5;
    var prng = std.Random.DefaultPrng.init(42);
    const rand = prng.random();
    // configuration
    var activators = [_]NodeActivationType{.sigmoid_steepened};
    var activators_prob = [_]f64{1.0};
    var options = Options{
        .node_activators = &activators,
        .node_activators_prob = &activators_prob,
        .compat_threshold = 0.5,
        .pop_size = 10,
    };
    var pop = try Population.initRandom(allocator, rand, in, out, nmax, false, link_prob, &options);
    defer pop.deinit(allocator);

    try std.testing.expectEqual(pop.organisms.items.len, options.pop_size);
    try std.testing.expectEqual(@as(i64, 11), pop.next_node_id.load(.unordered));
    try std.testing.expectEqual(@as(i64, 101), pop.next_innov_number.load(.unordered));
    try std.testing.expect(pop.species.items.len > 0);

    for (pop.organisms.items) |org| {
        try std.testing.expect(org.genotype.genes.len > 0);
        try std.testing.expect(org.genotype.nodes.len > 0);
        try std.testing.expect(org.genotype.traits.len > 0);
        // the phenotype is built lazily on first access
        try std.testing.expect((try org.getPhenotype(allocator)) == org.genotype.phenotype.?);
    }
}

test "Population init" {
    const allocator = std.testing.allocator;

    const in: i64 = 3;
    const out: i64 = 2;
    const nmax: i64 = 5;
    const n: i64 = 3;
    const link_prob: f64 = 0.5;

    var prng = std.Random.DefaultPrng.init(42);
    const rand = prng.random();

    // configuration
    var activators = [_]NodeActivationType{.sigmoid_steepened};
    var activators_prob = [_]f64{1.0};
    var options = Options{
        .node_activators = &activators,
        .node_activators_prob = &activators_prob,
        .compat_threshold = 0.5,
        .pop_size = 10,
    };

    var gen = try Genome.initRand(allocator, rand, 1, in, out, n, nmax, false, link_prob, &options);
    defer gen.deinit(allocator);
    var pop = try Population.init(allocator, rand, gen, &options);
    defer pop.deinit(allocator);

    try std.testing.expectEqual(options.pop_size, pop.organisms.items.len);
    const last_node_id = try gen.getLastNodeId();
    try std.testing.expectEqual(last_node_id + 1, pop.next_node_id.load(.unordered));

    const next_gene_innov_num = try gen.getNextGeneInnovNum();
    try std.testing.expectEqual(next_gene_innov_num - 1, pop.next_innov_number.load(.unordered));
    try std.testing.expectEqual(@as(usize, 1), pop.species.items.len);
}

// Regression test for audit bug #1: `block_idx` must advance for every eligible species,
// so the top three species receive 1/5, 1/5 and 1/10 of the stolen babies (goNEAT behaviour).
test "Population giveBabiesToTheBest distributes stolen blocks (regression #1)" {
    const allocator = std.testing.allocator;
    const buildTestSpeciesWithOrganisms = @import("species.zig").buildTestSpeciesWithOrganisms;
    var prng = std.Random.DefaultPrng.init(42);
    const rand = prng.random();

    var sorted: [5]*Species = undefined;
    var built: usize = 0;
    defer for (sorted[0..built]) |sp| sp.deinit(allocator);
    while (built < sorted.len) : (built += 1) {
        sorted[built] = try buildTestSpeciesWithOrganisms(allocator, built + 1);
        sorted[built].age = 1;
        sorted[built].age_of_last_improvement = 1;
        sorted[built].expected_offspring = 5;
    }
    // the worst species is old and large enough to give up all stolen babies
    sorted[4].age = 10;
    sorted[4].age_of_last_improvement = 10;
    sorted[4].expected_offspring = 30;

    var total_before: i64 = 0;
    for (sorted) |sp| total_before += sp.expected_offspring;

    var options = Options{ .babies_stolen = 20, .dropoff_age = 15 };
    try Population.giveBabiesToTheBest(rand, &sorted, &options);

    // blocks are 20/5 = 4, 20/5 = 4, 20/10 = 2
    try std.testing.expect(sorted[0].organisms.items[0].super_champ_offspring >= 4);
    try std.testing.expectEqual(@as(usize, 4), sorted[1].organisms.items[0].super_champ_offspring);
    try std.testing.expectEqual(@as(usize, 2), sorted[2].organisms.items[0].super_champ_offspring);

    var total_after: i64 = 0;
    for (sorted) |sp| total_after += sp.expected_offspring;
    try std.testing.expectEqual(total_before, total_after);
}

test "Population verify" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(42);
    const rand = prng.random();

    var activators = [_]NodeActivationType{.sigmoid_steepened};
    var activators_prob = [_]f64{1.0};
    var options = Options{
        .node_activators = &activators,
        .node_activators_prob = &activators_prob,
        .compat_threshold = 0.5,
        .pop_size = 2,
    };

    // first create population (goNEAT reads two copies of the test genome from plain text)
    var gen = try @import("genome.zig").buildTestGenome(allocator, 1);
    defer gen.deinit(allocator);
    var pop = try Population.init(allocator, rand, gen, &options);
    defer pop.deinit(allocator);

    // then verify created
    try std.testing.expect(try pop.verify());
}
