const std = @import("std");
const neat_log = @import("../log.zig");
const NodeActivationType = @import("../math/activations.zig").NodeActivationType;

const buildTestGenome = @import("genome.zig").buildTestGenome;
const Organism = @import("organism.zig").Organism;
const Genome = @import("genome.zig").Genome;
const GenomeError = @import("genome.zig").GenomeError;
const Options = @import("../opts.zig").Options;
const Population = @import("population.zig").Population;
const MutatorType = @import("root.zig").MutatorType;
const fitnessComparison = @import("organism.zig").fitnessComparison;

fn fitnessDescending(_: void, a: *const Organism, b: *const Organism) bool {
    return fitnessComparison({}, b, a);
}

// const logger = @constCast(opt.logger);

/// Data structure holding the maximal and average
/// fitness of a Species.
pub const MaxAvgFitness = struct {
    /// The maximal fitness.
    max: f64 = 0,
    /// The average fitness.
    avg: f64 = 0,
};

/// Data structure holding the expected offspring count
/// and skim value, which are used when calculating the
/// number of expected offspring per each Species.
pub const OffspringCount = struct {
    /// The number of offspring expected.
    expected: i64 = 0,
    /// The fractional part of the expected offspring, carried over to the next Species.
    skim: f64 = 0,
};

/// A Species is a group of similar Organisms.
/// Reproduction primarily takes plaece within the same species,
/// which encourages mating between compatible organisms.
pub const Species = struct {
    /// The Species Id.
    id: i64,
    /// The age of the Species.
    age: i64 = 1,
    /// The maximal fitness of the Species (all-time).
    max_fitness_ever: f64 = 0,
    /// The count of expected offspring for the Species.
    expected_offspring: i64 = 0,

    /// Indicates whether the Species is novel.
    is_novel: bool = false,

    /// List of all Organisms in the species; the algorithm keeps it sorted
    /// to have most fit first at beginning of each reproduction cycle.
    organisms: std.ArrayList(*Organism),
    /// Denotes the age of the Species when it's best fitness last improved.
    /// If this is too long ago, the Species will go extinct.
    age_of_last_improvement: i64 = 0,

    /// Flag used for search optimization.
    is_checked: bool = false,

    /// Allocates a new Species with the given id and no Organisms. The caller owns it.
    pub fn init(allocator: std.mem.Allocator, id: i64) !*Species {
        const self = try allocator.create(Species);
        self.* = .{
            .id = id,
            .organisms = .empty,
        };
        return self;
    }

    /// Allocates a new Species like `init`, flagged as novel if `novel` is true. The caller owns it.
    pub fn initNovel(allocator: std.mem.Allocator, id: i64, novel: bool) !*Species {
        var self = try Species.init(allocator, id);
        self.is_novel = novel;
        return self;
    }

    /// Frees the Species' Organisms and the Species itself.
    pub fn deinit(self: *Species, allocator: std.mem.Allocator) void {
        for (self.organisms.items) |o| o.deinit(allocator);
        self.organisms.deinit(allocator);
        allocator.destroy(self);
    }

    /// Adds a new Organism to the list of Organisms that comprise this Species.
    pub fn addOrganism(self: *Species, allocator: std.mem.Allocator, o: *Organism) !void {
        try self.organisms.append(allocator, o);
    }

    /// Removes an Organism from the list of Organisms that comprise this Species.
    pub fn removeOrganism(self: *Species, allocator: std.mem.Allocator, org: *Organism) !void {
        // removed in place, keeping the order of the rest
        const idx = std.mem.indexOfScalar(*Organism, self.organisms.items, org) orelse {
            neat_log.debug("attempt to remove nonexistent Organism from Species with #of organisms: {d}\n", .{self.organisms.items.len});
            return error.FailedToRemoveOrganism;
        };
        _ = self.organisms.orderedRemove(idx);
        org.deinit(allocator);
    }

    /// Used to change the fitness of Organisms in the Species to be higher
    /// for very new Species (to protect them). Divides the fitness by the
    /// size of the Species, so that fitness is "shared" by the Species.
    /// NOTE: Invocation of this method will result in the Species Organisms
    /// sorted by fitness in descending order, i.e. most fit will be first.
    pub fn adjustFitness(self: *Species, opts: *const Options) void {
        const age_debt: i64 = if ((self.age - self.age_of_last_improvement + 1) - opts.dropoff_age == 0) 1 else 0;
        for (self.organisms.items) |o| {
            // remember the original fitness before modifying
            o.og_fitness = o.fitness;

            // make fitness decrease after a stagnation point dropoff_age
            // added as if to keep species pristine until the dropoff point
            if (age_debt >= 1) {
                // extreme penalty for a long period of stagnation (divide fitness by 100)
                o.fitness = o.fitness * 0.01;
            }

            // give fitness boost to some young age (niching)
            // the age_significance parameter is a system parameter
            // if it is 1, then young species get no fitness boost
            if (self.age <= 10) o.fitness = o.fitness * opts.age_significance;

            // do not allow negative fitness
            if (o.fitness < 0) o.fitness = 0.0001;

            // share fitness w the species
            o.fitness = o.fitness / @as(f64, @floatFromInt(self.organisms.items.len));
        }

        // sort the population (most fit first) and mark for death those after : survival_threshold * pop_size
        std.mem.sort(*Organism, self.organisms.items, {}, fitnessComparison);
        std.mem.reverse(*Organism, self.organisms.items);

        // update age of last improvement
        if (self.organisms.items[0].og_fitness > self.max_fitness_ever) {
            self.age_of_last_improvement = self.age;
            self.max_fitness_ever = self.organisms.items[0].og_fitness;
        }

        // decide how many get to reproduce based on survival_thresh * pop_size
        // adding 1 ensures that at least one will survive
        var num_parents: usize = @intFromFloat(@floor(opts.survival_thresh * @as(f64, @floatFromInt(self.organisms.items.len)) + 1));

        // mark for death those who are ranked too low to reproduce
        self.organisms.items[0].is_champion = true; // flag champion
        while (num_parents < self.organisms.items.len) : (num_parents += 1) {
            self.organisms.items[num_parents].to_eliminate = true;
        }
    }

    /// Computes the maximal and average fitness of this Species.
    pub fn computeMaxAndAvgFitness(self: *const Species) MaxAvgFitness {
        var res: MaxAvgFitness = .{};
        var total: f64 = 0;
        for (self.organisms.items) |o| {
            total += o.fitness;
            if (o.fitness > res.max) res.max = o.fitness;
        }
        if (self.organisms.items.len > 0) res.avg = total / @as(f64, @floatFromInt(self.organisms.items.len));
        return res;
    }

    /// The plain text format of a Species.
    pub const neat = struct {
        /// Writes this Species to `writer` in the plain text format: a comment with the Species' info, then the genomes
        /// of its Organisms, the fittest first. `allocator` is only used for the sorted copy of the Organisms; the
        /// Species itself is left unchanged.
        pub fn write(self: *Species, allocator: std.mem.Allocator, writer: *std.Io.Writer) !void {
            const avg = self.computeMaxAndAvgFitness().avg;
            // print a comment on the Species info
            try writer.print("/* Species #{d} : (Size {d}) (AF {d:.3}) (Age {d})  */\n", .{ self.id, self.organisms.items.len, avg, self.age });

            // sort organisms - best fitness first
            const sorted = try allocator.dupe(*Organism, self.organisms.items);
            defer allocator.free(sorted);
            std.mem.sort(*Organism, sorted, {}, fitnessDescending);

            // print all the Organisms' Genomes
            for (sorted) |org| {
                try writer.print("/* Organism #{d} Fitness: {d:.3} Error: {d:.3} */\n", .{ org.genotype.id, org.fitness, org.error_value });
                if (org.is_winner) try writer.print("/* ## $ WINNER ORGANISM FOR SPECIES #{d} $ ## */\n", .{self.id});
                try Genome.neat.write(org.genotype, writer);
            }
        }
    };

    /// Returns most fit organism for this Species.
    pub fn findChampion(self: *const Species) ?*Organism {
        var champ_fitness = -std.math.inf(f64); // below any fitness, so there is always a champion
        var champ: ?*Organism = null;

        for (self.organisms.items) |org| {
            if (org.fitness > champ_fitness) {
                champ_fitness = org.fitness;
                champ = org;
            }
        }
        return champ;
    }

    /// Returns the first Organism in this Species or null if empty.
    pub fn firstOrganism(self: *const Species) ?*Organism {
        return if (self.organisms.items.len > 0) self.organisms.items[0] else null;
    }

    /// Computes the collective offspring the entire Species (the sum of all
    /// Organism's offspring) is assigned. The skim is fractional offspring
    /// left over from a previous Species that was counted. These fractional
    /// parts are kept until they add up to 1. Returns the whole offspring
    /// count for this Species as well as fractional offspring left after
    /// computation (skim).
    pub fn countOffspring(self: *const Species, skim: f64) !OffspringCount {
        var org_off_int_part: i64 = undefined;
        var org_off_fract_part: f64 = undefined;
        var skim_int_part: f64 = undefined;

        var res: OffspringCount = .{};
        res.expected = 0;
        res.skim = skim;

        for (self.organisms.items) |o| {
            org_off_int_part = @intFromFloat(@floor(o.expected_offspring));
            org_off_fract_part = try std.math.mod(f64, o.expected_offspring, 1);

            res.expected += org_off_int_part;

            // skim off the fractional offspring
            res.skim += org_off_fract_part;

            if (res.skim >= 1) {
                skim_int_part = @floor(res.skim);
                res.expected += @intFromFloat(skim_int_part);
                res.skim -= skim_int_part;
            }
        }
        return res;
    }

    /// Compute the number of Generations since the Species'
    /// fitness last improved.
    pub fn lastImproved(self: *const Species) i64 {
        return self.age - self.age_of_last_improvement;
    }

    /// Returns the size of this Species;
    /// i.e. the number of Organisms belonging to it.
    pub fn size(self: *const Species) usize {
        return self.organisms.items.len;
    }

    /// Sorts the Organisms in this Species by fitness and returns
    /// the Organism with the highest fitness score.
    pub fn sortFindChampion(self: *const Species) ?*Organism {
        var champ: ?*Organism = null;
        // sort the population (most fit first) and mark for death those after : survival_threshold * pop_size
        std.mem.sort(*Organism, self.organisms.items, {}, fitnessComparison);
        std.mem.reverse(*Organism, self.organisms.items);
        champ = self.organisms.items[0];
        return champ;
    }

    /// Performs mating and mutation to form the next Generation.
    /// The sorted_species is ordered to have best Species in the beginning.
    /// Returns list of baby Organisms as a result of reproduction of all
    /// organisms in this species.
    pub fn reproduce(self: *const Species, allocator: std.mem.Allocator, io: std.Io, rand: std.Random, opts: *Options, generation: usize, pop: *Population, sorted_species: []const *Species) ![]*Organism {
        // Check for a mistake
        if (self.expected_offspring > 0 and self.organisms.items.len == 0) {
            neat_log.debug("attempt to reproduce out of empty species", .{});
            return ReproductionError.CannotReproduceEmptySpecies;
        }

        // The number of Organisms in the old generation
        const pool_size = self.organisms.items.len;
        // The champion of the 'this' specie is the first element of the specie;
        var the_champ = self.organisms.items[0];

        // the species offspring
        var offspring: std.ArrayList(*Organism) = .empty;

        // Flag the preservation of the champion
        var champ_clone_done = false;

        // Create the designated number of offspring for the Species one at a time
        var count: usize = 0;
        neat_log.debug("SPECIES ID: {d} ---- Expected Offspring #{d}", .{ self.id, self.expected_offspring });
        while (count < @as(usize, @intCast(self.expected_offspring))) : (count += 1) {
            neat_log.debug("SPECIES: Offspring #{d} from {d}, (species: {d})", .{ count, self.expected_offspring, self.id });
            var mut_struct_offspring = false;
            var mate_offspring = false;

            // debug trap
            if (self.expected_offspring > opts.pop_size) {
                neat_log.warn("SPECIES: Species [{d}] expected offspring: {d} exceeds population size limit: {d}", .{ self.id, self.expected_offspring, opts.pop_size });
            }

            var baby: ?*Organism = null;
            if (the_champ.super_champ_offspring > 0) {
                neat_log.debug("SPECIES: Reproduce super champion", .{});

                // If we have a super_champ (Population champion), finish off some special clones
                const mom = the_champ;
                const new_genome = try mom.genotype.duplicate(allocator, @as(i64, @intCast(count)));

                // Most superchamp offspring will have their connection weights mutated only
                // The last offspring will be an exact duplicate of this super_champ
                // Note: Superchamp offspring only occur with stolen babies!
                //      Settings used for published experiments did not use this
                if (the_champ.super_champ_offspring > 1) {
                    if (rand.float(f64) < 0.8 or opts.mut_add_link_prob == 0) {
                        // Make sure no links get added when the system has link adding disabled
                        _ = try new_genome.mutateLinkWeights(rand, opts.weight_mut_power, 1, .gaussian);
                    } else {
                        // Sometimes we add a link to a superchamp
                        _ = try new_genome.mutateAddLink(allocator, io, rand, pop, opts, generation);
                        mut_struct_offspring = true;
                    }
                }

                // Create the new baby organism
                baby = try Organism.init(allocator, 0, new_genome, generation);
                if (the_champ.super_champ_offspring == 1 and the_champ.is_population_champion) {
                    baby.?.is_population_champion_child = true;
                    baby.?.highest_fitness = mom.og_fitness;
                }
                the_champ.super_champ_offspring -= 1;
            } else if (!champ_clone_done and self.expected_offspring > 5) {
                neat_log.debug("SPECIES: Clone species champion", .{});
                // If we have a Species champion, just clone it
                const mom = the_champ; // Mom is the champ
                const new_genome = try mom.genotype.duplicate(allocator, @as(i64, @intCast(count)));
                // Baby is just like mom
                champ_clone_done = true;
                // create the new baby organism
                baby = try Organism.init(allocator, 0, new_genome, generation);
            } else if (rand.float(f64) < opts.mut_only_prob or pool_size == 1) {
                neat_log.debug("SPECIES: Reproduce by applying random mutation:", .{});
                // Apply mutations
                const org_num = rand.uintLessThan(usize, pool_size); // select random mom
                const mom = self.organisms.items[org_num];
                const new_genome = try mom.genotype.duplicate(allocator, @as(i64, @intCast(count)));

                // Do the mutation depending on probabilities of various mutations
                if (rand.float(f64) < opts.mut_add_node_prob) {
                    neat_log.debug("SPECIES: ---> mutateAddNode", .{});

                    // Mutate add node
                    _ = try new_genome.mutateAddNode(allocator, io, rand, pop, opts);
                    mut_struct_offspring = true;
                } else if (rand.float(f64) < opts.mut_add_link_prob) {
                    neat_log.debug("SPECIES: ---> mutateAddLink", .{});

                    // Mutate add link
                    _ = try new_genome.mutateAddLink(allocator, io, rand, pop, opts, generation);
                    mut_struct_offspring = true;
                } else if (rand.float(f64) < opts.mut_connect_sensors) {
                    neat_log.debug("SPECIES: ---> mutateConnectSensors", .{});

                    mut_struct_offspring = try new_genome.mutateConnectSensors(allocator, io, rand, pop, opts);
                }

                if (!mut_struct_offspring) {
                    neat_log.debug("SPECIES: ---> mutateAllNonstructural", .{});

                    // If we didn't do a structural mutation, we do the other kinds
                    _ = try new_genome.mutateAllNonstructural(rand, opts);
                }

                // Create the new baby organism
                baby = try Organism.init(allocator, 0, new_genome, generation);
            } else {
                neat_log.debug("SPECIES: Reproduce by mating:", .{});

                // Otherwise we should mate
                var org_num = rand.uintLessThan(usize, pool_size); // select random mom
                const mom = self.organisms.items[org_num];

                // choose random dad
                var dad: *Organism = undefined;
                if (rand.float(f64) > opts.interspecies_mate_rate) {
                    neat_log.debug("SPECIES: ---> mate within species", .{});

                    // Mate within Species
                    org_num = rand.uintLessThan(usize, pool_size);
                    dad = self.organisms.items[org_num];
                } else {
                    neat_log.debug("SPECIES: ---> mate outside species", .{});

                    // Mate outside Species
                    var rand_species = self;

                    // select a random species
                    var give_up: usize = 0;
                    while (rand_species.id == self.id and give_up < 5) : (give_up += 1) {
                        // Choose a random species tending towards better species
                        const rand_mult = rand.float(f64) / 4;
                        // This tends to select better species
                        const rand_species_num: usize = @intFromFloat(@floor(rand_mult * @as(f64, @floatFromInt(sorted_species.len))));
                        rand_species = sorted_species[rand_species_num];
                    }
                    dad = rand_species.organisms.items[0];
                }

                // Perform mating based on probabilities of different mating types
                var new_genome: *Genome = undefined;
                if (rand.float(f64) < opts.mate_multipoint_prob) {
                    neat_log.debug("SPECIES: ------> mateMultipoint", .{});

                    // mate multipoint baby
                    new_genome = try mom.genotype.mateMultipoint(allocator, rand, dad.genotype, @as(i64, @intCast(count)), mom.og_fitness, dad.og_fitness);
                } else if (rand.float(f64) < opts.mate_multipoint_avg_prob / (opts.mate_multipoint_avg_prob + opts.mate_singlepoint_prob)) {
                    neat_log.debug("SPECIES: ------> mateMultipointAvg", .{});

                    // mate multipoint_avg baby
                    new_genome = try mom.genotype.mateMultipointAvg(allocator, rand, dad.genotype, @as(i64, @intCast(count)), mom.og_fitness, dad.og_fitness);
                } else {
                    neat_log.debug("SPECIES: ------> mateSinglepoint", .{});

                    // mate singlepoint baby
                    new_genome = try mom.genotype.mateSinglepoint(allocator, rand, dad.genotype, @as(i64, @intCast(count)));
                }

                mate_offspring = true;

                // Determine whether to mutate the baby's Genome
                // This is done randomly or if the mom and dad are the same organism
                if (rand.float(f64) > opts.mate_only_prob or dad.genotype.id == mom.genotype.id or dad.genotype.compatability(mom.genotype, opts) == 0) {
                    neat_log.debug("SPECIES: ------> Mutate baby genome:", .{});

                    // Do the mutation depending on probabilities of  various mutations
                    if (rand.float(f64) < opts.mut_add_node_prob) {
                        neat_log.debug("SPECIES: ---------> mutateAddNode", .{});

                        // mutateAddNode
                        _ = try new_genome.mutateAddNode(allocator, io, rand, pop, opts);
                        mut_struct_offspring = true;
                    } else if (rand.float(f64) < opts.mut_add_link_prob) {
                        neat_log.debug("SPECIES: ---------> mutateAddLink", .{});

                        // mutateAddLink
                        _ = try new_genome.mutateAddLink(allocator, io, rand, pop, opts, generation);
                        mut_struct_offspring = true;
                    } else if (rand.float(f64) < opts.mut_connect_sensors) {
                        neat_log.debug("SPECIES: ---------> mutateConnectSensors", .{});
                        mut_struct_offspring = try new_genome.mutateConnectSensors(allocator, io, rand, pop, opts);
                    }

                    if (!mut_struct_offspring) {
                        neat_log.debug("SPECIES: ---------> mutateAllNonstructural", .{});
                        // If we didn't do a structural mutation, we do the other kinds
                        _ = try new_genome.mutateAllNonstructural(rand, opts);
                    }
                }
                baby = try Organism.init(allocator, 0, new_genome, generation);
            } // end else
            baby.?.mutation_struct_baby = mut_struct_offspring;
            baby.?.mate_baby = mate_offspring;
            try offspring.append(allocator, baby.?);
        } // end for (count == 0)
        return offspring.toOwnedSlice(allocator);
    }
};

/// The errors returned by `Species.reproduce`.
pub const ReproductionError = error{CannotReproduceEmptySpecies} || GenomeError || std.mem.Allocator.Error;

/// Creates a new Species for the baby Organism, adds it to the Population and puts the baby in it.
pub fn createFirstSpecies(allocator: std.mem.Allocator, pop: *Population, baby: *Organism) !void {
    neat_log.debug("SPECIES: Create first species for baby organism [{d}]", .{baby.genotype.id});
    pop.last_species += 1;
    var species = try Species.initNovel(allocator, pop.last_species, true);
    try pop.species.append(allocator, species);
    try species.addOrganism(allocator, baby); // add the new offspring
    baby.species = species; // point offspring to its species
    neat_log.debug("SPECIES: # of species in population: {d}, new species id: {d}", .{ pop.species.items.len, species.id });
}

/// Builds a test Species with id `id` and 3 Organisms with the test genome (a test helper). The caller owns it.
pub fn buildTestSpeciesWithOrganisms(allocator: std.mem.Allocator, id: usize) !*Species {
    var gen = try buildTestGenome(allocator, 1);
    defer gen.deinit(allocator);
    var sp = try Species.init(allocator, @as(i64, @intCast(id)));
    var i: usize = 0;
    while (i < 3) : (i += 1) {
        const gnome_cpy = try gen.duplicate(allocator, gen.id);
        const org = try Organism.init(allocator, @as(f64, @floatFromInt(i + 1)) * 5 * @as(f64, @floatFromInt(id)), gnome_cpy, id);
        try sp.addOrganism(allocator, org);
    }
    return sp;
}

/// Sorts Species by the maximal fitness of their Organisms. Lower maximal fitness is less; use with `std.mem.reverse`
/// for the most fit Species first.
pub fn speciesMaxFitnessSort(_: void, a: *const Species, b: *const Species) bool {
    return a.computeMaxAndAvgFitness().max < b.computeMaxAndAvgFitness().max;
}

test "Species adjust fitness" {
    const allocator = std.testing.allocator;
    var sp = try buildTestSpeciesWithOrganisms(allocator, 1);
    defer sp.deinit(allocator);

    // configuration
    var activators = [_]NodeActivationType{.sigmoid_steepened};
    var activators_prob = [_]f64{1};
    var options = Options{
        .node_activators = &activators,
        .node_activators_prob = &activators_prob,
        .dropoff_age = 5,
        .survival_thresh = 0.5,
        .age_significance = 0.5,
    };
    sp.adjustFitness(&options);

    // test results
    try std.testing.expect(sp.organisms.items[0].is_champion);
    try std.testing.expectEqual(1, sp.age_of_last_improvement);
    try std.testing.expectEqual(15, sp.max_fitness_ever);
    try std.testing.expect(sp.organisms.items[2].to_eliminate);
}

test "Species count offspring" {
    const allocator = std.testing.allocator;
    var sp = try buildTestSpeciesWithOrganisms(allocator, 1);
    defer sp.deinit(allocator);
    for (sp.organisms.items, 0..) |o, i| {
        o.expected_offspring = @as(f64, @floatFromInt(i)) * 1.5;
    }
    var res = try sp.countOffspring(0.5);
    sp.expected_offspring = res.expected;
    try std.testing.expectEqual(5, sp.expected_offspring);
    try std.testing.expectEqual(0, res.skim);

    // build and test another species
    var sp2 = try buildTestSpeciesWithOrganisms(allocator, 2);
    defer sp2.deinit(allocator);
    for (sp2.organisms.items, 0..) |o, i| {
        o.expected_offspring = @as(f64, @floatFromInt(i)) * 1.5;
    }
    res = try sp.countOffspring(0.4);
    sp2.expected_offspring = res.expected;
    try std.testing.expectEqual(4, sp2.expected_offspring);
    try std.testing.expectEqual(0.9, res.skim);
}

test "Species compute max fitness" {
    const allocator = std.testing.allocator;
    var sp = try buildTestSpeciesWithOrganisms(allocator, 1);
    defer sp.deinit(allocator);
    var avg_check: f64 = 0;
    for (sp.organisms.items) |o| avg_check += o.fitness;

    avg_check /= @as(f64, @floatFromInt(sp.organisms.items.len));

    const res = sp.computeMaxAndAvgFitness();
    try std.testing.expectEqual(15, res.max);
    try std.testing.expectEqual(avg_check, res.avg);
}

test "Species find champion" {
    const allocator = std.testing.allocator;
    var sp = try buildTestSpeciesWithOrganisms(allocator, 1);
    defer sp.deinit(allocator);

    const champ = sp.findChampion();
    try std.testing.expectEqual(15, champ.?.fitness);
}

test "Species remove organism" {
    const allocator = std.testing.allocator;
    var sp = try buildTestSpeciesWithOrganisms(allocator, 1);
    defer sp.deinit(allocator);

    // test remove
    var size = sp.organisms.items.len;
    try sp.removeOrganism(allocator, sp.organisms.items[0]);
    try std.testing.expectEqual(size - 1, sp.organisms.items.len);

    // test fail to remove
    size = sp.organisms.items.len;
    const gen = try buildTestGenome(allocator, 1);
    var org = try Organism.init(allocator, 6, gen, 1);
    defer org.deinit(allocator);
    try std.testing.expectError(error.FailedToRemoveOrganism, sp.removeOrganism(allocator, org));
    try std.testing.expectEqual(size, sp.organisms.items.len);
}

test "Species reproduce" {
    const allocator = std.testing.allocator;
    const in: i64 = 3;
    const out: i64 = 2;
    const nmax: i64 = 15;
    const n: i64 = 3;
    const link_prob: f64 = 0.8;

    var prng = std.Random.DefaultPrng.init(42);
    const rand = prng.random();

    // configuration
    var activators = [_]NodeActivationType{.sigmoid_steepened};
    var activators_prob = [_]f64{1};
    var options = Options{
        .node_activators = &activators,
        .node_activators_prob = &activators_prob,
        .dropoff_age = 5,
        .survival_thresh = 0.5,
        .age_significance = 0.5,
        .pop_size = 30,
        .compat_threshold = 0.6,
    };
    var gen = try Genome.initRand(allocator, rand, 1, in, out, n, nmax, false, link_prob, &options);
    defer gen.deinit(allocator);
    var pop = try Population.init(allocator, rand, gen, &options);
    defer pop.deinit(allocator);

    // stick the Species pointers into a new Species list for sorting
    const sorted_species = try allocator.alloc(*Species, pop.species.items.len);
    defer allocator.free(sorted_species);
    @memcpy(sorted_species, pop.species.items);

    // sort the Species by max original fitness of its first organism
    std.mem.sort(*Species, sorted_species, {}, @import("population_epoch.zig").speciesOrgSort);

    pop.species.items[0].expected_offspring = 11;

    const babies = try pop.species.items[0].reproduce(allocator, std.testing.io, rand, &options, 1, pop, sorted_species);
    defer allocator.free(babies);
    defer for (babies) |b| {
        b.deinit(allocator);
    };
    try std.testing.expectEqual(@as(usize, @intCast(pop.species.items[0].expected_offspring)), babies.len);
}

test "speciesMaxFitnessSort orders by max organism fitness" {
    const allocator = std.testing.allocator;
    const a = try buildTestSpeciesWithOrganisms(allocator, 1);
    defer a.deinit(allocator);
    const b = try buildTestSpeciesWithOrganisms(allocator, 2);
    defer b.deinit(allocator);
    // a's first organism is the fittest, but b has the higher max fitness
    a.organisms.items[0].fitness = 50;
    a.organisms.items[1].fitness = 1;
    a.organisms.items[2].fitness = 1;
    b.organisms.items[0].fitness = 10;
    b.organisms.items[1].fitness = 1;
    b.organisms.items[2].fitness = 60;
    try std.testing.expect(speciesMaxFitnessSort({}, a, b));
    try std.testing.expect(!speciesMaxFitnessSort({}, b, a));
}

test "Species reproduce fail" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(std.testing.random_seed);
    var sp = try Species.init(allocator, 1);
    defer sp.deinit(allocator);
    sp.expected_offspring = 1;

    var options = Options{};
    // the population is not used before the empty species check
    const pop: *Population = undefined;
    try std.testing.expectError(error.CannotReproduceEmptySpecies, sp.reproduce(allocator, std.testing.io, prng.random(), &options, 1, pop, &.{}));
}

/// Builds a Species with 3 Organisms of fitness 5, 10 and 15 (times `id`), all with the test genome.
fn buildSpeciesWithOrganisms(allocator: std.mem.Allocator, id: i64) !*Species {
    var gen = try buildTestGenome(allocator, 1);
    defer gen.deinit(allocator);
    var sp = try Species.init(allocator, id);
    errdefer sp.deinit(allocator);
    for (0..3) |i| {
        const org = try Organism.init(allocator, @as(f64, @floatFromInt(i + 1)) * 5 * @as(f64, @floatFromInt(id)), try gen.duplicate(allocator, gen.id), @intCast(id));
        errdefer org.deinit(allocator);
        try sp.addOrganism(allocator, org);
    }
    return sp;
}

test "Species.neat.write" {
    const allocator = std.testing.allocator;
    var sp = try buildSpeciesWithOrganisms(allocator, 1);
    defer sp.deinit(allocator);
    sp.organisms.items[1].is_winner = true;

    const genome_str =
        \\genomestart 1
        \\trait 1 0.1 0 0 0 0 0 0 0
        \\trait 2 0.3 0 0 0 0 0 0 0
        \\trait 3 0.2 0 0 0 0 0 0 0
        \\node 1 0 1 1 null
        \\node 2 0 1 1 null
        \\node 3 0 1 3 sigmoid_steepened
        \\node 4 0 0 2 sigmoid_steepened
        \\gene 1 1 4 1.5 false 1 0 true
        \\gene 3 2 4 2.5 false 2 0 true
        \\gene 2 3 4 3.5 false 3 0 true
        \\genomeend 1
        \\
    ;
    const expected = "/* Species #1 : (Size 3) (AF 10.000) (Age 1)  */\n" ++
        "/* Organism #1 Fitness: 15.000 Error: 0.000 */\n" ++ genome_str ++
        "/* Organism #1 Fitness: 10.000 Error: 0.000 */\n" ++
        "/* ## $ WINNER ORGANISM FOR SPECIES #1 $ ## */\n" ++ genome_str ++
        "/* Organism #1 Fitness: 5.000 Error: 0.000 */\n" ++ genome_str;

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try Species.neat.write(sp, allocator, &out.writer);
    try std.testing.expectEqualStrings(expected, out.written());

    // the Species' own Organisms keep their order
    try std.testing.expectEqual(5, sp.organisms.items[0].fitness);
}

test "Species.neat.write error" {
    const allocator = std.testing.allocator;
    var sp = try buildSpeciesWithOrganisms(allocator, 1);
    defer sp.deinit(allocator);
    var failing: std.Io.Writer = .failing;
    try std.testing.expectError(error.WriteFailed, Species.neat.write(sp, allocator, &failing));
}
