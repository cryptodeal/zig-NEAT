const std = @import("std");
const neat_log = @import("../log.zig");
const NodeActivationType = @import("../math/activations.zig").NodeActivationType;

const Species = @import("species.zig").Species;
const createFirstSpecies = @import("species.zig").createFirstSpecies;
const Organism = @import("organism.zig").Organism;
const Innovation = @import("innovation.zig").Innovation;
const Options = @import("../opts.zig").Options;
const Genome = @import("genome.zig").Genome;
const MutatorType = @import("root.zig").MutatorType;
const getReadableFile = @import("../utils/utils.zig").getReadableFile;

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
    highest_fitness: f64 = 0,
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
    /// The next innovation number for the Population.
    next_innov_number: std.atomic.Value(i64) = undefined,
    /// The next node Id for the Population.
    next_node_id: std.atomic.Value(i64) = undefined,

    /// The Mutex used to guard against concurrent modifications.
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
    pub fn init(allocator: std.mem.Allocator, rand: std.Random, g: *const Genome, opts: *const Options) !*Population {
        if (opts.pop_size <= 0) {
            neat_log.debug("wrong population size in the context: {d}\n", .{opts.pop_size});
            return error.InvalidPopulationSize;
        }
        var self = try Population.rawInit(allocator);
        try self.spawn(allocator, rand, g, opts);
        return self;
    }

    /// Initializes a new Population of random topologies by spawning Organisms created from
    /// random Genomes. The resulting Organisms are then speciated to form the initial Species
    /// of the Population.
    pub fn initRandom(allocator: std.mem.Allocator, rand: std.Random, in: usize, out: usize, max_hidden: usize, recurrent: bool, link_prob: f64, opts: *const Options) !*Population {
        if (opts.pop_size <= 0) {
            neat_log.debug("wrong population size in the options: {d}\n", .{opts.pop_size});
            return error.InvalidPopulationSize;
        }

        var self = try Population.rawInit(allocator);
        var count: usize = 0;
        while (count < opts.pop_size) : (count += 1) {
            const gen = try Genome.initRand(allocator, rand, @as(i64, @intCast(count)), @as(i64, @intCast(in)), @as(i64, @intCast(out)), rand.intRangeLessThan(i64, 0, @as(i64, @intCast(max_hidden))), @as(i64, @intCast(max_hidden)), recurrent, link_prob, opts);
            const org = try Organism.init(allocator, 0.0, gen, 1);
            try self.organisms.append(allocator, org);
        }
        self.next_node_id = .init(@intCast(in + out + max_hidden + 1));
        self.next_innov_number = .init(@intCast((in + out + max_hidden) * (in + out + max_hidden) + 1));
        try self.speciate(allocator, opts, self.organisms.items);
        return self;
    }

    /// Frees the Population's Species (and their Organisms), its lists and innovations, and the Population itself.
    pub fn deinit(self: *Population, allocator: std.mem.Allocator) void {
        for (self.species.items) |s| s.deinit(allocator);
        self.species.deinit(allocator);
        self.organisms.deinit(allocator);
        for (self.innovations.items) |i| i.deinit(allocator);
        self.innovations.deinit(allocator);
        allocator.destroy(self);
    }

    /// Runs verification on all Genomes in this Population (Debugging).
    pub fn verify(self: *const Population) !bool {
        for (self.organisms.items) |o| _ = try o.genotype.verify();
        return true;
    }

    /// Atomically increments the Population's node id counter and returns the new id.
    pub fn getNextNodeId(self: *Population) i64 {
        return self.next_node_id.fetchAdd(1, .monotonic) + 1;
    }

    /// Atomically increments the Population's innovation number counter and returns the new number.
    pub fn getNextInnovationNumber(self: *Population) i64 {
        return self.next_innov_number.fetchAdd(1, .monotonic) + 1;
    }

    /// Stores the given Innovation in the Population.
    pub fn storeInnovation(self: *Population, allocator: std.mem.Allocator, io: std.Io, innovation: *Innovation) !void {
        try self.mutex.lock(io);
        defer self.mutex.unlock(io);
        try self.innovations.append(allocator, innovation);
    }

    /// Returns the Innovations stored in the Population (owned by it).
    pub fn getInnovations(self: *const Population) []*Innovation {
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
    pub fn spawn(self: *Population, allocator: std.mem.Allocator, rand: std.Random, g: *const Genome, opts: *const Options) !void {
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
        self.next_node_id = .init(try g.getLastNodeId() + 1);
        self.next_innov_number = .init(try g.getNextGeneInnovNum());
        _ = self.next_innov_number.fetchSub(1, .monotonic);

        try self.speciate(allocator, opts, self.organisms.items);
    }

    /// Check to see if the best Species died somehow. (This is undesirable) N.B. the mutated
    /// offspring of the best species may be added to other more compatible species and as result
    /// the best species from the previous generation will be removed, but their offspring will
    /// still be alive. Returns an error if the best Species died.
    pub fn checkBestSpeciesAlive(self: *const Population, best_species_id: i64, best_species_reproduced: bool) !void {
        var best_ok = false;
        var best_sp_max_fitness: f64 = 0;
        for (self.species.items) |curr_species| {
            neat_log.debug("POPULATION: {d} <> {d}\n", .{ curr_species.id, best_species_id });
            if (curr_species.id == best_species_id) {
                best_ok = true;
                best_sp_max_fitness = curr_species.max_fitness_ever;
            }
        }
        if (!best_ok and !best_species_reproduced) {
            neat_log.debug("best species died without offspring\n", .{});
            return error.BestSpeciesDiedWithoutOffspring;
        }
        neat_log.debug("POPULATION: The best survived species Id: {d}, max fitness ever: {d:.6}", .{ best_species_id, best_sp_max_fitness });
    }

    /// The plain text format of population files.
    pub const neat = struct {
        /// Reads a Population from `reader`: the Genomes in the plain text format, each between `genomestart <id>` and
        /// `genomeend <id>` lines, as written by `write` or `writeBySpecies`. Each Genome becomes an Organism (fitness
        /// 0, generation 1), the counters for new node ids and innovation numbers are moved past the ones in use, and
        /// the Organisms are then speciated using `opts`. Comment lines (`/* ...`) are logged at the info level.
        pub fn read(allocator: std.mem.Allocator, reader: *std.Io.Reader, opts: *const Options) !*Population {
            var self = try Population.rawInit(allocator);
            self.next_node_id = .init(0);
            self.next_innov_number = .init(0);
            errdefer self.deinitUnspeciated(allocator);

            while (try reader.takeDelimiter('\n')) |raw_line| {
                const line = std.mem.trimEnd(u8, raw_line, "\r");
                var split = std.mem.splitScalar(u8, line, ' ');
                const first = split.first();
                const rest = split.rest();
                if (split.next() == null) {
                    neat_log.debug("line: [{s}] can not be split when reading Population\n", .{line});
                    return error.MalformedPopulationFile;
                }

                if (std.mem.eql(u8, first, "genomestart")) {
                    const id = try std.fmt.parseInt(i64, rest, 10);
                    // `Genome.neat.read` consumes the lines up to and including `genomeend`
                    var new_genome = try Genome.neat.read(allocator, reader);
                    // the id comes from the `genomestart` line
                    new_genome.id = id;
                    const new_organism = Organism.init(allocator, 0, new_genome, 1) catch |err| {
                        new_genome.deinit(allocator);
                        return err;
                    };
                    self.organisms.append(allocator, new_organism) catch |err| {
                        new_organism.deinit(allocator);
                        return err;
                    };

                    // keep track of innovation and node number
                    const last_node_id = try new_genome.getLastNodeId();
                    if (self.next_node_id.raw < last_node_id) self.next_node_id = .init(last_node_id + 1);
                    const next_innov_num = try new_genome.getNextGeneInnovNum();
                    if (self.next_innov_number.raw < next_innov_num) self.next_innov_number = .init(next_innov_num);
                } else if (std.mem.eql(u8, first, "/*")) {
                    // read all comments and print them
                    neat_log.info("{s}", .{line});
                } else {
                    // any other line is outside of a genome
                    neat_log.debug("line: [{s}] is outside of a genome when reading Population\n", .{line});
                    return error.MalformedPopulationFile;
                }
            }

            try self.speciate(allocator, opts, self.organisms.items);
            return self;
        }

        /// Reads a Population in the plain text format from the file at `path` (see `read`).
        pub fn readFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8, opts: *const Options) !*Population {
            var file = try getReadableFile(io, path);
            defer file.close(io);
            var buffer: [4096]u8 = undefined;
            var reader = file.reader(io, &buffer);
            return read(allocator, &reader.interface, opts);
        }

        /// Writes the genomes of all the Organisms in this Population to `writer` in the plain text format.
        pub fn write(self: *Population, writer: *std.Io.Writer) std.Io.Writer.Error!void {
            for (self.organisms.items) |o| try Genome.neat.write(o.genotype, writer);
        }

        /// Writes this Population to `writer` Species by Species, in the plain text format. See `Species.neat.write`.
        pub fn writeBySpecies(self: *Population, allocator: std.mem.Allocator, writer: *std.Io.Writer) !void {
            for (self.species.items) |sp| try Species.neat.write(sp, allocator, writer);
        }
    };

    /// Frees a Population whose Organisms may not all belong to a Species yet (an error while reading it).
    fn deinitUnspeciated(self: *Population, allocator: std.mem.Allocator) void {
        for (self.organisms.items) |o| {
            const in_species = blk: {
                for (self.species.items) |sp| {
                    if (std.mem.indexOfScalar(*Organism, sp.organisms.items, o) != null) break :blk true;
                }
                break :blk false;
            };
            if (!in_species) o.deinit(allocator);
        }
        self.deinit(allocator);
    }

    /// Separates given Organisms into Species of this Population by checking compatibilities against a threshold.
    /// Any Organism that is not compatible with the first Organism in any existing Species becomes a new Species.
    pub fn speciate(self: *Population, allocator: std.mem.Allocator, opts: *const Options, organisms: []const *Organism) !void {
        if (organisms.len == 0) {
            neat_log.debug("no organisms to speciate from\n", .{});
            return error.NoOrganismsToSpeciateFrom;
        }

        // step through all given organisms and speciate them within population
        for (organisms) |curr_org| {
            if (self.species.items.len == 0) {
                // create the first species
                try createFirstSpecies(allocator, self, curr_org);
            } else {
                if (opts.compat_threshold == 0) {
                    neat_log.debug("compatibility threshold is set to ZERO; will not find any compatible species\n", .{});
                    return error.CompatibilityThresholdIsZero;
                }
                // for each organism, search for a species it is compatible with
                var done = false;
                var best_compatible: ?*Species = null;
                var best_compat_value = std.math.inf(f64);
                for (self.species.items) |curr_species| {
                    const comp_org = curr_species.firstOrganism();
                    // compare current organism with first organism in current species
                    if (comp_org) |co| {
                        // only a value below both the threshold and the best value so far matters, so the
                        // computation can stop once it reaches the lower of the two
                        // (not `@min`, which would ignore a NaN threshold)
                        const bound = if (best_compat_value < opts.compat_threshold) best_compat_value else opts.compat_threshold;
                        if (curr_org.genotype.compatabilityBelow(co.genotype, opts, bound)) |curr_compat| {
                            best_compatible = curr_species;
                            best_compat_value = curr_compat;
                            done = true;
                        }
                    }
                }
                if (best_compatible != null and done) {
                    neat_log.debug("POPULATION: Compatible species [{d}] found for baby organism [{d}]", .{ best_compatible.?.id, curr_org.genotype.id });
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
    pub fn purgeZeroOffspringSpecies(self: *Population, allocator: std.mem.Allocator, generation: usize) !void {
        // used to compute avg fitness over all Organisms
        var total: f64 = 0;
        const total_organisms: i64 = @intCast(self.organisms.items.len);

        // go through organisms, adding fitness to compute avg
        for (self.organisms.items) |o| total += o.fitness;

        // avg modified fitness amonst ALL organisms
        const overall_avg = total / @as(f64, @floatFromInt(total_organisms));
        neat_log.debug("POPULATION: Generation {d}: overall average fitness = {d:.3}, # of organisms: {d}, # of species: {d}\n", .{ generation, overall_avg, self.organisms.items.len, self.species.items.len });

        // compute expected number of offspring that can be used only when they accumulate above 1
        if (overall_avg != 0) {
            for (self.organisms.items) |o| o.expected_offspring = o.fitness / overall_avg;
        }

        // The fractional parts of expected offspring that can be used only when they accumulate above 1 for the purposes
        // of counting Offspring
        var skim: f64 = 0;
        // precision checking
        var total_expected: i64 = 0;
        for (self.species.items) |sp| {
            const offspring_count = try sp.countOffspring(skim);
            sp.expected_offspring = offspring_count.expected;
            skim = offspring_count.skim;
            total_expected += sp.expected_offspring;
        }
        neat_log.debug("POPULATION: Total expected offspring count: {d}", .{total_expected});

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
            if (best_species) |bs| bs.expected_offspring += 1;

            final_expected += 1;

            // If we still aren't at total, there is a problem. Note that this can happen if a stagnant Species
            // dominates the population and then gets killed off by its age. Then the whole population plummets in
            // fitness. If the average fitness is allowed to hit 0, then we no longer have an average we can use to
            // assign offspring.
            if (final_expected < total_organisms) {
                neat_log.debug("POPULATION: Population died !!! (expected/total) {d}/{d}", .{ final_expected, total_organisms });
                for (self.species.items) |sp| sp.expected_offspring = 0;
                if (best_species) |bs| bs.expected_offspring = total_organisms;
            }
        }
        // Remove stagnated species which can not produce any offspring
        var species_to_keep: std.ArrayList(*Species) = .empty;
        for (self.species.items) |sp| {
            if (sp.expected_offspring > 0) {
                try species_to_keep.append(allocator, sp);
            } else {
                var new_orgs: std.ArrayList(*Organism) = .empty;
                for (self.organisms.items) |o| {
                    if (o.species.id != sp.id) try new_orgs.append(allocator, o);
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
    pub fn deltaCoding(self: *Population, sorted_species: []const *Species, opts: *const Options) void {
        neat_log.debug("POPULATION: PERFORMING DELTA CODING TO FIX STAGNATION", .{});
        self.epoch_highest_last_changed = 0;
        const half_pop = opts.pop_size / 2;
        neat_log.debug("half_pop: [{d}] (pop_size - halfpop): [{d}]\n", .{ half_pop, opts.pop_size - half_pop });

        var curr_species = sorted_species[0];
        if (sorted_species.len > 1) {
            // Assign population to first two species
            curr_species.organisms.items[0].super_champ_offspring = half_pop;
            curr_species.expected_offspring = @intCast(half_pop);
            curr_species.age_of_last_improvement = curr_species.age;

            // process the 2nd species
            curr_species = sorted_species[1];
            // NOTE: PopSize can be odd. That's why we use subtraction below
            curr_species.organisms.items[0].super_champ_offspring = opts.pop_size - half_pop;
            curr_species.expected_offspring = @intCast(opts.pop_size - half_pop);
            curr_species.age_of_last_improvement = curr_species.age;
            // Get rid of all species after the first two
            for (2..sorted_species.len) |i| sorted_species[i].expected_offspring = 0;
        } else {
            curr_species.organisms.items[0].super_champ_offspring = opts.pop_size;
            curr_species.expected_offspring = @intCast(opts.pop_size);
            curr_species.age_of_last_improvement = curr_species.age;
        }
    }

    /// The system can take expected offspring away from an inferior Species and give them to a superior
    /// Species depending on the system parameter `babies_stolen` (when `babies_stolen` > 0).
    pub fn giveBabiesToTheBest(rand: std.Random, sorted_species: []const *Species, opts: *const Options) !void {
        // Babies taken from the bad species and given to the champs
        var stolen_babies: usize = 0;

        // Take away a constant number of expected offspring from the worst few species
        var i: i64 = @intCast(sorted_species.len - 1);
        while (i >= 0 and stolen_babies < opts.babies_stolen) : (i -= 1) {
            var curr_species = sorted_species[@intCast(i)];
            if (curr_species.age > 5 and curr_species.expected_offspring > 2) {
                if (curr_species.expected_offspring - 1 >= opts.babies_stolen - stolen_babies) {
                    // This species has enough to finish off the stolen pool
                    curr_species.expected_offspring -= @intCast(opts.babies_stolen - stolen_babies);
                    stolen_babies = opts.babies_stolen;
                } else {
                    // Not enough here to complete the pool of stolen
                    stolen_babies += @intCast(curr_species.expected_offspring - 1);
                    curr_species.expected_offspring = 1;
                }
            }
        }

        neat_log.debug("POPULATION: STOLEN BABIES: {d}\n", .{stolen_babies});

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
                curr_species.expected_offspring += @intCast(stolen_blocks[block_idx]);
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
                        curr_species.expected_offspring += @intCast(stolen_babies);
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
            const curr_species = sorted_species[0];
            curr_species.organisms.items[0].super_champ_offspring += stolen_babies;
            curr_species.expected_offspring += @intCast(stolen_babies);
        }
    }

    /// Purge all Organisms marked to be eliminated from this Population.
    pub fn purgeOrganisms(self: *Population, allocator: std.mem.Allocator) !void {
        // the kept organisms are compacted in place, in their order
        var kept: usize = 0;
        for (self.organisms.items) |org| {
            if (org.to_eliminate) {
                // Remove the organism from its Species
                try org.species.removeOrganism(allocator, org);
            } else {
                self.organisms.items[kept] = org;
                kept += 1;
            }
        }
        self.organisms.shrinkRetainingCapacity(kept);
    }

    /// Destroy and remove the old Generation of Organisms and Species.
    pub fn purgeOldGeneration(self: *Population, allocator: std.mem.Allocator) !void {
        for (self.organisms.items) |org| {
            // Remove the organism from its Species
            try org.species.removeOrganism(allocator, org);
        }

        // the list is refilled by `purgeOrAgeSpecies`, so its memory is kept
        self.organisms.clearRetainingCapacity();
    }

    /// Returns the number of Organisms in all the Species.
    fn speciesOrganismCount(self: *const Population) usize {
        var count: usize = 0;
        for (self.species.items) |sp| count += sp.organisms.items.len;
        return count;
    }

    /// Removes all empty Species and age the ones that survive.
    /// As this happens, create the master Organism list for the new Generation.
    pub fn purgeOrAgeSpecies(self: *Population, allocator: std.mem.Allocator) !void {
        var org_count: usize = 0;
        // the surviving species are compacted in place, in their order
        var kept: usize = 0;
        try self.organisms.ensureUnusedCapacity(allocator, self.speciesOrganismCount());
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
                    org.genotype.id = @intCast(org_count);
                    self.organisms.appendAssumeCapacity(org);
                    org_count += 1;
                }
                // keep this species
                self.species.items[kept] = curr_species;
                kept += 1;
            } else {
                neat_log.debug("POPULATION: >> Species [{d}] have not survived reproduction!", .{curr_species.id});
                // free the species
                curr_species.deinit(allocator);
            }
        }
        // Keep only survived species
        self.species.shrinkRetainingCapacity(kept);
        neat_log.debug("POPULATION: # of species survived: {d}, # of organisms survived: {d}\n", .{ self.species.items.len, self.organisms.items.len });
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
    var activators_prob = [_]f64{1};
    var options = Options{
        .node_activators = &activators,
        .node_activators_prob = &activators_prob,
        .compat_threshold = 0.5,
        .pop_size = 10,
    };
    var pop = try Population.initRandom(allocator, rand, in, out, nmax, false, link_prob, &options);
    defer pop.deinit(allocator);

    try std.testing.expectEqual(pop.organisms.items.len, options.pop_size);
    try std.testing.expectEqual(11, pop.next_node_id.load(.unordered));
    try std.testing.expectEqual(101, pop.next_innov_number.load(.unordered));
    try std.testing.expect(pop.species.items.len > 0);

    for (pop.organisms.items) |org| {
        try std.testing.expect(org.genotype.genes.len > 0);
        try std.testing.expect(org.genotype.nodes.len > 0);
        try std.testing.expect(org.genotype.traits.len > 0);
        // the phenotype is built lazily on first access
        try std.testing.expectEqual(try org.getPhenotype(allocator), org.genotype.phenotype.?);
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
    var activators_prob = [_]f64{1};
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
    try std.testing.expectEqual(1, pop.species.items.len);
}

// Regression test for audit bug #1: `block_idx` must advance for every eligible species, so the top three species
// receive 1/5, 1/5 and 1/10 of the stolen babies.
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
    var activators_prob = [_]f64{1};
    var options = Options{
        .node_activators = &activators,
        .node_activators_prob = &activators_prob,
        .compat_threshold = 0.5,
        .pop_size = 2,
    };

    // first create population
    var gen = try @import("genome.zig").buildTestGenome(allocator, 1);
    defer gen.deinit(allocator);
    var pop = try Population.init(allocator, rand, gen, &options);
    defer pop.deinit(allocator);

    // then verify created
    try std.testing.expect(try pop.verify());
}

test "Population.neat.write" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(std.testing.random_seed);
    var opts = Options{ .compat_threshold = 0.5, .pop_size = 10 };
    var gen = try @import("genome.zig").buildTestGenome(allocator, 1);
    defer gen.deinit(allocator);
    var pop = try Population.init(allocator, prng.random(), gen, &opts);
    defer pop.deinit(allocator);

    // every Organism's genome, in order
    var expected: std.Io.Writer.Allocating = .init(allocator);
    defer expected.deinit();
    for (pop.organisms.items) |o| try Genome.neat.write(o.genotype, &expected.writer);

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try Population.neat.write(pop, &out.writer);
    try std.testing.expectEqualStrings(expected.written(), out.written());
    try std.testing.expectEqual(pop.organisms.items.len, std.mem.count(u8, out.written(), "genomestart"));

    var failing: std.Io.Writer = .failing;
    try std.testing.expectError(error.WriteFailed, Population.neat.write(pop, &failing));
}

test "Population.neat.writeBySpecies" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(std.testing.random_seed);
    var opts = Options{ .compat_threshold = 0.5, .pop_size = 10 };
    var gen = try @import("genome.zig").buildTestGenome(allocator, 1);
    defer gen.deinit(allocator);
    var pop = try Population.init(allocator, prng.random(), gen, &opts);
    defer pop.deinit(allocator);

    // every Species in turn
    var expected: std.Io.Writer.Allocating = .init(allocator);
    defer expected.deinit();
    for (pop.species.items) |sp| try Species.neat.write(sp, allocator, &expected.writer);

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try Population.neat.writeBySpecies(pop, allocator, &out.writer);
    try std.testing.expectEqualStrings(expected.written(), out.written());
    try std.testing.expectEqual(pop.species.items.len, std.mem.count(u8, out.written(), "/* Species #"));
    try std.testing.expectEqual(pop.organisms.items.len, std.mem.count(u8, out.written(), "genomestart"));

    var failing: std.Io.Writer = .failing;
    try std.testing.expectError(error.WriteFailed, Population.neat.writeBySpecies(pop, allocator, &failing));
}

/// Two Genomes in the plain text format (nodes without activation names).
const test_pop_str =
    \\genomestart 1
    \\trait 1 0.1 0 0 0 0 0 0 0
    \\trait 2 0.2 0 0 0 0 0 0 0
    \\trait 3 0.3 0 0 0 0 0 0 0
    \\node 1 0 1 1
    \\node 2 0 1 1
    \\node 3 0 1 3
    \\node 4 0 0 2
    \\gene 1 1 4 1.5 false 1 0 true
    \\gene 2 2 4 2.5 false 2 0 true
    \\gene 3 3 4 3.5 false 3 0 true
    \\genomeend 1
    \\genomestart 2
    \\trait 1 0.1 0 0 0 0 0 0 0
    \\trait 2 0.2 0 0 0 0 0 0 0
    \\trait 3 0.3 0 0 0 0 0 0 0
    \\node 1 0 1 1
    \\node 2 0 1 1
    \\node 3 0 1 3
    \\node 4 0 0 2
    \\gene 1 1 4 1.5 false 1 0 true
    \\gene 2 2 4 2.5 false 2 0 true
    \\gene 3 3 4 3.5 false 3 0 true
    \\genomeend 2
    \\
;

/// `test_pop_str` as `Population.neat.write` writes it: the same, with each node's activation name.
const test_pop_str_written =
    \\genomestart 1
    \\trait 1 0.1 0 0 0 0 0 0 0
    \\trait 2 0.2 0 0 0 0 0 0 0
    \\trait 3 0.3 0 0 0 0 0 0 0
    \\node 1 0 1 1 sigmoid_steepened
    \\node 2 0 1 1 sigmoid_steepened
    \\node 3 0 1 3 sigmoid_steepened
    \\node 4 0 0 2 sigmoid_steepened
    \\gene 1 1 4 1.5 false 1 0 true
    \\gene 2 2 4 2.5 false 2 0 true
    \\gene 3 3 4 3.5 false 3 0 true
    \\genomeend 1
    \\genomestart 2
    \\trait 1 0.1 0 0 0 0 0 0 0
    \\trait 2 0.2 0 0 0 0 0 0 0
    \\trait 3 0.3 0 0 0 0 0 0 0
    \\node 1 0 1 1 sigmoid_steepened
    \\node 2 0 1 1 sigmoid_steepened
    \\node 3 0 1 3 sigmoid_steepened
    \\node 4 0 0 2 sigmoid_steepened
    \\gene 1 1 4 1.5 false 1 0 true
    \\gene 2 2 4 2.5 false 2 0 true
    \\gene 3 3 4 3.5 false 3 0 true
    \\genomeend 2
    \\
;

test "Population.neat.read" {
    const allocator = std.testing.allocator;
    var opts = Options{ .compat_threshold = 0.5 };
    var reader: std.Io.Reader = .fixed(test_pop_str);
    var pop = try Population.neat.read(allocator, &reader, &opts);
    defer pop.deinit(allocator);

    try std.testing.expectEqual(2, pop.organisms.items.len);
    try std.testing.expectEqual(1, pop.species.items.len);
    for (pop.organisms.items, 1..) |o, id| {
        try std.testing.expectEqual(@as(i64, @intCast(id)), o.genotype.id);
        try std.testing.expectEqual(0, o.fitness);
        try std.testing.expectEqual(1, o.generation);
        try std.testing.expectEqual(3, o.genotype.traits.len);
        try std.testing.expectEqual(4, o.genotype.nodes.len);
        try std.testing.expectEqual(3, o.genotype.genes.len);
    }
    // the counters are moved past the node ids and innovation numbers in use
    try std.testing.expectEqual(5, pop.next_node_id.load(.unordered));
    try std.testing.expectEqual(4, pop.next_innov_number.load(.unordered));
}

test "Population.neat.read error" {
    const allocator = std.testing.allocator;
    var opts = Options{ .compat_threshold = 0.5 };
    var failing: std.Io.Reader = .failing;
    try std.testing.expectError(error.ReadFailed, Population.neat.read(allocator, &failing, &opts));

    // a line which can't be split
    var unsplittable: std.Io.Reader = .fixed("genomestart\n");
    try std.testing.expectError(error.MalformedPopulationFile, Population.neat.read(allocator, &unsplittable, &opts));

    // a line outside of a genome
    var outside: std.Io.Reader = .fixed(test_pop_str ++ "trait 1 0.1 0 0 0 0 0 0 0\n");
    try std.testing.expectError(error.MalformedPopulationFile, Population.neat.read(allocator, &outside, &opts));

    // a malformed genome after a valid one (the first one's Organism is freed)
    var malformed: std.Io.Reader = .fixed(test_pop_str ++ "genomestart 3\nnode 1 0\ngenomeend 3\n");
    try std.testing.expectError(error.MalformedNodeInGenomeFile, Population.neat.read(allocator, &malformed, &opts));

    // no genomes to speciate
    var empty: std.Io.Reader = .fixed("");
    try std.testing.expectError(error.NoOrganismsToSpeciateFrom, Population.neat.read(allocator, &empty, &opts));

    // speciation fails after the first Species was made (the Organisms in no Species are freed)
    var zero_opts = Options{ .compat_threshold = 0 };
    var zero_threshold: std.Io.Reader = .fixed(test_pop_str);
    try std.testing.expectError(error.CompatibilityThresholdIsZero, Population.neat.read(allocator, &zero_threshold, &zero_opts));
}

test "Population.neat.read then write" {
    const allocator = std.testing.allocator;
    var opts = Options{ .compat_threshold = 0.5 };
    var reader: std.Io.Reader = .fixed(test_pop_str);
    var pop = try Population.neat.read(allocator, &reader, &opts);
    defer pop.deinit(allocator);

    // write it again and compare line by line (goNEAT compares only the first line)
    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try Population.neat.write(pop, &out.writer);
    var expected_lines = std.mem.splitScalar(u8, test_pop_str_written, '\n');
    var out_lines = std.mem.splitScalar(u8, out.written(), '\n');
    while (expected_lines.next()) |expected| {
        try std.testing.expectEqualStrings(expected, out_lines.next() orelse return error.TestUnexpectedResult);
    }
    try std.testing.expectEqual(null, out_lines.next());

    // and read what was written
    var written_reader: std.Io.Reader = .fixed(out.written());
    var read_back = try Population.neat.read(allocator, &written_reader, &opts);
    defer read_back.deinit(allocator);
    var out_again: std.Io.Writer.Allocating = .init(allocator);
    defer out_again.deinit();
    try Population.neat.write(read_back, &out_again.writer);
    try std.testing.expectEqualStrings(out.written(), out_again.written());
}

test "Population.neat.read then write error" {
    const allocator = std.testing.allocator;
    var opts = Options{ .compat_threshold = 0.5 };
    var reader: std.Io.Reader = .fixed(test_pop_str);
    var pop = try Population.neat.read(allocator, &reader, &opts);
    defer pop.deinit(allocator);

    var failing: std.Io.Writer = .failing;
    try std.testing.expectError(error.WriteFailed, Population.neat.write(pop, &failing));
}

test "Population.neat.read what writeBySpecies wrote" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(std.testing.random_seed);
    var opts = Options{ .compat_threshold = 0.5, .pop_size = 10 };
    var gen = try @import("genome.zig").buildTestGenome(allocator, 1);
    defer gen.deinit(allocator);
    var pop = try Population.init(allocator, prng.random(), gen, &opts);
    defer pop.deinit(allocator);

    // the Species comment lines are skipped
    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try Population.neat.writeBySpecies(pop, allocator, &out.writer);
    var reader: std.Io.Reader = .fixed(out.written());
    var read_back = try Population.neat.read(allocator, &reader, &opts);
    defer read_back.deinit(allocator);

    try std.testing.expectEqual(pop.organisms.items.len, read_back.organisms.items.len);
    try std.testing.expectEqual(pop.next_node_id.load(.unordered), read_back.next_node_id.load(.unordered));
    // the read Organisms are in Species order, with their genomes as written
    var expected: std.Io.Writer.Allocating = .init(allocator);
    defer expected.deinit();
    for (pop.species.items) |sp| {
        for (sp.organisms.items) |o| try Genome.neat.write(o.genotype, &expected.writer);
    }
    var written: std.Io.Writer.Allocating = .init(allocator);
    defer written.deinit();
    try Population.neat.write(read_back, &written.writer);
    try std.testing.expectEqualStrings(expected.written(), written.written());
}

test "Population.neat.readFile" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}/pops/test_pop", .{tmp.sub_path});
    defer allocator.free(path);
    try tmp.dir.createDirPath(io, "pops");
    try tmp.dir.writeFile(io, .{ .sub_path = "pops/test_pop", .data = test_pop_str });

    var opts = Options{ .compat_threshold = 0.5 };
    var pop = try Population.neat.readFile(allocator, io, path, &opts);
    defer pop.deinit(allocator);
    try std.testing.expectEqual(2, pop.organisms.items.len);
    try std.testing.expectEqual(1, pop.species.items.len);
}
