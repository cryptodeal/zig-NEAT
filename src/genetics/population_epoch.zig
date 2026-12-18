const std = @import("std");
const neat_log = @import("../log.zig");
const NodeActivationType = @import("../math/activations.zig").NodeActivationType;

const Options = @import("../opts.zig").Options;
const Genome = @import("genome.zig").Genome;
const Population = @import("population.zig").Population;
const Species = @import("species.zig").Species;
const Organism = @import("organism.zig").Organism;
// const logger = @constCast(opt.logger);

/// The offspring that one Species produced in a parallel reproduction cycle.
pub const ReproductionResult = struct {
    /// The number of offspring saved.
    babies_stored: usize = 0,
    /// The offspring created in the reproduction cycle.
    babies: ?[]*Organism = null,
    /// The Id of the Species used for reproduction.
    species_id: i64,

    /// Allocates a new ReproductionResult for the Species with id `id`, with no offspring. The caller owns it.
    pub fn init(allocator: std.mem.Allocator, id: i64) !*ReproductionResult {
        const self = try allocator.create(ReproductionResult);
        self.* = .{ .species_id = id };
        return self;
    }

    /// Frees the offspring slice (but not the offspring) and the ReproductionResult itself.
    pub fn deinit(self: *const ReproductionResult, allocator: std.mem.Allocator) void {
        if (self.babies) |babies| allocator.free(babies);
        allocator.destroy(self);
    }
};

/// The epoch executor that reproduces all the Species one after another, in a single thread.
pub const SequentialPopulationEpochExecutor = struct {
    /// Species sorted to have Species with the best fitness score first.
    sorted_species: std.ArrayList(*Species),
    /// Flag indicating whether the best species reproduced.
    best_species_reproduced: bool,
    /// The Id of the Species with the best fitness value.
    best_species_id: i64,

    /// Allocates a new SequentialPopulationEpochExecutor. The caller owns it.
    pub fn init(allocator: std.mem.Allocator) !*SequentialPopulationEpochExecutor {
        const self = try allocator.create(SequentialPopulationEpochExecutor);
        self.* = .{
            .sorted_species = .empty,
            .best_species_reproduced = false,
            .best_species_id = undefined,
        };
        return self;
    }

    /// Frees the sorted Species list and the executor itself.
    pub fn deinit(self: *SequentialPopulationEpochExecutor, allocator: std.mem.Allocator) void {
        self.sorted_species.deinit(allocator);
        allocator.destroy(self);
    }

    /// Moves the Population to its next generation: prepares it for reproduction, reproduces each Species, then removes
    /// the old generation (see `prepareForReproduction`, `reproduce` and `finalizeReproduction`).
    pub fn nextEpoch(self: *SequentialPopulationEpochExecutor, allocator: std.mem.Allocator, io: std.Io, rand: std.Random, opts: *Options, generation: usize, population: *Population) !void {
        try self.prepareForReproduction(allocator, rand, opts, generation, population);
        try self.reproduce(allocator, io, rand, opts, generation, population);
        try self.finalizeReproduction(allocator, opts, population);
        neat_log.debug("POPULATION: >>>>> Epoch {d} complete\n", .{generation});
    }

    /// Prepares the Population for reproduction: adjusts each Species' fitness, removes the Species that can't produce
    /// offspring, sorts the Species by fitness, applies delta coding if the Population has stagnated (or else gives
    /// babies to the best Species, if `babies_stolen` is set), and removes the Organisms marked for death.
    pub fn prepareForReproduction(self: *SequentialPopulationEpochExecutor, allocator: std.mem.Allocator, rand: std.Random, opts: *const Options, generation: usize, p: *Population) !void {
        // clear executor state from previous run
        self.sorted_species.clearRetainingCapacity();

        // Use Species' ages to modify the objective fitness of organisms in other words, make it more fair for younger
        // species, so they have a chance to take hold and also penalize stagnant species. Then adjust the fitness using
        // the species size to "share" fitness within a species. Then, within each Species, mark for death those below
        // survival_thresh * average
        for (p.species.items) |sp| sp.adjustFitness(opts);

        // find and remove species unable to produce offspring due to fitness stagnation
        try p.purgeZeroOffspringSpecies(allocator, generation);

        // stick species pointers into new Species list for sorting
        try self.sorted_species.ensureTotalCapacityPrecise(allocator, p.species.items.len);
        try self.sorted_species.resize(allocator, p.species.items.len);
        @memcpy(self.sorted_species.items, p.species.items);

        // Sort the Species by max original fitness of its first organism
        std.mem.sort(*Species, self.sorted_species.items, {}, speciesOrgSort);
        std.mem.reverse(*Species, self.sorted_species.items);

        var curr_species = self.sorted_species.items[0];
        // Used in debugging to see why (if) best species dies
        self.best_species_id = curr_species.id;

        if (neat_log.enabled(.debug)) {
            neat_log.debug("POPULATION: >> Sorted Species START <<", .{});
            for (self.sorted_species.items) |sp| {
                // Print out for Debugging/viewing what's going on
                neat_log.debug("POPULATION: >> Orig. fitness of Species {d} (Size {d}): {d:.6}, current fitness: {d:.6}, expected offspring: {d}, last improved {d} \n", .{ sp.id, sp.organisms.items.len, sp.organisms.items[0].og_fitness, sp.organisms.items[0].fitness, sp.expected_offspring, sp.age - sp.age_of_last_improvement });
            }
            neat_log.debug("POPULATION: >> Sorted Species END <<\n", .{});
        }

        // check for population-level stagnation
        curr_species.organisms.items[0].is_population_champion = true; // DEBUG marker of the best of pop
        if (curr_species.organisms.items[0].og_fitness > p.highest_fitness) {
            p.highest_fitness = curr_species.organisms.items[0].og_fitness;
            p.epoch_highest_last_changed = 0;
            neat_log.debug("POPULATION: NEW POPULATION RECORD FITNESS: {d:.6} of SPECIES with ID: {d}\n", .{ p.highest_fitness, self.best_species_id });
        } else {
            p.epoch_highest_last_changed += 1;
            neat_log.debug(" generations since last population fitness record: {d:.6}\n", .{p.highest_fitness});
        }
        // check for stagnation; if found, perform delta-coding
        if (p.epoch_highest_last_changed >= opts.dropoff_age + 5) {
            // Population stagnated - trying to fix it by delta coding
            p.deltaCoding(self.sorted_species.items, opts);
        } else if (opts.babies_stolen > 0) {
            // STOLEN BABIES: The system can take expected offspring away from worse species and give them
            // to superior species depending on the system parameter BabiesStolen (when BabiesStolen > 0)
            try Population.giveBabiesToTheBest(rand, self.sorted_species.items, opts);
        }
        // Kill off all Organisms marked for death. The remainder will be allowed to reproduce.
        try p.purgeOrganisms(allocator);
    }

    /// Reproduces each Species in turn and speciates the offspring into the Population. Returns
    /// `error.ReproductionPopSizeMismatch` if the number of offspring isn't `opts.pop_size`.
    pub fn reproduce(self: *SequentialPopulationEpochExecutor, allocator: std.mem.Allocator, io: std.Io, rand: std.Random, opts: *Options, generation: usize, p: *Population) !void {
        neat_log.debug("POPULATION: Start Sequential Reproduction Cycle >>>>>", .{});

        // Perform reproduction. Reproduction is done on a per-Species basis
        var offspring: std.ArrayList(*Organism) = try .initCapacity(allocator, opts.pop_size);
        defer offspring.deinit(allocator);

        for (p.species.items) |sp| {
            const rep_offspring = try sp.reproduce(allocator, io, rand, opts, generation, p, self.sorted_species.items);
            defer allocator.free(rep_offspring);
            if (sp.id == self.best_species_id) {
                // store flag if best species reproduced - it will be used to determine if best species
                // produced offspring before died
                self.best_species_reproduced = true;
            }
            // store offspring
            offspring.appendSliceAssumeCapacity(rep_offspring);
        }

        // sanity check - make sure that population size keep the same
        if (offspring.items.len != opts.pop_size) {
            neat_log.debug("progeny size after reproduction cycle dimished, expected: {d}, but got: {d}", .{ opts.pop_size, offspring.items.len });
            return error.ReproductionPopSizeMismatch;
        }

        try p.speciate(allocator, opts, offspring.items);

        neat_log.debug("POPULATION: >>>>> Reproduction Complete\n", .{});
    }

    /// Ends the reproduction cycle: removes the old generation's Organisms, removes the empty Species and ages the
    /// others, clears the generation's innovations, and checks that the best Species survived or reproduced.
    pub fn finalizeReproduction(self: *const SequentialPopulationEpochExecutor, allocator: std.mem.Allocator, _: *const Options, pop: *Population) !void {
        // Destroy and remove the old generation from the organisms and species
        try pop.purgeOldGeneration(allocator);

        // Removes all empty Species and age ones that survive.
        // As this happens, create master organism list for the new generation.
        try pop.purgeOrAgeSpecies(allocator);

        // Remove the innovations of the current generation
        for (pop.innovations.items) |innov| innov.deinit(allocator);
        pop.innovations.clearAndFree(allocator);

        // Check to see if the best species died somehow. We don't want this to happen!!!
        pop.checkBestSpeciesAlive(self.best_species_id, self.best_species_reproduced) catch |err| {
            // DEBUG: Checking the top organism's duplicate in the next gen
            // This prints the champ's child to the screen
            if (neat_log.enabled(.debug)) {
                for (pop.organisms.items) |org| {
                    if (org.is_population_champion_child) neat_log.debug("POPULATION: At end of reproduction cycle, the child of the pop champ is: {f}", .{org.genotype});
                }
            }
            return err;
        };
    }
};

/// The epoch executor that reproduces the Species concurrently, one task per Species.
pub const ParallelPopulationEpochExecutor = struct {
    /// The sequential executor used to prepare a Population for reproduction.
    sequential: *SequentialPopulationEpochExecutor,

    /// Allocates a new ParallelPopulationEpochExecutor. The caller owns it.
    pub fn init(allocator: std.mem.Allocator) !*ParallelPopulationEpochExecutor {
        const self = try allocator.create(ParallelPopulationEpochExecutor);
        self.* = .{ .sequential = undefined };
        return self;
    }

    /// Frees the executor.
    pub fn deinit(self: *const ParallelPopulationEpochExecutor, allocator: std.mem.Allocator) void {
        allocator.destroy(self);
    }

    /// Moves the Population to its next generation as `SequentialPopulationEpochExecutor.nextEpoch` does, but with the
    /// Species reproduced concurrently.
    pub fn nextEpoch(self: *ParallelPopulationEpochExecutor, allocator: std.mem.Allocator, io: std.Io, rand: std.Random, opts: *Options, generation: usize, population: *Population) !void {
        self.sequential = try .init(allocator);
        defer self.sequential.deinit(allocator);
        try self.sequential.prepareForReproduction(allocator, rand, opts, generation, population);

        // Do parallel reproduction
        try self.reproduce(allocator, io, rand, opts, generation, population);
        neat_log.debug("POPULATION: >>>>> Epoch {d} complete\n", .{generation});
        try self.sequential.finalizeReproduction(allocator, opts, population);
    }

    /// Reproduces the Species concurrently, each with its own PRNG seeded from `rand`, then speciates the offspring
    /// into the Population. Returns the first error of a worker, if any, and `error.ReproductionPopSizeMismatch` if the
    /// number of offspring isn't `opts.pop_size`.
    pub fn reproduce(self: *const ParallelPopulationEpochExecutor, allocator: std.mem.Allocator, io: std.Io, rand: std.Random, opts: *Options, generation: usize, pop: *Population) !void {
        neat_log.debug("POPULATION: Start Parallel Reproduction Cycle >>>>>\n", .{});

        // Perform reproduction. Reproduction is done on a per-Species basis
        const sp_num = pop.species.items.len;
        var ctx = try WorkerCtx.init(allocator, sp_num);
        defer ctx.deinit(allocator);

        // std.Random is not thread safe, so each worker gets its own PRNG seeded from the shared one.
        const seeds = try allocator.alloc(u64, sp_num);
        defer allocator.free(seeds);
        for (seeds) |*seed| seed.* = rand.int(u64);

        var group: std.Io.Group = .init;
        for (pop.species.items, 0..) |species, i| {
            group.concurrent(io, parallelExecutorWorkerFn, .{ allocator, io, seeds[i], ctx, species, opts, generation, pop, self.sequential.sorted_species.items, i }) catch {
                // concurrency unavailable, fallback to async
                group.async(io, parallelExecutorWorkerFn, .{ allocator, io, seeds[i], ctx, species, opts, generation, pop, self.sequential.sorted_species.items, i });
            };
        }
        try group.await(io);

        // propagate the first worker error
        if (ctx.err) |err| {
            for (ctx.res) |res| {
                if (res.babies) |babies| for (babies) |baby| baby.deinit(allocator);
            }
            return err;
        }

        // read reproduction results, instantiate progeny and speciate over population
        var babies: std.ArrayList(*Organism) = .empty;
        defer babies.deinit(allocator);
        for (ctx.res) |res| {
            if (res.babies) |bbs| {
                if (res.species_id == self.sequential.best_species_id and bbs.len > 0) {
                    // store flag if best species reproduced - it will be used to determine if best species
                    // produced offspring before died
                    self.sequential.best_species_reproduced = true;
                }
                for (bbs) |baby| try babies.append(allocator, baby);
            }
        }

        // sanity check - make sure that population size keep the same
        if (babies.items.len != opts.pop_size) {
            neat_log.debug("progeny size after reproduction cycle dimished, expected: [{d}], but got: [{d}]\n", .{ opts.pop_size, babies.items.len });
            return error.ReproductionPopSizeMismatch;
        }

        // speciate fresh progeny
        try pop.speciate(allocator, opts, babies.items);

        neat_log.debug("POPULATION: >>>>> Reproduction Complete\n", .{});
    }
};

/// The state shared by the workers of a parallel reproduction cycle.
pub const WorkerCtx = struct {
    /// Mutex used to synchronize access to `res` field.
    mu: std.Io.Mutex = .init,
    /// Slice of reproduction results (item per species).
    res: []*ReproductionResult,
    /// The first error returned by a worker, if any.
    err: ?anyerror = null,

    /// Allocates a new WorkerCtx with `count` empty reproduction results. The caller owns it.
    pub fn init(allocator: std.mem.Allocator, count: usize) !*WorkerCtx {
        const self = try allocator.create(WorkerCtx);
        errdefer allocator.destroy(self);
        const res = try allocator.alloc(*ReproductionResult, count);
        errdefer allocator.free(res);
        for (res) |*r| r.* = try ReproductionResult.init(allocator, 0);
        self.* = .{ .res = res };
        return self;
    }

    /// Frees the reproduction results and the WorkerCtx itself.
    pub fn deinit(self: *const WorkerCtx, allocator: std.mem.Allocator) void {
        for (self.res) |res| res.deinit(allocator);
        allocator.free(self.res);
        allocator.destroy(self);
    }
};

fn parallelExecutorWorkerFn(allocator: std.mem.Allocator, io: std.Io, seed: u64, ctx: *WorkerCtx, species: *Species, opts: *Options, generation: usize, pop: *Population, sorted_species: []*Species, idx: usize) std.Io.Cancelable!void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    const res = species.reproduce(allocator, io, rand, opts, generation, pop, sorted_species) catch |err| {
        try ctx.mu.lock(io);
        defer ctx.mu.unlock(io);
        if (ctx.err == null) ctx.err = err;
        return;
    };
    try ctx.mu.lock(io);
    defer ctx.mu.unlock(io);
    ctx.res[idx].babies = res;
    ctx.res[idx].species_id = species.id;
}

/// Returns true if Species `a` sorts before `b`: its best Organism has a lower original fitness or, on a tie, it is
/// older. Used to sort the Species by fitness, ascending.
pub fn speciesOrgSort(_: void, a: *const Species, b: *const Species) bool {
    const org1 = a.organisms.items[0];
    const org2 = b.organisms.items[0];
    if (org1.og_fitness < org2.og_fitness) {
        // try to promote most fit species
        return true; // Lower fitness is less
    } else if (org1.og_fitness == org2.og_fitness) {
        // try to promote younger species
        return a.age > b.age; // Higher Age is Less
    }
    return false;
}

fn sequentialExecutorNextEpoch(allocator: std.mem.Allocator, io: std.Io, rand: std.Random, pop: *Population, opts: *Options) !bool {
    var executor = try SequentialPopulationEpochExecutor.init(allocator);
    defer executor.deinit(allocator);
    var i: usize = 0;
    while (i < 100) : (i += 1) {
        executor.nextEpoch(allocator, io, rand, opts, i, pop) catch {
            return false;
        };
    }
    return true;
}

fn parallelExecutorNextEpoch(allocator: std.mem.Allocator, io: std.Io, rand: std.Random, pop: *Population, opts: *Options) !bool {
    var executor = try ParallelPopulationEpochExecutor.init(allocator);
    defer executor.deinit(allocator);
    var i: usize = 0;
    while (i < 100) : (i += 1) {
        executor.nextEpoch(allocator, io, rand, opts, i, pop) catch {
            return false;
        };
    }
    return true;
}

test "SequentialPopulationEpochExecutor next epoch" {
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
    var opts = Options{
        .node_activators = &activators,
        .node_activators_prob = &activators_prob,
        .compat_threshold = 0.5,
        .dropoff_age = 1,
        .pop_size = 30,
        .babies_stolen = 10,
        .recur_only_prob = 0.2,
    };

    var gen = try Genome.initRand(allocator, rand, 1, in, out, n, nmax, false, link_prob, &opts);
    defer gen.deinit(allocator);
    var pop = try Population.init(allocator, rand, gen, &opts);
    defer pop.deinit(allocator);

    const res = try sequentialExecutorNextEpoch(allocator, std.testing.io, rand, pop, &opts);
    try std.testing.expect(res);
}

test "ParallelPopulationEpochExecutor next epoch" {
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
    var opts = Options{
        .node_activators = &activators,
        .node_activators_prob = &activators_prob,
        .compat_threshold = 0.5,
        .dropoff_age = 1,
        .pop_size = 30,
        .babies_stolen = 10,
        .recur_only_prob = 0.2,
    };

    const gen = try Genome.initRand(allocator, rand, 1, in, out, n, nmax, false, link_prob, &opts);
    defer gen.deinit(allocator);
    var pop = try Population.init(allocator, rand, gen, &opts);
    defer pop.deinit(allocator);

    const res = try parallelExecutorNextEpoch(allocator, std.testing.io, rand, pop, &opts);
    try std.testing.expect(res);
}

// Regression test for audit bug #2: species must be ordered by the original (unadjusted)
// fitness of their best organism, with the older species sorting lower on ties.
test "speciesOrgSort uses og_fitness and age tie-break (regression #2)" {
    const allocator = std.testing.allocator;
    const buildTestSpeciesWithOrganisms = @import("species.zig").buildTestSpeciesWithOrganisms;
    const a = try buildTestSpeciesWithOrganisms(allocator, 1);
    defer a.deinit(allocator);
    const b = try buildTestSpeciesWithOrganisms(allocator, 2);
    defer b.deinit(allocator);

    // adjusted fitness says a > b, original fitness says a < b
    a.organisms.items[0].fitness = 100;
    a.organisms.items[0].og_fitness = 1;
    b.organisms.items[0].fitness = 1;
    b.organisms.items[0].og_fitness = 100;
    try std.testing.expect(speciesOrgSort({}, a, b));
    try std.testing.expect(!speciesOrgSort({}, b, a));

    // equal original fitness: the older species is "less"
    b.organisms.items[0].og_fitness = 1;
    a.age = 10;
    b.age = 2;
    try std.testing.expect(speciesOrgSort({}, a, b));
    try std.testing.expect(!speciesOrgSort({}, b, a));
}
