//! Implementation of the coevolution strategy SAFE (solution and fitness evolution) implementing commensalistic
//! coevolution of the two populations: population of agents-solvers and population of candidates in objective function.

const std = @import("std");
const zig_neat = @import("zigNEAT");
const neat_log = zig_neat.log;
const common = @import("common.zig");
const env = @import("environment.zig");
const stores = @import("maze_data_store.zig");
const ns = @import("maze_ns.zig");

const getWritableFile = zig_neat.utils.getWritableFile;
const mazeSimulationEvaluate = common.mazeSimulationEvaluate;
const adjustSpeciesNumber = common.adjustSpeciesNumber;
const shouldDumpPopulation = common.shouldDumpPopulation;
const dumpPopulation = common.dumpPopulation;
const printWinnerActivationDepth = common.printWinnerActivationDepth;
const dumpWinnerGenome = common.dumpWinnerGenome;
const Environment = env.Environment;
const Point = env.Point;
const MazeSimResults = common.MazeSimResults;
const AgentRecord = stores.AgentRecord;
const RecordStore = stores.RecordStore;
const NoveltyItem = zig_neat.ns.NoveltyItem;
const NoveltyArchive = zig_neat.ns.NoveltyArchive;
const NoveltyArchiveOptions = zig_neat.ns.NoveltyArchiveOptions;
const Trial = zig_neat.experiment.Trial;
const Generation = zig_neat.experiment.Generation;
const Organism = zig_neat.genetics.Organism;
const Population = zig_neat.genetics.Population;
const Genome = zig_neat.genetics.Genome;
const Options = zig_neat.Options;

const archive_thresh = ns.archive_thresh;
const novelty_metric = ns.novelty_metric;

/// The candidate into objective function: the coefficients applied to the distance to exit and to the novelty score.
pub const ObjFunctionCandidate = struct {
    /// The coefficients applied to the distance to exit and to the novelty score, in that order.
    coefficients: [2]f64,

    /// Applies the SAFE method to calculate the solver organism's fitness.
    pub fn evaluateFitness(self: ObjFunctionCandidate, solver_org: *const Organism) f64 {
        const item = noveltyItemOf(solver_org);
        const d = item.fitness; // the distance to exit
        return self.coefficients[0] * d + self.coefficients[1] * item.novelty;
    }

    /// Writes the coefficients as `[a, b]`, with 5 decimal places.
    pub fn format(self: ObjFunctionCandidate, writer: *std.Io.Writer) std.Io.Writer.Error!void {
        try writer.print("[{d:.5}, {d:.5}]", .{ self.coefficients[0], self.coefficients[1] });
    }
};

/// Formats an optional candidate: its coefficients, or `<nil>` when there is none.
fn fmtCandidate(c: ?ObjFunctionCandidate) std.fmt.Alt(?ObjFunctionCandidate, formatOptionalCandidate) {
    return .{ .data = c };
}

fn formatOptionalCandidate(c: ?ObjFunctionCandidate, writer: *std.Io.Writer) std.Io.Writer.Error!void {
    if (c) |candidate| return candidate.format(writer);
    try writer.writeAll("<nil>");
}

fn noveltyItemOf(org: *const Organism) *NoveltyItem {
    return @as(*NoveltyItem, @ptrCast(@alignCast(org.data.?)));
}

/// Evaluates the fitness of the solver organism using the provided candidates into objective function and
/// returns the maximal found fitness value and the best objective function candidate.
pub fn evaluateSolverFitness(solver_org: *const Organism, candidates: []const ObjFunctionCandidate) struct { fitness: f64, best: ?ObjFunctionCandidate } {
    var max_fitness: f64 = 0;
    var best: ?ObjFunctionCandidate = null;
    for (candidates) |obj_func| {
        const fitness = obj_func.evaluateFitness(solver_org);
        if (fitness > max_fitness) {
            max_fitness = fitness;
            best = obj_func;
        }
    }
    return .{ .fitness = max_fitness, .best = best };
}

/// Manages the evolution of the population of candidates into objective functions.
const ObjFuncEvolutionManager = struct {
    /// The configuration options.
    opts: *Options,
    /// The seed genome for the objective function population.
    start_genome: *Genome,
    /// The novelty archive for objective functions. It lives as long as the evaluator, across all trials.
    archive: *NoveltyArchive,
    /// The population of candidates into objective functions.
    ///
    /// NOTE: this population never runs an epoch. It is spawned from `start_genome` when a trial starts, and each
    /// generation only re-scores its candidates (their novelty, in `generationEvaluate`) and uses them to score the
    /// solvers. No reproduction or mutation happens, so the candidates' coefficients stay those of the spawned
    /// population for the whole trial. This is deliberate, not a bug.
    // This matches goNEAT_NS, whose population of candidates also never runs an epoch; it is kept deliberately and is
    // not a porting bug.
    population: ?*Population = null,
    /// The best objective function candidate by fitness.
    best_fitness_obj_function: ?ObjFunctionCandidate = null,
};

/// Creates maze solving agents using the SAFE commensalistic coevolution method.
pub const MazeSafeEvaluator = struct {
    /// The routine to manage evolution of population of candidates into objective functions.
    obj_func_evolution: ObjFuncEvolutionManager,
    /// The output path to store execution results.
    output_path: []const u8,
    /// The maze environment each agent is simulated in a copy of.
    maze_env: *Environment,
    /// The target number of species to be maintained.
    num_species_target: usize,
    /// The number of epochs between adjustments of the species compatibility threshold.
    compat_adjust_freq: usize,
    /// The random number generator used to spawn the objective function population. A `TrialRunObserver` gets no
    /// `std.Random`, so it is supplied here.
    // goNEAT_NS uses the global `rand` instead.
    rand: std.Random,

    /// The simulation results of the current trial, set by `trialRunStarted`.
    trial_sim: ?*MazeSimResults = null,
    /// The best objective function candidate for each solver organism, by genome ID (null if none scored it above 0).
    obj_func_by_org_id: std.AutoHashMapUnmanaged(i64, ?ObjFunctionCandidate) = .empty,

    /// Initializes the evaluator. `obj_func_genome` and `obj_func_opts` stay owned by the caller.
    pub fn init(allocator: std.mem.Allocator, rand: std.Random, out: []const u8, maze_env: *Environment, obj_func_genome: *Genome, obj_func_opts: *Options, num_species_target: usize, compat_adjust_freq: usize) !MazeSafeEvaluator {
        const opts = try NoveltyArchiveOptions.init(allocator);
        errdefer opts.deinit(allocator);
        const archive = try NoveltyArchive.init(allocator, archive_thresh, novelty_metric, opts);
        return .{
            .obj_func_evolution = .{
                .opts = obj_func_opts,
                .start_genome = obj_func_genome,
                .archive = archive,
            },
            .output_path = out,
            .maze_env = maze_env,
            .num_species_target = num_species_target,
            .compat_adjust_freq = compat_adjust_freq,
            .rand = rand,
        };
    }

    /// Frees the objective function population and archive, the candidate map and the current trial's simulation
    /// results.
    pub fn deinit(self: *MazeSafeEvaluator, allocator: std.mem.Allocator) void {
        self.freeObjFuncPopulation(allocator);
        self.obj_func_evolution.archive.deinit(allocator);
        self.obj_func_by_org_id.deinit(allocator);
        if (self.trial_sim) |ts| ts.deinit(allocator);
    }

    fn freeObjFuncPopulation(self: *MazeSafeEvaluator, allocator: std.mem.Allocator) void {
        if (self.obj_func_evolution.population) |pop| pop.deinit(allocator);
        self.obj_func_evolution.population = null;
    }

    fn spawnObjFuncPopulation(self: *MazeSafeEvaluator, allocator: std.mem.Allocator) void {
        self.freeObjFuncPopulation(allocator);

        neat_log.info("\n>>>>> Spawning new population of objective function candidates ", .{});
        const pop = Population.init(allocator, self.rand, self.obj_func_evolution.start_genome, self.obj_func_evolution.opts) catch {
            neat_log.info("Failed to spawn new population of objective function candidates from start genome", .{});
            return;
        };
        neat_log.info("OK <<<<<", .{});
        neat_log.info(">>>>> Verifying spawned population of objective function candidates ", .{});
        _ = pop.verify() catch {
            neat_log.err("\n!!!!! Population verification failed !!!!!", .{});
            pop.deinit(allocator);
            return;
        };
        neat_log.info("OK <<<<<", .{});
        self.obj_func_evolution.population = pop;
    }

    /// Creates the trial's simulation results and spawns a new population of objective function candidates. Errors are
    /// logged.
    pub fn trialRunStarted(self: *MazeSafeEvaluator, allocator: std.mem.Allocator, _: std.Io, trial: *const Trial) void {
        const opts = NoveltyArchiveOptions.init(allocator) catch |err| {
            neat_log.err("Failed to initialize novelty archive options: {any}", .{err});
            return;
        };
        opts.knn_novelty_score = 10;
        const record_store = RecordStore.init(allocator) catch |err| {
            neat_log.err("Failed to initialize record store: {any}", .{err});
            opts.deinit(allocator);
            return;
        };
        const archive = NoveltyArchive.init(allocator, archive_thresh, novelty_metric, opts) catch |err| {
            neat_log.err("Failed to initialize novelty archive: {any}", .{err});
            opts.deinit(allocator);
            record_store.deinit(allocator);
            return;
        };
        if (self.trial_sim) |ts| ts.deinit(allocator);
        self.trial_sim = MazeSimResults.init(allocator, record_store, archive, @as(usize, @intCast(trial.id))) catch |err| {
            neat_log.err("Failed to initialize maze simulation results: {any}", .{err});
            record_store.deinit(allocator);
            archive.deinit(allocator);
            self.trial_sim = null;
            return;
        };
        // initialize map with objective function candidates
        self.obj_func_by_org_id.clearRetainingCapacity();

        // spawn new population of objective function candidates
        self.spawnObjFuncPopulation(allocator);
    }

    /// Writes the trial's agent records and novelty archive points to its output directory, then frees its simulation
    /// results. Errors are logged.
    pub fn trialRunFinished(self: *MazeSafeEvaluator, allocator: std.mem.Allocator, io: std.Io, _: *const Trial) void {
        // the last epoch executed
        self.storeRecorded(io) catch |err| {
            neat_log.err("Failed to store recorded data: {any}", .{err});
        };
        if (self.trial_sim) |ts| ts.deinit(allocator);
        self.trial_sim = null;
    }

    /// Does nothing.
    pub fn epochEvaluated(_: *const MazeSafeEvaluator, _: *const Trial, _: *const Generation) void {}

    /// Evaluates every solver in the maze, scoring it with the objective function candidates, records the best one that
    /// found the exit as the epoch's champion, fills the epoch's statistics and dumps the population and the winner
    /// when due. If the epoch isn't solved and isn't the last, the novelty archive is updated, the solvers and the
    /// candidates are scored for the next epoch, and the compatibility threshold is adjusted toward the species target.
    pub fn generationEvaluate(self: *MazeSafeEvaluator, allocator: std.mem.Allocator, io: std.Io, rand: std.Random, opts: *Options, pop: *Population, epoch: *Generation) !void {
        // check that population of candidates for objective function exists
        const obj_func_pop = self.obj_func_evolution.population orelse {
            neat_log.err("no population of candidates for objective function found in every generation", .{});
            return error.NoObjectiveFunctionPopulation;
        };
        const trial_sim = self.trial_sim orelse return error.TrialNotStarted;

        // evaluate each organism on a test
        for (pop.organisms.items) |org| {
            const res = try self.solverEvaluate(allocator, org, pop, epoch);
            // store fitness based on objective proximity for statistical purposes
            if (org.data == null) {
                neat_log.err("Novelty point not found for organism: {f}", .{org});
                org.fitness = 0.0;
            } else {
                org.fitness = noveltyItemOf(org).fitness;
            }

            if (res and (epoch.champion == null or org.fitness > epoch.champion.?.fitness)) {
                epoch.solved = true;
                epoch.winner_nodes = org.genotype.nodes.len;
                epoch.winner_genes = @as(usize, @intCast(org.genotype.extrons()));
                epoch.winner_evals = trial_sim.individuals_counter;
                epoch.champion = org;
            }
        }

        // Fill statistics about current epoch
        try epoch.fillPopulationStatistics(allocator, pop);

        // Only print to file every print_every generation
        if (shouldDumpPopulation(opts, epoch)) try dumpPopulation(allocator, io, self.output_path, pop, epoch);

        if (epoch.solved) {
            // print winner organism
            const org: *Organism = epoch.champion.?;
            printWinnerActivationDepth(allocator, rand, epoch);

            // print the objective function candidate coefficients
            if (self.obj_func_by_org_id.get(org.genotype.id)) |obj_func| {
                neat_log.info("\nThe solver's objective function: {f}\n", .{fmtCandidate(obj_func)});
            } else {
                neat_log.err("The solver's objective function not found!!!!", .{});
            }

            // dump the winner's genome
            dumpWinnerGenome(allocator, io, "maze_safe_winner", self.output_path, epoch);
        } else if (epoch.id < opts.num_generations - 1) {
            // adjust archive settings
            trial_sim.archive.endOfGeneration();
            // evaluate solvers fitness scores for the next epoch
            self.evaluateSolvers(allocator, pop, obj_func_pop) catch |err| {
                neat_log.err("Failed to evaluate solvers population fitness scores", .{});
                return err;
            };
            const species_count = pop.species.items.len;

            // adjust species count by keeping it constant
            try adjustSpeciesNumber(species_count, epoch.id, self.compat_adjust_freq, self.num_species_target, opts);

            // evaluate fitness of candidates for objective functions for the next epoch; the population itself
            // is not advanced with an epoch (see `ObjFuncEvolutionManager.population`)
            try self.obj_func_evolution.archive.evaluatePopulationNovelty(allocator, obj_func_pop, true);

            neat_log.info("{d} species -> {d} organisms [compatibility threshold: {d:.1}, target: {d}]\n", .{ species_count, pop.organisms.items.len, opts.compat_threshold, self.num_species_target });
            neat_log.info("Best objective function candidate: {f}", .{fmtCandidate(self.obj_func_evolution.best_fitness_obj_function)});
        }
    }

    /// Evaluates the population of solvers using the provided population of candidates for objective function.
    fn evaluateSolvers(self: *MazeSafeEvaluator, allocator: std.mem.Allocator, solvers_pop: *const Population, obj_func_pop: *Population) !void {
        // evaluate candidates for objective functions
        var functions: std.ArrayList(ObjFunctionCandidate) = try .initCapacity(allocator, obj_func_pop.organisms.items.len);
        defer functions.deinit(allocator);
        for (obj_func_pop.organisms.items) |org| {
            const obj_f = self.objFuncEvaluate(allocator, org, obj_func_pop) catch |err| {
                neat_log.err("Failed to evaluate objective function", .{});
                return err;
            };
            functions.appendAssumeCapacity(obj_f);
        }

        // evaluate fitness of the solvers using candidates for objective functions
        var max_fitness: f64 = 0;
        for (solvers_pop.organisms.items) |org| {
            if (org.data == null) {
                neat_log.err("Skipping evaluation of solver organism without Novely Score", .{});
                continue;
            }
            const res = evaluateSolverFitness(org, functions.items);
            org.fitness = res.fitness;
            try self.obj_func_by_org_id.put(allocator, org.genotype.id, res.best);
            if (res.fitness > max_fitness) {
                max_fitness = res.fitness;
                self.obj_func_evolution.best_fitness_obj_function = res.best;
            }
        }
    }

    fn objFuncEvaluate(self: *MazeSafeEvaluator, allocator: std.mem.Allocator, org: *Organism, pop: *Population) !ObjFunctionCandidate {
        // get Organism phenotype's network depth
        const phenotype = try org.getPhenotype(allocator);
        const net_depth = try phenotype.maxActivationDepthCapped(0); // The max depth of the network to be activated
        neat_log.debug("Objective function candidate's Network depth: {d} for organism: {d}\n", .{ net_depth, org.genotype.id });
        if (net_depth == 0) {
            neat_log.debug("ALERT: Objective function candidate's Network depth is ZERO for Genome: {f}", .{org.genotype});
        }

        var inputs = [_]f64{0.5};
        phenotype.loadSensors(&inputs);
        _ = phenotype.forwardSteps(allocator, net_depth) catch |err| {
            if (err != error.ErrNetExceededMaxActivationAttempts) {
                neat_log.err("Failed to activate network of objective function candidate: {any}", .{err});
                return err;
            }
        };
        const n_item = try NoveltyItem.init(allocator);
        errdefer n_item.deinit(allocator);
        n_item.individual_id = @as(u64, @intCast(org.genotype.id));
        try n_item.data.append(allocator, phenotype.outputs[0].activation);
        try n_item.data.append(allocator, phenotype.outputs[1].activation);
        // the objective functions' archive owns the item from now on
        try self.obj_func_evolution.archive.encountered_items.append(allocator, n_item);

        // evaluate Novelty score of the organism
        org.data = n_item;
        try self.obj_func_evolution.archive.evaluateIndividualNovelty(allocator, org, pop, false);

        return .{ .coefficients = .{ phenotype.outputs[0].activation, phenotype.outputs[1].activation } };
    }

    /// Evaluates individual maze solver organism against maze environment and returns true if organism was able to
    /// solve maze by navigating to exit.
    fn solverEvaluate(self: *MazeSafeEvaluator, allocator: std.mem.Allocator, org: *Organism, pop: *Population, epoch: *const Generation) !bool {
        const trial_sim = self.trial_sim.?;
        // create record to store simulation results for organism
        const record = try AgentRecord.init(allocator);
        errdefer record.deinit(allocator);
        record.generation = epoch.id;
        record.agent_id = trial_sim.individuals_counter;
        record.species_id = @as(usize, @intCast(org.species.id));
        record.species_age = @as(usize, @intCast(org.species.age));

        // evaluate individual organism and get novelty point
        const eval_res = mazeSimulationEvaluate(allocator, self.maze_env, org, record, null) catch |err| {
            if (err == error.OutputIsNaN or err == error.NetworkDisconnected) {
                // corrupted genome, but OK to continue evolutionary process
                record.deinit(allocator);
                return false;
            }
            return err;
        };
        var n_item = eval_res.item;
        const solved = eval_res.exit_found;
        try trial_sim.archive.encountered_items.append(allocator, n_item); // the trial's archive owns the item

        n_item.individual_id = @as(u64, @intCast(org.genotype.id));
        org.data = n_item; // store novelty item within organism data
        org.is_winner = solved; // store if maze was solved
        org.error_value = 1 - n_item.fitness; // error value consider how far  we are from exit normalized to (0;1] range

        // calculate novelty of new individual within archive of known novel items
        if (!solved) {
            try trial_sim.archive.evaluateIndividualNovelty(allocator, org, pop, false);
            record.novelty = n_item.novelty; // put it to the record
        } else {
            // solution found - set to maximal possible value
            record.novelty = std.math.floatMax(f64);

            // run simulation to store solver path
            var path_points: std.ArrayList(*Point) = try .initCapacity(allocator, self.maze_env.time_steps);
            var tmp_res = mazeSimulationEvaluate(allocator, self.maze_env, org, null, &path_points) catch |err| {
                neat_log.err("Solver's path simulation failed: {any}\n", .{err});
                for (path_points.items) |p| p.deinit(allocator);
                path_points.deinit(allocator);
                return err;
            };
            tmp_res.item.deinit(allocator);
            for (trial_sim.records.solver_path_points.items) |p| {
                p.deinit(allocator);
            }
            trial_sim.records.solver_path_points.deinit(allocator);
            trial_sim.records.solver_path_points = path_points;
        }

        // add record
        try trial_sim.records.records.append(allocator, record);

        // increment tested unique individuals counter
        trial_sim.individuals_counter += 1;

        // update fittest organisms list
        try trial_sim.archive.updateFittestWithOrganism(allocator, org);
        return solved;
    }

    fn storeRecorded(self: *const MazeSafeEvaluator, io: std.Io) !void {
        const trial_sim = self.trial_sim orelse return;
        // store recorded agents' performance
        var buf: [512]u8 = undefined;
        var path: std.ArrayListUnmanaged(u8) = .initBuffer(&buf);
        path.printAssumeCapacity("{s}/{d}/record.dat", .{ self.output_path, trial_sim.trial_id });
        var output_file = try getWritableFile(io, path.items);
        defer output_file.close(io);
        var writer_buf: [4096]u8 = undefined;
        var writer = output_file.writer(io, &writer_buf);
        try trial_sim.records.write(&writer.interface);
        try writer.flush();
        path.clearRetainingCapacity();

        // print collected novelty points from archive
        path.printAssumeCapacity("{s}/{d}/novelty_archive_points.json", .{ self.output_path, trial_sim.trial_id });
        try NoveltyArchive.json.writeNoveltyPointsFile(trial_sim.archive, io, path.items);
        path.clearRetainingCapacity();

        // print novelty points with maximal fitness
        path.printAssumeCapacity("{s}/{d}/fittest_novelty_archive_points.json", .{ self.output_path, trial_sim.trial_id });
        try NoveltyArchive.json.writeFittestFile(trial_sim.archive, io, path.items);
    }
};

/// Creates a solver organism whose novelty item holds the given distance to exit (as fitness) and novelty.
fn testSolverOrganism(allocator: std.mem.Allocator, item: *NoveltyItem, distance: f64, novelty: f64) !*Organism {
    const genome = try Genome.init(allocator, 1, try allocator.alloc(*zig_neat.Trait, 0), try allocator.alloc(*zig_neat.network.NNode, 0), try allocator.alloc(*zig_neat.genetics.Gene, 0));
    errdefer genome.deinit(allocator);
    const org = try Organism.init(allocator, 0, genome, 1);
    item.* = .{ .data = .empty, .fitness = distance, .novelty = novelty };
    org.data = item;
    return org;
}

test "ObjFunctionCandidate evaluate fitness" {
    const allocator = std.testing.allocator;
    var item: NoveltyItem = undefined;
    const org = try testSolverOrganism(allocator, &item, 0.5, 2.0);
    defer org.deinit(allocator);

    const candidate: ObjFunctionCandidate = .{ .coefficients = .{ 0.4, 0.1 } };
    try std.testing.expectApproxEqAbs(@as(f64, 0.4), candidate.evaluateFitness(org), 1e-12);

    // only the distance to exit
    const distance_only: ObjFunctionCandidate = .{ .coefficients = .{ 1.0, 0.0 } };
    try std.testing.expectEqual(@as(f64, 0.5), distance_only.evaluateFitness(org));

    // only the novelty score
    const novelty_only: ObjFunctionCandidate = .{ .coefficients = .{ 0.0, 1.0 } };
    try std.testing.expectEqual(@as(f64, 2.0), novelty_only.evaluateFitness(org));
}

test "evaluateSolverFitness picks the candidate with maximal fitness" {
    const allocator = std.testing.allocator;
    var item: NoveltyItem = undefined;
    const org = try testSolverOrganism(allocator, &item, 0.5, 2.0);
    defer org.deinit(allocator);

    const candidates = [_]ObjFunctionCandidate{
        .{ .coefficients = .{ 0.1, 0.1 } }, // 0.25
        .{ .coefficients = .{ 1.0, 0.5 } }, // 1.5
        .{ .coefficients = .{ 0.2, 0.3 } }, // 0.7
    };
    const res = evaluateSolverFitness(org, &candidates);
    try std.testing.expectApproxEqAbs(@as(f64, 1.5), res.fitness, 1e-12);
    try std.testing.expect(res.best != null);
    try std.testing.expectEqual(candidates[1].coefficients, res.best.?.coefficients);
}

test "evaluateSolverFitness without a positive fitness" {
    const allocator = std.testing.allocator;
    var item: NoveltyItem = undefined;
    const org = try testSolverOrganism(allocator, &item, 0.5, 2.0);
    defer org.deinit(allocator);

    // fitness starts at 0 and only a larger value selects a candidate
    const candidates = [_]ObjFunctionCandidate{
        .{ .coefficients = .{ -1.0, 0.0 } },
        .{ .coefficients = .{ 0.0, 0.0 } },
    };
    const res = evaluateSolverFitness(org, &candidates);
    try std.testing.expectEqual(@as(f64, 0), res.fitness);
    try std.testing.expect(res.best == null);

    const empty = evaluateSolverFitness(org, &.{});
    try std.testing.expectEqual(@as(f64, 0), empty.fitness);
    try std.testing.expect(empty.best == null);
}
