const std = @import("std");
const zig_neat = @import("zigNEAT");
const neat_log = zig_neat.log;
const common = @import("common.zig");
const env = @import("environment.zig");
const stores = @import("maze_data_store.zig");

const getWritableFile = zig_neat.utils.getWritableFile;
const histDiff = common.histDiff;
const mazeSimulationEvaluate = common.mazeSimulationEvaluate;
const adjustSpeciesNumber = common.adjustSpeciesNumber;
const shouldDumpPopulation = common.shouldDumpPopulation;
const dumpPopulation = common.dumpPopulation;
const dumpWinner = common.dumpWinner;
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
const createOutDirForTrial = zig_neat.experiment.createOutDirForTrial;

const Options = zig_neat.Options;

/// The initial novelty threshold of the novelty archive.
pub const archive_thresh: f64 = 6;

/// Returns the distance between two novelty items in the behavior space: the sum of the absolute differences of their
/// data (see `histDiff`).
pub fn novelty_metric(x: *const NoveltyItem, y: *const NoveltyItem) f64 {
    return histDiff(f64, x.data.items, y.data.items);
}

/// Evaluates maze solving agents by novelty search: organisms are selected by the novelty of their final positions in
/// the maze, and their fitness (closeness to the exit) is kept for statistics. Also a `TrialRunObserver`, which sets up
/// and stores the novelty archive and records of each trial.
pub const MazeNsGenerationEvaluator = struct {
    /// The output path to store execution results.
    output_path: []const u8,
    /// The maze environment each agent is simulated in a copy of.
    maze_env: *Environment,
    /// The target number of species to be maintained.
    num_species_target: usize,
    /// The number of epochs between adjustments of the species compatibility threshold.
    compat_adjust_freq: usize,

    /// The simulation results of the current trial, set by `trialRunStarted`.
    trial_sim: *MazeSimResults = undefined,

    /// Simulates the organism in the maze and records its result. Unless it found the exit, its novelty is evaluated
    /// against the archive; if it did, its path through the maze is recorded. Returns true if it found the exit, and
    /// false for an organism whose network can't be run.
    fn orgEval(self: *MazeNsGenerationEvaluator, allocator: std.mem.Allocator, org: *Organism, pop: *Population, epoch: *const Generation) !bool {
        // create record to store simulation results for organism
        const record = try AgentRecord.init(allocator);
        errdefer record.deinit(allocator);
        record.generation = epoch.id;
        record.agent_id = self.trial_sim.individuals_counter;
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
        try self.trial_sim.archive.encountered_items.append(allocator, n_item);

        n_item.individual_id = @as(u64, @intCast(org.genotype.id));
        org.data = n_item; // store novelty item within organism data
        org.is_winner = solved; // store if maze was solved
        org.error_value = 1 - n_item.fitness; // error value consider how far  we are from exit normalized to (0;1] range

        // calculate novelty of new individual within archive of known novel items
        if (!solved) {
            try self.trial_sim.archive.evaluateIndividualNovelty(allocator, org, pop, false);
            record.novelty = n_item.novelty; // add novelty value to the record
        } else {
            // solution found - set to maximal possible value
            record.novelty = std.math.inf(f64);

            // run simulation to store solver path
            var path_points: std.ArrayList(*Point) = try .initCapacity(allocator, self.maze_env.time_steps);
            var tmp_res = try mazeSimulationEvaluate(allocator, self.maze_env, org, null, &path_points);
            tmp_res.item.deinit(allocator);
            for (self.trial_sim.records.solver_path_points.items) |p| {
                p.deinit(allocator);
            }
            self.trial_sim.records.solver_path_points.deinit(allocator);
            self.trial_sim.records.solver_path_points = path_points;
        }

        // add record
        try self.trial_sim.records.records.append(allocator, record);

        // increment tested unique individuals counter
        self.trial_sim.individuals_counter += 1;

        // update fittest organisms list
        try self.trial_sim.archive.updateFittestWithOrganism(allocator, org);

        return solved;
    }

    /// Evaluates every organism of the population in the maze, records the best one that found the exit as the epoch's
    /// champion, fills the epoch's statistics and dumps the population and the winner when due. If the epoch isn't
    /// solved and isn't the last, the novelty archive and the population's novelty scores are updated, and the
    /// compatibility threshold is adjusted toward the species target.
    pub fn generationEvaluate(self: *MazeNsGenerationEvaluator, allocator: std.mem.Allocator, io: std.Io, rand: std.Random, opts: *Options, pop: *Population, epoch: *Generation) !void {
        // evaluate each organism on a test
        for (pop.organisms.items) |org| {
            const res = try self.orgEval(allocator, org, pop, epoch);
            // store fitness based on objective proximity for statistical purposes
            if (org.data) |org_data| {
                const data: *NoveltyItem = @as(*NoveltyItem, @ptrCast(@alignCast(org_data)));
                org.fitness = data.fitness;
            } else {
                neat_log.err("Novelty point not found at organism: {f}", .{org});
                org.fitness = 0.0;
            }
            if (res and (epoch.champion == null or org.fitness > epoch.champion.?.fitness)) {
                epoch.solved = true;
                epoch.winner_nodes = org.genotype.nodes.len;
                epoch.winner_genes = @as(usize, @intCast(org.genotype.extrons()));
                epoch.winner_evals = self.trial_sim.individuals_counter;
                epoch.champion = org;
            }
        }

        // Fill statistics about current epoch
        try epoch.fillPopulationStatistics(allocator, pop);

        // Only print to file every print_every generation
        if (shouldDumpPopulation(opts, epoch)) try dumpPopulation(allocator, io, self.output_path, pop, epoch);

        if (epoch.solved) {
            // print winner organism and dump its genome
            dumpWinner(allocator, io, rand, "mazens_winner", self.output_path, epoch);
        } else if (epoch.id < opts.num_generations - 1) {
            // adjust archive settings
            self.trial_sim.archive.endOfGeneration();
            // refresh generation's novelty scores
            try self.trial_sim.archive.evaluatePopulationNovelty(allocator, pop, true);

            const species_count = pop.species.items.len;

            // adjust species count by keeping it constant
            try adjustSpeciesNumber(species_count, epoch.id, self.compat_adjust_freq, self.num_species_target, opts);
            neat_log.info("{d} species -> {d} organisms [compatibility threshold: {d:.1}, target: {d}]\n", .{ species_count, pop.organisms.items.len, opts.compat_threshold, self.num_species_target });
        }
    }

    /// Creates the novelty archive and record store of the trial's simulation results. Errors are logged.
    pub fn trialRunStarted(self: *MazeNsGenerationEvaluator, allocator: std.mem.Allocator, _: std.Io, trial: *Trial) void {
        const opts = NoveltyArchiveOptions.init(allocator) catch |err| {
            neat_log.err("Failed to initialize novelty archive options: {any}", .{err});
            return;
        };
        opts.knn_novelty_score = 10;
        const record_store = RecordStore.init(allocator) catch |err| {
            neat_log.err("Failed to initialize novelty archive options: {any}", .{err});
            return;
        };
        const archive = NoveltyArchive.init(allocator, archive_thresh, novelty_metric, opts) catch |err| {
            neat_log.err("Failed to initialize novelty archive options: {any}", .{err});
            return;
        };
        self.trial_sim = MazeSimResults.init(allocator, record_store, archive, @as(usize, @intCast(trial.id))) catch |err| {
            neat_log.err("Failed to initialize novelty archive options: {any}", .{err});
            return;
        };
    }

    /// Writes the trial's agent records, novelty archive points and fittest items to its output directory, then frees
    /// its simulation results. Errors are logged.
    pub fn trialRunFinished(self: *const MazeNsGenerationEvaluator, allocator: std.mem.Allocator, io: std.Io, _: *const Trial) void {
        // the last epoch executed
        self.storeRecorded(io) catch |err| {
            neat_log.err("Failed to store recorded data: {any}", .{err});
            return;
        };
        self.trial_sim.deinit(allocator);
    }

    /// Does nothing.
    pub fn epochEvaluated(_: *const MazeNsGenerationEvaluator, _: *const Trial, _: *const Generation) void {}

    fn storeRecorded(self: *const MazeNsGenerationEvaluator, io: std.Io) !void {
        // store recorded agents' performance
        var buf: [512]u8 = undefined;
        var path: std.ArrayListUnmanaged(u8) = .initBuffer(&buf);
        path.printAssumeCapacity("{s}/{d}/record.dat", .{ self.output_path, self.trial_sim.trial_id });
        var output_file = try getWritableFile(io, path.items);
        defer output_file.close(io);
        var writer_buf: [4096]u8 = undefined;
        var writer = output_file.writer(io, &writer_buf);
        try self.trial_sim.records.write(&writer.interface);
        try writer.flush();
        path.clearRetainingCapacity(); // reset path

        // print collected novelty points from archive
        path.printAssumeCapacity("{s}/{d}/novelty_archive_points.json", .{ self.output_path, self.trial_sim.trial_id });
        try NoveltyArchive.json.writeNoveltyPointsFile(self.trial_sim.archive, io, path.items);
        path.clearRetainingCapacity(); // reset path

        // print novelty points with maximal fitness
        path.printAssumeCapacity("{s}/{d}/fittest_novelty_archive_points.json", .{ self.output_path, self.trial_sim.trial_id });
        try NoveltyArchive.json.writeFittestFile(self.trial_sim.archive, io, path.items);
    }
};
