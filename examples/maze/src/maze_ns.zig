const std = @import("std");
const zig_neat = @import("zigNEAT");
const common = @import("common.zig");
const env = @import("environment.zig");
const stores = @import("maze_data_store.zig");

// const NeatLogger = zig_neat.NeatLogger;
const getWritableFile = zig_neat.utils.getWritableFile;
const histDiff = common.histDiff;
const mazeSimulationEvaluate = common.mazeSimulationEvaluate;
const adjustSpeciesNumber = common.adjustSpeciesNumber;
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

// var logger = NeatLogger{ .log_level = std.log.Level.info };

/// the initial novelty threshold for NoveltyArchive
pub const archive_thresh: f64 = 6;

/// the novelty metric function for maze simulation
pub fn novelty_metric(x: *NoveltyItem, y: *NoveltyItem) f64 {
    return histDiff(f64, x.data.items, y.data.items);
}

pub const MazeNsGenerationEvaluator = struct {
    /// the output path to store execution results
    output_path: []const u8,
    /// maze seed environment
    maze_env: *Environment,
    /// the target number of species to be maintained
    num_species_target: usize,
    /// the species compatibility threshold adjustment frequency
    compat_adjust_freq: usize,

    trial_sim: *MazeSimResults = undefined,

    /// Evaluates individual organism against maze environment and returns true if organism was able to solve maze by navigating to exit
    fn orgEval(self: *MazeNsGenerationEvaluator, allocator: std.mem.Allocator, org: *Organism, pop: *Population, epoch: *Generation) !bool {
        // create record to store simulation results for organism
        const record = try AgentRecord.init(allocator);
        errdefer record.deinit(allocator);
        record.generation = epoch.id;
        record.agent_id = self.trial_sim.individuals_counter;
        record.species_id = @as(usize, @intCast(org.species.id));
        record.species_age = @as(usize, @intCast(org.species.age));

        // evaluate individual organism and get novelty point
        const eval_res = mazeSimulationEvaluate(allocator, self.maze_env, org, record, null) catch |err| {
            if (err == error.OutputIsNaN) {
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

    pub fn generationEvaluate(self: *MazeNsGenerationEvaluator, allocator: std.mem.Allocator, _: std.Io, _: std.Random, opts: *Options, pop: *Population, epoch: *Generation) !void {
        // evaluate each organism on a test
        for (pop.organisms.items) |org| {
            const res = try self.orgEval(allocator, org, pop, epoch);
            // store fitness based on objective proximity for statistical purposes
            if (org.data) |org_data| {
                const data: *NoveltyItem = @as(*NoveltyItem, @ptrCast(@alignCast(org_data)));
                org.fitness = data.fitness;
            } else {
                std.log.err("Novelty point not found at organism: {f}", .{org});
                // logger.err("Novelty point not found at organism: {any}", .{org}, @src());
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

        // TODO: Only print to file every print_every generation
        if (epoch.solved) {
            // print winner organism
            var org: *Organism = epoch.champion.?;
            std.log.debug("Winner organism fitness: {d}\n", .{org.fitness});

            const depth = try (try org.getPhenotype(allocator)).maxActivationDepthCapped(0);
            std.log.debug("Activation depth of the winner: {d}\n", .{depth});
        } else if (epoch.id < opts.num_generations - 1) {
            // adjust archive settings
            self.trial_sim.archive.endOfGeneration();
            // refresh generation's novelty scores
            try self.trial_sim.archive.evaluatePopulationNovelty(allocator, pop, true);

            const species_count = pop.species.items.len;

            // adjust species count by keeping it constant
            try adjustSpeciesNumber(species_count, epoch.id, self.compat_adjust_freq, self.num_species_target, opts);
            std.log.info("{d} species -> {d} organisms [compatibility threshold: {d:.1}, target: {d}]\n", .{ species_count, pop.organisms.items.len, opts.compat_threshold, self.num_species_target });
            // logger.info("{d} species -> {d} organisms [compatibility threshold: {d:.1}, target: {d}]\n", .{ species_count, pop.organisms.items.len, opts.compat_threshold, self.num_species_target }, @src());
        }
    }

    pub fn trialRunStarted(self: *MazeNsGenerationEvaluator, allocator: std.mem.Allocator, _: std.Io, trial: *Trial) void {
        const opts = NoveltyArchiveOptions.init(allocator) catch |err| {
            std.log.err("Failed to initialize novelty archive options: {any}", .{err});
            // logger.err("Failed to initialize novelty archive options: {any}", .{err}, @src());
            return;
        };
        opts.knn_novelty_score = 10;
        const record_store = RecordStore.init(allocator) catch |err| {
            std.log.err("Failed to initialize novelty archive options: {any}", .{err});
            // logger.err("Failed to initialize novelty archive options: {any}", .{err}, @src());
            return;
        };
        const archive = NoveltyArchive.init(allocator, archive_thresh, novelty_metric, opts) catch |err| {
            std.log.err("Failed to initialize novelty archive options: {any}", .{err});
            // logger.err("Failed to initialize novelty archive options: {any}", .{err}, @src());
            return;
        };
        self.trial_sim = MazeSimResults.init(allocator, record_store, archive, @as(usize, @intCast(trial.id))) catch |err| {
            std.log.err("Failed to initialize novelty archive options: {any}", .{err});
            // logger.err("Failed to initialize novelty archive options: {any}", .{err}, @src());
            return;
        };
    }

    pub fn trialRunFinished(self: *MazeNsGenerationEvaluator, allocator: std.mem.Allocator, io: std.Io, _: *Trial) void {
        // the last epoch executed
        self.storeRecorded(io) catch |err| {
            std.log.err("Failed to store recorded data: {any}", .{err});
            // logger.err("Failed to store recorded data: {any}", .{err}, @src());
            return;
        };
        self.trial_sim.deinit(allocator);
    }

    pub fn epochEvaluated(_: *MazeNsGenerationEvaluator, _: *Trial, _: *Generation) void {}

    fn storeRecorded(self: *MazeNsGenerationEvaluator, io: std.Io) !void {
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
        try self.trial_sim.archive.dumpNoveltyPoints(io, path.items);
        path.clearRetainingCapacity(); // reset path

        // print novelty points with maximal fitness
        path.printAssumeCapacity("{s}/{d}/fittest_novelty_archive_points.json", .{ self.output_path, self.trial_sim.trial_id });
        try self.trial_sim.archive.dumpFittest(io, path.items);
    }
};
