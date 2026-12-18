const std = @import("std");
const store = @import("maze_data_store.zig");
const maze_env = @import("environment.zig");
const zig_neat = @import("zigNEAT");
const neat_log = zig_neat.log;

const RecordStore = store.RecordStore;
const AgentRecord = store.AgentRecord;
const Environment = maze_env.Environment;
const Point = maze_env.Point;
const Options = zig_neat.Options;
const Organism = zig_neat.genetics.Organism;
const Population = zig_neat.genetics.Population;
const Generation = zig_neat.experiment.Generation;
const NoveltyArchive = zig_neat.ns.NoveltyArchive;
const NoveltyItem = zig_neat.ns.NoveltyItem;

/// The amount `adjustSpeciesNumber` moves the compatibility threshold by.
pub const compatibility_threshold_step: f64 = 0.1;
/// The lowest compatibility threshold `adjustSpeciesNumber` sets.
pub const compatibility_threshold_min_value: f64 = 0.3;

/// The simulation results of a maze experiment trial: the records of the evaluated agents and the novelty archive.
pub const MazeSimResults = struct {
    /// The records of the evaluated agents, owned by the results.
    records: *RecordStore,

    /// The novelty archive of the trial, owned by the results.
    archive: *NoveltyArchive,

    /// The id of the trial.
    trial_id: usize,
    /// The number of agents evaluated in the trial so far.
    individuals_counter: usize = 0,

    /// Allocates the simulation results of a trial, taking ownership of `records` and `archive`. The caller owns the
    /// result.
    pub fn init(allocator: std.mem.Allocator, records: *RecordStore, archive: *NoveltyArchive, trial_id: usize) !*MazeSimResults {
        const self = try allocator.create(MazeSimResults);
        self.* = .{
            .records = records,
            .archive = archive,
            .trial_id = trial_id,
        };
        return self;
    }

    /// Frees the record store, the novelty archive and the results themselves.
    pub fn deinit(self: *const MazeSimResults, allocator: std.mem.Allocator) void {
        self.records.deinit(allocator);
        self.archive.deinit(allocator);
        allocator.destroy(self);
    }
};

/// Returns the sum of the absolute differences between the items of `left` and `right`, which must be the same length.
pub fn histDiff(comptime T: type, left: []const T, right: []const T) T {
    var diff_accum: T = 0;
    for (left, 0..) |_, i| {
        diff_accum += @abs(left[i] - right[i]);
    }
    return diff_accum / @as(T, @floatFromInt(left.len));
}

/// The result of one maze simulation.
pub const MazeEvalResults = struct {
    /// The novelty item with the agent's fitness and final position. The caller owns it.
    item: *NoveltyItem,
    /// Whether the agent found the maze exit.
    exit_found: bool,
};

/// Runs the organism's agent in a copy of the maze environment for the environment's number of time steps, or until it
/// finds the exit. Its fitness is how much closer to the exit it ended than it started, normalized to (0, 1]. When
/// given, `record` gets the agent's fitness and final position, and `path_points` gets a copy of the agent's location
/// after every step. Returns `error.NetworkDisconnected` if the network can't be activated.
pub fn mazeSimulationEvaluate(allocator: std.mem.Allocator, env: *Environment, org: *Organism, record: ?*AgentRecord, path_points: ?*std.ArrayList(*Point)) !MazeEvalResults {
    var n_item = try NoveltyItem.init(allocator);
    errdefer n_item.deinit(allocator);

    // get Organism phenotype's network depth
    const default_depth: i64 = 1;
    const net_depth = (try org.getPhenotype(allocator)).maxActivationDepthCapped(default_depth) catch blk: { // The max depth of the network to be activated
        neat_log.debug("Failed to estimate maximal depth of the network. Using default depth: {d}", .{default_depth});
        neat_log.debug("Genome: {f}", .{org.genotype});
        break :blk default_depth;
    };
    neat_log.debug("Network depth: {d} for organism: {d}\n", .{ net_depth, org.genotype.id });
    if (net_depth == 0) {
        // No output has an incoming link (e.g. mutation disabled every link into the outputs), so the network can't be
        // activated: `forwardSteps(0)` fails with `ErrZeroActivationStepsRequested`. goNEAT_NS lets that error
        // abort the whole experiment; here the organism is reported as disconnected so the caller can score it as a
        // failure and continue, as it does for `OutputIsNaN`.
        neat_log.debug("ALERT: Network depth is ZERO for Genome: {f}", .{org.genotype});
        return error.NetworkDisconnected;
    }

    // initialize maze simulation's environment specific to the provided organism - this will be a copy
    // of primordial environment provided
    var org_env = try mazeSimulationInit(allocator, env, org, net_depth);
    defer org_env.deinit(allocator);

    // do a specified amount of time steps emulations or while exit not found
    var steps: usize = 0;
    var i: usize = 0;
    while (i < org_env.time_steps and !org_env.exit_found) : (i += 1) {
        try mazeSimulationStep(allocator, org_env, org, net_depth);

        // store agent path points at given sample size
        if (try std.math.mod(usize, org_env.time_steps - i, org_env.sample_size) == 0) {
            try n_item.data.append(allocator, org_env.hero.location.x);
            try n_item.data.append(allocator, org_env.hero.location.y);
        }

        if (path_points) |pp| {
            pp.appendAssumeCapacity(try org_env.hero.location.clone(allocator));
        }
        steps += 1;
    }

    if (org_env.exit_found) {
        neat_log.info("Maze solved in: {d} steps\n", .{steps});
    }

    // calculate fitness of an organism as closeness to target
    var fitness = org_env.agentDistanceToExit();

    // normalize fitness value in range (0;1] and store it
    fitness = (env.initial_distance - fitness) / env.initial_distance;
    if (fitness <= 0) {
        fitness = 0.01;
    }
    n_item.fitness = fitness;
    try n_item.data.append(allocator, org_env.hero.location.x);
    try n_item.data.append(allocator, org_env.hero.location.y);

    // store final agent coordinates as organism's novelty characteristics
    if (record != null) {
        record.?.fitness = fitness;
        record.?.x = org_env.hero.location.x;
        record.?.y = org_env.hero.location.y;
        record.?.got_exit = org_env.exit_found;
    }

    return .{ .item = n_item, .exit_found = org_env.exit_found };
}

/// Returns a copy of the maze environment, with the organism's network relaxed on the agent's initial sensor inputs.
/// The caller owns the copy.
pub fn mazeSimulationInit(allocator: std.mem.Allocator, env: *const Environment, org: *Organism, net_depth: i64) !*Environment {
    var env_copy = try env.clone(allocator);
    errdefer env_copy.deinit(allocator);

    // flush the neural net
    _ = try (try org.getPhenotype(allocator)).flush();

    // update the maze
    try env_copy.update();

    // create neural net inputs from environment
    const inputs = try env_copy.getInputs(allocator);
    defer allocator.free(inputs);
    (try org.getPhenotype(allocator)).loadSensors(inputs);

    // propagate input through the phenotype net

    // Use depth to ensure full relaxation
    _ = (try org.getPhenotype(allocator)).forwardSteps(allocator, net_depth) catch |err| {
        if (err != error.ErrNetExceededMaxActivationAttempts) {
            neat_log.err("Failed to activate network at call to `forwardSteps`", .{});
            return err;
        }
    };

    return env_copy;
}

/// Performs one time step of the maze simulation for the organism: loads the agent's sensor values into its network,
/// activates the network for `net_depth` steps, applies the outputs to the agent and updates the environment. Errors
/// are logged and returned.
pub fn mazeSimulationStep(allocator: std.mem.Allocator, env: *Environment, org: *Organism, net_depth: i64) !void {
    // get simulation parameters as inputs to organism's network
    const inputs = try env.getInputs(allocator);
    defer allocator.free(inputs);

    (try org.getPhenotype(allocator)).loadSensors(inputs);

    _ = (try org.getPhenotype(allocator)).forwardSteps(allocator, net_depth) catch |err| {
        if (err != error.ErrNetExceededMaxActivationAttempts) {
            neat_log.err("Failed to activate network at call to `forwardSteps`", .{});
            return err;
        }
    };

    // use the net's outputs to change heading and velocity of maze agent
    env.applyOutputs((try org.getPhenotype(allocator)).outputs[0].activation, (try org.getPhenotype(allocator)).outputs[1].activation) catch |err| {
        neat_log.err("Failed to apply outputs", .{});
        return err;
    };

    // update the environment
    env.update() catch |err| {
        neat_log.err("Failed to update environment", .{});
        return err;
    };
}

/// Returns true if the population should be dumped this generation: when the epoch is solved, every `print_every`
/// generation, and at the last generation.
pub fn shouldDumpPopulation(opts: *const Options, epoch: *const Generation) bool {
    return epoch.solved or (opts.print_every > 0 and epoch.id % opts.print_every == 0) or epoch.id == opts.num_generations - 1;
}

/// Writes the population to the trial's output directory; the error is logged and returned.
pub fn dumpPopulation(allocator: std.mem.Allocator, io: std.Io, out_dir: []const u8, pop: *Population, epoch: *const Generation) !void {
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    _ = zig_neat.experiment.writePopulationPlain(allocator, io, out_dir, pop, epoch, &path_buf) catch |err| {
        neat_log.err("Failed to dump population, reason: {any}\n", .{err});
        return err;
    };
}

/// Logs the activation depth and paths of the epoch's winner, then writes its genome and its phenotype's Cytoscape JSON
/// graph to the trial's output directory; errors are logged.
pub fn dumpWinner(allocator: std.mem.Allocator, io: std.Io, rand: std.Random, genome_file: []const u8, out_dir: []const u8, epoch: *const Generation) void {
    printWinnerActivationDepth(allocator, rand, epoch);
    dumpWinnerGenome(allocator, io, genome_file, out_dir, epoch);
}

/// Logs the activation depth and paths of the epoch's winner; errors are logged.
pub fn printWinnerActivationDepth(allocator: std.mem.Allocator, rand: std.Random, epoch: *const Generation) void {
    zig_neat.experiment.printActivationDepth(allocator, rand, epoch.champion.?, true) catch |err| {
        neat_log.err("Failed to print activation depth of the winner, reason: {any}\n", .{err});
    };
}

/// Writes the genome of the epoch's winner and its phenotype's Cytoscape JSON graph to the trial's output directory;
/// errors are logged.
pub fn dumpWinnerGenome(allocator: std.mem.Allocator, io: std.Io, genome_file: []const u8, out_dir: []const u8, epoch: *const Generation) void {
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    if (zig_neat.experiment.writeGenomePlain(allocator, io, genome_file, out_dir, epoch.champion.?, epoch, &path_buf)) |path| {
        neat_log.info("Generation #{d} winner's genome dumped to: {s}\n", .{ epoch.id, path });
    } else |err| {
        neat_log.err("Failed to dump winner organism's genome, reason: {any}\n", .{err});
    }
    // the winner's phenotype as a Cytoscape JSON graph
    if (zig_neat.experiment.writeGenomeCytoscapeJson(allocator, io, genome_file, out_dir, epoch.champion.?, epoch, &path_buf)) |path| {
        neat_log.info("Generation #{d} winner's phenome Cytoscape JSON graph dumped to: {s}\n", .{ epoch.id, path });
    } else |err| {
        neat_log.err("Failed to dump winner organism's phenome Cytoscape JSON graph, reason: {any}\n", .{err});
    }
}

/// Every `adjust_frequency` epochs, lowers the compatibility threshold if there are fewer species than
/// `number_species_target` and raises it if there are more, keeping it at or above `compatibility_threshold_min_value`.
pub fn adjustSpeciesNumber(species_count: usize, epoch_id: usize, adjust_frequency: usize, number_species_target: usize, options: *Options) !void {
    if (try std.math.mod(usize, epoch_id, adjust_frequency) == 0) {
        if (species_count < number_species_target) {
            options.compat_threshold -= compatibility_threshold_step;
        } else if (species_count > number_species_target) {
            options.compat_threshold += compatibility_threshold_step;
        }

        // to avoid dropping too low
        if (options.compat_threshold < compatibility_threshold_min_value) {
            options.compat_threshold = compatibility_threshold_min_value;
        }
    }
}

test "adjustSpeciesNumber" {
    const initial_threshold: f64 = 0.5;
    var options: Options = .{ .compat_threshold = initial_threshold };

    // check no changes
    var epoch_id: usize = 1;
    const adjust_frequency: usize = 5;
    var species_count: usize = 10;
    const number_species_target: usize = 20;
    try adjustSpeciesNumber(species_count, epoch_id, adjust_frequency, number_species_target, &options);
    try std.testing.expectEqual(initial_threshold, options.compat_threshold);

    // check species_count < number_species_target
    epoch_id = adjust_frequency;
    try adjustSpeciesNumber(species_count, epoch_id, adjust_frequency, number_species_target, &options);
    try std.testing.expectEqual(initial_threshold - compatibility_threshold_step, options.compat_threshold);

    // check species_count > number_species_target
    options.compat_threshold = initial_threshold;
    species_count = number_species_target + 1;
    try adjustSpeciesNumber(species_count, epoch_id, adjust_frequency, number_species_target, &options);
    try std.testing.expectEqual(initial_threshold + compatibility_threshold_step, options.compat_threshold);

    // check speciesCount == numberSpeciesTarget
    options.compat_threshold = initial_threshold;
    species_count = number_species_target;
    try adjustSpeciesNumber(species_count, epoch_id, adjust_frequency, number_species_target, &options);
    try std.testing.expectEqual(initial_threshold, options.compat_threshold);

    // check avoiding of dropping too low
    options.compat_threshold = compatibility_threshold_min_value;
    species_count = number_species_target - 1;
    try adjustSpeciesNumber(species_count, epoch_id, adjust_frequency, number_species_target, &options);
    try std.testing.expectEqual(compatibility_threshold_min_value, options.compat_threshold);
}

test "histDiff" {
    var left = [_]f64{ 1, 2, 3, 4 };
    var right = [_]f64{ 4, 3, 2, 1 };
    const diff = histDiff(f64, &left, &right); // (3 + 1 + 1 + 3) / 4 = 2
    try std.testing.expectEqual(@as(f64, 2), diff);
}
