const common = @import("common.zig");
const env = @import("environment.zig");
const std = @import("std");
const ns = @import("maze_ns.zig");
const obj = @import("maze_obj.zig");
const safe = @import("maze_safe.zig");
const argsParser = @import("args");
const zig_neat = @import("zigNEAT");
const neat_log = zig_neat.log;

const Options = zig_neat.Options;
const Genome = zig_neat.genetics.Genome;
const Environment = env.Environment;
const Experiment = zig_neat.experiment.Experiment;
const GenerationEvaluator = zig_neat.experiment.GenerationEvaluator;
const TrialRunObserver = zig_neat.experiment.TrialRunObserver;
const MazeNsGenerationEvaluator = ns.MazeNsGenerationEvaluator;
const MazeObjectiveEvaluator = obj.MazeObjectiveEvaluator;
const MazeSafeEvaluator = safe.MazeSafeEvaluator;

const BuildOptions = struct {
    out: []const u8 = "out",
    context: []const u8 = "data/maze.neat",
    genome: []const u8 = "data/mazestartgenes",
    /// The objective functions seed genome for the SAFE experiment.
    safe_genome: []const u8 = "data/safeobjfuncstartgenes",
    /// The JSON options file for the SAFE objective functions population, read with `Options.json.readFile`.
    // goNEAT_NS reads these options (`-safe_context`) from `safe.yml`; zig-NEAT reads the same options from JSON.
    safe_context: []const u8 = "data/safe.json",
    maze: []const u8 = "data/medium_maze.txt",
    experiment: ExpType = .maze_ns,
    timesteps: usize = 400,
    timesteps_sample: usize = 1000,
    species_target: usize = 20,
    species_adjust_freq: usize = 10,
    trials: usize = 0,
    exit_range: f64 = 5,
    /// The logger level, overriding the one set in the options.
    log_level: ?neat_log.Level = null,
    /// The seed for the random number generator; -1 uses the current time.
    seed: i64 = -1,
};

const ExpType = enum { maze_ns, maze_obj, maze_safe };

/// Runs the maze experiment chosen on the command line: novelty search, objective fitness or SAFE coevolution.
pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const cli_args = try argsParser.parseForCurrentProcess(BuildOptions, init, .print);
    defer cli_args.deinit();

    neat_log.debug("Loaded {s}\n", .{cli_args.options.maze});
    neat_log.debug("Running {s}\n", .{@tagName(cli_args.options.experiment)});

    // the random seed (-1 = the current time). Any `std.Random` implementation can be seeded with it, since
    // `Experiment.execute` takes a `std.Random`.
    const rand_seed = zig_neat.experiment.resolveRandSeed(init.io, cli_args.options.seed);
    var prng = std.Random.DefaultPrng.init(rand_seed);

    // Load NEAT options
    var options = try Options.neat.readFile(allocator, init.io, cli_args.options.context);
    defer options.deinit(allocator);
    // the command line log level overrides the one set in the options
    if (cli_args.options.log_level) |level| neat_log.init(level);

    // Load Genome
    neat_log.debug("Loading start genome for {s} experiment from file '{s}'\n", .{ @tagName(cli_args.options.experiment), cli_args.options.genome });
    var start_genome = try Genome.neat.readFile(allocator, init.io, cli_args.options.genome);
    defer start_genome.deinit(allocator);

    // Load Maze environment
    var environment = try Environment.readFile(allocator, init.io, cli_args.options.maze);
    defer environment.deinit(allocator);
    environment.time_steps = cli_args.options.timesteps;
    environment.sample_size = cli_args.options.timesteps_sample;
    environment.exit_found_range = cli_args.options.exit_range;

    // back up the results of a previous run and create the output directory
    var backup_path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const backup_path = zig_neat.experiment.backupOutDir(allocator, init.io, cli_args.options.out, &backup_path_buf) catch |err| {
        neat_log.err("Failed to do previous results backup: {any}", .{err});
        return err;
    };
    if (backup_path) |path| neat_log.info("Previous results moved to: {s}\n", .{path});

    // Override context configuration parameters with ones set from command line
    if (cli_args.options.trials > 0) {
        options.num_runs = cli_args.options.trials;
    }

    // create experiment
    var experiment = try Experiment.init(allocator, 0);
    defer experiment.deinit(allocator);
    // the `.dat` file is named after the experiment
    experiment.name = @tagName(cli_args.options.experiment);
    try experiment.trials.ensureTotalCapacityPrecise(allocator, options.num_runs);

    var ns_eval: MazeNsGenerationEvaluator = undefined;
    var obj_eval: MazeObjectiveEvaluator = undefined;
    var safe_eval: ?MazeSafeEvaluator = null;
    defer if (safe_eval) |*se| se.deinit(allocator);
    var safe_genome: ?*Genome = null;
    defer if (safe_genome) |g| g.deinit(allocator);
    var safe_options: ?*Options = null;
    defer if (safe_options) |o| o.deinit(allocator);
    var evaluator: GenerationEvaluator = undefined;
    var trial_observer: TrialRunObserver = undefined;
    if (cli_args.options.experiment == .maze_ns) {
        ns_eval = .{
            .output_path = cli_args.options.out,
            .maze_env = environment,
            .num_species_target = cli_args.options.species_target,
            .compat_adjust_freq = cli_args.options.species_adjust_freq,
        };
        evaluator = .init(&ns_eval);
        trial_observer = .init(&ns_eval);
    } else if (cli_args.options.experiment == .maze_obj) {
        obj_eval = .{
            .output_path = cli_args.options.out,
            .maze_env = environment,
            .num_species_target = cli_args.options.species_target,
            .compat_adjust_freq = cli_args.options.species_adjust_freq,
        };
        evaluator = .init(&obj_eval);
        trial_observer = .init(&obj_eval);
    } else if (cli_args.options.experiment == .maze_safe) {
        // load the objective functions population seed genome and options
        safe_genome = try Genome.neat.readFile(allocator, init.io, cli_args.options.safe_genome);
        safe_options = try Options.json.readFile(allocator, init.io, cli_args.options.safe_context);
        safe_eval = try MazeSafeEvaluator.init(allocator, prng.random(), cli_args.options.out, environment, safe_genome.?, safe_options.?, cli_args.options.species_target, cli_args.options.species_adjust_freq);
        evaluator = .init(&safe_eval.?);
        trial_observer = .init(&safe_eval.?);
    } else {
        neat_log.debug("Unsupported experiment name requested: {s}\n", .{@tagName(cli_args.options.experiment)});
    }

    experiment.rand_seed = rand_seed;
    try experiment.execute(allocator, init.io, prng.random(), options, start_genome, evaluator, trial_observer);

    // print the experiment statistics, then the random seed used, so the run can be repeated with `--seed`
    var stdout_buf: [1024]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(init.io, &stdout_buf);
    try experiment.printStatistics(allocator, &stdout.interface);
    try stdout.interface.print(">>> Start genome file:  {s}\n", .{cli_args.options.genome});
    try stdout.interface.print(">>> Configuration file: {s}\n", .{cli_args.options.context});
    try stdout.interface.print(">>> Maze environment file: {s}\n", .{cli_args.options.maze});
    try stdout.interface.print("\n>>> Random seed: {d}\n", .{rand_seed});
    try stdout.interface.flush();

    // save the experiment data
    var dat_path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dat_path = try zig_neat.experiment.writeExperimentData(init.io, cli_args.options.out, experiment, &dat_path_buf);
    neat_log.info("Experiment data saved to: {s}\n", .{dat_path});

    // save the experiment results as NumPy NPZ
    var npz_path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const npz_path = try zig_neat.experiment.writeExperimentNpz(init.io, cli_args.options.out, experiment, &npz_path_buf);
    neat_log.info("Experiment results saved as NPZ to: {s}\n", .{npz_path});
}

test {
    _ = @import("common.zig");
    _ = @import("environment.zig");
    _ = @import("maze_data_store.zig");
    _ = @import("maze_safe.zig");
}
