const common = @import("common.zig");
const env = @import("environment.zig");
const std = @import("std");
const ns = @import("maze_ns.zig");
const obj = @import("maze_obj.zig");
const safe = @import("maze_safe.zig");
const argsParser = @import("args");
const zig_neat = @import("zigNEAT");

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
    /// The objective functions seed genome for the SAFE experiment (goNEAT_NS `-safe_genome`).
    safe_genome: []const u8 = "data/safeobjfuncstartgenes",
    /// The SAFE objective functions population options (goNEAT_NS `-safe_context`, converted from
    /// `safe.yml` to JSON, since zig-NEAT's `.neat` format can't hold the node activators list).
    safe_context: []const u8 = "data/safe.json",
    maze: []const u8 = "data/medium_maze.txt",
    experiment: ExpType = .maze_ns,
    timesteps: usize = 400,
    timesteps_sample: usize = 1000,
    species_target: usize = 20,
    species_adjust_freq: usize = 10,
    trials: usize = 0,
    exit_range: f64 = 5,
};

const ExpType = enum { maze_ns, maze_obj, maze_safe };

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const cli_args = try argsParser.parseForCurrentProcess(BuildOptions, init, .print);
    defer cli_args.deinit();

    std.log.debug("Loaded {s}\n", .{cli_args.options.maze});
    std.log.debug("Running {s}\n", .{@tagName(cli_args.options.experiment)});

    var seed: [8]u8 = undefined;
    init.io.random(&seed);
    var prng = std.Random.DefaultPrng.init(std.mem.readInt(u64, &seed, .little));

    // Load NEAT options
    var options = try Options.readOptions(allocator, init.io, cli_args.options.context);
    defer options.deinit(allocator);

    // Load Genome
    std.log.debug("Loading start genome for {s} experiment from file '{s}'\n", .{ @tagName(cli_args.options.experiment), cli_args.options.genome });
    var start_genome = try Genome.readFromFile(allocator, init.io, cli_args.options.genome);
    defer start_genome.deinit(allocator);

    // Load Maze environment
    var environment = try Environment.readFromFile(allocator, init.io, cli_args.options.maze);
    defer environment.deinit(allocator);
    environment.time_steps = cli_args.options.timesteps;
    environment.sample_size = cli_args.options.timesteps_sample;
    environment.exit_found_range = cli_args.options.exit_range;

    // TODO: check if output dir exists; backup to new folder with prev_name-timestamp before running experiment
    // prevents overwriting previous results

    // Override context configuration parameters with ones set from command line
    if (cli_args.options.trials > 0) {
        options.num_runs = cli_args.options.trials;
    }

    // create experiment
    var experiment = try Experiment.init(allocator, 0);
    defer experiment.deinit(allocator);
    try experiment.trials.ensureTotalCapacityPrecise(allocator, options.num_runs);

    // TODO: var obj_eval:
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
        // load the objective functions population seed genome and options (goNEAT_NS `createSafeEvaluator`)
        safe_genome = try Genome.readFromFile(allocator, init.io, cli_args.options.safe_genome);
        safe_options = try Options.fromJson(allocator, init.io, cli_args.options.safe_context);
        safe_eval = try MazeSafeEvaluator.init(allocator, prng.random(), cli_args.options.out, environment, safe_genome.?, safe_options.?, cli_args.options.species_target, cli_args.options.species_adjust_freq);
        evaluator = .init(&safe_eval.?);
        trial_observer = .init(&safe_eval.?);
    } else {
        std.log.debug("Unsupported experiment name requested: {s}\n", .{@tagName(cli_args.options.experiment)});
    }

    try experiment.execute(allocator, init.io, prng.random(), options, start_genome, evaluator, trial_observer);
}

test {
    _ = @import("common.zig");
    _ = @import("environment.zig");
    _ = @import("maze_data_store.zig");
    _ = @import("maze_safe.zig");
}
