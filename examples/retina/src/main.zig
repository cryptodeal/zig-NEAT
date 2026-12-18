const std = @import("std");
const argsParser = @import("args");
const zigNEAT = @import("zigNEAT");
const neat_log = zigNEAT.log;
const retina_env = @import("environment.zig");
const retina = @import("retina.zig");
const RetinaGenerationEvaluator = retina.RetinaGenerationEvaluator;
const RetinaParallelGenerationEvaluator = retina.RetinaParallelGenerationEvaluator;

const createRetinaDataset = @import("dataset.zig").createRetinaDataset;
const Options = zigNEAT.Options;
const Genome = zigNEAT.genetics.Genome;
const Experiment = zigNEAT.experiment.Experiment;
const GenerationEvaluator = zigNEAT.experiment.GenerationEvaluator;
const Environment = retina_env.Environment;

const species_target: usize = 15;
const species_compat_adjust_freq: usize = 10;
/// The experiments this example runs.
const ExperimentName = enum { retina, @"retina-parallel" };

/// The command line options: `--experiment <retina|retina-parallel>`, `--out <dir>`, `--max-workers <n>`, `--log-level <debug|info|warn|error>`
/// and `--seed <n>` (-1 = the current time).
const BuildOptions = struct {
    experiment: ExperimentName = .retina,
    /// The output directory to store results.
    out: []const u8 = "out",
    /// The maximum number of workers for the parallel experiment.
    @"max-workers": usize = 1,
    /// The logger level, overriding the one set in the options.
    @"log-level": ?neat_log.Level = null,
    /// The seed for the random number generator; -1 uses the current time.
    seed: i64 = -1,
};

/// Runs the retina experiment chosen on the command line, sequential or parallel.
pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const cli_args = try argsParser.parseForCurrentProcess(BuildOptions, init, .print);
    defer cli_args.deinit();
    const cli = cli_args.options;

    // the random seed (-1 = the current time). Any `std.Random` implementation can be seeded with it, since
    // `Experiment.execute` takes a `std.Random`.
    const rand_seed = zigNEAT.experiment.resolveRandSeed(init.io, cli.seed);
    var prng = std.Random.DefaultPrng.init(rand_seed);

    // Load NEAT options
    var options = try Options.json.readFile(allocator, init.io, "data/es_hyperneat.json");
    defer options.deinit(allocator);
    // the command line log level overrides the one set in the options
    if (cli.@"log-level") |level| neat_log.init(level);
    neat_log.debug("read options sucessfully; num runs {d}\n", .{options.num_runs});

    var start_genome = try Genome.json.readFile(allocator, init.io, "data/cppn_genome.json");
    defer start_genome.deinit(allocator);

    // back up the results of a previous run and create the output directory
    var backup_path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const backup_path = zigNEAT.experiment.backupOutDir(allocator, init.io, cli.out, &backup_path_buf) catch |err| {
        neat_log.err("Failed to do previous results backup: {any}", .{err});
        return err;
    };
    if (backup_path) |path| neat_log.info("Previous results moved to: {s}\n", .{path});
    neat_log.debug("read start_genome sucessfully\n", .{});

    // Load Modular Retina environment
    var experiment = try Experiment.init(allocator, 0);
    defer experiment.deinit(allocator);
    // the `.dat` file is named after the experiment
    experiment.name = @tagName(cli.experiment);
    try experiment.trials.ensureTotalCapacityPrecise(allocator, options.num_runs);

    var env = try Environment.init(allocator, try createRetinaDataset(allocator), 4);
    defer env.deinit(allocator);

    var gen_eval = RetinaGenerationEvaluator{
        .output_path = cli.out,
        .env = env,
        .num_species_target = species_target,
        .compat_adjust_freq = species_compat_adjust_freq,
    };

    var parallel_eval = RetinaParallelGenerationEvaluator{
        .base = gen_eval,
        .max_workers = cli.@"max-workers",
    };

    const evaluator = switch (cli.experiment) {
        .retina => GenerationEvaluator.init(&gen_eval),
        .@"retina-parallel" => GenerationEvaluator.init(&parallel_eval),
    };
    experiment.rand_seed = rand_seed;
    try experiment.execute(allocator, init.io, prng.random(), options, start_genome, evaluator, null);

    // print the experiment statistics, then the random seed used, so the run can be repeated with `--seed`
    var stdout_buf: [1024]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(init.io, &stdout_buf);
    try experiment.printStatistics(allocator, &stdout.interface);
    try stdout.interface.print("\n>>> Random seed: {d}\n", .{rand_seed});
    try stdout.interface.flush();

    // save the experiment data
    var dat_path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dat_path = try zigNEAT.experiment.writeExperimentData(init.io, cli.out, experiment, &dat_path_buf);
    neat_log.info("Experiment data saved to: {s}\n", .{dat_path});

    // save the experiment results as NumPy NPZ
    var npz_path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const npz_path = try zigNEAT.experiment.writeExperimentNpz(init.io, cli.out, experiment, &npz_path_buf);
    neat_log.info("Experiment results saved as NPZ to: {s}\n", .{npz_path});
}

test {
    _ = @import("dataset.zig");
    _ = @import("environment.zig");
    _ = @import("retina.zig");
}
