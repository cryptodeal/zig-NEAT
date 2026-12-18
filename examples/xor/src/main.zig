const std = @import("std");
const argsParser = @import("args");
const zig_neat = @import("zigNEAT");
const neat_log = zig_neat.log;

const Population = zig_neat.genetics.Population;
const Organism = zig_neat.genetics.Organism;
const Options = zig_neat.Options;
const EpochExecutorType = zig_neat.EpochExecutorType;
const GenomeCompatibilityMethod = zig_neat.GenomeCompatibilityMethod;
const GenerationEvaluator = zig_neat.experiment.GenerationEvaluator;
const Genome = zig_neat.genetics.Genome;
const Experiment = zig_neat.experiment.Experiment;
const Generation = zig_neat.experiment.Generation;
const NodeActivationType = zig_neat.math.NodeActivationType;

const fitness_threshold: f64 = 15.5;

const XorGenerationEvaluator = struct {
    /// The output path to store execution results.
    output_path: []const u8,

    /// Evaluates every organism of the population on XOR, records the best winner as the epoch's champion (writing its
    /// genome if it has the optimal 5 nodes), fills the epoch's statistics and dumps the population and the winner when
    /// due.
    pub fn generationEvaluate(self: *const XorGenerationEvaluator, allocator: std.mem.Allocator, io: std.Io, rand: std.Random, opts: *const Options, pop: *Population, epoch: *Generation) !void {
        // Evaluate each organism on a test
        for (pop.organisms.items) |org| {
            const res = try orgEval(allocator, org);

            if (res and (epoch.champion == null or org.fitness > epoch.champion.?.fitness)) {
                epoch.solved = true;
                epoch.winner_nodes = org.genotype.nodes.len;
                epoch.winner_genes = @as(usize, @intCast(org.genotype.extrons()));
                epoch.winner_evals = opts.pop_size * epoch.id + @as(usize, @intCast(org.genotype.id));
                epoch.champion = org;
                if (epoch.winner_nodes == 5) {
                    // You could dump out optimal genomes here if desired
                    dumpOptimalGenome(allocator, io, "xor_optimal", self.output_path, org, epoch);
                }
            }
        }

        // Fill statistics about current epoch
        try epoch.fillPopulationStatistics(allocator, pop);

        // Only print to file every print_every generation
        if (shouldDumpPopulation(opts, epoch)) try dumpPopulation(allocator, io, self.output_path, pop, epoch);

        if (epoch.solved) {
            // print winner organism and dump its genome
            dumpWinner(allocator, io, rand, "xor_winner_genome", self.output_path, epoch);
        }
    }

    /// Activates the organism's network on the four XOR inputs and sets its fitness to (4 - the sum of the output
    /// errors)², and its error value. Returns whether the organism is a winner: its fitness is above
    /// `fitness_threshold`.
    pub fn orgEval(allocator: std.mem.Allocator, organism: *Organism) !bool {
        // The four possible input combinations to xor
        // The first number is for biasing
        const in = [4][3]f64{
            [3]f64{ 1.0, 0.0, 0.0 },
            [3]f64{ 1.0, 0.0, 1.0 },
            [3]f64{ 1.0, 1.0, 0.0 },
            [3]f64{ 1.0, 1.0, 1.0 },
        };

        // The max depth of the network to be activated
        const net_depth = try (try organism.getPhenotype(allocator)).maxActivationDepthCapped(0);
        if (net_depth == 0) {
            neat_log.debug("Network depth: {d} for organism: {d}\n", .{ net_depth, organism.genotype.id });
            return false;
        }

        // Check for successful activation
        var success = false;
        // The four outputs
        var out: [4]f64 = undefined;

        // Load and activate the network on each input
        var count: usize = 0;
        while (count < 4) : (count += 1) {
            var input = in[count];
            (try organism.getPhenotype(allocator)).loadSensors(&input);

            // Use depth to ensure full relaxation
            success = (try organism.getPhenotype(allocator)).forwardSteps(allocator, net_depth) catch {
                neat_log.err("Failed to activate network at call to `forwardSteps`\n", .{});
                return false;
            };

            out[count] = (try organism.getPhenotype(allocator)).outputs[0].activation;

            // Flush network for subsequent use
            _ = try (try organism.getPhenotype(allocator)).flush();
        }

        if (success) {
            // Mean Squared Error
            const error_sum: f64 = @abs(out[0]) + @abs(1 - out[1]) + @abs(1 - out[2]) + @abs(out[3]); // ideal == 0
            const target: f64 = 4 - error_sum;
            organism.fitness = std.math.pow(f64, 4 - error_sum, 2);
            organism.error_value = std.math.pow(f64, 4 - target, 2);
        } else {
            // The network is flawed (shouldn't happen) - flag as anomaly
            organism.error_value = 1.0;
            organism.fitness = 0.0;
        }

        if (organism.fitness > fitness_threshold) {
            organism.is_winner = true;
            neat_log.info(">>>> Output activations: {any}\n", .{out});
        } else {
            organism.is_winner = false;
        }

        return organism.is_winner;
    }
};

/// Returns true if the population should be dumped this generation: when the epoch is solved or every `print_every`
/// generation.
fn shouldDumpPopulation(opts: *const Options, epoch: *const Generation) bool {
    return epoch.solved or (opts.print_every > 0 and epoch.id % opts.print_every == 0);
}

/// Writes the population to the trial's output directory; the error is logged and returned.
fn dumpPopulation(allocator: std.mem.Allocator, io: std.Io, out_dir: []const u8, pop: *Population, epoch: *const Generation) !void {
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    _ = zig_neat.experiment.writePopulationPlain(allocator, io, out_dir, pop, epoch, &path_buf) catch |err| {
        neat_log.err("Failed to dump population, reason: {any}\n", .{err});
        return err;
    };
}

/// Writes an optimal organism's genome to the trial's output directory; errors are logged.
fn dumpOptimalGenome(allocator: std.mem.Allocator, io: std.Io, genome_file: []const u8, out_dir: []const u8, org: *Organism, epoch: *const Generation) void {
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    if (zig_neat.experiment.writeGenomePlain(allocator, io, genome_file, out_dir, org, epoch, &path_buf)) |path| {
        neat_log.info("Dumped optimal genome to: {s}\n", .{path});
    } else |err| {
        neat_log.err("Failed to dump optimal genome, reason: {any}\n", .{err});
    }
}

/// Logs the activation depth and paths of the epoch's winner, then writes its genome and its phenotype's DOT and
/// Cytoscape JSON graphs to the trial's output directory; errors are logged.
fn dumpWinner(allocator: std.mem.Allocator, io: std.Io, rand: std.Random, genome_file: []const u8, out_dir: []const u8, epoch: *const Generation) void {
    const org = epoch.champion.?;
    zig_neat.experiment.printActivationDepth(allocator, rand, org, true) catch |err| {
        neat_log.err("Failed to print activation depth of the winner, reason: {any}\n", .{err});
    };
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    if (zig_neat.experiment.writeGenomePlain(allocator, io, genome_file, out_dir, org, epoch, &path_buf)) |path| {
        neat_log.info("Generation #{d} winner's genome dumped to: {s}\n", .{ epoch.id, path });
    } else |err| {
        neat_log.err("Failed to dump winner organism's genome, reason: {any}\n", .{err});
    }
    // the winner's phenotype as a DOT graph
    if (zig_neat.experiment.writeGenomeDot(allocator, io, genome_file, out_dir, org, epoch, &path_buf)) |path| {
        neat_log.info("Generation #{d} winner's phenome DOT graph dumped to: {s}\n", .{ epoch.id, path });
    } else |err| {
        neat_log.err("Failed to dump winner organism's phenome DOT graph, reason: {any}\n", .{err});
    }
    // the winner's phenotype as a Cytoscape JSON graph
    if (zig_neat.experiment.writeGenomeCytoscapeJson(allocator, io, genome_file, out_dir, org, epoch, &path_buf)) |path| {
        neat_log.info("Generation #{d} winner's phenome Cytoscape JSON graph dumped to: {s}\n", .{ epoch.id, path });
    } else |err| {
        neat_log.err("Failed to dump winner organism's phenome Cytoscape JSON graph, reason: {any}\n", .{err});
    }
}

/// The command line options: `--out <dir>`, `--log_level <debug|info|warn|error>` and `--seed <n>` (-1 = the current time).
const BuildOptions = struct {
    /// The output directory to store results.
    out: []const u8 = "out",
    /// The logger level, overriding the one set in the options.
    log_level: ?neat_log.Level = null,
    /// The seed for the random number generator; -1 uses the current time.
    seed: i64 = -1,
};

/// Runs the XOR experiment with the options from the command line.
pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const cli_args = try argsParser.parseForCurrentProcess(BuildOptions, init, .print);
    defer cli_args.deinit();
    const cli = cli_args.options;

    var opts: *Options = try Options.neat.readFile(allocator, init.io, "data/basic_xor.neat");
    defer opts.deinit(allocator);
    // the command line log level overrides the one set in the options
    if (cli.log_level) |level| neat_log.init(level);

    // initialize Genome from file
    var start_genome = try Genome.neat.readFile(allocator, init.io, "data/xorstartgenes");
    defer start_genome.deinit(allocator);

    // back up the results of a previous run and create the output directory
    var backup_path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const backup_path = zig_neat.experiment.backupOutDir(allocator, init.io, cli.out, &backup_path_buf) catch |err| {
        neat_log.err("Failed to do previous results backup: {any}", .{err});
        return err;
    };
    if (backup_path) |path| neat_log.info("Previous results moved to: {s}\n", .{path});

    var experiment = try Experiment.init(allocator, 0);
    defer experiment.deinit(allocator);
    // the `.dat` file is named after the experiment
    experiment.name = "XOR";
    try experiment.trials.ensureTotalCapacityPrecise(allocator, opts.num_runs);

    var xor_evaluator: XorGenerationEvaluator = .{ .output_path = cli.out };

    const evaluator = GenerationEvaluator.init(&xor_evaluator);

    // the random seed (-1 = the current time). Any `std.Random` implementation can be seeded with it, since
    // `Experiment.execute` takes a `std.Random`.
    const rand_seed = zig_neat.experiment.resolveRandSeed(init.io, cli.seed);
    var prng = std.Random.DefaultPrng.init(rand_seed);

    experiment.rand_seed = rand_seed;
    try experiment.execute(allocator, init.io, prng.random(), opts, start_genome, evaluator, null);

    // print the experiment statistics, then the random seed used, so the run can be repeated with `--seed`
    var stdout_buf: [1024]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(init.io, &stdout_buf);
    try experiment.printStatistics(allocator, &stdout.interface);
    try stdout.interface.print("\n>>> Random seed: {d}\n", .{rand_seed});
    try stdout.interface.flush();

    // save the experiment data
    var dat_path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dat_path = try zig_neat.experiment.writeExperimentData(init.io, cli.out, experiment, &dat_path_buf);
    neat_log.info("Experiment data saved to: {s}\n", .{dat_path});

    // save the experiment results as NumPy NPZ
    var npz_path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const npz_path = try zig_neat.experiment.writeExperimentNpz(init.io, cli.out, experiment, &npz_path_buf);
    neat_log.info("Experiment results saved as NPZ to: {s}\n", .{npz_path});

    const res = experiment.avgWinnerStats();
    neat_log.info("avg_winner_stats: {any}\n", .{res});
    const avg_epoch_duration = experiment.avgEpochDuration();
    neat_log.debug("avg_epoch_duration: {d}\n", .{avg_epoch_duration});
}

fn expectInRange(value: f64, min: f64, max: f64) !void {
    try std.testing.expect(value >= min and value <= max);
}

fn runXorTest(allocator: std.mem.Allocator, io: std.Io, genome_path: []const u8, num_runs: usize) !void {
    var opts: *Options = try Options.neat.readFile(allocator, io, "data/basic_xor.neat");
    defer opts.deinit(allocator);
    var start_genome = try Genome.neat.readFile(allocator, io, genome_path);
    defer start_genome.deinit(allocator);

    opts.num_runs = num_runs;
    var experiment = try Experiment.init(allocator, 0);
    defer experiment.deinit(allocator);

    // goNEAT's tests write to `out/xor_test`; here the results go to a temporary directory
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const out_dir = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}/out", .{tmp.sub_path});
    defer allocator.free(out_dir);

    var xor_evaluator: XorGenerationEvaluator = .{ .output_path = out_dir };
    // the numbers will be different every time we run
    var prng = std.Random.DefaultPrng.init(std.testing.random_seed);
    try experiment.execute(allocator, io, prng.random(), opts, start_genome, GenerationEvaluator.init(&xor_evaluator), null);

    // Find winner statistics
    const stats = experiment.avgWinnerStats();
    try expectInRange(stats.avg_nodes, 5, 15);
    try expectInRange(stats.avg_genes, 7, 20);
    const max_evals: f64 = @floatFromInt(opts.pop_size * opts.num_generations);
    try std.testing.expect(stats.avg_evals < max_evals);
}

// The integration test running over multiple iterations in order to detect if any random errors occur.
test "XOR experiment" {
    try runXorTest(std.testing.allocator, std.testing.io, "data/xorstartgenes", 100);
}

// The XOR integration test for disconnected inputs.
test "XOR experiment with disconnected inputs" {
    try runXorTest(std.testing.allocator, std.testing.io, "data/xordisconnectedstartgenes", 40);
}
