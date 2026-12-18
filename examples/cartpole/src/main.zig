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
const Network = zig_neat.network.Network;

const twelve_degrees: f64 = 12 * @as(f64, std.math.pi) / 180;

const CartPoleGenerationEvaluator = struct {
    /// The output path to store execution results.
    output_path: []const u8,
    // The flag to indicate if cart emulator should be started from random position
    random_start: bool = true,
    // The number of emulation steps to be done balancing pole to win
    win_balance_steps: usize = 500000,

    /// Evaluates every organism of the population on the single pole balancing task, records the best winner as the
    /// epoch's champion, fills the epoch's statistics and dumps the population and the winner when due.
    pub fn generationEvaluate(self: *CartPoleGenerationEvaluator, allocator: std.mem.Allocator, io: std.Io, rand: std.Random, opts: *const Options, pop: *Population, epoch: *Generation) !void {
        // evaluate each organism on a test
        for (pop.organisms.items) |org| {
            const res = try self.orgEval(allocator, rand, org);
            neat_log.debug("Organism: {d}\tComplexity: {d}\tFitness: {d}", .{ org.genotype.id, (try org.getPhenotype(allocator)).complexity(), org.fitness });

            if (res and (epoch.champion == null or org.fitness > epoch.champion.?.fitness)) {
                epoch.solved = true;
                epoch.winner_nodes = org.genotype.nodes.len;
                epoch.winner_genes = @as(usize, @intCast(org.genotype.extrons()));
                epoch.winner_evals = opts.pop_size * epoch.id + @as(usize, @intCast(org.genotype.id));
                epoch.champion = org;
                if (epoch.winner_nodes == 7) {
                    // You could dump out optimal genomes here if desired
                    dumpOptimalGenome(allocator, io, "pole1_optimal", self.output_path, org, epoch);
                }
            }
        }

        // Fill statistics about current epoch
        try epoch.fillPopulationStatistics(allocator, pop);

        // Only print to file every print_every generation
        if (shouldDumpPopulation(opts, epoch)) try dumpPopulation(allocator, io, self.output_path, pop, epoch);

        if (epoch.solved) {
            // print winner organism's statistics and dump its genome
            dumpWinner(allocator, io, rand, "pole1_winner_genome", self.output_path, epoch);
        }
    }

    fn orgEval(self: *CartPoleGenerationEvaluator, allocator: std.mem.Allocator, rand: std.Random, org: *Organism) !bool {
        // Try to balance a pole now
        const fitness = self.runCart(allocator, rand, (try org.getPhenotype(allocator))) catch return false;
        org.fitness = @as(f64, @floatFromInt(fitness));

        // Decide if it's a winner
        if (org.fitness >= @as(f64, @floatFromInt(self.win_balance_steps))) {
            org.is_winner = true;
        }

        // adjust fitness to be in range [0;1]
        if (org.is_winner) {
            org.fitness = 1;
            org.error_value = 0;
        } else if (org.fitness == 0) {
            org.error_value = 1.0;
        } else {
            // we use logarithmic scale because most cart runs fail to early within ~100 steps, but
            // we test against 500'000 balancing steps
            const log_steps = @log(@as(f64, @floatFromInt(self.win_balance_steps)));
            org.error_value = (log_steps - @log(org.fitness)) / log_steps;
            org.fitness = 1 - org.error_value;
        }

        return org.is_winner;
    }

    fn runCart(self: *const CartPoleGenerationEvaluator, allocator: std.mem.Allocator, rand: std.Random, net: *const Network) !usize {
        var x: f64 = 0; // cart position, meters
        var x_dot: f64 = 0; // cart velocity
        var theta: f64 = 0; // pole angle, radians
        var theta_dot: f64 = 0; // pole angular velocity

        if (self.random_start) {
            // random starting position
            x = @as(f64, @floatFromInt(@mod(@as(i32, @intCast(rand.int(i31))), 4800))) / 1000 - 2.4;
            x_dot = @as(f64, @floatFromInt(@mod(@as(i32, @intCast(rand.int(i31))), 2000))) / 1000 - 1;
            theta = @as(f64, @floatFromInt(@mod(@as(i32, @intCast(rand.int(i31))), 400))) / 1000 - 0.2;
            theta_dot = @as(f64, @floatFromInt(@mod(@as(i32, @intCast(rand.int(i31))), 3000))) / 1000 - 1.5;
        }

        const net_depth = net.maxActivationDepthCapped(0) catch |err| {
            // log a warning and take 1 step
            neat_log.warn("Failed to estimate maximal depth of the network with loop: {s}", .{@errorName(err)});
            return 1;
        };
        if (net_depth == 0) {
            // possibly disconnected - return minimal fitness score
            neat_log.warn("Failed to estimate maximal depth of the network with loop.\nUsing default depth: {d}", .{net_depth});
            return 1;
        }

        var in = try allocator.alloc(f64, 5);
        defer allocator.free(in);
        var steps: usize = 0;
        while (steps < self.win_balance_steps) : (steps += 1) {
            // setup the input layer based on the four inputs
            in[0] = 1; // bias
            in[1] = (x + 2.4) / 4.8;
            in[2] = (x_dot + 0.75) / 1.5;
            in[3] = (theta + twelve_degrees) / 0.41;
            in[4] = (theta_dot + 1) / 2;
            net.loadSensors(in);

            // activate the network based on the input
            const res = net.forwardSteps(allocator, net_depth) catch |err| {
                neat_log.debug("Failed to activate Network, reason: {s}", .{@errorName(err)});
                return 1;
            };
            if (!res) {
                // if it loops, exit returning only fitness of 1 step
                neat_log.debug("Failed to activate Network!", .{});
                return 1;
            }

            // decide which way to push via which output unit is greater
            var action: u8 = 1;
            if (net.outputs[0].activation > net.outputs[1].activation) {
                action = 0;
            }

            // apply action to the simulated cart_pole
            self.simulateAction(action, &x, &x_dot, &theta, &theta_dot);

            // Check for failure.  If so, return steps
            if (x < -2.4 or x > 2.4 or theta < -twelve_degrees or theta > twelve_degrees) {
                return steps;
            }
        }
        return steps;
    }

    // Taken directly from the pole simulator written by Richard Sutton and Charles Anderson.
    // This simulator uses normalized, continuous inputs instead of discretizing the input space.
    //   - Takes an action (0 or 1) and the current values of the
    //   - four state variables and updates their values by estimating the state
    //   - TAU seconds later.
    fn simulateAction(_: *const CartPoleGenerationEvaluator, action: u8, x: *f64, x_dot: *f64, theta: *f64, theta_dot: *f64) void {
        const x_copy = x.*;
        const x_dot_copy = x_dot.*;
        const theta_copy = theta.*;
        const theta_dot_copy = theta_dot.*;
        // The cart pole configuration values
        const gravity: f64 = 9.8;
        const mass_cart: f64 = 1;
        const mass_pole: f64 = 0.5;
        const total_mass: f64 = mass_cart + mass_pole;
        const length: f64 = 0.5; // actually half the pole's length
        const pole_mass_length: f64 = mass_pole * length;
        const force_mag: f64 = 10;
        const tau = 0.02; // seconds between state updates
        const four_thirds: f64 = 1.3333333333333;

        var force = -force_mag;
        if (action > 0) {
            force = force_mag;
        }

        const cos_theta = @cos(theta_copy);
        const sin_theta = @sin(theta_copy);

        const temp = (force + pole_mass_length * theta_dot_copy * theta_dot_copy * sin_theta) / total_mass;

        const theta_acc = (gravity * sin_theta - cos_theta * temp) / (length * (four_thirds - mass_pole * cos_theta * cos_theta / total_mass));

        const x_acc = temp - pole_mass_length * theta_acc * cos_theta / total_mass;

        // update the four state variables, using Euler's method
        x.* = x_copy + tau * x_dot_copy;
        x_dot.* = x_dot_copy + tau * x_acc;
        theta.* = theta_copy + tau * theta_dot_copy;
        theta_dot.* = theta_dot_copy + tau * theta_acc;
    }
};

/// Parallel version of `CartPoleGenerationEvaluator`: the organisms of a generation are evaluated by a pool of
/// `max_workers` workers.
const CartPoleParallelGenerationEvaluator = struct {
    base: CartPoleGenerationEvaluator,
    /// The maximal number of concurrent workers.
    max_workers: usize = 50,

    /// Shared state of the workers evaluating one generation.
    const WorkerCtx = struct {
        organisms: []*Organism,
        /// The winner flag of each organism, by index in `organisms`.
        winners: []bool,
        /// The index of the next organism to evaluate.
        next: std.atomic.Value(usize) = .init(0),
        mu: std.Io.Mutex = .init,
        /// The first error returned by a worker, if any.
        err: ?anyerror = null,
    };

    fn worker(self: *CartPoleParallelGenerationEvaluator, allocator: std.mem.Allocator, io: std.Io, seed: u64, ctx: *WorkerCtx) std.Io.Cancelable!void {
        // std.Random is not thread safe, so each worker gets its own PRNG seeded from the shared one
        // (goNEAT's workers share the global, goroutine-safe `rand`).
        var prng = std.Random.DefaultPrng.init(seed);
        while (true) {
            const i = ctx.next.fetchAdd(1, .monotonic);
            if (i >= ctx.organisms.len) return;
            ctx.winners[i] = self.base.orgEval(allocator, prng.random(), ctx.organisms[i]) catch |err| {
                try ctx.mu.lock(io);
                defer ctx.mu.unlock(io);
                if (ctx.err == null) ctx.err = err;
                return;
            };
        }
    }

    /// Evaluates the organisms of the population on the worker pool, then records the winner, fills the epoch's
    /// statistics and dumps the results as `CartPoleGenerationEvaluator.generationEvaluate` does. Returns
    /// `error.DuplicateOrganismId` if two organisms share a genome ID.
    pub fn generationEvaluate(self: *CartPoleParallelGenerationEvaluator, allocator: std.mem.Allocator, io: std.Io, rand: std.Random, opts: *const Options, pop: *Population, epoch: *Generation) !void {
        const organisms = pop.organisms.items;
        // refuse duplicate genome IDs, which would map two organisms to one result
        var ids: std.AutoHashMapUnmanaged(i64, void) = .empty;
        defer ids.deinit(allocator);
        for (organisms) |org| {
            const gop = try ids.getOrPut(allocator, org.genotype.id);
            if (gop.found_existing) {
                neat_log.err("organism with {d} already exists in mapping", .{org.genotype.id});
                return error.DuplicateOrganismId;
            }
        }

        const winners = try allocator.alloc(bool, organisms.len);
        defer allocator.free(winners);
        @memset(winners, false);
        var ctx: WorkerCtx = .{ .organisms = organisms, .winners = winners };

        const workers = @max(self.max_workers, 1);
        const seeds = try allocator.alloc(u64, workers);
        defer allocator.free(seeds);
        for (seeds) |*seed| seed.* = rand.int(u64);

        // create pool of workers
        var group: std.Io.Group = .init;
        for (seeds) |seed| {
            group.concurrent(io, worker, .{ self, allocator, io, seed, &ctx }) catch {
                // concurrency unavailable, fallback to async
                group.async(io, worker, .{ self, allocator, io, seed, &ctx });
            };
        }
        // wait for evaluation results
        try group.await(io);
        if (ctx.err) |err| return err;

        // goNEAT reads the results in the order the workers finish; here they are read in population order
        for (organisms, winners) |org, winner| {
            if (winner and (epoch.champion == null or org.fitness > epoch.champion.?.fitness)) {
                epoch.solved = true;
                epoch.winner_nodes = org.genotype.nodes.len;
                epoch.winner_genes = @as(usize, @intCast(org.genotype.extrons()));
                epoch.winner_evals = opts.pop_size * epoch.id + @as(usize, @intCast(org.genotype.id));
                epoch.champion = org;
                org.is_winner = true;
            }
        }

        // Fill statistics about current epoch
        try epoch.fillPopulationStatistics(allocator, pop);

        // Only print to file every print_every generation
        if (shouldDumpPopulation(opts, epoch)) try dumpPopulation(allocator, io, self.base.output_path, pop, epoch);

        if (epoch.solved) {
            // print winner organism's statistics and dump its genome
            dumpWinner(allocator, io, rand, "pole1_winner_genome", self.base.output_path, epoch);
        }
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

/// Logs the activation depth and paths of the epoch's winner, then writes its genome and its phenotype's Cytoscape JSON
/// graph to the trial's output directory; errors are logged.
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
    // the winner's phenotype as a Cytoscape JSON graph
    if (zig_neat.experiment.writeGenomeCytoscapeJson(allocator, io, genome_file, out_dir, org, epoch, &path_buf)) |path| {
        neat_log.info("Generation #{d} winner's phenome Cytoscape JSON graph dumped to: {s}\n", .{ epoch.id, path });
    } else |err| {
        neat_log.err("Failed to dump winner organism's phenome Cytoscape JSON graph, reason: {any}\n", .{err});
    }
}

/// The experiments this example runs.
const ExperimentName = enum { cart_pole, cart_pole_parallel };

/// The command line options: `--experiment <cart_pole|cart_pole_parallel>`, `--out <dir>`, `--max_workers <n>`, `--log_level <debug|info|warn|error>`
/// and `--seed <n>` (-1 = the current time).
const BuildOptions = struct {
    /// The output directory to store results.
    out: []const u8 = "out",
    experiment: ExperimentName = .cart_pole,
    /// The maximum number of concurrent workers.
    max_workers: usize = 50,
    /// The logger level, overriding the one set in the options.
    log_level: ?neat_log.Level = null,
    /// The seed for the random number generator; -1 uses the current time.
    seed: i64 = -1,
};

/// Runs the single pole balancing experiment with the options from the command line.
pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const cli_args = try argsParser.parseForCurrentProcess(BuildOptions, init, .print);
    defer cli_args.deinit();
    const cli = cli_args.options;

    var opts: *Options = try Options.neat.readFile(allocator, init.io, "data/pole1_1000.neat");
    defer opts.deinit(allocator);
    // the command line log level overrides the one set in the options
    if (cli.log_level) |level| neat_log.init(level);

    // initialize Genome
    var start_genome = try Genome.neat.readFile(allocator, init.io, "data/pole1startgenes");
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
    experiment.name = @tagName(cli.experiment);
    try experiment.trials.ensureTotalCapacityPrecise(allocator, opts.num_runs);

    // the random seed (-1 = the current time). Any `std.Random` implementation can be seeded with it, since
    // `Experiment.execute` takes a `std.Random`.
    const rand_seed = zig_neat.experiment.resolveRandSeed(init.io, cli.seed);
    var prng = std.Random.DefaultPrng.init(rand_seed);

    // 1'500'000 balancing steps to win (the test uses 500'000)
    const base: CartPoleGenerationEvaluator = .{ .output_path = cli.out, .random_start = true, .win_balance_steps = 1500000 };
    var cartpole_evaluator = base;
    var parallel_evaluator: CartPoleParallelGenerationEvaluator = .{ .base = base, .max_workers = cli.max_workers };
    const evaluator = switch (cli.experiment) {
        .cart_pole => GenerationEvaluator.init(&cartpole_evaluator),
        .cart_pole_parallel => GenerationEvaluator.init(&parallel_evaluator),
    };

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

    // var res = experiment.avgWinnerStats();
}

fn expectInRange(value: f64, min: f64, max: f64) !void {
    try std.testing.expect(value >= min and value <= max);
}

fn countSolvedTrials(experiment: *const Experiment) usize {
    var solved: usize = 0;
    for (experiment.trials.items) |t| {
        if (t.solved()) solved += 1;
    }
    return solved;
}

// The integration test running over multiple iterations.
test "CartPole generation evaluator" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var opts: *Options = try Options.neat.readFile(allocator, io, "data/pole1_1000.neat");
    defer opts.deinit(allocator);
    var start_genome = try Genome.neat.readFile(allocator, io, "data/pole1startgenes");
    defer start_genome.deinit(allocator);

    opts.num_runs = 100;
    var experiment = try Experiment.init(allocator, 0);
    defer experiment.deinit(allocator);

    // goNEAT's test writes to `out/pole1_test`; here the results go to a temporary directory
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const out_dir = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}/out", .{tmp.sub_path});
    defer allocator.free(out_dir);

    var cartpole_evaluator: CartPoleGenerationEvaluator = .{ .output_path = out_dir, .random_start = true, .win_balance_steps = 500000 };
    // the numbers will be different every time we run
    var prng = std.Random.DefaultPrng.init(std.testing.random_seed);
    try experiment.execute(allocator, io, prng.random(), opts, start_genome, GenerationEvaluator.init(&cartpole_evaluator), null);

    // Find winner statistics
    const stats = experiment.avgWinnerStats();
    try expectInRange(stats.avg_nodes, 7, 10);
    try expectInRange(stats.avg_genes, 10, 20);
    const max_evals: f64 = @floatFromInt(opts.pop_size * opts.num_generations);
    try std.testing.expect(stats.avg_evals < max_evals);

    const solved = countSolvedTrials(experiment);
    try std.testing.expect(solved > 0);
}
