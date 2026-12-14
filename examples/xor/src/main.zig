const std = @import("std");
const zig_neat = @import("zigNEAT");

const NeatLogger = zig_neat.NeatLogger;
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
    pub fn generationEvaluate(_: *XorGenerationEvaluator, allocator: std.mem.Allocator, _: std.Io, _: std.Random, opts: *Options, pop: *Population, epoch: *Generation) !void {
        // Evaluate each organism on a test
        for (pop.organisms.items) |org| {
            const res = try orgEval(allocator, org);

            if (res and (epoch.champion == null or org.fitness > epoch.champion.?.fitness)) {
                epoch.solved = true;
                epoch.winner_nodes = org.genotype.nodes.len;
                epoch.winner_genes = @as(usize, @intCast(org.genotype.extrons()));
                epoch.winner_evals = opts.pop_size * epoch.id + @as(usize, @intCast(org.genotype.id));
                epoch.champion = org;
                // TODO: add functionality to write genome as JSON
                //if (epoch.winner_nodes == 5) {
                // You could dump out optimal genomes here if desired
                //}
            }
        }

        // Fill statistics about current epoch
        try epoch.fillPopulationStatistics(allocator, pop);

        // TODO: Only print to file every print_every generation

        if (epoch.solved) {
            // print winner organism
            var org: *Organism = epoch.champion.?;
            std.log.debug("Winner organism fitness: {d}\n", .{org.fitness});
            // std.log.debug("Winner organism fitness: {d}\n", .{org.fitness});

            const depth = try (try org.getPhenotype(allocator)).maxActivationDepthCapped(0);
            std.log.debug("Activation depth of the winner: {d}\n", .{depth});
            // std.log.debug("Activation depth of the winner: {d}\n", .{depth});

            // TODO: write winner's genome to file (not implemented yet)
        }
    }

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
            std.log.err("Network depth: {d} for organism: {d}\n", .{ net_depth, organism.genotype.id });
            // logger.err("Network depth: {d} for organism: {d}\n", .{ net_depth, organism.genotype.id }, @src());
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
                std.log.err("Failed to activate network at call to `forwardSteps`\n", .{});
                // logger.err("Failed to activate network at call to `forwardSteps`\n", .{}, @src());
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
            std.log.debug(">>>> Output activations: {any}\n", .{out});
            // std.log.debug(">>>> Output activations: {any}\n", .{out});
        } else {
            organism.is_winner = false;
        }

        return organism.is_winner;
    }
};

pub fn main(init: std.process.Init) !void {
    // var gpa = std.heap.DebugAllocator(.{}){};
    // defer std.debug.assert(gpa.deinit() == .ok);
    // const allocator = gpa.allocator();

    const allocator = std.heap.smp_allocator;
    var opts: *Options = try Options.readOptions(allocator, init.io, "data/basic_xor.neat");
    defer opts.deinit(allocator);

    // initialize Genome from file
    var start_genome = try Genome.readFromFile(allocator, init.io, "data/xorstartgenes");
    defer start_genome.deinit(allocator);

    var experiment = try Experiment.init(allocator, 0);
    defer experiment.deinit(allocator);
    try experiment.trials.ensureTotalCapacityPrecise(allocator, opts.num_runs);

    var xor_evaluator: XorGenerationEvaluator = .{};

    const evaluator = GenerationEvaluator.init(&xor_evaluator);

    var seed: [8]u8 = undefined;
    init.io.random(&seed);
    var prng = std.Random.DefaultPrng.init(std.mem.readInt(u64, &seed, .little));

    try experiment.execute(allocator, init.io, prng.random(), opts, start_genome, evaluator, null);

    const res = experiment.avgWinnerStats();
    std.log.info("avg_winner_stats: {any}\n", .{res});
    const avg_epoch_duration = experiment.avgEpochDuration();
    std.log.debug("avg_epoch_duration: {d}\n", .{avg_epoch_duration});
    // std.log.debug("avg_epoch_duration: {d}\n", .{avg_epoch_duration});
}
