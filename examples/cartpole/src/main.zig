const std = @import("std");
const zig_neat = @import("zigNEAT");

// const NeatLogger = zig_neat.NeatLogger;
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

// var logger = NeatLogger{ .log_level = std.log.Level.info };

const twelve_degrees: f64 = 12 * @as(f64, std.math.pi) / 180;

const CartPoleGenerationEvaluator = struct {
    // The flag to indicate if cart emulator should be started from random position
    random_start: bool = true,
    // The number of emulation steps to be done balancing pole to win
    win_balance_steps: usize = 500000,

    pub fn generationEvaluate(self: *CartPoleGenerationEvaluator, allocator: std.mem.Allocator, _: std.Io, rand: std.Random, opts: *Options, pop: *Population, epoch: *Generation) !void {
        // evaluate each organism on a test
        for (pop.organisms.items) |org| {
            const res = try self.orgEval(allocator, rand, org);
            std.log.debug("Organism: {d}\tComplexity: {d}\tFitness: {d}", .{ org.genotype.id, (try org.getPhenotype(allocator)).complexity(), org.fitness });
            // logger.debug("Organism: {d}\tComplexity: {d}\tFitness: {d}", .{ org.genotype.id, (try org.getPhenotype(allocator)).complexity(), org.fitness }, @src());

            if (res and (epoch.champion == null or org.fitness > epoch.champion.?.fitness)) {
                epoch.solved = true;
                epoch.winner_nodes = org.genotype.nodes.len;
                epoch.winner_genes = @as(usize, @intCast(org.genotype.extrons()));
                epoch.winner_evals = opts.pop_size * epoch.id + @as(usize, @intCast(org.genotype.id));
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

            // TODO: write winner's genome to file (not implemented yet)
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

    fn runCart(self: *CartPoleGenerationEvaluator, allocator: std.mem.Allocator, rand: std.Random, net: *Network) !usize {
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
            // Go logs a warning and ends up returning 1 step (ForwardSteps with depth -1 never activates)
            std.log.err("Failed to estimate maximal depth of the network with loop: {s}", .{@errorName(err)});
            return 1;
        };
        if (net_depth == 0) {
            // possibly disconnected - return minimal fitness score
            std.log.err("Failed to estimate maximal depth of the network with loop.\nUsing default depth: {d}", .{net_depth});
            // logger.err("Failed to estimate maximal depth of the network with loop.\nUsing default depth: {d}", .{net_depth}, @src());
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
                std.log.err("Failed to activate Network, reason: {s}", .{@errorName(err)});
                return 1;
            };
            if (!res) {
                // if it loops, exit returning only fitness of 1 step
                std.log.err("Failed to activate Network!", .{});
                // logger.err("Failed to activate Network!", .{}, @src());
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
    fn simulateAction(_: *CartPoleGenerationEvaluator, action: u8, x: *f64, x_dot: *f64, theta: *f64, theta_dot: *f64) void {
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

pub fn main(init: std.process.Init) !void {
    // var gpa = std.heap.DebugAllocator(.{}){};
    // defer std.debug.assert(gpa.deinit() == .ok);
    // const allocator = gpa.allocator();

    const allocator = std.heap.smp_allocator;
    var opts: *Options = try Options.readOptions(allocator, init.io, "data/pole1_1000.neat");
    defer opts.deinit(allocator);

    // initialize Genome
    var start_genome = try Genome.readFromFile(allocator, init.io, "data/pole1startgenes");
    defer start_genome.deinit(allocator);

    var experiment = try Experiment.init(allocator, 0);
    defer experiment.deinit(allocator);
    try experiment.trials.ensureTotalCapacityPrecise(allocator, opts.num_runs);

    var seed: [8]u8 = undefined;
    init.io.random(&seed);
    var prng = std.Random.DefaultPrng.init(std.mem.readInt(u64, &seed, .little));

    var cartpole_evaluator: CartPoleGenerationEvaluator = .{};

    const evaluator = GenerationEvaluator.init(&cartpole_evaluator);

    try experiment.execute(allocator, init.io, prng.random(), opts, start_genome, evaluator, null);

    // var res = experiment.avgWinnerStats();
}
