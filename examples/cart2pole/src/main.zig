const std = @import("std");
const argsParser = @import("args");
const zig_neat = @import("zigNEAT");

// const NeatLogger = zig_neat.NeatLogger;
const Population = zig_neat.genetics.Population;
const Organism = zig_neat.genetics.Organism;
const Options = zig_neat.Options;
const EpochExecutorType = zig_neat.EpochExecutorType;
const GenomeCompatibilityMethod = zig_neat.GenomeCompatibilityMethod;
const GenerationEvaluator = zig_neat.experiment.GenerationEvaluator;
const Genome = zig_neat.genetics.Genome;
const Species = zig_neat.genetics.Species;
const Experiment = zig_neat.experiment.Experiment;
const Generation = zig_neat.experiment.Generation;
const NodeActivationType = zig_neat.math.NodeActivationType;
const Network = zig_neat.network.Network;
const speciesMaxFitnessSort = zig_neat.genetics.speciesMaxFitnessSort;

const thirty_six_degress: f64 = 36 * @as(f64, std.math.pi) / 180;

// maximal number of time steps for Markov experiment
const markov_max_steps: f64 = 100000;

// maximal number of time steps for Non-Markov long run
const non_markov_long_max_steps: f64 = 100000;

// maximal number of time steps for Non-Markov generalization run
const non_markov_generalization_max_steps: f64 = 1000;

// var logger = NeatLogger{ .log_level = std.log.Level.info };

const ActionType = enum(u8) {
    continuous,
    discrete,
};

const Cart2PoleData = struct {
    // flag indicating whether to apply Markov evaluation variant
    markov: bool = false,
    // flag indicating whether to use continuous activation or discrete
    action_type: ActionType = .continuous,
};

const CartPole = struct {
    // flag indicating that we are executing Markov experiment setup (known velocities information)
    is_markov: bool = false,
    // flag that we are looking at the champion in Non-Markov experiment
    non_markov_long: bool = false,
    // flag that we are testing champion's generalization
    generalization_test: bool = false,
    // state of the system (x, ∆x/∆t, θ1, ∆θ1/∆t, θ2, ∆θ2/∆t)
    state: []f64,
    // number of balanced time steps passed for current organism evaluation
    balanced_time_steps: usize = 0,
    jiggle_step: []f64 = undefined,

    // Queues used for Gruau's fitness which damps oscillations
    cart_pos_sum: f64 = 0,
    cart_velocity_sum: f64 = 0,
    pole_pos_sum: f64 = 0,
    pole_velocity_sum: f64 = 0,

    pub fn init(allocator: std.mem.Allocator, markov: bool) !*CartPole {
        const self: *CartPole = try allocator.create(CartPole);
        self.* = .{
            .is_markov = markov,
            .state = try allocator.alloc(f64, 6),
            .jiggle_step = try allocator.alloc(f64, 1000),
        };
        return self;
    }

    pub fn deinit(self: *CartPole, allocator: std.mem.Allocator) void {
        allocator.free(self.state);
        allocator.free(self.jiggle_step);
        allocator.destroy(self);
    }

    pub fn evalNet(self: *CartPole, allocator: std.mem.Allocator, net: *Network, action_type: ActionType) !f64 {
        var non_markov_max = non_markov_generalization_max_steps;
        if (self.non_markov_long) {
            non_markov_max = non_markov_long_max_steps;
        }
        self.resetState();

        // max depth of the network to be activated
        const net_depth = net.maxActivationDepthCapped(0) catch |err| {
            std.log.warn("Failed to estimate activation depth of the network, skipping evaluation: {}", .{err});
            return 0;
        };

        if (net_depth == 0) {
            // disconnected - assign minimal fitness to not completely exclude organism from evolution
            // returning only fitness of 1 step
            if (self.is_markov) {
                return 1;
            } else {
                return 0.0001;
            }
        }

        if (self.is_markov) {
            var input = try allocator.alloc(f64, 7);
            defer allocator.free(input);

            var steps: f64 = 0;
            while (steps < markov_max_steps) : (steps += 1) {
                input[0] = (self.state[0] + 2.4) / 4.8;
                input[1] = (self.state[1] + 1) / 2;
                input[2] = (self.state[2] + thirty_six_degress) / (thirty_six_degress * 2); // 0.52
                input[3] = (self.state[3] + 1) / 2;
                input[4] = (self.state[4] + thirty_six_degress) / (thirty_six_degress * 2); // 0.52
                input[5] = (self.state[5] + 1) / 2;
                input[6] = 0.5;

                net.loadSensors(input);

                // activate the network based on the input
                const res = try net.activateSteps(allocator, net_depth);
                if (!res) {
                    // If it loops, exit returning only fitness of 1 step
                    std.log.warn("Failed to activate Network!", .{});
                    // logger.err("Failed to activate Network!", .{}, @src());
                    return 1;
                }

                var action = net.outputs[0].activation;
                if (action_type == .discrete) {
                    // make action values discrete
                    if (action < 0.5) {
                        action = 0;
                    } else {
                        action = 1;
                    }
                }
                try self.performAction(allocator, action, @as(usize, @intFromFloat(steps)));
                if (self.outsideBounds()) break; // stop if failure
            }
            return steps;
        } else {
            var input = try allocator.alloc(f64, 4);
            defer allocator.free(input);

            var steps: f64 = 0;
            while (steps < non_markov_max) : (steps += 1) {
                input[0] = self.state[0] / 4.8;
                input[1] = self.state[2] / 0.52;
                input[2] = self.state[4] / 0.52;
                input[3] = 1;

                net.loadSensors(input);
                // activate the network based on the input
                const res = try net.activateSteps(allocator, net_depth);
                if (!res) {
                    // If it loops, exit returning only fitness of 1 step
                    return 0.0001;
                }

                var action = net.outputs[0].activation;
                if (action_type == .discrete) {
                    // make action values discrete
                    if (action < 0.5) {
                        action = 0;
                    } else {
                        action = 1;
                    }
                }
                try self.performAction(allocator, action, @as(usize, @intFromFloat(steps)));
                if (self.outsideBounds()) break; // stop if failure
            }

            // If we are generalizing we just need to balance it for a while
            if (self.generalization_test) {
                return @as(f64, @floatFromInt(self.balanced_time_steps));
            }

            // Sum last 100
            var jiggle_total: f64 = 0;
            if (steps >= 100 and !self.non_markov_long) {
                // Adjust for array bounds and count
                var count: usize = @as(usize, @intFromFloat(steps - 100));
                while (count < @as(usize, @intFromFloat(steps))) : (count += 1) {
                    jiggle_total += self.jiggle_step[count];
                }
            }
            if (!self.non_markov_long) {
                var non_markov_fitness: f64 = undefined;
                if (self.balanced_time_steps >= 100) {
                    // F = 0.1f1 + 0.9f2
                    non_markov_fitness = 0.1 * @as(f64, @floatFromInt(self.balanced_time_steps)) / 1000 + 0.9 * 0.75 / jiggle_total;
                } else {
                    // F = t / 1000
                    non_markov_fitness = 0.1 * @as(f64, @floatFromInt(self.balanced_time_steps)) / 1000;
                    std.log.debug("Balanced time steps: {d}, jiggle: {d} ***\n", .{ self.balanced_time_steps, jiggle_total });
                    // logger.debug("Balanced time steps: {d}, jiggle: {d} ***\n", .{ self.balanced_time_steps, jiggle_total }, @src());
                }
                return non_markov_fitness;
            } else {
                return steps;
            }
        }
    }

    fn performAction(self: *CartPole, allocator: std.mem.Allocator, action: f64, step_num: usize) !void {
        const tau: f64 = 0.01; // ∆t = 0.01s

        // Apply action to the simulated cart-pole
        // Runge-Kutta 4th order integration method
        var dydx = try allocator.alloc(f64, 6);
        defer allocator.free(dydx);
        for (dydx) |*v| v.* = 0;
        var i: usize = 0;
        while (i < 2) : (i += 1) {
            dydx[0] = self.state[1];
            dydx[2] = self.state[3];
            dydx[4] = self.state[5];
            self.step(action, self.state, dydx);
            self.rk4(action, dydx, self.state, tau);
        }

        // Record this state
        self.cart_pos_sum += @abs(self.state[0]);
        self.cart_velocity_sum += @abs(self.state[1]);
        self.pole_pos_sum += @abs(self.state[2]);
        self.pole_velocity_sum += @abs(self.state[3]);

        if (step_num < 1000) {
            self.jiggle_step[step_num] = @abs(self.state[0]) + @abs(self.state[1]) + @abs(self.state[2]) + @abs(self.state[3]);
        }

        if (!self.outsideBounds()) {
            self.balanced_time_steps += 1;
        }
    }

    fn step(_: *CartPole, action: f64, st: []f64, derivs: []f64) void {
        const mup: f64 = 0.000002;
        const gravity: f64 = -9.8;
        const force_mag: f64 = 10; // [N]
        const mass_cart: f64 = 1; // [kg]

        const mass_pole1: f64 = 1; // [kg]
        const length1: f64 = 0.5; // [m] - actually half the first pole's length

        const mass_pole2: f64 = 0.1; // [kg]
        const length2: f64 = 0.05; // [m] - actually half the second pole's length

        const force = (action - 0.5) * force_mag * 2;
        const cos_theta1 = @cos(st[2]);
        const sin_theta1 = @sin(st[2]);
        const g_sin_theta1 = gravity * sin_theta1;
        const cos_theta2 = @cos(st[4]);
        const sin_theta2 = @sin(st[4]);
        const g_sin_theta2 = gravity * sin_theta2;

        const ml1 = length1 * mass_pole1;
        const ml2 = length2 * mass_pole2;
        const temp1 = mup * st[3] / ml1;
        const temp2 = mup * st[5] / ml2;
        const fi1 = (ml1 * st[3] * st[3] * sin_theta1) + (0.75 * mass_pole1 * cos_theta1 * (temp1 + g_sin_theta1));
        const fi2 = (ml2 * st[5] * st[5] * sin_theta2) + (0.75 * mass_pole2 * cos_theta2 * (temp2 + g_sin_theta2));
        const mi1 = mass_pole1 * (1 - (0.75 * cos_theta1 * cos_theta1));
        const mi2 = mass_pole2 * (1 - (0.75 * cos_theta2 * cos_theta2));

        derivs[1] = (force + fi1 + fi2) / (mi1 + mi2 + mass_cart);
        derivs[3] = -0.75 * (derivs[1] * cos_theta1 + g_sin_theta1 + temp1) / length1;
        derivs[5] = -0.75 * (derivs[1] * cos_theta2 + g_sin_theta2 + temp2) / length2;
    }

    fn rk4(self: *CartPole, f: f64, dydx: []f64, yout: []f64, tau: f64) void {
        var yt: [6]f64 = @splat(0);
        var dym: [6]f64 = @splat(0);
        var dyt: [6]f64 = @splat(0);
        const hh = tau * 0.5;
        const h6 = tau / 6;
        var i: usize = 0;
        while (i < 6) : (i += 1) {
            yt[i] = yout[i] + hh * dydx[i];
        }
        self.step(f, &yt, &dyt);

        dyt[0] = yt[1];
        dyt[2] = yt[3];
        dyt[4] = yt[5];
        i = 0;
        while (i < 6) : (i += 1) {
            yt[i] = yout[i] + hh * dyt[i];
        }
        self.step(f, &yt, &dym);

        dym[0] = yt[1];
        dym[2] = yt[3];
        dym[4] = yt[5];
        i = 0;
        while (i < 6) : (i += 1) {
            yt[i] = yout[i] + tau * dym[i];
            dym[i] += dyt[i];
        }
        self.step(f, &yt, &dyt);

        dyt[0] = yt[1];
        dyt[2] = yt[3];
        dyt[4] = yt[5];
        i = 0;
        while (i < 6) : (i += 1) {
            yout[i] = yout[i] + h6 * (dydx[i] + dyt[i] + 2.0 * dym[i]);
        }
    }

    fn outsideBounds(self: *CartPole) bool {
        const failure_angle: f64 = thirty_six_degress;
        return self.state[0] < -2.4 or self.state[0] > 2.4 or self.state[2] < -failure_angle or self.state[2] > failure_angle or self.state[4] < -failure_angle or self.state[4] > failure_angle;
    }

    fn resetState(self: *CartPole) void {
        if (self.is_markov) {
            // Clear all fitness records
            self.cart_pos_sum = 0;
            self.cart_velocity_sum = 0;
            self.pole_pos_sum = 0;
            self.pole_velocity_sum = 0;
            for (self.state) |*v| {
                v.* = 0;
            }
        } else if (!self.generalization_test) {
            // The long run non-markov test
            for (self.state, 0..) |_, i| {
                if (i == 2) {
                    self.state[i] = @as(f64, std.math.pi) / 180; // one_degree
                } else {
                    self.state[i] = 0;
                }
            }
        }
        self.balanced_time_steps = 0; // Always count # of balanced time steps
    }
};

const Cart2PoleGenerationEvaluator = struct {
    data: *Cart2PoleData,

    pub fn generationEvaluate(self: *Cart2PoleGenerationEvaluator, allocator: std.mem.Allocator, _: std.Io, _: std.Random, opts: *Options, pop: *Population, epoch: *Generation) !void {
        var cart_pole = try CartPole.init(allocator, self.data.markov);
        defer cart_pole.deinit(allocator);

        for (pop.organisms.items) |org| {
            const winner = try self.orgEval(allocator, org, cart_pole);
            if (winner and (epoch.champion == null or org.fitness > epoch.champion.?.fitness)) {
                // This will be winner in Markov case
                epoch.solved = true;
                epoch.winner_nodes = org.genotype.nodes.len;
                epoch.winner_genes = @as(usize, @intCast(org.genotype.extrons()));
                epoch.winner_evals = opts.pop_size * epoch.id + @as(usize, @intCast(org.genotype.id));
                epoch.champion = org;
                org.is_winner = true;
            }
        }

        // Check for winner in Non-Markov case
        if (!self.data.markov) {
            // The best individual (i.e. the one with the highest fitness value) of every generation is tested for
            // its ability to balance the system for a longer time period. If a potential solution passes this test
            // by keeping the system balanced for 100’000 time steps, the so called generalization score(GS) of this
            // particular individual is calculated. This score measures the potential of a controller to balance the
            // system starting from different initial conditions. It's calculated with a series of experiments, running
            // over 1000 time steps, starting from 625 different initial conditions.
            // The initial conditions are chosen by assigning each value of the set Ω = [0.05 0.25 0.5 0.75 0.95] to
            // each of the states x, ∆x/∆t, θ1 and ∆θ1/∆t, scaled to the range of the variables.The short pole angle θ2
            // and its angular velocity ∆θ2/∆t are set to zero. The GS is then defined as the number of successful runs
            // from the 625 initial conditions and an individual is defined as a solution if it reaches a generalization
            // score of 200 or more.

            // Sort the species by max organism fitness in descending order - the highest fitness first
            const sorted_species: []*Species = try allocator.alloc(*Species, pop.species.items.len);
            defer allocator.free(sorted_species);
            @memcpy(sorted_species, pop.species.items);
            std.mem.sort(*Species, sorted_species, {}, speciesMaxFitnessSort);
            std.mem.reverse(*Species, sorted_species);

            // First update what is checked and unchecked
            var curr_species: ?*Species = undefined;
            for (sorted_species, 0..) |_, i| {
                curr_species = sorted_species[i];
                const max = curr_species.?.computeMaxAndAvgFitness();
                if (max.max > curr_species.?.max_fitness_ever) {
                    curr_species.?.is_checked = false;
                }
            }

            // Now find first (most fit) species that is unchecked
            curr_species = null;
            for (sorted_species, 0..) |_, i| {
                curr_species = sorted_species[i];
                if (!curr_species.?.is_checked) {
                    break;
                }
            }

            if (curr_species == null) {
                curr_species = sorted_species[0];
            }

            // Remember it was checked
            curr_species.?.is_checked = true;

            // the organism champion
            var champion = curr_species.?.findChampion();
            const champion_fitness = champion.?.fitness;

            // Now check to make sure the champion can do 100,000 evaluations
            cart_pole.non_markov_long = true;
            cart_pole.generalization_test = false;

            const long_run_passed = try self.orgEval(allocator, champion.?, cart_pole);
            if (long_run_passed) {
                // the champion passed non-Markov long test, start generalization
                cart_pole.non_markov_long = false;
                cart_pole.generalization_test = true;

                // Given that the champion passed long run test, now run it on generalization tests running
                // over 1000 time steps, starting from 625 different initial conditions

                const state_vals = [_]f64{ 0.05, 0.25, 0.5, 0.75, 0.95 };
                var generalization_score: usize = 0;
                for (0..state_vals.len) |s0c| {
                    for (0..state_vals.len) |s1c| {
                        for (0..state_vals.len) |s2c| {
                            for (0..state_vals.len) |s3c| {
                                cart_pole.state[0] = state_vals[s0c] * 4.32 - 2.16;
                                cart_pole.state[1] = state_vals[s1c] * 2.70 - 1.35;
                                cart_pole.state[2] = state_vals[s2c] * 0.12566304 - 0.06283152; // 0.06283152 = 3.6 degrees
                                cart_pole.state[3] = state_vals[s3c] * 0.30019504 - 0.15009752; // 0.15009752 = 8.6 degrees
                                // The short pole angle and its angular velocity are set to zero.
                                cart_pole.state[4] = 0;
                                cart_pole.state[5] = 0;

                                // The champion needs to be flushed here because it may have
                                // leftover activation from its last test run that could affect
                                // its recurrent memory
                                _ = try (try champion.?.getPhenotype(allocator)).flush();
                                const generalized = try self.orgEval(allocator, champion.?, cart_pole);
                                if (generalized) {
                                    generalization_score += 1;
                                    std.log.info("x: {d}, xv: {d}, t1: {d}, t2: {d}, angle: {d}", .{ cart_pole.state[0], cart_pole.state[1], cart_pole.state[2], cart_pole.state[4], thirty_six_degress });
                                    // logger.debug("x: {d}, xv: {d}, t1: {d}, t2: {d}, angle: {d}", .{ cart_pole.state[0], cart_pole.state[1], cart_pole.state[2], cart_pole.state[4], thirty_six_degress }, @src());
                                }
                            }
                        }
                    }
                }

                if (generalization_score >= 200) {
                    // The generalization test winner
                    std.log.info("The non-Markov champion found! (Generalization Score = {d})", .{generalization_score});
                    // logger.info("The non-Markov champion found! (Generalization Score = {d})", .{generalization_score}, @src());

                    champion.?.fitness = @as(f64, @floatFromInt(generalization_score));
                    champion.?.is_winner = true;
                    epoch.solved = true;
                    epoch.winner_nodes = champion.?.genotype.nodes.len;
                    epoch.winner_genes = @as(usize, @intCast(champion.?.genotype.extrons()));
                    epoch.winner_evals = opts.pop_size * epoch.id + @as(usize, @intCast(champion.?.genotype.id));
                    epoch.champion = champion.?;
                } else {
                    std.log.info("The non-Markov champion unable to generalize", .{});
                    // logger.info("The non-Markov champion missed the 100'000 run test", .{}, @src());
                    champion.?.fitness = champion_fitness; // Restore champ's fitness
                    champion.?.is_winner = false;
                }
            } else {
                std.log.info("The non-Markov champion missed the 100'000 run test", .{});
                // logger.info("The non-Markov champion missed the 100'000 run test", .{}, @src());
                champion.?.fitness = champion_fitness; // Restore champ's fitness
                champion.?.is_winner = false;
            }
        }

        // Fill statistics about current epoch
        try epoch.fillPopulationStatistics(allocator, pop);

        // TODO: Only print to file every print_every generation
        if (epoch.solved) {
            // print winner organism
            var org: *Organism = epoch.champion.?;
            const depth = try (try org.getPhenotype(allocator)).maxActivationDepthCapped(0);
            std.log.debug("Activation depth of the winner: {d}\n", .{depth});

            // TODO: write winner's genome to file (not implemented yet)
        }
    }

    fn orgEval(self: *Cart2PoleGenerationEvaluator, allocator: std.mem.Allocator, org: *Organism, cart_pole: *CartPole) !bool {
        var winner = false;
        // Try to balance a pole now
        org.fitness = try cart_pole.evalNet(allocator, (try org.getPhenotype(allocator)), self.data.action_type);

        std.log.debug("Organism {d}\tfitness: {d}", .{ org.genotype.id, org.fitness });
        // logger.debug("Organism {d}\tfitness: {d}", .{ org.genotype.id, org.fitness }, @src());

        // DEBUG CHECK if organism is damaged
        if (!(cart_pole.non_markov_long and cart_pole.generalization_test) and org.checkChampionChildDamaged()) {
            std.log.warn("ORGANISM DEGRADED:\n{any}", .{org.genotype});
            // logger.warn("ORGANISM DEGRADED:\n{any}", .{org.genotype}, @src());
        }

        // Decide if it's a winner, in Markov Case
        if (cart_pole.is_markov) {
            if (org.fitness >= markov_max_steps) {
                winner = true;
                org.fitness = 1;
                org.error_value = 0;
            } else {
                // use linear scale
                org.error_value = (markov_max_steps - org.fitness) / markov_max_steps;
                org.fitness = 1 - org.error_value;
            }
        } else if (cart_pole.non_markov_long) {
            // if doing the long test non-markov
            if (org.fitness >= non_markov_long_max_steps) {
                winner = true;
            }
        } else if (cart_pole.generalization_test) {
            if (org.fitness >= non_markov_generalization_max_steps) {
                winner = true;
            }
        }
        return winner;
    }
};

/// Parallel version of `Cart2PoleGenerationEvaluator` (goNEAT `cartDoublePoleParallelGenerationEvaluator`): the
/// organisms of a generation are evaluated by a pool of `max_workers` workers, each with its own `CartPole`
/// simulator. As in goNEAT, it doesn't run the non-Markov champion's long run and generalization tests.
const Cart2PoleParallelGenerationEvaluator = struct {
    base: Cart2PoleGenerationEvaluator,
    /// The maximal number of concurrent workers.
    max_workers: usize = 50,

    /// Shared state of the workers evaluating one generation.
    const WorkerCtx = struct {
        organisms: []*Organism,
        /// The winner flag of each organism, by index in `organisms`.
        winners: []bool,
        /// The index of the next organism to evaluate (Go's jobs channel).
        next: std.atomic.Value(usize) = .init(0),
        mu: std.Io.Mutex = .init,
        /// The first error returned by a worker, if any.
        err: ?anyerror = null,
    };

    fn setError(ctx: *WorkerCtx, io: std.Io, err: anyerror) std.Io.Cancelable!void {
        try ctx.mu.lock(io);
        defer ctx.mu.unlock(io);
        if (ctx.err == null) ctx.err = err;
    }

    fn worker(self: *Cart2PoleParallelGenerationEvaluator, allocator: std.mem.Allocator, io: std.Io, ctx: *WorkerCtx) std.Io.Cancelable!void {
        // create simulator environment
        var cart_pole = CartPole.init(allocator, self.base.data.markov) catch |err| return setError(ctx, io, err);
        defer cart_pole.deinit(allocator);
        cart_pole.non_markov_long = false;
        cart_pole.generalization_test = false;

        // execute evaluation jobs
        while (true) {
            const i = ctx.next.fetchAdd(1, .monotonic);
            if (i >= ctx.organisms.len) return;
            ctx.winners[i] = self.base.orgEval(allocator, ctx.organisms[i], cart_pole) catch |err| return setError(ctx, io, err);
        }
    }

    pub fn generationEvaluate(self: *Cart2PoleParallelGenerationEvaluator, allocator: std.mem.Allocator, io: std.Io, _: std.Random, opts: *Options, pop: *Population, epoch: *Generation) !void {
        const organisms = pop.organisms.items;
        // as goNEAT's organism mapping, refuse duplicate genome IDs
        var ids: std.AutoHashMapUnmanaged(i64, void) = .empty;
        defer ids.deinit(allocator);
        for (organisms) |org| {
            const gop = try ids.getOrPut(allocator, org.genotype.id);
            if (gop.found_existing) {
                std.log.err("organism with {d} already exists in mapping", .{org.genotype.id});
                return error.DuplicateOrganismId;
            }
        }

        const winners = try allocator.alloc(bool, organisms.len);
        defer allocator.free(winners);
        @memset(winners, false);
        var ctx: WorkerCtx = .{ .organisms = organisms, .winners = winners };

        // create pool of workers
        var group: std.Io.Group = .init;
        for (0..@max(self.max_workers, 1)) |_| {
            group.concurrent(io, worker, .{ self, allocator, io, &ctx }) catch {
                // concurrency unavailable, fallback to async
                group.async(io, worker, .{ self, allocator, io, &ctx });
            };
        }
        // wait for evaluation results
        try group.await(io);
        if (ctx.err) |err| return err;

        // goNEAT reads the results in the order the workers finish; here they are read in population order
        for (organisms, winners) |org, winner| {
            if (winner and (epoch.champion == null or org.fitness > epoch.champion.?.fitness)) {
                // This will be winner in Markov case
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

        if (epoch.solved) {
            // print winner organism's statistics
            var org: *Organism = epoch.champion.?;
            const depth = try (try org.getPhenotype(allocator)).maxActivationDepthCapped(0);
            std.log.debug("Activation depth of the winner: {d}\n", .{depth});
        }
    }
};

/// The experiments this example runs (goNEAT executor's `-experiment` values).
const ExperimentName = enum { cart_2pole_markov, @"cart_2pole_non-markov", cart_2pole_markov_parallel };

/// The command line options: `--experiment <name>` and `--max_workers <n>`.
const BuildOptions = struct {
    experiment: ExperimentName = .cart_2pole_markov,
    /// The maximum number of concurrent workers (goNEAT executor's `-max_workers`, default 50).
    max_workers: usize = 50,
};

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const cli_args = try argsParser.parseForCurrentProcess(BuildOptions, init, .print);
    defer cli_args.deinit();
    const cli = cli_args.options;
    const markov = cli.experiment != .@"cart_2pole_non-markov";
    const options_path = if (markov) "data/pole2_markov.neat" else "data/pole2_non-markov.neat";
    const genome_path = if (markov) "data/pole2_markov_startgenes" else "data/pole2_non-markov_startgenes";

    var opts: *Options = try Options.readOptions(allocator, init.io, options_path);
    defer opts.deinit(allocator);

    // initialize Genome
    var start_genome = try Genome.readFromFile(allocator, init.io, genome_path);
    defer start_genome.deinit(allocator);

    var experiment = try Experiment.init(allocator, 0);
    defer experiment.deinit(allocator);
    try experiment.trials.ensureTotalCapacityPrecise(allocator, opts.num_runs);

    var seed: [8]u8 = undefined;
    init.io.random(&seed);
    var prng = std.Random.DefaultPrng.init(std.mem.readInt(u64, &seed, .little));

    var ctx = Cart2PoleData{
        .markov = markov,
        .action_type = .continuous,
    };

    var cart2pole_eval = Cart2PoleGenerationEvaluator{
        .data = &ctx,
    };
    var parallel_eval = Cart2PoleParallelGenerationEvaluator{
        .base = cart2pole_eval,
        .max_workers = cli.max_workers,
    };

    const evaluator = switch (cli.experiment) {
        .cart_2pole_markov, .@"cart_2pole_non-markov" => GenerationEvaluator.init(&cart2pole_eval),
        .cart_2pole_markov_parallel => GenerationEvaluator.init(&parallel_eval),
    };

    try experiment.execute(allocator, init.io, prng.random(), opts, start_genome, evaluator, null);

    const res = experiment.avgWinnerStats();
    std.log.info("avg_winner_stats: {any}\n", .{res});
}

fn expectInRange(value: f64, min: f64, max: f64) !void {
    try std.testing.expect(value >= min and value <= max);
}

fn countSolvedTrials(experiment: *Experiment) usize {
    var solved: usize = 0;
    for (experiment.trials.items) |t| {
        if (t.solved()) solved += 1;
    }
    return solved;
}

const Cart2PoleTestBounds = struct { min_nodes: f64, max_nodes: f64, min_genes: f64, max_genes: f64 };

/// Runs a 5 trials experiment; `parallel_workers` selects the parallel evaluator with that many workers.
fn runCart2PoleTest(options_path: []const u8, genome_path: []const u8, markov: bool, parallel_workers: ?usize, bounds: Cart2PoleTestBounds) !void {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var opts: *Options = try Options.readOptions(allocator, io, options_path);
    defer opts.deinit(allocator);
    var start_genome = try Genome.readFromFile(allocator, io, genome_path);
    defer start_genome.deinit(allocator);

    opts.num_runs = 5;
    var experiment = try Experiment.init(allocator, 0);
    defer experiment.deinit(allocator);

    var ctx = Cart2PoleData{ .markov = markov, .action_type = .continuous };
    var cart2pole_eval = Cart2PoleGenerationEvaluator{ .data = &ctx };
    var parallel_eval = Cart2PoleParallelGenerationEvaluator{ .base = cart2pole_eval, .max_workers = parallel_workers orelse 1 };
    const evaluator = if (parallel_workers != null) GenerationEvaluator.init(&parallel_eval) else GenerationEvaluator.init(&cart2pole_eval);
    // to make sure we have predictable results
    var prng = std.Random.DefaultPrng.init(423);
    try experiment.execute(allocator, io, prng.random(), opts, start_genome, evaluator, null);

    // Find winner statistics
    const stats = experiment.avgWinnerStats();
    try expectInRange(stats.avg_nodes, bounds.min_nodes, bounds.max_nodes);
    try expectInRange(stats.avg_genes, bounds.min_genes, bounds.max_genes);
    const max_evals: f64 = @floatFromInt(opts.pop_size * opts.num_generations);
    try std.testing.expect(stats.avg_evals < max_evals);

    const solved = countSolvedTrials(experiment);
    try std.testing.expect(solved > 0);
}

// Run double pole-balancing experiment with Markov environment setup
// (goNEAT `TestCartDoublePoleGenerationEvaluator_GenerationEvaluateMarkov`).
test "Cart2Pole generation evaluator Markov" {
    try runCart2PoleTest("data/pole2_markov.neat", "data/pole2_markov_startgenes", true, null, .{ .min_nodes = 8, .max_nodes = 40, .min_genes = 7, .max_genes = 50 });
}

// Run double pole-balancing experiment with Non-Markov environment setup
// (goNEAT `TestCartDoublePoleGenerationEvaluator_GenerationEvaluateNonMarkov`).
// goNEAT also logs the best generalization score from the trials' champions; zig-NEAT frees each trial's
// population when the trial ends, so champions can't be read back after `execute` returns.
test "Cart2Pole generation evaluator Non-Markov" {
    try runCart2PoleTest("data/pole2_non-markov.neat", "data/pole2_non-markov_startgenes", false, null, .{ .min_nodes = 5, .max_nodes = 40, .min_genes = 5, .max_genes = 50 });
}

// Run double pole-balancing experiment with Markov environment setup using the parallel evaluator with 50 workers
// (goNEAT `TestCartDoublePoleParallelGenerationEvaluator_GenerationEvaluate_Markov`).
test "Cart2Pole parallel generation evaluator Markov" {
    try runCart2PoleTest("data/pole2_markov.neat", "data/pole2_markov_startgenes", true, 50, .{ .min_nodes = 8, .max_nodes = 40, .min_genes = 7, .max_genes = 50 });
}
