const std = @import("std");
const zig_neat = @import("zigNEAT");
const neat_log = zig_neat.log;
const retina_env = @import("environment.zig");
const createRetinaDataset = @import("dataset.zig").createRetinaDataset;

const Solver = zig_neat.network.Solver;
const Environment = retina_env.Environment;
const VisualObject = retina_env.VisualObject;
const MappedEvolvableSubstrateLayout = zig_neat.cppn.MappedEvolvableSubstrateLayout;
const EvolvableSubstrateLayout = zig_neat.cppn.EvolvableSubstrateLayout;
const EvolvableSubstrate = zig_neat.cppn.EvolvableSubstrate;
const SubstrateGraphMLBuilder = zig_neat.cppn.SubstrateGraphMLBuilder;
const Options = zig_neat.Options;
const Population = zig_neat.genetics.Population;
const Organism = zig_neat.genetics.Organism;
const Network = zig_neat.network.Network;
const Generation = zig_neat.experiment.Generation;

/// The fitness of an organism without errors; with an error sum `e`, the fitness is `max_fitness / (1 + e²)`.
pub const max_fitness: f64 = 1000;
/// The constant value of the substrate bias input.
pub const bias_input: f64 = 1.0;
/// The output target of a valid pattern; an invalid pattern's target is its negation.
pub const valid_target: f64 = 1.0;
/// The distance charged for a pattern when the substrate network fails to relax: the largest possible distance, with
/// both outputs at the far end from their targets. A network that does not settle is scored as wrong, not removed.
pub const unrelaxed_distance: f64 = 2 * 2 * valid_target;

/// The amount the compatibility threshold is moved by when adjusting the number of species.
pub const compatability_threshold_step: f64 = 0.1;
/// The lowest compatibility threshold set when adjusting the number of species.
pub const compatability_threshold_min_value: f64 = 0.3;

/// Whether to log the error, fitness, sizes and timings of every evaluated organism.
pub const debug = true;

/// Returns the seconds elapsed since `start` (for the timing logs).
fn secondsSince(io: std.Io, start: std.Io.Timestamp) f64 {
    const ns = start.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds();
    return @as(f64, @floatFromInt(ns)) / std.time.ns_per_s;
}

/// Returns the organism's phenotype, logging the error when it can't be built.
fn phenotypeOf(allocator: std.mem.Allocator, org: *Organism) !*Network {
    return org.getPhenotype(allocator) catch |err| {
        neat_log.err("Failed to get organism Phenotype, reason: {s}", .{@errorName(err)});
        return err;
    };
}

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

/// Logs the activation depth and paths of the epoch's winner, then writes its genome to the trial's output directory;
/// errors are logged.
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
}

/// Writes the winner's substrate graph to `<out_dir>/<trial id>/retina_substrate_graph_winner_<nodes>-<edges>.xml` in
/// GraphML; errors are logged.
fn dumpWinnerSubstrate(io: std.Io, out_dir: []const u8, epoch: *const Generation, graph: *const SubstrateGraphMLBuilder) void {
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = writeSubstrateGraph(io, out_dir, epoch, graph, &path_buf) catch |err| {
        neat_log.err("Failed to dump winner substrate, reason: {any}\n", .{err});
        return;
    };
    neat_log.info("Generation #{d} winner's substrate dumped to: {s}\n", .{ epoch.id, path });
}

fn writeSubstrateGraph(io: std.Io, out_dir: []const u8, epoch: *const Generation, graph: *const SubstrateGraphMLBuilder, path_buf: []u8) ![]const u8 {
    var path_writer: std.Io.Writer = .fixed(path_buf);
    try zig_neat.experiment.createOutDirForTrial(&path_writer, out_dir, epoch.trial_id);
    try path_writer.print("/retina_substrate_graph_winner_{d}-{d}.xml", .{ graph.nodesCount(), graph.edgesCount() });
    const path = path_writer.buffered();
    var file = try zig_neat.utils.getWritableFile(io, path);
    defer file.close(io);
    var buf: [4096]u8 = undefined;
    var writer = file.writer(io, &buf);
    try graph.write(&writer.interface);
    try writer.interface.flush();
    return path;
}

/// Evaluates organisms on the modular retina problem: each organism's CPPN builds an ES-HyperNEAT substrate network,
/// which must tell whether the patterns on the left and right halves of the retina are valid for that side.
pub const RetinaGenerationEvaluator = struct {
    /// The output path to store execution results.
    output_path: []const u8,
    /// The retina environment, with the data set of visual objects.
    env: *Environment,
    /// The target number of species to be maintained.
    num_species_target: usize,
    /// The number of epochs between adjustments of the species compatibility threshold.
    compat_adjust_freq: usize,

    /// Evaluates every organism of the population on the retina data set, records the best winner as the epoch's
    /// champion, fills the epoch's statistics and dumps the population, the winner and its substrate graph when due. If
    /// the epoch isn't solved and isn't the last, the compatibility threshold is adjusted toward the species target.
    pub fn generationEvaluate(self: *RetinaGenerationEvaluator, allocator: std.mem.Allocator, io: std.Io, rand: std.Random, opts: *Options, pop: *Population, epoch: *Generation) !void {
        // Evaluate each organism on a test
        var max_population_fitness: f64 = 0.0;
        var best_link_count: usize = 0;
        var best_node_count: usize = 0;
        var best_substrate_solver: ?Solver = null;
        const start_time = std.Io.Clock.awake.now(io);
        // the substrate graph of the epoch's champion (goESHyperNEAT keeps it in the organism's data)
        var champion_graph: ?*SubstrateGraphMLBuilder = null;
        defer {
            if (best_substrate_solver != null) {
                best_substrate_solver.?.deinit(allocator);
            }
            if (champion_graph) |g| g.deinit(allocator);
        }

        for (pop.organisms.items) |org| {
            // Abort the generation if any organism fails to evaluate.
            const res = try self.orgEval(allocator, io, opts, org);
            const is_winner = res.is_winner;
            var solver = res.solver;
            var graph = res.graph;
            defer if (graph) |g| g.deinit(allocator);

            if (org.fitness > max_population_fitness) {
                max_population_fitness = org.fitness;
                const phenotype = try phenotypeOf(allocator, org);
                best_link_count = @intCast(phenotype.linkCount());
                best_node_count = @intCast(phenotype.nodeCount());
                if (best_substrate_solver) |bss| {
                    bss.deinit(allocator);
                }
                best_substrate_solver = solver;
            } else {
                // free solver
                solver.deinit(allocator);
            }

            if (is_winner and (epoch.champion == null or org.fitness > epoch.champion.?.fitness)) {
                epoch.solved = true;
                epoch.winner_nodes = org.genotype.nodes.len;
                epoch.winner_genes = @as(usize, @intCast(org.genotype.extrons()));
                epoch.winner_evals = opts.pop_size * epoch.id + @as(usize, @intCast(org.genotype.id));
                epoch.champion = org;
                if (champion_graph) |g| g.deinit(allocator);
                champion_graph = graph;
                graph = null;
                if (epoch.winner_nodes == 9) {
                    // You could dump out optimal genomes here if desired
                    dumpOptimalGenome(allocator, io, "retina_optimal", self.output_path, org, epoch);
                }
            }
        }

        // Fill statistics about current epoch
        try epoch.fillPopulationStatistics(allocator, pop);

        // Only print to file every print_every generation
        if (shouldDumpPopulation(opts, epoch)) try dumpPopulation(allocator, io, self.output_path, pop, epoch);

        if (epoch.solved) {
            // print winner organism and dump its genome and substrate graph
            dumpWinner(allocator, io, rand, "retina_cppn_winner", self.output_path, epoch);
            if (champion_graph) |g| dumpWinnerSubstrate(io, self.output_path, epoch, g);
        } else if (epoch.id < opts.num_generations - 1) {
            const species_count = pop.species.items.len;
            // adjust species count by keeping it constant
            adjustSpeciesNumber(species_count, epoch.id, self.compat_adjust_freq, self.num_species_target, opts);
            neat_log.info("{d} species -> {d} organisms [compatibility threshold: {d:.1}, target: {d}]\nbest CPNN organism [fitness: {d:.2}, links: {d}, nodes: {d}], best solver [links: {d}, nodes: {d}], population evaluation time: {d:.3}s", .{ species_count, pop.organisms.items.len, opts.compat_threshold, self.num_species_target, max_population_fitness, best_link_count, best_node_count, if (best_substrate_solver) |bss| @as(i64, @intCast(bss.linkCount())) else -1, if (best_substrate_solver) |bss| @as(i64, @intCast(bss.nodeCount())) else -1, secondsSince(io, start_time) });
        }
    }

    const OrgEvalRes = struct {
        is_winner: bool = false,
        solver: Solver,
        /// The substrate graph of the solver if the organism is a winner; the caller owns it.
        graph: ?*SubstrateGraphMLBuilder = null,
    };

    fn orgEval(self: *const RetinaGenerationEvaluator, allocator: std.mem.Allocator, io: std.Io, opts: *const Options, organism: *Organism) !OrgEvalRes {
        // get CPPN phenotype network
        const cppn = try organism.getPhenotype(allocator);

        // create substrate layout
        // left pixels + bias + right pixels: the bias input sits between the two retinas, at the centre of the input
        // row (the bias node at the origin in Risi & Stanley 2012; PUREPLES appends a constant bias input too)
        const input_count = self.env.input_size * 2 + 1;
        const layout: EvolvableSubstrateLayout = .init(try MappedEvolvableSubstrateLayout.init(allocator, input_count, 2));

        // create ES-HyperNEAT solver
        const hyperneat_ctx = opts.hyperneat_ctx.?;
        var substr = try EvolvableSubstrate.initWithBias(allocator, layout, hyperneat_ctx.substrate_activator, hyperneat_ctx.outputActivator(), hyperneat_ctx.cppn_bias);
        defer substr.deinit(allocator);
        var graph = try SubstrateGraphMLBuilder.init(allocator, "retina ES-HyperNEAT", false);
        errdefer graph.deinit(allocator);
        const create_solver_time = std.Io.Clock.awake.now(io);
        var solver = try substr.createNetworkSolver(allocator, cppn, graph.builder(), opts);
        errdefer solver.deinit(allocator);
        const create_solver_elapsed = secondsSince(io, create_solver_time);
        // Evaluate the detector ANN against 256 combinations of the left and the right visual objects
        // at correct and incorrect sides of retina
        const start_time = std.Io.Clock.awake.now(io);
        var error_sum: f64 = 0;
        var count: f64 = 0;
        var detection_error_count: f64 = 0;
        for (self.env.visual_objects) |left_object| {
            for (self.env.visual_objects) |right_object| {
                // Evaluate outputted predictions
                const res = try self.evalNetwork(allocator, solver, left_object, right_object);
                error_sum += res.distance;
                count += 1;
                if (res.misclassified) {
                    detection_error_count += 1;
                }
                // flush solver
                const flushed = try solver.flush();
                if (!flushed) {
                    neat_log.debug("failed to flush solver after evaluation\n", .{});
                    return error.FailedToFlushSolver;
                }
            }
        }

        const elapsed = secondsSince(io, start_time);

        // Calculate the fitness score
        // F = 1000 / (1 + E^2), where E is the summed distance of the outputs from the targets over all patterns
        // (Risi & Stanley 2012)
        const fitness = max_fitness / (1 + error_sum * error_sum);
        const avg_error = error_sum / count;
        // solved when every pattern is classified correctly on both sides
        var is_winner = false;
        if (detection_error_count == 0) {
            is_winner = true;
            neat_log.debug("Found a winner!\n", .{});
        }
        // Save properties to organism struct
        organism.is_winner = is_winner;
        organism.error_value = avg_error;
        organism.fitness = fitness;
        if (debug) {
            neat_log.info("Average error: {d:.6}, errors sum: {d:.6}, fitness: {d:.6}, false detections: {d:.0} from: {d:.0}", .{ avg_error, error_sum, fitness, detection_error_count, count });
            neat_log.info("Substrate: nodes = {d}, edges = {d} | CPPN phenotype: nodes = {d}, edges = {d}", .{ solver.nodeCount(), solver.linkCount(), cppn.nodeCount(), cppn.linkCount() });
            neat_log.info("Substrate: evaluation time = {d:.3}s, create solver time = {d:.3}s", .{ elapsed, create_solver_elapsed });
        }
        // keep the solver graph of a winner
        if (!is_winner) graph.deinit(allocator);
        return .{ .is_winner = is_winner, .solver = solver, .graph = if (is_winner) graph else null };
    }

    fn evalNetwork(_: *const RetinaGenerationEvaluator, allocator: std.mem.Allocator, solver: Solver, left_object: *const VisualObject, right_object: *const VisualObject) !PredictionResult {
        // flush current network state
        _ = try solver.flush();

        // Create input by joining data from left and right visual objects
        var inputs: std.ArrayList(f64) = .empty;
        defer inputs.deinit(allocator);
        try inputs.appendSlice(allocator, left_object.data);
        try inputs.append(allocator, bias_input);
        try inputs.appendSlice(allocator, right_object.data);

        // run evaluation
        try solver.loadSensors(inputs.items);

        // Propagate activation
        const activation_steps: usize = 1000;
        const relaxed = try solver.relax(allocator, activation_steps, 0.1);
        if (!relaxed) {
            // not an error: the organism gets the maximal loss
            neat_log.debug("failed to relax network solver of the ES substrate\n", .{});
            return .{ .distance = unrelaxed_distance, .misclassified = true };
        }

        // get outputs and evaluate against ground truth
        const outs = try solver.readOutputs(allocator);
        defer allocator.free(outs);
        return evalPredictions(outs, left_object, right_object);
    }
};

/// Parallel version of `RetinaGenerationEvaluator`: the organisms of a generation are evaluated by a pool of
/// `max_workers` workers. Each evaluation builds its own substrate and solver, so the workers share only read-only
/// state (the environment and the options).
pub const RetinaParallelGenerationEvaluator = struct {
    /// The sequential evaluator, which evaluates each organism and holds the output path and species settings.
    base: RetinaGenerationEvaluator,
    /// The maximal number of concurrent workers (values below 1 are treated as 1).
    max_workers: usize = 1,

    /// The evaluation result of one organism.
    const EvalResult = struct {
        winner: bool = false,
        solver_links: usize = 0,
        solver_nodes: usize = 0,
        /// The substrate graph of a winner's solver.
        graph: ?*SubstrateGraphMLBuilder = null,
    };

    /// Shared state of the workers evaluating one generation.
    const WorkerCtx = struct {
        organisms: []*Organism,
        /// The result of each organism, by index in `organisms`.
        results: []EvalResult,
        /// The index of the next organism to evaluate.
        next: std.atomic.Value(usize) = .init(0),
        mu: std.Io.Mutex = .init,
        /// The first error returned by a worker, if any.
        err: ?anyerror = null,
    };

    fn worker(self: *const RetinaParallelGenerationEvaluator, allocator: std.mem.Allocator, io: std.Io, opts: *const Options, ctx: *WorkerCtx) std.Io.Cancelable!void {
        // goESHyperNEAT gives each worker a private copy of the evaluator; zig-NEAT's evaluator has no mutable
        // state used during evaluation, so the workers share it.
        while (true) {
            const i = ctx.next.fetchAdd(1, .monotonic);
            if (i >= ctx.organisms.len) return;
            var res = self.base.orgEval(allocator, io, opts, ctx.organisms[i]) catch |err| {
                try ctx.mu.lock(io);
                defer ctx.mu.unlock(io);
                if (ctx.err == null) ctx.err = err;
                return;
            };
            ctx.results[i] = .{ .winner = res.is_winner, .solver_links = res.solver.linkCount(), .solver_nodes = res.solver.nodeCount(), .graph = res.graph };
            res.solver.deinit(allocator);
        }
    }

    /// Evaluates a population of organisms in parallel on the retina experiment.
    pub fn generationEvaluate(self: *RetinaParallelGenerationEvaluator, allocator: std.mem.Allocator, io: std.Io, rand: std.Random, opts: *Options, pop: *Population, epoch: *Generation) !void {
        const start_time = std.Io.Clock.awake.now(io);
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

        const results = try allocator.alloc(EvalResult, organisms.len);
        defer {
            for (results) |res| if (res.graph) |g| g.deinit(allocator);
            allocator.free(results);
        }
        @memset(results, .{});
        var ctx: WorkerCtx = .{ .organisms = organisms, .results = results };

        var group: std.Io.Group = .init;
        for (0..@max(self.max_workers, 1)) |_| {
            group.concurrent(io, worker, .{ self, allocator, io, opts, &ctx }) catch {
                // concurrency unavailable, fallback to async
                group.async(io, worker, .{ self, allocator, io, opts, &ctx });
            };
        }
        try group.await(io);
        if (ctx.err) |err| return err;

        var max_population_fitness: f64 = 0.0;
        var best_link_count: usize = 0;
        var best_node_count: usize = 0;
        var best_solver_links: i64 = -1;
        var best_solver_nodes: i64 = -1;
        var champion_graph: ?*SubstrateGraphMLBuilder = null;

        // goESHyperNEAT reads the results in the order the workers finish; here they are read in population order
        for (organisms, results) |org, res| {
            if (org.fitness > max_population_fitness) {
                max_population_fitness = org.fitness;
                const phenotype = try phenotypeOf(allocator, org);
                best_link_count = @intCast(phenotype.linkCount());
                best_node_count = @intCast(phenotype.nodeCount());
                best_solver_links = @intCast(res.solver_links);
                best_solver_nodes = @intCast(res.solver_nodes);
            }

            if (res.winner and (epoch.champion == null or org.fitness > epoch.champion.?.fitness)) {
                epoch.solved = true;
                epoch.winner_nodes = org.genotype.nodes.len;
                epoch.winner_genes = @as(usize, @intCast(org.genotype.extrons()));
                epoch.winner_evals = opts.pop_size * epoch.id + @as(usize, @intCast(org.genotype.id));
                epoch.champion = org;
                org.is_winner = true;
                champion_graph = res.graph;
            }
        }

        // Fill statistics about current epoch
        try epoch.fillPopulationStatistics(allocator, pop);

        if (shouldDumpPopulation(opts, epoch)) try dumpPopulation(allocator, io, self.base.output_path, pop, epoch);

        if (epoch.solved) {
            // print winner organism and dump its genome and substrate graph
            dumpWinner(allocator, io, rand, "retina_cppn_winner", self.base.output_path, epoch);
            if (champion_graph) |g| dumpWinnerSubstrate(io, self.base.output_path, epoch, g);
        } else if (epoch.id < opts.num_generations - 1) {
            const species_count = pop.species.items.len;
            // adjust species count by keeping it constant
            adjustSpeciesNumber(species_count, epoch.id, self.base.compat_adjust_freq, self.base.num_species_target, opts);
            neat_log.info("{d} species -> {d} organisms [compatibility threshold: {d:.1}, target: {d}]\nbest CPNN organism [fitness: {d:.2}, links: {d}, nodes: {d}], best solver [links: {d}, nodes: {d}], population evaluation time: {d:.3}s", .{ species_count, pop.organisms.items.len, opts.compat_threshold, self.base.num_species_target, max_population_fitness, best_link_count, best_node_count, best_solver_links, best_solver_nodes, secondsSince(io, start_time) });
        }
    }
};

/// The result of evaluating the substrate outputs for one pair of the left and right objects.
const PredictionResult = struct {
    /// The summed absolute distance of both outputs from their targets.
    distance: f64,
    /// Whether either side is classified wrongly (an output on the wrong side of 0).
    misclassified: bool,
};

/// Evaluates the bipolar predictions for the left and right objects against targets of +1 (valid) and -1 (invalid),
/// as in the published retina experiments (Verbancsics & Stanley 2011, Risi & Stanley 2012): returns the summed
/// absolute distance of the outputs from the targets and whether the outputs, thresholded at 0, misclassify either side.
fn evalPredictions(predictions: []const f64, left_obj: *const VisualObject, right_obj: *const VisualObject) PredictionResult {
    var targets: [2]f64 = @splat(-valid_target);
    if (left_obj.side == .left or left_obj.side == .both) {
        targets[0] = valid_target;
    }
    if (right_obj.side == .right or right_obj.side == .both) {
        targets[1] = valid_target;
    }

    var res: PredictionResult = .{ .distance = 0, .misclassified = false };
    for (predictions[0..2], targets) |p, t| {
        res.distance += @abs(p - t);
        if ((p >= 0) != (t > 0)) res.misclassified = true;
    }
    neat_log.debug("[{d:.2}, {d:.2}] -> [{d:.2}, {d:.2}] distance: {d:.3}", .{ targets[0], targets[1], predictions[0], predictions[1], res.distance });
    return res;
}

fn adjustSpeciesNumber(species_count: usize, epoch_id: usize, adjust_frequency: usize, num_species_target: usize, opts: *Options) void {
    if (@mod(epoch_id, adjust_frequency) == 0) {
        if (species_count < num_species_target) {
            opts.compat_threshold -= compatability_threshold_step;
        } else if (species_count > num_species_target) {
            opts.compat_threshold += compatability_threshold_step;
        }

        // to avoid dropping too low
        if (opts.compat_threshold < compatability_threshold_min_value) {
            opts.compat_threshold = compatability_threshold_min_value;
        }
    }
}

test "evaluate prediction" {
    const allocator = std.testing.allocator;
    var sum_distance: f64 = 0;
    var misclassified: usize = 0;
    const dataset = try createRetinaDataset(allocator);
    defer {
        for (dataset) |vo| vo.deinit(allocator);
        allocator.free(dataset);
    }
    for (dataset) |left_object| {
        for (dataset) |right_object| {
            const pred: [2]f64 = @splat(valid_target);
            const res = evalPredictions(&pred, left_object, right_object);
            sum_distance += res.distance;
            if (res.misclassified) misclassified += 1;
        }
    }
    // answering "valid" everywhere is wrong for the 3 objects that are invalid on each side: 2 * 3 * 16 = 96 wrong
    // outputs, each 2 away from its target, over 256 - 13 * 13 = 87 misclassified pairs
    try std.testing.expectEqual(@as(f64, 192), sum_distance);
    try std.testing.expectEqual(@as(usize, 87), misclassified);

    // outputs are thresholded at 0, distances are taken from targets of +1 and -1
    const left = dataset[5]; // valid on the left side only
    const right = dataset[13]; // valid on the right side only
    const ok = evalPredictions(&.{ 0.5, 0.5 }, left, right);
    try std.testing.expectApproxEqAbs(@as(f64, 1), ok.distance, 1e-12);
    try std.testing.expect(!ok.misclassified);
    const wrong = evalPredictions(&.{ -1, 1 }, left, right);
    try std.testing.expectEqual(@as(f64, 2), wrong.distance);
    try std.testing.expect(wrong.misclassified);
}
