const std = @import("std");
const zigNEAT = @import("zigNEAT");
const retina_env = @import("environment.zig");
const retina = @import("retina.zig");
const RetinaGenerationEvaluator = retina.RetinaGenerationEvaluator;

const createRetinaDataset = @import("dataset.zig").createRetinaDataset;
const Options = zigNEAT.Options;
const Genome = zigNEAT.genetics.Genome;
const Experiment = zigNEAT.experiment.Experiment;
const GenerationEvaluator = zigNEAT.experiment.GenerationEvaluator;
const Environment = retina_env.Environment;

const species_target: usize = 15;
const species_compat_adjust_freq: usize = 10;
const use_leo = true;

pub fn main(init: std.process.Init) !void {
    var gpa = std.heap.DebugAllocator(.{}){};
    defer std.debug.assert(gpa.deinit() == .ok);
    const allocator = gpa.allocator();

    // const allocator = std.heap.smp_allocator;

    var seed: [8]u8 = undefined;
    init.io.random(&seed);
    var prng = std.Random.DefaultPrng.init(std.mem.readInt(u64, &seed, .little));

    // Load NEAT options
    var options = try Options.fromJson(allocator, init.io, "data/es_hyperneat.json");
    defer options.deinit(allocator);
    std.log.debug("read options sucessfully; num runs {d}\n", .{options.num_runs});

    var start_genome = try Genome.fromJson(allocator, init.io, "data/cppn_genome.json");
    defer start_genome.deinit(allocator);
    std.log.debug("read start_genome sucessfully\n", .{});

    // Load Modular Retina environment
    var experiment = try Experiment.init(allocator, 0);
    defer experiment.deinit(allocator);
    try experiment.trials.ensureTotalCapacityPrecise(allocator, options.num_runs);

    var env = try Environment.init(allocator, try createRetinaDataset(allocator), 4);
    defer env.deinit(allocator);

    var gen_eval = RetinaGenerationEvaluator{
        .env = env,
        .num_species_target = species_target,
        .use_leo = use_leo,
        .compat_adjust_freq = species_compat_adjust_freq,
    };

    const evaluator = GenerationEvaluator.init(&gen_eval);
    try experiment.execute(allocator, init.io, prng.random(), options, start_genome, evaluator, null);
}

test {
    _ = @import("dataset.zig");
    _ = @import("environment.zig");
    _ = @import("retina.zig");
}
