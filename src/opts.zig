const std = @import("std");
const math = @import("math/root.zig");
// const NeatLogger = @import("log.zig").NeatLogger;
const utils = @import("utils/utils.zig");
const readFile = utils.readFile;
const getReadableFile = utils.getReadableFile;
const getWritableFile = utils.getWritableFile;

const NodeActivationType = @import("math/activations.zig").NodeActivationType;

/// Defines the type of Epoch Executor to use.
pub const EpochExecutorType = enum {
    sequential,
    parallel,
};

/// Defines the method used to calculate Genome compatability.
pub const GenomeCompatibilityMethod = enum {
    linear,
    fast,
};

// pub const logger = &NeatLogger{ .log_level = std.log.Level.info };

/// The NEAT algorithm options.
pub const Options = struct {
    /// Probability of mutating single trait param.
    trait_param_mut_prob: f64 = 0,
    /// Power of mutation on single trait param.
    trait_mut_power: f64 = 0,
    /// Power of link weight mutation.
    weight_mut_power: f64 = 0,

    /// First of three global coefficients, which are used to determine the formula
    /// for computing the compatibility between 2 genomes.  The formula is:
    /// disjoint_coeff * pdg + excess_coeff * peg + mutdiff_coeff * mdmg.
    /// See the compatibility method in the Genome class for more info
    /// They can be thought of as the importance of disjoint Genes,
    /// excess Genes, and parametric difference between Genes of the
    /// same function, respectively.
    disjoint_coeff: f64 = 0,
    /// Second of three global coefficients, which are used to determine the formula
    /// for computing the compatibility between 2 genomes.  The formula is:
    /// disjoint_coeff * pdg + excess_coeff * peg + mutdiff_coeff * mdmg.
    /// See the compatibility method in the Genome class for more info
    /// They can be thought of as the importance of disjoint Genes,
    /// excess Genes, and parametric difference between Genes of the
    /// same function, respectively.
    excess_coeff: f64 = 0,
    /// Third of three global coefficients, which are used to determine the formula
    /// for computing the compatibility between 2 genomes.  The formula is:
    /// disjoint_coeff * pdg + excess_coeff * peg + mutdiff_coeff * mdmg.
    /// See the compatibility method in the Genome class for more info
    /// They can be thought of as the importance of disjoint Genes,
    /// excess Genes, and parametric difference between Genes of the
    /// same function, respectively.
    mut_diff_coeff: f64 = 0,

    /// Globabl value representing compatability threshold under
    /// which 2 Genomes are considered to be the same species.
    compat_threshold: f64 = 0,

    /// Globals used in the epoch cycle; mating, reproduction, etc...
    /// How much should age matter? gives fitness boost
    /// young age (niching). 1.0 = no age discrimination
    age_significance: f64 = 0,
    /// Percent of avg fitness for survival, how many get to
    /// reproduce based on survival_thres * pop_size.
    survival_thresh: f64 = 0,

    /// Probabilities of non-mating reproduction.
    mut_only_prob: f64 = 0,
    /// Probability of genome trait mutation.
    mut_random_trait_prob: f64 = 0,
    /// Probability  of link trait mutation.
    mut_link_trait_prob: f64 = 0,
    /// Probability of node trait mutation
    mut_node_trait_prob: f64 = 0,
    /// Probability of link weight value mutation
    mut_link_weights_prob: f64 = 0,
    /// Probability of enabling/disabling of specific link/gene.
    mut_toggle_enable_prob: f64 = 0,
    /// Probability of finding the first disabled gene and re-enabling it.
    mut_gene_reenable_prob: f64 = 0,
    /// Probability of adding new node.
    mut_add_node_prob: f64 = 0,
    /// Probability of adding new link between nodes.
    mut_add_link_prob: f64 = 0,
    /// Probability of mutation involving disconnected inputs connection.
    mut_connect_sensors: f64 = 0,

    /// Probabilities of a mate being outside species.
    interspecies_mate_rate: f64 = 0,
    /// Probability of mating this Genome with another Genome g. For every point in each Genome, where
    /// each Genome shares the innovation number, the Gene is chosen randomly from either parent.
    /// If one parent has an innovation absent in the other, the baby may inherit the innovation
    /// if it is from the more fit parent.
    mate_multipoint_prob: f64 = 0,
    /// Probability of mating like in multipoint, but instead of selecting one or
    /// the other when the innovation numbers match, it averages their weights.
    mate_multipoint_avg_prob: f64 = 0,
    /// Probability of mating similar to a standard single point CROSSOVER operator. Traits
    /// are averaged as in the previous two mating methods. A Gene is chosen in the smaller Genome
    /// for splitting. When the Gene is reached, it is averaged with the matching Gene from the
    /// larger Genome, if one exists. Then every other Gene is taken from the larger Genome.
    mate_singlepoint_prob: f64 = 0,

    /// Probability of mating without mutation.
    mate_only_prob: f64 = 0,
    /// Probability of forcing selection of ONLY links that are naturally recurrent.
    recur_only_prob: f64 = 0,

    /// Size of the population.
    pop_size: usize = 0,
    /// Age when species starts to be penalized
    dropoff_age: i64 = 0,
    /// Number of times mutating to add a link will attempt to open new link.
    new_link_tries: usize = 0,

    /// Write population to file every n generations
    print_every: usize = 0,

    /// Number of "babies" stolen off to champions.
    babies_stolen: usize = 0,

    /// Number of runs to avg over in an experiment.
    num_runs: usize = 0,

    /// Number of epochs (generations) to execute training.
    num_generations: usize = 0,

    /// Specifies the epoch's exectuor type to apply.
    epoch_executor_type: EpochExecutorType = .sequential,
    /// Specifies the method used for genome compatability
    /// test (linear, fast - better for large genomes).
    gen_compat_method: GenomeCompatibilityMethod = .fast,

    /// Neuron nodes activation function list to choose from.
    node_activators: []NodeActivationType = &.{},
    /// Probabilities of selection of the specific node activator function.
    node_activators_prob: []f64 = &.{},

    // The log output details level.
    log_level: std.log.Level = .info,

    /// The included HyperNEAT context
    hyperneat_ctx: ?*HyperNEATContext = null,

    /// The included ES-HyperNEAT context
    es_hyperneat_ctx: ?*ESHyperNEATContext = null,

    /// Initializes Options by reading from JSON file (path relative to CWD).
    /// This is the recommended method for initializing Options.
    pub fn fromJson(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !*Options {
        var file = try getReadableFile(io, path);
        defer file.close(io);
        var buf: [4096]u8 = undefined;
        var reader = file.reader(io, &buf);
        var json_reader = std.json.Reader.init(allocator, &reader.interface);
        defer json_reader.deinit();
        return std.json.parseFromTokenSourceLeaky(*Options, allocator, &json_reader, .{ .allocate = .alloc_always });
    }

    /// Initializes Options by reading from `.neat` file format.
    pub fn readOptions(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !*Options {
        // TODO (@cryptodeal): we can avoid allocating and do this with `std.io.Reader` directly
        const buf = try readFile(allocator, io, path);
        defer allocator.free(buf);

        var self: *Options = try allocator.create(Options);
        self.* = .{};
        var lines = std.mem.splitScalar(u8, buf, '\n');
        while (lines.next()) |ln| {
            var split = std.mem.splitScalar(u8, ln, ' ');
            const name = split.first();
            inline for (@typeInfo(Options).@"struct".field_names) |field_name| {
                if (std.mem.eql(u8, name, field_name)) {
                    @field(self, field_name) = switch (@FieldType(Options, field_name)) {
                        f64 => try std.fmt.parseFloat(f64, split.rest()),
                        inline i64, usize => |T| try std.fmt.parseInt(T, split.rest(), 10),
                        inline std.log.Level, EpochExecutorType, GenomeCompatibilityMethod => |T| std.meta.stringToEnum(T, split.rest()) orelse return error.InvalidEnumValue,
                        else => undefined,
                    };
                }
            }
        }
        // init node activators
        try self.initNodeActivators(allocator);
        return self;
    }

    /// Frees all associated memory.
    pub fn deinit(self: *Options, allocator: std.mem.Allocator) void {
        if (self.es_hyperneat_ctx) |es_hyperneat_ctx| es_hyperneat_ctx.deinit(allocator);
        if (self.hyperneat_ctx) |hyperneat_ctx| hyperneat_ctx.deinit(allocator);
        allocator.free(self.node_activators);
        allocator.free(self.node_activators_prob);
        allocator.destroy(self);
    }

    /// Writes the Options to a JSON file (path relative to CWD).
    pub fn toJson(self: *Options, io: std.Io, path: []const u8) !void {
        var output_file = try getWritableFile(io, path);
        defer output_file.close(io);
        var buf: [4096]u8 = undefined;
        var writer = output_file.writer(io, &buf);
        try std.json.Stringify.value(self, .{}, &writer.interface);
        try writer.flush();
    }

    /// Returns next random node activation type among registered with Options.
    pub fn randomNodeActivationType(self: *Options, rand: std.Random) !NodeActivationType {
        if (self.node_activators.len == 0) {
            return error.NoActivatorsRegistered;
        }
        // quick check for the most cases
        if (self.node_activators.len == 1) {
            return self.node_activators[0];
        }
        // find random activator
        if (self.node_activators.len != self.node_activators_prob.len) {
            return error.ActivatorsProbabilitiesNumberMismatch;
        }
        // find next random
        const idx = math.singleRouletteThrow(rand, self.node_activators_prob);
        if (idx < 0 or @as(usize, @intCast(idx)) >= self.node_activators.len) {
            std.log.debug("unexpected error when trying to find random node activator, activator index: {d}\n", .{idx});
            return error.NodeActivationTypeInvalid;
        }
        return self.node_activators[@intCast(idx)];
    }

    /// Set default values for activator type and its probability of selection (used if reading from non-JSON).
    pub fn initNodeActivators(self: *Options, allocator: std.mem.Allocator) !void {
        self.node_activators = try allocator.alloc(NodeActivationType, 1);
        self.node_activators[0] = .sigmoid_steepened;
        self.node_activators_prob = try allocator.alloc(f64, 1);
        self.node_activators_prob[0] = 1;
    }
};

/// The HyperNEAT algorithm execution options.
pub const HyperNEATContext = struct {
    /// The threshold value that indicate which links should be included.
    link_threshold: f64,
    /// The weight range defines the minimum and maximum values for weights on substrate connections,
    /// they go from -WeightRange to +WeightRange, and can be any integer.
    weight_range: f64,
    /// The substrate activation function.
    substrate_activator: NodeActivationType,
    /// The BIAS value for the CPPN network.
    cppn_bias: f64 = 0,

    /// Writes the HyperNEATContext to a JSON file (path relative to CWD).
    pub fn toJson(self: *HyperNEATContext, io: std.Io, path: []const u8) !void {
        var output_file = try getWritableFile(io, path);
        defer output_file.close(io);
        var buf: [4096]u8 = undefined;
        var writer = output_file.writer(io, &buf);
        try std.json.Stringify.value(self, .{}, &writer.interface);
        try writer.flush();
    }

    /// Initializes HyperNEATContext by reading from JSON file (path relative to CWD).
    pub fn fromJson(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !*HyperNEATContext {
        var file = try getReadableFile(io, path);
        defer file.close(io);
        var buf: [4096]u8 = undefined;
        var reader = file.reader(io, &buf);
        var json_reader = std.json.Reader.init(allocator, &reader.interface);
        defer json_reader.deinit();
        return std.json.parseFromTokenSourceLeaky(*HyperNEATContext, allocator, &json_reader, .{ .allocate = .alloc_always });
    }

    /// Frees all associated memory.
    pub fn deinit(self: *HyperNEATContext, allocator: std.mem.Allocator) void {
        allocator.destroy(self);
    }
};

/// The ES-HyperNEAT algorithm execution options.
pub const ESHyperNEATContext = struct {
    /// defines the initial ES-HyperNEAT sample resolution.
    initial_depth: usize,
    /// Maximal ES-HyperNEAT sample resolution if the variance is still higher than the given division threshold
    maximal_depth: usize,

    /// Defines the division threshold. If the variance in a region is greater than this value, after
    /// the initial resolution is reached, ES-HyperNEAT will sample down further (values greater than 1.0 will disable
    /// this feature). Note that sampling at really high resolutions can become computationally expensive.
    division_threshold: f64,
    /// Defines the variance threshold for the initial sampling. The bigger this value the less new
    /// connections will be added directly and the more chances that the new collection will be included in bands
    /// (see banding_threshold).
    variance_threshold: f64,
    /// Defines the threshold that determines when points are regarded to be in a band. If the point
    /// is in the band then no new connection will be added and as result no new hidden node will be introduced.
    /// The bigger this value the less connections/hidden nodes will be added, i.e. wide bands approximation.
    banding_threshold: f64,

    /// Defines how many times ES-HyperNEAT should iteratively discover new hidden nodes.
    es_iterations: usize,

    /// Writes the ESHyperNEATContext to a JSON file (path relative to CWD).
    pub fn toJson(self: *ESHyperNEATContext, io: std.Io, path: []const u8) !void {
        var output_file = try getWritableFile(io, path);
        defer output_file.close(io);
        var buf: [4096]u8 = undefined;
        var writer = output_file.writer(io, &buf);
        try std.json.Stringify.value(self, .{}, &writer.interface);
        try writer.flush();
    }

    /// Initializes ESHyperNEATContext by reading from JSON file (path relative to CWD).
    pub fn fromJson(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !*ESHyperNEATContext {
        var file = try getReadableFile(io, path);
        defer file.close(io);
        var buf: [4096]u8 = undefined;
        var reader = file.reader(io, &buf);
        var json_reader = std.json.Reader.init(allocator, &reader.interface);
        defer json_reader.deinit();
        return std.json.parseFromTokenSourceLeaky(*ESHyperNEATContext, allocator, &json_reader, .{ .allocate = .alloc_always });
    }

    /// Frees all associated memory.
    pub fn deinit(self: *ESHyperNEATContext, allocator: std.mem.Allocator) void {
        allocator.destroy(self);
    }
};

// unit test functions & tests for Options
fn checkOptions(o: *Options) !void {
    try std.testing.expectEqual(@as(f64, 0.5), o.trait_param_mut_prob);
    try std.testing.expectEqual(@as(f64, 1), o.trait_mut_power);
    try std.testing.expectEqual(@as(f64, 2.5), o.weight_mut_power);
    try std.testing.expectEqual(@as(f64, 1), o.disjoint_coeff);
    try std.testing.expectEqual(@as(f64, 1), o.excess_coeff);
    try std.testing.expectEqual(@as(f64, 0.4), o.mut_diff_coeff);
    try std.testing.expectEqual(@as(f64, 3), o.compat_threshold);
    try std.testing.expectEqual(@as(f64, 1), o.age_significance);
    try std.testing.expectEqual(@as(f64, 0.2), o.survival_thresh);
    try std.testing.expectEqual(@as(f64, 0.25), o.mut_only_prob);
    try std.testing.expectEqual(@as(f64, 0.1), o.mut_random_trait_prob);
    try std.testing.expectEqual(@as(f64, 0.1), o.mut_link_trait_prob);
    try std.testing.expectEqual(@as(f64, 0.1), o.mut_node_trait_prob);
    try std.testing.expectEqual(@as(f64, 0.9), o.mut_link_weights_prob);
    try std.testing.expectEqual(@as(f64, 0), o.mut_toggle_enable_prob);
    try std.testing.expectEqual(@as(f64, 0), o.mut_gene_reenable_prob);
    try std.testing.expectEqual(@as(f64, 0.03), o.mut_add_node_prob);
    try std.testing.expectEqual(@as(f64, 0.08), o.mut_add_link_prob);
    try std.testing.expectEqual(@as(f64, 0.5), o.mut_connect_sensors);
    try std.testing.expectEqual(@as(f64, 0.001), o.interspecies_mate_rate);
    try std.testing.expectEqual(@as(f64, 0.3), o.mate_multipoint_prob);
    try std.testing.expectEqual(@as(f64, 0.3), o.mate_multipoint_avg_prob);
    try std.testing.expectEqual(@as(f64, 0.3), o.mate_singlepoint_prob);
    try std.testing.expectEqual(@as(f64, 0.2), o.mate_only_prob);
    try std.testing.expectEqual(@as(f64, 0), o.recur_only_prob);
    try std.testing.expectEqual(@as(usize, 200), o.pop_size);
    try std.testing.expectEqual(@as(i64, 50), o.dropoff_age);
    try std.testing.expectEqual(@as(usize, 50), o.new_link_tries);
    try std.testing.expectEqual(@as(usize, 10), o.print_every);
    try std.testing.expectEqual(@as(usize, 0), o.babies_stolen);
    try std.testing.expectEqual(@as(usize, 100), o.num_runs);
    try std.testing.expectEqual(@as(usize, 100), o.num_generations);
    try std.testing.expectEqual(EpochExecutorType.sequential, o.epoch_executor_type);
    try std.testing.expectEqual(GenomeCompatibilityMethod.fast, o.gen_compat_method);
}

test "load NEAT Options" {
    const allocator = std.testing.allocator;
    var opts = try Options.readOptions(allocator, std.testing.io, "examples/xor/data/basic_xor.neat");
    defer opts.deinit(allocator);
    try checkOptions(opts);
}

test "load NEAT Options from JSON" {
    const allocator = std.testing.allocator;
    var opts = try Options.fromJson(allocator, std.testing.io, "data/basic_opts.json");
    defer opts.deinit(allocator);
    try checkOptions(opts);
}

test "load HyperNEATContext from JSON" {
    const allocator = std.testing.allocator;
    var opts = try Options.fromJson(allocator, std.testing.io, "data/basic_hyperneat_opts.json");
    defer opts.deinit(allocator);
    try checkOptions(opts);
    try std.testing.expectEqual(@as(f64, 0.2), opts.hyperneat_ctx.?.link_threshold);
    try std.testing.expectEqual(@as(f64, 3), opts.hyperneat_ctx.?.weight_range);
    try std.testing.expectEqual(NodeActivationType.sigmoid_steepened, opts.hyperneat_ctx.?.substrate_activator);
}

test "load ESHyperNEATContext from JSON" {
    const allocator = std.testing.allocator;
    var opts = try Options.fromJson(allocator, std.testing.io, "data/basic_eshyperneat_opts.json");
    defer opts.deinit(allocator);
    try checkOptions(opts);
    try std.testing.expect(opts.hyperneat_ctx != null);
    try std.testing.expectEqual(@as(f64, 0.2), opts.hyperneat_ctx.?.link_threshold);
    try std.testing.expectEqual(@as(f64, 3), opts.hyperneat_ctx.?.weight_range);
    try std.testing.expectEqual(NodeActivationType.sigmoid_steepened, opts.hyperneat_ctx.?.substrate_activator);
    try std.testing.expect(opts.es_hyperneat_ctx != null);
    try std.testing.expectEqual(@as(usize, 3), opts.es_hyperneat_ctx.?.initial_depth);
    try std.testing.expectEqual(@as(usize, 5), opts.es_hyperneat_ctx.?.maximal_depth);
    try std.testing.expectEqual(@as(f64, 0.01), opts.es_hyperneat_ctx.?.division_threshold);
    try std.testing.expectEqual(@as(f64, 0.03), opts.es_hyperneat_ctx.?.variance_threshold);
    try std.testing.expectEqual(@as(f64, 0.3), opts.es_hyperneat_ctx.?.banding_threshold);
    try std.testing.expectEqual(@as(usize, 1), opts.es_hyperneat_ctx.?.es_iterations);
}

test "Options randomNodeActivationType with no activators" {
    var prng = std.Random.DefaultPrng.init(std.testing.random_seed);
    var opts = Options{ .compat_threshold = 0.5, .pop_size = 10, .node_activators = &.{}, .node_activators_prob = &.{} };
    try std.testing.expectError(error.NoActivatorsRegistered, opts.randomNodeActivationType(prng.random()));
}

test "Options randomNodeActivationType with activators/probabilities mismatch" {
    var prng = std.Random.DefaultPrng.init(std.testing.random_seed);
    var activators = [_]NodeActivationType{ .sigmoid_approximation, .sigmoid_bipolar };
    var activators_prob = [_]f64{0.5};
    var opts = Options{ .node_activators = &activators, .node_activators_prob = &activators_prob };
    try std.testing.expectError(error.ActivatorsProbabilitiesNumberMismatch, opts.randomNodeActivationType(prng.random()));
}

test "Options randomNodeActivationType with single value" {
    var prng = std.Random.DefaultPrng.init(std.testing.random_seed);
    var activators = [_]NodeActivationType{.gaussian_bipolar};
    var activators_prob = [_]f64{1.0};
    var opts = Options{ .node_activators = &activators, .node_activators_prob = &activators_prob };
    try std.testing.expectEqual(NodeActivationType.gaussian_bipolar, try opts.randomNodeActivationType(prng.random()));
}

test "Options randomNodeActivationType" {
    var prng = std.Random.DefaultPrng.init(std.testing.random_seed);
    var activators = [_]NodeActivationType{ .sigmoid_approximation, .sigmoid_bipolar };
    var activators_prob = [_]f64{ 0.5, 0.5 };
    var opts = Options{ .node_activators = &activators, .node_activators_prob = &activators_prob };
    const activator = try opts.randomNodeActivationType(prng.random());
    try std.testing.expect(activator == .sigmoid_approximation or activator == .sigmoid_bipolar);
}
