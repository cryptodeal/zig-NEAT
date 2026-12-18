const std = @import("std");
const math = @import("math/root.zig");
const neat_log = @import("log.zig");
const utils = @import("utils/utils.zig");
const readFile = utils.readFile;
const getReadableFile = utils.getReadableFile;
const getWritableFile = utils.getWritableFile;

const NodeActivationType = @import("math/activations.zig").NodeActivationType;

/// Defines the type of Epoch Executor to use.
pub const EpochExecutorType = enum {
    /// Reproduces the Species one after another.
    sequential,
    /// Reproduces the Species concurrently.
    parallel,
};

/// Defines the method used to calculate Genome compatability.
pub const GenomeCompatibilityMethod = enum {
    /// `Genome.compatLinear`, whose time is linear in the size of the longest Genome.
    linear,
    /// `Genome.compatFast`, which starts from the end of the Genomes, where most of the differences are.
    fast,
};

/// The NEAT algorithm options.
pub const Options = struct {
    /// The probability of mutating each parameter of a Trait in a trait mutation.
    trait_param_mut_prob: f64 = 0,
    /// The maximal amount a Trait parameter is changed by in a trait mutation.
    trait_mut_power: f64 = 0,
    /// The maximal amount a link weight is changed by in a link weight mutation.
    weight_mut_power: f64 = 0,

    /// The importance of disjoint Genes in the compatibility distance between two Genomes, which is `disjoint_coeff *
    /// disjoint + excess_coeff * excess + mut_diff_coeff * mean weight difference` (see `Genome.compatability`).
    disjoint_coeff: f64 = 0,
    /// The importance of excess Genes in the compatibility distance between two Genomes (see `disjoint_coeff`).
    excess_coeff: f64 = 0,
    /// The importance of the mean weight difference of matching Genes in the compatibility distance between two Genomes
    /// (see `disjoint_coeff`).
    mut_diff_coeff: f64 = 0,

    /// The compatibility distance below which two Genomes are considered to be of the same Species.
    compat_threshold: f64 = 0,

    /// The factor that the fitness of a Species 10 generations old or younger is multiplied by, to protect new niches
    /// (1.0 means no boost).
    age_significance: f64 = 0,
    /// The fraction of each Species, by fitness, that survives to reproduce: the best `survival_thresh` times its size,
    /// plus one.
    survival_thresh: f64 = 0,

    /// The probability that an offspring is produced by mutation only, without mating.
    mut_only_prob: f64 = 0,
    /// The probability of mutating a random Trait of a Genome.
    mut_random_trait_prob: f64 = 0,
    /// The probability of changing the Trait of a random link.
    mut_link_trait_prob: f64 = 0,
    /// The probability of changing the Trait of a random node.
    mut_node_trait_prob: f64 = 0,
    /// The probability of mutating the link weights.
    mut_link_weights_prob: f64 = 0,
    /// The probability of toggling a random gene between enabled and disabled.
    mut_toggle_enable_prob: f64 = 0,
    /// The probability of re-enabling the first disabled gene.
    mut_gene_reenable_prob: f64 = 0,
    /// The probability of adding a new node, which splits a link.
    mut_add_node_prob: f64 = 0,
    /// The probability of adding a new link between nodes.
    mut_add_link_prob: f64 = 0,
    /// The probability of connecting a sensor that has no links to the network.
    mut_connect_sensors: f64 = 0,

    /// The probability of mating with an Organism of another Species.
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

    /// The probability that an offspring produced by mating isn't also mutated.
    mate_only_prob: f64 = 0,
    /// The probability that an added link must be recurrent.
    recur_only_prob: f64 = 0,

    /// The number of Organisms in the population.
    pop_size: usize = 0,
    /// The number of generations without improvement after which a Species' fitness is divided by 100.
    dropoff_age: i64 = 0,
    /// The number of attempts to find a new link to add in an add link mutation.
    new_link_tries: usize = 0,

    /// Write the population to a file every `print_every` generations (0 disables it).
    print_every: usize = 0,

    /// The number of offspring taken from the weaker Species and given to the best ones.
    babies_stolen: usize = 0,

    /// The number of trials (runs) of an experiment.
    num_runs: usize = 0,

    /// The number of epochs (generations) in each trial.
    num_generations: usize = 0,

    /// The epoch executor used to produce each generation.
    epoch_executor_type: EpochExecutorType = .sequential,
    /// The method used to compute the compatibility distance between Genomes (`fast` is better for large Genomes).
    gen_compat_method: GenomeCompatibilityMethod = .fast,

    /// The activation functions that new nodes choose from, owned by the Options.
    node_activators: []NodeActivationType = &.{},
    /// The probability of choosing each activation function in `node_activators`, owned by the Options.
    node_activators_prob: []f64 = &.{},

    /// The log output details level (`debug`, `info`, `warn` or `error`). Loading Options from a file sets the zig-NEAT
    /// logger to this level.
    log_level: neat_log.Level = neat_log.default_level,

    /// The HyperNEAT options, if any.
    hyperneat_ctx: ?HyperNEATContext = null,

    /// The ES-HyperNEAT options, if any.
    es_hyperneat_ctx: ?ESHyperNEATContext = null,

    /// The JSON format of Options.
    pub const json = struct {
        /// Initializes Options by reading from JSON file (path relative to CWD).
        /// This is the recommended method for initializing Options.
        pub fn readFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !*Options {
            var file = try getReadableFile(io, path);
            defer file.close(io);
            var buf: [4096]u8 = undefined;
            var reader = file.reader(io, &buf);
            return read(allocator, &reader.interface);
        }

        /// Reads Options in the JSON format from `reader`. Loading them sets the zig-NEAT logger to their `log_level`.
        /// The caller owns the returned Options.
        pub fn read(allocator: std.mem.Allocator, reader: *std.Io.Reader) !*Options {
            var json_reader = std.json.Reader.init(allocator, reader);
            defer json_reader.deinit();
            // Parsed into an arena, then copied: if the JSON is malformed and parsing fails partway,
            // `std.json.parseFromTokenSourceLeaky` wouldn't free what it had already allocated, whereas the arena
            // of `parseFromTokenSource` is always freed.
            const parsed = try std.json.parseFromTokenSource(Options, allocator, &json_reader, .{});
            defer parsed.deinit();

            const self = try allocator.create(Options);
            errdefer allocator.destroy(self);
            self.* = parsed.value;
            // the slices still point into the arena; give the copy its own
            self.node_activators = try allocator.dupe(NodeActivationType, parsed.value.node_activators);
            errdefer allocator.free(self.node_activators);
            self.node_activators_prob = try allocator.dupe(f64, parsed.value.node_activators_prob);

            neat_log.init(self.log_level);
            return self;
        }

        /// Writes the Options to a JSON file (path relative to CWD).
        pub fn writeFile(self: *const Options, io: std.Io, path: []const u8) !void {
            var output_file = try getWritableFile(io, path);
            defer output_file.close(io);
            var buf: [4096]u8 = undefined;
            var writer = output_file.writer(io, &buf);
            try write(self, &writer.interface);
        }

        /// Writes these Options in the JSON format to `writer`.
        pub fn write(self: *const Options, writer: *std.Io.Writer) !void {
            try std.json.Stringify.value(self, .{}, writer);
            try writer.flush();
        }
    };

    /// The `.neat` plain text format of Options.
    pub const neat = struct {
        /// Initializes Options by reading the `.neat` plain text file at `path`. See `readNeatOptions` for the format.
        pub fn readFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !*Options {
            var file = try getReadableFile(io, path);
            defer file.close(io);
            var buf: [4096]u8 = undefined;
            var reader = file.reader(io, &buf);
            return read(allocator, &reader.interface);
        }

        /// Reads Options in the `.neat` plain text format from `reader`, one line at a time. Each line holds an
        /// option's name (the `Options` field name) and its value, separated by whitespace; blank lines are skipped. An
        /// unknown name, a missing value or a value that doesn't parse is an error.
        ///
        /// The node activators are given as `node_activators` lines of `<activation name> <probability>` pairs, e.g.
        /// `node_activators sigmoid_bipolar 0.25 gaussian_bipolar 0.75`; pairs from several such lines are added up in
        /// order. Without any, the only activator is `sigmoid_steepened` with probability 1.
        // goNEAT only reads the node activators from YAML options.
        pub fn read(allocator: std.mem.Allocator, reader: *std.Io.Reader) !*Options {
            var activators: std.ArrayList(NodeActivationType) = .empty;
            defer activators.deinit(allocator);
            var activators_prob: std.ArrayList(f64) = .empty;
            defer activators_prob.deinit(allocator);

            const self: *Options = try allocator.create(Options);
            errdefer allocator.destroy(self);
            self.* = .{};

            while (try reader.takeDelimiter('\n')) |raw_line| {
                const line = std.mem.trim(u8, raw_line, " \t\r");
                if (line.len == 0) continue;
                var tokens = std.mem.tokenizeAny(u8, line, " \t");
                const name = tokens.next().?;
                const value = std.mem.trim(u8, tokens.rest(), " \t");
                if (value.len == 0) {
                    neat_log.err("missing value of configuration parameter: {s}", .{name});
                    return error.MissingOptionValue;
                }

                if (std.mem.eql(u8, name, "node_activators")) {
                    // `<activation name> <probability>` pairs
                    while (tokens.next()) |activator_name| {
                        const prob_str = tokens.next() orelse {
                            neat_log.err("missing selection probability of node activator: {s}", .{activator_name});
                            return error.MissingActivatorProbability;
                        };
                        try activators.append(allocator, try NodeActivationType.activationTypeByName(activator_name));
                        try activators_prob.append(allocator, try std.fmt.parseFloat(f64, prob_str));
                    }
                    continue;
                }

                if (!try setNeatOption(self, name, value)) {
                    neat_log.err("unknown configuration parameter found: {s} = {s}", .{ name, value });
                    return error.UnknownOption;
                }
            }

            if (activators.items.len == 0) {
                // set default values for activator type and its probability of selection
                try self.initNodeActivators(allocator);
            } else {
                self.node_activators = try activators.toOwnedSlice(allocator);
                errdefer allocator.free(self.node_activators);
                self.node_activators_prob = try activators_prob.toOwnedSlice(allocator);
            }

            // initialize logger level
            neat_log.init(self.log_level);
            return self;
        }

        /// Sets the option named `name` (an `Options` field name) from its `.neat` text value. Returns false if no
        /// option has that name; fields that the `.neat` format doesn't hold (the activators, set separately, and the
        /// HyperNEAT contexts) count as unknown.
        fn setNeatOption(self: *Options, name: []const u8, value: []const u8) !bool {
            inline for (@typeInfo(Options).@"struct".field_names) |field_name| {
                const FieldType = @FieldType(Options, field_name);
                const skipped = comptime std.mem.eql(u8, field_name, "node_activators") or
                    std.mem.eql(u8, field_name, "node_activators_prob") or
                    std.mem.eql(u8, field_name, "hyperneat_ctx") or
                    std.mem.eql(u8, field_name, "es_hyperneat_ctx");
                if (!skipped and std.mem.eql(u8, name, field_name)) {
                    @field(self, field_name) = switch (FieldType) {
                        f64 => try std.fmt.parseFloat(f64, value),
                        i64, usize => try std.fmt.parseInt(FieldType, value, 10),
                        neat_log.Level => try neat_log.Level.parse(value),
                        EpochExecutorType, GenomeCompatibilityMethod => std.meta.stringToEnum(FieldType, value) orelse {
                            neat_log.err("invalid value of configuration parameter: {s} = {s}", .{ name, value });
                            return error.InvalidEnumValue;
                        },
                        // every other field must be skipped above or get a parser here
                        else => @compileError("no `.neat` parser for option " ++ field_name),
                    };
                    return true;
                }
            }
            return false;
        }
    };

    /// Frees the node activator lists and the Options.
    pub fn deinit(self: *const Options, allocator: std.mem.Allocator) void {
        allocator.free(self.node_activators);
        allocator.free(self.node_activators_prob);
        allocator.destroy(self);
    }

    /// Returns a random activation function from `node_activators`, chosen by `node_activators_prob`. Returns
    /// `error.NoActivatorsRegistered` if there are none, and `error.ActivatorsProbabilitiesNumberMismatch` if the two
    /// lists differ in length.
    pub fn randomNodeActivationType(self: *const Options, rand: std.Random) !NodeActivationType {
        if (self.node_activators.len == 0) return error.NoActivatorsRegistered;

        // quick check for the most cases
        if (self.node_activators.len == 1) return self.node_activators[0];

        // find random activator
        if (self.node_activators.len != self.node_activators_prob.len) {
            return error.ActivatorsProbabilitiesNumberMismatch;
        }
        // find next random
        const idx = math.singleRouletteThrow(rand, self.node_activators_prob);
        if (idx < 0 or @as(usize, @intCast(idx)) >= self.node_activators.len) {
            neat_log.debug("unexpected error when trying to find random node activator, activator index: {d}\n", .{idx});
            return error.NodeActivationTypeInvalid;
        }
        return self.node_activators[@intCast(idx)];
    }

    /// Sets the node activators to `sigmoid_steepened` alone, with probability 1. Used when the options don't list any.
    pub fn initNodeActivators(self: *Options, allocator: std.mem.Allocator) !void {
        self.node_activators = try allocator.alloc(NodeActivationType, 1);
        self.node_activators[0] = .sigmoid_steepened;
        self.node_activators_prob = try allocator.alloc(f64, 1);
        self.node_activators_prob[0] = 1;
    }
};

/// The HyperNEAT algorithm execution options.
pub const HyperNEATContext = struct {
    /// The CPPN output magnitude above which a substrate link is expressed.
    link_threshold: f64,
    /// The maximal magnitude of substrate link weights: they range from `-weight_range` to `weight_range`.
    weight_range: f64,
    /// Whether Link Expression Output (LEO) is enabled. ES-HyperNEAT reads it when deciding which links to
    /// express: with LEO a link is expressed when the CPPN LEO output is above zero.
    leo_enabled: bool = false,
    /// The activation function for the hidden substrate nodes.
    substrate_activator: NodeActivationType,
    /// The activation function for the output substrate nodes. When null, output nodes use `substrate_activator` (it is
    /// optional so older option files still load).
    // goESHyperNEAT always sets the output activator.
    output_activator: ?NodeActivationType = null,
    /// The bias value input to the CPPN.
    cppn_bias: f64 = 0,

    /// Returns the activation function for the output substrate nodes.
    pub fn outputActivator(self: HyperNEATContext) NodeActivationType {
        return self.output_activator orelse self.substrate_activator;
    }

    /// Frees the HyperNEATContext.
    pub fn deinit(self: *const HyperNEATContext, allocator: std.mem.Allocator) void {
        allocator.destroy(self);
    }
};

/// The ES-HyperNEAT algorithm execution options.
pub const ESHyperNEATContext = struct {
    /// The initial sampling resolution (the depth of the quad-tree) of ES-HyperNEAT.
    initial_depth: usize,
    /// The maximal sampling resolution of ES-HyperNEAT, used while the variance is still above `division_threshold`.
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

    /// The width of the quadtree's root region.
    width: f64 = 1,
    /// The height of the quadtree's root region.
    height: f64 = 1,

    /// Defines how many times ES-HyperNEAT should iteratively discover new hidden nodes.
    es_iterations: usize,

    /// Frees the ESHyperNEATContext.
    pub fn deinit(self: *const ESHyperNEATContext, allocator: std.mem.Allocator) void {
        allocator.destroy(self);
    }
};

// unit test functions & tests for Options
fn checkOptions(o: *const Options) !void {
    try std.testing.expectEqual(0.5, o.trait_param_mut_prob);
    try std.testing.expectEqual(1, o.trait_mut_power);
    try std.testing.expectEqual(2.5, o.weight_mut_power);
    try std.testing.expectEqual(1, o.disjoint_coeff);
    try std.testing.expectEqual(1, o.excess_coeff);
    try std.testing.expectEqual(0.4, o.mut_diff_coeff);
    try std.testing.expectEqual(3, o.compat_threshold);
    try std.testing.expectEqual(1, o.age_significance);
    try std.testing.expectEqual(0.2, o.survival_thresh);
    try std.testing.expectEqual(0.25, o.mut_only_prob);
    try std.testing.expectEqual(0.1, o.mut_random_trait_prob);
    try std.testing.expectEqual(0.1, o.mut_link_trait_prob);
    try std.testing.expectEqual(0.1, o.mut_node_trait_prob);
    try std.testing.expectEqual(0.9, o.mut_link_weights_prob);
    try std.testing.expectEqual(0, o.mut_toggle_enable_prob);
    try std.testing.expectEqual(0, o.mut_gene_reenable_prob);
    try std.testing.expectEqual(0.03, o.mut_add_node_prob);
    try std.testing.expectEqual(0.08, o.mut_add_link_prob);
    try std.testing.expectEqual(0.5, o.mut_connect_sensors);
    try std.testing.expectEqual(0.001, o.interspecies_mate_rate);
    try std.testing.expectEqual(0.3, o.mate_multipoint_prob);
    try std.testing.expectEqual(0.3, o.mate_multipoint_avg_prob);
    try std.testing.expectEqual(0.3, o.mate_singlepoint_prob);
    try std.testing.expectEqual(0.2, o.mate_only_prob);
    try std.testing.expectEqual(0, o.recur_only_prob);
    try std.testing.expectEqual(200, o.pop_size);
    try std.testing.expectEqual(50, o.dropoff_age);
    try std.testing.expectEqual(50, o.new_link_tries);
    try std.testing.expectEqual(10, o.print_every);
    try std.testing.expectEqual(0, o.babies_stolen);
    try std.testing.expectEqual(100, o.num_runs);
    try std.testing.expectEqual(100, o.num_generations);
    try std.testing.expectEqual(EpochExecutorType.sequential, o.epoch_executor_type);
    try std.testing.expectEqual(GenomeCompatibilityMethod.fast, o.gen_compat_method);
}

test "Options.neat.readFile" {
    const allocator = std.testing.allocator;
    var opts = try Options.neat.readFile(allocator, std.testing.io, "examples/xor/data/basic_xor.neat");
    defer opts.deinit(allocator);
    try checkOptions(opts);
}

fn readNeatOptionsFromString(allocator: std.mem.Allocator, text: []const u8) !*Options {
    var reader: std.Io.Reader = .fixed(text);
    return Options.neat.read(allocator, &reader);
}

test "Options.neat.readFile reads every example .neat file" {
    const allocator = std.testing.allocator;
    const paths = [_][]const u8{
        "examples/xor/data/basic_xor.neat",
        "examples/cartpole/data/pole1_1000.neat",
        "examples/cart2pole/data/pole2_markov.neat",
        "examples/cart2pole/data/pole2_non-markov.neat",
        "examples/maze/data/maze.neat",
    };
    for (paths) |path| {
        var opts = try Options.neat.readFile(allocator, std.testing.io, path);
        defer opts.deinit(allocator);
        try std.testing.expect(opts.pop_size > 0);
        try std.testing.expectEqualSlices(NodeActivationType, &.{.sigmoid_steepened}, opts.node_activators);
        try std.testing.expectEqualSlices(f64, &.{1}, opts.node_activators_prob);
    }
}

test "Options.neat.read skips blank lines and handles CRLF and extra whitespace" {
    const allocator = std.testing.allocator;
    var opts = try readNeatOptionsFromString(allocator, "\npop_size 150\r\n\n  compat_threshold\t 3.5  \r\ngen_compat_method linear\nlog_level warn");
    defer opts.deinit(allocator);
    try std.testing.expectEqual(150, opts.pop_size);
    try std.testing.expectEqual(3.5, opts.compat_threshold);
    try std.testing.expectEqual(GenomeCompatibilityMethod.linear, opts.gen_compat_method);
    try std.testing.expectEqual(neat_log.Level.warn, opts.log_level);
}

test "Options.neat.read node activators" {
    const allocator = std.testing.allocator;
    // pairs on one line and over several lines
    var opts = try readNeatOptionsFromString(allocator,
        \\pop_size 100
        \\node_activators sigmoid_bipolar 0.25 gaussian_bipolar 0.35
        \\node_activators linear_abs 0.15
        \\node_activators sine 0.25
        \\
    );
    defer opts.deinit(allocator);
    try std.testing.expectEqualSlices(NodeActivationType, &.{ .sigmoid_bipolar, .gaussian_bipolar, .linear_abs, .sine }, opts.node_activators);
    try std.testing.expectEqualSlices(f64, &.{ 0.25, 0.35, 0.15, 0.25 }, opts.node_activators_prob);
}

test "Options.neat.read errors" {
    const allocator = std.testing.allocator;
    // unknown option
    try std.testing.expectError(error.UnknownOption, readNeatOptionsFromString(allocator, "pop_size 10\nno_such_option 1\n"));
    // fields the `.neat` format doesn't hold
    try std.testing.expectError(error.UnknownOption, readNeatOptionsFromString(allocator, "node_activators_prob 1.0\n"));
    try std.testing.expectError(error.UnknownOption, readNeatOptionsFromString(allocator, "hyperneat_ctx 1\n"));
    // missing or bad values
    try std.testing.expectError(error.MissingOptionValue, readNeatOptionsFromString(allocator, "pop_size\n"));
    try std.testing.expectError(error.InvalidCharacter, readNeatOptionsFromString(allocator, "pop_size ten\n"));
    try std.testing.expectError(error.InvalidCharacter, readNeatOptionsFromString(allocator, "compat_threshold high\n"));
    try std.testing.expectError(error.InvalidEnumValue, readNeatOptionsFromString(allocator, "epoch_executor_type sideways\n"));
    try std.testing.expectError(error.UnsupportedLogLevel, readNeatOptionsFromString(allocator, "log_level loud\n"));
    // bad node activators; the activators read before the error are freed
    try std.testing.expectError(error.UnsupportedActivationType, readNeatOptionsFromString(allocator, "node_activators sine 0.5 no_such_activator 0.5\n"));
    try std.testing.expectError(error.MissingActivatorProbability, readNeatOptionsFromString(allocator, "node_activators sine 0.5 linear\n"));
    try std.testing.expectError(error.InvalidCharacter, readNeatOptionsFromString(allocator, "node_activators sine often\n"));
}

test "Options.json.readFile" {
    const allocator = std.testing.allocator;
    var opts = try Options.json.readFile(allocator, std.testing.io, "data/basic_opts.json");
    defer opts.deinit(allocator);
    try checkOptions(opts);
}

test "Options.json.readFile with a HyperNEAT context" {
    const allocator = std.testing.allocator;
    var opts = try Options.json.readFile(allocator, std.testing.io, "data/basic_hyperneat_opts.json");
    defer opts.deinit(allocator);
    try checkOptions(opts);
    try std.testing.expectEqual(0.2, opts.hyperneat_ctx.?.link_threshold);
    try std.testing.expectEqual(3, opts.hyperneat_ctx.?.weight_range);
    try std.testing.expectEqual(NodeActivationType.sigmoid_steepened, opts.hyperneat_ctx.?.substrate_activator);
    // newer options default when missing
    try std.testing.expect(!opts.hyperneat_ctx.?.leo_enabled);
    try std.testing.expectEqual(null, opts.hyperneat_ctx.?.output_activator);
    try std.testing.expectEqual(NodeActivationType.sigmoid_steepened, opts.hyperneat_ctx.?.outputActivator());
}

test "Options.json.readFile with an ES-HyperNEAT context" {
    const allocator = std.testing.allocator;
    var opts = try Options.json.readFile(allocator, std.testing.io, "data/basic_eshyperneat_opts.json");
    defer opts.deinit(allocator);
    try checkOptions(opts);
    try std.testing.expect(opts.hyperneat_ctx != null);
    try std.testing.expectEqual(0.2, opts.hyperneat_ctx.?.link_threshold);
    try std.testing.expectEqual(3, opts.hyperneat_ctx.?.weight_range);
    try std.testing.expectEqual(NodeActivationType.sigmoid_steepened, opts.hyperneat_ctx.?.substrate_activator);
    try std.testing.expect(opts.es_hyperneat_ctx != null);
    try std.testing.expectEqual(3, opts.es_hyperneat_ctx.?.initial_depth);
    try std.testing.expectEqual(5, opts.es_hyperneat_ctx.?.maximal_depth);
    try std.testing.expectEqual(0.01, opts.es_hyperneat_ctx.?.division_threshold);
    try std.testing.expectEqual(0.03, opts.es_hyperneat_ctx.?.variance_threshold);
    try std.testing.expectEqual(0.3, opts.es_hyperneat_ctx.?.banding_threshold);
    try std.testing.expectEqual(1, opts.es_hyperneat_ctx.?.es_iterations);
    try std.testing.expect(opts.hyperneat_ctx.?.leo_enabled);
    try std.testing.expectEqual(NodeActivationType.sigmoid_plain, opts.hyperneat_ctx.?.output_activator);
    try std.testing.expectEqual(NodeActivationType.sigmoid_plain, opts.hyperneat_ctx.?.outputActivator());
    try std.testing.expectEqual(2, opts.es_hyperneat_ctx.?.width);
    try std.testing.expectEqual(1.5, opts.es_hyperneat_ctx.?.height);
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
    var activators_prob = [_]f64{1};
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

test "Options log_level sets the logger level" {
    const allocator = std.testing.allocator;
    defer neat_log.init(neat_log.default_level);

    // `.neat` format
    neat_log.init(.debug);
    var neat_opts = try Options.neat.readFile(allocator, std.testing.io, "examples/cartpole/data/pole1_1000.neat");
    defer neat_opts.deinit(allocator);
    try std.testing.expectEqual(neat_log.Level.info, neat_opts.log_level);
    try std.testing.expectEqual(neat_log.Level.info, neat_log.currentLevel());

    // JSON format, using the `error` level name
    const json_opts = try Options.json.readFile(allocator, std.testing.io, "data/test_log_level_opts.json");
    defer allocator.destroy(json_opts);
    try std.testing.expectEqual(neat_log.Level.err, json_opts.log_level);
    try std.testing.expectEqual(neat_log.Level.err, neat_log.currentLevel());
}

fn readOptionsJson(allocator: std.mem.Allocator, text: []const u8) !void {
    var reader: std.Io.Reader = .fixed(text);
    const opts = try Options.json.read(allocator, &reader);
    opts.deinit(allocator);
}

const test_options_json =
    \\{"pop_size":10,"node_activators":["sigmoid_bipolar","gaussian_bipolar"],"node_activators_prob":[0.25,0.75],"log_level":"info"}
;

test "Options.json.read frees everything when an allocation fails" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, readOptionsJson, .{test_options_json});
}

test "Options.json.read frees partially parsed options" {
    for (1..test_options_json.len - 1) |len| {
        try std.testing.expectError(error.UnexpectedEndOfInput, readOptionsJson(std.testing.allocator, test_options_json[0..len]));
    }
}
