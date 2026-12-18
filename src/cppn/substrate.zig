const std = @import("std");
const neat_log = @import("../log.zig");

const Solver = @import("../network/solver.zig");
const SubstrateLayout = @import("substrate_layout.zig").SubstrateLayout;
const solverGenomeFromFile = @import("root.zig").solverGenomeFromFile;
const checkNetworkSolverOutputs = @import("root.zig").checkNetworkSolverOutputs;
const GridSubstrateLayout = @import("substrate_layout.zig").GridSubstrateLayout;
const NodeActivationType = @import("../math/activations.zig").NodeActivationType;
const NodeNeuronType = @import("../network/root.zig").NodeNeuronType;
const Options = @import("../opts.zig").Options;
const FastNetworkLink = @import("../network/fast_network.zig").FastNetworkLink;
const FastModularNetworkSolver = @import("../network/fast_network.zig").FastModularNetworkSolver;
const queryCPPN = @import("root.zig").queryCPPN;
const createLink = @import("root.zig").createLink;
const createThresholdNormalizedLink = @import("root.zig").createThresholdNormalizedLink;
const SubstrateGraphBuilder = @import("substrate_graph_builder.zig").SubstrateGraphBuilder;
const SubstrateGraphMLBuilder = @import("substrate_graph_builder.zig").SubstrateGraphMLBuilder;
const addNodeToBuilder = @import("substrate_graph_builder.zig").addNodeToBuilder;
const addEdgeToBuilder = @import("substrate_graph_builder.zig").addEdgeToBuilder;

/// A HyperNEAT substrate: the layout of the neurons of a network, as coordinates in a hypercube, whose links and
/// weights are produced by a CPPN. By default, the neurons are placed in a grid layout.
pub const Substrate = struct {
    /// The layout of neuron nodes in this substrate.
    layout: SubstrateLayout,
    /// The activation function's type for the hidden neurons encoded.
    hidden_nodes_activation: NodeActivationType,
    /// The activation function's type for the output neurons encoded.
    output_nodes_activation: NodeActivationType,

    /// Initializes a new Substrate with the activation functions for hidden and output neurons
    /// (e.g. `HyperNEATContext.substrate_activator` and `HyperNEATContext.outputActivator()`).
    pub fn init(allocator: std.mem.Allocator, layout: SubstrateLayout, hidden_nodes_activation: NodeActivationType, output_nodes_activation: NodeActivationType) !*Substrate {
        const self = try allocator.create(Substrate);
        self.* = .{
            .layout = layout,
            .hidden_nodes_activation = hidden_nodes_activation,
            .output_nodes_activation = output_nodes_activation,
        };
        return self;
    }

    /// Frees the Substrate's layout and the Substrate itself.
    pub fn deinit(self: *const Substrate, allocator: std.mem.Allocator) void {
        self.layout.deinit(allocator);
        allocator.destroy(self);
    }

    /// Initializes a new network Solver based on current substrate layout and provided
    /// Compositional Pattern Producing Network (CPPN), which is used to define connections
    /// between network nodes. If use_leo is true, then Link Expression Output extension to
    /// the HyperNEAT will be used, instead of standard weight threshold technique of HyperNEAT,
    /// to determine whether to express link between two nodes or not. With LEO the link is
    /// expressed based on value of additional output of the CPPN (if > 0, then expressed).
    /// The optional `graph_builder` collects the nodes and edges of the created solver, to save or visualize it
    /// (see `SubstrateGraphMLBuilder`).
    pub fn createNetworkSolver(self: *const Substrate, allocator: std.mem.Allocator, cppn: Solver, use_leo: bool, graph_builder: ?SubstrateGraphBuilder, options: *const Options) !Solver {
        // check conditions
        if (self.layout.bias_count() > 1) {
            neat_log.debug("SUBSTRATE: maximum one BIAS node per network supported\n", .{});
            return error.SubstrateExceedsMaxBiasNodes;
        }

        // the network layers will be collected in order: bias, input, output, hidden
        const first_bias: usize = 0;
        const first_input = self.layout.bias_count();
        const first_output = first_input + self.layout.inputCount();
        const first_hidden = first_output + self.layout.outputCount();
        const last_hidden = first_hidden + self.layout.hiddenCount();

        const total_neuron_count = last_hidden;

        var links: std.ArrayList(*FastNetworkLink) = .empty;
        errdefer {
            for (links.items) |l| l.deinit(allocator);
            links.deinit(allocator);
        }
        const bias_list = try allocator.alloc(f64, total_neuron_count);
        errdefer allocator.free(bias_list);
        @memset(bias_list, 0);

        // give bias inputs to all hidden and output nodes.
        // (x1, y1, z1, x2, y2, z2) of the source and target neurons
        //
        // NOTE: differs from goESHyperNEAT on purpose. Its Substrate.CreateNetworkSolver writes the target neuron's
        // coordinates to [2..4] instead of [3..5], so the target x overwrites the source z and [5] keeps a stale
        // value. zig keeps the source in [0..2] and the target in [3..5], as the 6 CPPN inputs (x1, y1, z1, x2, y2,
        // z2) expect. Because of this, the expected values in this file's tests differ from upstream's
        // `substrate_test.go`; with Go's indexing zig reproduces Go's values exactly.
        var coordinates: [6]f64 = @splat(0);
        var bi = first_bias;
        while (bi < first_input) : (bi += 1) {
            // the bias coordinates
            var bias_position = try self.layout.nodePosition(allocator, bi - first_bias, .bias);
            defer bias_position.deinit(allocator);
            coordinates[0] = bias_position.x;
            coordinates[1] = bias_position.y;
            coordinates[2] = bias_position.z;

            // add bias node to the graph
            try addNodeToBuilder(graph_builder, allocator, bi, .bias, self.activationForNeuron(bi, first_output, first_hidden), bias_position.*);

            // link the bias to all hidden nodes.
            var hi = first_hidden;
            while (hi < last_hidden) : (hi += 1) {
                // get hidden neuron coordinates
                var hidden_position = try self.layout.nodePosition(allocator, hi - first_hidden, .hidden);
                defer hidden_position.deinit(allocator);
                coordinates[3] = hidden_position.x;
                coordinates[4] = hidden_position.y;
                coordinates[5] = hidden_position.z;

                // add node to the graph
                try addNodeToBuilder(graph_builder, allocator, hi, .hidden, self.activationForNeuron(hi, first_output, first_hidden), hidden_position.*);

                // find connection weight
                if (try fastNetworkLink(allocator, &coordinates, cppn, use_leo, bi, hi, options)) |link| {
                    defer link.deinit(allocator);
                    bias_list[hi] = link.weight;
                    // add edge to the graph
                    try addEdgeToBuilder(graph_builder, allocator, bi, hi, link.weight);
                }
            }

            // link the bias to all output nodes
            var oi = first_output;
            while (oi < first_hidden) : (oi += 1) {
                // get output neuron coordinates
                var output_pos = try self.layout.nodePosition(allocator, oi - first_output, .output);
                defer output_pos.deinit(allocator);
                coordinates[3] = output_pos.x;
                coordinates[4] = output_pos.y;
                coordinates[5] = output_pos.z;

                // add node to the graph
                try addNodeToBuilder(graph_builder, allocator, oi, .output, self.activationForNeuron(oi, first_output, first_hidden), output_pos.*);

                // find connection weight
                if (try fastNetworkLink(allocator, &coordinates, cppn, use_leo, bi, oi, options)) |link| {
                    defer link.deinit(allocator);
                    bias_list[oi] = link.weight;
                    // add edge to the graph
                    try addEdgeToBuilder(graph_builder, allocator, bi, oi, link.weight);
                }
            }
        }

        // NOTE: differs from goESHyperNEAT on purpose. It adds the hidden and output nodes to the graph only while
        // linking the bias, so without a bias node adding their edges fails with "target node not found". zig adds
        // them here in that case, in the same order.
        if (first_input == first_bias and graph_builder != null) {
            var hi = first_hidden;
            while (hi < last_hidden) : (hi += 1) {
                var hidden_position = try self.layout.nodePosition(allocator, hi - first_hidden, .hidden);
                defer hidden_position.deinit(allocator);
                try addNodeToBuilder(graph_builder, allocator, hi, .hidden, self.activationForNeuron(hi, first_output, first_hidden), hidden_position.*);
            }
            var oi = first_output;
            while (oi < first_hidden) : (oi += 1) {
                var output_pos = try self.layout.nodePosition(allocator, oi - first_output, .output);
                defer output_pos.deinit(allocator);
                try addNodeToBuilder(graph_builder, allocator, oi, .output, self.activationForNeuron(oi, first_output, first_hidden), output_pos.*);
            }
        }

        if (self.layout.hiddenCount() > 0) {
            // link input nodes to hidden ones
            var in = first_input;
            while (in < first_output) : (in += 1) {
                // get coordinates of input node
                var input_pos = try self.layout.nodePosition(allocator, in - first_input, .input);
                defer input_pos.deinit(allocator);
                coordinates[0] = input_pos.x;
                coordinates[1] = input_pos.y;
                coordinates[2] = input_pos.z;

                // add node to the graph
                try addNodeToBuilder(graph_builder, allocator, in, .input, self.activationForNeuron(in, first_output, first_hidden), input_pos.*);

                var hi = first_hidden;
                while (hi < last_hidden) : (hi += 1) {
                    // get hidden neuron coordinates
                    var hidden_pos = try self.layout.nodePosition(allocator, hi - first_hidden, .hidden);
                    defer hidden_pos.deinit(allocator);
                    coordinates[3] = hidden_pos.x;
                    coordinates[4] = hidden_pos.y;
                    coordinates[5] = hidden_pos.z;

                    // find connection weight
                    const link = try fastNetworkLink(allocator, &coordinates, cppn, use_leo, in, hi, options);
                    if (link) |l| {
                        try links.append(allocator, l);
                        // add edge to the graph
                        try addEdgeToBuilder(graph_builder, allocator, in, hi, l.weight);
                    }
                }
            }

            // link all hidden nodes to all output nodes.
            var hi = first_hidden;
            while (hi < last_hidden) : (hi += 1) {
                var hidden_pos = try self.layout.nodePosition(allocator, hi - first_hidden, .hidden);
                defer hidden_pos.deinit(allocator);
                coordinates[0] = hidden_pos.x;
                coordinates[1] = hidden_pos.y;
                coordinates[2] = hidden_pos.z;

                var oi = first_output;
                while (oi < first_hidden) : (oi += 1) {
                    // get output neuron coordinates
                    var output_pos = try self.layout.nodePosition(allocator, oi - first_output, .output);
                    defer output_pos.deinit(allocator);
                    coordinates[3] = output_pos.x;
                    coordinates[4] = output_pos.y;
                    coordinates[5] = output_pos.z;

                    // find connection weight
                    if (try fastNetworkLink(allocator, &coordinates, cppn, use_leo, hi, oi, options)) |link| {
                        try links.append(allocator, link);
                        // add edge to the graph
                        try addEdgeToBuilder(graph_builder, allocator, hi, oi, link.weight);
                    }
                }
            }
        } else {
            // connect all input nodes directly to all output nodes
            var in = first_input;
            while (in < first_output) : (in += 1) {
                // get coordinates of input node
                var input_pos = try self.layout.nodePosition(allocator, in - first_input, .input);
                defer input_pos.deinit(allocator);
                coordinates[0] = input_pos.x;
                coordinates[1] = input_pos.y;
                coordinates[2] = input_pos.z;

                // add node to the graph
                try addNodeToBuilder(graph_builder, allocator, in, .input, self.activationForNeuron(in, first_output, first_hidden), input_pos.*);

                var oi = first_output;
                while (oi < first_hidden) : (oi += 1) {
                    // get output neuron coordinates
                    var output_pos = try self.layout.nodePosition(allocator, oi - first_output, .output);
                    defer output_pos.deinit(allocator);
                    coordinates[3] = output_pos.x;
                    coordinates[4] = output_pos.y;
                    coordinates[5] = output_pos.z;

                    // find connection weight
                    if (try fastNetworkLink(allocator, &coordinates, cppn, use_leo, in, oi, options)) |link| {
                        try links.append(allocator, link);
                        // add edge to the graph
                        try addEdgeToBuilder(graph_builder, allocator, in, oi, link.weight);
                    }
                }
            }
        }

        // build activations
        var activations = try allocator.alloc(NodeActivationType, total_neuron_count);
        for (activations, 0..) |_, i| {
            activations[i] = self.activationForNeuron(i, first_output, first_hidden);
        }

        if (total_neuron_count == 0 or links.items.len == 0 or activations.len != total_neuron_count) {
            neat_log.debug("failed to create network solver: links [{d}], nodes [{d}], activations [{d}]\n", .{ links.items.len, total_neuron_count, activations.len });
            allocator.free(activations);
            return error.FailedToCreateNetworkSolver;
        }
        const modular_solver: *FastModularNetworkSolver = try .init(allocator, self.layout.bias_count(), self.layout.inputCount(), self.layout.outputCount(), total_neuron_count, activations, try links.toOwnedSlice(allocator), bias_list, null);
        return Solver.init(modular_solver);
    }

    fn activationForNeuron(self: *const Substrate, node_index: usize, first_output: usize, first_hidden: usize) NodeActivationType {
        if (node_index < first_output) {
            // bias and input neurons use the linear activation (sensors are loaded, not activated)
            return .linear;
        } else if (node_index < first_hidden) {
            return self.output_nodes_activation;
        } else {
            return self.hidden_nodes_activation;
        }
    }
};

fn fastNetworkLink(allocator: std.mem.Allocator, coordinates: []f64, cppn: Solver, use_leo: bool, source: usize, target: usize, options: *const Options) !?*FastNetworkLink {
    const outs = try queryCPPN(allocator, coordinates, cppn);
    defer allocator.free(outs);
    if (use_leo and outs[1] > 0) {
        // add links only when CPPN LEO output signals to
        return createLink(allocator, outs[0], source, target, options.hyperneat_ctx.?.weight_range);
    } else if (!use_leo and @abs(outs[0]) >= options.hyperneat_ctx.?.link_threshold) {
        // add only links with signal exceeding provided threshold
        return createThresholdNormalizedLink(allocator, outs[0], source, target, options.hyperneat_ctx.?.link_threshold, options.hyperneat_ctx.?.weight_range);
    }
    return null;
}

test "Substrate init" {
    const allocator = std.testing.allocator;
    const bias_count: usize = 1;
    const input_count: usize = 4;
    const hidden_count: usize = 2;
    const output_count: usize = 2;
    const layout: SubstrateLayout = .init(try GridSubstrateLayout.init(allocator, bias_count, input_count, hidden_count, output_count));

    // create new substrate
    var substrate = try Substrate.init(allocator, layout, .sigmoid_steepened, .linear);
    defer substrate.deinit(allocator);

    try std.testing.expectEqual(.sigmoid_steepened, substrate.hidden_nodes_activation);
    try std.testing.expectEqual(.linear, substrate.output_nodes_activation);
}

test "Substrate create network solver" {
    const allocator = std.testing.allocator;
    const bias_count: usize = 1;
    const input_count: usize = 4;
    const hidden_count: usize = 2;
    const output_count: usize = 2;

    const layout: SubstrateLayout = .init(try GridSubstrateLayout.init(allocator, bias_count, input_count, hidden_count, output_count));

    var cppn = try solverGenomeFromFile(allocator, std.testing.io, "data/test_cppn_hyperneat_genome.json");
    defer cppn.deinit(allocator);

    var context = try Options.json.readFile(allocator, std.testing.io, "data/test_hyperneat.json");
    defer context.deinit(allocator);

    var substrate = try Substrate.init(allocator, layout, .sigmoid_steepened, .linear);
    defer substrate.deinit(allocator);

    var solver = try substrate.createNetworkSolver(allocator, cppn, false, null, context);
    defer solver.deinit(allocator);

    // test solver
    const total_node_count = bias_count + input_count + hidden_count + output_count;
    try std.testing.expectEqual(total_node_count, solver.nodeCount());

    const total_link_count: usize = 12;
    try std.testing.expectEqual(total_link_count, solver.linkCount());

    // goESHyperNEAT expects { 1.0768005629123314, 1.131042391465084 } because its Substrate writes the target
    // coordinates to [2..4] (over the source z) instead of [3..5]; with that indexing zig gives the same values.
    try checkNetworkSolverOutputs(allocator, solver, &.{ 1.0250491652984794, 1.5100754688624802 }, 0);
}

test "Substrate create network solver with LEO" {
    const allocator = std.testing.allocator;
    const bias_count: usize = 1;
    const input_count: usize = 4;
    const hidden_count: usize = 2;
    const output_count: usize = 2;

    const layout: SubstrateLayout = .init(try GridSubstrateLayout.init(allocator, bias_count, input_count, hidden_count, output_count));

    var cppn = try solverGenomeFromFile(allocator, std.testing.io, "data/test_cppn_hyperneat_leo_genome.json");
    defer cppn.deinit(allocator);

    var context = try Options.json.readFile(allocator, std.testing.io, "data/test_hyperneat.json");
    defer context.deinit(allocator);

    var substrate = try Substrate.init(allocator, layout, .sigmoid_steepened, .linear);
    defer substrate.deinit(allocator);

    var solver = try substrate.createNetworkSolver(allocator, cppn, true, null, context);
    defer solver.deinit(allocator);

    // test solver
    const total_node_count = bias_count + input_count + hidden_count + output_count;
    try std.testing.expectEqual(total_node_count, solver.nodeCount());

    // goESHyperNEAT expects 16 links with its target coordinates at [2..4] (see the test above)
    const total_link_count: usize = 15;
    try std.testing.expectEqual(total_link_count, solver.linkCount());

    try checkNetworkSolverOutputs(allocator, solver, &.{ 1.5931849794411725, -0.471744823235153 }, 1e-5);
}

test "Substrate create network solver with graph builder" {
    const allocator = std.testing.allocator;
    const bias_count: usize = 1;
    const input_count: usize = 4;
    const hidden_count: usize = 2;
    const output_count: usize = 2;

    const layout: SubstrateLayout = .init(try GridSubstrateLayout.init(allocator, bias_count, input_count, hidden_count, output_count));

    // create graph builder
    var builder = try SubstrateGraphMLBuilder.init(allocator, "", false);
    defer builder.deinit(allocator);

    var cppn = try solverGenomeFromFile(allocator, std.testing.io, "data/test_cppn_hyperneat_genome.json");
    defer cppn.deinit(allocator);

    var context = try Options.json.readFile(allocator, std.testing.io, "data/test_hyperneat.json");
    defer context.deinit(allocator);

    var substrate = try Substrate.init(allocator, layout, .sigmoid_steepened, .linear);
    defer substrate.deinit(allocator);

    var solver = try substrate.createNetworkSolver(allocator, cppn, false, builder.builder(), context);
    defer solver.deinit(allocator);

    // test builder
    const total_nodes = bias_count + input_count + hidden_count + output_count;
    try std.testing.expectEqual(total_nodes, builder.nodesCount());
    const total_edges: usize = 12;
    try std.testing.expectEqual(total_edges, builder.edgesCount());

    // the nodes are added in order bias, hidden, output, input
    for (builder.nodes.items, [_]usize{ 0, 7, 8, 5, 6, 1, 2, 3, 4 }) |node, id| {
        try std.testing.expectEqual(id, node.id);
        const expected_type: NodeNeuronType = if (id == 0) .bias else if (id < 5) .input else if (id < 7) .output else .hidden;
        try std.testing.expectEqual(expected_type, node.neuron_type);
        try std.testing.expectEqual(substrate.activationForNeuron(id, 5, 7), node.activation);
    }

    // goESHyperNEAT checks the length of the written graph (5587), which differs here because of the target
    // coordinates (see the NOTE in createNetworkSolver) and the activation names; write it and read it back
    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try builder.write(&out.writer);
    var read_back = try SubstrateGraphMLBuilder.init(allocator, "", false);
    defer read_back.deinit(allocator);
    var reader: std.Io.Reader = .fixed(out.written());
    try read_back.read(allocator, &reader);
    try std.testing.expectEqualDeep(builder.nodes.items, read_back.nodes.items);
    try std.testing.expectEqualDeep(builder.edges.items, read_back.edges.items);

    // test outputs
    try checkNetworkSolverOutputs(allocator, solver, &.{ 1.0250491652984794, 1.5100754688624802 }, 0);
}

test "Substrate create network solver with graph builder and no bias" {
    const allocator = std.testing.allocator;
    const layout: SubstrateLayout = .init(try GridSubstrateLayout.init(allocator, 0, 4, 2, 2));

    var builder = try SubstrateGraphMLBuilder.init(allocator, "", true);
    defer builder.deinit(allocator);

    var cppn = try solverGenomeFromFile(allocator, std.testing.io, "data/test_cppn_hyperneat_genome.json");
    defer cppn.deinit(allocator);

    var context = try Options.json.readFile(allocator, std.testing.io, "data/test_hyperneat.json");
    defer context.deinit(allocator);

    var substrate = try Substrate.init(allocator, layout, .sigmoid_steepened, .linear);
    defer substrate.deinit(allocator);

    // goESHyperNEAT fails here with "target node not found" (see the NOTE in createNetworkSolver)
    var solver = try substrate.createNetworkSolver(allocator, cppn, false, builder.builder(), context);
    defer solver.deinit(allocator);

    try std.testing.expectEqual(solver.nodeCount(), builder.nodesCount());
    try std.testing.expectEqual(solver.linkCount(), builder.edgesCount());
    // hidden, output, then input nodes
    for (builder.nodes.items, [_]usize{ 6, 7, 4, 5, 0, 1, 2, 3 }) |node, id| try std.testing.expectEqual(id, node.id);
}

test "Substrate uses the output activator for output neurons" {
    var substrate: Substrate = .{ .layout = undefined, .hidden_nodes_activation = .sigmoid_steepened, .output_nodes_activation = .linear };
    // bias and inputs: indexes [0, 2), outputs: [2, 4), hidden: 4 and up
    try std.testing.expectEqual(NodeActivationType.linear, substrate.activationForNeuron(1, 2, 4));
    try std.testing.expectEqual(NodeActivationType.linear, substrate.activationForNeuron(3, 2, 4));
    try std.testing.expectEqual(NodeActivationType.sigmoid_steepened, substrate.activationForNeuron(4, 2, 4));
}
