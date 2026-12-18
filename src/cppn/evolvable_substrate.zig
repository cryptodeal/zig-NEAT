const std = @import("std");
const neat_log = @import("../log.zig");

const Solver = @import("../network/solver.zig");
const QuadNode = @import("quad_tree.zig").QuadNode;
const NodeActivationType = @import("../math/activations.zig").NodeActivationType;
const QuadPoint = @import("quad_tree.zig").QuadPoint;
const PointF = @import("quad_tree.zig").PointF;
const checkNetworkSolverOutputs = @import("root.zig").checkNetworkSolverOutputs;
const networkFromGenomeFile = @import("root.zig").networkFromGenomeFile;
const Network = @import("../network/network.zig").Network;
const NetworkSolver = @import("../network/network.zig").NetworkSolver;
const createLink = @import("root.zig").createLink;
const createThresholdNormalizedLink = @import("root.zig").createThresholdNormalizedLink;
const FastNetworkLink = @import("../network/fast_network.zig").FastNetworkLink;
const FastModularNetworkSolver = @import("../network/fast_network.zig").FastModularNetworkSolver;
const EvolvableSubstrateLayout = @import("evolvable_substrate_layout.zig").EvolvableSubstrateLayout;
const MappedEvolvableSubstrateLayout = @import("evolvable_substrate_layout.zig").MappedEvolvableSubstrateLayout;
const Options = @import("../opts.zig").Options;
const nodeVariance = @import("root.zig").nodeVariance;
const queryCPPN = @import("root.zig").queryCPPN;
const queryCPPNSteps = @import("root.zig").queryCPPNSteps;
const Genome = @import("../genetics/genome.zig").Genome;
const SubstrateGraphBuilder = @import("substrate_graph_builder.zig").SubstrateGraphBuilder;
const SubstrateGraphMLBuilder = @import("substrate_graph_builder.zig").SubstrateGraphMLBuilder;
const addNodeToBuilder = @import("substrate_graph_builder.zig").addNodeToBuilder;
const addEdgeToBuilder = @import("substrate_graph_builder.zig").addEdgeToBuilder;

/// The EvolvableSubstrate holds configuration of ANN produced by CPPN within hypecube where each 6-dimensional point
/// mark connection weight between two ANN units. The topology of ANN is not rigid as in plain substrate and can be evolved
/// by introducing novel nodes to the ANN. This provides extra benefits that the topology of ANN should not be handcrafted
/// by human, but produced during substrate generation from controlling CPPN and nodes locations may be arbitrary that suits
/// the best for the task at hand.
pub const EvolvableSubstrate = struct {
    /// The layout of neuron nodes in this substrate.
    layout: EvolvableSubstrateLayout,
    /// The activation function's type for the hidden neurons encoded.
    hidden_nodes_activation: NodeActivationType,
    /// The activation function's type for the output neurons encoded.
    output_nodes_activation: NodeActivationType,

    /// The CPPN network to describe geometry of substrate. Not owned by the substrate.
    cppn: ?*Network = null,
    /// The reusable coordinates buffer.
    coords: []f64,
    /// The activation depth of `cppn` (`Network.maxActivationDepthCapped(0)`), found once per
    /// `createNetworkSolver` rather than on every CPPN query; the error, if any, is returned by the first query.
    cppn_depth: anyerror!i64 = 0,

    /// Initializes a new EvolvableSubstrate with the activation functions for hidden and output neurons
    /// (e.g. `HyperNEATContext.substrate_activator` and `HyperNEATContext.outputActivator()`).
    pub fn init(allocator: std.mem.Allocator, layout: EvolvableSubstrateLayout, hidden_nodes_activation: NodeActivationType, output_nodes_activation: NodeActivationType) !*EvolvableSubstrate {
        const self = try allocator.create(EvolvableSubstrate);
        errdefer allocator.destroy(self);
        self.* = .{
            .layout = layout,
            .hidden_nodes_activation = hidden_nodes_activation,
            .output_nodes_activation = output_nodes_activation,
            .coords = try allocator.alloc(f64, 6), // (x1, y1, z1, x2, y2, z2)
        };
        @memset(self.coords, 0);
        return self;
    }

    /// Initializes a new EvolvableSubstrate with bias. The `cppn_bias` is given as the first CPPN input.
    pub fn initWithBias(allocator: std.mem.Allocator, layout: EvolvableSubstrateLayout, hidden_nodes_activation: NodeActivationType, output_nodes_activation: NodeActivationType, cppn_bias: f64) !*EvolvableSubstrate {
        const self = try allocator.create(EvolvableSubstrate);
        errdefer allocator.destroy(self);
        self.* = .{
            .layout = layout,
            .hidden_nodes_activation = hidden_nodes_activation,
            .output_nodes_activation = output_nodes_activation,
            .coords = try allocator.alloc(f64, 7), // (bias, x1, y1, z1, x2, y2, z2)
        };
        self.coords[0] = cppn_bias;
        @memset(self.coords[1..], 0);
        return self;
    }

    /// Frees the EvolvableSubstrate's layout, its CPPN input coordinates buffer and the EvolvableSubstrate itself.
    pub fn deinit(self: *const EvolvableSubstrate, allocator: std.mem.Allocator) void {
        self.layout.deinit(allocator);
        allocator.free(self.coords);
        allocator.destroy(self);
    }

    /// Initializes a new network Solver based on current substrate layout and provided Compositional Pattern Producing
    /// Network (CPPN), which is used to define connections between network nodes. Links are expressed by the CPPN's
    /// Link Expression Output when `HyperNEATContext.leo_enabled` is set, otherwise by the weight threshold
    /// (`link_threshold`). The CPPN is the phenotype Network; the caller keeps ownership of it. The optional
    /// `graph_builder` collects the nodes and edges of the created solver, to save or visualize it (see
    /// `SubstrateGraphMLBuilder`).
    pub fn createNetworkSolver(self: *EvolvableSubstrate, allocator: std.mem.Allocator, cppn: *Network, graph_builder: ?SubstrateGraphBuilder, context: *const Options) !Solver {
        self.cppn = cppn;
        // the CPPN doesn't change while the solver is built, so neither does its depth
        self.cppn_depth = cppn.maxActivationDepthCapped(0);

        // the network layers will be collected in order: bias, input, output, hidden
        const first_input: usize = 0;
        const first_output: usize = first_input + self.layout.inputCount();
        const first_hidden: usize = first_output + self.layout.outputCount();

        var links: std.ArrayList(*FastNetworkLink) = .empty;
        errdefer {
            for (links.items) |l| l.deinit(allocator);
            links.deinit(allocator);
        }
        // The map to hold already created connections
        var conn_map: std.StringHashMapUnmanaged(*FastNetworkLink) = .empty;
        defer {
            var iterator = conn_map.keyIterator();
            while (iterator.next()) |key| {
                allocator.free(key.*);
            }
            conn_map.deinit(allocator);
        }

        // Build connections from input nodes to the hidden nodes
        var root: *QuadNode = undefined;
        var in = first_input;
        while (in < first_output) : (in += 1) {
            // Analyze outgoing connectivity pattern from this input
            var input = try self.layout.nodePosition(allocator, in - first_input, .input);
            defer input.deinit(allocator);

            // add input node to graph
            try addNodeToBuilder(graph_builder, allocator, in, .input, .linear, input.*);

            root = try self.divideAndInit(allocator, input.x, input.y, input.z, true, context);
            defer root.deinit(allocator);

            const q_points = try self.pruneAndExpress(allocator, input.x, input.y, input.z, root, true, context);
            defer {
                for (q_points) |qp| qp.deinit(allocator);
                allocator.free(q_points);
            }

            // iterate over quad points and add nodes/connections
            for (q_points) |qp| {
                // add hidden node to the substrate layout (and the graph) if needed
                const target_idx = try self.addHiddenNode(allocator, qp, first_hidden, graph_builder);

                // add connection
                if (try self.addLink(allocator, &conn_map, &links, qp, in, target_idx, context)) |link| {
                    // add an edge to the graph
                    try addEdgeToBuilder(graph_builder, allocator, in, target_idx, link.weight);
                }
            }
        }

        // Build more hidden nodes into unexplored area through a number of iterations
        var first_hidden_iter = first_hidden;
        var last_hidden: i64 = @intCast(first_hidden_iter + self.layout.hiddenCount());
        var step: usize = 0;
        while (step < context.es_hyperneat_ctx.?.es_iterations) : (step += 1) {
            var hi: i64 = @intCast(first_hidden_iter);
            while (hi < last_hidden) : (hi += 1) {
                // Analyze outgoing connectivity pattern from this hidden node
                const hidden = try self.layout.nodePosition(allocator, @as(usize, @intCast(hi)) - first_hidden, .hidden);

                root = try self.divideAndInit(allocator, hidden.x, hidden.y, hidden.z, true, context);
                defer root.deinit(allocator);

                const q_points = try self.pruneAndExpress(allocator, hidden.x, hidden.y, hidden.z, root, true, context);
                defer {
                    for (q_points) |qp| qp.deinit(allocator);
                    allocator.free(q_points);
                }

                // iterate over quad points and add nodes/connections
                for (q_points) |qp| {
                    // add hidden node to the substrate layout (and the graph) if needed
                    const target_idx = try self.addHiddenNode(allocator, qp, first_hidden, graph_builder);

                    // add connection
                    if (try self.addLink(allocator, &conn_map, &links, qp, @as(usize, @intCast(hi)), target_idx, context)) |link| {
                        // add an edge to the graph
                        try addEdgeToBuilder(graph_builder, allocator, @as(usize, @intCast(hi)), target_idx, link.weight);
                    }
                }
            }
            // move to the next window: the hidden nodes added during this iteration
            first_hidden_iter = @intCast(last_hidden);
            last_hidden = @intCast(first_hidden + self.layout.hiddenCount());
        }

        // Connect hidden nodes to the output
        var oi: usize = first_output;
        while (oi < first_hidden) : (oi += 1) {
            // Analyze incoming connectivity pattern
            var output = try self.layout.nodePosition(allocator, oi - first_output, .output);
            defer output.deinit(allocator);

            // add output node to graph
            try addNodeToBuilder(graph_builder, allocator, oi, .output, self.output_nodes_activation, output.*);

            root = try self.divideAndInit(allocator, output.x, output.y, output.z, false, context);
            defer root.deinit(allocator);

            const q_points = try self.pruneAndExpress(allocator, output.x, output.y, output.z, root, false, context);
            defer {
                for (q_points) |qp| qp.deinit(allocator);
                allocator.free(q_points);
            }

            // iterate over quad points and add nodes/connections where appropriate
            for (q_points) |qp| {
                var node_point = try PointF.initZ(allocator, qp.x1, qp.y1, qp.z1);
                defer node_point.deinit(allocator);
                var source_idx = self.layout.indexOfHidden(node_point) catch continue;
                source_idx += first_hidden; // adjust index to the global indexes space

                // add connection
                if (try self.addLink(allocator, &conn_map, &links, qp, source_idx, oi, context)) |link| {
                    // add an edge to the graph
                    try addEdgeToBuilder(graph_builder, allocator, source_idx, oi, link.weight);
                }
            }
        }

        const total_neuron_count = self.layout.inputCount() + self.layout.outputCount() + self.layout.hiddenCount();
        // build activations
        var activations = try allocator.alloc(NodeActivationType, total_neuron_count);
        var i: usize = 0;
        while (i < total_neuron_count) : (i += 1) {
            if (i < first_output) {
                // input nodes use the linear activation (sensors are loaded, not activated)
                activations[i] = .linear;
            } else if (i < first_hidden) {
                // output nodes activation
                activations[i] = self.output_nodes_activation;
            } else {
                // hidden nodes activation
                activations[i] = self.hidden_nodes_activation;
            }
        }

        // a substrate without links is valid; its outputs stay at zero
        if (total_neuron_count == 0 or activations.len != total_neuron_count) {
            neat_log.debug("failed to create network solver: links [{d}], nodes [{d}], activations [{d}], LEO [{}]\n", .{ links.items.len, total_neuron_count, activations.len, context.hyperneat_ctx.?.leo_enabled });
            allocator.free(activations);
            return error.FailedToCreateNetworkSolver;
        }

        neat_log.debug("creating network solver: links [{d}], nodes [{d}]: input [{d}], output [{d}], hidden [{d}]\n", .{ links.items.len, total_neuron_count, self.layout.inputCount(), self.layout.outputCount(), self.layout.hiddenCount() });

        // create fast network solver
        const modular_solver = try FastModularNetworkSolver.init(allocator, 0, self.layout.inputCount(), self.layout.outputCount(), total_neuron_count, activations, try links.toOwnedSlice(allocator), null, null);
        return Solver.init(modular_solver);
    }

    fn addHiddenNode(self: *const EvolvableSubstrate, allocator: std.mem.Allocator, qp: *const QuadPoint, first_hidden: usize, graph_builder: ?SubstrateGraphBuilder) !usize {
        var node_point = try PointF.initZ(allocator, qp.x2, qp.y2, qp.z2);
        var added = false;
        var target_idx = self.layout.indexOfHidden(node_point) catch blk: {
            // add hidden node to the substrate layout
            var temp_idx = try self.layout.addHiddenNode(allocator, node_point);
            temp_idx += first_hidden;
            added = true;
            // add a node to the graph
            try addNodeToBuilder(graph_builder, allocator, temp_idx, .hidden, self.hidden_nodes_activation, node_point.*);
            break :blk temp_idx;
        };
        if (!added) {
            target_idx += first_hidden;
            node_point.deinit(allocator);
        }
        return target_idx;
    }

    /// Adds a link from the neuron at index `source` to the one at `target` for the quad point, unless one exists
    /// already: with LEO enabled when its LEO output is positive, else when its weight reaches the link threshold
    /// (normalized to the weight range). Returns the new link, or null if none was added.
    fn addLink(_: *const EvolvableSubstrate, allocator: std.mem.Allocator, conn_map: *std.StringHashMapUnmanaged(*FastNetworkLink), connections: *std.ArrayList(*FastNetworkLink), qp: *const QuadPoint, source: usize, target: usize, context: *const Options) !?*FastNetworkLink {
        const key = try std.fmt.allocPrint(allocator, "{d}_{d}", .{ source, target });
        if (conn_map.contains(key)) {
            allocator.free(key);
            return null;
        }
        var link: ?*FastNetworkLink = null;
        const use_leo = context.hyperneat_ctx.?.leo_enabled;
        // without a LEO output qp.leo is 1, so the link is enabled unconditionally
        if (use_leo and qp.leo > 0) {
            link = try createLink(allocator, qp.weight, source, target, context.hyperneat_ctx.?.weight_range);
        } else if (!use_leo and @abs(qp.weight) >= context.hyperneat_ctx.?.link_threshold) {
            // add only connections with signal exceeding provided threshold
            link = try createThresholdNormalizedLink(allocator, qp.weight, source, target, context.hyperneat_ctx.?.link_threshold, context.hyperneat_ctx.?.weight_range);
        }
        if (link) |l| {
            try connections.append(allocator, l);
            try conn_map.put(allocator, key, l);
            return l;
        } else {
            allocator.free(key);
            return null;
        }
    }
    /// Divides and initialize the quadtree from provided coordinates of source (outgoing = true) or target node (outgoing = false) at (a, b, c).
    /// Returns quadtree, in which each quadnode at (x,y) stores CPPN activation level for its position. The initialized
    /// quadtree is used in the PruningAndExtraction phase to generate the actual ANN connections.
    fn divideAndInit(self: *const EvolvableSubstrate, allocator: std.mem.Allocator, a: f64, b: f64, c: f64, outgoing: bool, context: *const Options) !*QuadNode {
        const es_ctx = context.es_hyperneat_ctx.?;
        const root = try QuadNode.init(allocator, 0, 0, es_ctx.width, es_ctx.height, 1);
        var queue: std.DoublyLinkedList = .{};
        queue.append(&root.node);
        while (queue.popFirst()) |queue_node| {
            // de-queue
            var p: *QuadNode = @fieldParentPtr("node", queue_node);
            // Divide into sub-regions (in the parent's Z plane) and assign children to parent
            try p.nodes.append(allocator, try QuadNode.initZ(allocator, p.x - p.width / 2, p.y - p.height / 2, p.z, p.width / 2, p.height / 2, p.level + 1));
            try p.nodes.append(allocator, try QuadNode.initZ(allocator, p.x - p.width / 2, p.y + p.height / 2, p.z, p.width / 2, p.height / 2, p.level + 1));
            try p.nodes.append(allocator, try QuadNode.initZ(allocator, p.x + p.width / 2, p.y - p.height / 2, p.z, p.width / 2, p.height / 2, p.level + 1));
            try p.nodes.append(allocator, try QuadNode.initZ(allocator, p.x + p.width / 2, p.y + p.height / 2, p.z, p.width / 2, p.height / 2, p.level + 1));

            for (p.nodes.items) |node| {
                if (outgoing) {
                    // Querying connection from input or hidden node (Outgoing connectivity pattern)
                    allocator.free(node.cppn_out);
                    node.cppn_out = try self.queryCPPNImpl(allocator, a, b, c, node.x, node.y, node.z);
                } else {
                    // Querying connection to output node (Incoming connectivity pattern)
                    allocator.free(node.cppn_out);
                    node.cppn_out = try self.queryCPPNImpl(allocator, node.x, node.y, node.z, a, b, c);
                }
            }

            // Divide until initial resolution or if variance is still high
            if (p.level < context.es_hyperneat_ctx.?.initial_depth or (p.level < context.es_hyperneat_ctx.?.maximal_depth and nodeVariance(p) > context.es_hyperneat_ctx.?.division_threshold)) {
                for (p.nodes.items) |child| {
                    queue.append(&child.node);
                }
            }
        }

        return root;
    }

    /// Decides what regions should have higher neuron density based on variation and express new neurons and connections into
    /// these regions.
    /// Receives coordinates of source (outgoing = true) or target node (outgoing = false) at (a, b, c) and initialized quadtree node.
    /// Adds the connections that are in bands of the two-dimensional cross-section of the  hypercube containing the source
    /// or target node to the connections list and return modified list.
    fn pruneAndExpress(self: *const EvolvableSubstrate, allocator: std.mem.Allocator, a: f64, b: f64, c: f64, node: *const QuadNode, outgoing: bool, context: *const Options) ![]*QuadPoint {
        var connections: std.ArrayList(*QuadPoint) = .empty;
        // fast check
        if (node.nodes.items.len == 0) return &.{};

        // Traverse quadtree depth-first until the current node’s variance is smaller than the variance threshold or
        // until the node has no children (which means that the variance is zero).
        var left: f64 = 0;
        var right: f64 = 0;
        var top: f64 = 0;
        var bottom: f64 = 0;
        for (node.nodes.items) |quad_node| {
            const child_variance = nodeVariance(quad_node);
            if (child_variance >= context.es_hyperneat_ctx.?.variance_threshold) {
                const new_cxns = try self.pruneAndExpress(allocator, a, b, c, quad_node, outgoing, context);
                defer allocator.free(new_cxns);
                try connections.appendSlice(allocator, new_cxns);
            } else if (!context.hyperneat_ctx.?.leo_enabled or quad_node.leo() > 0) {
                // Band pruning: always when LEO is disabled, otherwise only where the LEO output is above zero.
                // Determine if point is in a band by checking neighbor CPPN values
                if (outgoing) {
                    left = @abs(quad_node.weight() - try self.queryCPPNWeight(allocator, a, b, c, quad_node.x - node.width, quad_node.y, quad_node.z));
                    right = @abs(quad_node.weight() - try self.queryCPPNWeight(allocator, a, b, c, quad_node.x + node.width, quad_node.y, quad_node.z));
                    top = @abs(quad_node.weight() - try self.queryCPPNWeight(allocator, a, b, c, quad_node.x, quad_node.y - node.height, quad_node.z));
                    bottom = @abs(quad_node.weight() - try self.queryCPPNWeight(allocator, a, b, c, quad_node.x, quad_node.y + node.height, quad_node.z));
                } else {
                    left = @abs(quad_node.weight() - try self.queryCPPNWeight(allocator, quad_node.x - node.width, quad_node.y, quad_node.z, a, b, c));
                    right = @abs(quad_node.weight() - try self.queryCPPNWeight(allocator, quad_node.x + node.width, quad_node.y, quad_node.z, a, b, c));
                    top = @abs(quad_node.weight() - try self.queryCPPNWeight(allocator, quad_node.x, quad_node.y - node.height, quad_node.z, a, b, c));
                    bottom = @abs(quad_node.weight() - try self.queryCPPNWeight(allocator, quad_node.x, quad_node.y + node.height, quad_node.z, a, b, c));
                }
                if (@max(@min(top, bottom), @min(left, right)) > context.es_hyperneat_ctx.?.banding_threshold) {
                    // Create new connection specified by QuadPoint(x1,y1,z1,x2,y2,z2,weight) in 6D hypercube
                    var conn: *QuadPoint = undefined;
                    if (outgoing) {
                        conn = try QuadPoint.init(allocator, a, b, c, quad_node.x, quad_node.y, quad_node.z, quad_node);
                    } else {
                        conn = try QuadPoint.init(allocator, quad_node.x, quad_node.y, quad_node.z, a, b, c, quad_node);
                    }
                    try connections.append(allocator, conn);
                }
            }
        }
        return connections.toOwnedSlice(allocator);
    }

    /// Queries the CPPN like `queryCPPNImpl`, but returns only its first output (the weight), read straight from
    /// the CPPN's first output node instead of an allocated copy of all the outputs.
    fn queryCPPNWeight(self: *const EvolvableSubstrate, allocator: std.mem.Allocator, x1: f64, y1: f64, z1: f64, x2: f64, y2: f64, z2: f64) !f64 {
        const cppn = self.cppn.?;
        self.setCoords(x1, y1, z1, x2, y2, z2);
        // the same steps as `queryCPPNSteps` through a NetworkSolver
        if (!try cppn.flush()) {
            neat_log.debug("failed to flush CPPN network\n", .{});
            return error.FlushFailed;
        }
        cppn.loadSensors(self.coords);
        const steps = try self.cppn_depth;
        if (steps == 0) return error.ErrZeroActivationStepsRequested;
        if (!try cppn.forwardSteps(allocator, steps)) {
            neat_log.debug("failed to relax CPPN network recursively\n", .{});
            return error.RecursiveActivationFailed;
        }
        return cppn.outputs[0].activation;
    }

    /// Sets the coordinates of a CPPN query, after the bias if there is one.
    fn setCoords(self: *const EvolvableSubstrate, x1: f64, y1: f64, z1: f64, x2: f64, y2: f64, z2: f64) void {
        const offset: usize = if (self.coords.len == 7) 1 else 0; // 1 when the CPPN bias is defined
        self.coords[offset] = x1;
        self.coords[offset + 1] = y1;
        self.coords[offset + 2] = z1;
        self.coords[offset + 3] = x2;
        self.coords[offset + 4] = y2;
        self.coords[offset + 5] = z2;
    }

    fn queryCPPNImpl(self: *const EvolvableSubstrate, allocator: std.mem.Allocator, x1: f64, y1: f64, z1: f64, x2: f64, y2: f64, z2: f64) ![]f64 {
        self.setCoords(x1, y1, z1, x2, y2, z2);
        // query the CPPN Network through a NetworkSolver that does not own it, activating it as many steps as
        // `queryCPPN`'s `recursiveSteps` would, with the depth found in `createNetworkSolver`
        var cppn_solver: NetworkSolver = .{ .network = self.cppn.? };
        return queryCPPNSteps(allocator, self.coords, Solver.init(&cppn_solver), try self.cppn_depth);
    }
};

const cppn_hyperneat_test_genome_path = "data/test_cppn_hyperneat_genome.json";

test "EvolvableSubstrate create network solver" {
    const allocator = std.testing.allocator;
    const input_count: usize = 4;
    const output_count: usize = 2;

    var layout: EvolvableSubstrateLayout = .init(try MappedEvolvableSubstrateLayout.init(allocator, input_count, output_count));

    var substr = try EvolvableSubstrate.init(allocator, layout, .sigmoid_steepened, .linear);
    defer substr.deinit(allocator);

    const cppn = try networkFromGenomeFile(allocator, std.testing.io, cppn_hyperneat_test_genome_path);
    defer cppn.deinit(allocator);

    var context = try Options.json.readFile(allocator, std.testing.io, "data/test_es_hyperneat.json");
    defer context.deinit(allocator);

    // test solver creation
    var graph = try SubstrateGraphMLBuilder.init(allocator, "TestEvolvableSubstrate_CreateNetworkSolver", false);
    defer graph.deinit(allocator);
    var solver = try substr.createNetworkSolver(allocator, cppn, graph.builder(), context);
    defer solver.deinit(allocator);

    const total_node_count = input_count + output_count + layout.hiddenCount();
    try std.testing.expectEqual(total_node_count, solver.nodeCount());
    try std.testing.expectEqual(@as(usize, 27), solver.linkCount());

    // the graph has every node and link of the solver
    try std.testing.expectEqual(total_node_count, graph.nodesCount());
    try std.testing.expectEqual(@as(usize, 27), graph.edgesCount());

    // inputs use Linear, outputs the output activation and hidden nodes the hidden activation
    const fast: *FastModularNetworkSolver = @ptrCast(@alignCast(solver.ptr));
    for (fast.activation_functions, 0..) |activation, i| {
        const expected: NodeActivationType = if (i < input_count) .linear else if (i < input_count + output_count) .linear else .sigmoid_steepened;
        try std.testing.expectEqual(expected, activation);
    }

    try checkNetworkSolverOutputs(allocator, solver, &.{ 0, 0 }, 1e-8);
}

test "EvolvableSubstrate create network solver LEO" {
    const allocator = std.testing.allocator;
    const input_count: usize = 4;
    const output_count: usize = 2;

    var layout: EvolvableSubstrateLayout = .init(try MappedEvolvableSubstrateLayout.init(allocator, input_count, output_count));

    var substr = try EvolvableSubstrate.init(allocator, layout, .sigmoid_steepened, .linear);
    defer substr.deinit(allocator);

    const cppn = try networkFromGenomeFile(allocator, std.testing.io, "data/test_cppn_hyperneat_leo_genome.json");
    defer cppn.deinit(allocator);

    var context = try Options.json.readFile(allocator, std.testing.io, "data/test_es_hyperneat.json");
    defer context.deinit(allocator);

    // test solver creation
    context.hyperneat_ctx.?.leo_enabled = true;
    var graph = try SubstrateGraphMLBuilder.init(allocator, "TestEvolvableSubstrate_CreateNetworkSolver", false);
    defer graph.deinit(allocator);
    var solver = try substr.createNetworkSolver(allocator, cppn, graph.builder(), context);
    defer solver.deinit(allocator);

    const total_node_count = input_count + output_count + layout.hiddenCount();
    try std.testing.expectEqual(total_node_count, solver.nodeCount());
    try std.testing.expectEqual(@as(usize, 5), solver.linkCount());

    try std.testing.expectEqual(total_node_count, graph.nodesCount());
    try std.testing.expectEqual(@as(usize, 5), graph.edgesCount());

    try checkNetworkSolverOutputs(allocator, solver, &.{ 0, 0 }, 1e-8);
}

test "EvolvableSubstrate create network solver without links" {
    const allocator = std.testing.allocator;
    const input_count: usize = 4;
    const output_count: usize = 2;

    var layout: EvolvableSubstrateLayout = .init(try MappedEvolvableSubstrateLayout.init(allocator, input_count, output_count));

    var substr = try EvolvableSubstrate.init(allocator, layout, .sigmoid_steepened, .linear);
    defer substr.deinit(allocator);

    const cppn = try networkFromGenomeFile(allocator, std.testing.io, cppn_hyperneat_test_genome_path);
    defer cppn.deinit(allocator);

    var context = try Options.json.readFile(allocator, std.testing.io, "data/test_es_hyperneat.json");
    defer context.deinit(allocator);

    // no CPPN weight reaches this threshold, so no links are expressed; that is not an error
    context.hyperneat_ctx.?.link_threshold = 1.0;
    var solver = try substr.createNetworkSolver(allocator, cppn, null, context);
    defer solver.deinit(allocator);

    try std.testing.expectEqual(input_count + output_count + layout.hiddenCount(), solver.nodeCount());
    try std.testing.expectEqual(@as(usize, 0), solver.linkCount());

    try checkNetworkSolverOutputs(allocator, solver, &.{ 0, 0 }, 1e-8);
}

test "EvolvableSubstrate create network solver with several ES iterations" {
    const allocator = std.testing.allocator;
    const input_count: usize = 4;
    const output_count: usize = 2;

    var layout: EvolvableSubstrateLayout = .init(try MappedEvolvableSubstrateLayout.init(allocator, input_count, output_count));

    var substr = try EvolvableSubstrate.init(allocator, layout, .sigmoid_steepened, .linear);
    defer substr.deinit(allocator);

    const cppn = try networkFromGenomeFile(allocator, std.testing.io, cppn_hyperneat_test_genome_path);
    defer cppn.deinit(allocator);

    var context = try Options.json.readFile(allocator, std.testing.io, "data/test_es_hyperneat.json");
    defer context.deinit(allocator);

    // each iteration explores only the hidden nodes added by the previous one; the expected values are for ESIterations
    // = 3
    context.es_hyperneat_ctx.?.es_iterations = 3;
    var solver = try substr.createNetworkSolver(allocator, cppn, null, context);
    defer solver.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 10), layout.hiddenCount());
    try std.testing.expectEqual(@as(usize, 16), solver.nodeCount());
    try std.testing.expectEqual(@as(usize, 32), solver.linkCount());

    try checkNetworkSolverOutputs(allocator, solver, &.{ 0, 0 }, 1e-8);
}
