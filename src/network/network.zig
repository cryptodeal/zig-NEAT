const std = @import("std");
const neat_log = @import("../log.zig");

const activateModule = @import("root.zig").activateModule;
const activateNode = @import("root.zig").activateNode;
const NodeActivationType = @import("../math/activations.zig").NodeActivationType;
const Solver = @import("solver.zig");
const NodeNeuronType = @import("root.zig").NodeNeuronType;
const Graph = @import("../graph/root.zig").Graph;
const printPath = @import("utils.zig").printPath;
const NNode = @import("nnode.zig").NNode;
const FastNetworkLink = @import("fast_network.zig").FastNetworkLink;
const FastControlNode = @import("fast_network.zig").FastControlNode;
const FastModularNetworkSolver = @import("fast_network.zig").FastModularNetworkSolver;

/// Network is a collection of all nodes within an organism's phenotype, which
/// effectively defines Neural Network topology. The point of the network is to
/// define a single entity which can evolve or learn on its own, even though
/// it may be part of a larger framework.
pub const Network = struct {
    /// Writes the Network graph in the GraphViz DOT format: `Network.dot.write(net, writer)`.
    pub const dot = @import("formats/dot.zig");
    /// Writes the Network graph in the Cytoscape JSON format: `Network.cytoscape.write(net, writer)` or
    /// `Network.cytoscape.writeWithStyle(net, writer, style)`.
    pub const cytoscape = @import("formats/cytoscape.zig");

    /// The Network's id.
    id: i64,
    /// The Network's name. Not owned by the Network; solvers built from it copy it.
    name: []const u8 = "",
    /// Slice of NNodes that output from the Network.
    outputs: []*NNode,

    /// The number of links in the Network (0 if not yet counted).
    num_links: usize = 0,

    /// Slice of all NNodes in the Network (excluding MIMO control nodes).
    all_nodes: []*NNode,

    /// Slice of NNodes that input into the Network.
    inputs: []*NNode,

    /// Slice of NNodes that connect Network modules.
    control_nodes: []*NNode = &.{},

    /// List of all NNodes in the Network including MIMOControlNodes.
    all_nodes_MIMO: std.ArrayList(*NNode),

    /// The Network's associated Graph. It is built on first use by `getGraph` (it is only needed to find the
    /// activation paths of modular Networks), so it is empty until then.
    graph: Graph(i64, void, f64) = .empty,
    /// Whether `graph` has been built.
    graph_built: bool = false,

    /// Allocates a new Network with the given id from its input, output and all nodes, taking ownership of the node
    /// slices and the nodes. The caller owns it.
    pub fn init(allocator: std.mem.Allocator, in: []*NNode, out: []*NNode, all: []*NNode, net_id: i64) !*Network {
        var self: *Network = try allocator.create(Network);
        errdefer allocator.destroy(self);
        self.* = .{
            .id = net_id,
            .inputs = in,
            .outputs = out,
            .all_nodes = all,
            .all_nodes_MIMO = .empty,
        };
        try self.all_nodes_MIMO.appendSlice(allocator, all);
        return self;
    }

    /// Allocates a new modular Network like `init`, with the control nodes `control`, which it takes ownership of. The
    /// caller owns it.
    pub fn initModular(allocator: std.mem.Allocator, in: []*NNode, out: []*NNode, all: []*NNode, control: []*NNode, net_id: i64) !*Network {
        var self: *Network = try Network.init(allocator, in, out, all, net_id);
        self.control_nodes = control;
        try self.all_nodes_MIMO.appendSlice(allocator, control);
        return self;
    }

    /// Returns the Network's Graph, building it on first use: an edge for each outgoing Link of the base nodes, then
    /// for each incoming and outgoing Link of the control nodes.
    pub fn getGraph(self: *Network, allocator: std.mem.Allocator) !*Graph(i64, void, f64) {
        if (self.graph_built) return &self.graph;
        var graph: Graph(i64, void, f64) = .empty;
        errdefer graph.deinit(allocator);
        for (self.all_nodes) |node| {
            for (node.outgoing.items) |edge| {
                try graph.addEdge(allocator, edge.in_node.?.id, {}, edge.out_node.?.id, {}, edge.cxn_weight);
            }
        }
        for (self.control_nodes) |node| {
            for (node.incoming.items) |edge| {
                try graph.addEdge(allocator, edge.in_node.?.id, {}, edge.out_node.?.id, {}, edge.cxn_weight);
            }
            for (node.outgoing.items) |edge| {
                try graph.addEdge(allocator, edge.in_node.?.id, {}, edge.out_node.?.id, {}, edge.cxn_weight);
            }
        }
        self.graph.deinit(allocator);
        self.graph = graph;
        self.graph_built = true;
        return &self.graph;
    }

    /// Frees the Network's nodes and their links, its control nodes, its node lists and graph, and the Network itself.
    pub fn deinit(self: *Network, allocator: std.mem.Allocator) void {
        for (self.control_nodes) |n| {
            for (n.outgoing.items) |l| l.deinit(allocator);
        }
        allocator.free(self.control_nodes);
        for (self.all_nodes_MIMO.items) |n| {
            for (n.incoming.items) |l| l.deinit(allocator);
            n.deinit(allocator);
        }
        allocator.free(self.all_nodes);
        allocator.free(self.inputs);
        allocator.free(self.outputs);
        self.all_nodes_MIMO.deinit(allocator);
        self.graph.deinit(allocator);
        allocator.destroy(self);
    }

    /// Returns a new NetworkSolver (implements Solver), backed by this Network instance.
    pub fn getSolver(self: *Network, allocator: std.mem.Allocator) !*NetworkSolver {
        return NetworkSolver.init(allocator, self);
    }

    /// Initializes a new FastNetworkSolver based on the architecture of this network.
    /// It's primarily aimed for big networks to improve processing speed.
    pub fn fastNetworkSolver(self: *const Network, allocator: std.mem.Allocator) !Solver {
        // calculate neurons per layer
        const output_neuron_count = self.outputs.len;

        // build bias, input and hidden neurons lists
        var bias_neuron_count: usize = 0;
        var in_list: std.ArrayList(*NNode) = .empty;
        defer in_list.deinit(allocator);
        var bias_list: std.ArrayList(*NNode) = .empty;
        defer bias_list.deinit(allocator);
        var hidden_list: std.ArrayList(*NNode) = .empty;
        defer hidden_list.deinit(allocator);
        for (self.all_nodes) |ne| {
            switch (ne.neuron_type) {
                .bias => {
                    bias_neuron_count += 1;
                    try bias_list.append(allocator, ne);
                },
                .input => try in_list.append(allocator, ne),
                .hidden => try hidden_list.append(allocator, ne),
                else => continue,
            }
        }

        const input_neuron_count = in_list.items.len;
        const total_neuron_count = self.all_nodes.len;

        // create activation functions array
        const activations = try allocator.alloc(NodeActivationType, total_neuron_count);
        var neuron_lookup: std.AutoHashMapUnmanaged(i64, usize) = .empty; // id:index
        defer neuron_lookup.deinit(allocator);

        // walk through neuron nodes in order: bias, input, output, hidden
        var neuron_idx = try processList(allocator, 0, bias_list.items, activations, &neuron_lookup);
        neuron_idx = try processList(allocator, neuron_idx, in_list.items, activations, &neuron_lookup);
        neuron_idx = try processList(allocator, neuron_idx, self.outputs, activations, &neuron_lookup);
        _ = try processList(allocator, neuron_idx, hidden_list.items, activations, &neuron_lookup);

        // walk through neurons in order: input, output, hidden and create bias and connections lists
        const biases = try allocator.alloc(f64, total_neuron_count);
        for (biases) |*v| v.* = 0;

        var connections: std.ArrayList(*FastNetworkLink) = .empty;

        var in_connects = try processIncomingConnections(allocator, in_list.items, biases, &neuron_lookup);
        try connections.appendSlice(allocator, in_connects);
        allocator.free(in_connects);
        in_connects = try processIncomingConnections(allocator, hidden_list.items, biases, &neuron_lookup);
        try connections.appendSlice(allocator, in_connects);
        allocator.free(in_connects);
        in_connects = try processIncomingConnections(allocator, self.outputs, biases, &neuron_lookup);
        try connections.appendSlice(allocator, in_connects);
        allocator.free(in_connects);

        // walk through control neurons
        const mod_count = self.control_nodes.len;
        const modules = try allocator.alloc(*FastControlNode, mod_count);
        for (self.control_nodes, 0..) |cn, i| {
            // collect inputs
            const inputs = try allocator.alloc(usize, cn.incoming.items.len);
            for (cn.incoming.items, 0..) |in, j| {
                const in_i = neuron_lookup.get(in.in_node.?.id);
                if (in_i != null) {
                    const in_idx = in_i.?;
                    inputs[j] = in_idx;
                } else {
                    neat_log.debug("failed lookup for input neuron with id {d} at control neuron {d}\n", .{ in.in_node.?.id, cn.id });
                    return error.NeuronLookupFailed;
                }
            }
            // collect outputs
            const outputs = try allocator.alloc(usize, cn.outgoing.items.len);
            for (cn.outgoing.items, 0..) |out, j| {
                const out_i = neuron_lookup.get(out.out_node.?.id);
                if (out_i != null) {
                    const out_idx = out_i.?;
                    outputs[j] = out_idx;
                } else {
                    neat_log.debug("failed lookup for output neuron with id {d} at control neuron {d}\n", .{ out.out_node.?.id, cn.id });
                    return error.NeuronLookupFailed;
                }
            }
            // build control node
            modules[i] = try FastControlNode.init(allocator, inputs, outputs, cn.activation_type);
        }

        const modular_solver = try FastModularNetworkSolver.init(allocator, bias_neuron_count, input_neuron_count, output_neuron_count, total_neuron_count, activations, try connections.toOwnedSlice(allocator), biases, modules);
        errdefer modular_solver.deinit(allocator);
        // the solver keeps the Network's id and its own copy of the name
        modular_solver.id = self.id;
        modular_solver.name = try allocator.dupe(u8, self.name);
        return Solver.init(modular_solver);
    }

    /// Unique Id generator for Network's Nodes.
    pub fn nodeIdGenerator(self: *const Network) i64 {
        return @intCast(self.all_nodes.len);
    }

    fn processList(allocator: std.mem.Allocator, start_idx: usize, n_list: []const *NNode, activations: []NodeActivationType, neuron_lookup: *std.AutoHashMapUnmanaged(i64, usize)) !usize {
        var idx = start_idx;
        for (n_list) |ne| {
            activations[idx] = ne.activation_type;
            try neuron_lookup.put(allocator, ne.id, idx);
            idx += 1;
        }
        return idx;
    }

    fn processIncomingConnections(allocator: std.mem.Allocator, n_list: []const *NNode, biases: []f64, neuron_lookup: *const std.AutoHashMapUnmanaged(i64, usize)) ![]*FastNetworkLink {
        var connections: std.ArrayList(*FastNetworkLink) = .empty;
        for (n_list) |ne| {
            const target_i = neuron_lookup.get(ne.id);
            if (target_i != null) {
                const target_idx = target_i.?;
                for (ne.incoming.items) |in| {
                    const src_i = neuron_lookup.get(in.in_node.?.id);
                    if (src_i != null) {
                        const src_idx = src_i.?;
                        if (in.in_node.?.neuron_type == .bias) {
                            // store bias for target neuron
                            biases[target_idx] += in.cxn_weight;
                        } else {
                            // save connection
                            const conn = try FastNetworkLink.init(allocator, src_idx, target_idx, in.cxn_weight);
                            try connections.append(allocator, conn);
                        }
                    } else {
                        neat_log.debug("failed lookup for source neuron with id {d}\n", .{in.in_node.?.id});
                        return error.NeuronLookupFailed;
                    }
                }
            } else {
                neat_log.debug("failed lookup for target neuron with id {d}\n", .{ne.id});
                return error.NeuronLookupFailed;
            }
        }
        return connections.toOwnedSlice(allocator);
    }

    /// Checks whether NNode with given Id is a control node.
    pub fn isControlNode(self: *const Network, nid: i64) bool {
        for (self.control_nodes) |cn| if (cn.id == nid) return true;
        return false;
    }

    /// Flushes Network state by removing all current activations. Returns true if network
    /// flushed successfully; else returns error.
    pub fn flush(self: *const Network) !bool {
        // flush back recursively
        for (self.all_nodes) |node| {
            node.flushback();
            try node.flushbackCheck();
        }
        return true;
    }

    // TODO: rework so printActivation accepts a writer as a parameter and writes to it.
    /// Returns a description of the Network's output nodes and their activations. The caller owns it.
    pub fn printActivation(self: *const Network, allocator: std.mem.Allocator) ![]const u8 {
        var buffer: std.ArrayList(u8) = .empty;
        try buffer.print(allocator, "Network {s} with id {d} outputs: (", .{ self.name, self.id });
        for (self.outputs, 0..) |node, i| {
            try buffer.print(allocator, "[Output #{d}: {f}] ", .{ i, node });
        }
        try buffer.append(allocator, ')');
        return buffer.toOwnedSlice(allocator);
    }

    // TODO: rework so printInput accepts a writer as a parameter and writes to it.
    /// Returns a description of the Network's input nodes and their activations. The caller owns it.
    pub fn printInput(self: *const Network, allocator: std.mem.Allocator) ![]const u8 {
        var buffer: std.ArrayList(u8) = .empty;
        try buffer.print(allocator, "Network {s} with id {d} inputs: (", .{ self.name, self.id });
        for (self.inputs, 0..) |node, i| {
            try buffer.print(allocator, "[Input #{d}: {f}] ", .{ i, node });
        }
        try buffer.append(allocator, ')');
        return buffer.toOwnedSlice(allocator);
    }

    /// If at least one output is not active, then return true; else return false.
    pub fn outputIsOff(self: *const Network) bool {
        for (self.outputs) |node| {
            if (node.activations_count == 0) return true;
        }
        return false;
    }

    /// Attempts to activate the Network given number of steps before returning error.
    /// Normally the maxSteps should be equal to the maximal activation depth of the
    /// Network as returned by `maxActivationDepth` or `maxActivationDepthCapped`.
    pub fn activateSteps(self: *const Network, allocator: std.mem.Allocator, max_steps: i64) !bool {
        if (max_steps == 0) return error.ErrZeroActivationStepsRequested;

        // for adding active sum
        var add_amount: f64 = 0;
        // ensure activate at least once
        var one_time = false;
        // used if output is truncated from network
        var abort_count: i64 = 0;

        // loop until all the outputs are activated
        while (self.outputIsOff() or !one_time) {
            if (abort_count >= max_steps) return error.ErrNetExceededMaxActivationAttempts;

            for (self.all_nodes) |np| {
                if (np.isNeuron()) {
                    // reset activation value
                    np.activation_sum = 0;

                    // For each node's incoming connection, add the activity from the connection to the activesum
                    for (np.incoming.items) |link| {
                        // handle potential time delayed cxns
                        if (!link.is_time_delayed) {
                            add_amount = link.cxn_weight * link.in_node.?.getActiveOut();
                            if (link.in_node.?.is_active or link.in_node.?.isSensor()) {
                                np.is_active = true;
                            }
                        } else {
                            add_amount = link.cxn_weight * link.in_node.?.getActiveOutTd();
                        }
                        np.activation_sum += add_amount;
                    } // End {for} over incoming links
                } // End if != SENSOR
            } // End {for} over all nodes

            // activate all the neuron nodes off their incoming activation
            // only activate if some active input recvd
            for (self.all_nodes) |np| {
                if (np.isNeuron()) {
                    // Only activate if some active input came in
                    if (np.is_active) try activateNode(np);
                }
            }

            // activate all MIMO control genes to propagate activation through genome modules
            for (self.control_nodes) |cn| {
                cn.is_active = false;
                // activate control MIMO node as control module
                try activateModule(allocator, cn);
                cn.is_active = true;
            }

            one_time = true;
            abort_count += 1;
        }

        return true;
    }

    /// Activate the network such that all outputs are active.
    pub fn activate(self: *const Network, allocator: std.mem.Allocator) !bool {
        return self.activateSteps(allocator, 20);
    }

    /// Propagates activation wave through all Network nodes provided number of steps in forward direction.
    /// Returns true if activation wave passed from all inputs to the outputs.
    pub fn forwardSteps(self: *const Network, allocator: std.mem.Allocator, steps: i64) !bool {
        if (steps == 0) return error.ErrZeroActivationStepsRequested;
        var i: usize = 0;
        while (i < steps) : (i += 1) {
            _ = try self.activateSteps(allocator, steps);
        }
        return true;
    }

    /// Propagates activation wave through all network nodes provided number of steps by recursion from output nodes
    /// Returns true if activation wave passed from all inputs to the outputs. This method is preferred method
    /// of network activation when number of forward steps can not be easy calculated and no network modules are set.
    pub fn recursiveSteps(self: *const Network, allocator: std.mem.Allocator) !bool {
        const net_depth = try self.maxActivationDepthCapped(0);
        return self.forwardSteps(allocator, net_depth);
    }

    /// Not yet implemented.
    pub fn relax(_: *const Network) !bool {
        neat_log.debug("relax not implemented\n", .{});
        return error.ErrNotImplemented;
    }

    /// Loads the sensor values into the Network's input nodes. If `sensors` has a value for every input node, the bias
    /// nodes are loaded from it too; otherwise it holds the input values only, and the bias nodes are set to 1.
    pub fn loadSensors(self: *const Network, sensors: []const f64) void {
        var counter: usize = 0;
        if (sensors.len == self.inputs.len) {
            // BIAS value provided as input
            for (self.inputs) |node| {
                if (node.isSensor()) {
                    _ = node.sensorLoad(sensors[counter]);
                    counter += 1;
                }
            }
        } else {
            // use default BIAS value
            for (self.inputs) |node| {
                if (node.neuron_type == .input) {
                    _ = node.sensorLoad(sensors[counter]);
                    counter += 1;
                } else {
                    // default BIAS value
                    _ = node.sensorLoad(1.0);
                }
            }
        }
    }

    /// Returns the activation values of the Network's output nodes. The caller owns the result.
    pub fn readOutputs(self: *const Network, allocator: std.mem.Allocator) ![]f64 {
        const outs = try allocator.alloc(f64, self.outputs.len);
        for (self.outputs, 0..) |o, i| {
            outs[i] = o.activation;
        }
        return outs;
    }

    /// Returns the number of nodes in the Network.
    pub fn nodeCount(self: *const Network) usize {
        if (self.control_nodes.len == 0) {
            return self.all_nodes.len;
        } else {
            return self.all_nodes.len + self.control_nodes.len;
        }
    }

    /// Returns the number of links in the Network.
    pub fn linkCount(self: *Network) usize {
        self.num_links = 0;
        for (self.all_nodes) |node| {
            self.num_links += node.incoming.items.len;
        }
        if (self.control_nodes.len != 0) {
            for (self.control_nodes) |node| {
                self.num_links += node.incoming.items.len;
                self.num_links += node.outgoing.items.len;
            }
        }
        return self.num_links;
    }

    /// Returns complexity of this Network, which is sum of nodes count and links count.
    pub fn complexity(self: *Network) usize {
        return self.nodeCount() + self.linkCount();
    }

    /// This checks a POTENTIAL link between a potential in_node
    /// and potential out_node to see if it must be recurrent.
    /// Use count and thresh to jump out in the case of an infinite loop.
    pub fn isRecurrent(self: *const Network, in_node: *const NNode, out_node: *const NNode, count: *i64, thresh: i64) bool {
        // count node as visited
        count.* += 1;
        if (count.* > thresh) {
            // short out whole thing - loop detected
            return false;
        }
        if (std.meta.eql(in_node, out_node)) {
            return true;
        } else {
            // Check back on all links ...
            for (in_node.incoming.items) |link| {
                // skip links that are marked recurrent
                // only want to check back through the forward flow of signals
                if (!link.is_recurrent) {
                    if (self.isRecurrent(link.in_node.?, out_node, count, thresh)) {
                        return true;
                    }
                }
            }
        }
        return false;
    }

    /// Used to find the maximum number of neuron layers to be activated between an output and an input layers.
    pub fn maxActivationDepth(self: *Network, allocator: std.mem.Allocator, rand: std.Random) !i64 {
        if (self.control_nodes.len == 0) {
            return self.maxActivationDepthCapped(0);
        } else {
            return self.maxActivationDepthModular(allocator, rand);
        }
    }

    /// Used to find the maximum number of neuron layers to be activated between an output and an input layers.
    /// It is possible to limit the maximal depth value by setting the `max_depth_cap` value greater than zero.
    /// If Network depth exceeds provided `max_depth_cap` value, returns error indicating that calculation stopped.
    /// If `max_depth_cap` is less or equal to zero no maximal depth limitation will be set. Unsupported for modular Networks.
    pub fn maxActivationDepthCapped(self: *const Network, max_depth_cap: i64) !i64 {
        if (self.control_nodes.len > 0) {
            neat_log.debug("unsupported for modular networks", .{});
            return error.ErrModularNetworkUnsupported;
        }

        if (self.all_nodes.len == self.inputs.len + self.outputs.len and self.control_nodes.len == 0) {
            return 1;
        }

        var max: i64 = 0; // the max depth
        for (self.outputs) |node| {
            const curr_depth = node.depth(0, max_depth_cap) catch return max_depth_cap;
            if (curr_depth > max) max = curr_depth;
        }

        return max;
    }

    /// Returns all Network nodes including MIMO control nodes (base nodes + control nodes).
    pub fn getAllNodes(self: *const Network) []*NNode {
        return self.all_nodes_MIMO.items;
    }

    /// Returns all control nodes of this Network.
    pub fn getControlNodes(self: *const Network) []*NNode {
        return self.control_nodes;
    }

    /// Returns all nodes in this Network (excluding MIMO control nodes).
    pub fn getBaseNodes(self: *const Network) []*NNode {
        return self.all_nodes;
    }

    /// Calculates maximal activation depth and optionally prints the examined activation paths
    /// to the provided writer. It is intended only for modular Networks.
    pub fn maxActivationDepthModular(self: *Network, allocator: std.mem.Allocator, rand: std.Random) !i64 {
        return self.maxActivationDepthModularWithWriter(allocator, rand, null);
    }

    /// Same as `maxActivationDepthModular`, but when `writer` is not null every examined path is printed into it.
    pub fn maxActivationDepthModularWithWriter(self: *Network, allocator: std.mem.Allocator, rand: std.Random, writer: ?*std.Io.Writer) !i64 {
        const graph = try self.getGraph(allocator);
        var all_paths = graph.johnsonAllPaths(allocator, rand) catch try graph.floydWarshall(allocator);
        defer all_paths.deinit(allocator);
        var max: usize = 0;
        for (self.inputs) |in| {
            for (self.outputs) |out| {
                var paths = try all_paths.allBetween(allocator, in.id, out.id);
                defer paths.deinit(allocator);
                if (paths.paths) |p| {
                    if (writer) |w| try printPath(w, paths.paths);
                    // iterate over returned paths and find the one with maximal length
                    for (p.items) |pi| {
                        const l = pi.items.len - 1; // to exclude input node
                        if (l > max) max = l;
                    }
                }
            }
            if (writer) |w| try w.writeAll("---------------\n");
        }
        return @intCast(max);
    }
};

/// NetworkSolver implements Solver for a given Network.
pub const NetworkSolver = struct {
    /// The Network backing this NetworkSolver.
    network: *Network,
    /// Whether this NetworkSolver owns (and frees on `deinit`) the backing Network.
    owns_network: bool = false,

    /// Initializes a new NetworkSolver. The caller keeps ownership of the Network.
    pub fn init(allocator: std.mem.Allocator, network: *Network) !*NetworkSolver {
        const self = try allocator.create(NetworkSolver);
        self.* = .{ .network = network };
        return self;
    }

    /// Initializes a new NetworkSolver that takes ownership of the Network and frees it on `deinit`.
    pub fn initOwned(allocator: std.mem.Allocator, network: *Network) !*NetworkSolver {
        const self = try init(allocator, network);
        self.owns_network = true;
        return self;
    }

    /// Frees the NetworkSolver, and its Network when it owns it.
    pub fn deinit(self: *const NetworkSolver, allocator: std.mem.Allocator) void {
        if (self.owns_network) self.network.deinit(allocator);
        allocator.destroy(self);
    }

    /// Implements `forwardSteps` for Solver; calls into `Network.forwardSteps`.
    pub fn forwardSteps(self: *const NetworkSolver, allocator: std.mem.Allocator, steps: usize) !bool {
        return self.network.forwardSteps(allocator, @as(i64, @intCast(steps)));
    }

    /// Implements `recursiveSteps` for Solver; calls into `Network.recursiveSteps`.
    pub fn recursiveSteps(self: *const NetworkSolver, allocator: std.mem.Allocator) !bool {
        return self.network.recursiveSteps(allocator);
    }

    /// Implements `relax` for Solver; calls into `Network.relax`, which is
    /// not yet implemented and will always return an error.
    pub fn relax(self: *const NetworkSolver, _: std.mem.Allocator, _: usize, _: f64) !bool {
        return self.network.relax();
    }

    /// Implements `flush` for Solver; calls into `Network.flush`.
    pub fn flush(self: *const NetworkSolver) !bool {
        return self.network.flush();
    }

    /// Implements `loadSensors` for Solver; calls into `Network.loadSensors`.
    pub fn loadSensors(self: *const NetworkSolver, sensors: []const f64) !void {
        return self.network.loadSensors(sensors);
    }

    /// Implements `readOutputs` for Solver; calls into `Network.readOutputs`.
    pub fn readOutputs(self: *const NetworkSolver, allocator: std.mem.Allocator) ![]f64 {
        return self.network.readOutputs(allocator);
    }

    /// Implements `nodeCount` for Solver; calls into `Network.nodeCount`.
    pub fn nodeCount(self: *const NetworkSolver) usize {
        return self.network.nodeCount();
    }

    /// Implements `linkCount` for Solver; calls into `Network.linkCount`.
    pub fn linkCount(self: *const NetworkSolver) usize {
        return self.network.linkCount();
    }
};

// test utils
fn buildPlainNetwork(allocator: std.mem.Allocator) !*Network {
    var all_nodes = try allocator.alloc(*NNode, 5);
    all_nodes[0] = try NNode.init(allocator, 1, .input);
    all_nodes[1] = try NNode.init(allocator, 2, .input);
    all_nodes[2] = try NNode.init(allocator, 3, .bias);
    all_nodes[3] = try NNode.init(allocator, 7, .output);
    all_nodes[4] = try NNode.init(allocator, 8, .output);

    // OUTPUT 7
    _ = try all_nodes[3].connectFrom(allocator, all_nodes[1], 7);
    _ = try all_nodes[3].connectFrom(allocator, all_nodes[2], 4.5);
    // OUTPUT 8
    _ = try all_nodes[4].connectFrom(allocator, all_nodes[3], 13);

    const in = try allocator.alloc(*NNode, 3);
    @memcpy(in, all_nodes[0..3]);
    const out = try allocator.alloc(*NNode, 2);
    @memcpy(out, all_nodes[3..5]);

    return Network.init(allocator, in, out, all_nodes, 0);
}

fn buildDisconnectedNetwork(allocator: std.mem.Allocator) !*Network {
    var all_nodes = try allocator.alloc(*NNode, 8);
    all_nodes[0] = try NNode.init(allocator, 1, .input);
    all_nodes[1] = try NNode.init(allocator, 2, .input);
    all_nodes[2] = try NNode.init(allocator, 3, .bias);
    all_nodes[3] = try NNode.init(allocator, 4, .hidden);
    all_nodes[4] = try NNode.init(allocator, 5, .hidden);
    all_nodes[5] = try NNode.init(allocator, 6, .hidden);
    all_nodes[6] = try NNode.init(allocator, 7, .output);
    all_nodes[7] = try NNode.init(allocator, 8, .output);

    const in = try allocator.alloc(*NNode, 3);
    @memcpy(in, all_nodes[0..3]);
    const out = try allocator.alloc(*NNode, 2);
    @memcpy(out, all_nodes[6..8]);

    return Network.init(allocator, in, out, all_nodes, 0);
}

/// Builds the Network used in tests: 2 inputs, a bias node, 3 hidden nodes and 2 outputs. The caller owns it.
pub fn buildNetwork(allocator: std.mem.Allocator) !*Network {
    var all_nodes = try allocator.alloc(*NNode, 8);
    all_nodes[0] = try NNode.init(allocator, 1, .input);
    all_nodes[1] = try NNode.init(allocator, 2, .input);
    all_nodes[2] = try NNode.init(allocator, 3, .bias);
    all_nodes[3] = try NNode.init(allocator, 4, .hidden);
    all_nodes[4] = try NNode.init(allocator, 5, .hidden);
    all_nodes[5] = try NNode.init(allocator, 6, .hidden);
    all_nodes[6] = try NNode.init(allocator, 7, .output);
    all_nodes[7] = try NNode.init(allocator, 8, .output);

    // HIDDEN 4
    _ = try all_nodes[3].connectFrom(allocator, all_nodes[0], 15);
    _ = try all_nodes[3].connectFrom(allocator, all_nodes[1], 10);
    // HIDDEN 5
    _ = try all_nodes[4].connectFrom(allocator, all_nodes[1], 5);
    _ = try all_nodes[4].connectFrom(allocator, all_nodes[2], 1);
    // HIDDEN 6
    _ = try all_nodes[5].connectFrom(allocator, all_nodes[4], 17);
    // OUTPUT 7
    _ = try all_nodes[6].connectFrom(allocator, all_nodes[3], 7);
    _ = try all_nodes[6].connectFrom(allocator, all_nodes[5], 4.5);
    // OUTPUT 8
    _ = try all_nodes[7].connectFrom(allocator, all_nodes[5], 13);

    const in = try allocator.alloc(*NNode, 3);
    @memcpy(in, all_nodes[0..3]);
    const out = try allocator.alloc(*NNode, 2);
    @memcpy(out, all_nodes[6..8]);

    return Network.init(allocator, in, out, all_nodes, 0);
}

/// Builds the modular Network used in tests: 2 inputs, a bias node, 3 hidden nodes and 2 outputs, with a control node
/// multiplying the outputs of two hidden nodes into the third. The caller owns it.
pub fn buildModularNetwork(allocator: std.mem.Allocator) !*Network {
    var all_nodes = try allocator.alloc(*NNode, 8);
    all_nodes[0] = try NNode.init(allocator, 1, .input); // INPUT 1
    all_nodes[1] = try NNode.init(allocator, 2, .input); // INPUT 2
    all_nodes[2] = try NNode.init(allocator, 3, .bias); // BIAS
    all_nodes[3] = try NNode.init(allocator, 4, .hidden); // HIDDEN 4
    all_nodes[4] = try NNode.init(allocator, 5, .hidden); // HIDDEN 5
    all_nodes[5] = try NNode.init(allocator, 7, .hidden); // HIDDEN 7
    all_nodes[6] = try NNode.init(allocator, 8, .output);
    all_nodes[7] = try NNode.init(allocator, 9, .output);

    var control_nodes = try allocator.alloc(*NNode, 1);
    control_nodes[0] = try NNode.init(allocator, 6, .hidden);
    // HIDDEN 6 - control node
    control_nodes[0].activation_type = .multiply_module;
    _ = try control_nodes[0].addIncoming(allocator, all_nodes[3], 1); // <- HIDDEN 4
    _ = try control_nodes[0].addIncoming(allocator, all_nodes[4], 1); // <- HIDDEN 5
    _ = try control_nodes[0].addOutgoing(allocator, all_nodes[5], 1); // <- HIDDEN 5

    // HIDDEN 4
    all_nodes[3].activation_type = .linear;
    _ = try all_nodes[3].connectFrom(allocator, all_nodes[0], 15); // <- INPUT 1
    _ = try all_nodes[3].connectFrom(allocator, all_nodes[2], 10); // <- BIAS
    // HIDDEN 5
    all_nodes[4].activation_type = .linear;
    _ = try all_nodes[4].connectFrom(allocator, all_nodes[1], 5); // <- INPUT 2
    _ = try all_nodes[4].connectFrom(allocator, all_nodes[2], 1); // <- BIAS

    // HIDDEN 7
    all_nodes[5].activation_type = .null;

    // OUTPUT 8
    all_nodes[6].activation_type = .linear;
    _ = try all_nodes[6].connectFrom(allocator, all_nodes[5], 4.5); // <- HIDDEN 7
    // OUTPUT 9
    all_nodes[7].activation_type = .linear;
    _ = try all_nodes[7].connectFrom(allocator, all_nodes[5], 13); // <- HIDDEN 7

    const in = try allocator.alloc(*NNode, 3);
    @memcpy(in, all_nodes[0..3]);
    const out = try allocator.alloc(*NNode, 2);
    @memcpy(out, all_nodes[6..8]);
    return Network.initModular(allocator, in, out, all_nodes, control_nodes, 0);
}

test "Modular Network activate" {
    const allocator = std.testing.allocator;
    var net = try buildModularNetwork(allocator);
    defer net.deinit(allocator);
    var data = [_]f64{ 1, 2, 1 };
    net.loadSensors(&data);
    var i: usize = 0;
    while (i < 5) : (i += 1) {
        const res = try net.activate(allocator);
        try std.testing.expect(res);
    }

    try std.testing.expectEqual(1237.5, net.outputs[0].activation);
    try std.testing.expectEqual(3575, net.outputs[1].activation);
}

test "Network graph built on first use" {
    const allocator = std.testing.allocator;
    var net = try buildModularNetwork(allocator);
    defer net.deinit(allocator);
    try std.testing.expect(!net.graph_built);
    try std.testing.expectEqual(0, net.graph.vertices.count());

    const graph = try net.getGraph(allocator);
    try std.testing.expect(net.graph_built);
    try std.testing.expectEqual(&net.graph, graph);
    // every node is an end of some link: the base nodes' outgoing links and the control node's links
    try std.testing.expectEqual(net.nodeCount(), graph.vertices.count());
    // a second call returns the same graph
    try std.testing.expectEqual(graph, try net.getGraph(allocator));
    try std.testing.expectEqual(net.nodeCount(), graph.vertices.count());
}

test "Network max activation depth (simple)" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(std.testing.random_seed);
    const rand = prng.random();
    var net = try buildNetwork(allocator);
    defer net.deinit(allocator);
    const depth = try net.maxActivationDepth(allocator, rand);
    try std.testing.expectEqual(3, depth);
}

test "Modular Network max activation depth" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(std.testing.random_seed);
    const rand = prng.random();
    var net = try buildModularNetwork(allocator);
    defer net.deinit(allocator);
    const depth = try net.maxActivationDepth(allocator, rand);
    try std.testing.expectEqual(4, depth);
}

test "Network max activation depth (no hidden or control)" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(std.testing.random_seed);
    const rand = prng.random();
    var net = try buildPlainNetwork(allocator);
    defer net.deinit(allocator);
    const depth = try net.maxActivationDepth(allocator, rand);
    try std.testing.expectEqual(1, depth);
}

test "Network max activation depth capped (simple)" {
    const allocator = std.testing.allocator;
    var net = try buildNetwork(allocator);
    defer net.deinit(allocator);
    const depth = try net.maxActivationDepthCapped(0);
    try std.testing.expectEqual(3, depth);
}

test "Network max activation depth (simple - exceed cap)" {
    const allocator = std.testing.allocator;
    var net = try buildNetwork(allocator);
    defer net.deinit(allocator);
    const depth = try net.maxActivationDepthCapped(2);
    try std.testing.expectEqual(2, depth);
}

test "Modular Network max activation depth capped" {
    const allocator = std.testing.allocator;
    var net = try buildModularNetwork(allocator);
    defer net.deinit(allocator);
    try std.testing.expectError(error.ErrModularNetworkUnsupported, net.maxActivationDepthCapped(0));
}

test "Network output is off" {
    const allocator = std.testing.allocator;
    var net = try buildNetwork(allocator);
    defer net.deinit(allocator);
    try std.testing.expect(net.outputIsOff());
}

test "Network activate" {
    const allocator = std.testing.allocator;
    var net = try buildNetwork(allocator);
    defer net.deinit(allocator);

    const res = try net.activate(allocator);
    try std.testing.expect(res);

    // check activation
    for (net.all_nodes) |node| {
        if (node.isNeuron()) {
            try std.testing.expect(node.activations_count != 0);
            try std.testing.expect(node.activation != 0);

            // Check activation and time delayed activation
            try std.testing.expect(node.getActiveOut() != 0);
        }
    }
}

test "Network forward steps" {
    const allocator = std.testing.allocator;
    var net = try buildNetwork(allocator);
    defer net.deinit(allocator);

    const res = try net.forwardSteps(allocator, 3);
    try std.testing.expect(res);

    var expected_outs = [_]f64{ 1, 1 };
    const net_outs = try net.readOutputs(allocator);
    defer allocator.free(net_outs);
    try std.testing.expectEqual(expected_outs.len, net_outs.len);
    try std.testing.expectEqualSlices(f64, &expected_outs, net_outs);

    // test zero steps
    try std.testing.expectError(error.ErrZeroActivationStepsRequested, net.forwardSteps(allocator, 0));
}

test "Network recursive steps" {
    const allocator = std.testing.allocator;
    var net = try buildNetwork(allocator);
    defer net.deinit(allocator);

    var data = [_]f64{ 0.5, 0, 1.5 };
    net.loadSensors(&data);

    const relaxed = try net.recursiveSteps(allocator);
    try std.testing.expect(relaxed);
}

test "Network forward steps (disconnected)" {
    const allocator = std.testing.allocator;
    var net = try buildDisconnectedNetwork(allocator);
    defer net.deinit(allocator);
    try std.testing.expectError(error.ErrNetExceededMaxActivationAttempts, net.forwardSteps(allocator, 3));
}

test "Network load sensors" {
    const allocator = std.testing.allocator;
    var net = try buildNetwork(allocator);
    defer net.deinit(allocator);

    var sensors = [_]f64{ 1, 3.4, 5.6 };
    net.loadSensors(&sensors);
    var counter: usize = 0;
    for (net.getAllNodes()) |node| {
        if (node.isSensor()) {
            try std.testing.expectEqual(node.activation, sensors[counter]);
            try std.testing.expectEqual(1, node.activations_count);
            counter += 1;
        }
    }
}

test "Network flush" {
    const allocator = std.testing.allocator;
    var net = try buildNetwork(allocator);
    defer net.deinit(allocator);

    // activate and check state
    var res = try net.activate(allocator);
    try std.testing.expect(res);

    // flush and check
    res = try net.flush();
    try std.testing.expect(res);

    for (net.getAllNodes()) |node| {
        try std.testing.expectEqual(0, node.activations_count);
        try std.testing.expectEqual(0, node.activation);

        // Check activation and time delayed activation
        try std.testing.expectEqual(0, node.getActiveOut());
        try std.testing.expectEqual(0, node.getActiveOutTd());
    }
}

test "Network node count" {
    const allocator = std.testing.allocator;
    var net = try buildNetwork(allocator);
    defer net.deinit(allocator);

    try std.testing.expectEqual(8, net.nodeCount());
}

test "Network link count" {
    const allocator = std.testing.allocator;
    var net = try buildNetwork(allocator);
    defer net.deinit(allocator);

    try std.testing.expectEqual(8, net.linkCount());
}

test "Network fast network solver" {
    const allocator = std.testing.allocator;
    var net = try buildNetwork(allocator);
    defer net.deinit(allocator);

    var solver = try net.fastNetworkSolver(allocator);
    defer solver.deinit(allocator);

    // check solver structure
    try std.testing.expectEqual(net.nodeCount(), solver.nodeCount());
    try std.testing.expectEqual(net.linkCount(), solver.linkCount());
}

test "Network fast network solver copies the Network's id and name" {
    const allocator = std.testing.allocator;
    var net = try buildNetwork(allocator);
    defer net.deinit(allocator);
    net.id = 123456;
    net.name = "test network";

    var solver = try net.fastNetworkSolver(allocator);
    defer solver.deinit(allocator);
    const fmm: *FastModularNetworkSolver = @ptrCast(@alignCast(solver.ptr));
    try std.testing.expectEqual(net.id, fmm.id);
    try std.testing.expectEqualStrings(net.name, fmm.name);
    // the solver owns its copy of the name
    try std.testing.expect(net.name.ptr != fmm.name.ptr);
}

test "Network activate steps with zero activation steps" {
    const allocator = std.testing.allocator;
    var net = try buildNetwork(allocator);
    defer net.deinit(allocator);
    try std.testing.expectError(error.ErrZeroActivationStepsRequested, net.activateSteps(allocator, 0));
}

test "Network activate steps exceed max activation attempts" {
    const allocator = std.testing.allocator;
    var net = try buildDisconnectedNetwork(allocator);
    defer net.deinit(allocator);
    try std.testing.expectError(error.ErrNetExceededMaxActivationAttempts, net.activateSteps(allocator, 3));
}

test "Modular Network control nodes" {
    const allocator = std.testing.allocator;
    var net = try buildModularNetwork(allocator);
    defer net.deinit(allocator);
    const c_nodes = net.getControlNodes();
    try std.testing.expectEqual(c_nodes.len, net.control_nodes.len);
}

test "Modular Network base nodes" {
    const allocator = std.testing.allocator;
    var net = try buildModularNetwork(allocator);
    defer net.deinit(allocator);
    const base_nodes = net.getBaseNodes();
    try std.testing.expectEqual(base_nodes.len, net.all_nodes.len);
}

// Regression test for audit bug #3: a network built without control nodes must have an
// empty (not undefined) `control_nodes` slice, take the non-modular depth path and free cleanly.
// Also guards bug #4: repeated depth queries must not be affected by stale `visited` flags.
test "Network without control nodes (regression #3, #4)" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(std.testing.random_seed);
    const rand = prng.random();
    var net = try buildNetwork(allocator);
    defer net.deinit(allocator);

    try std.testing.expectEqual(0, net.control_nodes.len);
    try std.testing.expectEqual(3, try net.maxActivationDepthCapped(0));
    try std.testing.expectEqual(3, try net.maxActivationDepthCapped(0));
    try std.testing.expectEqual(3, try net.maxActivationDepth(allocator, rand));
    for (net.all_nodes) |n| try std.testing.expect(!n.visited);
}

test "Network is recurrent" {
    const allocator = std.testing.allocator;
    var net = try buildNetwork(allocator);
    defer net.deinit(allocator);

    const nodes = net.all_nodes;
    var visited: i64 = 0; // the count of times the node was visited
    try std.testing.expect(!net.isRecurrent(nodes[0], nodes[7], &visited, 32));
    try std.testing.expectEqual(1, visited);

    // Introduce recurrence
    visited = 0;
    _ = try nodes[4].addIncoming(allocator, nodes[7], 3.0);
    try std.testing.expect(net.isRecurrent(nodes[5], nodes[7], &visited, 32));
    try std.testing.expectEqual(5, visited);
}
