const std = @import("std");
const neat_log = @import("../log.zig");

const NodeActivationType = @import("../math/activations.zig").NodeActivationType;
const utils = @import("../utils/utils.zig");

const buildNetwork = @import("network.zig").buildNetwork;
const buildModularNetwork = @import("network.zig").buildModularNetwork;

/// A connection between two neurons of a `FastModularNetworkSolver`, by their indices in its neuron signals.
pub const FastNetworkLink = struct {
    /// The index of source neuron.
    source_idx: usize,
    /// The index of target neuron.
    target_idx: usize,
    /// The link's weight.
    weight: f64 = 0,
    /// The signal relayed by this link.
    signal: f64 = 0,

    /// Allocates a new FastNetworkLink from the neuron at index `source` to the one at `target`, with the given weight.
    /// The caller owns it.
    pub fn init(allocator: std.mem.Allocator, source: usize, target: usize, weight: f64) !*FastNetworkLink {
        const self = try allocator.create(FastNetworkLink);
        self.* = .{
            .source_idx = source,
            .target_idx = target,
            .weight = weight,
        };
        return self;
    }

    /// Frees the FastNetworkLink.
    pub fn deinit(self: *const FastNetworkLink, allocator: std.mem.Allocator) void {
        allocator.destroy(self);
    }

    /// The link as stored in a JSON model file.
    const Json = struct {
        source_index: usize,
        target_index: usize,
        weight: f64,
        signal: f64,

        fn link(self: Json) FastNetworkLink {
            return .{ .source_idx = self.source_index, .target_idx = self.target_index, .weight = self.weight, .signal = self.signal };
        }
    };

    /// Parses a link from its JSON representation (the `std.json` hook). A link owns no memory, so nothing is
    /// allocated.
    pub fn jsonParse(allocator: std.mem.Allocator, source: anytype, options: std.json.ParseOptions) !FastNetworkLink {
        const parsed = try std.json.innerParse(Json, allocator, source, options);
        return parsed.link();
    }

    /// Parses a link from a parsed JSON value (the `std.json` hook).
    pub fn jsonParseFromValue(allocator: std.mem.Allocator, source: std.json.Value, options: std.json.ParseOptions) !FastNetworkLink {
        const parsed = try std.json.innerParseFromValue(Json, allocator, source, options);
        return parsed.link();
    }

    /// Writes this link as a JSON object (the `std.json` hook).
    pub fn jsonStringify(self: FastNetworkLink, jws: anytype) !void {
        try jws.beginObject();
        try jws.objectField("source_index");
        try jws.write(self.source_idx);
        try jws.objectField("target_index");
        try jws.write(self.target_idx);
        try jws.objectField("weight");
        try jws.write(self.weight);
        try jws.objectField("signal");
        try jws.write(self.signal);
        try jws.endObject();
    }
};

/// A module relay (control node) of a `FastModularNetworkSolver`: it applies its module activation function to the
/// signals of its input neurons and writes the results to its output neurons.
pub const FastControlNode = struct {
    /// The activation function for control node.
    activation_type: NodeActivationType,
    /// The indices of input nodes.
    input_idxs: []usize,
    /// The indices of output nodes.
    output_idxs: []usize,

    /// The JSON format of a module (control node), as stored in a solver's JSON model file.
    pub const json = struct {
        /// A module (control node) as stored in a JSON model file.
        pub const Serialized = struct {
            /// The activation function of the control node.
            activation_type: NodeActivationType,
            /// The indices of the input nodes.
            input_indexes: []const usize,
            /// The indices of the output nodes.
            output_indexes: []const usize,
        };

        /// Initializes a new FastControlNode from its Serialized representation (JSON).
        pub fn deserialize(allocator: std.mem.Allocator, serialized: Serialized) !*FastControlNode {
            const input_indexes = try allocator.dupe(usize, serialized.input_indexes);
            errdefer allocator.free(input_indexes);
            const output_indexes = try allocator.dupe(usize, serialized.output_indexes);
            errdefer allocator.free(output_indexes);
            return FastControlNode.init(allocator, input_indexes, output_indexes, serialized.activation_type);
        }
    };

    /// Allocates a new FastControlNode with the given activation function, taking ownership of the `inputs` and
    /// `outputs` index slices. The caller owns it.
    pub fn init(allocator: std.mem.Allocator, inputs: []usize, outputs: []usize, activation: NodeActivationType) !*FastControlNode {
        const self = try allocator.create(FastControlNode);
        self.* = .{
            .input_idxs = inputs,
            .output_idxs = outputs,
            .activation_type = activation,
        };
        return self;
    }

    /// Frees the input and output index slices and the FastControlNode itself.
    pub fn deinit(self: *const FastControlNode, allocator: std.mem.Allocator) void {
        allocator.free(self.input_idxs);
        allocator.free(self.output_idxs);
        allocator.destroy(self);
    }

    /// Writes this control node as a JSON object (the `std.json` hook).
    pub fn jsonStringify(self: FastControlNode, jws: anytype) !void {
        try jws.beginObject();
        try jws.objectField("activation_type");
        try jws.write(self.activation_type);
        try jws.objectField("input_indexes");
        try jws.write(self.input_idxs);
        try jws.objectField("output_indexes");
        try jws.write(self.output_idxs);
        try jws.endObject();
    }
};

/// The network solver for simulating large neural networks: neurons are stored by index (bias, then inputs, outputs and
/// hidden neurons), with their connections in an adjacency matrix, and module relays (control nodes) applied in each
/// step.
pub const FastModularNetworkSolver = struct {
    /// The network's id.
    id: i64 = 0,
    /// The network's name; owned by the solver (freed by `deinit`).
    name: []const u8 = "",
    /// The current activation values per each neuron.
    neuron_signals: []f64,
    /// This parallels `neuron_signals` and is used to test network relaxation.
    neuron_signals_processing: []f64,

    /// The activation function of each neuron, in the same order as `neuron_signals`. The entries of neurons that are
    /// the inputs or outputs of modules are undefined.
    activation_functions: []NodeActivationType,
    /// The bias values associated with neurons.
    bias_list: ?[]f64,
    /// The control nodes relaying between network modules.
    modules: ?[]*FastControlNode,
    /// The network's connections, owned by the solver.
    cxns: []*FastNetworkLink,

    /// Count of the network's input neurons.
    input_neuron_count: usize,
    /// The total count of sensors in the network (input + bias); also marks index of the first output neuron in neuron signals.
    sensor_neuron_count: usize,
    /// Count of the network's output neurons.
    output_neuron_count: usize,
    /// Count of the network's bias neurons (usually 1); also marks index of the first input neuron in neuron signals.
    bias_neuron_count: usize,
    /// The total count of neurons in the network.
    total_neuron_count: usize,

    /// For recursive activation, tracks whether node has been activated.
    activated: []bool,
    /// For recursive activation, tracks whether node is currently being calculated (recurrent cxns processing).
    in_activation: []bool,
    /// For recursive activation, tracks previous activation values of recurrent cxns (recurrent cxns processing)
    last_activation: []f64,

    /// Holds IDs of incoming nodes for each network node. The forward (outgoing) list is not kept, as it is
    /// never used.
    reverse_adjacency_list: []std.ArrayList(usize),
    /// Holds cxn weights between all connected nodes, indexed by [source][target].
    adjacency_matrix: [][]f64,

    /// The JSON model format of a solver.
    pub const json = struct {
        /// A solver as stored in a JSON model file (activation functions use zig-NEAT's names, e.g.
        /// `"sigmoid_steepened"`).
        // The layout and field names are goNEAT's; unlike goNEAT, the activation functions use zig-NEAT's names.
        pub const Serialized = struct {
            /// The network's id.
            id: i64,
            /// The network's name.
            name: []const u8,
            /// Count of the network's input neurons.
            input_neuron_count: usize,
            /// The total count of sensors in the network (input + bias).
            sensor_neuron_count: usize,
            /// Count of the network's output neurons.
            output_neuron_count: usize,
            /// Count of the network's bias neurons.
            bias_neuron_count: usize,
            /// The total count of neurons in the network.
            total_neuron_count: usize,
            /// The activation function of each neuron.
            activation_functions: []const NodeActivationType,
            /// The bias value of each neuron.
            bias_list: []const f64,
            /// The network's connections.
            connections: []const FastNetworkLink,
            /// The network's modules (control nodes); `null` or left out when the solver has no modules.
            modules: ?[]const FastControlNode.json.Serialized = null,
        };

        /// Initializes a new solver from its parsed JSON representation, after checking that the model is consistent.
        pub fn deserialize(allocator: std.mem.Allocator, serialized: Serialized) !*FastModularNetworkSolver {
            if (serialized.activation_functions.len != serialized.total_neuron_count or serialized.bias_list.len != serialized.total_neuron_count) {
                return error.InvalidModel;
            }
            if (serialized.sensor_neuron_count != serialized.bias_neuron_count + serialized.input_neuron_count) {
                return error.InvalidModel;
            }
            for (serialized.connections) |c| {
                if (c.source_idx >= serialized.total_neuron_count or c.target_idx >= serialized.total_neuron_count) return error.InvalidModel;
            }

            const activations = try allocator.dupe(NodeActivationType, serialized.activation_functions);
            errdefer allocator.free(activations);
            const bias_list = try allocator.dupe(f64, serialized.bias_list);
            errdefer allocator.free(bias_list);

            const cxns = try allocator.alloc(*FastNetworkLink, serialized.connections.len);
            var cxn_count: usize = 0;
            errdefer {
                for (cxns[0..cxn_count]) |c| c.deinit(allocator);
                allocator.free(cxns);
            }
            for (serialized.connections) |c| {
                const link = try allocator.create(FastNetworkLink);
                link.* = c;
                cxns[cxn_count] = link;
                cxn_count += 1;
            }

            var modules: ?[]*FastControlNode = null;
            var module_count: usize = 0;
            errdefer if (modules) |ms| {
                for (ms[0..module_count]) |m| m.deinit(allocator);
                allocator.free(ms);
            };
            if (serialized.modules) |modules_data| {
                if (modules_data.len > 0) {
                    const ms = try allocator.alloc(*FastControlNode, modules_data.len);
                    modules = ms;
                    for (modules_data) |m| {
                        ms[module_count] = try FastControlNode.json.deserialize(allocator, m);
                        module_count += 1;
                    }
                }
            }

            const name = try allocator.dupe(u8, serialized.name);
            errdefer allocator.free(name);

            const solver = try FastModularNetworkSolver.init(allocator, serialized.bias_neuron_count, serialized.input_neuron_count, serialized.output_neuron_count, serialized.total_neuron_count, activations, cxns, bias_list, modules);
            solver.id = serialized.id;
            solver.name = name;
            return solver;
        }

        /// Writes this solver as a JSON model to the file at `path`, creating any missing directories.
        pub fn writeFile(self: *const FastModularNetworkSolver, io: std.Io, path: []const u8) !void {
            var output_file = try utils.getWritableFile(io, path);
            defer output_file.close(io);
            var buf: [4096]u8 = undefined;
            var writer = output_file.writer(io, &buf);
            try write(self, &writer.interface);
        }

        /// Writes this solver as a JSON model to `writer`, followed by a newline.
        pub fn write(self: *const FastModularNetworkSolver, writer: *std.Io.Writer) !void {
            try std.json.Stringify.value(self, .{}, writer);
            try writer.writeByte('\n');
            try writer.flush();
        }

        /// Reads a solver from the JSON model file at `path`. The caller owns the returned solver.
        pub fn readFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !*FastModularNetworkSolver {
            var file = try utils.getReadableFile(io, path);
            defer file.close(io);
            var buf: [4096]u8 = undefined;
            var reader = file.reader(io, &buf);
            return read(allocator, &reader.interface);
        }

        /// Reads a solver from a JSON model in `reader`. The JSON is streamed
        /// from `reader`, so the whole model is never held in memory. The caller owns the returned solver.
        pub fn read(allocator: std.mem.Allocator, reader: *std.Io.Reader) !*FastModularNetworkSolver {
            var json_reader = std.json.Reader.init(allocator, reader);
            defer json_reader.deinit();
            // The parsed values are copied (`allocator.dupe` in `deserialize`) rather than parsed with
            // `std.json.parseFromTokenSourceLeaky` and moved into the solver: if the JSON is malformed and
            // parsing fails partway, the leaky parser doesn't free what it already allocated, whereas
            // `parseFromTokenSource` keeps everything in an arena that is always freed.
            const parsed = try std.json.parseFromTokenSource(Serialized, allocator, &json_reader, .{});
            defer parsed.deinit();
            return deserialize(allocator, parsed.value);
        }
    };

    /// Allocates a new FastModularNetworkSolver with `total_neuron_count` neurons, the first `bias_neuron_count` being
    /// bias neurons (with a signal of 1), followed by `input_neuron_count` inputs and `output_neuron_count` outputs.
    /// Takes ownership of `activation_fns`, `cxns`, `bias_list` and `modules`. The caller owns the result.
    pub fn init(allocator: std.mem.Allocator, bias_neuron_count: usize, input_neuron_count: usize, output_neuron_count: usize, total_neuron_count: usize, activation_fns: []NodeActivationType, cxns: []*FastNetworkLink, bias_list: ?[]f64, modules: ?[]*FastControlNode) !*FastModularNetworkSolver {
        // Allocate the arrays that store the states at different points in the neural network.
        // The neuron signals are initialised to 0 by default. Only bias nodes need setting to 1.
        var neuron_signals = try allocator.alloc(f64, total_neuron_count);
        var neuron_signals_processing = try allocator.alloc(f64, total_neuron_count);

        // Allocate activation arrays
        var activated = try allocator.alloc(bool, total_neuron_count);
        var in_activation = try allocator.alloc(bool, total_neuron_count);
        var last_activation = try allocator.alloc(f64, total_neuron_count);

        // alloc reverse adjacency list/matrix for fast access to incoming nodes & cxn weights
        var reverse_adjacency_list = try allocator.alloc(std.ArrayList(usize), total_neuron_count);
        var adjacency_matrix = try allocator.alloc([]f64, total_neuron_count);

        // set initial values in single pass
        var i: usize = 0;
        while (i < total_neuron_count) : (i += 1) {
            neuron_signals[i] = if (i < bias_neuron_count) 1 else 0;
            neuron_signals_processing[i] = 0;
            activated[i] = false;
            in_activation[i] = false;
            last_activation[i] = 0;
            reverse_adjacency_list[i] = .empty;
            adjacency_matrix[i] = try allocator.alloc(f64, total_neuron_count);
            @memset(adjacency_matrix[i], 0);
        }

        var self = try allocator.create(FastModularNetworkSolver);
        self.* = .{
            .bias_neuron_count = bias_neuron_count,
            .input_neuron_count = input_neuron_count,
            .sensor_neuron_count = bias_neuron_count + input_neuron_count,
            .output_neuron_count = output_neuron_count,
            .total_neuron_count = total_neuron_count,
            .activation_functions = activation_fns,
            .bias_list = bias_list,
            .modules = modules,
            .cxns = cxns,
            .neuron_signals = neuron_signals,
            .neuron_signals_processing = neuron_signals_processing,
            .activated = activated,
            .in_activation = in_activation,
            .last_activation = last_activation,
            .reverse_adjacency_list = reverse_adjacency_list,
            .adjacency_matrix = adjacency_matrix,
        };

        for (cxns, 0..) |c, idx| {
            const crs = c.source_idx;
            const crt = c.target_idx;

            // holds incoming nodes
            try self.reverse_adjacency_list[crt].append(allocator, crs);
            // holds link weight
            self.adjacency_matrix[crs][crt] = cxns[idx].weight;
        }

        return self;
    }

    /// Frees the solver's name, its state arrays, its activation functions, connections, bias list and modules, and the
    /// solver itself.
    pub fn deinit(self: *const FastModularNetworkSolver, allocator: std.mem.Allocator) void {
        allocator.free(self.name);
        allocator.free(self.neuron_signals);
        allocator.free(self.neuron_signals_processing);
        allocator.free(self.activated);
        allocator.free(self.in_activation);
        allocator.free(self.last_activation);
        // free reverse adjacency list
        for (self.reverse_adjacency_list) |*v| v.deinit(allocator);
        allocator.free(self.reverse_adjacency_list);
        // free adjacency matrix
        for (self.adjacency_matrix) |v| allocator.free(v);
        allocator.free(self.adjacency_matrix);
        // free activation fns
        allocator.free(self.activation_functions);
        // free cxn list
        for (self.cxns) |c| c.deinit(allocator);
        allocator.free(self.cxns);
        // free bias list
        if (self.bias_list) |bias_list| allocator.free(bias_list);

        // free control nodes
        if (self.modules) |modules| {
            for (modules) |m| m.deinit(allocator);
            allocator.free(modules);
        }
        allocator.destroy(self);
    }

    /// Writes this solver as a JSON model object (the `std.json` hook).
    pub fn jsonStringify(self: FastModularNetworkSolver, jws: anytype) !void {
        try jws.beginObject();
        try jws.objectField("id");
        try jws.write(self.id);
        try jws.objectField("name");
        try jws.write(self.name);
        try jws.objectField("input_neuron_count");
        try jws.write(self.input_neuron_count);
        try jws.objectField("sensor_neuron_count");
        try jws.write(self.sensor_neuron_count);
        try jws.objectField("output_neuron_count");
        try jws.write(self.output_neuron_count);
        try jws.objectField("bias_neuron_count");
        try jws.write(self.bias_neuron_count);
        try jws.objectField("total_neuron_count");
        try jws.write(self.total_neuron_count);
        try jws.objectField("activation_functions");
        try jws.write(self.activation_functions);
        try jws.objectField("bias_list");
        if (self.bias_list) |bias_list| {
            try jws.write(bias_list);
        } else {
            // TODO (@cryptodeal): maybe this can just be null?
            // avoid allocating a slice for empty bias list
            try jws.beginArray();
            for (0..self.total_neuron_count) |_| {
                try jws.write(0);
            }
            try jws.endArray();
        }
        try jws.objectField("connections");
        try jws.write(self.cxns);
        // the field is left out when there are no modules;
        // `Serialized.modules` defaults to `null` when reading such a model
        if (self.modules) |modules| if (modules.len > 0) {
            try jws.objectField("modules");
            try jws.write(modules);
        };
        try jws.endObject();
    }

    /// Propagates activation wave through all network nodes provided number of steps in forward direction.
    /// Returns true if activation wave passed from all inputs to the outputs.
    pub fn forwardSteps(self: *const FastModularNetworkSolver, allocator: std.mem.Allocator, steps: usize) !bool {
        var res = false;
        var i: usize = 0;
        while (i < steps) : (i += 1) {
            res = try self.forwardStep(allocator, 0);
        }
        return res;
    }

    /// Propagates activation wave through all network nodes provided number of steps by recursion from output nodes
    /// Returns true if activation wave passed from all inputs to the outputs. This method is preferred method
    /// of network activation when number of forward steps can not be easy calculated and no network modules are set.
    pub fn recursiveSteps(self: *const FastModularNetworkSolver, _: std.mem.Allocator) !bool {
        if (self.modules != null and self.modules.?.len > 0) {
            neat_log.debug("recursive activation can not be used for network with defined modules\n", .{});
            return error.FailedRecursiveStep;
        }

        var res: bool = undefined;

        var i: usize = 0;
        while (i < self.total_neuron_count) : (i += 1) {
            // if i is input node, set activated (true); else set not activated (false)
            self.activated[i] = i < self.sensor_neuron_count;
            self.in_activation[i] = false;
            // set last activation for output/hidden neurons
            if (i >= self.sensor_neuron_count) self.last_activation[i] = self.neuron_signals[i];
        }

        i = 0;
        while (i < self.output_neuron_count) : (i += 1) {
            const index = self.sensor_neuron_count + i;
            res = try self.recursiveActivateNode(index);
            if (!res) {
                neat_log.debug("failed to recursively activate the output neuron at {d}\n", .{index});
                return error.FailedRecursiveStep;
            }
        }

        return res;
    }

    /// Propagate activation wave by recursively looking for input signals graph for a given output neuron.
    pub fn recursiveActivateNode(self: *const FastModularNetworkSolver, current_node: usize) !bool {
        // return if we've reached an input node (signal already set)
        if (self.activated[current_node]) {
            self.in_activation[current_node] = false;
            return true;
        }

        // flag node as in process (currently being calculated)
        self.in_activation[current_node] = true;

        // set pre-signal to `0`
        self.neuron_signals_processing[current_node] = 0;

        // walk through adjacency list and activated
        var i: usize = 0;

        while (i < self.reverse_adjacency_list[current_node].items.len) : (i += 1) {
            const current_adj_node: usize = self.reverse_adjacency_list[current_node].items[i];
            // if node in calculation, reached cycle/recurrent cxn
            // use prev activation value
            if (self.in_activation[current_adj_node]) {
                self.neuron_signals_processing[current_node] += self.last_activation[current_adj_node] * self.adjacency_matrix[current_adj_node][current_node];
            } else {
                // else proceed normally
                // recurse if neuron not yet activated
                if (!self.activated[current_adj_node]) {
                    const res = try self.recursiveActivateNode(current_adj_node);
                    if (!res) {
                        neat_log.debug("failed to recursively activate neuron at {d}\n", .{current_adj_node});
                        return false;
                    }
                }
                // add node to activated list
                self.neuron_signals_processing[current_node] += self.neuron_signals[current_adj_node] * self.adjacency_matrix[current_adj_node][current_node];
            }
        }

        // mark neuron as completed
        self.activated[current_node] = true;

        // neuron is no longer in process
        self.in_activation[current_node] = false;

        // set signal now that activation is complete
        self.neuron_signals[current_node] = try NodeActivationType.activateByType(self.neuron_signals_processing[current_node], null, self.activation_functions[current_node]);
        return true;
    }

    /// Attempts to relax network given amount of steps until giving up. The network considered relaxed when absolute
    /// value of the change at any given point is less than max_allowed_signal_delta during activation waves propagation.
    /// If max_allowed_signal_delta value is less than or equal to 0, the method will return true without checking for relaxation.
    pub fn relax(self: *const FastModularNetworkSolver, allocator: std.mem.Allocator, max_steps: usize, max_allowed_signal_delta: f64) !bool {
        var relaxed: bool = false;
        var i: usize = 0;
        while (i < max_steps) : (i += 1) {
            relaxed = try self.forwardStep(allocator, max_allowed_signal_delta);
            if (relaxed) break;
        }
        return relaxed;
    }

    /// Performs single forward step through the network and tests if network become relaxed. The network considered relaxed
    /// when absolute value of the change at any given point is less than maxAllowedSignalDelta during activation waves propagation.
    pub fn forwardStep(self: *const FastModularNetworkSolver, allocator: std.mem.Allocator, max_allowed_signal_delta: f64) !bool {
        var is_relaxed = true;

        // calculate output signal per each cxn and add signals to target neurons
        for (self.cxns) |c| {
            self.neuron_signals_processing[c.target_idx] += self.neuron_signals[c.source_idx] * c.weight;
        }

        // pass signals through single val activation functions
        var i: usize = self.sensor_neuron_count;
        while (i < self.total_neuron_count) : (i += 1) {
            var signal = self.neuron_signals_processing[i];
            if (self.bias_neuron_count > 0) signal += self.bias_list.?[i]; // append BIAS value if need be
            self.neuron_signals_processing[i] = try NodeActivationType.activateByType(signal, null, self.activation_functions[i]);
        }

        // pass signals through each module (activation function with more than one input or output)
        if (self.modules) |modules| {
            // modules have few inputs, so they are gathered on the stack unless there are more than fit
            var stack_inputs: [32]f64 = undefined;
            for (modules) |module| {
                const n_inputs = module.input_idxs.len;
                const inputs = if (n_inputs <= stack_inputs.len) stack_inputs[0..n_inputs] else try allocator.alloc(f64, n_inputs);
                defer if (n_inputs > stack_inputs.len) allocator.free(inputs);
                for (module.input_idxs, 0..) |inIndex, idx| {
                    inputs[idx] = self.neuron_signals_processing[inIndex];
                }
                const outputs = try NodeActivationType.activateModuleByType(inputs, null, module.activation_type);
                for (module.output_idxs, 0..) |outIndex, idx| {
                    self.neuron_signals_processing[outIndex] = outputs[idx];
                }
            }
        }

        // move all neuron signals changed in processing network activation to storage
        if (max_allowed_signal_delta <= 0) {
            // iterate through output/hidden neurons, collecting activations
            var idx: usize = self.sensor_neuron_count;
            while (idx < self.total_neuron_count) : (idx += 1) {
                self.neuron_signals[idx] = self.neuron_signals_processing[idx];
                self.neuron_signals_processing[idx] = 0;
            }
        } else {
            var idx: usize = self.sensor_neuron_count;
            while (idx < self.total_neuron_count) : (idx += 1) {
                // check if any location in the network has changed by more than a small amount
                is_relaxed = is_relaxed and !(@abs(self.neuron_signals[idx] - self.neuron_signals_processing[idx]) > max_allowed_signal_delta);
                self.neuron_signals[idx] = self.neuron_signals_processing[idx];
                self.neuron_signals_processing[idx] = 0;
            }
        }

        return is_relaxed;
    }

    /// Flushes network state by removing all current activations. Returns true if network
    /// flushed successfully; else returns error.
    pub fn flush(self: *const FastModularNetworkSolver) !bool {
        // clear the signals and the in-flight signals of a partly done activation
        @memset(self.neuron_signals[self.bias_neuron_count..self.total_neuron_count], 0);
        @memset(self.neuron_signals_processing[self.bias_neuron_count..self.total_neuron_count], 0);
        return true;
    }

    /// Loads the input values into the network's input neurons; the bias neurons keep their value. Returns
    /// `error.ErrNetUnsupportedSensorsArraySize` if `inputs` doesn't have one value per input neuron.
    pub fn loadSensors(self: *const FastModularNetworkSolver, inputs: []const f64) !void {
        if (inputs.len == self.input_neuron_count) {
            // only inputs should be provided
            var i: usize = 0;
            while (i < self.input_neuron_count) : (i += 1) {
                self.neuron_signals[self.bias_neuron_count + i] = inputs[i];
            }
        } else {
            neat_log.debug("the sensors array size is unsupported by network solver\n", .{});
            return error.ErrNetUnsupportedSensorsArraySize;
        }
    }

    /// Returns the signals of the network's output neurons. The caller owns the result.
    pub fn readOutputs(self: *const FastModularNetworkSolver, allocator: std.mem.Allocator) ![]f64 {
        // decouple & return
        const outs = try allocator.alloc(f64, self.output_neuron_count);
        @memcpy(outs, self.neuron_signals[self.sensor_neuron_count .. self.sensor_neuron_count + self.output_neuron_count]);
        return outs;
    }

    /// Returns the total number of neural units in the network.
    pub fn nodeCount(self: *const FastModularNetworkSolver) usize {
        return self.total_neuron_count + if (self.modules != null) self.modules.?.len else 0;
    }

    /// Returns the total number of links between nodes in the network.
    pub fn linkCount(self: *const FastModularNetworkSolver) usize {
        // count all cxns
        var num_links: usize = self.cxns.len;

        // count all bias links if any
        if (self.bias_neuron_count > 0) {
            for (self.bias_list.?) |b| {
                if (b != 0) num_links += 1;
            }
        }

        // count all module links
        if (self.modules != null and self.modules.?.len != 0) {
            for (self.modules.?) |m| {
                num_links += m.input_idxs.len + m.output_idxs.len;
            }
        }
        return num_links;
    }

    /// Writes the solver's id, name and neuron counts, for printing.
    pub fn format(self: FastModularNetworkSolver, writer: *std.Io.Writer) std.Io.Writer.Error!void {
        try writer.print("FastModularNetwork, id: {d}, name: [{s}], neurons: {d},\n\tinputs: {d},\tbias: {d},\toutputs: {d},\t hidden: {d}", .{
            self.id,
            self.name,
            self.total_neuron_count,
            self.input_neuron_count,
            self.bias_neuron_count,
            self.output_neuron_count,
            (self.total_neuron_count - self.sensor_neuron_count - self.output_neuron_count),
        });
    }
};

fn countActiveSignals(impl: *const FastModularNetworkSolver) usize {
    var active: usize = 0;
    var i: usize = impl.bias_neuron_count;
    while (i < impl.total_neuron_count) : (i += 1) {
        if (impl.neuron_signals[i] != 0) active += 1;
    }
    return active;
}

test "FastModularNetworkSolver load sensors" {
    const allocator = std.testing.allocator;
    var n = try buildNetwork(allocator);
    defer n.deinit(allocator);

    var fmm = try n.fastNetworkSolver(allocator);
    defer fmm.deinit(allocator);

    // test normal
    var d1 = [_]f64{ 0.5, 1.1 };
    var erred = false;
    fmm.loadSensors(&d1) catch {
        erred = true;
    };
    try std.testing.expect(!erred);

    var d2 = [_]f64{ 0.5, 1.1, 1 };
    try std.testing.expectError(error.ErrNetUnsupportedSensorsArraySize, fmm.loadSensors(&d2));
}

test "FastModularNetworkSolver recursive steps" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(std.testing.random_seed);
    const rand = prng.random();
    var n = try buildNetwork(allocator);
    defer n.deinit(allocator);

    // Create network solver
    var d1 = [_]f64{ 0.5, 1.1 };
    var fmm = try n.fastNetworkSolver(allocator);
    defer fmm.deinit(allocator);
    var erred = false;
    fmm.loadSensors(&d1) catch {
        erred = true;
    };
    try std.testing.expect(!erred);

    // Activate objective network
    var d2 = [_]f64{ 0.5, 1.1, 1 }; // BIAS is third value
    n.loadSensors(&d2);

    const depth = n.maxActivationDepth(allocator, rand) catch blk: {
        erred = true;
        break :blk -1;
    };
    try std.testing.expect(!erred);

    var res = try n.forwardSteps(allocator, depth);
    try std.testing.expect(res);

    // Do recursive activation of the Fast Network Solver
    res = try fmm.recursiveSteps(allocator);
    try std.testing.expect(res);

    // Compare activations of objective network and Fast Network Solver
    const fmm_outputs = try fmm.readOutputs(allocator);
    defer allocator.free(fmm_outputs);
    try std.testing.expectEqual(n.outputs.len, fmm_outputs.len);
    for (fmm_outputs, 0..) |out, i| {
        try std.testing.expectEqual(n.outputs[i].activation, out);
    }
}

test "FastModularNetworkSolver forward steps" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(42);
    const rand = prng.random();
    var n = try buildModularNetwork(allocator);
    defer n.deinit(allocator);

    // create network solver
    var d1 = [_]f64{ 1, 2 }; // bias inherent
    var fmm = try n.fastNetworkSolver(allocator);
    defer fmm.deinit(allocator);
    var erred = false;
    fmm.loadSensors(&d1) catch {
        erred = true;
    };
    try std.testing.expect(!erred);

    const depth = n.maxActivationDepth(allocator, rand) catch blk: {
        erred = true;
        break :blk -1;
    };
    try std.testing.expect(!erred);

    // activate objective network
    var d2 = [_]f64{ 1, 2, 1 }; // bias is third value
    n.loadSensors(&d2);
    var res = try n.forwardSteps(allocator, depth);
    try std.testing.expect(res);

    // do forward steps through the solver and test results
    res = try fmm.forwardSteps(allocator, @as(usize, @intCast(depth)));
    try std.testing.expect(res);

    // check results by comparing activations of objective network and fast network solver
    const fmm_outputs = try fmm.readOutputs(allocator);
    defer allocator.free(fmm_outputs);
    try std.testing.expectEqual(n.outputs.len, fmm_outputs.len);
    for (fmm_outputs, 0..) |out, i| {
        try std.testing.expectEqual(n.outputs[i].activation, out);
    }
}

test "FastModularNetworkSolver relax" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(std.testing.random_seed);
    const rand = prng.random();
    var n = try buildModularNetwork(allocator);
    defer n.deinit(allocator);

    // create network solver
    var d1 = [_]f64{ 1.5, 2 }; // bias inherent
    var fmm = try n.fastNetworkSolver(allocator);
    defer fmm.deinit(allocator);
    var erred = false;
    fmm.loadSensors(&d1) catch {
        erred = true;
    };
    try std.testing.expect(!erred);

    const depth = n.maxActivationDepth(allocator, rand) catch blk: {
        erred = true;
        break :blk -1;
    };
    try std.testing.expect(!erred);

    var d2 = [_]f64{ 1.5, 2, 1 }; // bias is third value
    n.loadSensors(&d2);

    var res = try n.forwardSteps(allocator, depth);
    try std.testing.expect(res);

    // relax fast network solver
    res = fmm.relax(allocator, @as(usize, @intCast(depth)), 1) catch blk: {
        erred = true;
        break :blk false;
    };
    try std.testing.expect(!erred);
    try std.testing.expect(res);

    // check results by comparing activations of objective network and fast network solver
    const fmm_outputs = try fmm.readOutputs(allocator);
    defer allocator.free(fmm_outputs);
    for (fmm_outputs, 0..) |out, i| {
        try std.testing.expectEqual(n.outputs[i].activation, out);
    }
}

test "FastModularNetworkSolver flush" {
    const allocator = std.testing.allocator;
    var n = try buildModularNetwork(allocator);
    defer n.deinit(allocator);

    // create network solver
    var d1 = [_]f64{ 1.5, 2 }; // bias inherent
    var fmm = try n.fastNetworkSolver(allocator);
    defer fmm.deinit(allocator);
    var erred = false;
    fmm.loadSensors(&d1) catch {
        erred = true;
    };
    try std.testing.expect(!erred);

    const fmm_impl: *FastModularNetworkSolver = @ptrCast(@alignCast(fmm.ptr));
    // test that network has active signals
    var active = countActiveSignals(fmm_impl);
    try std.testing.expect(active != 0);

    // a signal still in flight (as left by an interrupted activation)
    fmm_impl.neuron_signals_processing[fmm_impl.total_neuron_count - 1] = 0.5;

    // flush and test
    const res = try fmm.flush();
    try std.testing.expect(res);

    active = countActiveSignals(fmm_impl);
    try std.testing.expectEqual(0, active);
    for (fmm_impl.neuron_signals_processing[fmm_impl.bias_neuron_count..]) |signal| {
        try std.testing.expectEqual(0, signal);
    }
}

test "FastModularNetworkSolver node count" {
    const allocator = std.testing.allocator;
    var n = try buildModularNetwork(allocator);
    defer n.deinit(allocator);

    var fmm = try n.fastNetworkSolver(allocator);
    defer fmm.deinit(allocator);
    try std.testing.expectEqual(9, fmm.nodeCount());
}

test "FastModularNetworkSolver link count" {
    const allocator = std.testing.allocator;
    var n = try buildModularNetwork(allocator);
    defer n.deinit(allocator);

    var fmm = try n.fastNetworkSolver(allocator);
    defer fmm.deinit(allocator);
    try std.testing.expectEqual(9, fmm.linkCount());
}

// Regression test for audit bug #12: `forwardStep` unwrapped `modules` with `.?`, which
// panicked for networks without modules. Also checks that zero forward steps returns false
// instead of an undefined value.
test "FastModularNetworkSolver without modules (regression #12)" {
    const allocator = std.testing.allocator;
    // 0 bias, 1 input (idx 0), 1 output (idx 1), single link 0 -> 1 with weight 2
    const activation_fns = try allocator.alloc(NodeActivationType, 2);
    activation_fns[0] = .null;
    activation_fns[1] = .linear;
    const cxns = try allocator.alloc(*FastNetworkLink, 1);
    cxns[0] = try FastNetworkLink.init(allocator, 0, 1, 2.0);
    var fmm = try FastModularNetworkSolver.init(allocator, 0, 1, 1, 2, activation_fns, cxns, null, null);
    defer fmm.deinit(allocator);

    try std.testing.expect(!(try fmm.forwardSteps(allocator, 0)));

    var inputs = [_]f64{3.0};
    try fmm.loadSensors(&inputs);
    try std.testing.expect(try fmm.forwardSteps(allocator, 1));

    const outs = try fmm.readOutputs(allocator);
    defer allocator.free(outs);
    try std.testing.expectApproxEqAbs(@as(f64, 6.0), outs[0], 1e-12);

    // relax path (non-zero signal delta) must also work without modules
    try std.testing.expect(try fmm.relax(allocator, 5, 0.01));
}

const model_json =
    \\{"id":123456,"name":"test network","input_neuron_count":2,"sensor_neuron_count":3,"output_neuron_count":2,"bias_neuron_count":1,"total_neuron_count":8,"activation_functions":["sigmoid_steepened","sigmoid_steepened","sigmoid_steepened","sigmoid_steepened","sigmoid_steepened","sigmoid_steepened","sigmoid_steepened","sigmoid_steepened"],"bias_list":[0,0,0,0,0,0,1,0],"connections":[{"source_index":1,"target_index":5,"weight":15,"signal":0},{"source_index":2,"target_index":5,"weight":10,"signal":0},{"source_index":2,"target_index":6,"weight":5,"signal":0},{"source_index":6,"target_index":7,"weight":17,"signal":0},{"source_index":5,"target_index":3,"weight":7,"signal":0},{"source_index":7,"target_index":3,"weight":4.5,"signal":0},{"source_index":7,"target_index":4,"weight":13,"signal":0}]}
    \\
;
const modular_model_json =
    \\{"id":123456,"name":"test network","input_neuron_count":2,"sensor_neuron_count":3,"output_neuron_count":2,"bias_neuron_count":1,"total_neuron_count":8,"activation_functions":["sigmoid_steepened","sigmoid_steepened","sigmoid_steepened","linear","linear","linear","linear","null"],"bias_list":[0,0,0,0,0,10,1,0],"connections":[{"source_index":1,"target_index":5,"weight":15,"signal":0},{"source_index":2,"target_index":6,"weight":5,"signal":0},{"source_index":7,"target_index":3,"weight":4.5,"signal":0},{"source_index":7,"target_index":4,"weight":13,"signal":0}],"modules":[{"activation_type":"multiply_module","input_indexes":[5,6],"output_indexes":[7]}]}
    \\
;
const network_name = "test network";
const network_id = 123456;

fn expectWrittenModel(allocator: std.mem.Allocator, build: anytype, expected: []const u8) !void {
    // name the network; the solver copies the id and name
    var n = try build(allocator);
    defer n.deinit(allocator);
    n.id = network_id;
    n.name = network_name;
    var solver = try n.fastNetworkSolver(allocator);
    defer solver.deinit(allocator);
    const fmm: *FastModularNetworkSolver = @ptrCast(@alignCast(solver.ptr));

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try FastModularNetworkSolver.json.write(fmm, &out.writer);
    try std.testing.expectEqualStrings(expected, out.written());
}

/// Reads the model and checks that the solver's outputs match the objective network's.
fn expectReadModel(allocator: std.mem.Allocator, build: anytype, json: []const u8, inputs: [2]f64, max_allowed_signal_delta: f64) !void {
    var reader: std.Io.Reader = .fixed(json);
    var fmm = try FastModularNetworkSolver.json.read(allocator, &reader);
    defer fmm.deinit(allocator);
    try std.testing.expectEqualStrings(network_name, fmm.name);
    try std.testing.expectEqual(network_id, fmm.id);

    var data = inputs; // bias inherent
    try fmm.loadSensors(&data);

    // activate the objective network
    var n = try build(allocator);
    defer n.deinit(allocator);
    var prng = std.Random.DefaultPrng.init(0);
    const depth = if (n.control_nodes.len > 0) try n.maxActivationDepthModular(allocator, prng.random()) else try n.maxActivationDepthCapped(0);
    var net_data = [_]f64{ inputs[0], inputs[1], 1.0 }; // BIAS is the third input
    n.loadSensors(&net_data);
    try std.testing.expect(try n.forwardSteps(allocator, depth));

    // relax the solver and compare the outputs
    try std.testing.expect(try fmm.relax(allocator, @intCast(depth), max_allowed_signal_delta));
    const outputs = try fmm.readOutputs(allocator);
    defer allocator.free(outputs);
    for (outputs, 0..) |out, i| {
        try std.testing.expectEqual(n.outputs[i].activation, out);
    }
}

test "FastModularNetworkSolver.json.write without modules" {
    try expectWrittenModel(std.testing.allocator, buildNetwork, model_json);
}

test "FastModularNetworkSolver.json.write with modules" {
    try expectWrittenModel(std.testing.allocator, buildModularNetwork, modular_model_json);
}

test "FastModularNetworkSolver.json.read without modules" {
    try expectReadModel(std.testing.allocator, buildNetwork, model_json, .{ 1.5, 2.0 }, 0.1);
}

test "FastModularNetworkSolver.json.read with modules" {
    try expectReadModel(std.testing.allocator, buildModularNetwork, modular_model_json, .{ 1.0, 2.0 }, 1);
}

test "FastModularNetworkSolver.json.read then json.write with modules" {
    const allocator = std.testing.allocator;
    var reader: std.Io.Reader = .fixed(modular_model_json);
    var fmm = try FastModularNetworkSolver.json.read(allocator, &reader);
    defer fmm.deinit(allocator);
    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try FastModularNetworkSolver.json.write(fmm, &out.writer);
    try std.testing.expectEqualStrings(modular_model_json, out.written());
}

test "FastModularNetworkSolver.json.read rejects inconsistent models" {
    const allocator = std.testing.allocator;
    const bad =
        \\{"id":1,"name":"bad","input_neuron_count":1,"sensor_neuron_count":1,"output_neuron_count":1,"bias_neuron_count":0,"total_neuron_count":2,"activation_functions":["null","linear"],"bias_list":[0,0],"connections":[{"source_index":0,"target_index":5,"weight":1,"signal":0}]}
    ;
    var bad_reader: std.Io.Reader = .fixed(bad);
    try std.testing.expectError(error.InvalidModel, FastModularNetworkSolver.json.read(allocator, &bad_reader));
    var truncated_reader: std.Io.Reader = .fixed("{");
    try std.testing.expectError(error.UnexpectedEndOfInput, FastModularNetworkSolver.json.read(allocator, &truncated_reader));
}

test "FastModularNetworkSolver.json.read accepts null modules" {
    const allocator = std.testing.allocator;
    const json = comptime model_json[0 .. model_json.len - 2] ++ ",\"modules\":null}";
    var reader: std.Io.Reader = .fixed(json);
    var fmm = try FastModularNetworkSolver.json.read(allocator, &reader);
    defer fmm.deinit(allocator);
    try std.testing.expect(fmm.modules == null);
    try std.testing.expectEqual(7, fmm.cxns.len);
}

test "FastModularNetworkSolver.json.read then json.write without modules" {
    const allocator = std.testing.allocator;
    var reader: std.Io.Reader = .fixed(model_json);
    var fmm = try FastModularNetworkSolver.json.read(allocator, &reader);
    defer fmm.deinit(allocator);
    try std.testing.expect(fmm.modules == null);
    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try FastModularNetworkSolver.json.write(fmm, &out.writer);
    try std.testing.expectEqualStrings(model_json, out.written());
}

test "FastModularNetworkSolver.json.writeFile then json.readFile" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}/models/fmns.json", .{tmp.sub_path});
    defer allocator.free(path);

    var reader: std.Io.Reader = .fixed(modular_model_json);
    var fmm = try FastModularNetworkSolver.json.read(allocator, &reader);
    defer fmm.deinit(allocator);
    try FastModularNetworkSolver.json.writeFile(fmm, io, path);

    var read_back = try FastModularNetworkSolver.json.readFile(allocator, io, path);
    defer read_back.deinit(allocator);
    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try FastModularNetworkSolver.json.write(read_back, &out.writer);
    try std.testing.expectEqualStrings(modular_model_json, out.written());
}
