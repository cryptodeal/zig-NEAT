const std = @import("std");
const neat_log = @import("../log.zig");

const traitWithId = @import("../genetics/root.zig").traitWithId;
const nodeTypeName = @import("root.zig").nodeTypeName;
const neuronTypeName = @import("root.zig").neuronTypeName;
const NodeNeuronType = @import("root.zig").NodeNeuronType;
const NodeActivationType = @import("../math/activations.zig").NodeActivationType;
const NodeType = @import("root.zig").NodeType;
const Link = @import("link.zig").Link;
const Trait = @import("../trait.zig").Trait;

/// A node of a neural network: either a sensor (an input or bias node), which can be loaded with a value, or a neuron
/// (a hidden or output node), which sums its incoming signals and applies its activation function. The activation count
/// tells whether a node has been activated since it was flushed.
pub const NNode = struct {
    /// The node's id.
    id: i64 = 0,
    /// The node's activation function.
    activation_type: NodeActivationType,
    /// The neuron type for this node.
    neuron_type: NodeNeuronType,
    /// The node's activation value.
    activation: f64 = 0,
    /// The number of times the node has been activated since it was flushed.
    activations_count: i32 = 0,
    /// The weighted sum of the node's incoming signals in the current step.
    activation_sum: f64 = 0,

    /// The node's incoming links. The list is owned by the node; the links are owned by the network or Genome that made
    /// them.
    incoming: std.ArrayList(*Link),
    /// The node's outgoing links. The list is owned by the node; the links are owned by the network or Genome that made
    /// them.
    outgoing: std.ArrayList(*Link),
    /// The Trait linked to the node, if any.
    trait: ?*Trait = null,
    /// The matching node of the Organism's phenotype, used while building the network from the Genome.
    phenotype_analogue: *NNode = undefined,
    /// Whether the node was visited, for loop detection.
    visited: bool = false,

    /// Learning Parameters; the following parameters are for use in neurons that
    /// learn through habituation, sensitization, or Hebbian-type processes.
    params: []f64 = undefined,
    /// Denotes whether params is allocated (used internally when calling deinit).
    has_params: bool = false,

    /// The activation value at time t-1; holds the previous step's
    /// activation value for recurrency.
    last_activation: f64 = 0,
    /// Activation value of node at time t-2; holds the activation before the previous step's.
    /// This is necessary for a special recurrent case when the in_node of a recurrent link is
    /// one time step ahead of the outnode. The in_node then needs to send from TWO time steps ago.
    last_activation_2: f64 = 0,
    /// If true, node is active; used during node activation.
    is_active: bool = false,

    /// The JSON format of an NNode.
    pub const json = struct {
        /// An NNode as stored in JSON, its trait given by id.
        pub const Serialized = struct {
            /// The node's id.
            id: i64,
            /// The id of the node's trait, if any.
            trait_id: ?i64,
            /// The node's neuron type.
            neuron_type: NodeNeuronType,
            /// The node's activation function.
            activation: NodeActivationType,
        };

        /// Allocates a new NNode from its JSON representation, linking it to the Trait with its `trait_id` among
        /// `traits`, if any. The caller owns it.
        pub fn deserialize(allocator: std.mem.Allocator, serialized: Serialized, traits: []const *Trait) !*NNode {
            var node = try NNode.rawInit(allocator);
            node.id = serialized.id;
            node.neuron_type = serialized.neuron_type;
            node.activation_type = serialized.activation;
            if (traitWithId(serialized.trait_id orelse 0, traits)) |trait| {
                node.trait = trait;
            }
            return node;
        }
    };

    /// The plain text format of an NNode, as a `node` line of a Genome.
    pub const neat = struct {
        /// Allocates a new NNode from a `node` line of a plain text Genome, without the `node` keyword: its id, trait
        /// id, node type, neuron type and, optionally, activation name, separated by spaces. It is linked to the Trait
        /// with that id among `traits`, if any. Returns `error.MalformedNodeInGenomeFile` if values are missing or the
        /// neuron type is invalid. The caller owns it.
        pub fn deserialize(allocator: std.mem.Allocator, data: []const u8, traits: []const *Trait) !*NNode {
            var node = try NNode.rawInit(allocator);
            errdefer node.deinit(allocator);
            var split = std.mem.splitScalar(u8, data, ' ');
            // parse node id
            var count: usize = 0;
            while (split.next()) |d| : (count += 1) {
                if (count == 2) continue;
                switch (count) {
                    0 => node.id = try std.fmt.parseInt(i64, d, 10),
                    1 => {
                        const trait_id = try std.fmt.parseInt(i64, d, 10);
                        node.trait = traitWithId(trait_id, traits);
                    },
                    3 => {
                        const neuron_type_u8 = try std.fmt.parseInt(u8, d, 10);
                        node.neuron_type = std.enums.fromInt(NodeNeuronType, neuron_type_u8) orelse return error.MalformedNodeInGenomeFile;
                    },
                    4 => {
                        node.activation_type = try NodeActivationType.activationTypeByName(d);
                    },
                    else => continue,
                }
            }
            if (count < 3) return error.MalformedNodeInGenomeFile;
            return node;
        }

        /// Writes the NNode in the plain text format: its id, trait id (0 if none), node type, neuron type and
        /// activation name, separated by spaces.
        pub fn write(self: *const NNode, writer: *std.Io.Writer) std.Io.Writer.Error!void {
            const trait_id: i64 = if (self.trait) |t| t.id orelse 0 else 0;
            try writer.print("{d} {d} {d} {d} {s}", .{ self.id, trait_id, @backingInt(self.nodeType()), @backingInt(self.neuron_type), self.activation_type.activationNameByType() });
        }
    };

    /// Allocates a new hidden NNode with id 0, the `sigmoid_steepened` activation and no links. The caller owns it.
    pub fn rawInit(allocator: std.mem.Allocator) !*NNode {
        const node = try allocator.create(NNode);
        node.* = .{
            .neuron_type = .hidden,
            .activation_type = .sigmoid_steepened,
            .incoming = .empty,
            .outgoing = .empty,
        };
        return node;
    }

    /// Writes this NNode as a JSON object (the `std.json` hook).
    pub fn jsonStringify(self: NNode, jws: anytype) !void {
        try jws.beginObject();
        try jws.objectField("id");
        try jws.write(self.id);
        try jws.objectField("trait_id");
        if (self.trait) |trait| {
            try jws.write(trait.id.?);
        } else {
            try jws.write(null);
        }
        try jws.objectField("neuron_type");
        try jws.write(self.neuron_type);
        try jws.objectField("activation");
        try jws.write(self.activation_type);
        try jws.endObject();
    }

    /// Allocates a new NNode with the given id and neuron type (see `rawInit` for the other defaults). The caller owns
    /// it.
    pub fn init(allocator: std.mem.Allocator, node_id: i64, neuron_type: NodeNeuronType) !*NNode {
        var node = try NNode.rawInit(allocator);
        node.id = node_id;
        node.neuron_type = neuron_type;
        return node;
    }

    /// Allocates a copy of `n`'s id, neuron type and activation function, with the Trait `t` and no links. The caller
    /// owns it.
    pub fn initCopy(allocator: std.mem.Allocator, n: *const NNode, t: ?*Trait) !*NNode {
        var node = try NNode.rawInit(allocator);
        node.id = n.id;
        node.neuron_type = n.neuron_type;
        node.activation_type = n.activation_type;
        node.trait = t;
        return node;
    }

    /// Allocates a new sensor node with id `id`: a bias node if `bias` is true, an input node otherwise. The caller
    /// owns it.
    pub fn initSensor(allocator: std.mem.Allocator, id: i64, bias: bool) !*NNode {
        var node = try NNode.rawInit(allocator);
        node.activation_type = .null;
        node.id = id;
        node.neuron_type = switch (bias) {
            true => .bias,
            false => .input,
        };
        return node;
    }

    /// Frees the node's link lists and the node itself, but not the links.
    pub fn deinit(self: *NNode, allocator: std.mem.Allocator) void {
        self.incoming.deinit(allocator);
        self.outgoing.deinit(allocator);
        allocator.destroy(self);
    }

    /// Sets the node's activation value, saving the previous ones for time delayed links, and counts the activation.
    pub fn setActivation(self: *NNode, input: f64) void {
        self.saveActivations();
        self.activation = input;
        self.activations_count += 1;
    }

    /// Saves the node's current and previous activation values for time delayed (recurrent) links.
    pub fn saveActivations(self: *NNode) void {
        self.last_activation_2 = self.last_activation;
        self.last_activation = self.activation;
    }

    /// Returns the node's activation value in the current step, or 0 if it hasn't been activated.
    pub fn getActiveOut(self: *const NNode) f64 {
        if (self.activations_count > 0) {
            return self.activation;
        } else {
            return 0;
        }
    }

    /// Returns the node's activation value in the previous step, or 0 if it hasn't been activated more than once.
    pub fn getActiveOutTd(self: *const NNode) f64 {
        if (self.activations_count > 1) {
            return self.last_activation;
        } else {
            return 0;
        }
    }

    /// Returns true if this node equals `n`: the same id, types, activation state, Trait, parameters and links.
    pub fn isEql(self: *const NNode, n: *const NNode) bool {
        // check for equality of primitive types
        if (self.id != n.id or self.activation_type != n.activation_type or self.neuron_type != n.neuron_type or self.activation != n.activation or self.activation_sum != n.activation_sum or self.activations_count != n.activations_count or self.visited != n.visited or self.has_params != n.has_params or self.last_activation != n.last_activation or self.last_activation_2 != n.last_activation_2 or self.is_active != n.is_active) {
            return false;
        }

        // validate trait equality
        if ((self.trait != null and n.trait == null) or (self.trait == null and n.trait != null)) {
            return false;
        } else if (self.trait != null and n.trait != null) {
            if (!self.trait.?.isEql(n.trait.?)) return false;
        }
        // validate params
        if (self.has_params != n.has_params) {
            return false;
        } else if (self.has_params and n.has_params and !std.mem.eql(f64, self.params, n.params)) {
            return false;
        }
        // check incoming links
        if (self.incoming.items.len != n.incoming.items.len) return false;

        for (self.incoming.items, 0..) |l, i| {
            if (!l.isEql(n.incoming.items[i])) return false;
        }
        // check outgoing links
        if (self.outgoing.items.len != n.outgoing.items.len) return false;

        for (self.outgoing.items, 0..) |l, i| {
            if (!l.isEql(n.outgoing.items[i])) return false;
        }

        return true;
    }

    /// Returns true if this node is a sensor: an input or bias node.
    pub fn isSensor(self: *const NNode) bool {
        return self.neuron_type == .input or self.neuron_type == .bias;
    }

    /// Returns true if this node is a neuron: a hidden or output node.
    pub fn isNeuron(self: *const NNode) bool {
        return self.neuron_type == .hidden or self.neuron_type == .output;
    }

    /// Loads `load` as the activation value of a sensor node and returns true; returns false, without changes, for a
    /// neuron.
    pub fn sensorLoad(self: *NNode, load: f64) bool {
        if (self.isSensor()) {
            self.saveActivations();
            self.activations_count += 1;
            self.activation = load;
            return true;
        } else {
            return false;
        }
    }

    /// Allocates a non-recurrent link from this node to `out` and adds it to this node's outgoing links only, so the
    /// link isn't usable for network activation. Intended only for linking the control nodes; use `connectFrom` for any
    /// other link. The caller owns the link.
    pub fn addOutgoing(self: *NNode, allocator: std.mem.Allocator, out: *NNode, weight: f64) !*Link {
        const new_link = try Link.init(allocator, weight, self, out, false);
        try self.outgoing.append(allocator, new_link);
        return new_link;
    }

    /// Allocates a non-recurrent link from `in` to this node and adds it to this node's incoming links only, so the
    /// link isn't usable for network activation. Intended only for linking the control nodes; use `connectFrom` for any
    /// other link. The caller owns the link.
    pub fn addIncoming(self: *NNode, allocator: std.mem.Allocator, in: *NNode, weight: f64) !*Link {
        const new_link = try Link.init(allocator, weight, in, self, false);
        try self.incoming.append(allocator, new_link);
        return new_link;
    }

    /// Allocates a non-recurrent link with the given weight from `in` to this node, and adds it to this node's incoming
    /// links and `in`'s outgoing links. The caller owns the link.
    pub fn connectFrom(self: *NNode, allocator: std.mem.Allocator, in: *NNode, weight: f64) !*Link {
        const new_link = try Link.init(allocator, weight, in, self, false);
        try self.incoming.append(allocator, new_link);
        try in.outgoing.append(allocator, new_link);
        return new_link;
    }

    /// Resets the node's activation state: its activation values, activation count and flags.
    pub fn flushback(self: *NNode) void {
        self.activations_count = 0;
        self.activation = 0;
        self.last_activation = 0;
        self.last_activation_2 = 0;
        self.is_active = false;
        self.visited = false;
    }

    /// Returns `error.NNodeFlushbackError` if the node still has an activation count or activation value after a flush.
    pub fn flushbackCheck(self: *const NNode) !void {
        if (self.activations_count > 0) {
            neat_log.debug("NNODE: {f} has activation count {d}", .{ self, self.activations_count });
            return error.NNodeFlushbackError;
        }
        if (self.activation > 0) {
            neat_log.debug("NNODE: {f} has activation {d}", .{ self, self.activation });
            return error.NNodeFlushbackError;
        }
        if (self.last_activation > 0) {
            neat_log.debug("NNODE: {f} has last_activation {d}", .{ self, self.last_activation });
            return error.NNodeFlushbackError;
        }
        if (self.last_activation_2 > 0) {
            neat_log.debug("NNODE: {f} has last_activation_2 {d}", .{ self, self.last_activation_2 });
            return error.NNodeFlushbackError;
        }
    }

    /// Returns the greatest depth of the paths from this node back to the sensors, starting at depth `d`, skipping
    /// loops. Returns `error.MaximalNetDepthExceeded` if `max_depth` is above 0 and a path goes deeper.
    pub fn depth(self: *NNode, d: i64, max_depth: i64) !i64 {
        if (max_depth > 0 and d > max_depth) return error.MaximalNetDepthExceeded;

        if (self.isSensor()) return d;

        self.visited = true;
        var max: i64 = d;
        for (self.incoming.items) |l| {
            if (l.in_node.?.visited) continue;
            const curr_depth = try l.in_node.?.depth(d + 1, max_depth);
            if (curr_depth > max) max = curr_depth;
        }
        self.visited = false;
        return max;
    }

    /// Returns the node's type: `.sensor` for input and bias nodes, `.neuron` for the others.
    pub fn nodeType(self: *const NNode) NodeType {
        if (self.isSensor()) return .sensor;
        return .neuron;
    }

    /// Writes the node's type, id, neuron type, activation function, whether it is active, its activation count and
    /// value, and its parameters.
    pub fn format(self: NNode, writer: *std.Io.Writer) !void {
        return writer.print("({s} id:{d}, {s}, {s},\t{s} -> step: {d} = {d:.3} {any})", .{
            nodeTypeName(self.nodeType()),
            self.id,
            neuronTypeName(self.neuron_type),
            NodeActivationType.activationNameByType(self.activation_type),
            if (!self.is_active) "inactive" else "active",
            self.activations_count,
            self.activation,
            if (self.has_params) self.params else &.{},
        });
    }
};

test "NNode.rawInit" {
    const allocator = std.testing.allocator;
    var node = try NNode.rawInit(allocator);
    defer node.deinit(allocator);
    try std.testing.expectEqual(NodeActivationType.sigmoid_steepened, node.activation_type);
    try std.testing.expectEqual(NodeNeuronType.hidden, node.neuron_type);
}

test "NNode.init" {
    const allocator = std.testing.allocator;
    var node = try NNode.init(allocator, 1, .input);
    defer node.deinit(allocator);

    try std.testing.expectEqual(1, node.id);
    try std.testing.expectEqual(NodeActivationType.sigmoid_steepened, node.activation_type);
    try std.testing.expectEqual(NodeNeuronType.input, node.neuron_type);
}

test "NNode.initCopy" {
    const allocator = std.testing.allocator;
    var node = try NNode.init(allocator, 1, .input);
    defer node.deinit(allocator);

    var trait: *Trait = try Trait.init(allocator, 6);
    defer trait.deinit(allocator);
    // manually set trait weights for test
    trait.params[0] = 1.1;
    trait.params[1] = 2.3;
    trait.params[2] = 3.4;
    trait.params[3] = 4.2;
    trait.params[4] = 5.5;
    trait.params[5] = 6.7;

    var node_copy = try NNode.initCopy(allocator, node, trait);
    defer node_copy.deinit(allocator);

    try std.testing.expectEqual(node.id, node_copy.id);
    try std.testing.expectEqual(node.activation_type, node_copy.activation_type);
    try std.testing.expectEqual(node.neuron_type, node_copy.neuron_type);
    try std.testing.expectEqual(trait, node_copy.trait.?);
}

test "NNode.sensorLoad" {
    const allocator = std.testing.allocator;
    var node = try NNode.init(allocator, 1, .input);
    defer node.deinit(allocator);

    const load: f64 = 21;
    var res = node.sensorLoad(load);
    try std.testing.expect(res);
    try std.testing.expectEqual(1, node.activations_count);
    try std.testing.expectEqual(node.activation, load);
    try std.testing.expectEqual(node.getActiveOut(), load);

    const load_2: f64 = 36;
    res = node.sensorLoad(load_2);
    try std.testing.expect(res);
    try std.testing.expectEqual(2, node.activations_count);
    try std.testing.expectEqual(node.activation, load_2);
    // validate activation & time delayed activation
    try std.testing.expectEqual(node.getActiveOut(), load_2);
    try std.testing.expectEqual(node.getActiveOutTd(), load);

    // validate attempting to load incorrect node type returns false
    var hidden_node = try NNode.init(allocator, 1, .hidden);
    defer hidden_node.deinit(allocator);
    res = hidden_node.sensorLoad(load);
    try std.testing.expect(!res);
}

test "NNode.addIncoming" {
    const allocator = std.testing.allocator;
    var node = try NNode.init(allocator, 1, .input);
    defer node.deinit(allocator);
    var node_2 = try NNode.init(allocator, 2, .hidden);
    defer node_2.deinit(allocator);
    const weight: f64 = 1.5;

    _ = try node_2.addIncoming(allocator, node, weight);

    try std.testing.expectEqual(1, node_2.incoming.items.len);
    try std.testing.expectEqual(0, node.outgoing.items.len);

    var link = node_2.incoming.items[0];
    defer link.deinit(allocator);

    try std.testing.expectEqual(weight, link.cxn_weight);
    try std.testing.expectEqual(node, link.in_node.?);
    try std.testing.expectEqual(node_2, link.out_node.?);
}

test "NNode.addOutgoing" {
    const allocator = std.testing.allocator;
    var node = try NNode.init(allocator, 1, .input);
    defer node.deinit(allocator);
    var node_2 = try NNode.init(allocator, 2, .hidden);
    defer node_2.deinit(allocator);
    const weight: f64 = 1.5;

    _ = try node.addOutgoing(allocator, node_2, weight);

    try std.testing.expectEqual(1, node.outgoing.items.len);
    try std.testing.expectEqual(0, node_2.incoming.items.len);

    var link = node.outgoing.items[0];
    defer link.deinit(allocator);

    try std.testing.expectEqual(weight, link.cxn_weight);
    try std.testing.expectEqual(node, link.in_node.?);
    try std.testing.expectEqual(node_2, link.out_node.?);
}

test "NNode.connectFrom" {
    const allocator = std.testing.allocator;
    var node = try NNode.init(allocator, 1, .input);
    defer node.deinit(allocator);
    var node_2 = try NNode.init(allocator, 2, .hidden);
    defer node_2.deinit(allocator);

    const weight: f64 = 1.5;

    _ = try node_2.connectFrom(allocator, node, weight);

    try std.testing.expectEqual(1, node_2.incoming.items.len);
    try std.testing.expectEqual(1, node.outgoing.items.len);

    var link = node_2.incoming.items[0];
    defer link.deinit(allocator);

    try std.testing.expectEqual(weight, link.cxn_weight);
    try std.testing.expectEqual(node, link.in_node.?);
    try std.testing.expectEqual(node_2, link.out_node.?);
    try std.testing.expectEqual(link, node.outgoing.items[0]);
}

test "NNode.depth" {
    const allocator = std.testing.allocator;
    var node = try NNode.init(allocator, 1, .input);
    defer node.deinit(allocator);
    var node_2 = try NNode.init(allocator, 2, .hidden);
    defer node_2.deinit(allocator);
    var node_3 = try NNode.init(allocator, 3, .output);
    defer node_3.deinit(allocator);

    var link_1 = try node_2.addIncoming(allocator, node, 15.0);
    defer link_1.deinit(allocator);
    var link_2 = try node_3.addIncoming(allocator, node_2, 20.0);
    defer link_2.deinit(allocator);

    const depth = try node_3.depth(0, 0);
    try std.testing.expectEqual(2, depth);
}

test "NNode.depth with loop" {
    const allocator = std.testing.allocator;
    var node = try NNode.init(allocator, 1, .input);
    defer node.deinit(allocator);
    var node_2 = try NNode.init(allocator, 2, .hidden);
    defer node_2.deinit(allocator);
    var node_3 = try NNode.init(allocator, 3, .output);
    defer node_3.deinit(allocator);

    var link_1 = try node_2.addIncoming(allocator, node, 15.0);
    defer link_1.deinit(allocator);
    var link_2 = try node_3.addIncoming(allocator, node_2, 20.0);
    defer link_2.deinit(allocator);
    var link_3 = try node_3.addIncoming(allocator, node_3, 10.0);
    defer link_3.deinit(allocator);

    const depth = try node_3.depth(0, 0);
    try std.testing.expectEqual(2, depth);
}

test "NNode.depth with max depth" {
    const allocator = std.testing.allocator;
    var node = try NNode.init(allocator, 1, .input);
    defer node.deinit(allocator);
    var node_2 = try NNode.init(allocator, 2, .hidden);
    defer node_2.deinit(allocator);
    var node_3 = try NNode.init(allocator, 3, .output);
    defer node_3.deinit(allocator);

    var link_1 = try node_2.addIncoming(allocator, node, 15.0);
    defer link_1.deinit(allocator);
    var link_2 = try node_3.addIncoming(allocator, node_2, 20.0);
    defer link_2.deinit(allocator);

    const max_depth: i64 = 1;
    const depth = node_3.depth(0, max_depth);
    try std.testing.expectError(error.MaximalNetDepthExceeded, depth);
}

test "NNode.flushback" {
    const allocator = std.testing.allocator;
    var node = try NNode.init(allocator, 1, .input);
    defer node.deinit(allocator);

    const load: f64 = 34;
    const load_2: f64 = 14;

    _ = node.sensorLoad(load);
    _ = node.sensorLoad(load_2);

    // validate node state is updated
    try std.testing.expectEqual(2, node.activations_count);
    try std.testing.expectEqual(14, node.activation);

    // validate activation and time delayed activation
    try std.testing.expectEqual(load_2, node.getActiveOut());
    try std.testing.expectEqual(load, node.getActiveOutTd());

    node.flushback();

    // validate flushback resets node state
    try std.testing.expectEqual(0, node.activations_count);
    try std.testing.expectEqual(0, node.activation);

    // validate activation and time delayed activation
    try std.testing.expectEqual(0, node.getActiveOut());
    try std.testing.expectEqual(0, node.getActiveOutTd());
}

test "NNode.getActiveOut" {
    const allocator = std.testing.allocator;
    const activation: f64 = 1293.98;
    var node = try NNode.init(allocator, 1, .input);
    defer node.deinit(allocator);
    node.activation = activation;

    var out = node.getActiveOut();
    try std.testing.expectEqual(0, out);

    node.activations_count = 1;
    out = node.getActiveOut();
    try std.testing.expectEqual(activation, out);
}

test "NNode.getActiveOutTd" {
    const allocator = std.testing.allocator;
    const activation: f64 = 1293.98;
    var node = try NNode.init(allocator, 1, .input);
    defer node.deinit(allocator);
    node.activation = activation;
    node.activations_count = 1;

    var out = node.getActiveOutTd();
    try std.testing.expectEqual(0, out);

    node.activations_count = 2;
    out = node.getActiveOut();
    try std.testing.expectEqual(activation, out);
}

test "NNode.isSensor" {
    const allocator = std.testing.allocator;
    const test_cases = [_]struct { n_type: NodeNeuronType, is_sensor: bool }{
        .{ .n_type = .input, .is_sensor = true },
        .{ .n_type = .bias, .is_sensor = true },
        .{ .n_type = .hidden, .is_sensor = false },
        .{ .n_type = .output, .is_sensor = false },
    };

    for (test_cases) |case| {
        var node = try NNode.init(allocator, 1, case.n_type);
        defer node.deinit(allocator);
        try std.testing.expectEqual(case.is_sensor, node.isSensor());
    }
}

test "NNode.isNeuron" {
    const allocator = std.testing.allocator;
    const test_cases = [_]struct { n_type: NodeNeuronType, is_neuron: bool }{
        .{ .n_type = .input, .is_neuron = false },
        .{ .n_type = .bias, .is_neuron = false },
        .{ .n_type = .hidden, .is_neuron = true },
        .{ .n_type = .output, .is_neuron = true },
    };

    for (test_cases) |case| {
        var node = try NNode.init(allocator, 1, case.n_type);
        defer node.deinit(allocator);
        try std.testing.expectEqual(case.is_neuron, node.isNeuron());
    }
}

test "NNode.nodeType" {
    const allocator = std.testing.allocator;
    const test_cases = [_]struct { neuron_type: NodeNeuronType, node_type: NodeType }{
        .{ .neuron_type = .input, .node_type = .sensor },
        .{ .neuron_type = .bias, .node_type = .sensor },
        .{ .neuron_type = .hidden, .node_type = .neuron },
        .{ .neuron_type = .output, .node_type = .neuron },
    };

    for (test_cases) |case| {
        var node = try NNode.init(allocator, 1, case.neuron_type);
        defer node.deinit(allocator);
        try std.testing.expectEqual(case.node_type, node.nodeType());
    }
}

// Regression test for audit bug #4: `visited` must be cleared before returning,
// otherwise a node reached first through a short path is skipped on a longer path.
test "NNode.depth revisits shared node on longer path" {
    const allocator = std.testing.allocator;
    const sensor = try NNode.init(allocator, 1, .input);
    defer sensor.deinit(allocator);
    const b = try NNode.init(allocator, 2, .hidden);
    defer b.deinit(allocator);
    const c = try NNode.init(allocator, 3, .hidden);
    defer c.deinit(allocator);
    const out = try NNode.init(allocator, 4, .output);
    defer out.deinit(allocator);

    // B <- S
    const l_bs = try b.addIncoming(allocator, sensor, 1.0);
    defer l_bs.deinit(allocator);
    // short path first: O <- B
    const l_ob = try out.addIncoming(allocator, b, 1.0);
    defer l_ob.deinit(allocator);
    // longer path second: O <- C <- B
    const l_oc = try out.addIncoming(allocator, c, 1.0);
    defer l_oc.deinit(allocator);
    const l_cb = try c.addIncoming(allocator, b, 1.0);
    defer l_cb.deinit(allocator);

    try std.testing.expectEqual(3, try out.depth(0, 0));
    // a second call must give the same result (no stale `visited` flags)
    try std.testing.expectEqual(3, try out.depth(0, 0));
    try std.testing.expect(!out.visited and !b.visited and !c.visited and !sensor.visited);
}

// Regression test for audit bug #4: sensors must not be marked visited,
// otherwise a second path ending at the same sensor is cut short.
test "NNode.depth does not mark sensors visited" {
    const allocator = std.testing.allocator;
    const sensor = try NNode.init(allocator, 1, .input);
    defer sensor.deinit(allocator);
    const hidden = try NNode.init(allocator, 2, .hidden);
    defer hidden.deinit(allocator);
    const out = try NNode.init(allocator, 3, .output);
    defer out.deinit(allocator);

    // O <- S first, then O <- H <- S
    const l_os = try out.addIncoming(allocator, sensor, 1.0);
    defer l_os.deinit(allocator);
    const l_oh = try out.addIncoming(allocator, hidden, 1.0);
    defer l_oh.deinit(allocator);
    const l_hs = try hidden.addIncoming(allocator, sensor, 1.0);
    defer l_hs.deinit(allocator);

    try std.testing.expectEqual(2, try out.depth(0, 0));
    try std.testing.expect(!out.visited and !hidden.visited and !sensor.visited);
}

test "NNode.flushbackCheck" {
    const allocator = std.testing.allocator;
    var node = try NNode.init(allocator, 1, .input);
    defer node.deinit(allocator);
    try node.flushbackCheck();

    node.activation = 1;
    try std.testing.expectError(error.NNodeFlushbackError, node.flushbackCheck());
    node.flushback();

    node.activations_count = 1;
    try std.testing.expectError(error.NNodeFlushbackError, node.flushbackCheck());
    node.flushback();

    node.last_activation = 2;
    try std.testing.expectError(error.NNodeFlushbackError, node.flushbackCheck());
    node.flushback();

    node.last_activation_2 = 3.4;
    try std.testing.expectError(error.NNodeFlushbackError, node.flushbackCheck());
}

test "NNode format" {
    const allocator = std.testing.allocator;
    var node = try NNode.init(allocator, 1, .input);
    defer node.deinit(allocator);
    const out = try std.fmt.allocPrint(allocator, "{f}", .{node.*});
    defer allocator.free(out);
    try std.testing.expect(out.len > 0);
}
