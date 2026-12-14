const std = @import("std");

const traitWithId = @import("../genetics/root.zig").traitWithId;
const nodeTypeName = @import("root.zig").nodeTypeName;
const neuronTypeName = @import("root.zig").neuronTypeName;
const NodeNeuronType = @import("root.zig").NodeNeuronType;
const NodeActivationType = @import("../math/activations.zig").NodeActivationType;
const NodeType = @import("root.zig").NodeType;
const Link = @import("link.zig").Link;
const Trait = @import("../trait.zig").Trait;

pub const Serialized = struct {
    id: i64,
    trait_id: ?i64,
    neuron_type: NodeNeuronType,
    activation: NodeActivationType,
};

/// NNode is either a NEURON or a SENSOR. If it's a sensor, it can be loaded with a value for output.
/// If it's a neuron, it has a list of its incoming input signals ([]*Link is used).
/// Use an activation count to avoid flushing.
pub const NNode = struct {
    /// The node id.
    id: i64 = 0,
    /// The type of node activation function.
    activation_type: NodeActivationType,
    /// The neuron type for this node.
    neuron_type: NodeNeuronType,
    /// The node's activation value.
    activation: f64 = 0,
    /// The number of activations for this node.
    activations_count: i32 = 0,
    /// The activation sum.
    activation_sum: f64 = 0,

    /// List of all incoming connections.
    incoming: std.ArrayList(*Link),
    /// List of all outgoing connections.
    outgoing: std.ArrayList(*Link),
    /// The trait linked to node.
    trait: ?*Trait = null,
    /// Used for Gene decoding by referencing analogue to this node in Organism phenotype.
    phenotype_analogue: *NNode = undefined,
    /// The flag used for loop detection.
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

    /// Initializes a new NNode with default values.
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

    /// Initializes a new NNode from JSON (used when reading Genome from file).
    pub fn fromJson(allocator: std.mem.Allocator, value: Serialized, traits: []*Trait) !*NNode {
        var node = try NNode.rawInit(allocator);
        node.id = value.id;
        node.neuron_type = value.neuron_type;
        node.activation_type = value.activation;
        const trait = traitWithId(if (value.trait_id == null) 0 else value.trait_id.?, traits);
        if (trait != null) node.trait = trait.?;
        return node;
    }

    /// Initializes a new NNode with specified Id and neuron type.
    pub fn init(allocator: std.mem.Allocator, node_id: i64, neuron_type: NodeNeuronType) !*NNode {
        var node = try NNode.rawInit(allocator);
        node.id = node_id;
        node.neuron_type = neuron_type;
        return node;
    }

    /// Initializes a new NNode from an existing NNode with given trait for Genome purposes.
    pub fn initCopy(allocator: std.mem.Allocator, n: *NNode, t: ?*Trait) !*NNode {
        var node = try NNode.rawInit(allocator);
        node.id = n.id;
        node.neuron_type = n.neuron_type;
        node.activation_type = n.activation_type;
        node.trait = t;
        return node;
    }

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

    /// Initializes a new NNode from file (used when reading Genome from plain text file).
    pub fn readFromFile(allocator: std.mem.Allocator, data: []const u8, traits: []*Trait) !*NNode {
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

    /// Frees all associated memory.
    pub fn deinit(self: *NNode, allocator: std.mem.Allocator) void {
        self.incoming.deinit(allocator);
        self.outgoing.deinit(allocator);
        allocator.destroy(self);
    }

    /// Set new activation value for this NNode.
    pub fn setActivation(self: *NNode, input: f64) void {
        self.saveActivations();
        self.activation = input;
        self.activations_count += 1;
    }

    /// Saves NNode's current activations for potential time delayed connections.
    pub fn saveActivations(self: *NNode) void {
        self.last_activation_2 = self.last_activation;
        self.last_activation = self.activation;
    }

    /// Returns activation for a current step.
    pub fn getActiveOut(self: *NNode) f64 {
        if (self.activations_count > 0) {
            return self.activation;
        } else {
            return 0;
        }
    }

    /// Returns activation from PREVIOUS time step.
    pub fn getActiveOutTd(self: *NNode) f64 {
        if (self.activations_count > 1) {
            return self.last_activation;
        } else {
            return 0;
        }
    }

    /// Tests equality of NNode against another NNode.
    pub fn isEql(self: *NNode, n: *NNode) bool {
        // check for equality of primitive types
        if (self.id != n.id or self.activation_type != n.activation_type or self.neuron_type != n.neuron_type or self.activation != n.activation or self.activation_sum != n.activation_sum or self.activations_count != n.activations_count or self.visited != n.visited or self.has_params != n.has_params or self.last_activation != n.last_activation or self.last_activation_2 != n.last_activation_2 or self.is_active != n.is_active) {
            return false;
        }

        // validate trait equality
        if ((self.trait != null and n.trait == null) or (self.trait == null and n.trait != null)) {
            return false;
        } else if (self.trait != null and n.trait != null) {
            if (!self.trait.?.isEql(n.trait.?)) {
                return false;
            }
        }
        // validate params
        if (self.has_params != n.has_params) {
            return false;
        } else if (self.has_params and n.has_params and !std.mem.eql(f64, self.params, n.params)) {
            return false;
        }
        // check incoming links
        if (self.incoming.items.len != n.incoming.items.len) {
            return false;
        }
        for (self.incoming.items, 0..) |l, i| {
            if (!l.isEql(n.incoming.items[i])) {
                return false;
            }
        }
        // check outgoing links
        if (self.outgoing.items.len != n.outgoing.items.len) {
            return false;
        }
        for (self.outgoing.items, 0..) |l, i| {
            // TODO: validate more than just the link id???
            if (!l.isEql(n.outgoing.items[i])) {
                return false;
            }
        }

        return true;
    }

    /// Returns true if this node is SENSOR.
    pub fn isSensor(self: *const NNode) bool {
        return self.neuron_type == .input or self.neuron_type == .bias;
    }

    /// Returns true if this node is NEURON.
    pub fn isNeuron(self: *NNode) bool {
        return self.neuron_type == .hidden or self.neuron_type == .output;
    }

    /// If the node is a SENSOR, returns TRUE and loads the value.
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

    /// Adds a non-recurrent outgoing link to this NNode. Should be used with caution because this doesn't
    /// create full duplex link needed for proper network activation. This method is only intended for
    /// linking the control nodes. For all other needs use `connectFrom` which properly creates all needed links.
    pub fn addOutgoing(self: *NNode, allocator: std.mem.Allocator, out: *NNode, weight: f64) !*Link {
        const new_link = try Link.init(allocator, weight, self, out, false);
        try self.outgoing.append(allocator, new_link);
        return new_link;
    }

    /// Adds a non-recurrent incoming link to this NNode. Should be used with caution because this doesn't
    /// create full duplex link needed for proper network activation. This method only intended for
    /// linking the control nodes. For all other needs use `connectFrom` which properly creates all needed links.
    pub fn addIncoming(self: *NNode, allocator: std.mem.Allocator, in: *NNode, weight: f64) !*Link {
        const new_link = try Link.init(allocator, weight, in, self, false);
        try self.incoming.append(allocator, new_link);
        return new_link;
    }

    /// Used to create a Link between two NNodes. The incoming links of current NNode and outgoing
    /// links of `in` NNode would be updated to have reference to the new Link.
    pub fn connectFrom(self: *NNode, allocator: std.mem.Allocator, in: *NNode, weight: f64) !*Link {
        const new_link = try Link.init(allocator, weight, in, self, false);
        try self.incoming.append(allocator, new_link);
        try in.outgoing.append(allocator, new_link);
        return new_link;
    }

    /// Recursively deactivate backwards through the Network.
    pub fn flushback(self: *NNode) void {
        self.activations_count = 0;
        self.activation = 0;
        self.last_activation = 0;
        self.last_activation_2 = 0;
        self.is_active = false;
        self.visited = false;
    }

    /// Used to verify flushing for debugging.
    pub fn flushbackCheck(self: *NNode) !void {
        if (self.activations_count > 0) {
            std.log.debug("NNODE: {f} has activation count {d}", .{ self, self.activations_count });
            return error.NNodeFlushbackError;
        }
        if (self.activation > 0) {
            std.log.debug("NNODE: {f} has activation {d}", .{ self, self.activation });
            return error.NNodeFlushbackError;
        }
        if (self.last_activation > 0) {
            std.log.debug("NNODE: {f} has last_activation {d}", .{ self, self.last_activation });
            return error.NNodeFlushbackError;
        }
        if (self.last_activation_2 > 0) {
            std.log.debug("NNODE: {f} has last_activation_2 {d}", .{ self, self.last_activation_2 });
            return error.NNodeFlushbackError;
        }
    }

    /// Find the greatest depth starting from this neuron at depth d. If max_depth > 0 it
    /// can be used to stop early in case if very deep network detected.
    pub fn depth(self: *NNode, d: i64, max_depth: i64) !i64 {
        if (max_depth > 0 and d > max_depth) {
            return error.MaximalNetDepthExceeded;
        }
        if (self.isSensor()) {
            return d;
        }
        self.visited = true;
        var max: i64 = d;
        for (self.incoming.items) |l| {
            if (l.in_node.?.visited) {
                continue;
            }
            const curr_depth = try l.in_node.?.depth(d + 1, max_depth);
            if (curr_depth > max) {
                max = curr_depth;
            }
        }
        self.visited = false;
        return max;
    }

    /// Convenient method to check Network's node type (SENSOR, NEURON).
    pub fn nodeType(self: *const NNode) NodeType {
        if (self.isSensor()) {
            return .sensor;
        }
        return .neuron;
    }

    /// Formats NNode for printing to writer.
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

test "NNode `init`" {
    const allocator = std.testing.allocator;
    var node = try NNode.rawInit(allocator);
    defer node.deinit(allocator);
    try std.testing.expectEqual(NodeActivationType.sigmoid_steepened, node.activation_type);
    try std.testing.expectEqual(NodeNeuronType.hidden, node.neuron_type);
}

test "NNode `new_NNode`" {
    const allocator = std.testing.allocator;
    var node = try NNode.init(allocator, 1, .input);
    defer node.deinit(allocator);

    try std.testing.expectEqual(@as(i64, 1), node.id);
    try std.testing.expectEqual(NodeActivationType.sigmoid_steepened, node.activation_type);
    try std.testing.expectEqual(NodeNeuronType.input, node.neuron_type);
}

test "NNode `new_NNode_copy`" {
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

test "NNode `sensorLoad`" {
    const allocator = std.testing.allocator;
    var node = try NNode.init(allocator, 1, .input);
    defer node.deinit(allocator);

    const load: f64 = 21;
    var res = node.sensorLoad(load);
    try std.testing.expect(res);
    try std.testing.expectEqual(@as(i32, 1), node.activations_count);
    try std.testing.expectEqual(node.activation, load);
    try std.testing.expectEqual(node.getActiveOut(), load);

    const load_2: f64 = 36;
    res = node.sensorLoad(load_2);
    try std.testing.expect(res);
    try std.testing.expectEqual(@as(i32, 2), node.activations_count);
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

test "NNode `addIncoming`" {
    const allocator = std.testing.allocator;
    var node = try NNode.init(allocator, 1, .input);
    defer node.deinit(allocator);
    var node_2 = try NNode.init(allocator, 2, .hidden);
    defer node_2.deinit(allocator);
    const weight: f64 = 1.5;

    _ = try node_2.addIncoming(allocator, node, weight);

    try std.testing.expectEqual(@as(usize, 1), node_2.incoming.items.len);
    try std.testing.expectEqual(@as(usize, 0), node.outgoing.items.len);

    var link = node_2.incoming.items[0];
    defer link.deinit(allocator);

    try std.testing.expectEqual(weight, link.cxn_weight);
    try std.testing.expectEqual(node, link.in_node.?);
    try std.testing.expectEqual(node_2, link.out_node.?);
}

test "NNode `addOutgoing`" {
    const allocator = std.testing.allocator;
    var node = try NNode.init(allocator, 1, .input);
    defer node.deinit(allocator);
    var node_2 = try NNode.init(allocator, 2, .hidden);
    defer node_2.deinit(allocator);
    const weight: f64 = 1.5;

    _ = try node.addOutgoing(allocator, node_2, weight);

    try std.testing.expectEqual(@as(usize, 1), node.outgoing.items.len);
    try std.testing.expectEqual(@as(usize, 0), node_2.incoming.items.len);

    var link = node.outgoing.items[0];
    defer link.deinit(allocator);

    try std.testing.expectEqual(weight, link.cxn_weight);
    try std.testing.expectEqual(node, link.in_node.?);
    try std.testing.expectEqual(node_2, link.out_node.?);
}

test "NNode `connectFrom`" {
    const allocator = std.testing.allocator;
    var node = try NNode.init(allocator, 1, .input);
    defer node.deinit(allocator);
    var node_2 = try NNode.init(allocator, 2, .hidden);
    defer node_2.deinit(allocator);

    const weight: f64 = 1.5;

    _ = try node_2.connectFrom(allocator, node, weight);

    try std.testing.expectEqual(@as(usize, 1), node_2.incoming.items.len);
    try std.testing.expectEqual(@as(usize, 1), node.outgoing.items.len);

    var link = node_2.incoming.items[0];
    defer link.deinit(allocator);

    try std.testing.expectEqual(weight, link.cxn_weight);
    try std.testing.expectEqual(node, link.in_node.?);
    try std.testing.expectEqual(node_2, link.out_node.?);
    try std.testing.expectEqual(link, node.outgoing.items[0]);
}

test "NNode `depth`" {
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
    try std.testing.expectEqual(@as(i64, 2), depth);
}

test "NNode `depth` with loop" {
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
    try std.testing.expectEqual(@as(i64, 2), depth);
}

test "NNode `depth` with max depth" {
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

test "NNode `flushback`" {
    const allocator = std.testing.allocator;
    var node = try NNode.init(allocator, 1, .input);
    defer node.deinit(allocator);

    const load: f64 = 34;
    const load_2: f64 = 14;

    _ = node.sensorLoad(load);
    _ = node.sensorLoad(load_2);

    // validate node state is updated
    try std.testing.expectEqual(@as(i32, 2), node.activations_count);
    try std.testing.expectEqual(@as(f64, 14.0), node.activation);

    // validate activation and time delayed activation
    try std.testing.expectEqual(@as(f64, load_2), node.getActiveOut());
    try std.testing.expectEqual(load, node.getActiveOutTd());

    node.flushback();

    // validate flushback resets node state
    try std.testing.expectEqual(@as(i32, 0), node.activations_count);
    try std.testing.expectEqual(@as(f64, 0), node.activation);

    // validate activation and time delayed activation
    try std.testing.expectEqual(@as(f64, 0), node.getActiveOut());
    try std.testing.expectEqual(@as(f64, 0), node.getActiveOutTd());
}

test "NNode `getActiveOut`" {
    const allocator = std.testing.allocator;
    const activation: f64 = 1293.98;
    var node = try NNode.init(allocator, 1, .input);
    defer node.deinit(allocator);
    node.activation = activation;

    var out = node.getActiveOut();
    try std.testing.expectEqual(@as(f64, 0), out);

    node.activations_count = 1;
    out = node.getActiveOut();
    try std.testing.expectEqual(activation, out);
}

test "NNode `getActiveOutTd`" {
    const allocator = std.testing.allocator;
    const activation: f64 = 1293.98;
    var node = try NNode.init(allocator, 1, .input);
    defer node.deinit(allocator);
    node.activation = activation;
    node.activations_count = 1;

    var out = node.getActiveOutTd();
    try std.testing.expectEqual(@as(f64, 0), out);

    node.activations_count = 2;
    out = node.getActiveOut();
    try std.testing.expectEqual(activation, out);
}

test "NNode `isSensor`" {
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

test "NNode `isNeuron`" {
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

// TODO: test "NNode `flushbackCheck`" {}

test "NNode node type" {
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

// TODO: test "NNode" print debug {}

// TODO: test "NNode string" {}

// Regression test for audit bug #4: `visited` must be cleared before returning,
// otherwise a node reached first through a short path is skipped on a longer path.
test "NNode `depth` revisits shared node on longer path" {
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

    try std.testing.expectEqual(@as(i64, 3), try out.depth(0, 0));
    // a second call must give the same result (no stale `visited` flags)
    try std.testing.expectEqual(@as(i64, 3), try out.depth(0, 0));
    try std.testing.expect(!out.visited and !b.visited and !c.visited and !sensor.visited);
}

// Regression test for audit bug #4: sensors must not be marked visited,
// otherwise a second path ending at the same sensor is cut short.
test "NNode `depth` does not mark sensors visited" {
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

    try std.testing.expectEqual(@as(i64, 2), try out.depth(0, 0));
    try std.testing.expect(!out.visited and !hidden.visited and !sensor.visited);
}

test "NNode `flushbackCheck`" {
    const allocator = std.testing.allocator;
    var node = try NNode.init(allocator, 1, .input);
    defer node.deinit(allocator);
    try node.flushbackCheck();

    node.activation = 1.0;
    try std.testing.expectError(error.NNodeFlushbackError, node.flushbackCheck());
    node.flushback();

    node.activations_count = 1;
    try std.testing.expectError(error.NNodeFlushbackError, node.flushbackCheck());
    node.flushback();

    node.last_activation = 2.0;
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
