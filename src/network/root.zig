const std = @import("std");
const neat_log = @import("../log.zig");

const NodeActivationType = @import("../math/activations.zig").NodeActivationType;
// exports

/// The Artificial Neural Network implementation (ANN).
pub const Network = @import("network.zig").Network;
/// A Link in the Artificial Neural Network (ANN).
pub const Link = @import("link.zig").Link;
/// A Node in the Artificial Neural Network (ANN).
pub const NNode = @import("nnode.zig").NNode;
/// The standard Solver interface.
pub const Solver = @import("solver.zig");
/// `Solver` implementation optimized for larger Artificial Neural Networks.
pub const FastModularNetworkSolver = @import("fast_network.zig").FastModularNetworkSolver;
/// A link in the `FastModularNetworkSolver` implementation.
pub const FastNetworkLink = @import("fast_network.zig").FastNetworkLink;
/// A Control Node in the `FastModularNetworkSolver` implementation.
pub const FastControlNode = @import("fast_network.zig").FastControlNode;
/// Prints all paths used to find the maximal activation depth of a Network.
pub const printAllActivationDepthPaths = @import("utils.zig").printAllActivationDepthPaths;
/// Prints the given graph paths, one per line.
pub const printPath = @import("utils.zig").printPath;
/// The formats a Network graph can be written in: Cytoscape JSON and GraphViz DOT.
pub const formats = @import("formats/root.zig");

/// NodeType defines the type of NNode to create.
pub const NodeType = enum(u8) {
    /// Neuron type.
    neuron,
    /// Sensor type.
    sensor,
};

/// Returns human-readable NNode type name for given constant value.
pub fn nodeTypeName(node_type: NodeType) []const u8 {
    return switch (node_type) {
        .neuron => "NEURON",
        .sensor => "SENSOR",
    };
}

/// NodeNeuronType defines the type of neuron to create.
pub const NodeNeuronType = enum(u8) {
    /// The node is in hidden layer.
    hidden,
    /// The node is in input layer.
    input,
    /// The node is in output layer.
    output,
    /// The node is a bias node.
    bias,
};

/// Returns human-readable neuron type name for given constant.
pub fn neuronTypeName(neuron_type: NodeNeuronType) []const u8 {
    return switch (neuron_type) {
        .hidden => "HIDN",
        .input => "INPT",
        .output => "OUTP",
        .bias => "BIAS",
    };
}

/// Returns neuron node type from its name. Returns error.UnknownNeuronTypeName
/// for an unknown name.
pub fn neuronTypeByName(name: []const u8) error{UnknownNeuronTypeName}!NodeNeuronType {
    if (std.mem.eql(u8, name, "HIDN")) return .hidden;
    if (std.mem.eql(u8, name, "INPT")) return .input;
    if (std.mem.eql(u8, name, "OUTP")) return .output;
    if (std.mem.eql(u8, name, "BIAS")) return .bias;
    return error.UnknownNeuronTypeName;
}

/// Used to calculate activation for specified neuron node based on it's activation_type
/// field value. Will return error if unsupported activation type requested.
pub fn activateNode(node: *NNode) !void {
    const res = try NodeActivationType.activateByType(node.activation_sum, if (node.has_params) node.params else null, node.activation_type);
    node.setActivation(res);
}

/// Used to activate neuron module presented by provided node. As a result of
/// execution the activation values of all input nodes will be processed by
/// corresponding activation function and corresponding activation values of output
/// nodes will be set. Will panic if unsupported activation type requested.
pub fn activateModule(allocator: std.mem.Allocator, module: *const NNode) !void {
    // modules have few inputs, so they are gathered on the stack unless there are more than fit
    var stack_inputs: [32]f64 = undefined;
    const n_inputs = module.incoming.items.len;
    const inputs = if (n_inputs <= stack_inputs.len) stack_inputs[0..n_inputs] else try allocator.alloc(f64, n_inputs);
    defer if (n_inputs > stack_inputs.len) allocator.free(inputs);

    for (module.incoming.items, 0..) |v, i| {
        inputs[i] = v.in_node.?.getActiveOut();
    }

    const outputs = try NodeActivationType.activateModuleByType(inputs, if (module.has_params) module.params else null, module.activation_type);
    if (outputs.len != module.outgoing.items.len) {
        neat_log.debug("number of output parameters {d} returned by module activator doesn't match the number of output neurons of the module {d}", .{ outputs.len, module.outgoing.items.len });
        return error.ModuleOutputLenMismatch;
    }

    // set outputs
    for (outputs, 0..) |out, i| {
        module.outgoing.items[i].out_node.?.setActivation(out);
        module.outgoing.items[i].out_node.?.is_active = true;
    }
}

test "nodeTypeName" {
    try std.testing.expectEqualStrings("NEURON", nodeTypeName(.neuron));
    try std.testing.expectEqualStrings("SENSOR", nodeTypeName(.sensor));
}

test "neuronTypeName" {
    try std.testing.expectEqualStrings("HIDN", neuronTypeName(.hidden));
    try std.testing.expectEqualStrings("INPT", neuronTypeName(.input));
    try std.testing.expectEqualStrings("OUTP", neuronTypeName(.output));
    try std.testing.expectEqualStrings("BIAS", neuronTypeName(.bias));
}

test "neuronTypeByName" {
    try std.testing.expectEqual(NodeNeuronType.hidden, try neuronTypeByName("HIDN"));
    try std.testing.expectEqual(NodeNeuronType.input, try neuronTypeByName("INPT"));
    try std.testing.expectEqual(NodeNeuronType.output, try neuronTypeByName("OUTP"));
    try std.testing.expectEqual(NodeNeuronType.bias, try neuronTypeByName("BIAS"));
    try std.testing.expectError(error.UnknownNeuronTypeName, neuronTypeByName("UNKNOWN"));
}

test "activateNode" {
    const allocator = std.testing.allocator;
    var node = try NNode.init(allocator, 1, .bias);
    defer node.deinit(allocator);
    try activateNode(node);

    // a module activation type is not a valid neuron activation type
    node.activation_type = .max_module;
    try std.testing.expectError(error.UnknownNodeActivationType, activateNode(node));
}

test "activateModule" {
    const allocator = std.testing.allocator;
    var node = try NNode.init(allocator, 1, .hidden);
    const nodes = [_]*NNode{
        try NNode.init(allocator, 2, .hidden),
        try NNode.init(allocator, 3, .hidden),
        try NNode.init(allocator, 4, .hidden),
        try NNode.init(allocator, 5, .hidden),
    };
    defer {
        for (node.incoming.items) |l| l.deinit(allocator);
        for (node.outgoing.items) |l| l.deinit(allocator);
        node.deinit(allocator);
        for (nodes) |n| n.deinit(allocator);
    }
    node.activation_type = .multiply_module;
    _ = try node.addIncoming(allocator, nodes[0], 1.0);
    _ = try node.addIncoming(allocator, nodes[1], 1.0);
    _ = try node.addOutgoing(allocator, nodes[2], 1.0);

    try activateModule(allocator, node);

    // a neuron activation type is not a valid module activation type
    node.activation_type = .sigmoid_steepened;
    try std.testing.expectError(error.UnknownModuleActivationType, activateModule(allocator, node));

    // add extra outgoing
    _ = try node.addOutgoing(allocator, nodes[3], 1.0);
    node.activation_type = .multiply_module;
    try std.testing.expectError(error.ModuleOutputLenMismatch, activateModule(allocator, node));
}

test {
    _ = @import("fast_network.zig");
    _ = @import("link.zig");
    _ = @import("network.zig");
    _ = @import("nnode.zig");
    _ = @import("utils.zig");
    _ = @import("formats/root.zig");
}
