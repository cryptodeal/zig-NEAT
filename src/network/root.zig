const std = @import("std");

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
    /// The node is bias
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

/// Returns neuron node type from its name.
pub fn neuronTypeByName(name: []const u8) NodeNeuronType {
    if (std.mem.eql(u8, name, "HIDN")) {
        return .hidden;
    }

    if (std.mem.eql(u8, name, "INPT")) {
        return .input;
    }

    if (std.mem.eql(u8, name, "OUTP")) {
        return .output;
    }

    if (std.mem.eql(u8, name, "BIAS")) {
        return .bias;
    }
    unreachable;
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
pub fn activateModule(allocator: std.mem.Allocator, module: *NNode) !void {
    var inputs = try allocator.alloc(f64, module.incoming.items.len);
    defer allocator.free(inputs);

    for (module.incoming.items, 0..) |v, i| {
        inputs[i] = v.in_node.?.getActiveOut();
    }

    const outputs = try NodeActivationType.activateModuleByType(inputs, if (module.has_params) module.params else null, module.activation_type);
    if (outputs.len != module.outgoing.items.len) {
        std.log.debug("number of output parameters {d} returned by module activator doesn't match the number of output neurons of the module {d}", .{ outputs.len, module.outgoing.items.len });
        return error.ModuleOutputLenMismatch;
    }

    // set outputs
    for (outputs, 0..) |out, i| {
        module.outgoing.items[i].out_node.?.setActivation(out);
        module.outgoing.items[i].out_node.?.is_active = true;
    }
}

test {
    _ = @import("fast_network.zig");
    _ = @import("link.zig");
    _ = @import("network.zig");
    _ = @import("nnode.zig");
}
