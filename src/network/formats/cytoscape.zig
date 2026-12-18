//! Writes a Network graph in the Cytoscape JSON format. The output can be loaded into the Cytoscape application
//! (https://cytoscape.org) or the Cytoscape JavaScript library (https://js.cytoscape.org). It is written straight to a
//! `std.Io.Writer`, without allocating.

const std = @import("std");
const net_root = @import("../root.zig");

const Network = @import("../network.zig").Network;
const NNode = @import("../nnode.zig").NNode;
const Link = @import("../link.zig").Link;
const NodeNeuronType = net_root.NodeNeuronType;
const Stringify = std.json.Stringify;

/// A value of a style or layout property.
pub const StyleValue = union(enum) {
    /// A string value.
    string: []const u8,
    /// A number value.
    number: f64,

    /// Writes the value as a JSON string or number (the `std.json` hook).
    pub fn jsonStringify(self: StyleValue, jws: *Stringify) Stringify.Error!void {
        switch (self) {
            .string => |s| try jws.write(s),
            .number => |n| try writeNumber(jws, n),
        }
    }
};

/// A named style or layout property, such as `"shape": "data(shape)"`.
pub const StyleProperty = struct {
    /// The property's name.
    name: []const u8,
    /// The property's value.
    value: StyleValue,
};

/// The style of one kind of graph element, nodes or edges (see https://js.cytoscape.org/#style).
pub const ElementStyle = struct {
    /// Selects the elements to apply the style to, e.g. `node` or `edge`.
    selector: []const u8,
    /// The style properties, written in this order.
    style: []const StyleProperty,

    /// Writes the element style as a JSON object (the `std.json` hook).
    pub fn jsonStringify(self: ElementStyle, jws: *Stringify) Stringify.Error!void {
        try jws.beginObject();
        try jws.objectField("selector");
        try jws.write(self.selector);
        try jws.objectField("style");
        try writeProperties(jws, self.style);
        try jws.endObject();
    }
};

/// The style options added to the graph elements. See
/// https://js.cytoscape.org/#getting-started/specifying-basic-options
pub const CytoscapeStyleOptions = struct {
    /// The styles of the graph elements; omitted from the output when empty.
    style: []const ElementStyle = &.{},
    /// The properties of the layout used to visualize the graph (see https://js.cytoscape.org/#layouts);
    /// omitted from the output when null.
    layout: ?[]const StyleProperty = null,
};

/// The default node style.
pub const default_node_style: ElementStyle = .{ .selector = "node", .style = &.{
    .{ .name = "background-color", .value = .{ .string = "data(background-color)" } },
    .{ .name = "border-color", .value = .{ .string = "data(border-color)" } },
    .{ .name = "border-width", .value = .{ .number = 3 } },
    .{ .name = "label", .value = .{ .string = "data(id)" } },
    .{ .name = "shape", .value = .{ .string = "data(shape)" } },
} };

/// The default edge style.
pub const default_edge_style: ElementStyle = .{ .selector = "edge", .style = &.{
    .{ .name = "curve-style", .value = .{ .string = "bezier" } },
    .{ .name = "line-color", .value = .{ .string = "#CCCCCC" } },
    .{ .name = "target-arrow-color", .value = .{ .string = "#CCCCCC" } },
    .{ .name = "target-arrow-shape", .value = .{ .string = "triangle-backcurve" } },
    .{ .name = "width", .value = .{ .number = 5 } },
} };

/// The default layout.
pub const default_layout: []const StyleProperty = &.{
    .{ .name = "name", .value = .{ .string = "circle" } },
};

/// The default style options, used by `write`.
pub const default_style_options: CytoscapeStyleOptions = .{
    .style = &.{ default_node_style, default_edge_style },
    .layout = default_layout,
};

/// Writes the Network graph to `writer` in the Cytoscape JSON format with the default style options.
pub fn write(net: *const Network, writer: *std.Io.Writer) std.Io.Writer.Error!void {
    return writeWithStyle(net, writer, &default_style_options);
}

/// Writes the Network graph to `writer` in the Cytoscape JSON format with the given style; a null `style` writes no
/// style or layout.
///
/// The nodes are the base nodes, then the control nodes. The edges are each base node's incoming links, then each
/// control node's incoming and outgoing links. The activation functions are named as in zig-NEAT's other formats (e.g.
/// `sigmoid_steepened`).
// Unlike goNEAT, the activation functions are named as in zig-NEAT's other formats.
pub fn writeWithStyle(net: *const Network, writer: *std.Io.Writer, style: ?*const CytoscapeStyleOptions) std.Io.Writer.Error!void {
    var jws: Stringify = .{ .writer = writer };
    try jws.beginObject();

    try jws.objectField("elements");
    try jws.beginObject();
    try jws.objectField("nodes");
    try jws.beginArray();
    for (net.all_nodes) |node| try writeNode(&jws, node, false);
    for (net.control_nodes) |node| try writeNode(&jws, node, true);
    try jws.endArray();
    try jws.objectField("edges");
    try jws.beginArray();
    for (net.all_nodes) |node| {
        for (node.incoming.items) |link| try writeEdge(&jws, link);
    }
    for (net.control_nodes) |node| {
        for (node.incoming.items) |link| try writeEdge(&jws, link);
        for (node.outgoing.items) |link| try writeEdge(&jws, link);
    }
    try jws.endArray();
    try jws.endObject();

    if (style) |s| {
        if (s.layout) |layout| {
            try jws.objectField("layout");
            try writeProperties(&jws, layout);
        }
        if (s.style.len > 0) {
            try jws.objectField("style");
            try jws.write(s.style);
        }
    }
    try jws.endObject();
}

/// Writes a node element; its data fields are sorted by name.
fn writeNode(jws: *Stringify, node: *const NNode, control: bool) Stringify.Error!void {
    try jws.beginObject();
    try jws.objectField("data");
    try jws.beginObject();
    try jws.objectField("activation_function");
    try jws.write(node.activation_type.activationNameByType());
    try jws.objectField("activation_value");
    try writeNumber(jws, node.activation);
    try jws.objectField("background-color");
    try jws.write(nodeBgColor(node, control));
    try jws.objectField("border-color");
    try jws.write(nodeBorderColor(node, control));
    try jws.objectField("control_node");
    try jws.write(control);
    try jws.objectField("id");
    try jws.print("\"{d}\"", .{node.id});
    try jws.objectField("in_connections_count");
    try jws.write(node.incoming.items.len);
    try jws.objectField("neuron_type");
    try jws.write(net_root.neuronTypeName(node.neuron_type));
    try jws.objectField("node_type");
    try jws.write(net_root.nodeTypeName(node.nodeType()));
    try jws.objectField("out_connections_count");
    try jws.write(node.outgoing.items.len);
    try jws.objectField("parent");
    try jws.write("");
    try jws.objectField("shape");
    try jws.write(nodeShape(node, control));
    if (node.trait) |t| {
        try jws.objectField("trait");
        try jws.print("\"{f}\"", .{t.*});
    }
    try jws.endObject();
    try jws.objectField("selectable");
    try jws.write(true);
    try jws.endObject();
}

/// Writes an edge element; its data fields are sorted by name.
fn writeEdge(jws: *Stringify, link: *const Link) Stringify.Error!void {
    const source = link.in_node.?.id;
    const target = link.out_node.?.id;
    try jws.beginObject();
    try jws.objectField("data");
    try jws.beginObject();
    try jws.objectField("id");
    try jws.print("\"{d}-{d}\"", .{ source, target });
    try jws.objectField("recurrent");
    try jws.write(link.is_recurrent);
    try jws.objectField("source");
    try jws.print("\"{d}\"", .{source});
    try jws.objectField("target");
    try jws.print("\"{d}\"", .{target});
    try jws.objectField("time_delayed");
    try jws.write(link.is_time_delayed);
    if (link.trait) |t| {
        try jws.objectField("trait");
        try jws.print("\"{f}\"", .{t.*});
    }
    try jws.objectField("weight");
    try writeNumber(jws, link.cxn_weight);
    try jws.endObject();
    try jws.objectField("selectable");
    try jws.write(true);
    try jws.endObject();
}

/// Writes the properties as a JSON object, in their order.
fn writeProperties(jws: *Stringify, properties: []const StyleProperty) Stringify.Error!void {
    try jws.beginObject();
    for (properties) |p| {
        try jws.objectField(p.name);
        try jws.write(p.value);
    }
    try jws.endObject();
}

/// Writes a number in decimal notation (e.g. `15`, `4.5`), or in exponent notation when it is below 1e-6 or from 1e21
/// on.
fn writeNumber(jws: *Stringify, value: f64) Stringify.Error!void {
    const abs = @abs(value);
    if (abs == 0 or (abs >= 1e-6 and abs < 1e21)) {
        try jws.print("{d}", .{value});
    } else {
        try jws.print("{e}", .{value});
    }
}

const color_control = "#EA1E53";
const color_input = "#339FDC";
const color_output = "#E7298A";
const color_hidden = "#009999";
const color_bias = "#FFCC33";

fn nodeBgColor(node: *const NNode, control: bool) []const u8 {
    if (control) return color_control;
    return switch (node.neuron_type) {
        .input => color_input,
        .output => color_output,
        .hidden => color_hidden,
        .bias => color_bias,
    };
}

const shape_control = "octagon";
const shape_input = "diamond";
const shape_output = "round-rectangle";
const shape_hidden = "hexagon";
const shape_bias = "pentagon";

fn nodeShape(node: *const NNode, control: bool) []const u8 {
    if (control) return shape_control;
    return switch (node.neuron_type) {
        .input => shape_input,
        .output => shape_output,
        .hidden => shape_hidden,
        .bias => shape_bias,
    };
}

const border_color_control = "#AAAAAA";
const border_color_other = "#CCCCCC";

fn nodeBorderColor(_: *const NNode, control: bool) []const u8 {
    return if (control) border_color_control else border_color_other;
}

// tests

const buildNetwork = @import("../network.zig").buildNetwork;
const buildModularNetwork = @import("../network.zig").buildModularNetwork;
const Trait = @import("../../trait.zig").Trait;

const json_default_style =
    \\{"elements":{"nodes":[{"data":{"activation_function":"sigmoid_steepened","activation_value":0,"background-color":"#339FDC","border-color":"#CCCCCC","control_node":false,"id":"1","in_connections_count":0,"neuron_type":"INPT","node_type":"SENSOR","out_connections_count":1,"parent":"","shape":"diamond"},"selectable":true},{"data":{"activation_function":"sigmoid_steepened","activation_value":0,"background-color":"#339FDC","border-color":"#CCCCCC","control_node":false,"id":"2","in_connections_count":0,"neuron_type":"INPT","node_type":"SENSOR","out_connections_count":2,"parent":"","shape":"diamond"},"selectable":true},{"data":{"activation_function":"sigmoid_steepened","activation_value":0,"background-color":"#FFCC33","border-color":"#CCCCCC","control_node":false,"id":"3","in_connections_count":0,"neuron_type":"BIAS","node_type":"SENSOR","out_connections_count":1,"parent":"","shape":"pentagon"},"selectable":true},{"data":{"activation_function":"sigmoid_steepened","activation_value":0,"background-color":"#009999","border-color":"#CCCCCC","control_node":false,"id":"4","in_connections_count":2,"neuron_type":"HIDN","node_type":"NEURON","out_connections_count":1,"parent":"","shape":"hexagon"},"selectable":true},{"data":{"activation_function":"sigmoid_steepened","activation_value":0,"background-color":"#009999","border-color":"#CCCCCC","control_node":false,"id":"5","in_connections_count":2,"neuron_type":"HIDN","node_type":"NEURON","out_connections_count":1,"parent":"","shape":"hexagon"},"selectable":true},{"data":{"activation_function":"sigmoid_steepened","activation_value":0,"background-color":"#009999","border-color":"#CCCCCC","control_node":false,"id":"6","in_connections_count":1,"neuron_type":"HIDN","node_type":"NEURON","out_connections_count":2,"parent":"","shape":"hexagon"},"selectable":true},{"data":{"activation_function":"sigmoid_steepened","activation_value":0,"background-color":"#E7298A","border-color":"#CCCCCC","control_node":false,"id":"7","in_connections_count":2,"neuron_type":"OUTP","node_type":"NEURON","out_connections_count":0,"parent":"","shape":"round-rectangle"},"selectable":true},{"data":{"activation_function":"sigmoid_steepened","activation_value":0,"background-color":"#E7298A","border-color":"#CCCCCC","control_node":false,"id":"8","in_connections_count":1,"neuron_type":"OUTP","node_type":"NEURON","out_connections_count":0,"parent":"","shape":"round-rectangle"},"selectable":true}],"edges":[{"data":{"id":"1-4","recurrent":false,"source":"1","target":"4","time_delayed":false,"weight":15},"selectable":true},{"data":{"id":"2-4","recurrent":false,"source":"2","target":"4","time_delayed":false,"weight":10},"selectable":true},{"data":{"id":"2-5","recurrent":false,"source":"2","target":"5","time_delayed":false,"weight":5},"selectable":true},{"data":{"id":"3-5","recurrent":false,"source":"3","target":"5","time_delayed":false,"weight":1},"selectable":true},{"data":{"id":"5-6","recurrent":false,"source":"5","target":"6","time_delayed":false,"weight":17},"selectable":true},{"data":{"id":"4-7","recurrent":false,"source":"4","target":"7","time_delayed":false,"weight":7},"selectable":true},{"data":{"id":"6-7","recurrent":false,"source":"6","target":"7","time_delayed":false,"weight":4.5},"selectable":true},{"data":{"id":"6-8","recurrent":false,"source":"6","target":"8","time_delayed":false,"weight":13},"selectable":true}]},"layout":{"name":"circle"},"style":[{"selector":"node","style":{"background-color":"data(background-color)","border-color":"data(border-color)","border-width":3,"label":"data(id)","shape":"data(shape)"}},{"selector":"edge","style":{"curve-style":"bezier","line-color":"#CCCCCC","target-arrow-color":"#CCCCCC","target-arrow-shape":"triangle-backcurve","width":5}}]}
;

const json_modular =
    \\{"elements":{"nodes":[{"data":{"activation_function":"sigmoid_steepened","activation_value":0,"background-color":"#339FDC","border-color":"#CCCCCC","control_node":false,"id":"1","in_connections_count":0,"neuron_type":"INPT","node_type":"SENSOR","out_connections_count":1,"parent":"","shape":"diamond"},"selectable":true},{"data":{"activation_function":"sigmoid_steepened","activation_value":0,"background-color":"#339FDC","border-color":"#CCCCCC","control_node":false,"id":"2","in_connections_count":0,"neuron_type":"INPT","node_type":"SENSOR","out_connections_count":1,"parent":"","shape":"diamond"},"selectable":true},{"data":{"activation_function":"sigmoid_steepened","activation_value":0,"background-color":"#FFCC33","border-color":"#CCCCCC","control_node":false,"id":"3","in_connections_count":0,"neuron_type":"BIAS","node_type":"SENSOR","out_connections_count":2,"parent":"","shape":"pentagon"},"selectable":true},{"data":{"activation_function":"linear","activation_value":0,"background-color":"#009999","border-color":"#CCCCCC","control_node":false,"id":"4","in_connections_count":2,"neuron_type":"HIDN","node_type":"NEURON","out_connections_count":0,"parent":"","shape":"hexagon"},"selectable":true},{"data":{"activation_function":"linear","activation_value":0,"background-color":"#009999","border-color":"#CCCCCC","control_node":false,"id":"5","in_connections_count":2,"neuron_type":"HIDN","node_type":"NEURON","out_connections_count":0,"parent":"","shape":"hexagon"},"selectable":true},{"data":{"activation_function":"null","activation_value":0,"background-color":"#009999","border-color":"#CCCCCC","control_node":false,"id":"7","in_connections_count":0,"neuron_type":"HIDN","node_type":"NEURON","out_connections_count":2,"parent":"","shape":"hexagon"},"selectable":true},{"data":{"activation_function":"linear","activation_value":0,"background-color":"#E7298A","border-color":"#CCCCCC","control_node":false,"id":"8","in_connections_count":1,"neuron_type":"OUTP","node_type":"NEURON","out_connections_count":0,"parent":"","shape":"round-rectangle"},"selectable":true},{"data":{"activation_function":"linear","activation_value":0,"background-color":"#E7298A","border-color":"#CCCCCC","control_node":false,"id":"9","in_connections_count":1,"neuron_type":"OUTP","node_type":"NEURON","out_connections_count":0,"parent":"","shape":"round-rectangle"},"selectable":true},{"data":{"activation_function":"multiply_module","activation_value":0,"background-color":"#EA1E53","border-color":"#AAAAAA","control_node":true,"id":"6","in_connections_count":2,"neuron_type":"HIDN","node_type":"NEURON","out_connections_count":1,"parent":"","shape":"octagon"},"selectable":true}],"edges":[{"data":{"id":"1-4","recurrent":false,"source":"1","target":"4","time_delayed":false,"weight":15},"selectable":true},{"data":{"id":"3-4","recurrent":false,"source":"3","target":"4","time_delayed":false,"weight":10},"selectable":true},{"data":{"id":"2-5","recurrent":false,"source":"2","target":"5","time_delayed":false,"weight":5},"selectable":true},{"data":{"id":"3-5","recurrent":false,"source":"3","target":"5","time_delayed":false,"weight":1},"selectable":true},{"data":{"id":"7-8","recurrent":false,"source":"7","target":"8","time_delayed":false,"weight":4.5},"selectable":true},{"data":{"id":"7-9","recurrent":false,"source":"7","target":"9","time_delayed":false,"weight":13},"selectable":true},{"data":{"id":"4-6","recurrent":false,"source":"4","target":"6","time_delayed":false,"weight":1},"selectable":true},{"data":{"id":"5-6","recurrent":false,"source":"5","target":"6","time_delayed":false,"weight":1},"selectable":true},{"data":{"id":"6-7","recurrent":false,"source":"6","target":"7","time_delayed":false,"weight":1},"selectable":true}]},"layout":{"name":"circle"},"style":[{"selector":"node","style":{"background-color":"data(background-color)","border-color":"data(border-color)","border-width":3,"label":"data(id)","shape":"data(shape)"}},{"selector":"edge","style":{"curve-style":"bezier","line-color":"#CCCCCC","target-arrow-color":"#CCCCCC","target-arrow-shape":"triangle-backcurve","width":5}}]}
;

test "Network.cytoscape.write" {
    const allocator = std.testing.allocator;
    const net = try buildNetwork(allocator);
    defer net.deinit(allocator);

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try write(net, &out.writer);
    try std.testing.expectEqualStrings(json_default_style, out.written());
}

test "Network.cytoscape.writeWithStyle" {
    const allocator = std.testing.allocator;
    const net = try buildNetwork(allocator);
    defer net.deinit(allocator);

    const style: CytoscapeStyleOptions = .{
        .style = &.{ default_node_style, default_edge_style },
        .layout = default_layout,
    };
    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try writeWithStyle(net, &out.writer, &style);
    try std.testing.expectEqualStrings(json_default_style, out.written());

    // without a style, only the elements are written
    var no_style: std.Io.Writer.Allocating = .init(allocator);
    defer no_style.deinit();
    try writeWithStyle(net, &no_style.writer, null);
    const elements_end = std.mem.indexOf(u8, json_default_style, ",\"layout\"").?;
    try std.testing.expectEqualStrings(json_default_style[0..elements_end], no_style.written()[0 .. no_style.written().len - 1]);
    try std.testing.expect(std.mem.endsWith(u8, no_style.written(), "}}"));
}

test "Network.cytoscape.write modular" {
    const allocator = std.testing.allocator;
    const net = try buildModularNetwork(allocator);
    defer net.deinit(allocator);

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try write(net, &out.writer);
    try std.testing.expectEqualStrings(json_modular, out.written());
}

test "Network.cytoscape.write write error" {
    const allocator = std.testing.allocator;
    const net = try buildNetwork(allocator);
    defer net.deinit(allocator);

    var failing: std.Io.Writer = .failing;
    try std.testing.expectError(error.WriteFailed, write(net, &failing));
}

test "Network.cytoscape.write node shape" {
    const allocator = std.testing.allocator;
    var node = try NNode.init(allocator, 1, .input);
    defer node.deinit(allocator);

    const test_cases = [_]struct { neuron_type: NodeNeuronType, control: bool, shape: []const u8 }{
        .{ .neuron_type = .input, .control = true, .shape = shape_control },
        .{ .neuron_type = .input, .control = false, .shape = shape_input },
        .{ .neuron_type = .hidden, .control = false, .shape = shape_hidden },
        .{ .neuron_type = .bias, .control = false, .shape = shape_bias },
        .{ .neuron_type = .output, .control = false, .shape = shape_output },
    };
    for (test_cases) |tc| {
        node.neuron_type = tc.neuron_type;
        try std.testing.expectEqualStrings(tc.shape, nodeShape(node, tc.control));
    }
}

test "Network.cytoscape.write node background color" {
    const allocator = std.testing.allocator;
    var node = try NNode.init(allocator, 1, .input);
    defer node.deinit(allocator);

    const test_cases = [_]struct { neuron_type: NodeNeuronType, control: bool, color: []const u8 }{
        .{ .neuron_type = .input, .control = true, .color = color_control },
        .{ .neuron_type = .input, .control = false, .color = color_input },
        .{ .neuron_type = .hidden, .control = false, .color = color_hidden },
        .{ .neuron_type = .bias, .control = false, .color = color_bias },
        .{ .neuron_type = .output, .control = false, .color = color_output },
    };
    for (test_cases) |tc| {
        node.neuron_type = tc.neuron_type;
        try std.testing.expectEqualStrings(tc.color, nodeBgColor(node, tc.control));
    }
}

test "Network.cytoscape.write node border color" {
    const allocator = std.testing.allocator;
    var node = try NNode.init(allocator, 1, .input);
    defer node.deinit(allocator);

    try std.testing.expectEqualStrings(border_color_control, nodeBorderColor(node, true));
    try std.testing.expectEqualStrings(border_color_other, nodeBorderColor(node, false));
}

test "Network.cytoscape.write node" {
    const allocator = std.testing.allocator;
    var node = try NNode.init(allocator, 1, .input);
    defer node.deinit(allocator);
    var t = try Trait.init(allocator, 2);
    defer t.deinit(allocator);
    t.id = 1;
    t.params[0] = 0.5;
    t.params[1] = 0;
    node.trait = t;
    node.activation_type = .sigmoid_approximation;

    const expected = [_][]const u8{
        \\{"data":{"activation_function":"sigmoid_approximation","activation_value":0,"background-color":"#339FDC","border-color":"#CCCCCC","control_node":false,"id":"1","in_connections_count":0,"neuron_type":"INPT","node_type":"SENSOR","out_connections_count":0,"parent":"","shape":"diamond","trait":"Trait #1 ( 0.5 0 )"},"selectable":true}
        ,
        \\{"data":{"activation_function":"sigmoid_approximation","activation_value":0,"background-color":"#EA1E53","border-color":"#AAAAAA","control_node":true,"id":"1","in_connections_count":0,"neuron_type":"INPT","node_type":"SENSOR","out_connections_count":0,"parent":"","shape":"octagon","trait":"Trait #1 ( 0.5 0 )"},"selectable":true}
        ,
    };
    for (expected, [_]bool{ false, true }) |exp, control| {
        var out: std.Io.Writer.Allocating = .init(allocator);
        defer out.deinit();
        var jws: Stringify = .{ .writer = &out.writer };
        try writeNode(&jws, node, control);
        try std.testing.expectEqualStrings(exp, out.written());
    }
}

test "Network.cytoscape.write edge with trait" {
    const allocator = std.testing.allocator;
    var in_node = try NNode.init(allocator, 1, .input);
    defer in_node.deinit(allocator);
    var out_node = try NNode.init(allocator, 2, .output);
    defer out_node.deinit(allocator);
    var t = try Trait.init(allocator, 1);
    defer t.deinit(allocator);
    t.id = 3;
    t.params[0] = 0.25;
    var link = try Link.initWithTrait(allocator, t, 1.5, in_node, out_node, true);
    defer link.deinit(allocator);

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    var jws: Stringify = .{ .writer = &out.writer };
    try writeEdge(&jws, link);
    try std.testing.expectEqualStrings(
        \\{"data":{"id":"1-2","recurrent":true,"source":"1","target":"2","time_delayed":false,"trait":"Trait #3 ( 0.25 )","weight":1.5},"selectable":true}
    , out.written());
}

test "Network.cytoscape.write numbers" {
    var buf: [64]u8 = undefined;
    const cases = [_]struct { value: f64, expected: []const u8 }{
        .{ .value = 0, .expected = "0" },
        .{ .value = 15, .expected = "15" },
        .{ .value = -4.5, .expected = "-4.5" },
        .{ .value = 0.000001, .expected = "0.000001" },
    };
    for (cases) |c| {
        var w: std.Io.Writer = .fixed(&buf);
        var jws: Stringify = .{ .writer = &w };
        try writeNumber(&jws, c.value);
        try std.testing.expectEqualStrings(c.expected, w.buffered());
    }
    // exponent notation outside of [1e-6, 1e21)
    for ([_]f64{ 1e-7, 1e21 }) |v| {
        var w: std.Io.Writer = .fixed(&buf);
        var jws: Stringify = .{ .writer = &w };
        try writeNumber(&jws, v);
        try std.testing.expect(std.mem.indexOfScalar(u8, w.buffered(), 'e') != null);
        try std.testing.expectEqual(v, try std.fmt.parseFloat(f64, w.buffered()));
    }
}
