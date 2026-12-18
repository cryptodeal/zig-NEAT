//! Writes a Network graph in the GraphViz DOT format. See the DOT guide: https://www.graphviz.org/pdf/dotguide.pdf. It
//! is written straight to a `std.Io.Writer`, without allocating.

const std = @import("std");
const net_root = @import("../root.zig");

const Network = @import("../network.zig").Network;
const NNode = @import("../nnode.zig").NNode;
const Link = @import("../link.zig").Link;

/// Writes the Network graph to `writer` in the GraphViz DOT format: a `strict digraph` named after the Network, its
/// nodes (control nodes included) in order of id with their neuron type, activation function and any parameters, then
/// its edges in order of source and target id with their weight, whether they are recurrent and any parameters.
///
/// The activation functions are named as in zig-NEAT's other formats (e.g. `sigmoid_steepened`). The nodes and edges
/// are put in order without allocating, by scanning for the next id, so writing takes time quadratic in their number.
// Unlike goNEAT, the activation functions are named as in zig-NEAT's other formats.
pub fn write(net: *const Network, writer: *std.Io.Writer) std.Io.Writer.Error!void {
    try writer.writeAll("strict digraph");
    if (net.name.len > 0) {
        try writer.writeByte(' ');
        try writeId(writer, net.name);
    }
    try writer.writeAll(" {");

    var wrote_node_header = false;
    var prev_id: ?i64 = null;
    while (nextNode(net, prev_id)) |node| : (prev_id = node.id) {
        if (!wrote_node_header) {
            try writer.writeAll("\n// Node definitions.");
            wrote_node_header = true;
        }
        try writer.print("\n{d}", .{node.id});
        try writeNodeAttributes(writer, node);
        try writer.writeByte(';');
    }

    var wrote_edge_header = false;
    prev_id = null;
    while (nextNode(net, prev_id)) |node| : (prev_id = node.id) {
        var prev_target_id: ?i64 = null;
        while (nextTargetId(net, node, prev_target_id)) |target_id| : (prev_target_id = target_id) {
            if (!wrote_edge_header) {
                try writer.writeAll("\n\n// Edge definitions.");
                wrote_edge_header = true;
            }
            try writer.print("\n{d} -> {d}", .{ node.id, target_id });
            if (edgeBetween(net, node.id, target_id)) |link| try writeEdgeAttributes(writer, link);
            try writer.writeByte(';');
        }
    }
    try writer.writeAll("\n}");
}

/// Returns the node with the smallest id greater than `prev_id` (any id when null), control nodes included.
fn nextNode(net: *const Network, prev_id: ?i64) ?*NNode {
    var next: ?*NNode = null;
    for ([_][]*NNode{ net.all_nodes, net.control_nodes }) |nodes| {
        for (nodes) |n| {
            if (prev_id != null and n.id <= prev_id.?) continue;
            if (next == null or n.id < next.?.id) next = n;
        }
    }
    return next;
}

/// Returns the smallest id greater than `prev_id` (any id when null) of the nodes reached directly from `node`: the
/// targets of its outgoing links, and the control nodes it links into.
fn nextTargetId(net: *const Network, node: *const NNode, prev_id: ?i64) ?i64 {
    var next: ?i64 = null;
    for (node.outgoing.items) |link| consider(&next, link.out_node.?.id, prev_id);
    for (net.control_nodes) |cn| {
        for (cn.incoming.items) |link| {
            if (link.in_node.?.id == node.id) {
                consider(&next, cn.id, prev_id);
                break;
            }
        }
    }
    return next;
}

fn consider(next: *?i64, id: i64, prev_id: ?i64) void {
    if (prev_id != null and id <= prev_id.?) return;
    if (next.* == null or id < next.*.?) next.* = id;
}

/// Returns the link from the node with id `source_id` to the node with id `target_id`: a control node's link when
/// either end is a control node, else the target's incoming link from the source or, failing that, the source's
/// outgoing link to the target.
fn edgeBetween(net: *const Network, source_id: i64, target_id: i64) ?*Link {
    var source: ?*NNode = null;
    var target: ?*NNode = null;
    for (net.all_nodes) |n| {
        if (n.id == source_id) source = n;
        if (n.id == target_id) target = n;
        if (source != null and target != null) break;
    }
    if (source == null and target == null) return null;
    if (source == null or target == null) {
        // a control node is on one side of the edge
        const control_id = if (source == null) source_id else target_id;
        const other_id = if (source == null) target_id else source_id;
        for (net.control_nodes) |cn| {
            if (cn.id != control_id) continue;
            for (cn.incoming.items) |link| {
                if (link.in_node.?.id == other_id) return if (source != null) link else null;
            }
            for (cn.outgoing.items) |link| {
                if (link.out_node.?.id == other_id) return if (target != null) link else null;
            }
        }
        return null;
    }
    for (target.?.incoming.items) |link| {
        if (link.in_node.?.id == source_id) return link;
    }
    for (source.?.outgoing.items) |link| {
        if (link.out_node.?.id == target_id) return link;
    }
    return null;
}

/// Writes a node's attributes.
fn writeNodeAttributes(writer: *std.Io.Writer, node: *const NNode) std.Io.Writer.Error!void {
    try writer.writeAll(" [\nneuron_type=");
    try writeId(writer, net_root.neuronTypeName(node.neuron_type));
    try writer.writeAll("\nactivation_type=");
    try writeId(writer, node.activation_type.activationNameByType());
    if (node.has_params and node.params.len > 0) try writeParameters(writer, node.params);
    try writer.writeAll("\n]");
}

/// Writes an edge's attributes.
fn writeEdgeAttributes(writer: *std.Io.Writer, link: *const Link) std.Io.Writer.Error!void {
    // a fixed-point number is always a DOT numeral, so it needs no quotes
    try writer.print(" [\nweight={d:.6}\nrecurrent={s}", .{ link.cxn_weight, if (link.is_recurrent) "true" else "false" });
    if (link.has_params and link.params.len > 0) try writeParameters(writer, link.params);
    try writer.writeAll("\n]");
}

/// Writes the parameters in square brackets, separated by spaces (`[1.5 2]`); the spaces mean it is always quoted.
fn writeParameters(writer: *std.Io.Writer, params: []const f64) std.Io.Writer.Error!void {
    try writer.writeAll("\nparameters=\"[");
    for (params, 0..) |p, i| {
        if (i > 0) try writer.writeByte(' ');
        try writer.print("{d}", .{p});
    }
    try writer.writeAll("]\"");
}

/// Writes a DOT ID, quoting it when it is a DOT keyword or isn't a valid ID as it stands.
fn writeId(writer: *std.Io.Writer, id: []const u8) std.Io.Writer.Error!void {
    if (!isKeyword(id) and isId(id)) return writer.writeAll(id);
    try writer.writeByte('"');
    for (id) |c| {
        switch (c) {
            '"' => try writer.writeAll("\\\""),
            '\\' => try writer.writeAll("\\\\"),
            '\n' => try writer.writeAll("\\n"),
            '\r' => try writer.writeAll("\\r"),
            '\t' => try writer.writeAll("\\t"),
            0...8, 11, 12, 14...31, 127 => try writer.print("\\x{x:0>2}", .{c}),
            else => try writer.writeByte(c),
        }
    }
    try writer.writeByte('"');
}

fn isKeyword(id: []const u8) bool {
    for ([_][]const u8{ "node", "edge", "graph", "digraph", "subgraph", "strict" }) |keyword| {
        if (std.ascii.eqlIgnoreCase(id, keyword)) return true;
    }
    return false;
}

/// Whether `id` is a DOT identifier, numeral, quoted string or HTML string.
fn isId(id: []const u8) bool {
    if (id.len == 0) return false;
    // an identifier: letters (or bytes from \200), digits and underscores, not starting with a digit
    if (!std.ascii.isDigit(id[0])) {
        for (id) |c| {
            if (!(std.ascii.isAlphanumeric(c) or c == '_' or c >= 0o200)) break;
        } else return true;
    }
    if (isNumeral(id)) return true;
    // a double-quoted string or an HTML string
    if (id.len >= 2 and id[0] == '"' and id[id.len - 1] == '"') return isQuoted(id[1 .. id.len - 1]);
    return id.len >= 2 and id[0] == '<' and id[id.len - 1] == '>';
}

/// Whether `id` is a numeral: `[-]?(.[0-9]+|[0-9]+(.[0-9]*)?)`.
fn isNumeral(id: []const u8) bool {
    const digits = if (id[0] == '-') id[1..] else id;
    if (digits.len == 0) return false;
    const dot = std.mem.indexOfScalar(u8, digits, '.');
    const int_part = digits[0 .. dot orelse digits.len];
    const frac_part = if (dot) |d| digits[d + 1 ..] else "";
    for (int_part) |c| if (!std.ascii.isDigit(c)) return false;
    for (frac_part) |c| if (!std.ascii.isDigit(c)) return false;
    // `.` alone or `.` without digits after it and none before it isn't a numeral
    return int_part.len > 0 or frac_part.len > 0;
}

/// Whether the inside of a double-quoted string has no unescaped quotes and only valid escapes.
fn isQuoted(inner: []const u8) bool {
    var i: usize = 0;
    while (i < inner.len) : (i += 1) {
        switch (inner[i]) {
            '"' => return false,
            '\\' => {
                i += 1;
                if (i >= inner.len) return false;
                switch (inner[i]) {
                    '"', '\\', 'n', 't', 'r', 'a', 'b', 'f', 'v', '\'' => {},
                    else => return false,
                }
            },
            else => {},
        }
    }
    return true;
}

// tests

const buildNetwork = @import("../network.zig").buildNetwork;
const buildModularNetwork = @import("../network.zig").buildModularNetwork;

/// The output for `buildNetwork` named "TestNN".
const dot_network =
    \\strict digraph TestNN {
    \\// Node definitions.
    \\1 [
    \\neuron_type=INPT
    \\activation_type=sigmoid_steepened
    \\];
    \\2 [
    \\neuron_type=INPT
    \\activation_type=sigmoid_steepened
    \\];
    \\3 [
    \\neuron_type=BIAS
    \\activation_type=sigmoid_steepened
    \\];
    \\4 [
    \\neuron_type=HIDN
    \\activation_type=sigmoid_steepened
    \\];
    \\5 [
    \\neuron_type=HIDN
    \\activation_type=sigmoid_steepened
    \\];
    \\6 [
    \\neuron_type=HIDN
    \\activation_type=sigmoid_steepened
    \\];
    \\7 [
    \\neuron_type=OUTP
    \\activation_type=sigmoid_steepened
    \\];
    \\8 [
    \\neuron_type=OUTP
    \\activation_type=sigmoid_steepened
    \\];
    \\
    \\// Edge definitions.
    \\1 -> 4 [
    \\weight=15.000000
    \\recurrent=false
    \\];
    \\2 -> 4 [
    \\weight=10.000000
    \\recurrent=false
    \\];
    \\2 -> 5 [
    \\weight=5.000000
    \\recurrent=false
    \\];
    \\3 -> 5 [
    \\weight=1.000000
    \\recurrent=false
    \\];
    \\4 -> 7 [
    \\weight=7.000000
    \\recurrent=false
    \\];
    \\5 -> 6 [
    \\weight=17.000000
    \\recurrent=false
    \\];
    \\6 -> 7 [
    \\weight=4.500000
    \\recurrent=false
    \\];
    \\6 -> 8 [
    \\weight=13.000000
    \\recurrent=false
    \\];
    \\}
;

/// The output for `buildModularNetwork` named "modular net".
const dot_modular =
    \\strict digraph "modular net" {
    \\// Node definitions.
    \\1 [
    \\neuron_type=INPT
    \\activation_type=sigmoid_steepened
    \\];
    \\2 [
    \\neuron_type=INPT
    \\activation_type=sigmoid_steepened
    \\];
    \\3 [
    \\neuron_type=BIAS
    \\activation_type=sigmoid_steepened
    \\];
    \\4 [
    \\neuron_type=HIDN
    \\activation_type=linear
    \\];
    \\5 [
    \\neuron_type=HIDN
    \\activation_type=linear
    \\];
    \\6 [
    \\neuron_type=HIDN
    \\activation_type=multiply_module
    \\];
    \\7 [
    \\neuron_type=HIDN
    \\activation_type=null
    \\];
    \\8 [
    \\neuron_type=OUTP
    \\activation_type=linear
    \\];
    \\9 [
    \\neuron_type=OUTP
    \\activation_type=linear
    \\];
    \\
    \\// Edge definitions.
    \\1 -> 4 [
    \\weight=15.000000
    \\recurrent=false
    \\];
    \\2 -> 5 [
    \\weight=5.000000
    \\recurrent=false
    \\];
    \\3 -> 4 [
    \\weight=10.000000
    \\recurrent=false
    \\];
    \\3 -> 5 [
    \\weight=1.000000
    \\recurrent=false
    \\];
    \\4 -> 6 [
    \\weight=1.000000
    \\recurrent=false
    \\];
    \\5 -> 6 [
    \\weight=1.000000
    \\recurrent=false
    \\];
    \\6 -> 7 [
    \\weight=1.000000
    \\recurrent=false
    \\];
    \\7 -> 8 [
    \\weight=4.500000
    \\recurrent=false
    \\];
    \\7 -> 9 [
    \\weight=13.000000
    \\recurrent=false
    \\];
    \\}
;

/// The output for `buildNetwork` with node 4 and two of its links changed.
const dot_params =
    \\strict digraph {
    \\// Node definitions.
    \\1 [
    \\neuron_type=INPT
    \\activation_type=sigmoid_steepened
    \\];
    \\2 [
    \\neuron_type=INPT
    \\activation_type=sigmoid_steepened
    \\];
    \\3 [
    \\neuron_type=BIAS
    \\activation_type=sigmoid_steepened
    \\];
    \\4 [
    \\neuron_type=HIDN
    \\activation_type=sigmoid_steepened
    \\parameters="[1.5 2]"
    \\];
    \\5 [
    \\neuron_type=HIDN
    \\activation_type=sigmoid_steepened
    \\];
    \\6 [
    \\neuron_type=HIDN
    \\activation_type=sigmoid_steepened
    \\];
    \\7 [
    \\neuron_type=OUTP
    \\activation_type=sigmoid_steepened
    \\];
    \\8 [
    \\neuron_type=OUTP
    \\activation_type=sigmoid_steepened
    \\];
    \\
    \\// Edge definitions.
    \\1 -> 4 [
    \\weight=15.000000
    \\recurrent=false
    \\parameters="[0.25]"
    \\];
    \\2 -> 4 [
    \\weight=-0.123457
    \\recurrent=true
    \\];
    \\2 -> 5 [
    \\weight=5.000000
    \\recurrent=false
    \\];
    \\3 -> 5 [
    \\weight=1.000000
    \\recurrent=false
    \\];
    \\4 -> 7 [
    \\weight=7.000000
    \\recurrent=false
    \\];
    \\5 -> 6 [
    \\weight=17.000000
    \\recurrent=false
    \\];
    \\6 -> 7 [
    \\weight=4.500000
    \\recurrent=false
    \\];
    \\6 -> 8 [
    \\weight=13.000000
    \\recurrent=false
    \\];
    \\}
;

test "Network.dot.write" {
    const allocator = std.testing.allocator;
    const net = try buildNetwork(allocator);
    defer net.deinit(allocator);
    net.name = "TestNN";

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try write(net, &out.writer);
    try std.testing.expectEqualStrings(dot_network, out.written());
}

test "Network.dot.write write error" {
    const allocator = std.testing.allocator;
    const net = try buildNetwork(allocator);
    defer net.deinit(allocator);
    net.name = "TestNN";

    var failing: std.Io.Writer = .failing;
    try std.testing.expectError(error.WriteFailed, write(net, &failing));
}

test "Network.dot.write modular" {
    const allocator = std.testing.allocator;
    const net = try buildModularNetwork(allocator);
    defer net.deinit(allocator);
    net.name = "modular net";

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try write(net, &out.writer);
    try std.testing.expectEqualStrings(dot_modular, out.written());
}

test "Network.dot.write parameters, recurrent link and unnamed network" {
    const allocator = std.testing.allocator;
    const net = try buildNetwork(allocator);
    defer net.deinit(allocator);
    const node = net.all_nodes[3];
    var node_params = [_]f64{ 1.5, 2 };
    node.params = &node_params;
    node.has_params = true;
    var link_params = [_]f64{0.25};
    node.incoming.items[0].params = &link_params;
    node.incoming.items[0].has_params = true;
    node.incoming.items[1].is_recurrent = true;
    node.incoming.items[1].cxn_weight = -0.1234567;
    defer {
        // the parameters are on the stack, so they aren't freed with the network
        node.has_params = false;
        node.incoming.items[0].has_params = false;
    }

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try write(net, &out.writer);
    try std.testing.expectEqualStrings(dot_params, out.written());
}

test "Network.dot.write IDs" {
    var buf: [64]u8 = undefined;
    const cases = [_]struct { id: []const u8, expected: []const u8 }{
        .{ .id = "TestNN", .expected = "TestNN" },
        .{ .id = "_net_2", .expected = "_net_2" },
        .{ .id = "-1.5", .expected = "-1.5" },
        .{ .id = ".5", .expected = ".5" },
        .{ .id = "\"quoted\"", .expected = "\"quoted\"" },
        .{ .id = "<b>html</b>", .expected = "<b>html</b>" },
        .{ .id = "modular net", .expected = "\"modular net\"" },
        .{ .id = "Graph", .expected = "\"Graph\"" },
        .{ .id = "2nd", .expected = "\"2nd\"" },
        .{ .id = "-", .expected = "\"-\"" },
        .{ .id = "a\"b\\c\n", .expected = "\"a\\\"b\\\\c\\n\"" },
        .{ .id = "", .expected = "\"\"" },
    };
    for (cases) |c| {
        var w: std.Io.Writer = .fixed(&buf);
        try writeId(&w, c.id);
        try std.testing.expectEqualStrings(c.expected, w.buffered());
    }
}
