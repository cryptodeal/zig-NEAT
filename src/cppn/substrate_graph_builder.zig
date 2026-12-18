//! Graph builders collecting the nodes and edges of the network solvers created from substrates.

const std = @import("std");
const neat_log = @import("../log.zig");

const NodeNeuronType = @import("../network/root.zig").NodeNeuronType;
const neuronTypeName = @import("../network/root.zig").neuronTypeName;
const neuronTypeByName = @import("../network/root.zig").neuronTypeByName;
const NodeActivationType = @import("../math/activations.zig").NodeActivationType;
const PointF = @import("quad_tree.zig").PointF;

/// The graph builder interface: builds weighted directed graphs representing substrate networks. Pass one to
/// `Substrate.createNetworkSolver` or `EvolvableSubstrate.createNetworkSolver` to collect the nodes and edges of the
/// created solver.
pub const SubstrateGraphBuilder = struct {
    /// The type erased pointer to the builder implementation.
    ptr: *anyopaque,
    /// The builder implementation's functions.
    vtable: *const VTable,

    /// The functions a graph builder implements; see the methods of `SubstrateGraphBuilder` that call them.
    pub const VTable = struct {
        /// Adds a node to the graph.
        addNode: *const fn (*anyopaque, allocator: std.mem.Allocator, node_id: usize, neuron_type: NodeNeuronType, activation: NodeActivationType, position: PointF) anyerror!void,
        /// Adds a weighted edge between two nodes of the graph.
        addWeightedEdge: *const fn (*anyopaque, allocator: std.mem.Allocator, source_id: usize, target_id: usize, weight: f64) anyerror!void,
        /// Returns the number of nodes in the graph.
        nodesCount: *const fn (*anyopaque) usize,
        /// Returns the number of edges in the graph.
        edgesCount: *const fn (*anyopaque) usize,
        /// Writes the graph to the writer.
        write: *const fn (*anyopaque, writer: *std.Io.Writer) std.Io.Writer.Error!void,
        /// Replaces the graph with the one read from the reader.
        read: *const fn (*anyopaque, allocator: std.mem.Allocator, reader: *std.Io.Reader) anyerror!void,
        /// Frees the builder and all associated memory.
        deinit: *const fn (*anyopaque, allocator: std.mem.Allocator) void,
    };

    /// Initializes the interface from a pointer to an implementation, which must have the methods of `VTable`.
    pub fn init(builder: anytype) SubstrateGraphBuilder {
        const Ptr = @TypeOf(builder);
        const PtrInfo = @typeInfo(Ptr);
        std.debug.assert(PtrInfo == .pointer); // Must be a pointer
        std.debug.assert(PtrInfo.pointer.size == .one); // Must be a single-item pointer
        std.debug.assert(@typeInfo(PtrInfo.pointer.child) == .@"struct"); // Must point to a struct
        const impl = struct {
            fn addNode(ctx: *anyopaque, allocator: std.mem.Allocator, node_id: usize, neuron_type: NodeNeuronType, activation: NodeActivationType, position: PointF) anyerror!void {
                const self: Ptr = @ptrCast(@alignCast(ctx));
                return self.addNode(allocator, node_id, neuron_type, activation, position);
            }
            fn addWeightedEdge(ctx: *anyopaque, allocator: std.mem.Allocator, source_id: usize, target_id: usize, weight: f64) anyerror!void {
                const self: Ptr = @ptrCast(@alignCast(ctx));
                return self.addWeightedEdge(allocator, source_id, target_id, weight);
            }
            fn nodesCount(ctx: *anyopaque) usize {
                const self: Ptr = @ptrCast(@alignCast(ctx));
                return self.nodesCount();
            }
            fn edgesCount(ctx: *anyopaque) usize {
                const self: Ptr = @ptrCast(@alignCast(ctx));
                return self.edgesCount();
            }
            fn write(ctx: *anyopaque, writer: *std.Io.Writer) std.Io.Writer.Error!void {
                const self: Ptr = @ptrCast(@alignCast(ctx));
                return self.write(writer);
            }
            fn read(ctx: *anyopaque, allocator: std.mem.Allocator, reader: *std.Io.Reader) anyerror!void {
                const self: Ptr = @ptrCast(@alignCast(ctx));
                return self.read(allocator, reader);
            }
            fn deinit(ctx: *anyopaque, allocator: std.mem.Allocator) void {
                const self: Ptr = @ptrCast(@alignCast(ctx));
                self.deinit(allocator);
            }
        };
        return .{
            .ptr = builder,
            .vtable = &.{
                .addNode = impl.addNode,
                .addWeightedEdge = impl.addWeightedEdge,
                .nodesCount = impl.nodesCount,
                .edgesCount = impl.edgesCount,
                .write = impl.write,
                .read = impl.read,
                .deinit = impl.deinit,
            },
        };
    }

    /// Adds the node with the given id, neuron type, activation and position to the graph.
    pub fn addNode(self: SubstrateGraphBuilder, allocator: std.mem.Allocator, node_id: usize, neuron_type: NodeNeuronType, activation: NodeActivationType, position: PointF) !void {
        return self.vtable.addNode(self.ptr, allocator, node_id, neuron_type, activation, position);
    }

    /// Adds a weighted edge between two nodes of the graph.
    pub fn addWeightedEdge(self: SubstrateGraphBuilder, allocator: std.mem.Allocator, source_id: usize, target_id: usize, weight: f64) !void {
        return self.vtable.addWeightedEdge(self.ptr, allocator, source_id, target_id, weight);
    }

    /// Returns the number of nodes in the graph.
    pub fn nodesCount(self: SubstrateGraphBuilder) usize {
        return self.vtable.nodesCount(self.ptr);
    }

    /// Returns the number of edges in the graph.
    pub fn edgesCount(self: SubstrateGraphBuilder) usize {
        return self.vtable.edgesCount(self.ptr);
    }

    /// Writes the graph to the writer.
    pub fn write(self: SubstrateGraphBuilder, writer: *std.Io.Writer) std.Io.Writer.Error!void {
        return self.vtable.write(self.ptr, writer);
    }

    /// Replaces the graph with the one read from the reader.
    pub fn read(self: SubstrateGraphBuilder, allocator: std.mem.Allocator, reader: *std.Io.Reader) !void {
        return self.vtable.read(self.ptr, allocator, reader);
    }

    /// Frees the builder and all associated memory.
    pub fn deinit(self: SubstrateGraphBuilder, allocator: std.mem.Allocator) void {
        self.vtable.deinit(self.ptr, allocator);
    }
};

/// Adds the node to the builder if there is one.
pub fn addNodeToBuilder(builder: ?SubstrateGraphBuilder, allocator: std.mem.Allocator, node_id: usize, neuron_type: NodeNeuronType, activation: NodeActivationType, position: PointF) !void {
    if (builder) |b| try b.addNode(allocator, node_id, neuron_type, activation, position);
}

/// Adds the edge to the builder if there is one.
pub fn addEdgeToBuilder(builder: ?SubstrateGraphBuilder, allocator: std.mem.Allocator, source_id: usize, target_id: usize, weight: f64) !void {
    if (builder) |b| try b.addWeightedEdge(allocator, source_id, target_id, weight);
}

/// A node of the substrate graph.
pub const SubstrateGraphNode = struct {
    /// The node's index in the network solver.
    id: usize,
    /// The node's neuron type.
    neuron_type: NodeNeuronType,
    /// The node's activation function.
    activation: NodeActivationType,
    /// The X coordinate of the node in the substrate.
    x: f64,
    /// The Y coordinate of the node in the substrate.
    y: f64,
};

/// A weighted edge of the substrate graph.
pub const SubstrateGraphEdge = struct {
    /// The position of the source node in `SubstrateGraphMLBuilder.nodes`.
    source: usize,
    /// The position of the target node in `SubstrateGraphMLBuilder.nodes`.
    target: usize,
    /// The edge's weight.
    weight: f64,
};

/// The graph builder writing and reading GraphML.
///
/// Activations are written with their zig-NEAT names (such as `sigmoid_steepened`), and nodes store their X and Y
/// coordinates only.
// The written GraphML matches goESHyperNEAT's byte for byte, except that activations have zig-NEAT names (such as
// `sigmoid_steepened` instead of `SigmoidSteepenedActivation`).
pub const SubstrateGraphMLBuilder = struct {
    /// The description written to the graph's `<desc>` element.
    description: []const u8,
    /// If true, the GraphML is written without indentation.
    compact: bool,
    /// The nodes, in the order they were added.
    nodes: std.ArrayList(SubstrateGraphNode) = .empty,
    /// The edges, in the order they were added.
    edges: std.ArrayList(SubstrateGraphEdge) = .empty,
    /// Maps a node id to its position in `nodes` (the last node added with that id).
    nodes_map: std.AutoHashMapUnmanaged(usize, usize) = .empty,
    /// The edges added, by the positions of their source and target nodes.
    edges_map: std.AutoHashMapUnmanaged([2]usize, void) = .empty,

    /// Initializes a new builder with the description to include in the written graph. If `compact` is true, the
    /// graph is written without indentation.
    pub fn init(allocator: std.mem.Allocator, description: []const u8, compact: bool) !*SubstrateGraphMLBuilder {
        const self = try allocator.create(SubstrateGraphMLBuilder);
        errdefer allocator.destroy(self);
        self.* = .{
            .description = try allocator.dupe(u8, description),
            .compact = compact,
        };
        return self;
    }

    /// Frees the builder's graph, its description and the builder itself.
    pub fn deinit(self: *SubstrateGraphMLBuilder, allocator: std.mem.Allocator) void {
        self.clear(allocator);
        allocator.free(self.description);
        allocator.destroy(self);
    }

    /// Returns the `SubstrateGraphBuilder` interface of this builder.
    pub fn builder(self: *SubstrateGraphMLBuilder) SubstrateGraphBuilder {
        return .init(self);
    }

    fn clear(self: *SubstrateGraphMLBuilder, allocator: std.mem.Allocator) void {
        self.nodes.deinit(allocator);
        self.edges.deinit(allocator);
        self.nodes_map.deinit(allocator);
        self.edges_map.deinit(allocator);
    }

    /// Adds the node with the given id, neuron type, activation and position to the graph. A node added again with the
    /// same id is a new graph node, and edges added afterwards connect to it.
    pub fn addNode(self: *SubstrateGraphMLBuilder, allocator: std.mem.Allocator, node_id: usize, neuron_type: NodeNeuronType, activation: NodeActivationType, position: PointF) !void {
        try self.nodes.ensureUnusedCapacity(allocator, 1);
        try self.nodes_map.put(allocator, node_id, self.nodes.items.len);
        self.nodes.appendAssumeCapacity(.{ .id = node_id, .neuron_type = neuron_type, .activation = activation, .x = position.x, .y = position.y });
    }

    /// Adds a weighted edge between two nodes of the graph. Returns `error.SourceNodeNotFound` or
    /// `error.TargetNodeNotFound` if a node wasn't added, and `error.EdgeAlreadyAdded` if the nodes are already
    /// connected.
    pub fn addWeightedEdge(self: *SubstrateGraphMLBuilder, allocator: std.mem.Allocator, source_id: usize, target_id: usize, weight: f64) !void {
        const source = self.nodes_map.get(source_id) orelse return error.SourceNodeNotFound;
        const target = self.nodes_map.get(target_id) orelse return error.TargetNodeNotFound;
        try self.addEdgeAt(allocator, source, target, weight);
    }

    fn addEdgeAt(self: *SubstrateGraphMLBuilder, allocator: std.mem.Allocator, source: usize, target: usize, weight: f64) !void {
        try self.edges.ensureUnusedCapacity(allocator, 1);
        const gop = try self.edges_map.getOrPut(allocator, .{ source, target });
        if (gop.found_existing) return error.EdgeAlreadyAdded;
        self.edges.appendAssumeCapacity(.{ .source = source, .target = target, .weight = weight });
    }

    /// Returns the number of nodes in the graph.
    pub fn nodesCount(self: *const SubstrateGraphMLBuilder) usize {
        return self.nodes.items.len;
    }

    /// Returns the number of edges in the graph.
    pub fn edgesCount(self: *const SubstrateGraphMLBuilder) usize {
        return self.edges.items.len;
    }

    // The data keys, sorted by attribute name.
    const node_keys = [_]struct { []const u8, []const u8 }{
        .{ "NodeActivationType", "string" },
        .{ "NodeNeuronType", "string" },
        .{ "X", "double" },
        .{ "Y", "double" },
        .{ "id", "int" },
    };
    const edge_keys = [_]struct { []const u8, []const u8 }{
        .{ "sourceId", "int" },
        .{ "targetId", "int" },
        .{ "weight", "double" },
    };

    /// Writes the graph as GraphML, indented unless the builder is compact. It doesn't allocate.
    pub fn write(self: *const SubstrateGraphMLBuilder, writer: *std.Io.Writer) std.Io.Writer.Error!void {
        const xml: XmlWriter = .{ .writer = writer, .indent = !self.compact };
        try xml.line(0, true);
        try writer.writeAll("<graphml xmlns=\"http://graphml.graphdrawing.org/xmlns\" xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\" xsi:schemaLocation=\"http://graphml.graphdrawing.org/xmlns http://graphml.graphdrawing.org/xmlns/1.0/graphml.xsd\">");
        var has_children = false;
        if (self.description.len > 0) {
            try xml.line(1, false);
            try writer.writeAll("<desc>");
            try writeEscaped(writer, self.description);
            try writer.writeAll("</desc>");
            has_children = true;
        }
        // the keys and the graph are only written once there is a node (or an edge)
        if (self.nodes.items.len > 0) {
            for (node_keys, 0..) |k, i| {
                try xml.line(1, false);
                try writer.print("<key id=\"d{d}\" for=\"node\" attr.name=\"{s}\" attr.type=\"{s}\"></key>", .{ i, k[0], k[1] });
            }
            if (self.edges.items.len > 0) {
                for (edge_keys, node_keys.len..) |k, i| {
                    try xml.line(1, false);
                    try writer.print("<key id=\"d{d}\" for=\"edge\" attr.name=\"{s}\" attr.type=\"{s}\"></key>", .{ i, k[0], k[1] });
                }
            }
            try xml.line(1, false);
            try writer.writeAll("<graph id=\"g0\" edgedefault=\"directed\">");
            for (self.nodes.items, 0..) |node, i| {
                try xml.line(2, false);
                try writer.print("<node id=\"n{d}\">", .{i});
                try xml.line(3, false);
                try writer.writeAll("<data key=\"d0\">");
                try writeEscaped(writer, node.activation.activationNameByType());
                try writer.writeAll("</data>");
                try xml.line(3, false);
                try writer.print("<data key=\"d1\">{s}</data>", .{neuronTypeName(node.neuron_type)});
                try xml.line(3, false);
                try writer.writeAll("<data key=\"d2\">");
                try writeFloat(writer, node.x);
                try writer.writeAll("</data>");
                try xml.line(3, false);
                try writer.writeAll("<data key=\"d3\">");
                try writeFloat(writer, node.y);
                try writer.writeAll("</data>");
                try xml.line(3, false);
                try writer.print("<data key=\"d4\">{d}</data>", .{node.id});
                try xml.line(2, false);
                try writer.writeAll("</node>");
            }
            for (self.edges.items, 0..) |edge, i| {
                try xml.line(2, false);
                try writer.print("<edge id=\"e{d}\" source=\"n{d}\" target=\"n{d}\">", .{ i, edge.source, edge.target });
                try xml.line(3, false);
                try writer.print("<data key=\"d5\">{d}</data>", .{self.nodes.items[edge.source].id});
                try xml.line(3, false);
                try writer.print("<data key=\"d6\">{d}</data>", .{self.nodes.items[edge.target].id});
                try xml.line(3, false);
                try writer.writeAll("<data key=\"d7\">");
                try writeFloat(writer, edge.weight);
                try writer.writeAll("</data>");
                try xml.line(2, false);
                try writer.writeAll("</edge>");
            }
            try xml.line(1, false);
            try writer.writeAll("</graph>");
            has_children = true;
        }
        if (has_children) try xml.line(0, false);
        try writer.writeAll("</graphml>");
    }

    /// Replaces the graph and its description with the ones read from the GraphML in the reader. The GraphML must hold
    /// exactly one graph whose nodes have the `id`, `NodeNeuronType`, `NodeActivationType`, `X` and `Y` data (or key
    /// defaults) and whose edges have the `weight` data; other data is ignored. Returns `error.MalformedGraphML`
    /// otherwise, and leaves the graph unchanged on error.
    ///
    /// The document is streamed from the reader, which is read only up to the end of the root element; it's never held
    /// in memory whole. As with `std.json.parseFromTokenSource`, what the parser has to keep (the keys and the data of
    /// each node and edge, which may refer to keys and nodes that come later in the document) goes into an arena that
    /// is always freed, and the graph is built from it and copied out once the whole document is read. If the GraphML
    /// is malformed and parsing fails partway, nothing that was allocated is left behind.
    pub fn read(self: *SubstrateGraphMLBuilder, allocator: std.mem.Allocator, reader: *std.Io.Reader) !void {
        var arena: std.heap.ArenaAllocator = .init(allocator);
        defer arena.deinit();

        var parsed: SubstrateGraphMLBuilder = .{ .description = "", .compact = self.compact };
        defer parsed.clear(allocator);
        const description = try allocator.dupe(u8, try parseGraphML(allocator, arena.allocator(), reader, &parsed));

        allocator.free(self.description);
        self.description = description;
        self.clear(allocator);
        self.nodes = parsed.nodes;
        self.edges = parsed.edges;
        self.nodes_map = parsed.nodes_map;
        self.edges_map = parsed.edges_map;
        parsed = .{ .description = "", .compact = self.compact };
    }
};

/// Writes the line breaks and indentation of the GraphML: each line is indented by two spaces, plus four for each level
/// of nesting.
const XmlWriter = struct {
    writer: *std.Io.Writer,
    indent: bool,

    fn line(self: XmlWriter, depth: usize, first: bool) std.Io.Writer.Error!void {
        if (!self.indent) return;
        if (!first) try self.writer.writeByte('\n');
        try self.writer.writeAll("  ");
        try self.writer.splatBytesAll("    ", depth);
    }
};

/// Writes the text escaped for XML: quotes, `&`, `<`, `>`, tabs and line breaks are written as character references,
/// and invalid UTF-8 and characters XML doesn't allow are replaced by U+FFFD.
fn writeEscaped(writer: *std.Io.Writer, text: []const u8) std.Io.Writer.Error!void {
    var i: usize = 0;
    while (i < text.len) {
        const seq_len: ?u3 = std.unicode.utf8ByteSequenceLength(text[i]) catch null;
        const len: usize = seq_len orelse 1;
        const cp: ?u21 = if (seq_len != null and i + len <= text.len) std.unicode.utf8Decode(text[i .. i + len]) catch null else null;
        if (cp == null) {
            try writer.writeAll("\u{FFFD}");
            i += 1;
            continue;
        }
        switch (cp.?) {
            '"' => try writer.writeAll("&#34;"),
            '\'' => try writer.writeAll("&#39;"),
            '&' => try writer.writeAll("&amp;"),
            '<' => try writer.writeAll("&lt;"),
            '>' => try writer.writeAll("&gt;"),
            '\t' => try writer.writeAll("&#x9;"),
            '\n' => try writer.writeAll("&#xA;"),
            '\r' => try writer.writeAll("&#xD;"),
            else => |c| if (isXmlChar(c)) try writer.writeAll(text[i .. i + len]) else try writer.writeAll("\u{FFFD}"),
        }
        i += len;
    }
}

fn isXmlChar(c: u21) bool {
    return c == 0x09 or c == 0x0A or c == 0x0D or
        (c >= 0x20 and c <= 0xD7FF) or
        (c >= 0xE000 and c <= 0xFFFD) or
        (c >= 0x10000 and c <= 0x10FFFF);
}

/// Writes the float in its shortest representation that reads back exactly, in exponent form (`1e-05`, `1.5e+06`) when
/// the decimal exponent is below -4 or at least 6, and `NaN`, `+Inf` or `-Inf` for the special values.
fn writeFloat(writer: *std.Io.Writer, v: f64) std.Io.Writer.Error!void {
    if (std.math.isNan(v)) return writer.writeAll("NaN");
    if (std.math.isInf(v)) return writer.writeAll(if (v > 0) "+Inf" else "-Inf");

    // the shortest round-trip digits, from zig's scientific format: [-]d[.ddd]e[-]x
    var buf: [64]u8 = undefined;
    const sci = std.fmt.bufPrint(&buf, "{e}", .{v}) catch unreachable;
    var rest = sci;
    const negative = rest[0] == '-';
    if (negative) rest = rest[1..];
    const e_pos = std.mem.indexOfScalar(u8, rest, 'e').?;
    const exp = std.fmt.parseInt(i32, rest[e_pos + 1 ..], 10) catch unreachable;
    var digits_buf: [32]u8 = undefined;
    var nd: usize = 0;
    for (rest[0..e_pos]) |c| {
        if (c == '.') continue;
        digits_buf[nd] = c;
        nd += 1;
    }
    const digits = digits_buf[0..nd];

    if (negative) try writer.writeByte('-');
    // exponent form when the exponent is below -4 or at least 6
    if (exp < -4 or exp >= 6) {
        try writer.writeByte(digits[0]);
        if (digits.len > 1) {
            try writer.writeByte('.');
            try writer.writeAll(digits[1..]);
        }
        try writer.writeByte('e');
        try writer.writeByte(if (exp < 0) '-' else '+');
        const abs_exp: u32 = @abs(exp);
        if (abs_exp < 10) try writer.writeByte('0');
        try writer.print("{d}", .{abs_exp});
        return;
    }
    if (exp < 0) {
        try writer.writeAll("0.");
        try writer.splatByteAll('0', @intCast(-exp - 1));
        try writer.writeAll(digits);
        return;
    }
    const int_len: usize = @intCast(exp + 1);
    if (digits.len <= int_len) {
        try writer.writeAll(digits);
        try writer.splatByteAll('0', int_len - digits.len);
    } else {
        try writer.writeAll(digits[0..int_len]);
        try writer.writeByte('.');
        try writer.writeAll(digits[int_len..]);
    }
}

// --- GraphML reading ---

/// The substrate data a GraphML key defines.
const KeyAttr = enum {
    node_id,
    neuron_type,
    activation,
    x,
    y,
    weight,
    other,
};

/// The decoded text content of an element. It isn't valid if the element has child elements or an unknown or
/// unterminated entity; that's only an error if the text is used, as other data is ignored.
const Text = struct {
    text: []const u8,
    valid: bool,
};

const Key = struct {
    /// The key's id, as written in the document.
    id: []const u8,
    attr: KeyAttr,
    /// The `<default>` value.
    default: ?Text,
    for_node: bool,
    for_edge: bool,
};

/// The `<data>` of a node or an edge.
const Data = struct {
    /// The id of the data's key.
    key: []const u8,
    value: Text,
};

/// A range of the parsed `Data`.
const DataRange = struct { start: usize, end: usize };

const PendingEdge = struct {
    /// The element ids of the source and target nodes.
    source: ?[]const u8,
    target: ?[]const u8,
    data: DataRange,
};

fn malformed(comptime fmt: []const u8, args: anytype) error{MalformedGraphML} {
    neat_log.debug("malformed GraphML: " ++ fmt, args);
    return error.MalformedGraphML;
}

/// Parses the GraphML document in the reader into the builder's nodes and edges, and returns its description. The
/// builder's nodes and edges, and the reader's tag buffer (freed before returning), are allocated with `allocator`;
/// everything else, including the returned description, is allocated in the arena.
///
/// The document is read in one pass. A node's data may refer to a key defined after the graph, and an edge to a node
/// that comes after it, so the data of the nodes and edges are kept until the document is read, and the graph is
/// built from them afterwards: the nodes first, then the edges, in document order.
fn parseGraphML(allocator: std.mem.Allocator, arena: std.mem.Allocator, reader: *std.Io.Reader, out: *SubstrateGraphMLBuilder) ![]const u8 {
    var xml: XmlReader = .{ .reader = reader, .allocator = allocator, .arena = arena };
    defer xml.deinit();
    // find the root element
    const root = while (try xml.next()) |token| switch (token) {
        .start => |tag| break tag,
        .end => return malformed("unexpected end tag", .{}),
    } else return malformed("no root element", .{});
    if (!std.mem.eql(u8, root.name, "graphml")) return malformed("the root element is <{s}>, not <graphml>", .{root.name});
    if (root.self_closing) return malformed("no graph", .{});

    var keys: std.ArrayList(Key) = .empty;
    var description: Text = .{ .text = "", .valid = true };
    var has_graph = false;
    var data: std.ArrayList(Data) = .empty;
    var nodes: std.ArrayList(DataRange) = .empty;
    var edges: std.ArrayList(PendingEdge) = .empty;
    // the position of each node in `nodes`, by element id
    var node_ids: std.StringHashMapUnmanaged(usize) = .empty;
    while (try xml.nextChild()) |tag| {
        if (std.mem.eql(u8, tag.name, "desc")) {
            description = try xml.readText(tag);
        } else if (std.mem.eql(u8, tag.name, "key")) {
            try keys.append(arena, try parseKey(&xml, tag));
        } else if (std.mem.eql(u8, tag.name, "graph")) {
            if (has_graph) return malformed("more than one graph", .{});
            has_graph = true;
            if (!tag.self_closing) while (try xml.nextChild()) |child| {
                if (std.mem.eql(u8, child.name, "node")) {
                    const element_id = try arena.dupe(u8, child.attr("id") orelse return malformed("a node has no id", .{}));
                    const gop = try node_ids.getOrPut(arena, element_id);
                    if (gop.found_existing) return malformed("duplicate node id: {s}", .{element_id});
                    gop.value_ptr.* = nodes.items.len;
                    try nodes.append(arena, try parseData(&xml, child, &data));
                } else if (std.mem.eql(u8, child.name, "edge")) {
                    const source = if (child.attr("source")) |s| try arena.dupe(u8, s) else null;
                    const target = if (child.attr("target")) |t| try arena.dupe(u8, t) else null;
                    try edges.append(arena, .{ .source = source, .target = target, .data = try parseData(&xml, child, &data) });
                } else {
                    try xml.skip(child);
                }
            };
        } else {
            try xml.skip(tag);
        }
    }
    if (!has_graph) return malformed("no graph", .{});
    if (!description.valid) return malformed("the description is invalid", .{});

    for (nodes.items) |range| try addParsedNode(allocator, keys.items, data.items[range.start..range.end], out);
    for (edges.items) |edge| {
        const source = node_ids.get(edge.source orelse "") orelse return malformed("an edge has an unknown source", .{});
        const target = node_ids.get(edge.target orelse "") orelse return malformed("an edge has an unknown target", .{});
        const weight = try parsedEdgeWeight(keys.items, data.items[edge.data.start..edge.data.end]);
        out.addEdgeAt(allocator, source, target, weight) catch |err| switch (err) {
            error.EdgeAlreadyAdded => return malformed("duplicate edge", .{}),
            else => return err,
        };
    }
    return description.text;
}

fn parseKey(xml: *XmlReader, tag: XmlReader.Tag) !Key {
    const name = tag.attr("attr.name") orelse "";
    const target = tag.attr("for") orelse "all";
    const all = std.mem.eql(u8, target, "all");
    const for_node = all or std.mem.eql(u8, target, "node");
    const for_edge = all or std.mem.eql(u8, target, "edge");
    const Names = struct { []const u8, KeyAttr };
    const node_names = [_]Names{ .{ "id", .node_id }, .{ "NodeNeuronType", .neuron_type }, .{ "NodeActivationType", .activation }, .{ "X", .x }, .{ "Y", .y } };
    var attr: KeyAttr = .other;
    if (for_edge and std.mem.eql(u8, name, "weight")) attr = .weight;
    if (for_node) for (node_names) |n| {
        if (std.mem.eql(u8, name, n[0])) attr = n[1];
    };
    // the tag's text is reused by the next one read
    const id = try xml.arena.dupe(u8, tag.attr("id") orelse return malformed("a key has no id", .{}));
    var key: Key = .{ .id = id, .attr = attr, .default = null, .for_node = for_node, .for_edge = for_edge };
    if (tag.self_closing) return key;
    while (try xml.nextChild()) |child| {
        if (std.mem.eql(u8, child.name, "default")) {
            key.default = try xml.readText(child);
        } else {
            try xml.skip(child);
        }
    }
    return key;
}

/// Appends the `<data>` children of the node or edge whose start tag was just read, and returns their range.
fn parseData(xml: *XmlReader, tag: XmlReader.Tag, data: *std.ArrayList(Data)) !DataRange {
    const start = data.items.len;
    if (!tag.self_closing) while (try xml.nextChild()) |child| {
        if (std.mem.eql(u8, child.name, "data")) {
            const key = try xml.arena.dupe(u8, child.attr("key") orelse "");
            try data.append(xml.arena, .{ .key = key, .value = try xml.readText(child) });
        } else {
            try xml.skip(child);
        }
    };
    return .{ .start = start, .end = data.items.len };
}

fn findKey(keys: []const Key, id: []const u8, for_node: bool) ?Key {
    for (keys) |k| {
        if ((if (for_node) k.for_node else k.for_edge) and std.mem.eql(u8, k.id, id)) return k;
    }
    return null;
}

fn defaultFor(keys: []const Key, attr: KeyAttr, for_node: bool) ?Text {
    for (keys) |k| {
        if ((if (for_node) k.for_node else k.for_edge) and k.attr == attr) return k.default;
    }
    return null;
}

fn addParsedNode(allocator: std.mem.Allocator, keys: []const Key, data: []const Data, out: *SubstrateGraphMLBuilder) !void {
    var values: [@typeInfo(KeyAttr).@"enum".field_names.len]?Text = @splat(null);
    for (data) |d| {
        const key = findKey(keys, d.key, true) orelse return malformed("a node has data with an unknown key", .{});
        values[@backingInt(key.attr)] = d.value;
    }
    const Value = struct {
        fn get(vals: anytype, k: []const Key, attr: KeyAttr) ![]const u8 {
            const value = vals[@backingInt(attr)] orelse defaultFor(k, attr, true) orelse return malformed("a node has no {s}", .{@tagName(attr)});
            if (!value.valid) return malformed("a node has an invalid {s}", .{@tagName(attr)});
            return std.mem.trim(u8, value.text, " \t\r\n");
        }
    };
    const id = std.fmt.parseInt(usize, try Value.get(values, keys, .node_id), 10) catch return malformed("a node has an invalid id", .{});
    const neuron_type = neuronTypeByName(try Value.get(values, keys, .neuron_type)) catch return malformed("a node has an unknown neuron type", .{});
    const activation = NodeActivationType.activationTypeByName(try Value.get(values, keys, .activation)) catch return malformed("a node has an unknown activation", .{});
    const x = std.fmt.parseFloat(f64, try Value.get(values, keys, .x)) catch return malformed("a node has an invalid X", .{});
    const y = std.fmt.parseFloat(f64, try Value.get(values, keys, .y)) catch return malformed("a node has an invalid Y", .{});
    try out.addNode(allocator, id, neuron_type, activation, .{ .x = x, .y = y });
}

fn parsedEdgeWeight(keys: []const Key, data: []const Data) !f64 {
    var weight: ?Text = null;
    for (data) |d| {
        const key = findKey(keys, d.key, false) orelse return malformed("an edge has data with an unknown key", .{});
        if (key.attr == .weight) weight = d.value;
    }
    const value = weight orelse defaultFor(keys, .weight, false) orelse return malformed("an edge has no weight", .{});
    if (!value.valid) return malformed("an edge has an invalid weight", .{});
    return std.fmt.parseFloat(f64, std.mem.trim(u8, value.text, " \t\r\n")) catch malformed("an edge has an invalid weight", .{});
}

/// A small streaming XML tokenizer. It reads the document a byte at a time from the reader (which buffers it), so
/// the document is never held in memory whole, and skips the XML declaration, processing instructions, comments,
/// DOCTYPE and text between elements. The text of the elements whose content is wanted is decoded as it's read.
const XmlReader = struct {
    reader: *std.Io.Reader,
    /// Allocates the tag buffer, which is freed by `deinit`.
    allocator: std.mem.Allocator,
    /// Allocates the text the caller keeps (the decoded element text), which outlives the reader: the caller owns
    /// the arena and frees it once the parsed graph is copied out of it.
    arena: std.mem.Allocator,
    /// The text of the last tag read, reused for each tag. It isn't in the arena, where each time it grew the old
    /// copy would be left allocated until the arena is freed.
    tag_buf: std.ArrayList(u8) = .empty,

    fn deinit(self: *XmlReader) void {
        self.tag_buf.deinit(self.allocator);
    }

    const Tag = struct {
        name: []const u8,
        /// The raw attributes, after the name.
        attrs: []const u8,
        self_closing: bool,

        /// Returns the raw value of the attribute with the given name.
        fn attr(self: Tag, name: []const u8) ?[]const u8 {
            var i: usize = 0;
            const a = self.attrs;
            while (i < a.len) {
                while (i < a.len and std.ascii.isWhitespace(a[i])) i += 1;
                const name_start = i;
                while (i < a.len and a[i] != '=' and !std.ascii.isWhitespace(a[i])) i += 1;
                const attr_name = a[name_start..i];
                while (i < a.len and std.ascii.isWhitespace(a[i])) i += 1;
                if (i >= a.len or a[i] != '=') return null;
                i += 1;
                while (i < a.len and std.ascii.isWhitespace(a[i])) i += 1;
                if (i >= a.len or (a[i] != '"' and a[i] != '\'')) return null;
                const quote = a[i];
                const value_start = i + 1;
                const value_end = std.mem.indexOfScalarPos(u8, a, value_start, quote) orelse return null;
                if (std.mem.eql(u8, attr_name, name)) return a[value_start..value_end];
                i = value_end + 1;
            }
            return null;
        }
    };

    /// A start tag, whose text is valid until the next tag is read, or an end tag.
    const Token = union(enum) {
        start: Tag,
        end,
    };

    /// What follows a `<`.
    const Markup = union(enum) {
        /// A comment, processing instruction or DOCTYPE.
        skipped,
        cdata,
        start: Tag,
        end,
    };

    /// Reads a byte; the document can't end here.
    fn take(self: *XmlReader) !u8 {
        return self.reader.takeByte() catch |err| switch (err) {
            error.EndOfStream => return malformed("unexpected end of document", .{}),
            error.ReadFailed => return error.ReadFailed,
        };
    }

    /// Returns the next tag, or null at the end of the document.
    fn next(self: *XmlReader) !?Token {
        while (true) {
            const b = self.reader.takeByte() catch |err| switch (err) {
                error.EndOfStream => return null,
                error.ReadFailed => return error.ReadFailed,
            };
            if (b != '<') continue;
            switch (try self.markup(null)) {
                .skipped, .cdata => {},
                .start => |tag| return .{ .start = tag },
                .end => return .end,
            }
        }
    }

    /// Reads the markup after a `<`. The text of a CDATA section is appended to `text`, if given.
    fn markup(self: *XmlReader, text: ?*std.ArrayList(u8)) !Markup {
        const first = try self.take();
        switch (first) {
            '?' => {
                try self.skipPast("?>", "?");
                return .skipped;
            },
            '/' => {
                try self.skipPast(">", "");
                return .end;
            },
            '!' => {
                var c = try self.take();
                if (c == '-') {
                    c = try self.take();
                    if (c == '-') {
                        try self.skipPast("-->", "--");
                        return .skipped;
                    }
                } else if (c == '[') {
                    for ("CDATA[") |expected| {
                        c = try self.take();
                        if (c != expected) break;
                    } else {
                        try self.cdata(text);
                        return .cdata;
                    }
                }
                if (c != '>') try self.skipPast(">", "");
                return .skipped;
            },
            else => {
                // the end of the tag, outside of quoted attribute values
                self.tag_buf.clearRetainingCapacity();
                var quote: ?u8 = null;
                var c = first;
                while (quote != null or c != '>') : (c = try self.take()) {
                    if (quote) |q| {
                        if (c == q) quote = null;
                    } else if (c == '"' or c == '\'') {
                        quote = c;
                    }
                    try self.tag_buf.append(self.allocator, c);
                }
                var inner = self.tag_buf.items;
                const self_closing = inner.len > 0 and inner[inner.len - 1] == '/';
                if (self_closing) inner = inner[0 .. inner.len - 1];
                var name_end: usize = 0;
                while (name_end < inner.len and !std.ascii.isWhitespace(inner[name_end])) name_end += 1;
                if (name_end == 0) return malformed("a tag has no name", .{});
                return .{ .start = .{ .name = inner[0..name_end], .attrs = inner[name_end..], .self_closing = self_closing } };
            },
        }
    }

    /// Reads up to and including the terminator; the `read` bytes before it may be its start.
    fn skipPast(self: *XmlReader, comptime terminator: []const u8, read: []const u8) !void {
        var window: [terminator.len]u8 = undefined;
        var len: usize = 0;
        var i: usize = 0;
        while (len < terminator.len or !std.mem.eql(u8, &window, terminator)) : (i += 1) {
            const b = if (i < read.len) read[i] else try self.take();
            if (len < terminator.len) {
                window[len] = b;
                len += 1;
            } else {
                std.mem.copyForwards(u8, window[0 .. terminator.len - 1], window[1..]);
                window[terminator.len - 1] = b;
            }
        }
    }

    /// Reads the rest of a CDATA section, appending its text to `text` if given.
    fn cdata(self: *XmlReader, text: ?*std.ArrayList(u8)) !void {
        const out = text orelse return self.skipPast("]]>", "");
        const start = out.items.len;
        while (out.items.len - start < 3 or !std.mem.endsWith(u8, out.items[start..], "]]>")) {
            try out.append(self.arena, try self.take());
        }
        out.shrinkRetainingCapacity(out.items.len - 3);
    }

    /// Returns the next child element of the current element, or null at the current element's end tag, which is
    /// consumed.
    fn nextChild(self: *XmlReader) !?Tag {
        const token = try self.next() orelse return malformed("unexpected end of document", .{});
        return switch (token) {
            .start => |tag| tag,
            .end => null,
        };
    }

    /// Skips the element whose start tag was just read.
    fn skip(self: *XmlReader, tag: Tag) !void {
        if (tag.self_closing) return;
        var depth: usize = 1;
        while (try self.next()) |token| switch (token) {
            .start => |t| if (!t.self_closing) {
                depth += 1;
            },
            .end => {
                depth -= 1;
                if (depth == 0) return;
            },
        };
        return malformed("unexpected end of document", .{});
    }

    /// Reads the content of the element whose start tag was just read, and its end tag, and returns its text with
    /// the entities and CDATA sections decoded. Comments and processing instructions are skipped.
    fn readText(self: *XmlReader, tag: Tag) !Text {
        if (tag.self_closing) return .{ .text = "", .valid = true };
        var text: std.ArrayList(u8) = .empty;
        var valid = true;
        var depth: usize = 1;
        while (true) {
            const b = try self.take();
            if (b == '&') {
                if (!try self.entity(&text)) valid = false;
            } else if (b != '<') {
                try text.append(self.arena, b);
            } else switch (try self.markup(&text)) {
                .skipped, .cdata => {},
                .start => |t| {
                    // the element has child elements
                    valid = false;
                    if (!t.self_closing) depth += 1;
                },
                .end => {
                    depth -= 1;
                    if (depth == 0) return .{ .text = text.items, .valid = valid };
                },
            }
        }
    }

    /// Reads the entity after a `&` and appends its character to the text. Returns false if it's unknown or
    /// unterminated.
    fn entity(self: *XmlReader, text: *std.ArrayList(u8)) !bool {
        var buf: [16]u8 = undefined;
        var len: usize = 0;
        while (true) {
            // an unterminated entity: the `<` starts the next markup
            const b = self.reader.peekByte() catch |err| switch (err) {
                error.EndOfStream => return malformed("unexpected end of document", .{}),
                error.ReadFailed => return error.ReadFailed,
            };
            if (b == '<') return false;
            self.reader.toss(1);
            if (b == ';') break;
            if (len == buf.len) return false;
            buf[len] = b;
            len += 1;
        }
        const name = buf[0..len];
        const cp: u21 = if (std.mem.eql(u8, name, "amp"))
            '&'
        else if (std.mem.eql(u8, name, "lt"))
            '<'
        else if (std.mem.eql(u8, name, "gt"))
            '>'
        else if (std.mem.eql(u8, name, "quot"))
            '"'
        else if (std.mem.eql(u8, name, "apos"))
            '\''
        else if (name.len > 1 and name[0] == '#') blk: {
            const hex = name[1] == 'x' or name[1] == 'X';
            break :blk std.fmt.parseInt(u21, name[if (hex) 2 else 1..], if (hex) 16 else 10) catch return false;
        } else return false;
        var enc: [4]u8 = undefined;
        const n = std.unicode.utf8Encode(cp, &enc) catch return false;
        try text.appendSlice(self.arena, enc[0..n]);
        return true;
    }
};

// --- tests ---

const TestNode = struct {
    id: usize,
    x: f64,
    y: f64,
    neuron_type: NodeNeuronType,
    activation: NodeActivationType,
};
const test_nodes = [_]TestNode{
    .{ .id = 1, .x = -0.5, .y = -1.0, .neuron_type = .input, .activation = .null },
    .{ .id = 2, .x = 0.5, .y = -1.0, .neuron_type = .input, .activation = .null },
    .{ .id = 3, .x = 0.0, .y = 0.0, .neuron_type = .hidden, .activation = .sigmoid_steepened },
    .{ .id = 4, .x = 0.0, .y = 0.0, .neuron_type = .hidden, .activation = .sigmoid_steepened },
    .{ .id = 5, .x = 0.0, .y = 1.0, .neuron_type = .output, .activation = .linear },
};
const TestEdge = struct {
    source_id: usize,
    target_id: usize,
    weight: f64,
};
const test_edges = [_]TestEdge{
    .{ .source_id = 1, .target_id = 3, .weight = -1.0 },
    .{ .source_id = 1, .target_id = 4, .weight = 0.5 },
    .{ .source_id = 2, .target_id = 3, .weight = 1.5 },
    .{ .source_id = 2, .target_id = 4, .weight = -0.5 },
    .{ .source_id = 3, .target_id = 5, .weight = 0.5 },
    .{ .source_id = 4, .target_id = 5, .weight = 0.5 },
};

fn addTestNodes(allocator: std.mem.Allocator, b: SubstrateGraphBuilder) !void {
    for (test_nodes) |n| try b.addNode(allocator, n.id, n.neuron_type, n.activation, .{ .x = n.x, .y = n.y });
}

fn addTestEdges(allocator: std.mem.Allocator, b: SubstrateGraphBuilder) !void {
    for (test_edges) |e| try b.addWeightedEdge(allocator, e.source_id, e.target_id, e.weight);
}

fn expectTestGraph(b: *const SubstrateGraphMLBuilder) !void {
    try std.testing.expectEqual(test_nodes.len, b.nodesCount());
    for (test_nodes, b.nodes.items) |expected, node| {
        try std.testing.expectEqual(expected.id, node.id);
        try std.testing.expectEqual(expected.neuron_type, node.neuron_type);
        try std.testing.expectEqual(expected.activation, node.activation);
        try std.testing.expectEqual(expected.x, node.x);
        try std.testing.expectEqual(expected.y, node.y);
    }
    try std.testing.expectEqual(test_edges.len, b.edgesCount());
    for (test_edges, b.edges.items) |expected, edge| {
        try std.testing.expectEqual(expected.source_id, b.nodes.items[edge.source].id);
        try std.testing.expectEqual(expected.target_id, b.nodes.items[edge.target].id);
        try std.testing.expectEqual(expected.weight, edge.weight);
    }
}

// The graph written for the test nodes and edges.
const test_graph_compact = "<graphml xmlns=\"http://graphml.graphdrawing.org/xmlns\" xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\" xsi:schemaLocation=\"http://graphml.graphdrawing.org/xmlns http://graphml.graphdrawing.org/xmlns/1.0/graphml.xsd\"><desc>test marshal graph</desc><key id=\"d0\" for=\"node\" attr.name=\"NodeActivationType\" attr.type=\"string\"></key><key id=\"d1\" for=\"node\" attr.name=\"NodeNeuronType\" attr.type=\"string\"></key><key id=\"d2\" for=\"node\" attr.name=\"X\" attr.type=\"double\"></key><key id=\"d3\" for=\"node\" attr.name=\"Y\" attr.type=\"double\"></key><key id=\"d4\" for=\"node\" attr.name=\"id\" attr.type=\"int\"></key><key id=\"d5\" for=\"edge\" attr.name=\"sourceId\" attr.type=\"int\"></key><key id=\"d6\" for=\"edge\" attr.name=\"targetId\" attr.type=\"int\"></key><key id=\"d7\" for=\"edge\" attr.name=\"weight\" attr.type=\"double\"></key><graph id=\"g0\" edgedefault=\"directed\"><node id=\"n0\"><data key=\"d0\">null</data><data key=\"d1\">INPT</data><data key=\"d2\">-0.5</data><data key=\"d3\">-1</data><data key=\"d4\">1</data></node><node id=\"n1\"><data key=\"d0\">null</data><data key=\"d1\">INPT</data><data key=\"d2\">0.5</data><data key=\"d3\">-1</data><data key=\"d4\">2</data></node><node id=\"n2\"><data key=\"d0\">sigmoid_steepened</data><data key=\"d1\">HIDN</data><data key=\"d2\">0</data><data key=\"d3\">0</data><data key=\"d4\">3</data></node><node id=\"n3\"><data key=\"d0\">sigmoid_steepened</data><data key=\"d1\">HIDN</data><data key=\"d2\">0</data><data key=\"d3\">0</data><data key=\"d4\">4</data></node><node id=\"n4\"><data key=\"d0\">linear</data><data key=\"d1\">OUTP</data><data key=\"d2\">0</data><data key=\"d3\">1</data><data key=\"d4\">5</data></node><edge id=\"e0\" source=\"n0\" target=\"n2\"><data key=\"d5\">1</data><data key=\"d6\">3</data><data key=\"d7\">-1</data></edge><edge id=\"e1\" source=\"n0\" target=\"n3\"><data key=\"d5\">1</data><data key=\"d6\">4</data><data key=\"d7\">0.5</data></edge><edge id=\"e2\" source=\"n1\" target=\"n2\"><data key=\"d5\">2</data><data key=\"d6\">3</data><data key=\"d7\">1.5</data></edge><edge id=\"e3\" source=\"n1\" target=\"n3\"><data key=\"d5\">2</data><data key=\"d6\">4</data><data key=\"d7\">-0.5</data></edge><edge id=\"e4\" source=\"n2\" target=\"n4\"><data key=\"d5\">3</data><data key=\"d6\">5</data><data key=\"d7\">0.5</data></edge><edge id=\"e5\" source=\"n3\" target=\"n4\"><data key=\"d5\">4</data><data key=\"d6\">5</data><data key=\"d7\">0.5</data></edge></graph></graphml>";

const test_graph_indented =
    \\  <graphml xmlns="http://graphml.graphdrawing.org/xmlns" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:schemaLocation="http://graphml.graphdrawing.org/xmlns http://graphml.graphdrawing.org/xmlns/1.0/graphml.xsd">
    \\      <desc>test marshal graph</desc>
    \\      <key id="d0" for="node" attr.name="NodeActivationType" attr.type="string"></key>
    \\      <key id="d1" for="node" attr.name="NodeNeuronType" attr.type="string"></key>
    \\      <key id="d2" for="node" attr.name="X" attr.type="double"></key>
    \\      <key id="d3" for="node" attr.name="Y" attr.type="double"></key>
    \\      <key id="d4" for="node" attr.name="id" attr.type="int"></key>
    \\      <key id="d5" for="edge" attr.name="sourceId" attr.type="int"></key>
    \\      <key id="d6" for="edge" attr.name="targetId" attr.type="int"></key>
    \\      <key id="d7" for="edge" attr.name="weight" attr.type="double"></key>
    \\      <graph id="g0" edgedefault="directed">
    \\          <node id="n0">
    \\              <data key="d0">null</data>
    \\              <data key="d1">INPT</data>
    \\              <data key="d2">-0.5</data>
    \\              <data key="d3">-1</data>
    \\              <data key="d4">1</data>
    \\          </node>
    \\          <node id="n1">
    \\              <data key="d0">null</data>
    \\              <data key="d1">INPT</data>
    \\              <data key="d2">0.5</data>
    \\              <data key="d3">-1</data>
    \\              <data key="d4">2</data>
    \\          </node>
    \\          <node id="n2">
    \\              <data key="d0">sigmoid_steepened</data>
    \\              <data key="d1">HIDN</data>
    \\              <data key="d2">0</data>
    \\              <data key="d3">0</data>
    \\              <data key="d4">3</data>
    \\          </node>
    \\          <node id="n3">
    \\              <data key="d0">sigmoid_steepened</data>
    \\              <data key="d1">HIDN</data>
    \\              <data key="d2">0</data>
    \\              <data key="d3">0</data>
    \\              <data key="d4">4</data>
    \\          </node>
    \\          <node id="n4">
    \\              <data key="d0">linear</data>
    \\              <data key="d1">OUTP</data>
    \\              <data key="d2">0</data>
    \\              <data key="d3">1</data>
    \\              <data key="d4">5</data>
    \\          </node>
    \\          <edge id="e0" source="n0" target="n2">
    \\              <data key="d5">1</data>
    \\              <data key="d6">3</data>
    \\              <data key="d7">-1</data>
    \\          </edge>
    \\          <edge id="e1" source="n0" target="n3">
    \\              <data key="d5">1</data>
    \\              <data key="d6">4</data>
    \\              <data key="d7">0.5</data>
    \\          </edge>
    \\          <edge id="e2" source="n1" target="n2">
    \\              <data key="d5">2</data>
    \\              <data key="d6">3</data>
    \\              <data key="d7">1.5</data>
    \\          </edge>
    \\          <edge id="e3" source="n1" target="n3">
    \\              <data key="d5">2</data>
    \\              <data key="d6">4</data>
    \\              <data key="d7">-0.5</data>
    \\          </edge>
    \\          <edge id="e4" source="n2" target="n4">
    \\              <data key="d5">3</data>
    \\              <data key="d6">5</data>
    \\              <data key="d7">0.5</data>
    \\          </edge>
    \\          <edge id="e5" source="n3" target="n4">
    \\              <data key="d5">4</data>
    \\              <data key="d6">5</data>
    \\              <data key="d7">0.5</data>
    \\          </edge>
    \\      </graph>
    \\  </graphml>
;

test "SubstrateGraphMLBuilder init" {
    const allocator = std.testing.allocator;
    var b = try SubstrateGraphMLBuilder.init(allocator, "test graph", false);
    defer b.deinit(allocator);
    try std.testing.expectEqualStrings("test graph", b.description);
    try std.testing.expect(!b.compact);
    try std.testing.expectEqual(0, b.nodesCount());
    try std.testing.expectEqual(0, b.edgesCount());
}

test "SubstrateGraphMLBuilder add node" {
    const allocator = std.testing.allocator;
    var b = try SubstrateGraphMLBuilder.init(allocator, "test add node graph", false);
    defer b.deinit(allocator);
    try addTestNodes(allocator, b.builder());

    try std.testing.expectEqual(test_nodes.len, b.nodesCount());
    for (test_nodes, b.nodes.items) |expected, node| {
        try std.testing.expectEqual(expected.id, node.id);
        try std.testing.expectEqual(expected.neuron_type, node.neuron_type);
        try std.testing.expectEqual(expected.activation, node.activation);
        try std.testing.expectEqual(expected.x, node.x);
        try std.testing.expectEqual(expected.y, node.y);
    }
}

test "SubstrateGraphMLBuilder add weighted edge" {
    const allocator = std.testing.allocator;
    var b = try SubstrateGraphMLBuilder.init(allocator, "test add edge graph", false);
    defer b.deinit(allocator);
    try addTestNodes(allocator, b.builder());
    try addTestEdges(allocator, b.builder());
    try expectTestGraph(b);

    // errors
    try std.testing.expectError(error.SourceNodeNotFound, b.addWeightedEdge(allocator, 42, 3, 1));
    try std.testing.expectError(error.TargetNodeNotFound, b.addWeightedEdge(allocator, 1, 42, 1));
    try std.testing.expectError(error.EdgeAlreadyAdded, b.addWeightedEdge(allocator, 1, 3, 1));
    try std.testing.expectEqual(test_edges.len, b.edgesCount());
}

test "SubstrateGraphMLBuilder write" {
    const allocator = std.testing.allocator;
    var b = try SubstrateGraphMLBuilder.init(allocator, "test marshal graph", true);
    defer b.deinit(allocator);
    try addTestNodes(allocator, b.builder());
    try addTestEdges(allocator, b.builder());

    // the whole output is checked, compact and indented
    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try b.builder().write(&out.writer);
    try std.testing.expectEqualStrings(test_graph_compact, out.written());

    // indented
    b.compact = false;
    out.clearRetainingCapacity();
    try b.write(&out.writer);
    try std.testing.expectEqualStrings(test_graph_indented, out.written());
}

test "SubstrateGraphMLBuilder read" {
    const allocator = std.testing.allocator;
    var b = try SubstrateGraphMLBuilder.init(allocator, "", true);
    defer b.deinit(allocator);

    // a graph whose keys aren't sorted and whose data is in any order
    var reader: std.Io.Reader = .fixed("<graphml xmlns=\"http://graphml.graphdrawing.org/xmlns\" xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\" xsi:schemaLocation=\"http://graphml.graphdrawing.org/xmlns http://graphml.graphdrawing.org/xmlns/1.0/graphml.xsd\"><desc>test marshal graph</desc><key id=\"d0\" for=\"node\" attr.name=\"id\" attr.type=\"int\"></key><key id=\"d1\" for=\"node\" attr.name=\"NodeNeuronType\" attr.type=\"string\"></key><key id=\"d2\" for=\"node\" attr.name=\"NodeActivationType\" attr.type=\"string\"></key><key id=\"d3\" for=\"node\" attr.name=\"X\" attr.type=\"double\"></key><key id=\"d4\" for=\"node\" attr.name=\"Y\" attr.type=\"double\"></key><key id=\"d5\" for=\"edge\" attr.name=\"weight\" attr.type=\"double\"></key><key id=\"d6\" for=\"edge\" attr.name=\"sourceId\" attr.type=\"int\"></key><key id=\"d7\" for=\"edge\" attr.name=\"targetId\" attr.type=\"int\"></key><graph id=\"g0\" edgedefault=\"directed\"><node id=\"n0\"><data key=\"d0\">1</data><data key=\"d1\">INPT</data><data key=\"d2\">null</data><data key=\"d3\">-0.5</data><data key=\"d4\">-1</data></node><node id=\"n1\"><data key=\"d0\">2</data><data key=\"d1\">INPT</data><data key=\"d2\">null</data><data key=\"d3\">0.5</data><data key=\"d4\">-1</data></node><node id=\"n2\"><data key=\"d2\">sigmoid_steepened</data><data key=\"d3\">0</data><data key=\"d4\">0</data><data key=\"d0\">3</data><data key=\"d1\">HIDN</data></node><node id=\"n3\"><data key=\"d1\">HIDN</data><data key=\"d2\">sigmoid_steepened</data><data key=\"d3\">0</data><data key=\"d4\">0</data><data key=\"d0\">4</data></node><node id=\"n4\"><data key=\"d3\">0</data><data key=\"d4\">1</data><data key=\"d0\">5</data><data key=\"d1\">OUTP</data><data key=\"d2\">linear</data></node><edge id=\"e0\" source=\"n0\" target=\"n2\"><data key=\"d5\">-1</data><data key=\"d6\">1</data><data key=\"d7\">3</data></edge><edge id=\"e1\" source=\"n0\" target=\"n3\"><data key=\"d5\">0.5</data><data key=\"d6\">1</data><data key=\"d7\">4</data></edge><edge id=\"e2\" source=\"n1\" target=\"n2\"><data key=\"d5\">1.5</data><data key=\"d6\">2</data><data key=\"d7\">3</data></edge><edge id=\"e3\" source=\"n1\" target=\"n3\"><data key=\"d5\">-0.5</data><data key=\"d6\">2</data><data key=\"d7\">4</data></edge><edge id=\"e4\" source=\"n2\" target=\"n4\"><data key=\"d7\">5</data><data key=\"d5\">0.5</data><data key=\"d6\">3</data></edge><edge id=\"e5\" source=\"n3\" target=\"n4\"><data key=\"d5\">0.5</data><data key=\"d6\">4</data><data key=\"d7\">5</data></edge></graph></graphml>");
    try b.builder().read(allocator, &reader);
    try std.testing.expectEqual(5, b.nodesCount());
    try std.testing.expectEqual(6, b.edgesCount());
    try std.testing.expectEqualStrings("test marshal graph", b.description);
    try expectTestGraph(b);

    // edges can be added to the nodes read
    try b.addWeightedEdge(allocator, 5, 1, 2.5);
    try std.testing.expectEqual(7, b.edgesCount());
}

test "SubstrateGraphMLBuilder write then read" {
    const allocator = std.testing.allocator;
    for ([_]bool{ true, false }) |compact| {
        var b = try SubstrateGraphMLBuilder.init(allocator, "a&b <c> \"d\" 'e'\tf\ng\rh ]]>", compact);
        defer b.deinit(allocator);
        try addTestNodes(allocator, b.builder());
        try addTestEdges(allocator, b.builder());
        try b.addNode(allocator, 6, .bias, .tanh, .{ .x = 1e-7, .y = -1.2345678901234567e19 });
        try b.addWeightedEdge(allocator, 6, 1, 0.1 + 0.2);

        var out: std.Io.Writer.Allocating = .init(allocator);
        defer out.deinit();
        try b.write(&out.writer);

        var read_back = try SubstrateGraphMLBuilder.init(allocator, "", compact);
        defer read_back.deinit(allocator);
        var reader: std.Io.Reader = .fixed(out.written());
        try read_back.read(allocator, &reader);
        try std.testing.expectEqualStrings(b.description, read_back.description);
        try std.testing.expectEqualDeep(b.nodes.items, read_back.nodes.items);
        try std.testing.expectEqualDeep(b.edges.items, read_back.edges.items);

        // and writes the same GraphML again
        var out2: std.Io.Writer.Allocating = .init(allocator);
        defer out2.deinit();
        try read_back.write(&out2.writer);
        try std.testing.expectEqualStrings(out.written(), out2.written());
    }
}

test "SubstrateGraphMLBuilder write without nodes or description" {
    const allocator = std.testing.allocator;
    var b = try SubstrateGraphMLBuilder.init(allocator, "empty", true);
    defer b.deinit(allocator);
    const header = "<graphml xmlns=\"http://graphml.graphdrawing.org/xmlns\" xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\" xsi:schemaLocation=\"http://graphml.graphdrawing.org/xmlns http://graphml.graphdrawing.org/xmlns/1.0/graphml.xsd\">";

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try b.write(&out.writer);
    try std.testing.expectEqualStrings(header ++ "<desc>empty</desc></graphml>", out.written());

    // the indented output
    b.compact = false;
    out.clearRetainingCapacity();
    try b.write(&out.writer);
    try std.testing.expectEqualStrings("  " ++ header ++ "\n      <desc>empty</desc>\n  </graphml>", out.written());

    allocator.free(b.description);
    b.description = try allocator.dupe(u8, "");
    out.clearRetainingCapacity();
    try b.write(&out.writer);
    try std.testing.expectEqualStrings("  " ++ header ++ "</graphml>", out.written());
}

test "SubstrateGraphMLBuilder write error" {
    const allocator = std.testing.allocator;
    var b = try SubstrateGraphMLBuilder.init(allocator, "test", true);
    defer b.deinit(allocator);
    try addTestNodes(allocator, b.builder());
    try addTestEdges(allocator, b.builder());
    var buf: [100]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buf);
    try std.testing.expectError(error.WriteFailed, b.write(&writer));
}

test "SubstrateGraphMLBuilder read error" {
    const allocator = std.testing.allocator;
    const header = "<graphml><key id=\"d0\" for=\"node\" attr.name=\"id\" attr.type=\"int\"/><key id=\"d1\" for=\"node\" attr.name=\"NodeNeuronType\" attr.type=\"string\"/><key id=\"d2\" for=\"node\" attr.name=\"NodeActivationType\" attr.type=\"string\"/><key id=\"d3\" for=\"node\" attr.name=\"X\" attr.type=\"double\"/><key id=\"d4\" for=\"node\" attr.name=\"Y\" attr.type=\"double\"><default>0</default></key><key id=\"d5\" for=\"edge\" attr.name=\"weight\" attr.type=\"double\"/>";
    const node = "<node id=\"n0\"><data key=\"d0\">1</data><data key=\"d1\">INPT</data><data key=\"d2\">linear</data><data key=\"d3\">0.5</data></node>";
    const malformed_docs = [_][]const u8{
        "",
        "<graph/>",
        "<graphml></graphml>",
        "<graphml><graph/><graph/></graphml>",
        "<graphml><graph>",
        header ++ "<graph><node id=\"n0\"><data key=\"d0\">1</data></node></graph></graphml>",
        header ++ "<graph><node id=\"n0\"><data key=\"d0\">-1</data><data key=\"d1\">INPT</data><data key=\"d2\">linear</data><data key=\"d3\">0</data></node></graph></graphml>",
        header ++ "<graph><node id=\"n0\"><data key=\"d0\">1</data><data key=\"d1\">INPT</data><data key=\"d2\">LinearActivation</data><data key=\"d3\">0</data></node></graph></graphml>",
        header ++ "<graph><node id=\"n0\"><data key=\"d0\">1</data><data key=\"d1\">NONE</data><data key=\"d2\">linear</data><data key=\"d3\">0</data></node></graph></graphml>",
        header ++ "<graph><node id=\"n0\"><data key=\"d9\">1</data></node></graph></graphml>",
        header ++ "<graph>" ++ node ++ node ++ "</graph></graphml>",
        header ++ "<graph>" ++ node ++ "<edge source=\"n0\" target=\"n1\"><data key=\"d5\">1</data></edge></graph></graphml>",
        header ++ "<graph>" ++ node ++ "<edge source=\"n0\" target=\"n0\"></edge></graph></graphml>",
        header ++ "<graph>" ++ node ++ "<edge source=\"n0\" target=\"n0\"><data key=\"d5\">x</data></edge></graph></graphml>",
        header ++ "<graph>" ++ node ++ "<edge source=\"n0\" target=\"n0\"><data key=\"d5\">1</data></edge><edge source=\"n0\" target=\"n0\"><data key=\"d5\">1</data></edge></graph></graphml>",
        header ++ "<graph>" ++ node ++ "<edge source=\"n0\" target=\"n0\"><data key=\"d5\">&bad;</data></edge></graph></graphml>",
    };
    var b = try SubstrateGraphMLBuilder.init(allocator, "kept", true);
    defer b.deinit(allocator);
    try addTestNodes(allocator, b.builder());
    for (malformed_docs) |doc| {
        var reader: std.Io.Reader = .fixed(doc);
        std.testing.expectError(error.MalformedGraphML, b.read(allocator, &reader)) catch |err| {
            std.debug.print("document: {s}\n", .{doc});
            return err;
        };
    }
    // the graph is unchanged
    try std.testing.expectEqualStrings("kept", b.description);
    try std.testing.expectEqual(test_nodes.len, b.nodesCount());

    // a well formed document with the Y default, an edge before its target node, comments, CDATA and entities
    const doc = "<?xml version=\"1.0\"?><!-- comment -->" ++ header ++ "<desc>a &amp; b&#x21;</desc><graph edgedefault=\"directed\"><edge source=\"n0\" target=\"n1\"><data key=\"d5\"><![CDATA[1.5]]></data></edge>" ++ node ++
        "<node id=\"n1\"><data key=\"d0\"> 2 </data><data key=\"d1\">OUTP</data><data key=\"d2\">sigmoid_steepened</data><data key=\"d3\">&#45;1e+07</data><data key=\"d4\">3</data></node></graph></graphml>";
    var reader: std.Io.Reader = .fixed(doc);
    try b.read(allocator, &reader);
    try std.testing.expectEqualStrings("a & b!", b.description);
    try std.testing.expectEqualDeep(&[_]SubstrateGraphNode{
        .{ .id = 1, .neuron_type = .input, .activation = .linear, .x = 0.5, .y = 0 },
        .{ .id = 2, .neuron_type = .output, .activation = .sigmoid_steepened, .x = -1e7, .y = 3 },
    }, b.nodes.items);
    try std.testing.expectEqualDeep(&[_]SubstrateGraphEdge{.{ .source = 0, .target = 1, .weight = 1.5 }}, b.edges.items);
}

test "SubstrateGraphMLBuilder writes floats in the shortest form and escapes text" {
    // values and their shortest representation
    const cases = [_]struct { f64, []const u8 }{
        .{ 1e-7, "1e-07" },
        .{ 1e-4, "0.0001" },
        .{ 1.5e-5, "1.5e-05" },
        .{ 1e20, "1e+20" },
        .{ 1e21, "1e+21" },
        .{ 123456789.125, "1.23456789125e+08" },
        .{ -0.0, "-0" },
        .{ 0.30000000000000004, "0.30000000000000004" },
        .{ 1.0 / 3.0, "0.3333333333333333" },
        .{ std.math.inf(f64), "+Inf" },
        .{ -std.math.inf(f64), "-Inf" },
        .{ std.math.nan(f64), "NaN" },
        .{ 5e-324, "5e-324" },
        .{ std.math.floatMax(f64), "1.7976931348623157e+308" },
        .{ 12345678901234567890.0, "1.2345678901234567e+19" },
        .{ 100000, "100000" },
        .{ 1e6, "1e+06" },
        .{ -0.5, "-0.5" },
        .{ 123.456, "123.456" },
    };
    var buf: [64]u8 = undefined;
    for (cases) |c| {
        var w: std.Io.Writer = .fixed(&buf);
        try writeFloat(&w, c[0]);
        try std.testing.expectEqualStrings(c[1], w.buffered());
    }

    // escaped text
    var w: std.Io.Writer = .fixed(&buf);
    try writeEscaped(&w, "a&b<c>\"d'e\tf\ng\rh]]>\x01\xff");
    try std.testing.expectEqualStrings("a&amp;b&lt;c&gt;&#34;d&#39;e&#x9;f&#xA;g&#xD;h]]&gt;\u{FFFD}\u{FFFD}", w.buffered());
}

/// Reads the GraphML through a reader with a one-byte buffer, so that it is streamed.
fn readStreamed(allocator: std.mem.Allocator, b: *SubstrateGraphMLBuilder, doc: []const u8) !void {
    var source: std.Io.Reader = .fixed(doc);
    var buf: [1]u8 = undefined;
    var streamed: std.testing.ReaderIndirect = .init(&source, &buf);
    try b.read(allocator, &streamed.interface);
}

test "SubstrateGraphMLBuilder read streams the document" {
    const allocator = std.testing.allocator;
    var b = try SubstrateGraphMLBuilder.init(allocator, "", true);
    defer b.deinit(allocator);
    try readStreamed(allocator, b, test_graph_indented);
    try expectTestGraph(b);

    // the keys may come after the graph, and markup split anywhere; the reader isn't read past the root element
    const doc = "<?xml version=\"1.0\"?><graphml><desc>x<!-- c --><![CDATA[ ]]>]]&gt;</desc><graph><node id=\"n0\"><data key=\"i\">7</data><data key=\"t\">BIAS</data>" ++
        "<data key=\"a\">linear</data><data key=\"o\"><b>ignored</b>&bad;</data></node><edge source=\"n0\" target=\"n0\"/></graph>" ++
        "<key id=\"i\" for=\"node\" attr.name=\"id\"/><key id=\"t\" for=\"node\" attr.name=\"NodeNeuronType\"/><key id=\"a\" attr.name=\"NodeActivationType\"/>" ++
        "<key id=\"o\" attr.name=\"other\"/><key id=\"x\" for=\"node\" attr.name=\"X\"><default>1</default></key><key id=\"y\" for=\"node\" attr.name=\"Y\"><default>2</default></key>" ++
        "<key id=\"w\" for=\"edge\" attr.name=\"weight\"><default><!---->-0.5</default></key></graphml>";
    var reader: std.Io.Reader = .fixed(doc ++ "trailing");
    try b.read(allocator, &reader);
    try std.testing.expectEqualStrings("trailing", try reader.peek(reader.bufferedLen()));
    try std.testing.expectEqualStrings("x ]]>", b.description);
    try std.testing.expectEqualDeep(&[_]SubstrateGraphNode{.{ .id = 7, .neuron_type = .bias, .activation = .linear, .x = 1, .y = 2 }}, b.nodes.items);
    try std.testing.expectEqualDeep(&[_]SubstrateGraphEdge{.{ .source = 0, .target = 0, .weight = -0.5 }}, b.edges.items);
    try readStreamed(allocator, b, doc);
    try std.testing.expectEqual(1, b.edgesCount());
}

test "SubstrateGraphMLBuilder read frees a partially read document" {
    const allocator = std.testing.allocator;
    var b = try SubstrateGraphMLBuilder.init(allocator, "kept", true);
    defer b.deinit(allocator);
    try addTestNodes(allocator, b.builder());
    const end = std.mem.lastIndexOfScalar(u8, test_graph_indented, '>').?;
    for (0..end) |len| {
        var reader: std.Io.Reader = .fixed(test_graph_indented[0..len]);
        try std.testing.expectError(error.MalformedGraphML, b.read(allocator, &reader));
    }
    // the graph is unchanged
    try std.testing.expectEqualStrings("kept", b.description);
    try std.testing.expectEqual(test_nodes.len, b.nodesCount());
    try std.testing.expectEqual(0, b.edgesCount());
}

fn readTestGraph(allocator: std.mem.Allocator) !void {
    var b = try SubstrateGraphMLBuilder.init(allocator, "kept", false);
    defer b.deinit(allocator);
    try readStreamed(allocator, b, test_graph_indented);
    try expectTestGraph(b);
}

test "SubstrateGraphMLBuilder read frees everything when an allocation fails" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, readTestGraph, .{});
}
