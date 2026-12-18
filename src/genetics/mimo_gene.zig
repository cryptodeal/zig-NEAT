const std = @import("std");
const neat_log = @import("../log.zig");
const root = @import("root.zig");

const Link = @import("../network/link.zig").Link;
const NNode = @import("../network/nnode.zig").NNode;
const NodeActivationType = @import("../math/activations.zig").NodeActivationType;
const Trait = @import("../trait.zig").Trait;
const traitWithId = root.traitWithId;
const nodeWithId = root.nodeWithId;

/// MIMOControlGene or the Multiple-Input Multiple-Output (MIMO) control Gene, which allows creating modular Genomes,
/// in which several groups of Genes connected through single MIMO Gene and corresponding control function is
/// applied to all inputs in order to produce outputs. This allows building modular hierarchical Genomes which
/// can be considered as sum of constituent components and evolved as a whole and as a concrete parts simultaneously.
pub const MIMOControlGene = struct {
    /// The current innovation number for the Gene.
    innovation_num: i64,
    /// Represents the impact of mutation on the Gene.
    mutation_num: f64,
    /// If true, the Gene is enabled.
    is_enabled: bool,
    /// The control node with control/activation function.
    control_node: *NNode,
    /// The list of associated IO nodes for fast traversal.
    io_nodes: []*NNode,

    /// The JSON format of a MIMOControlGene.
    pub const json = struct {
        /// A MIMOControlGene as stored in JSON, its trait and IO nodes given by id.
        pub const Serialized = struct {
            /// The id of the control node.
            id: i64,
            /// The id of the control node's trait, if any.
            trait_id: ?i64,
            /// The control node's activation function.
            activation: NodeActivationType,
            /// The gene's innovation number.
            innov_num: i64,
            /// The gene's mutation number.
            mut_num: f64,
            /// Whether the gene is enabled.
            enabled: bool,
            /// The ids of the control node's input nodes.
            inputs: []i64,
            /// The ids of the control node's output nodes.
            outputs: []i64,
        };

        /// Initializes a new MIMOControlGene from Serialized (used when reading Genome from JSON file).
        pub fn deserialize(allocator: std.mem.Allocator, serialized: Serialized, traits: []const *Trait, nodes: []const *NNode) !*MIMOControlGene {
            var control_node = try NNode.init(allocator, serialized.id, .hidden);
            // the control node and its links are owned by the new gene only once it's created
            errdefer {
                for (control_node.incoming.items) |l| l.deinit(allocator);
                for (control_node.outgoing.items) |l| l.deinit(allocator);
                control_node.deinit(allocator);
            }
            // set activation function
            control_node.activation_type = serialized.activation;
            const trait = traitWithId(serialized.trait_id orelse 0, traits);
            if (trait) |t| control_node.trait = t;

            // read MIMO gene parameters
            const innov_num = serialized.innov_num;
            const mut_num = serialized.mut_num;
            const enabled = serialized.enabled;

            // read input links
            for (serialized.inputs) |input| {
                if (nodeWithId(input, nodes)) |n| {
                    const link = try Link.init(allocator, 1, n, control_node, false);
                    errdefer link.deinit(allocator);
                    try control_node.incoming.append(allocator, link);
                } else {
                    neat_log.debug("no MIMO input node with id: {d} can be found for module: {d}\n", .{ input, control_node.id });
                    return error.MissingMIMOInputNode;
                }
            }

            // read output links
            for (serialized.outputs) |output| {
                if (nodeWithId(output, nodes)) |n| {
                    const link = try Link.init(allocator, 1, control_node, n, false);
                    errdefer link.deinit(allocator);
                    try control_node.outgoing.append(allocator, link);
                } else {
                    neat_log.debug("no MIMO output node with id: {d} can be found for module: {d}\n", .{ output, control_node.id });
                    return error.MissingMIMOOutputNode;
                }
            }
            return MIMOControlGene.init(allocator, control_node, innov_num, mut_num, enabled);
        }
    };

    /// Writes this MIMOControlGene as a JSON object (the `std.json` hook).
    pub fn jsonStringify(self: MIMOControlGene, jws: anytype) !void {
        try jws.beginObject();
        try jws.objectField("id");
        try jws.write(self.control_node.id);
        try jws.objectField("trait_id");
        try jws.write(if (self.control_node.trait != null) self.control_node.trait.?.id.? else null);
        try jws.objectField("activation");
        try jws.write(self.control_node.activation_type);
        try jws.objectField("innov_num");
        try jws.write(self.innovation_num);
        try jws.objectField("mut_num");
        try jws.write(self.mutation_num);
        try jws.objectField("enabled");
        try jws.write(self.is_enabled);

        try jws.objectField("inputs");
        try jws.beginArray();
        for (self.control_node.incoming.items) |l| {
            try jws.write(l.in_node.?.id);
        }
        try jws.endArray();
        try jws.objectField("outputs");
        try jws.beginArray();
        for (self.control_node.outgoing.items) |l| {
            try jws.write(l.out_node.?.id);
        }
        try jws.endArray();
        try jws.endObject();
    }

    /// Allocates a new MIMOControlGene for the control node, taking ownership of it and its links, with the given
    /// innovation number, mutation number and enabled flag. Its IO nodes are the nodes linked into and out of the
    /// control node. The caller owns it.
    pub fn init(allocator: std.mem.Allocator, control_node: *NNode, innov_num: i64, mut_num: f64, enabled: bool) !*MIMOControlGene {
        const gene: *MIMOControlGene = try allocator.create(MIMOControlGene);
        errdefer allocator.destroy(gene);
        var io_nodes: std.ArrayList(*NNode) = .empty;
        errdefer io_nodes.deinit(allocator);
        for (control_node.incoming.items) |l| try io_nodes.append(allocator, l.in_node.?);
        for (control_node.outgoing.items) |l| try io_nodes.append(allocator, l.out_node.?);
        gene.* = .{
            .control_node = control_node,
            .innovation_num = innov_num,
            .mutation_num = mut_num,
            .is_enabled = enabled,
            .io_nodes = try io_nodes.toOwnedSlice(allocator),
        };
        return gene;
    }

    /// Allocates a new MIMOControlGene for `control_node` with the innovation number, mutation number and enabled flag
    /// of `g`. The caller owns it.
    pub fn initCopy(allocator: std.mem.Allocator, g: *MIMOControlGene, control_node: *NNode) !*MIMOControlGene {
        return MIMOControlGene.init(allocator, control_node, g.innovation_num, g.mutation_num, g.is_enabled);
    }

    /// Frees the control node and its links, the IO node list (but not the IO nodes) and the gene itself.
    pub fn deinit(self: *const MIMOControlGene, allocator: std.mem.Allocator) void {
        for (self.control_node.incoming.items) |l| l.deinit(allocator);
        for (self.control_node.outgoing.items) |l| l.deinit(allocator);
        self.control_node.deinit(allocator);
        allocator.free(self.io_nodes);
        allocator.destroy(self);
    }

    /// Returns whether the two genes have the same innovation and mutation numbers and enabled flag, their control
    /// nodes have the same id, and their IO nodes are equal.
    pub fn isEql(self: *const MIMOControlGene, m: *const MIMOControlGene) bool {
        if (self.innovation_num != m.innovation_num or self.mutation_num != m.mutation_num or self.is_enabled != m.is_enabled) {
            return false;
        }
        // TODO: debug this crash/validate node fully
        // if (!self.control_node.isEql(m.control_node)) {
        if (self.control_node.id != m.control_node.id) return false;

        for (self.io_nodes, m.io_nodes) |a, b| {
            if (!a.isEql(b)) return false;
        }
        return true;
    }

    /// Tests whether this MIMOControlGene has intersection with provided map of nodes, i.e. any of it's IO nodes included into list.
    pub fn hasIntersection(self: *const MIMOControlGene, nodes: *const std.AutoHashMapUnmanaged(i64, *NNode)) bool {
        for (self.io_nodes) |nd| {
            if (nodes.contains(nd.id)) return true; // found
        }
        return false;
    }

    /// Writes the gene's innovation and mutation numbers, whether it is disabled, and its control node.
    pub fn format(self: MIMOControlGene, writer: *std.Io.Writer) std.Io.Writer.Error!void {
        return writer.print("[MIMO Gene INNOV ({d}, {d:.3}) {s} control node: {f}]", .{
            self.innovation_num,
            self.mutation_num,
            if (!self.is_enabled) " -DISABLED-" else "",
            self.control_node,
        });
    }
};
