const std = @import("std");
const root = @import("root.zig");

const Link = @import("../network/link.zig").Link;
const NNode = @import("../network/nnode.zig").NNode;
const NodeActivationType = @import("../math/activations.zig").NodeActivationType;
const Trait = @import("../trait.zig").Trait;
const traitWithId = root.traitWithId;
const nodeWithId = root.nodeWithId;

pub const Serialized = struct {
    id: i64,
    trait_id: ?i64,
    activation: NodeActivationType,
    innov_num: i64,
    mut_num: f64,
    enabled: bool,
    inputs: []i64,
    outputs: []i64,
};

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

    /// Initializes a new MIMOControlGene.
    pub fn init(allocator: std.mem.Allocator, control_node: *NNode, innov_num: i64, mut_num: f64, enabled: bool) !*MIMOControlGene {
        const gene: *MIMOControlGene = try allocator.create(MIMOControlGene);
        var io_nodes: std.ArrayList(*NNode) = .empty;
        for (control_node.incoming.items) |l| {
            try io_nodes.append(allocator, l.in_node.?);
        }
        for (control_node.outgoing.items) |l| {
            try io_nodes.append(allocator, l.out_node.?);
        }
        gene.* = .{
            .control_node = control_node,
            .innovation_num = innov_num,
            .mutation_num = mut_num,
            .is_enabled = enabled,
            .io_nodes = try io_nodes.toOwnedSlice(allocator),
        };
        return gene;
    }

    /// Initializes a new MIMOControlGene from an existing MIMOControlGene.
    pub fn initCopy(allocator: std.mem.Allocator, g: *MIMOControlGene, control_node: *NNode) !*MIMOControlGene {
        return MIMOControlGene.init(allocator, control_node, g.innovation_num, g.mutation_num, g.is_enabled);
    }

    /// Initializes a new MIMOControlGene from JSON (used when reading Genome from file).
    pub fn fromJson(allocator: std.mem.Allocator, value: Serialized, traits: []*Trait, nodes: []*NNode) !*MIMOControlGene {
        var control_node = try NNode.init(allocator, value.id, .hidden);
        // set activation function
        control_node.activation_type = value.activation;
        const trait = traitWithId(value.trait_id orelse 0, traits);
        if (trait) |t| control_node.trait = t;

        // read MIMO gene parameters
        const innov_num = value.innov_num;
        const mut_num = value.mut_num;
        const enabled = value.enabled;

        // read input links
        for (value.inputs) |input| {
            const node = nodeWithId(input, nodes);
            if (node) |n| {
                try control_node.incoming.append(allocator, try Link.init(allocator, 1, n, control_node, false));
            } else {
                std.log.debug("no MIMO input node with id: {d} can be found for module: {d}\n", .{ input, control_node.id });
                return error.MissingMIMOInputNode;
            }
        }

        // read output links
        for (value.outputs) |output| {
            const node = nodeWithId(output, nodes);
            if (node) |n| {
                try control_node.outgoing.append(allocator, try Link.init(allocator, 1, control_node, n, false));
            } else {
                std.log.debug("no MIMO output node with id: {d} can be found for module: {d}\n", .{ output, control_node.id });
                return error.MissingMIMOOutputNode;
            }
        }
        return MIMOControlGene.init(allocator, control_node, innov_num, mut_num, enabled);
    }

    /// Frees all associated memory.
    pub fn deinit(self: *MIMOControlGene, allocator: std.mem.Allocator) void {
        for (self.control_node.incoming.items) |l| l.deinit(allocator);
        for (self.control_node.outgoing.items) |l| l.deinit(allocator);
        self.control_node.deinit(allocator);
        allocator.free(self.io_nodes);
        allocator.destroy(self);
    }

    /// Tests equality of MIMOControlGene against another MIMOControlGene.
    pub fn isEql(self: *MIMOControlGene, m: *MIMOControlGene) bool {
        if (self.innovation_num != m.innovation_num or self.mutation_num != m.mutation_num or self.is_enabled != m.is_enabled) {
            return false;
        }
        // TODO: debug this crash/validate node fully
        // if (!self.control_node.isEql(m.control_node)) {
        if (self.control_node.id != m.control_node.id) {
            return false;
        }
        for (self.io_nodes, m.io_nodes) |a, b| {
            if (!a.isEql(b)) {
                return false;
            }
        }
        return true;
    }

    /// Tests whether this MIMOControlGene has intersection with provided map of nodes, i.e. any of it's IO nodes included into list.
    pub fn hasIntersection(self: *MIMOControlGene, nodes: *std.AutoHashMapUnmanaged(i64, *NNode)) bool {
        for (self.io_nodes) |nd| {
            if (nodes.contains(nd.id)) {
                // found
                return true;
            }
        }
        return false;
    }

    /// Formats MIMOControlGene for printing to writer.
    pub fn format(self: MIMOControlGene, writer: *std.Io.Writer) std.Io.Writer.Error!void {
        return writer.print("[MIMO Gene INNOV ({d}, {d:.3}) {s} control node: {any}]", .{
            self.innovation_num,
            self.mutation_num,
            if (!self.is_enabled) " -DISABLED-" else "",
            self.control_node,
        });
    }
};
