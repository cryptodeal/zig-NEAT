const std = @import("std");
const Link = @import("../network/link.zig").Link;
const NNode = @import("../network/nnode.zig").NNode;
const Trait = @import("../trait.zig").Trait;
const NodeActivationType = @import("../math/activations.zig").NodeActivationType;
const NodeNeuronType = @import("../network/root.zig").NodeNeuronType;
const traitWithId = @import("root.zig").traitWithId;

pub const Serialized = struct {
    src_id: i64,
    tgt_id: i64,
    weight: f64,
    trait_id: ?i64,
    innov_num: i64,
    mut_num: f64,
    recurrent: bool,
    enabled: bool,
};

/// The Gene type in this system specifies a "Connection Gene."
/// Nodes are represented using the NNode struct, which serves as both a genotypic and phenotypic representation of nodes.
/// Genetic Representation of connections uses this special class because it calls for special operations better served
/// by a specific genetic representation.
/// A Gene object in this system specifies a link between two nodes along with an `innovation_num` which tells when
/// in the history of a population the gene first arose. This allows the system to track innovations and use those to
/// determine which organisms are compatible (i.e. in the same species).
/// A `mutation_num` gives a rough sense of how much mutation the gene has experienced since it originally appeared
/// (Since it was first innovated). In the current implementation the mutation number is the same as the weight.
pub const Gene = struct {
    /// The link between nodes.
    link: *Link,
    /// The current innovation number for this gene.
    innovation_num: i64,
    /// Represents the extent to which mutation has changed the link.
    mutation_num: f64,
    /// If true, the gene is enabled.
    is_enabled: bool,

    /// Initializes a new Gene from JSON (used when reading Genome from file).
    pub fn fromJson(allocator: std.mem.Allocator, value: Serialized, traits: []*Trait, nodes: []*NNode) !*Gene {
        const trait = traitWithId(value.trait_id orelse 0, traits);
        var in_node: *NNode = undefined;
        var out_node: *NNode = undefined;
        for (nodes) |node| {
            if (node.id == value.src_id) in_node = node;
            if (node.id == value.tgt_id) out_node = node;
        }
        if (trait) |t| {
            return .initConnectionGene(allocator, try .initWithTrait(
                allocator,
                t,
                value.weight,
                in_node,
                out_node,
                value.recurrent,
            ), value.innov_num, value.mut_num, value.enabled);
        } else {
            return .initConnectionGene(allocator, try .init(
                allocator,
                value.weight,
                in_node,
                out_node,
                value.recurrent,
            ), value.innov_num, value.mut_num, value.enabled);
        }
    }

    pub fn jsonStringify(self: Gene, jws: anytype) !void {
        try jws.beginObject();
        try jws.objectField("src_id");
        try jws.write(self.link.in_node.?.id);
        try jws.objectField("tgt_id");
        try jws.write(self.link.out_node.?.id);
        try jws.objectField("weight");
        try jws.write(self.link.cxn_weight);
        try jws.objectField("trait_id");
        try jws.write(if (self.link.trait != null) self.link.trait.?.id.? else null);
        try jws.objectField("innov_num");
        try jws.write(self.innovation_num);
        try jws.objectField("mut_num");
        try jws.write(self.mutation_num);
        try jws.objectField("recurrent");
        try jws.write(self.link.is_recurrent);
        try jws.objectField("enabled");
        try jws.write(self.is_enabled);
        try jws.endObject();
    }

    /// Initializes a new Gene.
    pub fn init(allocator: std.mem.Allocator, weight: f64, in_node: ?*NNode, out_node: ?*NNode, recurrent: bool, innovation_num: i64, mutation_num: f64) !*Gene {
        const gene: *Gene = try allocator.create(Gene);
        gene.* = .{
            .link = try Link.init(allocator, weight, in_node, out_node, recurrent),
            .innovation_num = innovation_num,
            .mutation_num = mutation_num,
            .is_enabled = true,
        };
        return gene;
    }

    /// Initializes a new Gene with a Trait.
    pub fn initWithTrait(allocator: std.mem.Allocator, trait: ?*Trait, weight: f64, in_node: ?*NNode, out_node: ?*NNode, recurrent: bool, innovation_num: i64, mutation_num: f64) !*Gene {
        const gene: *Gene = try allocator.create(Gene);
        gene.* = .{
            .link = try Link.initWithTrait(allocator, trait, weight, in_node, out_node, recurrent),
            .innovation_num = innovation_num,
            .mutation_num = mutation_num,
            .is_enabled = true,
        };
        return gene;
    }

    /// Initializes a new Gene by copying an existing Gene.
    pub fn initCopy(allocator: std.mem.Allocator, gene: *Gene, trait: ?*Trait, in_node: ?*NNode, out_node: ?*NNode) !*Gene {
        const new_gene: *Gene = try allocator.create(Gene);
        new_gene.* = .{
            .link = try Link.initWithTrait(allocator, trait, gene.link.cxn_weight, in_node, out_node, gene.link.is_recurrent),
            .innovation_num = gene.innovation_num,
            .mutation_num = gene.mutation_num,
            .is_enabled = true,
        };
        return new_gene;
    }

    /// Initializes a new Gene with the provided Link.
    pub fn initConnectionGene(allocator: std.mem.Allocator, link: *Link, innovation_num: i64, mutation_num: f64, enabled: bool) !*Gene {
        const self = try allocator.create(Gene);
        self.* = .{
            .link = link,
            .innovation_num = innovation_num,
            .mutation_num = mutation_num,
            .is_enabled = enabled,
        };
        return self;
    }

    /// Initializes a new Gene from file (used when reading Genome from plain text file).
    pub fn readFromFile(allocator: std.mem.Allocator, data: []const u8, traits: []*Trait, nodes: []*NNode) !*Gene {
        var trait_id: i64 = undefined;
        var in_node_id: i64 = undefined;
        var out_node_id: i64 = undefined;
        var innovation_num: i64 = undefined;
        var weight: f64 = undefined;
        var mut_num: f64 = undefined;
        var recurrent: bool = false;
        var enabled: bool = false;

        var split = std.mem.splitScalar(u8, data, ' ');

        var count: usize = 0;
        while (split.next()) |d| : (count += 1) {
            switch (count) {
                0 => trait_id = try std.fmt.parseInt(i64, d, 10),
                1 => in_node_id = try std.fmt.parseInt(i64, d, 10),
                2 => out_node_id = try std.fmt.parseInt(i64, d, 10),
                3 => weight = try std.fmt.parseFloat(f64, d),
                4 => recurrent = parseBool(d) orelse return error.MalformedGeneInGenomeFile,
                5 => innovation_num = try std.fmt.parseInt(i64, d, 10),
                6 => mut_num = try std.fmt.parseFloat(f64, d),
                7 => enabled = parseBool(d) orelse return error.MalformedGeneInGenomeFile,
                else => break,
            }
        }
        if (count < 7) return error.MalformedGeneInGenomeFile;
        var in_node: ?*NNode = null;
        var out_node: ?*NNode = null;
        for (nodes) |nd| {
            if (nd.id == in_node_id) in_node = nd;
            if (nd.id == out_node_id) out_node = nd;
        }
        const trait = traitWithId(trait_id, traits);
        if (trait != null) {
            const link = try Link.initWithTrait(allocator, trait, weight, in_node, out_node, recurrent);
            return Gene.initConnectionGene(allocator, link, innovation_num, mut_num, enabled);
        } else {
            const link = try Link.init(allocator, weight, in_node, out_node, recurrent);
            return Gene.initConnectionGene(allocator, link, innovation_num, mut_num, enabled);
        }
    }

    /// Frees all associated memory.
    pub fn deinit(self: *Gene, allocator: std.mem.Allocator) void {
        self.link.deinit(allocator);
        allocator.destroy(self);
    }

    /// Tests equality of Gene against another Gene.
    pub fn isEql(self: *Gene, g: *Gene) bool {
        if (self.innovation_num != g.innovation_num or self.mutation_num != g.mutation_num or self.is_enabled != g.is_enabled) {
            return false;
        }
        return self.link.isEql(g.link);
    }

    /// Formats Gene for printing to writer.
    pub fn format(self: Gene, writer: *std.Io.Writer) std.Io.Writer.Error!void {
        try writer.print("[Link ({d} ->{d}) INNOV ({d}, {d:.3}) Weight: {d:.3} ", .{
            self.link.in_node.?.id,
            self.link.out_node.?.id,
            self.innovation_num,
            self.mutation_num,
            self.link.cxn_weight,
        });
        if (self.link.trait != null) {
            try writer.print(" Link's trait_id: {any}", .{self.link.trait.?.id});
        }
        return writer.print("{s}{s} : {f}->{f}]", .{
            if (!self.is_enabled) " -DISABLED-" else "",
            if (self.link.is_recurrent) " -RECUR-" else "",
            self.link.in_node.?,
            self.link.out_node.?,
        });
    }
};

test "new Gene copy" {
    const allocator = std.testing.allocator;
    // init nodes
    var node1 = try NNode.init(allocator, 1, .input);
    defer node1.deinit(allocator);
    node1.activation_type = .null;
    var node2 = try NNode.init(allocator, 2, .output);
    defer node2.deinit(allocator);
    node2.activation_type = .sigmoid_steepened;

    // init trait
    var trait = try Trait.init(allocator, 8);
    defer trait.deinit(allocator);
    trait.id = 1;
    for (trait.params, 0..) |*p, i| {
        p.* = if (i == 0) 0.1 else 0;
    }

    // init gene1
    var g1 = try Gene.initWithTrait(allocator, trait, 3.2, node1, node2, true, 42, 5.2);
    defer g1.deinit(allocator);

    var g_copy = try Gene.initCopy(allocator, g1, trait, node1, node2);
    defer g_copy.deinit(allocator);

    // check for equality
    try std.testing.expectEqual(node1.id, g_copy.link.in_node.?.id);
    try std.testing.expectEqual(node2.id, g_copy.link.out_node.?.id);
    try std.testing.expectEqual(trait.id, g_copy.link.trait.?.id);
    try std.testing.expectEqual(trait.params, g_copy.link.trait.?.params);
    try std.testing.expectEqual(g1.innovation_num, g_copy.innovation_num);
    try std.testing.expectEqual(g1.link.cxn_weight, g_copy.link.cxn_weight);
    try std.testing.expectEqual(g1.mutation_num, g_copy.mutation_num);
    try std.testing.expectEqual(g1.is_enabled, g_copy.is_enabled);
}

/// Parses a boolean the way Go's `strconv.ParseBool` does (goNEAT plain-text genomes write genes' flags as `0`/`1`).
fn parseBool(s: []const u8) ?bool {
    const trimmed = std.mem.trim(u8, s, " \t\r\n");
    const true_values = [_][]const u8{ "1", "t", "T", "true", "TRUE", "True" };
    const false_values = [_][]const u8{ "0", "f", "F", "false", "FALSE", "False" };
    for (true_values) |v| if (std.mem.eql(u8, trimmed, v)) return true;
    for (false_values) |v| if (std.mem.eql(u8, trimmed, v)) return false;
    return null;
}

test "parseBool accepts goNEAT gene flags" {
    try std.testing.expectEqual(@as(?bool, true), parseBool("1"));
    try std.testing.expectEqual(@as(?bool, true), parseBool("true"));
    try std.testing.expectEqual(@as(?bool, true), parseBool("1\r"));
    try std.testing.expectEqual(@as(?bool, false), parseBool("0"));
    try std.testing.expectEqual(@as(?bool, false), parseBool("false"));
    try std.testing.expectEqual(@as(?bool, null), parseBool("yes"));
}
