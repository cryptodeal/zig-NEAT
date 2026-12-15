const std = @import("std");
const trait = @import("../trait.zig");
const neat_pop = @import("population.zig");
const root = @import("root.zig");
const opts = @import("../opts.zig");
const innov = @import("innovation.zig");
const net_node = @import("../network/nnode.zig");
const net_gene = @import("gene.zig");
const net_mimo = @import("mimo_gene.zig");
const utils = @import("../utils/utils.zig");
// TODO (@cryptodeal): Re-enable logger once properly implemented.
// const logger = @constCast(opts.logger);

const NodeActivationType = @import("../math/activations.zig").NodeActivationType;
const randSign = @import("../math/root.zig").randSign;
const getReadableFile = utils.getReadableFile;
const getWritableFile = utils.getWritableFile;
const Options = opts.Options;
const InnovationType = root.InnovationType;
const MutatorType = root.MutatorType;
const GenomeCompatibilityMethod = opts.GenomeCompatibilityMethod;
const Trait = trait.Trait;
// const TraitJSON = trait.TraitJSON;
const num_trait_params = trait.num_trait_params;
const NNode = net_node.NNode;
const NNodeSerialized = net_node.Serialized;
const NodeNeuronType = @import("../network/root.zig").NodeNeuronType;
const Network = @import("../network/network.zig").Network;
const Gene = net_gene.Gene;
const GeneSerialized = net_gene.Serialized;
const Link = @import("../network/link.zig").Link;
const MIMOControlGene = net_mimo.MIMOControlGene;
const MIMOControlGeneSerialized = net_mimo.Serialized;
const Innovation = innov.Innovation;
const Population = neat_pop.Population;
const readFile = utils.readFile;

/// The Genome ErrorSet.
pub const GenomeError = error{
    GenomeMissingPhenotype,
    GenomeHasNoNodes,
    GenomeHasNoGenes,
    WrongGeneCreated,
    GenomeTraitsCountMismatch,
    GenomeTraitsMismatch,
    GenomeHasNoTraits,
    GenomeHasNoTraitsOrGenes,
    GenomeNodesCountMismatch,
    GenomeNodesMismatch,
    GenomeNodesOutOfOrder,
    GenomeGenesCountMismatch,
    GenomeGenesMismatch,
    GenomeControlGenesCountMismatch,
    GenomeControlGenesMismatch,
    NetworkBuiltWithoutGenes,
    IncomingNodeNotFound,
    OutgoingNodeNotFound,
    GenomeMissingInputNode,
    GenomeMissingOutputNode,
    GenomeDuplicateGenes,
    GenomeConsecutiveGenesDisabled,
    GenomeFailedToResizeNodes,
    GenomeFailedToResizeGenes,
    GenomeHasNoTraitsOrNodes,
    GenomesHaveDifferentTraitsCount,
    NetworkMissingOutputs,
} || std.mem.Allocator.Error;

/// A Genome is the primary source of genotype information used to create a phenotype.
/// It contains 3 major constituents:
///.    1) A Vector of Traits
///
///.    2) A List of NNodes pointing to a Trait from (1)
///
///.    3) A List of Genes with Links that point to Traits from (1)
///
///.    4) A List of MIMO Control Genes with Links to different genome modules
///
/// (1) Reserved parameter space for future use.
///
/// (2) NNode specifications.
///
/// (3) Is the primary source of innovation in the evolutionary Genome.
///
/// (4) Control genes allows to receive inputs from multiple independent genome modules and output processed signal to the
///     multitude of output locations
///
/// Each Gene in (3) has a marker telling when it arose historically. Thus, these Genes can be used to speciate the
/// population, and the list of Genes provide an evolutionary history of innovation and link-building.
pub const Genome = struct {
    /// The Genome's Id.
    id: i64,
    /// The parameters conglomerations.
    traits: []*Trait,
    /// The list of NNodes for the network.
    nodes: []*NNode,
    /// The list of innovation-tracking genes.
    genes: []*Gene,
    /// The list of MIMO control genes.
    control_genes: ?[]*MIMOControlGene = null,
    /// Allows genome to be matched with its Network.
    phenotype: ?*Network = null,
    /// Allows fast lookup to determine if node with specific Id belongs to this Genome.
    node_by_id_map: std.AutoHashMapUnmanaged(i64, *NNode) = .empty,

    /// Initializes a new Genome.
    pub fn init(allocator: std.mem.Allocator, id: i64, t: []*Trait, n: []*NNode, g: []*Gene) !*Genome {
        const genome: *Genome = try allocator.create(Genome);
        genome.* = .{
            .control_genes = null,
            .id = id,
            .traits = t,
            .nodes = n,
            .genes = g,
            .node_by_id_map = .empty,
        };
        return genome;
    }

    /// Initializes a new modular Genome.
    pub fn initModular(allocator: std.mem.Allocator, id: i64, t: []*Trait, n: []*NNode, g: []*Gene, mimo: []*MIMOControlGene) !*Genome {
        var genome: *Genome = try Genome.init(allocator, id, t, n, g);
        genome.control_genes = mimo;
        return genome;
    }

    /// Initializes a new Genome with `in` inputs, `out` outputs, `n` out of `max_hidden` hidden units, and random
    /// connectivity. If `recurrent` is true then recurrent connections will be included. The last input is a bias
    /// `link_prob` is the probability of a link. The resulting Genome is not modular.
    pub fn initRand(allocator: std.mem.Allocator, rand: std.Random, new_id: i64, in: i64, out: i64, n: i64, max_hidden: i64, recurrent: bool, link_prob: f64, opt: *Options) !*Genome {
        const total_nodes = in + out + max_hidden;
        const matrix_dim = @as(usize, @intCast(total_nodes * total_nodes));

        // init cxn matrix (will be randomized)
        const cm = try allocator.alloc(bool, matrix_dim);
        defer allocator.free(cm);

        // no nodes above this number for genome
        const max_node = in + n;
        const first_output = @as(usize, @intCast(total_nodes - out + 1));

        // init dummy trait (used in future expansion of the system)
        var new_trait = try Trait.init(allocator, num_trait_params);
        errdefer new_trait.deinit(allocator);
        new_trait.id = 1;

        // step through cxn matrix, randomly assigning bits
        var count: usize = 0;
        while (count < matrix_dim) : (count += 1) {
            cm[count] = rand.float(f64) < link_prob;
        }

        var nodes: std.ArrayList(*NNode) = .empty;
        errdefer {
            for (nodes.items) |nd| nd.deinit(allocator);
            nodes.deinit(allocator);
        }
        // build input nodes (sensors get the Null activation; the last input is the bias)
        var i: usize = 1;
        while (i <= in) : (i += 1) {
            const new_node = try NNode.initSensor(allocator, @as(i64, @intCast(i)), i == in);
            new_node.trait = new_trait;
            nodes.append(allocator, new_node) catch |err| {
                new_node.deinit(allocator);
                return err;
            };
        }

        // build hidden nodes (random activation from the registered node activators)
        i = @as(usize, @intCast(in)) + 1;
        while (i <= in + n) : (i += 1) {
            const new_node = try NNode.init(allocator, @as(i64, @intCast(i)), .hidden);
            new_node.trait = new_trait;
            nodes.append(allocator, new_node) catch |err| {
                new_node.deinit(allocator);
                return err;
            };
            new_node.activation_type = try opt.randomNodeActivationType(rand);
        }

        // build the output nodes
        i = first_output;
        while (i <= total_nodes) : (i += 1) {
            const new_node = try NNode.init(allocator, @as(i64, @intCast(i)), .output);
            new_node.trait = new_trait;
            nodes.append(allocator, new_node) catch |err| {
                new_node.deinit(allocator);
                return err;
            };
        }

        //
        //    i i i n n n n n n n n n n n n n n n n . . . . . . . . o o o o
        //    |                                   |                 ^     |
        //    |<----------- max_node ------------>|                 |     |
        //    |                                                     |     |
        //    |<-----------------------total_nodes -----------------|---->|
        //                                                          |
        //                                                          |
        //     first_output ----------------------------------------+
        //
        //
        var genes: std.ArrayList(*Gene) = .empty;
        errdefer {
            for (genes.items) |g| g.deinit(allocator);
            genes.deinit(allocator);
        }
        var in_node: ?*NNode = null;
        var out_node: ?*NNode = null;
        // step through cxn matrix, creating cxn genes
        count = 0;
        var flag_recurrent: bool = false;
        var col: usize = 1;
        while (col <= total_nodes) : (col += 1) {
            var row: usize = 1;
            while (row <= total_nodes) : (row += 1) {
                // only try create link if in matrix and not leading to sensor
                if (cm[count] and col > in and (col <= max_node or col >= first_output) and (row <= max_node or row >= first_output)) {
                    // if recurrent, create the cxn (gene) no matter what
                    var create_gene = true;
                    if (col > row) {
                        flag_recurrent = false;
                    } else {
                        flag_recurrent = true;
                        if (!recurrent) {
                            // skip recurrent cxns
                            create_gene = false;
                        }
                    }

                    // add new cxn (gene) to genome
                    if (create_gene) {
                        // retrieve nodes
                        i = 0;
                        while (i < nodes.items.len and (in_node == null or out_node == null)) : (i += 1) {
                            const node_id = nodes.items[i].id;
                            if (node_id == row) {
                                in_node = nodes.items[i];
                            }
                            if (node_id == col) {
                                out_node = nodes.items[i];
                            }
                        }
                        // create gene
                        const weight: f64 = @as(f64, @floatFromInt(randSign(i32, rand))) * rand.float(f64);
                        const gene = try Gene.initWithTrait(allocator, new_trait, weight, in_node, out_node, flag_recurrent, @as(i64, @intCast(count)), weight);

                        // add gene to genome
                        genes.append(allocator, gene) catch |err| {
                            gene.deinit(allocator);
                            return err;
                        };
                    }
                }
                count += 1; // increment count
                // reset nodes
                in_node = null;
                out_node = null;
            }
        }

        var traits = try allocator.alloc(*Trait, 1);
        errdefer allocator.free(traits);
        traits[0] = new_trait;
        const nodes_slice = try nodes.toOwnedSlice(allocator);
        errdefer {
            for (nodes_slice) |nd| nd.deinit(allocator);
            allocator.free(nodes_slice);
        }
        const genes_slice = try genes.toOwnedSlice(allocator);
        errdefer {
            for (genes_slice) |g| g.deinit(allocator);
            allocator.free(genes_slice);
        }
        return Genome.init(allocator, new_id, traits, nodes_slice, genes_slice);
    }

    /// Frees all associated memory.
    pub fn deinit(self: *Genome, allocator: std.mem.Allocator) void {
        self.node_by_id_map.deinit(allocator);
        if (self.phenotype) |phenotype| phenotype.deinit(allocator);
        for (self.genes) |gene| gene.deinit(allocator);
        allocator.free(self.genes);
        for (self.nodes) |node| node.deinit(allocator);
        allocator.free(self.nodes);
        for (self.traits) |t| t.deinit(allocator);
        if (self.control_genes) |control_genes| {
            for (control_genes) |cg| cg.deinit(allocator);
            allocator.free(control_genes);
        }
        allocator.free(self.traits);
        allocator.destroy(self);
    }

    /// Formats Genome for printing to writer.
    pub fn format(self: Genome, writer: *std.Io.Writer) std.Io.Writer.Error!void {
        try writer.print("GENOME START\nNodes:\n", .{});
        for (self.nodes) |n| {
            var node_type: []const u8 = undefined;
            switch (n.neuron_type) {
                .input => node_type = "I",
                .output => node_type = "O",
                .bias => node_type = "B",
                .hidden => node_type = "H",
            }
            try writer.print("\t{s}{f} \n", .{ node_type, n });
        }
        try writer.print("Genes:\n", .{});
        for (self.genes) |gn| {
            try writer.print("\t{f}\n", .{gn});
        }
        try writer.print("Traits:\n", .{});
        for (self.traits) |t| {
            try writer.print("\t{f}\n", .{t});
        }
        return writer.print("GENOME END", .{});
    }

    /// Returns the count of non-disabled Genes.
    pub fn extrons(self: *Genome) i64 {
        var total: i64 = 0;
        for (self.genes) |gene| {
            if (gene.is_enabled) total += 1;
        }
        return total;
    }

    /// Tests equality of Genome against another Genome.
    pub fn isEql(self: *Genome, og: *Genome) !bool {
        if (self.traits.len != og.traits.len) {
            // TODO (@cryptodeal): Re-enable logger once properly implemented.
            // logger.err("traits count mismatch: {d} != {d}", .{ self.traits.len, og.traits.len }, @src());
            return GenomeError.GenomeTraitsCountMismatch;
        }
        for (og.traits, 0..) |tr, i| {
            if (!tr.isEql(self.traits[i])) {
                // TODO (@cryptodeal): Re-enable logger once properly implemented.
                // logger.err("traits mismatch, expected: {any}, but found: {any}", .{ tr, self.traits[i] }, @src());
                return GenomeError.GenomeTraitsMismatch;
            }
        }
        if (self.nodes.len != og.nodes.len) {
            // TODO (@cryptodeal): Re-enable logger once properly implemented.
            // logger.err("nodes count mismatch: {d} != {d}", .{ self.nodes.len, og.nodes.len }, @src());
            return GenomeError.GenomeNodesCountMismatch;
        }
        for (og.nodes, 0..) |nd, i| {
            if (!nd.isEql(self.nodes[i])) {
                // TODO (@cryptodeal): Re-enable logger once properly implemented.
                // logger.err("nodes mismatch, expected: {any}\n, but found: {any}", .{ nd, self.nodes[i] }, @src());
                return GenomeError.GenomeNodesMismatch;
            }
        }
        if (self.genes.len != og.genes.len) {
            // TODO (@cryptodeal): Re-enable logger once properly implemented.
            // logger.err("genes count mismatch: {d} != {d}", .{ self.genes.len, og.genes.len }, @src());
            return GenomeError.GenomeGenesCountMismatch;
        }
        for (og.genes, 0..) |gen, i| {
            if (!gen.isEql(self.genes[i])) {
                // TODO (@cryptodeal): Re-enable logger once properly implemented.
                // logger.err("genes mismatch, expected: {any}\n, but found: {any}", .{ gen, self.nodes[i] }, @src());
                return GenomeError.GenomeGenesMismatch;
            }
        }
        if ((self.control_genes == null and og.control_genes != null) or (self.control_genes != null and og.control_genes == null)) {
            // TODO (@cryptodeal): Re-enable logger once properly implemented.
            // logger.err("control genes mismatch: {any} != {any}", .{ self.control_genes, og.control_genes }, @src());
            return GenomeError.GenomeControlGenesMismatch;
        }
        if (self.control_genes != null and og.control_genes != null) {
            if (self.control_genes.?.len != og.control_genes.?.len) {
                // TODO (@cryptodeal): Re-enable logger once properly implemented.
                // logger.err("control genes count mismatch: {d} != {d}", .{ self.control_genes.?.len, og.control_genes.?.len }, @src());
                return GenomeError.GenomeControlGenesCountMismatch;
            }
            for (og.control_genes.?, 0..) |cg, i| {
                if (!cg.isEql(self.control_genes.?[i])) {
                    // TODO (@cryptodeal): Re-enable logger once properly implemented.
                    // logger.err("control genes mismatch, expected: {any}\n, but found: {any}", .{ cg, self.control_genes.?[i] }, @src());
                    return GenomeError.GenomeControlGenesMismatch;
                }
            }
        }

        return true;
    }

    /// Returns the Id of the final NNode in this Genome.
    pub fn getLastNodeId(self: *Genome) !i64 {
        if (self.nodes.len == 0) {
            // TODO (@cryptodeal): Re-enable logger once properly implemented.
            // logger.err("Genome has no nodes", .{}, @src());
            return GenomeError.GenomeHasNoNodes;
        }
        var id: i64 = self.nodes[self.nodes.len - 1].id;
        if (self.control_genes != null) {
            for (self.control_genes.?) |cg| {
                if (cg.control_node.id > id) {
                    id = cg.control_node.id;
                }
            }
        }
        return id;
    }

    /// Returns innovation number of last gene in Genome + 1
    pub fn getNextGeneInnovNum(self: *Genome) !i64 {
        var inn_num: i64 = 0;
        if (self.genes.len > 0) {
            inn_num = self.genes[self.genes.len - 1].innovation_num;
        } else {
            // TODO (@cryptodeal): Re-enable logger once properly implemented.
            // logger.err("Genome has no genes", .{}, @src());
            return GenomeError.GenomeHasNoGenes;
        }
        // check control genes (if any)
        if (self.control_genes != null and self.control_genes.?.len > 0) {
            const c_inn_num: i64 = self.control_genes.?[self.control_genes.?.len - 1].innovation_num;
            if (c_inn_num > inn_num) {
                inn_num = c_inn_num;
            }
        }
        return inn_num + 1;
    }

    pub fn addNode(self: *Genome, allocator: std.mem.Allocator, node: *NNode) !void {
        self.nodes = try nodeInsert(allocator, self.nodes, node);
        try self.mapNodeId(allocator, node);
    }

    pub fn addNodes(self: *Genome, allocator: std.mem.Allocator, nodes: []*NNode) !void {
        for (nodes) |n| try self.addNode(allocator, n);
    }

    pub fn mapNodeId(self: *Genome, allocator: std.mem.Allocator, node: *NNode) !void {
        try self.node_by_id_map.put(allocator, node.id, node);
    }

    /// Returns the complexity of the phenotype (Network) this Genome expresses: the number of nodes plus the
    /// number of links, counting only enabled genes and enabled MIMO control genes (as `genesis` does). Equal to
    /// `Network.complexity()` of the phenotype, but doesn't require the phenotype to be built.
    pub fn complexity(self: *Genome) usize {
        var res: usize = self.nodes.len;
        for (self.genes) |g| {
            if (g.is_enabled) res += 1;
        }
        if (self.control_genes) |control_genes| {
            for (control_genes) |cg| {
                if (cg.is_enabled) res += 1 + cg.control_node.incoming.items.len + cg.control_node.outgoing.items.len;
            }
        }
        return res;
    }

    /// Returns true if this Genome already includes provided NNode.
    pub fn hasNode(self: *Genome, node: ?*NNode) !bool {
        if (node == null) {
            return false;
        }
        const id = try self.getLastNodeId();
        if (node.?.id > id) {
            return false;
        }
        for (self.nodes) |n| {
            if (n.id == node.?.id) {
                return true;
            }
        }
        return false;
    }

    /// Returns true if this Genome already includes provided Gene.
    pub fn hasGene(self: *Genome, gene: *Gene) !bool {
        const inn = try self.getNextGeneInnovNum();
        if (gene.innovation_num >= inn) {
            // gene has innovation num greater than found in this genome;
            // this means that this gene is not from this genome lineage
            return false;
        }
        // find genetically equal link in this genome to the provided gene
        for (self.genes) |g| {
            if (g.link.isGeneticallyEql(gene.link)) {
                return true;
            }
        }
        return false;
    }

    /// Generates a Network phenotype from this Genome with specified Id.
    pub fn genesis(self: *Genome, allocator: std.mem.Allocator, net_id: i64) !*Network {
        var in_list: std.ArrayList(*NNode) = .empty;
        errdefer in_list.deinit(allocator);
        var out_list: std.ArrayList(*NNode) = .empty;
        errdefer out_list.deinit(allocator);
        var all_list: std.ArrayList(*NNode) = .empty;
        errdefer all_list.deinit(allocator);

        var new_node: *NNode = undefined;
        // create the network nodes
        for (self.nodes) |n| {
            new_node = try NNode.initCopy(allocator, n, n.trait);
            if (n.neuron_type == .input or n.neuron_type == .bias) {
                try in_list.append(allocator, new_node);
            } else if (n.neuron_type == .output) {
                try out_list.append(allocator, new_node);
            }
            try all_list.append(allocator, new_node);
            n.phenotype_analogue = new_node;
        }

        if (self.genes.len == 0) {
            // TODO (@cryptodeal): Re-enable logger once properly implemented.
            // logger.err("network built without GENES; the result can be unpredictable", .{}, @src());
            return GenomeError.NetworkBuiltWithoutGenes;
        }

        if (out_list.items.len == 0) {
            // TODO (@cryptodeal): Re-enable logger once properly implemented.
            // logger.err("network without OUTPUTS; the result can be unpredictable. Genome: {any}", .{self}, @src());
            return GenomeError.NetworkMissingOutputs;
        }

        var in_node: *NNode = undefined;
        var out_node: *NNode = undefined;
        var cur_link: *Link = undefined;
        var new_link: *Link = undefined;
        // walk through genes, creating links
        for (self.genes) |gn| {
            if (gn.is_enabled) {
                cur_link = gn.link;
                in_node = cur_link.in_node.?.phenotype_analogue;
                out_node = cur_link.out_node.?.phenotype_analogue;
                // NOTE: This line could be run through a recurrence check if desired
                // (no need to in the current implementation of NEAT)
                new_link = try Link.initWithTrait(allocator, cur_link.trait, cur_link.cxn_weight, in_node, out_node, cur_link.is_recurrent);

                // add link to the connected nodes
                try out_node.incoming.append(allocator, new_link);
                try in_node.outgoing.append(allocator, new_link);
            }
        }

        var new_net: *Network = undefined;
        if (self.control_genes == null or self.control_genes.?.len == 0) {
            new_net = try Network.init(allocator, try in_list.toOwnedSlice(allocator), try out_list.toOwnedSlice(allocator), try all_list.toOwnedSlice(allocator), net_id);
        } else {
            // create MIMO control genes
            var c_nodes: std.ArrayList(*NNode) = .empty;
            for (self.control_genes.?) |cg| {
                if (cg.is_enabled) {
                    const new_copy_node = try NNode.initCopy(allocator, cg.control_node, cg.control_node.trait);
                    // connect inputs
                    for (cg.control_node.incoming.items) |l| {
                        in_node = l.in_node.?.phenotype_analogue;
                        out_node = new_copy_node;
                        new_link = try Link.init(allocator, l.cxn_weight, in_node, out_node, false);
                        // only incoming to control node
                        try out_node.incoming.append(allocator, new_link);
                    }
                    // connect outputs
                    for (cg.control_node.outgoing.items) |l| {
                        in_node = new_copy_node;
                        out_node = l.out_node.?.phenotype_analogue;
                        new_link = try Link.init(allocator, l.cxn_weight, in_node, out_node, false);
                        // only outgoing from control node
                        try in_node.outgoing.append(allocator, new_link);
                    }

                    // store control node
                    try c_nodes.append(allocator, new_copy_node);
                }
            }

            new_net = try Network.initModular(allocator, try in_list.toOwnedSlice(allocator), try out_list.toOwnedSlice(allocator), try all_list.toOwnedSlice(allocator), try c_nodes.toOwnedSlice(allocator), net_id);
        }
        // free memory before initializing updated Graph
        if (self.phenotype != null) {
            self.phenotype.?.deinit(allocator);
        }
        self.phenotype = new_net;
        return new_net;
    }

    /// Initializes a new Genome with the specified Id by copying an existing Genome.
    pub fn duplicate(self: *Genome, allocator: std.mem.Allocator, new_id: i64) !*Genome {
        // duplicate the traits
        var traits_dup = try allocator.alloc(*Trait, self.traits.len);
        for (self.traits, 0..) |tr, i| {
            traits_dup[i] = try Trait.initCopy(allocator, tr);
        }

        // duplicate NNodes
        var nodes_dup = try allocator.alloc(*NNode, self.nodes.len);
        for (self.nodes, 0..) |nd, i| {
            // find duplicate of the trait node points to
            var assoc_trait = nd.trait;
            if (assoc_trait) |at| {
                assoc_trait = root.traitWithId(at.id.?, traits_dup);
            }
            nodes_dup[i] = try NNode.initCopy(allocator, nd, assoc_trait);
        }

        // duplicate Genes
        var genes_dup = try allocator.alloc(*Gene, self.genes.len);
        for (self.genes, 0..) |gn, i| {
            // find nodes connected by gene's link
            const in_node = root.nodeWithId(gn.link.in_node.?.id, nodes_dup);
            if (in_node == null) {
                // TODO (@cryptodeal): Re-enable logger once properly implemented.
                // logger.err("incoming node: {d} not found for gene {any}", .{ gn.link.in_node.?.id, gn }, @src());
                return GenomeError.IncomingNodeNotFound;
            }
            const out_node = root.nodeWithId(gn.link.out_node.?.id, nodes_dup);
            if (out_node == null) {
                // TODO (@cryptodeal): Re-enable logger once properly implemented.
                // logger.err("outgoing node: {d} not found for gene {any}", .{ gn.link.out_node.?.id, gn }, @src());
                return GenomeError.OutgoingNodeNotFound;
            }
            // Find the duplicate of trait associated with this gene
            var assoc_trait = gn.link.trait;
            if (assoc_trait) |at| {
                assoc_trait = root.traitWithId(at.id.?, traits_dup);
            }
            genes_dup[i] = try Gene.initCopy(allocator, gn, assoc_trait, in_node, out_node);
        }

        if (self.control_genes == null or self.control_genes.?.len == 0) {
            // If no MIMO control genes return plain genome
            return Genome.init(allocator, new_id, traits_dup, nodes_dup, genes_dup);
        } else {
            // Duplicate MIMO Control Genes and build modular genome
            var control_genes_dup = try allocator.alloc(*MIMOControlGene, self.control_genes.?.len);
            for (self.control_genes.?, 0..) |cg, i| {
                // duplicate control node
                const control_node: *NNode = cg.control_node;
                // find duplicate of trait associated w control node
                var assoc_trait = control_node.trait;
                if (assoc_trait != null) {
                    assoc_trait = root.traitWithId(assoc_trait.?.id.?, traits_dup);
                }
                var node_copy = try NNode.initCopy(allocator, control_node, assoc_trait);
                // add incoming links
                for (control_node.incoming.items) |l| {
                    const in_node = root.nodeWithId(l.in_node.?.id, nodes_dup);
                    if (in_node == null) {
                        std.log.debug("incoming node: {d} not found for control node: {d}\n", .{ l.in_node.?.id, control_node.id });
                        return GenomeError.IncomingNodeNotFound;
                    }
                    const new_in_link = try Link.initCopy(allocator, l, in_node.?, node_copy);
                    try node_copy.incoming.append(allocator, new_in_link);
                }
                // add outgoing links
                for (control_node.outgoing.items) |l| {
                    const out_node = root.nodeWithId(l.out_node.?.id, nodes_dup);
                    if (out_node == null) {
                        std.log.debug("outgoing node: {d} not found for control node: {d}\n", .{ l.out_node.?.id, control_node.id });
                        return GenomeError.OutgoingNodeNotFound;
                    }
                    const new_out_link = try Link.initCopy(allocator, l, node_copy, out_node.?);
                    try node_copy.outgoing.append(allocator, new_out_link);
                }

                // add MIMO control gene
                control_genes_dup[i] = try MIMOControlGene.initCopy(allocator, cg, node_copy);
            }
            return Genome.initModular(allocator, new_id, traits_dup, nodes_dup, genes_dup, control_genes_dup);
        }
    }

    /// For debugging: A number of tests can be run on a Genome to check its integrity.
    /// Note: Some of these tests do not indicate a bug, but rather are meant to be used
    /// to detect specific system states.
    pub fn verify(self: *Genome) !bool {
        if (self.genes.len == 0) {
            std.log.debug("Genome has no Genes\n", .{});
            return GenomeError.GenomeHasNoGenes;
        }
        if (self.nodes.len == 0) {
            std.log.debug("Genome has no Nodes\n", .{});
            return GenomeError.GenomeHasNoNodes;
        }
        if (self.traits.len == 0) {
            std.log.debug("Genome has no Traits\n", .{});
            return GenomeError.GenomeHasNoTraits;
        }

        // check each Gene's nodes
        for (self.genes) |gn| {
            const in_node = gn.link.in_node.?;
            const out_node = gn.link.out_node.?;
            var input_found = false;
            var out_found = false;
            var i: usize = 0;
            while (i < self.nodes.len and (!input_found or !out_found)) : (i += 1) {
                if (in_node.id == self.nodes[i].id) {
                    input_found = true;
                }
                if (out_node.id == self.nodes[i].id) {
                    out_found = true;
                }
            }

            // check results
            if (!input_found) {
                std.log.debug("missing input node of gene in the genome nodes list\n", .{});
                return GenomeError.GenomeMissingInputNode;
            }
            if (!out_found) {
                std.log.debug("missing output node of gene in the genome nodes list\n", .{});
                return GenomeError.GenomeMissingOutputNode;
            }
        }
        // validate node's in order
        var last_id: i64 = 0;
        for (self.nodes) |n| {
            if (n.id < last_id) {
                std.log.debug("nodes out of order in genome\n", .{});
                return GenomeError.GenomeNodesOutOfOrder;
            }
            last_id = n.id;
        }

        // validate no duplicate Genes
        for (self.genes) |gn| {
            for (self.genes) |gn2| {
                if (!std.meta.eql(gn, gn2) and gn.link.isGeneticallyEql(gn2.link)) {
                    std.log.debug("duplicate genes found: {f} == {f}\n", .{ gn, gn2 });
                    return GenomeError.GenomeDuplicateGenes;
                }
            }
        }

        // check for consecutive disabled
        // N.B. this isn't necessarily bad... (but it's probably not ideal)
        if (self.nodes.len > 500) {
            var disabled = false;
            for (self.genes) |gn| {
                if (!gn.is_enabled and disabled) {
                    std.log.debug("two gene disables in a row\n", .{});
                    return GenomeError.GenomeConsecutiveGenesDisabled;
                }
                disabled = !gn.is_enabled;
            }
        }

        return true;
    }

    pub fn nodeInsert(allocator: std.mem.Allocator, nodes: []*NNode, n: ?*NNode) ![]*NNode {
        var used_nodes = nodes;
        if (n == null) {
            // TODO (@cryptodeal): Re-enable logger once properly implemented.
            // logger.warn("GENOME: attempting to insert NIL node into genome nodes, recovered\n", .{}, @src());
            return used_nodes;
        }
        var idx: usize = used_nodes.len;
        // quick insert @ beginning or end
        if (idx == 0 or n.?.id >= used_nodes[idx - 1].id) {
            if (allocator.resize(used_nodes, idx + 1)) {
                used_nodes.len = idx + 1;
                // append last
                used_nodes[used_nodes.len - 1] = n.?;
                return used_nodes;
            }
            var tmp_nodes: std.ArrayList(*NNode) = .fromOwnedSlice(used_nodes);
            try tmp_nodes.append(allocator, n.?);
            return tmp_nodes.toOwnedSlice(allocator);
        } else if (n.?.id <= used_nodes[0].id) {
            // insert first
            idx = 0;
        }
        // find split idx
        var i: usize = idx;
        while (i > 0) {
            i -= 1;
            if (n.?.id == used_nodes[i].id) {
                idx = i;
                break;
            } else if (n.?.id > used_nodes[i].id) {
                idx = i + 1; // previous
                break;
            }
        }
        var new_nodes: std.ArrayList(*NNode) = .empty;
        try new_nodes.appendSlice(allocator, used_nodes[0..idx]);
        try new_nodes.append(allocator, n.?);
        try new_nodes.appendSlice(allocator, used_nodes[idx..]);
        allocator.free(used_nodes);
        return new_nodes.toOwnedSlice(allocator);
    }

    pub fn geneInsert(allocator: std.mem.Allocator, genes: []*Gene, g: ?*Gene) ![]*Gene {
        var used_genes = genes;
        if (g == null) {
            // TODO (@cryptodeal): Re-enable logger once properly implemented.
            // logger.warn("GENOME: attempting to insert null Gene into genome Genes, recovered\n", .{}, @src());
            return used_genes;
        }
        var idx: usize = used_genes.len;
        // quick insert @ beginning or end
        if (idx == 0 or g.?.innovation_num >= used_genes[idx - 1].innovation_num) {
            if (allocator.resize(used_genes, idx + 1)) {
                used_genes.len = idx + 1;
                // append last
                used_genes[used_genes.len - 1] = g.?;
                return used_genes;
            }
            var tmp_genes: std.ArrayList(*Gene) = .fromOwnedSlice(used_genes);
            try tmp_genes.append(allocator, g.?);
            return tmp_genes.toOwnedSlice(allocator);
        } else if (g.?.innovation_num <= used_genes[0].innovation_num) {
            // insert first
            idx = 0;
        }
        // find split idx
        var i: usize = idx;
        while (i > 0) {
            i -= 1;
            if (g.?.innovation_num == used_genes[i].innovation_num) {
                idx = i;
                break;
            } else if (g.?.innovation_num > used_genes[i].innovation_num) {
                idx = i + 1; // previous
                break;
            }
        }

        var new_genes: std.ArrayList(*Gene) = .empty;
        try new_genes.appendSlice(allocator, used_genes[0..idx]);
        try new_genes.append(allocator, g.?);
        try new_genes.appendSlice(allocator, used_genes[idx..]);
        allocator.free(used_genes);
        return new_genes.toOwnedSlice(allocator);
    }

    /// This function gives a measure of compatibility between two Genomes by computing a linear combination of three
    /// characterizing variables of their compatibility. The three variables represent PERCENT DISJOINT GENES,
    /// PERCENT EXCESS GENES, MUTATIONAL DIFFERENCE WITHIN MATCHING GENES. So the formula for compatibility
    /// is:  disjoint_coeff * pdg + excess_coeff * peg + mutdiff_coeff * mdmg
    /// The three coefficients are global system parameters.
    /// The bigger returned value the less compatible the genomes.
    ///
    /// Fully compatible genomes has 0.0 returned.
    pub fn compatability(self: *Genome, og: *Genome, opt: *Options) f64 {
        return switch (opt.gen_compat_method) {
            .linear => self.compatLinear(og, opt),
            .fast => self.compatFast(og, opt),
        };
    }

    /// The compatibility checking method with linear performance depending on the size of the lognest genome in comparison.
    /// When genomes are small this method is compatible in performance with Genome#compatFast method.
    /// The compatibility formula remains the same: disjoint_coeff * pdg + excess_coeff * peg + mutdiff_coeff * mdmg
    /// where: pdg - PERCENT DISJOINT GENES, peg - PERCENT EXCESS GENES, and mdmg - MUTATIONAL DIFFERENCE WITHIN MATCHING GENES
    ///
    /// Fully compatible genomes has 0.0 returned.
    pub fn compatLinear(self: *Genome, og: *Genome, opt: *Options) f64 {
        var num_disjoint: f64 = 0.0;
        var num_excess: f64 = 0.0;
        var mut_diff_total: f64 = 0.0;
        var num_matching: f64 = 0.0;
        const size_1 = self.genes.len;
        const size_2 = og.genes.len;
        var max_genome_size = size_2;
        if (size_1 > size_2) {
            max_genome_size = size_1;
        }
        var gene_1: *Gene = undefined;
        var gene_2: *Gene = undefined;
        var i: usize = 0;
        var i_1: usize = 0;
        var i_2: usize = 0;
        while (i < max_genome_size) : (i += 1) {
            if (i_1 >= size_1) {
                num_excess += 1.0;
                i_2 += 1;
            } else if (i_2 >= size_2) {
                num_excess += 1.0;
                i_1 += 1;
            } else {
                gene_1 = self.genes[i_1];
                gene_2 = og.genes[i_2];
                const p1_innov = gene_1.innovation_num;
                const p2_innov = gene_2.innovation_num;

                if (p1_innov == p2_innov) {
                    num_matching += 1.0;
                    const mut_diff = @abs(gene_1.mutation_num - gene_2.mutation_num);
                    mut_diff_total += mut_diff;
                    i_1 += 1;
                    i_2 += 1;
                } else if (p1_innov < p2_innov) {
                    i_1 += 1;
                    num_disjoint += 1.0;
                } else if (p2_innov < p1_innov) {
                    i_2 += 1;
                    num_disjoint += 1.0;
                }
            }
        }
        const comp = opt.disjoint_coeff * num_disjoint + opt.excess_coeff * num_excess + opt.mut_diff_coeff * (mut_diff_total / num_matching);
        return comp;
    }

    /// The faster version of genome compatibility checking. The compatibility check will start from the end of genome where
    /// the most of disparities are located - the novel genes with greater innovation ID are always attached at the end (see geneInsert).
    /// This has the result of complicating the routine because we must now invoke additional logic to determine which genes
    /// are excess and when the first disjoint gene is found. This is done with an extra integer:
    ///
    /// * excessGenesSwitch=0 // indicates to the loop that it is handling the first gene.
    ///
    /// * excessGenesSwitch=1 // Indicates that the first gene was excess and on genome 1.
    ///
    /// * excessGenesSwitch=2 // Indicates that the first gene was excess and on genome 2.
    ///
    /// * excessGenesSwitch=3 // Indicates that there are no more excess genes.
    ///
    /// The compatibility formula remains the same: disjoint_coeff * pdg + excess_coeff * peg + mutdiff_coeff * mdmg
    /// where: pdg - PERCENT DISJOINT GENES, peg - PERCENT EXCESS GENES, and mdmg - MUTATIONAL DIFFERENCE WITHIN MATCHING GENES
    ///
    /// Fully compatible genomes has 0.0 returned.
    pub fn compatFast(self: *Genome, og: *Genome, opt: *Options) f64 {
        const list1_count = self.genes.len;
        const list2_count = og.genes.len;
        // test edge cases
        if (list1_count == 0 and list2_count == 0) {
            // both lists are empty; no disparities so genomes are compatible
            return 0;
        }
        if (list1_count == 0) {
            // all list2 genes are excess
            return @as(f64, @floatFromInt(list2_count)) * opt.excess_coeff;
        }
        if (list2_count == 0) {
            // all list1 genes are excess
            return @as(f64, @floatFromInt(list1_count)) * opt.excess_coeff;
        }

        var excess_genes_switch: usize = 0;
        var num_matching: usize = 0;
        var compat: f64 = 0.0;
        var mut_diff: f64 = 0.0;
        var list1_idx = @as(i64, @intCast(list1_count)) - 1;
        var list2_idx = @as(i64, @intCast(list2_count)) - 1;
        var gene_1: *Gene = self.genes[@intCast(list1_idx)];
        var gene_2: *Gene = og.genes[@intCast(list2_idx)];
        while (true) {
            if (gene_2.innovation_num > gene_1.innovation_num) {
                // most common test cases @ top for perf
                if (excess_genes_switch == 3) {
                    // no more excess genes; mismatch must be disjoint
                    compat += opt.disjoint_coeff;
                } else if (excess_genes_switch == 2) {
                    // another excess gene on genome 2
                    compat += opt.excess_coeff;
                } else if (excess_genes_switch == 1) {
                    // found first non-excess gene
                    excess_genes_switch = 3;
                    compat += opt.disjoint_coeff;
                } else {
                    // first gene is excess and on genome 2
                    excess_genes_switch = 2;
                    compat += opt.excess_coeff;
                }
                // move to next gene in list2
                list2_idx -= 1;
            } else if (gene_1.innovation_num == gene_2.innovation_num) {
                // no more excess genes
                // for perf, faster to set this every time than test if `excess_genes_switch == 3`
                excess_genes_switch = 3;

                // matching genes; increase compat by `mutation_num difference * coeff`
                mut_diff += @abs(gene_1.mutation_num - gene_2.mutation_num);
                num_matching += 1;

                // move to next gene in both lists
                list1_idx -= 1;
                list2_idx -= 1;
            } else {
                // most common test cases @ top for perf
                if (excess_genes_switch == 3) {
                    // no more excess genes; mismatch must be disjoint
                    compat += opt.disjoint_coeff;
                } else if (excess_genes_switch == 1) {
                    // another excess gene on genome 1
                    compat += opt.excess_coeff;
                } else if (excess_genes_switch == 2) {
                    // found the first non-excess gene
                    excess_genes_switch = 3;
                    compat += opt.disjoint_coeff;
                } else {
                    // first gene is excess; gene belongs to genome 1
                    excess_genes_switch = 1;
                    compat += opt.excess_coeff;
                }
                // move to next gene in list1
                list1_idx -= 1;
            }

            // check if reached end of either list
            if (list1_idx < 0) {
                // all remaining list2 genes are disjoint
                compat += @as(f64, @floatFromInt(list2_idx + 1)) * opt.disjoint_coeff;
                break;
            }
            if (list2_idx < 0) {
                // all remaining list2 genes are disjoint
                compat += @as(f64, @floatFromInt(list1_idx + 1)) * opt.disjoint_coeff;
                break;
            }
            gene_1 = self.genes[@intCast(list1_idx)];
            gene_2 = og.genes[@intCast(list2_idx)];
        }
        if (num_matching > 0) {
            compat += mut_diff * opt.mut_diff_coeff / @as(f64, @floatFromInt(num_matching));
        }
        return compat;
    }

    /// Mutate the genome by adding connections to disconnected sensors (input, bias type neurons).
    /// The reason this mutator is important is that if we can start NEAT with some inputs disconnected,
    /// then we can allow NEAT to decide which inputs are important.
    /// This process has two good effects:
    ///
    ///.    (1) You can start minimally even in problems with many inputs and
    ///
    ///.    (2) you don't need a priori knowledge of the important features of the domain.
    ///
    /// If all sensors already connected than do nothing.
    pub fn mutateConnectSensors(self: *Genome, allocator: std.mem.Allocator, io: std.Io, rand: std.Random, innovations: *Population, _: *Options) !bool {
        if (self.genes.len == 0) {
            // TODO (@cryptodeal): Re-enable logger once properly implemented.
            // logger.debug("GENOME ID: {d} ---- mutateConnectSensors FAILED; Genome has no Genes!", .{self.id}, @src());
            return false;
        }

        // find all sensors/outputs
        var sensors: std.ArrayList(*NNode) = .empty;
        defer sensors.deinit(allocator);
        var outputs: std.ArrayList(*NNode) = .empty;
        defer outputs.deinit(allocator);
        for (self.nodes) |n| {
            if (n.isSensor()) {
                try sensors.append(allocator, n);
            } else {
                try outputs.append(allocator, n);
            }
        }

        // find sensors not connected (if any)
        var disconnected_sensors: std.ArrayList(*NNode) = .empty;
        defer disconnected_sensors.deinit(allocator);
        for (sensors.items) |sensor| {
            var connected = false;
            // iterate over genes and count number of output cxns from given sensor
            for (self.genes) |gene| {
                if (gene.link.in_node.?.id == sensor.id) {
                    connected = true;
                    break;
                }
            }
            if (!connected) {
                // store disconnected sensor
                try disconnected_sensors.append(allocator, sensor);
            }
        }

        // if all sensors are connected - stop
        if (disconnected_sensors.items.len == 0) {
            // TODO (@cryptodeal): Re-enable logger once properly implemented.
            // logger.debug("GENOME ID: {d} ---- mutateConnectSensors FAILED; all sensors are connected!", .{self.id}, @src());
            return false;
        }

        // pick randomly from disconnected sensors
        const sensor = disconnected_sensors.items[rand.uintLessThan(usize, disconnected_sensors.items.len)];
        // add new links to chosen sensor, avoid duplicates
        var link_added = false;
        for (outputs.items) |output| {
            var found = false;
            for (self.genes) |gene| {
                if (gene.link.in_node.? == sensor and gene.link.out_node == output) {
                    found = true;
                    break;
                }
            }

            if (!found) {
                var gene: ?*Gene = null;
                // check whether this innovation already occurred in population
                var innovation_found = false;
                const known_innovations = try innovations.innovationsCopy(allocator, io);
                defer allocator.free(known_innovations);
                for (known_innovations) |inn| {
                    if (inn.innovation_type == .new_link and inn.in_node_id == sensor.id and inn.out_node_id == output.id and !inn.is_recurrent) {
                        gene = try Gene.initWithTrait(allocator, self.traits[inn.new_trait_num], inn.new_weight, sensor, output, false, inn.innovation_num, 0);
                        innovation_found = true;
                        break;
                    }
                }

                // the innovation is totally novel
                if (!innovation_found) {
                    // choose a random trait
                    const trait_num = rand.uintLessThan(usize, self.traits.len);
                    // choose the new weight
                    const new_weight = @as(f64, @floatFromInt(randSign(i32, rand))) * rand.float(f64) * 10.0;
                    // read next innovation id
                    const next_innov_id = innovations.getNextInnovationNumber();

                    // create new gene
                    gene = try Gene.initWithTrait(allocator, self.traits[trait_num], new_weight, sensor, output, false, next_innov_id, new_weight);

                    // add the innovation for created link
                    const new_innovation = try Innovation.initForLink(allocator, sensor.id, output.id, next_innov_id, new_weight, trait_num);
                    try innovations.storeInnovation(allocator, io, new_innovation);
                } else if (gene != null and try self.hasGene(gene.?)) {
                    // TODO (@cryptodeal): Re-enable logger once properly implemented.
                    // logger.info("GENOME: Connect sensors innovation found [{any}] in the same genome [{d}] for gene: {any}\n{any}", .{ innovation_found, self.id, gene, self }, @src());
                    gene.?.deinit(allocator);
                    return false;
                }

                // add the new Gene to the Genome
                if (gene != null) {
                    self.genes = try geneInsert(allocator, self.genes, gene.?);
                    link_added = true;
                }
            }
        }
        return link_added;
    }

    pub fn mutateAddLink(self: *Genome, allocator: std.mem.Allocator, io: std.Io, rand: std.Random, innovations: *Population, opt: *Options, generation: usize) !bool {
        const nodes_len = self.nodes.len;
        if (self.phenotype == null) {
            // build the phenotype (Network) on demand, using the generation as the network id (as goNEAT does)
            _ = try self.genesis(allocator, @as(i64, @intCast(generation)));
        } else if (nodes_len == 0) {
            // TODO (@cryptodeal): Re-enable logger once properly implemented.
            // logger.debug("GENOME ID: {d} ---- mutate add link FAILED; cannot add link to Genome missing nodes (NNode)!", .{self.id}, @src());
            return GenomeError.GenomeHasNoNodes;
        }

        // decide whether to make link recurrent
        var do_recur = false;
        if (rand.float(f64) < opt.recur_only_prob) {
            do_recur = true;
        }

        // find first non-sensor so the `to-node` won't look at sensors as destination
        var first_non_sensor: usize = 0;
        for (self.nodes) |n| {
            if (n.isSensor()) first_non_sensor += 1 else break;
        }

        // tracks # of attempts to find unconnected pair
        var try_count: usize = 0;

        // iterate over nodes and try to add new link
        var node1: ?*NNode = null;
        var node2: ?*NNode = null;
        var found = false;
        while (try_count < opt.new_link_tries) {
            var node_num1: usize = 0;
            var node_num2: usize = 0;
            if (do_recur) {
                // 50% of prob to decide create a recurrent link (node X to node X)
                // 50% of a normal link (node X to node Y)
                var loop_recur = false;
                if (rand.float(f64) > 0.5) {
                    loop_recur = true;
                }
                if (loop_recur) {
                    node_num1 = first_non_sensor + rand.uintLessThan(usize, nodes_len - first_non_sensor); // only non-sensors
                    node_num2 = node_num1;
                } else {
                    while (node_num1 == node_num2) {
                        node_num1 = rand.uintLessThan(usize, nodes_len);
                        node_num2 = first_non_sensor + rand.uintLessThan(usize, nodes_len - first_non_sensor); // only NON SENSOR
                    }
                }
            } else {
                while (node_num1 == node_num2) {
                    node_num1 = rand.uintLessThan(usize, nodes_len);
                    node_num2 = first_non_sensor + rand.uintLessThan(usize, nodes_len - first_non_sensor); // only NON SENSOR
                }
            }
            // get corresponding nodes
            node1 = self.nodes[node_num1];
            node2 = self.nodes[node_num2];

            // check if link already exists (ALSO STOP @ END OF GENES!!!!)
            var link_exists = false;
            if (node2.?.isSensor()) {
                // don't allow SENSORS to get input
                link_exists = true;
            } else {
                for (self.genes) |gene| {
                    if (gene.link.in_node.?.id == node1.?.id and gene.link.out_node.?.id == node2.?.id and gene.link.is_recurrent == do_recur) {
                        // link already exists
                        link_exists = true;
                        break;
                    }
                }
            }

            if (!link_exists) {
                const thresh: i64 = @intCast(nodes_len * nodes_len);
                var count: i64 = 0;
                const recur_flag = self.phenotype.?.isRecurrent(node1.?.phenotype_analogue, node2.?.phenotype_analogue, &count, thresh);
                if (count > thresh) {
                    // TODO (@cryptodeal): Re-enable logger once properly implemented.
                    // logger.debug("GENOME: LOOP DETECTED DURING A RECURRENCY CHECK -> node in: {any} <-> node out: {any}", .{ node1.?.phenotype_analogue, node2.?.phenotype_analogue }, @src());
                }

                // Make sure it finds the right kind of link (recurrent or not)
                if ((!recur_flag and do_recur) or (recur_flag and !do_recur)) {
                    try_count += 1;
                } else {
                    // the open link found
                    try_count = opt.new_link_tries;
                    found = true;
                }
            } else {
                try_count += 1;
            }
        }

        // continue only if open link was found & corresponding nodes were set
        if (node1 != null and node2 != null and found) {
            var gene: ?*Gene = null;
            // check whether innovaton already occurred in population
            var innovation_found = false;
            const known_innovations = try innovations.innovationsCopy(allocator, io);
            defer allocator.free(known_innovations);
            for (known_innovations) |inn| {
                // match the innovation in innovation list
                if (inn.innovation_type == .new_link and inn.in_node_id == node1.?.id and inn.out_node_id == node2.?.id and inn.is_recurrent == do_recur) {
                    // Create new gene
                    gene = try Gene.initWithTrait(allocator, self.traits[inn.new_trait_num], inn.new_weight, node1.?, node2.?, do_recur, inn.innovation_num, 0);
                    innovation_found = true;
                    break;
                }
            }

            // innovation is totally novel
            if (!innovation_found) {
                // choose random trait
                const trait_num: usize = rand.uintLessThan(usize, self.traits.len);
                // choose new weight
                const new_weight = @as(f64, @floatFromInt(randSign(i32, rand))) * rand.float(f64) * 10.0;
                // read next innovation id
                const next_innov_id = innovations.getNextInnovationNumber();

                // create new gene
                gene = try Gene.initWithTrait(allocator, self.traits[trait_num], new_weight, node1.?, node2.?, do_recur, next_innov_id, new_weight);

                // add the innovation
                const innovation = try Innovation.initForRecurrentLink(allocator, node1.?.id, node2.?.id, next_innov_id, new_weight, trait_num, do_recur);
                try innovations.storeInnovation(allocator, io, innovation);
            } else if (gene != null and try self.hasGene(gene.?)) {
                // TODO (@cryptodeal): Re-enable logger once properly implemented.
                // logger.info("GENOME: Mutate add link innovation found [{any}] in the same genome [{d}] for gene: {any}\n{any}\n", .{ innovation_found, self.id, gene.?, self }, @src());
                gene.?.deinit(allocator);
                return false;
            }

            // sanity check
            if (gene != null and gene.?.link.in_node.?.id == gene.?.link.out_node.?.id and !do_recur) {
                // TODO (@cryptodeal): Re-enable logger once properly implemented.
                // logger.warn("Recurent link created when recurency is not enabled: {any}", .{gene}, @src());
                // logger.err("wrong gene created\n{any}", .{self}, @src());
                gene.?.deinit(allocator);
                return GenomeError.WrongGeneCreated;
            }

            // add the new Gene to Genome
            if (gene != null) {
                // modifying Genome's gene list; use Genome's allocator
                self.genes = try geneInsert(allocator, self.genes, gene);
            }
        }
        return found;
    }

    pub fn mutateAddNode(self: *Genome, allocator: std.mem.Allocator, io: std.Io, rand: std.Random, innovations: *Population, opt: *Options) !bool {
        // it's possible to have network without any link
        if (self.genes.len == 0) {
            return false;
        }

        // first, find a random Gene already in Genome
        var found = false;
        var gene: ?*Gene = null;

        // for very small genomes, we need to bias splitting towards older links to avoid a "chaining"
        // effect, which is likely to occur when we keep splitting between the same two nodes repeatedly
        if (self.genes.len < 15) {
            for (self.genes) |gn| {
                // randomize which gene is selected
                if (gn.is_enabled and gn.link.in_node.?.neuron_type != .bias and rand.float(f32) >= 0.3) {
                    gene = gn;
                    found = true;
                    break;
                }
            }
        } else {
            var try_count: usize = 0;
            // alternative uniform random choice of genes. When the genome is not tiny, it is safe to choose randomly.
            while (try_count < 20 and !found) {
                const gene_num = rand.uintLessThan(usize, self.genes.len);
                gene = self.genes[gene_num];
                if (gene.?.is_enabled and gene.?.link.in_node.?.neuron_type != .bias) {
                    found = true;
                }
                try_count += 1;
            }
        }
        if (!found or gene == null) {
            // failed to find appropriate gene
            // TODO (@cryptodeal): Re-enable logger once properly implemented.
            // logger.debug("GENOME ID: {d} ---- mutate add node FAILED; unable to find appropriate gene!", .{self.id}, @src());
            return false;
        }

        gene.?.is_enabled = false;

        // extract link
        const link = gene.?.link;
        // extract weight
        const old_weight = link.cxn_weight;
        // get old link's trait
        const _trait = link.trait;

        if (link.in_node == null or link.out_node == null) {
            // anomalous Link found missing In or Out Node
            // TODO (@cryptodeal): Re-enable logger once properly implemented.
            // logger.debug("GENOME ID: {d} ---- mutate add node FAILED; Anomalous link found with either IN or OUT node not set!", .{self.id}, @src());
            return false;
        }

        // extract the nodes
        const in_node = link.in_node.?;
        const out_node = link.out_node.?;

        var gene1: ?*Gene = null;
        var gene2: ?*Gene = null;
        var node: ?*NNode = null;

        // check whether this innovation already occurred in the population
        var innovation_found = false;
        const known_innovations = try innovations.innovationsCopy(allocator, io);
        defer allocator.free(known_innovations);
        for (known_innovations) |inn| {
            // We check to see if an innovation already occurred that was:
            //   - A new node
            //   - Stuck between the same nodes as were chosen for this mutation
            //   - Splitting the same gene as chosen for this mutation
            // If so, we know this mutation is not a novel innovation in this generation
            // so we make it match the original, identical mutation which occurred
            // elsewhere in the population by coincidence
            if (inn.innovation_type == .new_node and inn.in_node_id == in_node.id and inn.out_node_id == out_node.id and inn.old_innov_num == gene.?.innovation_num) {
                // create the new Node
                node = try NNode.init(allocator, inn.new_node_id, .hidden);
                // by convention, it will point to the first trait
                // N.B. in future, may want to change this
                node.?.trait = self.traits[0];

                // create the new Genes
                gene1 = try Gene.initWithTrait(allocator, _trait, 1.0, in_node, node.?, link.is_recurrent, inn.innovation_num, 0);
                gene2 = try Gene.initWithTrait(allocator, _trait, old_weight, node.?, out_node, false, inn.innnovation_num2, 0);

                innovation_found = true;
                break;
            }
        }

        // innovation is totally novel
        if (!innovation_found) {
            // get current node id post increment
            const new_node_id = innovations.getNextNodeId();

            // create the new NNode
            node = try NNode.init(allocator, new_node_id, .hidden);
            // by convention, it will point to the first trait
            node.?.trait = self.traits[0];
            // set node activation function as random from a list of types registered with opts
            const activation_type = try opt.randomNodeActivationType(rand);
            node.?.activation_type = activation_type;

            // get next innovation id for gene 1
            const gene1_innovation = innovations.getNextInnovationNumber();
            // create gene with the current gene innovation
            gene1 = try Gene.initWithTrait(allocator, _trait, 1.0, in_node, node.?, link.is_recurrent, gene1_innovation, 0);

            // get the next innovation id for gene 2
            const gene2_innovation = innovations.getNextInnovationNumber();
            // create the second gene with this innovation incremented
            gene2 = try Gene.initWithTrait(allocator, _trait, old_weight, node.?, out_node, false, gene2_innovation, 0);

            // store innovation
            const innovation = try Innovation.initForNode(allocator, in_node.id, out_node.id, gene1_innovation, gene2_innovation, node.?.id, gene.?.innovation_num);
            try innovations.storeInnovation(allocator, io, innovation);
        } else if (node != null and try self.hasNode(node.?)) {
            // The same add node innovation occurred in the same genome (parent) - just skip.
            // This may happen when parent of this organism experienced the same mutation in current epoch earlier
            // and after that parent's genome was duplicated to child by mating and the same mutation parameters
            // was selected again (in_node.Id, out_node.Id, gene.InnovationNum). As result the innovation with given
            // parameters will be found and new node will be created with ID which already exists in child genome.
            // If proceed than we will have duplicated Node and genes - so we're skipping this.
            // TODO (@cryptodeal): Re-enable logger once properly implemented.
            // logger.info("GENOME: Add node innovation found [{any}] in the same genome [{d}] for node [{d}]\n{any}\n", .{ innovation_found, self.id, node.?.id, self }, @src());
            gene1.?.deinit(allocator);
            gene2.?.deinit(allocator);
            node.?.deinit(allocator);
            return false;
        }

        // now add the new NNode and new Genes to the Genome
        if (node != null and gene1 != null and gene2 != null) {
            // modifying Genome's gene/node list; use Genome's allocator
            self.genes = try geneInsert(allocator, self.genes, gene1);
            self.genes = try geneInsert(allocator, self.genes, gene2);
            self.nodes = try nodeInsert(allocator, self.nodes, node);
            return true;
        }
        // failed to create node or connecting genes
        return false;
    }

    pub fn mutateLinkWeights(self: *Genome, rand: std.Random, power: f64, rate: f64, mutation_type: MutatorType) !bool {
        if (self.genes.len == 0) {
            // TODO (@cryptodeal): Re-enable logger once properly implemented.
            // logger.err("Genome has no genes", .{}, @src());
            return GenomeError.GenomeHasNoGenes;
        }

        // occassionally, really mix things up
        var severe = false;
        if (rand.float(f64) > 0.5) {
            severe = true;
        }

        // walk through genes, perturbing their link's weights
        var num: f64 = 0.0;
        const genes_count: f64 = @as(f64, @floatFromInt(self.genes.len));
        const end_part = genes_count * 0.8;
        var gauss_point: f64 = undefined;
        var cold_gauss_point: f64 = undefined;
        for (self.genes) |gene| {
            // The following if determines the probabilities of doing cold gaussian
            // mutation, meaning the probability of replacing a link weight with
            // another, entirely random weight. It is meant to bias such mutations
            // to the tail of a genome, because that is where less time-tested genes
            // reside. The gauss_point and cold_gauss_point represent values above
            // which a random float will signify that kind of mutation.
            if (severe) {
                gauss_point = 0.3;
                cold_gauss_point = 0.1;
            } else if (genes_count >= 10.0 and num > end_part) {
                gauss_point = 0.5; // Mutate by modification % of connections
                cold_gauss_point = 0.3; // Mutate the rest by replacement % of the time
            } else {
                // 50% of the time, don't do any cold mutation
                gauss_point = 1.0 - rate;
                if (rand.float(f64) > 0.5) {
                    cold_gauss_point = gauss_point - 0.1;
                } else {
                    cold_gauss_point = gauss_point; // no cold mutation possible (see later)
                }
            }

            const random = @as(f64, @floatFromInt(randSign(i32, rand))) * rand.float(f64) * power;
            if (mutation_type == .gaussian) {
                const rand_choice = rand.float(f64);
                if (rand_choice > gauss_point) {
                    gene.link.cxn_weight += random;
                } else if (rand_choice > cold_gauss_point) {
                    gene.link.cxn_weight = random;
                }
            } else if (mutation_type == .gold_gaussian) {
                gene.link.cxn_weight = random;
            }

            // record the innovation
            gene.mutation_num = gene.link.cxn_weight;
            num += 1.0;
        }
        return true;
    }

    pub fn mutateRandomTrait(self: *Genome, rand: std.Random, ctx: *Options) !bool {
        if (self.traits.len == 0) {
            // TODO (@cryptodeal): Re-enable logger once properly implemented.
            // logger.err("Genome has no traits", .{}, @src());
            return GenomeError.GenomeHasNoTraits;
        }

        // choose random trait idx
        const trait_num = rand.uintLessThan(usize, self.traits.len);
        // retrieve and mutate trait
        self.traits[trait_num].mutate(rand, ctx.trait_mut_power, ctx.trait_param_mut_prob);
        return true;
    }

    pub fn mutateLinkTrait(self: *Genome, rand: std.Random, times: usize) !bool {
        if (self.traits.len == 0 or self.genes.len == 0) {
            // TODO (@cryptodeal): Re-enable logger once properly implemented.
            // logger.err("Genome has either no traits or genes", .{}, @src());
            return GenomeError.GenomeHasNoTraitsOrGenes;
        }

        var i: usize = 0;
        while (i < times) : (i += 1) {
            // choose random trait number
            const trait_num = rand.uintLessThan(usize, self.traits.len);

            // choose random link number
            const gene_num = rand.uintLessThan(usize, self.genes.len);

            // set the link to point to the new trait
            self.genes[gene_num].link.trait = self.traits[trait_num];
        }
        return true;
    }

    pub fn mutateNodeTrait(self: *Genome, rand: std.Random, times: usize) !bool {
        if (self.traits.len == 0 or self.nodes.len == 0) {
            // TODO (@cryptodeal): Re-enable logger once properly implemented.
            // logger.err("Genome has either no traits or nodes", .{}, @src());
            return GenomeError.GenomeHasNoTraitsOrNodes;
        }

        var i: usize = 0;
        while (i < times) : (i += 1) {
            // choose random trait
            const trait_num = rand.uintLessThan(usize, self.traits.len);

            // choose random node
            const node_num = rand.uintLessThan(usize, self.nodes.len);

            // set the node to point to the new trait
            self.nodes[node_num].trait = self.traits[trait_num];
        }
        return true;
    }

    pub fn mutateToggleEnable(self: *Genome, rand: std.Random, times: usize) !bool {
        if (self.genes.len == 0) {
            // TODO (@cryptodeal): Re-enable logger once properly implemented.
            // logger.err("Genome has no genes to toggle", .{}, @src());
            return GenomeError.GenomeHasNoGenes;
        }

        var i: usize = 0;
        while (i < times) : (i += 1) {
            // choose random gene
            const gene_num = rand.uintLessThan(usize, self.genes.len);

            var gene = self.genes[gene_num];
            if (gene.is_enabled) {
                // verify that another gene connects out of the in-node
                // to ensure that section of the network doesn't break
                // off and become isolated
                for (self.genes) |check_gene| {
                    if (check_gene.link.in_node.?.id == gene.link.in_node.?.id and check_gene.is_enabled and check_gene.innovation_num != gene.innovation_num) {
                        gene.is_enabled = false;
                        break;
                    }
                }
            }
        }
        return true;
    }

    /// finds first disabled gene and re-enables it
    pub fn mutateGeneReenable(self: *Genome) !bool {
        if (self.genes.len == 0) {
            // TODO (@cryptodeal): Re-enable logger once properly implemented.
            // logger.err("Genome has no genes to re-enable", .{}, @src());
            return GenomeError.GenomeHasNoGenes;
        }
        for (self.genes) |gene| {
            if (!gene.is_enabled) {
                gene.is_enabled = true;
                break;
            }
        }
        return true;
    }

    pub fn mutateAllNonstructural(self: *Genome, rand: std.Random, ctx: *Options) !bool {
        var res = false;

        if (rand.float(f64) < ctx.mut_random_trait_prob) {
            // mutate random trait
            res = try self.mutateRandomTrait(rand, ctx);
        }

        if (rand.float(f64) < ctx.mut_link_trait_prob) {
            // mutate link trait
            res = try self.mutateLinkTrait(rand, 1);
        }

        if (rand.float(f64) < ctx.mut_node_trait_prob) {
            // mutate node trait
            res = try self.mutateNodeTrait(rand, 1);
        }

        if (rand.float(f64) < ctx.mut_link_weights_prob) {
            // mutate link weight
            res = try self.mutateLinkWeights(rand, ctx.weight_mut_power, 1.0, .gaussian);
        }

        if (rand.float(f64) < ctx.mut_toggle_enable_prob) {
            // mutate toggle enable
            res = try self.mutateToggleEnable(rand, 1);
        }

        if (rand.float(f64) < ctx.mut_gene_reenable_prob) {
            // mutate gene re-enable
            res = try self.mutateGeneReenable();
        }
        return res;
    }

    pub fn mateMultipoint(self: *Genome, allocator: std.mem.Allocator, rand: std.Random, og: *Genome, genome_id: i64, fitness1: f64, fitness2: f64) !*Genome {
        // verify genomes have same trait count
        if (self.traits.len != og.traits.len) {
            // TODO (@cryptodeal): Re-enable logger once properly implemented.
            // logger.err("Genomes has different traits count, {d} != {d}", .{ self.traits.len, og.traits.len }, @src());
            return GenomeError.GenomesHaveDifferentTraitsCount;
        }

        // avg traits to create new traits for offspring
        const new_traits = try self.mateTraits(allocator, og);

        // new genes/nodes are created
        var new_genes = try allocator.alloc(*Gene, 0);
        var new_nodes = try allocator.alloc(*NNode, 0);
        var child_nodes_map: std.AutoHashMapUnmanaged(i64, *NNode) = .empty;
        defer child_nodes_map.deinit(allocator);

        // ensure all sensors and outputs are included (in case some inputs are disconnected)
        for (og.nodes) |node| {
            if (node.neuron_type == .input or node.neuron_type == .bias or node.neuron_type == .output) {
                var node_trait_num: usize = 0;
                if (node.trait != null) {
                    node_trait_num = @as(usize, @intCast(node.trait.?.id.? - self.traits[0].id.?));
                }

                // create a new node off of the sensor or output
                const o_node = try NNode.initCopy(allocator, node, new_traits[node_trait_num]);

                // add the node
                new_nodes = try nodeInsert(allocator, new_nodes, o_node);
                try child_nodes_map.put(allocator, o_node.id, o_node);
            }
        }

        // determine which genome is better
        var p1_better = false;
        if (fitness1 > fitness2 or (fitness1 == fitness2 and self.genes.len < og.genes.len)) {
            p1_better = true;
        }

        // iterate through genes of both parents
        var i_1: usize = 0;
        var i_2: usize = 0;
        const size1 = self.genes.len;
        const size2 = og.genes.len;
        var chosen_gene: *Gene = undefined;
        while (i_1 < size1 or i_2 < size2) {
            var skip = false;
            var disable = false;

            // choose the best gene
            if (i_1 >= size1) {
                chosen_gene = og.genes[i_2];
                i_2 += 1;
                if (p1_better) {
                    skip = true; // skip excess from the worse genome
                }
            } else if (i_2 >= size2) {
                chosen_gene = self.genes[i_1];
                i_1 += 1;
                if (!p1_better) {
                    skip = true; // skip excess from the worse genome
                }
            } else {
                const p1_gene = self.genes[i_1];
                const p2_gene = og.genes[i_2];

                // extract current innovation numbers
                const p1_innov = p1_gene.innovation_num;
                const p2_innov = p2_gene.innovation_num;

                if (p1_innov == p2_innov) {
                    if (rand.float(f64) < 0.5) {
                        chosen_gene = p1_gene;
                    } else {
                        chosen_gene = p2_gene;
                    }

                    // if one is disabled, the corresponding gene in the offspring will likely be disabled
                    if (!p1_gene.is_enabled or !p2_gene.is_enabled and rand.float(f64) < 0.75) {
                        disable = true;
                    }
                    i_1 += 1;
                    i_2 += 1;
                } else if (p1_innov < p2_innov) {
                    chosen_gene = p1_gene;
                    i_1 += 1;
                    if (!p1_better) {
                        skip = true; // skip disjoint from the worse genome
                    }
                } else {
                    chosen_gene = p2_gene;
                    i_2 += 1;
                    if (p1_better) {
                        skip = true; // skip disjoint from the worse genome
                    }
                }
            }

            // Uncomment this line to let growth go faster (from both parents excesses)
            // skip = false;

            // check whether chosen gene conflicts with an already
            // chosen gene; i.e. do they represent the same link
            if (!skip) {
                for (new_genes) |gene| {
                    if (gene.link.isGeneticallyEql(chosen_gene.link)) {
                        skip = true;
                        break;
                    }
                }
            }

            // add the chosen gene to the offspring
            if (!skip) {
                // check for the nodes, add if not already in new Genome offspring
                const in_node = chosen_gene.link.in_node.?;
                const out_node = chosen_gene.link.out_node.?;

                // check for in_node's existence
                var new_in_node: ?*NNode = null;
                for (new_nodes) |node| {
                    if (node.id == in_node.id) {
                        new_in_node = node;
                        break;
                    }
                }

                if (new_in_node == null) {
                    // node doesn't exist in new Genome, add it's normalized trait
                    // num for new NNode
                    var in_node_trait_num: usize = 0;
                    if (in_node.trait != null) {
                        in_node_trait_num = @as(usize, @intCast(in_node.trait.?.id.? - self.traits[0].id.?));
                    }
                    new_in_node = try NNode.initCopy(allocator, in_node, new_traits[in_node_trait_num]);
                    new_nodes = try nodeInsert(allocator, new_nodes, new_in_node);
                    try child_nodes_map.put(allocator, new_in_node.?.id, new_in_node.?);
                }

                // check for out_node's existence
                var new_out_node: ?*NNode = null;
                for (new_nodes) |node| {
                    if (node.id == out_node.id) {
                        new_out_node = node;
                        break;
                    }
                }

                if (new_out_node == null) {
                    // node doesn't exist in new Genome, add it's normalized trait
                    // num for new NNode
                    var out_node_trait_num: usize = 0;
                    if (out_node.trait != null) {
                        out_node_trait_num = @as(usize, @intCast(out_node.trait.?.id.? - self.traits[0].id.?));
                    }
                    new_out_node = try NNode.initCopy(allocator, out_node, new_traits[out_node_trait_num]);
                    new_nodes = try nodeInsert(allocator, new_nodes, new_out_node);
                    try child_nodes_map.put(allocator, new_out_node.?.id, new_out_node.?);
                }

                // add the gene
                var gene_trait_num: usize = 0;
                if (chosen_gene.link.trait != null) {
                    // The subtracted number normalizes depending on whether traits start counting at 1 or 0
                    gene_trait_num = @as(usize, @intCast(chosen_gene.link.trait.?.id.? - self.traits[0].id.?));
                }

                var gene = try Gene.initCopy(allocator, chosen_gene, new_traits[gene_trait_num], new_in_node, new_out_node);
                if (disable) {
                    gene.is_enabled = false;
                }
                new_genes = try geneInsert(allocator, new_genes, gene);
            } // end skip
        } // end for

        // check if parent's MIMO control genes should be inherited
        if ((self.control_genes != null and self.control_genes.?.len != 0) or (og.control_genes != null and og.control_genes.?.len != 0)) {
            // MIMO control genes found at least in one parent - append it to child if appropriate
            if (try self.mateModules(allocator, &child_nodes_map, og, new_traits)) |control_data| {
                defer allocator.free(control_data.nodes);
                if (control_data.nodes.len > 0) {
                    // append extra IO nodes of MIMO genes not found in child
                    var tmp_nodes: std.ArrayList(*NNode) = .fromOwnedSlice(new_nodes);
                    try tmp_nodes.appendSlice(allocator, control_data.nodes);
                    new_nodes = try tmp_nodes.toOwnedSlice(allocator);
                }
                // return new modular genome
                return Genome.initModular(allocator, genome_id, new_traits, new_nodes, new_genes, control_data.modules);
            }
        }
        // return plain new Genome
        return Genome.init(allocator, genome_id, new_traits, new_nodes, new_genes);
    }

    pub fn mateMultipointAvg(self: *Genome, allocator: std.mem.Allocator, rand: std.Random, og: *Genome, genome_id: i64, fitness1: f64, fitness2: f64) !*Genome {
        // verify both Genomes have same number of traits
        if (self.traits.len != og.traits.len) {
            // TODO (@cryptodeal): Re-enable logger once properly implemented.
            // logger.err("Genomes has different traits count, {d} != {d}", .{ self.traits.len, og.traits.len }, @src());
            return GenomeError.GenomesHaveDifferentTraitsCount;
        }

        // avg traits to create new traits for offspring
        const new_traits = try self.mateTraits(allocator, og);

        // new genes/nodes are created
        var new_genes = try allocator.alloc(*Gene, 0);
        var new_nodes = try allocator.alloc(*NNode, 0);
        var child_nodes_map: std.AutoHashMapUnmanaged(i64, *NNode) = .empty;
        defer child_nodes_map.deinit(allocator);

        for (og.nodes) |node| {
            if (node.neuron_type == .input or node.neuron_type == .bias or node.neuron_type == .output) {
                var node_trait_num: usize = 0;
                if (node.trait != null) {
                    node_trait_num = @as(usize, @intCast(node.trait.?.id.? - self.traits[0].id.?));
                }
                // create a new node off the sensor or output
                const new_node = try NNode.initCopy(allocator, node, new_traits[node_trait_num]);
                // add the new node
                new_nodes = try nodeInsert(allocator, new_nodes, new_node);
                try child_nodes_map.put(allocator, new_node.id, new_node);
            }
        }

        // Determine which genome is better.
        // The worse genome should not be allowed to add extra structural baggage.
        // If they are the same, use the smaller one's disjoint and excess genes only.
        var p1_better = false; // indicates whether the first genome is better or not
        if (fitness1 > fitness2 or (fitness1 == fitness2 and self.genes.len < og.genes.len)) {
            p1_better = true;
        }

        // init avg_gene - this gene is used to hold the avg of the two genes being bred
        var avg_gene = try Gene.initWithTrait(allocator, null, 0.0, null, null, false, 0, 0.0);
        defer avg_gene.deinit(allocator);

        var i_1: usize = 0;
        var i_2: usize = 0;
        const size1 = self.genes.len;
        const size2 = og.genes.len;
        var chosen_gene: *Gene = undefined;
        while (i_1 < size1 or i_2 < size2) {
            var skip = false;
            avg_gene.is_enabled = true; // default to enabled

            // choose the best gene
            if (i_1 >= size1) {
                chosen_gene = og.genes[i_2];
                i_2 += 1;
                if (p1_better) {
                    skip = true; // skip excess from the worse genome
                }
            } else if (i_2 >= size2) {
                chosen_gene = self.genes[i_1];
                i_1 += 1;
                if (!p1_better) {
                    skip = true; // skip excess from the worse genome
                }
            } else {
                const p1_gene = self.genes[i_1];
                const p2_gene = og.genes[i_2];

                // extract current innovation numbers
                const p1_innov = p1_gene.innovation_num;
                const p2_innov = p2_gene.innovation_num;

                if (p1_innov == p2_innov) {
                    // average them into the avg_gene
                    if (rand.float(f64) > 0.5) {
                        avg_gene.link.trait = p1_gene.link.trait;
                    } else {
                        avg_gene.link.trait = p2_gene.link.trait;
                    }
                    avg_gene.link.cxn_weight = (p1_gene.link.cxn_weight + p2_gene.link.cxn_weight) / 2;

                    if (rand.float(f64) > 0.5) {
                        avg_gene.link.in_node = p1_gene.link.in_node;
                    } else {
                        avg_gene.link.in_node = p2_gene.link.in_node;
                    }
                    if (rand.float(f64) > 0.5) {
                        avg_gene.link.out_node = p1_gene.link.out_node;
                    } else {
                        avg_gene.link.out_node = p2_gene.link.out_node;
                    }
                    if (rand.float(f64) > 0.5) {
                        avg_gene.link.is_recurrent = p1_gene.link.is_recurrent;
                    } else {
                        avg_gene.link.is_recurrent = p2_gene.link.is_recurrent;
                    }

                    avg_gene.innovation_num = p1_innov;
                    avg_gene.mutation_num = (p1_gene.mutation_num + p2_gene.mutation_num) / 2;
                    if (!p1_gene.is_enabled or !p2_gene.is_enabled and rand.float(f64) < 0.75) {
                        avg_gene.is_enabled = false;
                    }

                    chosen_gene = avg_gene;
                    i_1 += 1;
                    i_2 += 1;
                } else if (p1_innov < p2_innov) {
                    chosen_gene = p1_gene;
                    i_1 += 1;
                    if (!p1_better) {
                        skip = true; // skip disjoint from the worse genome
                    }
                } else {
                    chosen_gene = p2_gene;
                    i_2 += 1;
                    if (p1_better) {
                        skip = true; // skip disjoint from the worse genome
                    }
                }
            }

            // Uncomment this line to let growth go faster (from both parents excesses)
            // skip = false;

            // check whether chosen gene conflicts with an already chosen gene (i.e. do they represent the same link)
            if (!skip) {
                for (new_genes) |gene| {
                    if (gene.link.isGeneticallyEql(chosen_gene.link)) {
                        skip = true;
                        break;
                    }
                }
            }

            if (!skip) {
                // add the chosen gene to the offspring

                // check for the nodes, add them if not in offspring yet
                const in_node = chosen_gene.link.in_node.?;
                const out_node = chosen_gene.link.out_node.?;

                // check for in_node's existence
                var new_in_node: ?*NNode = null;
                for (new_nodes) |node| {
                    if (node.id == in_node.id) {
                        new_in_node = node;
                        break;
                    }
                }

                if (new_in_node == null) {
                    // node doesn't exist, so we have to add its normalized trait
                    // number for new NNode
                    var in_node_trait_num: usize = 0;
                    if (in_node.trait != null) {
                        in_node_trait_num = @as(usize, @intCast(in_node.trait.?.id.? - self.traits[0].id.?));
                    }
                    new_in_node = try NNode.initCopy(allocator, in_node, new_traits[in_node_trait_num]);
                    new_nodes = try nodeInsert(allocator, new_nodes, new_in_node);
                    try child_nodes_map.put(allocator, new_in_node.?.id, new_in_node.?);
                }

                // check for out_node's existence
                var new_out_node: ?*NNode = null;
                for (new_nodes) |node| {
                    if (node.id == out_node.id) {
                        new_out_node = node;
                        break;
                    }
                }

                if (new_out_node == null) {
                    // node doesn't exist, so we have to add its normalized trait
                    // number for new NNode
                    var out_node_trait_num: usize = 0;
                    if (out_node.trait != null) {
                        out_node_trait_num = @as(usize, @intCast(out_node.trait.?.id.? - self.traits[0].id.?));
                    }
                    new_out_node = try NNode.initCopy(allocator, out_node, new_traits[out_node_trait_num]);
                    new_nodes = try nodeInsert(allocator, new_nodes, new_out_node);
                    try child_nodes_map.put(allocator, new_out_node.?.id, new_out_node.?);
                }

                // add the gene
                var gene_trait_num: usize = 0;
                if (chosen_gene.link.trait != null) {
                    // the subtracted number normalizes depending on whether traits start counting at 1 or 0
                    gene_trait_num = @as(usize, @intCast(chosen_gene.link.trait.?.id.? - self.traits[0].id.?));
                }
                const gene = try Gene.initCopy(allocator, chosen_gene, new_traits[gene_trait_num], new_in_node, new_out_node);
                new_genes = try geneInsert(allocator, new_genes, gene);
            } // end skip
        } // end for

        // check if parent's MIMO control genes should be inherited
        if ((self.control_genes != null and self.control_genes.?.len != 0) or (og.control_genes != null and og.control_genes.?.len != 0)) {
            // MIMO control genes found at least in one parent - append it to child if appropriate
            if (try self.mateModules(allocator, &child_nodes_map, og, new_traits)) |control_data| {
                defer allocator.free(control_data.nodes);
                if (control_data.nodes.len > 0) {
                    // append extra IO nodes of MIMO genes not found in child
                    var tmp_nodes: std.ArrayList(*NNode) = .fromOwnedSlice(new_nodes);
                    try tmp_nodes.appendSlice(allocator, control_data.nodes);
                    new_nodes = try tmp_nodes.toOwnedSlice(allocator);
                }
                // return new modular genome
                return Genome.initModular(allocator, genome_id, new_traits, new_nodes, new_genes, control_data.modules);
            }
        }
        return Genome.init(allocator, genome_id, new_traits, new_nodes, new_genes);
    }

    pub fn mateSinglepoint(self: *Genome, allocator: std.mem.Allocator, rand: std.Random, og: *Genome, genome_id: i64) !*Genome {
        // verify both Genomes have same number of traits
        if (self.traits.len != og.traits.len) {
            // TODO (@cryptodeal): Re-enable logger once properly implemented.
            // logger.err("Genomes has different traits count, {d} != {d}", .{ self.traits.len, og.traits.len }, @src());
            return GenomeError.GenomesHaveDifferentTraitsCount;
        }

        // avg traits to create new traits for offspring
        const new_traits = try self.mateTraits(allocator, og);

        // new genes/nodes are created
        var new_genes = try allocator.alloc(*Gene, 0);
        var new_nodes = try allocator.alloc(*NNode, 0);
        var child_nodes_map: std.AutoHashMapUnmanaged(i64, *NNode) = .empty;
        defer child_nodes_map.deinit(allocator);

        // make sure all sensors and outputs are included (in case some inputs are disconnected)
        for (og.nodes) |node| {
            if (node.neuron_type == .input or node.neuron_type == .bias or node.neuron_type == .output) {
                var node_trait_num: usize = 0;
                if (node.trait != null) {
                    node_trait_num = @as(usize, @intCast(node.trait.?.id.? - self.traits[0].id.?));
                }
                // create a enw node off the sensor/output
                const new_node = try NNode.initCopy(allocator, node, new_traits[node_trait_num]);
                // add the new node
                new_nodes = try nodeInsert(allocator, new_nodes, new_node);
                try child_nodes_map.put(allocator, new_node.id, new_node);
            }
        }

        // setup avg_gene - used to hold the avg of the 2 genes being bred
        var avg_gene = try Gene.initWithTrait(allocator, null, 0.0, null, null, false, 0, 0.0);
        defer avg_gene.deinit(allocator);

        var p1_stop: usize = 0;
        var p2_stop: usize = 0;
        var stopper: usize = 0;
        var cross_point: usize = 0;
        var p1_genes: []*Gene = undefined;
        var p2_genes: []*Gene = undefined;
        const size1 = self.genes.len;
        const size2 = og.genes.len;
        if (size1 < size2) {
            cross_point = rand.uintLessThan(usize, size1);
            p1_stop = size1;
            p2_stop = size2;
            stopper = size2;
            p1_genes = self.genes;
            p2_genes = og.genes;
        } else {
            cross_point = rand.uintLessThan(usize, size2);
            p1_stop = size2;
            p2_stop = size1;
            stopper = size1;
            p1_genes = og.genes;
            p2_genes = self.genes;
        }

        var chosen_gene: ?*Gene = null;
        var gene_counter: usize = 0;
        var i_1: usize = 0;
        var i_2: usize = 0;
        // walk through the Genes of each parent until both Genomes end
        while (i_2 < stopper) {
            var skip = false;
            avg_gene.is_enabled = true; // default to enabled
            if (i_1 == p1_stop) {
                chosen_gene = p2_genes[i_2];
                i_2 += 1;
            } else if (i_2 == p2_stop) {
                chosen_gene = p1_genes[i_1];
                i_1 += 1;
            } else {
                const p1_gene = p1_genes[i_1];
                const p2_gene = p2_genes[i_2];

                // extract current innovation numbers
                const p1_innov = p1_gene.innovation_num;
                const p2_innov = p2_gene.innovation_num;

                if (p1_innov == p2_innov) {
                    // pick chosen gene based on whether we've crossed yet
                    if (gene_counter < cross_point) {
                        chosen_gene = p1_gene;
                    } else if (gene_counter > cross_point) {
                        chosen_gene = p2_gene;
                    } else {
                        // we are at cross_point here - avg genes into `avg_gene`
                        if (rand.float(f64) > 0.5) {
                            avg_gene.link.trait = p1_gene.link.trait;
                        } else {
                            avg_gene.link.trait = p2_gene.link.trait;
                        }
                        // average weights
                        avg_gene.link.cxn_weight = (p1_gene.link.cxn_weight + p2_gene.link.cxn_weight) / 2;

                        if (rand.float(f64) > 0.5) {
                            avg_gene.link.in_node = p1_gene.link.in_node;
                        } else {
                            avg_gene.link.in_node = p2_gene.link.in_node;
                        }
                        if (rand.float(f64) > 0.5) {
                            avg_gene.link.out_node = p1_gene.link.out_node;
                        } else {
                            avg_gene.link.out_node = p2_gene.link.out_node;
                        }
                        if (rand.float(f64) > 0.5) {
                            avg_gene.link.is_recurrent = p1_gene.link.is_recurrent;
                        } else {
                            avg_gene.link.is_recurrent = p2_gene.link.is_recurrent;
                        }

                        avg_gene.innovation_num = p1_innov;
                        avg_gene.mutation_num = (p1_gene.mutation_num + p2_gene.mutation_num) / 2;
                        if (!p1_gene.is_enabled or !p2_gene.is_enabled and rand.float(f64) < 0.75) {
                            avg_gene.is_enabled = false;
                        }
                        chosen_gene = avg_gene;
                    }
                    i_1 += 1;
                    i_2 += 1;
                    gene_counter += 1;
                } else if (p1_innov < p2_innov) {
                    if (gene_counter < cross_point) {
                        chosen_gene = p1_gene;
                        i_1 += 1;
                        gene_counter += 1;
                    } else {
                        chosen_gene = p2_gene;
                        i_2 += 1;
                    }
                } else {
                    // p2_innov < p1_innov
                    i_2 += 1;
                    // special case: we need to skip to the next iteration
                    // because this Gene is before the cross_point on the wrong Genome
                    skip = true;
                }
            }
            if (chosen_gene == null) {
                // no gene was chosen - no need to process further - exit cycle
                break;
            }

            // check whether chosen gene conflicts w already chosen gene (i.e. do they represent the same link)
            if (!skip) {
                for (new_genes) |gene| {
                    if (gene.link.isGeneticallyEql(chosen_gene.?.link)) {
                        skip = true;
                        break;
                    }
                }
            }

            // add chosen_gene to the offspring
            if (!skip) {
                // check for the nodes, add if not in offspring yet
                const in_node = chosen_gene.?.link.in_node.?;
                const out_node = chosen_gene.?.link.out_node.?;

                // check for existence of `in_node`
                var new_in_node: ?*NNode = null;
                for (new_nodes) |node| {
                    if (node.id == in_node.id) {
                        new_in_node = node;
                        break;
                    }
                }

                if (new_in_node == null) {
                    // Here we know the node doesn't exist so we have to add it normalized trait
                    // number for new NNode
                    var in_node_trait_num: usize = 0;
                    if (in_node.trait != null) {
                        in_node_trait_num = @as(usize, @intCast(in_node.trait.?.id.? - self.traits[0].id.?));
                    }
                    new_in_node = try NNode.initCopy(allocator, in_node, new_traits[in_node_trait_num]);
                    new_nodes = try nodeInsert(allocator, new_nodes, new_in_node);
                    try child_nodes_map.put(allocator, new_in_node.?.id, new_in_node.?);
                }

                // check for existence of `out_node`
                var new_out_node: ?*NNode = null;
                for (new_nodes) |node| {
                    if (node.id == out_node.id) {
                        new_out_node = node;
                        break;
                    }
                }
                if (new_out_node == null) {
                    // Here we know the node doesn't exist so we have to add it normalized trait
                    // number for new NNode
                    var out_node_trait_num: usize = 0;
                    if (out_node.trait != null) {
                        out_node_trait_num = @as(usize, @intCast(out_node.trait.?.id.? - self.traits[0].id.?));
                    }
                    new_out_node = try NNode.initCopy(allocator, out_node, new_traits[out_node_trait_num]);
                    new_nodes = try nodeInsert(allocator, new_nodes, new_out_node);
                    try child_nodes_map.put(allocator, new_out_node.?.id, new_out_node.?);
                }

                // add the gene
                var gene_trait_num: usize = 0;
                if (chosen_gene.?.link.trait != null) {
                    gene_trait_num = @as(usize, @intCast(chosen_gene.?.link.trait.?.id.? - self.traits[0].id.?));
                }
                const gene = try Gene.initCopy(allocator, chosen_gene.?, new_traits[gene_trait_num], new_in_node, new_out_node);
                new_genes = try geneInsert(allocator, new_genes, gene);
            } // end skip
        } // end for

        // check whether parent's MIMO control genes should be inherited
        if ((self.control_genes != null and self.control_genes.?.len != 0) or (og.control_genes != null and og.control_genes.?.len != 0)) {
            // MIMO control genes found at least in one parent - append it to child if appropriate
            if (try self.mateModules(allocator, &child_nodes_map, og, new_traits)) |control_data| {
                defer allocator.free(control_data.nodes);
                if (control_data.nodes.len > 0) {
                    // append extra IO nodes of MIMO genes not found in child
                    var tmp_nodes: std.ArrayList(*NNode) = .fromOwnedSlice(new_nodes);
                    try tmp_nodes.appendSlice(allocator, control_data.nodes);
                    new_nodes = try tmp_nodes.toOwnedSlice(allocator);
                }
                // return new modular genome
                return Genome.initModular(allocator, genome_id, new_traits, new_nodes, new_genes, control_data.modules);
            }
        }
        return Genome.init(allocator, genome_id, new_traits, new_nodes, new_genes);
    }

    /// Builds the modules (MIMO control genes) to be added to the child during crossover. If either parent has
    /// modules with at least one IO node already inherited by the child, the child gets a copy of each such module,
    /// re-linked to the child's own nodes, plus copies of any of the module's IO nodes it doesn't have yet.
    /// Returns null if no modules intersect, in which case the child should be a plain (non-modular) Genome.
    /// The returned `nodes` and `modules` (and everything they point to) are owned by the caller.
    fn mateModules(self: *Genome, allocator: std.mem.Allocator, child_nodes: *std.AutoHashMapUnmanaged(i64, *NNode), og: *Genome, new_traits: []*Trait) !?ModuleMate {
        // collect the parent modules (not copies) that intersect with the child nodes
        var parent_modules: std.ArrayList(*MIMOControlGene) = .empty;
        defer parent_modules.deinit(allocator);
        if (self.control_genes) |control_genes| try findModulesIntersection(allocator, child_nodes, control_genes, &parent_modules);
        if (og.control_genes) |control_genes| try findModulesIntersection(allocator, child_nodes, control_genes, &parent_modules);
        if (parent_modules.items.len == 0) return null;

        // copy the IO nodes of included modules that the child doesn't have yet
        var extra_nodes: std.ArrayList(*NNode) = .empty;
        errdefer {
            for (extra_nodes.items) |n| {
                _ = child_nodes.remove(n.id);
                n.deinit(allocator);
            }
            extra_nodes.deinit(allocator);
        }
        for (parent_modules.items) |cg| {
            for (cg.io_nodes) |n| {
                if (child_nodes.contains(n.id)) continue;
                const new_node = try NNode.initCopy(allocator, n, self.childTrait(n.trait, new_traits));
                extra_nodes.append(allocator, new_node) catch |err| {
                    new_node.deinit(allocator);
                    return err;
                };
                try child_nodes.put(allocator, new_node.id, new_node);
            }
        }

        // copy each module, linking its control node to the child's nodes
        var modules: std.ArrayList(*MIMOControlGene) = .empty;
        errdefer {
            for (modules.items) |m| m.deinit(allocator);
            modules.deinit(allocator);
        }
        for (parent_modules.items) |cg| {
            const new_cg = try copyModuleForChild(allocator, cg, child_nodes, self.childTrait(cg.control_node.trait, new_traits));
            modules.append(allocator, new_cg) catch |err| {
                new_cg.deinit(allocator);
                return err;
            };
        }

        const nodes = try extra_nodes.toOwnedSlice(allocator);
        errdefer allocator.free(nodes);
        return .{
            .nodes = nodes,
            .modules = try modules.toOwnedSlice(allocator),
        };
    }

    /// Maps a parent's trait to the matching child trait (by trait id offset, as done for nodes in crossover).
    fn childTrait(self: *Genome, t: ?*Trait, new_traits: []*Trait) ?*Trait {
        const tr = t orelse return null;
        if (self.traits.len == 0 or tr.id == null or self.traits[0].id == null) return null;
        const offset = tr.id.? - self.traits[0].id.?;
        if (offset < 0 or offset >= @as(i64, @intCast(new_traits.len))) return null;
        return new_traits[@as(usize, @intCast(offset))];
    }

    /// Copies a MIMO control gene, re-linking its control node to the matching nodes in `child_nodes`.
    fn copyModuleForChild(allocator: std.mem.Allocator, cg: *MIMOControlGene, child_nodes: *std.AutoHashMapUnmanaged(i64, *NNode), child_trait: ?*Trait) !*MIMOControlGene {
        const control_node = cg.control_node;
        const node_copy = try NNode.initCopy(allocator, control_node, child_trait);
        errdefer {
            for (node_copy.incoming.items) |l| l.deinit(allocator);
            for (node_copy.outgoing.items) |l| l.deinit(allocator);
            node_copy.deinit(allocator);
        }
        for (control_node.incoming.items) |l| {
            const in_node = child_nodes.get(l.in_node.?.id) orelse return GenomeError.IncomingNodeNotFound;
            const new_link = try Link.initCopy(allocator, l, in_node, node_copy);
            node_copy.incoming.append(allocator, new_link) catch |err| {
                new_link.deinit(allocator);
                return err;
            };
        }
        for (control_node.outgoing.items) |l| {
            const out_node = child_nodes.get(l.out_node.?.id) orelse return GenomeError.OutgoingNodeNotFound;
            const new_link = try Link.initCopy(allocator, l, node_copy, out_node);
            node_copy.outgoing.append(allocator, new_link) catch |err| {
                new_link.deinit(allocator);
                return err;
            };
        }
        return MIMOControlGene.initCopy(allocator, cg, node_copy);
    }

    /// Appends the MIMO control genes whose IO nodes intersect with `nodes` to `out` (no copies are made).
    fn findModulesIntersection(allocator: std.mem.Allocator, nodes: *std.AutoHashMapUnmanaged(i64, *NNode), genes: []*MIMOControlGene, out: *std.ArrayList(*MIMOControlGene)) !void {
        for (genes) |cg| {
            if (cg.hasIntersection(nodes)) try out.append(allocator, cg);
        }
    }

    pub fn mateTraits(self: *Genome, allocator: std.mem.Allocator, og: *Genome) ![]*Trait {
        var new_traits = try allocator.alloc(*Trait, self.traits.len);
        errdefer allocator.free(new_traits);
        for (self.traits, 0..) |tr, i| {
            new_traits[i] = try Trait.initTraitAvg(allocator, tr, og.traits[i]);
        }
        return new_traits;
    }

    pub fn jsonStringify(self: Genome, jws: anytype) !void {
        try jws.beginObject();
        try jws.objectField("id");
        try jws.write(self.id);
        try jws.objectField("nodes");
        try jws.write(self.nodes);
        try jws.objectField("traits");
        try jws.write(self.traits);
        try jws.objectField("genes");
        try jws.write(self.genes);
        try jws.objectField("modules");
        if (self.control_genes) |control_genes| {
            try jws.write(control_genes);
        } else {
            try jws.write(null);
        }
        try jws.endObject();
    }

    // TODO (@cryptodeal): rewrite this to work with `std.json`
    pub fn toJson(self: *Genome, io: std.Io, path: []const u8) !void {
        var output_file = try getWritableFile(io, path);
        defer output_file.close(io);

        var buf: [4096]u8 = undefined;
        var writer = output_file.writer(io, &buf);
        try std.json.Stringify.value(self, .{}, &writer.interface);
        try writer.flush();
    }

    // TODO (@cryptodeal): rewrite this to work with `std.json`
    pub fn fromJson(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !*Genome {
        var file = try getReadableFile(io, path);
        defer file.close(io);
        var buf: [4096]u8 = undefined;
        var reader = file.reader(io, &buf);
        var json_reader = std.json.Reader.init(allocator, &reader.interface);
        defer json_reader.deinit();
        const parsed = try std.json.parseFromTokenSource(
            struct {
                id: i64,
                nodes: []NNodeSerialized,
                traits: []Trait,
                genes: []GeneSerialized,
                modules: ?[]MIMOControlGeneSerialized,
            },
            allocator,
            &json_reader,
            .{},
        );
        defer parsed.deinit();

        const traits = try allocator.alloc(*Trait, parsed.value.traits.len);
        for (parsed.value.traits, 0..) |t, i| {
            traits[i] = try Trait.fromJson(allocator, t);
        }

        const nodes = try allocator.alloc(*NNode, parsed.value.nodes.len);
        for (parsed.value.nodes, 0..) |n, i| {
            nodes[i] = try NNode.fromJson(allocator, n, traits);
        }

        const genes = try allocator.alloc(*Gene, parsed.value.genes.len);
        for (parsed.value.genes, 0..) |g, i| {
            genes[i] = try Gene.fromJson(allocator, g, traits, nodes);
        }

        if (parsed.value.modules) |parsed_modules| {
            const modules = try allocator.alloc(*MIMOControlGene, parsed_modules.len);
            for (parsed_modules, 0..) |m, i| {
                modules[i] = try MIMOControlGene.fromJson(allocator, m, traits, nodes);
            }
            return Genome.initModular(allocator, parsed.value.id, traits, nodes, genes, modules);
        } else {
            return Genome.init(allocator, parsed.value.id, traits, nodes, genes);
        }
    }

    pub fn writeToFile(self: *Genome, io: std.Io, path: []const u8) !void {
        var output_file = try getWritableFile(io, path);
        defer output_file.close(io);

        var buffer: [4096]u8 = undefined;
        var writer = output_file.writer(io, &buffer);

        // marks the start of genome encoding written to file
        try writer.interface.print("genomestart {d}\n", .{self.id});

        // write traits
        for (self.traits) |tr| {
            try writer.interface.print("trait {d} ", .{tr.id.?});
            for (tr.params, 0..) |p, i| {
                if (i < tr.params.len - 1) {
                    try writer.interface.print("{d} ", .{p});
                } else {
                    try writer.interface.print("{d}\n", .{p});
                }
            }
        }

        // write nodes
        for (self.nodes) |nd| {
            _ = try writer.interface.write("node ");
            var trait_id: i64 = 0;
            if (nd.trait != null) {
                trait_id = nd.trait.?.id.?;
            }
            const act_str = nd.activation_type.activationNameByType();
            try writer.interface.print("{d} {d} {d} {d} {s}\n", .{ nd.id, trait_id, @backingInt(nd.nodeType()), @backingInt(nd.neuron_type), act_str });
        }

        // write genes
        for (self.genes) |gn| {
            _ = try writer.interface.write("gene ");
            const link = gn.link;
            var trait_id: i64 = 0;
            if (link.trait != null) {
                trait_id = link.trait.?.id.?;
            }
            const in_node_id = link.in_node.?.id;
            const out_node_id = link.out_node.?.id;
            const weight = link.cxn_weight;
            const recurrent = link.is_recurrent;
            const innov_num = gn.innovation_num;
            const mut_num = gn.mutation_num;
            const enabled = gn.is_enabled;
            try writer.interface.print("{d} {d} {d} {d} {any} {d} {d} {any}\n", .{ trait_id, in_node_id, out_node_id, weight, recurrent, innov_num, mut_num, enabled });
        }

        // marks the end of genome encoding written to file
        try writer.interface.print("genomeend {d}", .{self.id});
        try writer.flush();
    }

    pub fn readFromFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !*Genome {
        const buf = try readFile(allocator, io, path);
        defer allocator.free(buf);
        var genome_id: i64 = undefined;
        var trait_list: std.ArrayList(*Trait) = .empty;
        var node_list: std.ArrayList(*NNode) = .empty;
        var gene_list: std.ArrayList(*Gene) = .empty;
        // like goNEAT's `bufio.ScanLines`, a final line ending doesn't start another (empty) line
        // and a trailing '\r' is dropped from each line
        const content = if (std.mem.endsWith(u8, buf, "\n")) buf[0 .. buf.len - 1] else buf;
        var new_line_iterator = std.mem.splitScalar(u8, content, '\n');
        while (new_line_iterator.next()) |raw_line| {
            const line = std.mem.trimEnd(u8, raw_line, "\r");
            var split = std.mem.splitScalar(u8, line, ' ');
            const first = split.first();
            const rest = split.rest();
            if (split.next() == null) {
                std.log.debug("line: [{s}] can not be split when reading Genome\n", .{line});
                return error.MalformedGenomeFile;
            }

            // parse traits
            if (std.mem.eql(u8, first, "trait")) {
                const new_trait = try Trait.readFromFile(allocator, rest);
                try trait_list.append(allocator, new_trait);
            }

            // parse nodes
            if (std.mem.eql(u8, first, "node")) {
                const new_node = try NNode.readFromFile(allocator, rest, trait_list.items);
                try node_list.append(allocator, new_node);
            }

            // parse genes
            if (std.mem.eql(u8, first, "gene")) {
                const new_gene = try Gene.readFromFile(allocator, rest, trait_list.items, node_list.items);
                try gene_list.append(allocator, new_gene);
            }

            // parse genome id
            if (std.mem.eql(u8, first, "genomeend")) {
                genome_id = try std.fmt.parseInt(i64, rest, 10);
            }
        }
        return Genome.init(allocator, genome_id, try trait_list.toOwnedSlice(allocator), try node_list.toOwnedSlice(allocator), try gene_list.toOwnedSlice(allocator));
    }
};

/// The modules (and their extra IO nodes) inherited by a child Genome during crossover.
pub const ModuleMate = struct {
    nodes: []*NNode,
    modules: []*MIMOControlGene,
};

// test helper funcs

pub fn buildTestGenome(allocator: std.mem.Allocator, id: usize) !*Genome {
    // init traits
    var traits = try allocator.alloc(*Trait, 3);
    traits[0] = try Trait.init(allocator, 8);
    traits[0].id = 1;
    traits[1] = try Trait.init(allocator, 8);
    traits[1].id = 2;
    traits[2] = try Trait.init(allocator, 8);
    traits[2].id = 3;
    for (traits[0].params, 0..) |*p, i| {
        p.* = if (i == 0) 0.1 else 0;
        traits[1].params[i] = if (i == 0) 0.3 else 0;
        traits[2].params[i] = if (i == 0) 0.2 else 0;
    }

    // init nodes
    var nodes = try allocator.alloc(*NNode, 4);
    nodes[0] = try NNode.init(allocator, 1, .input);
    nodes[0].activation_type = .null;
    nodes[1] = try NNode.init(allocator, 2, .input);
    nodes[1].activation_type = .null;
    nodes[2] = try NNode.init(allocator, 3, .bias);
    nodes[2].activation_type = .sigmoid_steepened;
    nodes[3] = try NNode.init(allocator, 4, .output);
    nodes[3].activation_type = .sigmoid_steepened;

    // init genes
    var genes = try allocator.alloc(*Gene, 3);
    genes[0] = try Gene.initConnectionGene(allocator, try Link.initWithTrait(allocator, traits[0], 1.5, nodes[0], nodes[3], false), 1, 0, true);
    genes[1] = try Gene.initConnectionGene(allocator, try Link.initWithTrait(allocator, traits[2], 2.5, nodes[1], nodes[3], false), 2, 0, true);
    genes[2] = try Gene.initConnectionGene(allocator, try Link.initWithTrait(allocator, traits[1], 3.5, nodes[2], nodes[3], false), 3, 0, true);
    return Genome.init(allocator, @as(i64, @intCast(id)), traits, nodes, genes);
}

pub fn buildTestModularGenome(allocator: std.mem.Allocator, id: usize) !*Genome {
    var genome = try buildTestGenome(allocator, id);

    // append module with it's IO nodes
    var io_nodes = try allocator.alloc(*NNode, 3);
    defer allocator.free(io_nodes);
    io_nodes[0] = try NNode.init(allocator, 5, .hidden);
    io_nodes[0].activation_type = .linear;
    io_nodes[1] = try NNode.init(allocator, 6, .hidden);
    io_nodes[1].activation_type = .linear;
    io_nodes[2] = try NNode.init(allocator, 7, .hidden);
    io_nodes[2].activation_type = .null;

    var tmp_nodes: std.ArrayList(*NNode) = .fromOwnedSlice(genome.nodes);
    try tmp_nodes.appendSlice(allocator, io_nodes);
    genome.nodes = try tmp_nodes.toOwnedSlice(allocator);

    // connect added nodes
    var io_cxn_genes = try allocator.alloc(*Gene, 3);
    defer allocator.free(io_cxn_genes);
    io_cxn_genes[0] = try Gene.initConnectionGene(allocator, try Link.initWithTrait(allocator, genome.traits[0], 1.5, genome.nodes[0], genome.nodes[4], false), 4, 0, true);
    io_cxn_genes[1] = try Gene.initConnectionGene(allocator, try Link.initWithTrait(allocator, genome.traits[2], 2.5, genome.nodes[1], genome.nodes[5], false), 5, 0, true);
    io_cxn_genes[2] = try Gene.initConnectionGene(allocator, try Link.initWithTrait(allocator, genome.traits[1], 3.5, genome.nodes[6], genome.nodes[3], false), 6, 0, true);
    var tmp_genes: std.ArrayList(*Gene) = .fromOwnedSlice(genome.genes);
    try tmp_genes.appendSlice(allocator, io_cxn_genes);
    genome.genes = try tmp_genes.toOwnedSlice(allocator);

    // add control gene
    var control_node = try NNode.init(allocator, 8, .hidden);
    control_node.activation_type = .multiply_module;
    try control_node.incoming.append(allocator, try Link.init(allocator, 1.0, io_nodes[0], control_node, false));
    try control_node.incoming.append(allocator, try Link.init(allocator, 1.0, io_nodes[1], control_node, false));
    try control_node.outgoing.append(allocator, try Link.init(allocator, 1.0, control_node, io_nodes[2], false));
    genome.control_genes = try allocator.alloc(*MIMOControlGene, 1);
    genome.control_genes.?[0] = try MIMOControlGene.init(allocator, control_node, 7, 5.5, true);
    return genome;
}

test "Genome initialize random" {
    const allocator = std.testing.allocator;
    const new_id: i64 = 1;
    const in: i64 = 3;
    const out: i64 = 2;
    const n: i64 = 2;

    var prng = std.Random.DefaultPrng.init(42);
    const rand = prng.random();

    var activators = [_]NodeActivationType{.sigmoid_steepened};
    var activators_prob = [_]f64{1.0};
    var options = Options{ .node_activators = &activators, .node_activators_prob = &activators_prob };

    var gnome = try Genome.initRand(allocator, rand, new_id, in, out, n, 5, false, 0.5, &options);
    defer gnome.deinit(allocator);
    // sensors use the Null activation, hidden nodes a registered activator, genes carry the trait (goNEAT parity)
    for (gnome.nodes) |nd| {
        if (nd.isSensor()) try std.testing.expectEqual(NodeActivationType.null, nd.activation_type);
        if (nd.neuron_type == .hidden) try std.testing.expectEqual(NodeActivationType.sigmoid_steepened, nd.activation_type);
    }
    try std.testing.expectEqual(NodeNeuronType.bias, gnome.nodes[@as(usize, @intCast(in)) - 1].neuron_type);
    for (gnome.genes) |g| try std.testing.expect(g.link.trait == gnome.traits[0]);
    try std.testing.expectEqual(gnome.nodes.len, in + n + out);
    try std.testing.expect(gnome.genes.len >= in + n + out);
}

test "Genome genesis" {
    const allocator = std.testing.allocator;
    var gnome = try buildTestGenome(allocator, 1);
    defer gnome.deinit(allocator);
    const net_id: i64 = 10;
    var net = try gnome.genesis(allocator, net_id);
    try std.testing.expectEqual(net.id, net_id);
    try std.testing.expectEqual(@as(usize, @intCast(gnome.nodes.len)), net.nodeCount());
    try std.testing.expectEqual(@as(usize, @intCast(gnome.genes.len)), net.linkCount());
}

test "Genome genesis modular" {
    const allocator = std.testing.allocator;
    var gnome = try buildTestModularGenome(allocator, 1);
    defer gnome.deinit(allocator);
    const net_id: i64 = 10;
    var net = try gnome.genesis(allocator, 10);
    try std.testing.expectEqual(net.id, net_id);
    // check plain neuron nodes
    const neuron_nodes_count = gnome.nodes.len + gnome.control_genes.?.len;
    try std.testing.expectEqual(neuron_nodes_count, net.nodeCount());
    // find extra nodes and links due to MIMO control genes
    var incoming: usize = 0;
    var outgoing: usize = 0;
    for (gnome.control_genes.?) |cg| {
        incoming += cg.control_node.incoming.items.len;
        outgoing += cg.control_node.outgoing.items.len;
    }
    const cxn_genes_count = gnome.genes.len + incoming + outgoing;
    try std.testing.expectEqual(net.linkCount(), cxn_genes_count);
}

test "Genome duplicate" {
    const allocator = std.testing.allocator;
    var gnome = try buildTestGenome(allocator, 1);
    defer gnome.deinit(allocator);
    var new_genome = try gnome.duplicate(allocator, 2);
    defer new_genome.deinit(allocator);
    try std.testing.expectEqual(@as(i64, 2), new_genome.id);
    try std.testing.expectEqual(new_genome.nodes.len, gnome.nodes.len);
    try std.testing.expectEqual(new_genome.genes.len, gnome.genes.len);
    try std.testing.expectEqual(new_genome.traits.len, gnome.traits.len);
    try std.testing.expect(try gnome.isEql(new_genome));
}

test "Genome duplicate modular" {
    const allocator = std.testing.allocator;
    var gnome = try buildTestModularGenome(allocator, 1);
    defer gnome.deinit(allocator);
    var new_gnome = try gnome.duplicate(allocator, 2);
    defer new_gnome.deinit(allocator);

    try std.testing.expectEqual(@as(i64, 2), new_gnome.id);
    try std.testing.expectEqual(gnome.traits.len, new_gnome.traits.len);
    try std.testing.expectEqual(gnome.nodes.len, new_gnome.nodes.len);
    try std.testing.expectEqual(gnome.genes.len, new_gnome.genes.len);
    try std.testing.expectEqual(gnome.control_genes.?.len, new_gnome.control_genes.?.len);

    for (new_gnome.control_genes.?, gnome.control_genes.?) |cg, ocg| {
        // check incoming connection genes
        try std.testing.expectEqual(cg.control_node.incoming.items.len, ocg.control_node.incoming.items.len);
        for (cg.control_node.incoming.items, ocg.control_node.incoming.items) |l, ol| {
            try std.testing.expect(l.isGeneticallyEql(ol));
        }
        // check outgoing connection genes
        try std.testing.expectEqual(cg.control_node.outgoing.items.len, ocg.control_node.outgoing.items.len);
        for (cg.control_node.outgoing.items, ocg.control_node.outgoing.items) |l, ol| {
            try std.testing.expect(l.isGeneticallyEql(ol));
        }
    }
    try std.testing.expect(try gnome.isEql(new_gnome));
}

test "Genome verify" {
    const allocator = std.testing.allocator;
    var gnome = try buildTestGenome(allocator, 1);
    defer gnome.deinit(allocator);

    var res = try gnome.verify();
    try std.testing.expect(res);

    // check gene missing input node failure
    var new_in_node = try NNode.init(allocator, 100, .input);
    defer new_in_node.deinit(allocator);
    var new_out_node = try NNode.init(allocator, 4, .output);
    defer new_out_node.deinit(allocator);
    const gene = try Gene.init(allocator, 1.0, new_in_node, new_out_node, false, 1, 1.0);
    var tmp_genes: std.ArrayList(*Gene) = .fromOwnedSlice(gnome.genes);
    try tmp_genes.append(allocator, gene);
    gnome.genes = try tmp_genes.toOwnedSlice(allocator);
    res = gnome.verify() catch false;
    try std.testing.expect(!res);

    // check gene missing output node failure
    var gnome2 = try buildTestGenome(allocator, 1);
    defer gnome2.deinit(allocator);
    var new_in_node2 = try NNode.init(allocator, 4, .input);
    defer new_in_node2.deinit(allocator);
    var new_out_node2 = try NNode.init(allocator, 400, .output);
    defer new_out_node2.deinit(allocator);
    const gene2 = try Gene.init(allocator, 1.0, new_in_node2, new_out_node2, false, 1, 1.0);
    tmp_genes = .fromOwnedSlice(gnome2.genes);
    try tmp_genes.append(allocator, gene2);
    gnome2.genes = try tmp_genes.toOwnedSlice(allocator);
    res = gnome2.verify() catch false;
    try std.testing.expect(!res);

    // test duplicate genes failure
    var gnome3 = try buildTestGenome(allocator, 1);
    defer gnome3.deinit(allocator);
    var new_in_node3 = try NNode.init(allocator, 1, .input);
    defer new_in_node3.deinit(allocator);
    var new_out_node3 = try NNode.init(allocator, 1, .output);
    defer new_out_node3.deinit(allocator);
    var new_in_node4 = try NNode.init(allocator, 1, .input);
    defer new_in_node4.deinit(allocator);
    var new_out_node4 = try NNode.init(allocator, 1, .output);
    defer new_out_node4.deinit(allocator);
    tmp_genes = .fromOwnedSlice(gnome3.genes);
    const gene3 = try Gene.init(allocator, 1.0, new_in_node3, new_out_node3, false, 1, 1.0);
    const gene4 = try Gene.init(allocator, 1.0, new_in_node3, new_out_node3, false, 1, 1.0);
    try tmp_genes.append(allocator, gene3);
    try tmp_genes.append(allocator, gene4);
    gnome3.genes = try tmp_genes.toOwnedSlice(allocator);
    res = gnome3.verify() catch false;
    try std.testing.expect(!res);
}

test "Genome gene insert" {
    const allocator = std.testing.allocator;
    var gnome = try buildTestGenome(allocator, 1);
    defer gnome.deinit(allocator);
    const new_gene = try Gene.initConnectionGene(allocator, try Link.initWithTrait(allocator, gnome.traits[2], 5.5, gnome.nodes[2], gnome.nodes[3], false), 5, 0, false);
    var tmp_genes: std.ArrayList(*Gene) = .fromOwnedSlice(gnome.genes);
    try tmp_genes.append(allocator, new_gene);
    gnome.genes = try tmp_genes.toOwnedSlice(allocator);
    const new_gene2 = try Gene.initConnectionGene(allocator, try Link.initWithTrait(allocator, gnome.traits[2], 5.5, gnome.nodes[2], gnome.nodes[3], false), 4, 0, false);
    gnome.genes = try Genome.geneInsert(allocator, gnome.genes, new_gene2);
    try std.testing.expectEqual(@as(usize, 5), gnome.genes.len);
    for (gnome.genes, 0..) |gn, i| {
        try std.testing.expectEqual(@as(i64, @intCast(i + 1)), gn.innovation_num);
    }
}

test "Genome compatability linear" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    var gnome1 = try buildTestGenome(allocator, 1);
    defer gnome1.deinit(allocator);
    var gnome2 = try buildTestGenome(allocator, 2);
    defer gnome2.deinit(allocator);

    // configuration
    var options = Options{
        .disjoint_coeff = 0.5,
        .excess_coeff = 0.5,
        .mut_diff_coeff = 0.5,
        .gen_compat_method = .linear,
    };

    // test fully compatible
    var comp = gnome1.compatability(gnome2, &options);
    try std.testing.expectEqual(@as(f64, 0), comp);

    // test incompatible
    var tmp_list: std.ArrayList(*Gene) = .fromOwnedSlice(gnome2.genes); // hacky means to append to slice
    var new_in_node = try NNode.init(allocator, 1, .input);
    defer new_in_node.deinit(allocator);
    var new_out_node = try NNode.init(allocator, 1, .output);
    defer new_out_node.deinit(allocator);
    const new_gene = try Gene.init(allocator, 1.0, new_in_node, new_out_node, false, 10, 1.0);
    try tmp_list.append(allocator, new_gene);
    gnome2.genes = try tmp_list.toOwnedSlice(allocator);
    comp = gnome1.compatability(gnome2, &options);
    try std.testing.expectEqual(@as(f64, 0.5), comp);

    tmp_list = .fromOwnedSlice(gnome2.genes);
    var new_in_node1 = try NNode.init(allocator, 1, .input);
    defer new_in_node1.deinit(allocator);
    var new_out_node1 = try NNode.init(allocator, 1, .output);
    defer new_out_node1.deinit(allocator);
    const new_gene2 = try Gene.init(allocator, 1.0, new_in_node1, new_out_node1, false, 5, 1.0);
    try tmp_list.append(allocator, new_gene2);
    gnome2.genes = try tmp_list.toOwnedSlice(allocator);
    comp = gnome1.compatability(gnome2, &options);
    try std.testing.expectEqual(@as(f64, 1.0), comp);

    gnome2.genes[1].mutation_num = 6.0;
    comp = gnome1.compatability(gnome2, &options);
    try std.testing.expectEqual(@as(f64, 2.0), comp);
}

test "Genome compatability fast" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    var gnome1 = try buildTestGenome(allocator, 1);
    defer gnome1.deinit(allocator);
    var gnome2 = try buildTestGenome(allocator, 2);
    defer gnome2.deinit(allocator);

    // configuration
    var options = Options{
        .disjoint_coeff = 0.5,
        .excess_coeff = 0.5,
        .mut_diff_coeff = 0.5,
        .gen_compat_method = .fast,
    };

    // test fully compatible
    var comp = gnome1.compatability(gnome2, &options);
    try std.testing.expectEqual(@as(f64, 0), comp);

    // test incompatible
    var tmp_list: std.ArrayList(*Gene) = .fromOwnedSlice(gnome2.genes); // hacky means to append to slice
    var new_in_node = try NNode.init(allocator, 1, .input);
    defer new_in_node.deinit(allocator);
    var new_out_node = try NNode.init(allocator, 1, .output);
    defer new_out_node.deinit(allocator);
    const new_gene = try Gene.init(allocator, 1.0, new_in_node, new_out_node, false, 10, 1.0);
    try tmp_list.append(allocator, new_gene);
    gnome2.genes = try tmp_list.toOwnedSlice(allocator);
    comp = gnome1.compatability(gnome2, &options);
    try std.testing.expectEqual(@as(f64, 0.5), comp);

    tmp_list = .fromOwnedSlice(gnome2.genes);
    var new_in_node1 = try NNode.init(allocator, 1, .input);
    defer new_in_node1.deinit(allocator);
    var new_out_node1 = try NNode.init(allocator, 1, .output);
    defer new_out_node1.deinit(allocator);
    const new_gene2 = try Gene.init(allocator, 1.0, new_in_node1, new_out_node1, false, 5, 1.0);
    try tmp_list.append(allocator, new_gene2);
    gnome2.genes = try tmp_list.toOwnedSlice(allocator);
    comp = gnome1.compatability(gnome2, &options);
    try std.testing.expectEqual(@as(f64, 1.0), comp);

    gnome2.genes[1].mutation_num = 6.0;
    comp = gnome1.compatability(gnome2, &options);
    try std.testing.expectEqual(@as(f64, 2.0), comp);
}

test "Genome compatability duplicate" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    var gnome1 = try buildTestGenome(allocator, 1);
    defer gnome1.deinit(allocator);
    var gnome2 = try gnome1.duplicate(allocator, 2);
    defer gnome2.deinit(allocator);

    // configuration
    var options = Options{
        .disjoint_coeff = 0.5,
        .excess_coeff = 0.5,
        .mut_diff_coeff = 0.5,
    };

    const comp = gnome1.compatability(gnome2, &options);
    try std.testing.expectEqual(@as(f64, 0), comp);
}

test "Genome mutate add link" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    var gnome1 = try buildTestGenome(allocator, 1);
    defer gnome1.deinit(allocator);

    var prng = std.Random.DefaultPrng.init(3);
    const rand = prng.random();

    // configuration
    var options = Options{
        .recur_only_prob = 0.5,
        .new_link_tries = 10,
        .compat_threshold = 0.5,
        .pop_size = 1,
    };
    var pop = try Population.rawInit(allocator);
    defer pop.deinit(allocator);
    try pop.spawn(allocator, rand, gnome1, &options);

    // create gnome phenotype
    _ = try gnome1.genesis(allocator, 1);

    var res = try gnome1.mutateAddLink(allocator, std.testing.io, rand, pop, &options, 1);
    try std.testing.expect(res);

    // one gene was added innovNum = 3 + 1
    try std.testing.expectEqual(@as(i64, 4), pop.next_innov_number.load(.unordered));
    try std.testing.expectEqual(@as(usize, 1), pop.innovations.items.len);
    try std.testing.expectEqual(@as(usize, 4), gnome1.genes.len);
    var gene = gnome1.genes[3];
    try std.testing.expectEqual(@as(i64, 4), gene.innovation_num);
    try std.testing.expect(gene.link.is_recurrent);

    // add more NEURONS
    options.recur_only_prob = 0.0;
    var nodes = try allocator.alloc(*NNode, 2);
    defer allocator.free(nodes);
    nodes[0] = try NNode.init(allocator, 5, .hidden);
    nodes[0].activation_type = .sigmoid_steepened;
    nodes[1] = try NNode.init(allocator, 6, .input);
    nodes[1].activation_type = .sigmoid_steepened;

    var tmp_nodes: std.ArrayList(*NNode) = .fromOwnedSlice(gnome1.nodes);
    try tmp_nodes.appendSlice(allocator, nodes);
    gnome1.nodes = try tmp_nodes.toOwnedSlice(allocator);

    // do network genesis with new nodes added
    _ = try gnome1.genesis(allocator, 1);

    res = try gnome1.mutateAddLink(allocator, std.testing.io, rand, pop, &options, 1);
    try std.testing.expect(res);

    // one gene was added innovNum = 4 + 1
    try std.testing.expectEqual(@as(i64, 5), pop.next_innov_number.load(.unordered));
    try std.testing.expectEqual(@as(usize, 2), pop.innovations.items.len);
    try std.testing.expectEqual(@as(usize, 5), gnome1.genes.len);

    gene = gnome1.genes[4];
    try std.testing.expectEqual(@as(i64, 5), gene.innovation_num);
    // new gene must not be recurrent, because `options.recur_only_prob = 0.0`
    try std.testing.expect(!gene.link.is_recurrent);
}

test "Genome mutate connect sensors" {
    const allocator = std.testing.allocator;

    var prng = std.Random.DefaultPrng.init(42);
    const rand = prng.random();

    // test mutation with all inputs connected
    var gnome1 = try buildTestGenome(allocator, 1);
    defer gnome1.deinit(allocator);

    // create gnome phenotype
    _ = try gnome1.genesis(allocator, 1);

    // configuration
    var options = Options{
        .pop_size = 1,
    };

    // init population with one organism
    var pop = try Population.rawInit(allocator);
    defer pop.deinit(allocator);
    try pop.spawn(allocator, rand, gnome1, &options);

    var res = try gnome1.mutateConnectSensors(allocator, std.testing.io, rand, pop, &options);
    try std.testing.expect(!res); // all inputs are already connected; always returns false

    // test with disconnected input
    var new_node = try NNode.init(allocator, 5, .input);
    new_node.activation_type = .sigmoid_steepened;
    var tmp_nodes: std.ArrayList(*NNode) = .fromOwnedSlice(gnome1.nodes);
    try tmp_nodes.append(allocator, new_node);
    gnome1.nodes = try tmp_nodes.toOwnedSlice(allocator);

    // create gnome phenotype
    _ = try gnome1.genesis(allocator, 1);
    res = try gnome1.mutateConnectSensors(allocator, std.testing.io, rand, pop, &options);
    try std.testing.expect(res); // new_node should be connected now
    try std.testing.expectEqual(@as(usize, 4), gnome1.genes.len);
    try std.testing.expectEqual(@as(usize, 1), pop.innovations.items.len);
    // one gene was added, expecting innovation + 1 (3+1)
    try std.testing.expectEqual(@as(i64, 4), pop.next_innov_number.load(.unordered));
}

test "Genome mutate add node" {
    const allocator = std.testing.allocator;
    var gnome1 = try buildTestGenome(allocator, 1);
    defer gnome1.deinit(allocator);

    // create gnome phenotype
    _ = try gnome1.genesis(allocator, 1);

    var prng = std.Random.DefaultPrng.init(42);
    const rand = prng.random();

    // configuration
    var node_activators = [_]NodeActivationType{.sigmoid_steepened};
    var node_activators_prob = [_]f64{1};
    var options = Options{
        .node_activators = &node_activators,
        .node_activators_prob = &node_activators_prob,
        .pop_size = 1,
    };

    // init population with one organism
    var pop = try Population.rawInit(allocator);
    defer pop.deinit(allocator);
    try pop.spawn(allocator, rand, gnome1, &options);

    const res = try gnome1.mutateAddNode(allocator, std.testing.io, rand, pop, &options);
    try std.testing.expect(res);

    // two genes were added, expecting innovation + 2 (3+2)
    try std.testing.expectEqual(@as(i64, 5), pop.next_innov_number.load(.unordered));
    try std.testing.expectEqual(@as(usize, 1), pop.innovations.items.len);
    try std.testing.expectEqual(@as(usize, 5), gnome1.genes.len);
    try std.testing.expectEqual(@as(usize, 5), gnome1.nodes.len);

    const added_node = gnome1.nodes[4];
    try std.testing.expectEqual(@as(i64, 6), added_node.id);
    try std.testing.expectEqual(NodeActivationType.sigmoid_steepened, added_node.activation_type);
}

test "Genome mutate link weights" {
    const allocator = std.testing.allocator;
    var gnome1 = try buildTestGenome(allocator, 1);
    defer gnome1.deinit(allocator);

    var prng = std.Random.DefaultPrng.init(42);
    const rand = prng.random();

    const res = try gnome1.mutateLinkWeights(rand, 0.5, 1.0, .gaussian);
    try std.testing.expect(res);

    for (gnome1.genes, 0..) |gn, i| {
        // check that link weights are different from original ones (1.5, 2.5, 3.5)
        try std.testing.expect(gn.link.cxn_weight != 1.5 + @as(f64, @floatFromInt(i)));
    }
}

test "Genome mutate random trait" {
    const allocator = std.testing.allocator;
    var gnome1 = try buildTestGenome(allocator, 1);
    defer gnome1.deinit(allocator);

    var prng = std.Random.DefaultPrng.init(42);
    const rand = prng.random();

    // configuration
    var options = Options{
        .trait_mut_power = 0.3,
        .trait_param_mut_prob = 0.5,
    };

    const res = try gnome1.mutateRandomTrait(rand, &options);
    try std.testing.expect(res);

    var mutation_found = false;
    outer: for (gnome1.traits) |tr| {
        for (tr.params, 0..) |p, pi| {
            if (pi == 0 and p != @as(f64, @floatFromInt(tr.id.?)) / 10) {
                mutation_found = true;
                break :outer;
            } else if (pi > 0 and p != 0) {
                mutation_found = true;
                break :outer;
            }
        }
    }
    try std.testing.expect(mutation_found);
}

test "Genome mutate link trait" {
    const allocator = std.testing.allocator;
    var gnome1 = try buildTestGenome(allocator, 1);
    defer gnome1.deinit(allocator);

    var prng = std.Random.DefaultPrng.init(42);
    const rand = prng.random();

    const res = try gnome1.mutateLinkTrait(rand, 10);
    try std.testing.expect(res);

    var mutation_found = false;
    for (gnome1.genes, 0..) |gn, i| {
        if (gn.link.trait.?.id.? != @as(i64, @intCast(i)) + 1) {
            mutation_found = true;
            break;
        }
    }
    try std.testing.expect(mutation_found);
}

test "Genome mutate node trait" {
    const allocator = std.testing.allocator;
    var gnome1 = try buildTestGenome(allocator, 1);
    defer gnome1.deinit(allocator);

    var prng = std.Random.DefaultPrng.init(42);
    const rand = prng.random();

    // add traits to nodes
    for (gnome1.nodes, 0..) |nd, i| {
        if (i < 3) {
            nd.trait = gnome1.traits[i];
        }
    }
    var new_trait = try Trait.init(allocator, 8);
    defer new_trait.deinit(allocator);
    new_trait.id = 4;
    for (new_trait.params, 0..) |*p, i| {
        if (i == 0) {
            p.* = 0.4;
        } else {
            p.* = 0;
        }
    }
    gnome1.nodes[3].trait = new_trait;

    const res = try gnome1.mutateNodeTrait(rand, 2);
    try std.testing.expect(res);

    var mutation_found = false;
    for (gnome1.nodes, 0..) |nd, i| {
        if (nd.trait.?.id.? != @as(i64, @intCast(i + 1))) {
            mutation_found = true;
            break;
        }
    }
    try std.testing.expect(mutation_found);
}

test "Genome mutate toggle enable" {
    const allocator = std.testing.allocator;
    var gnome1 = try buildTestGenome(allocator, 1);
    defer gnome1.deinit(allocator);

    var prng = std.Random.DefaultPrng.init(42);
    const rand = prng.random();

    // add extra connection gene from BIAS to OUT
    const new_gene = try Gene.initConnectionGene(allocator, try Link.initWithTrait(allocator, gnome1.traits[2], 5.5, gnome1.nodes[2], gnome1.nodes[3], false), 4, 0, true);
    var tmp_genes: std.ArrayList(*Gene) = .fromOwnedSlice(gnome1.genes);
    try tmp_genes.append(allocator, new_gene);
    gnome1.genes = try tmp_genes.toOwnedSlice(allocator);

    const res = try gnome1.mutateToggleEnable(rand, 50);
    try std.testing.expect(res);

    var mut_count: usize = 0;
    for (gnome1.genes) |gn| {
        if (!gn.is_enabled) {
            mut_count += 1;
        }
    }

    // in our genome only one connection gene can be disabled to not break the network (BIAS -> OUT) because
    // we added extra connection gene to link BIAS and OUT
    try std.testing.expectEqual(@as(usize, 1), mut_count);
}

test "Genome mutate gene re-enable" {
    const allocator = std.testing.allocator;
    var gnome1 = try buildTestGenome(allocator, 1);
    defer gnome1.deinit(allocator);

    // add disabled extra connection gene from BIAS to OUT
    const new_gene = try Gene.initConnectionGene(allocator, try Link.initWithTrait(allocator, gnome1.traits[2], 5.5, gnome1.nodes[2], gnome1.nodes[3], false), 4, 0, false);
    var tmp_genes: std.ArrayList(*Gene) = .fromOwnedSlice(gnome1.genes);
    try tmp_genes.append(allocator, new_gene);
    gnome1.genes = try tmp_genes.toOwnedSlice(allocator);

    // disable one more gene
    gnome1.genes[1].is_enabled = false;

    const res = try gnome1.mutateGeneReenable();
    try std.testing.expect(res);

    // verify first encountered disabled gene was enabled and second disabled gene remains unchanged
    try std.testing.expect(gnome1.genes[1].is_enabled);
    try std.testing.expect(!gnome1.genes[3].is_enabled);
}

test "Genome mate multipoint" {
    const allocator = std.testing.allocator;
    // check equal sized gene pools
    var gnome1 = try buildTestGenome(allocator, 1);
    defer gnome1.deinit(allocator);
    var gnome2 = try buildTestGenome(allocator, 2);
    defer gnome2.deinit(allocator);
    const genome_id: i64 = 3;
    var fitness1: f64 = 1.0;
    var fitness2: f64 = 2.3;

    var prng = std.Random.DefaultPrng.init(42);
    const rand = prng.random();

    var genome_child = try gnome1.mateMultipoint(allocator, rand, gnome2, genome_id, fitness1, fitness2);
    defer genome_child.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 3), genome_child.genes.len);
    try std.testing.expectEqual(@as(usize, 4), genome_child.nodes.len);
    try std.testing.expectEqual(@as(usize, 3), genome_child.traits.len);

    // check unequal sized gene pools
    const new_gene = try Gene.initConnectionGene(allocator, try Link.initWithTrait(allocator, gnome1.traits[2], 5.5, gnome1.nodes[2], gnome1.nodes[3], false), 4, 0, true);
    var tmp_genes: std.ArrayList(*Gene) = .fromOwnedSlice(gnome1.genes);
    try tmp_genes.append(allocator, new_gene);
    gnome1.genes = try tmp_genes.toOwnedSlice(allocator);
    fitness1 = 15;
    fitness2 = 2.3;

    var genome_child2 = try gnome1.mateMultipoint(allocator, rand, gnome2, genome_id, fitness1, fitness2);
    defer genome_child2.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 3), genome_child2.genes.len);
    try std.testing.expectEqual(@as(usize, 4), genome_child2.nodes.len);
    try std.testing.expectEqual(@as(usize, 3), genome_child2.traits.len);
}

test "Genome mate multipoint modular" {
    const allocator = std.testing.allocator;
    // check equal sized gene pools
    var gnome1 = try buildTestGenome(allocator, 1);
    defer gnome1.deinit(allocator);
    var gnome2 = try buildTestModularGenome(allocator, 2);
    defer gnome2.deinit(allocator);
    const genome_id: i64 = 3;
    const fitness1: f64 = 1.0;
    const fitness2: f64 = 2.3;

    var prng = std.Random.DefaultPrng.init(42);
    const rand = prng.random();

    var genome_child = try gnome1.mateMultipoint(allocator, rand, gnome2, genome_id, fitness1, fitness2);
    defer genome_child.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 6), genome_child.genes.len);
    try std.testing.expectEqual(@as(usize, 7), genome_child.nodes.len);
    try std.testing.expectEqual(@as(usize, 3), genome_child.traits.len);
    try std.testing.expectEqual(@as(usize, 1), genome_child.control_genes.?.len);
}

test "Genome mate multipoint avg" {
    const allocator = std.testing.allocator;
    // check equal sized gene pools
    var gnome1 = try buildTestGenome(allocator, 1);
    defer gnome1.deinit(allocator);
    var gnome2 = try buildTestGenome(allocator, 2);
    defer gnome2.deinit(allocator);

    var prng = std.Random.DefaultPrng.init(2);
    const rand = prng.random();

    const genome_id: i64 = 3;
    var fitness1: f64 = 1.0;
    var fitness2: f64 = 2.3;
    var genome_child = try gnome1.mateMultipointAvg(allocator, rand, gnome2, genome_id, fitness1, fitness2);
    defer genome_child.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 3), genome_child.genes.len);
    try std.testing.expectEqual(@as(usize, 4), genome_child.nodes.len);
    try std.testing.expectEqual(@as(usize, 3), genome_child.traits.len);

    // check unequal sized gene pools
    const gene = try Gene.initConnectionGene(allocator, try Link.initWithTrait(allocator, gnome1.traits[2], 5.5, gnome1.nodes[2], gnome1.nodes[3], false), 4, 0, false);
    var tmp_genes: std.ArrayList(*Gene) = .fromOwnedSlice(gnome1.genes);
    try tmp_genes.append(allocator, gene);
    gnome1.genes = try tmp_genes.toOwnedSlice(allocator);
    const gene2 = try Gene.initConnectionGene(allocator, try Link.initWithTrait(allocator, gnome1.traits[2], 5.5, gnome1.nodes[1], gnome1.nodes[3], true), 4, 0, false);
    tmp_genes = .fromOwnedSlice(gnome2.genes);
    try tmp_genes.append(allocator, gene2);
    gnome2.genes = try tmp_genes.toOwnedSlice(allocator);

    fitness1 = 15.0;
    fitness2 = 2.3;
    var genome_child2 = try gnome1.mateMultipointAvg(allocator, rand, gnome2, genome_id, fitness1, fitness2);
    defer genome_child2.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 4), genome_child2.genes.len);
    try std.testing.expectEqual(@as(usize, 4), genome_child2.nodes.len);
    try std.testing.expectEqual(@as(usize, 3), genome_child2.traits.len);
}

test "Genome mate multipoint avg modular" {
    const allocator = std.testing.allocator;
    // check equal sized gene pools
    var gnome1 = try buildTestGenome(allocator, 1);
    defer gnome1.deinit(allocator);
    var gnome2 = try buildTestModularGenome(allocator, 2);
    defer gnome2.deinit(allocator);

    var prng = std.Random.DefaultPrng.init(42);
    const rand = prng.random();

    const genome_id: i64 = 3;
    const fitness1: f64 = 1.0;
    const fitness2: f64 = 2.3;
    var genome_child = try gnome1.mateMultipointAvg(allocator, rand, gnome2, genome_id, fitness1, fitness2);
    defer genome_child.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 6), genome_child.genes.len);
    try std.testing.expectEqual(@as(usize, 7), genome_child.nodes.len);
    try std.testing.expectEqual(@as(usize, 3), genome_child.traits.len);
    try std.testing.expectEqual(@as(usize, 1), genome_child.control_genes.?.len);
}

test "Genome mate singlepoint" {
    const allocator = std.testing.allocator;
    // check equal sized gene pools
    var gnome1 = try buildTestGenome(allocator, 1);
    defer gnome1.deinit(allocator);
    var gnome2 = try buildTestGenome(allocator, 2);
    defer gnome2.deinit(allocator);

    var prng = std.Random.DefaultPrng.init(42);
    const rand = prng.random();

    const genome_id: i64 = 3;
    var genome_child = try gnome1.mateSinglepoint(allocator, rand, gnome2, genome_id);
    defer genome_child.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 3), genome_child.genes.len);
    try std.testing.expectEqual(@as(usize, 4), genome_child.nodes.len);
    try std.testing.expectEqual(@as(usize, 3), genome_child.traits.len);

    // check unequal sized gene pools
    const gene = try Gene.initConnectionGene(allocator, try Link.initWithTrait(allocator, gnome1.traits[2], 5.5, gnome1.nodes[2], gnome1.nodes[3], false), 4, 0, false);
    var tmp_genes: std.ArrayList(*Gene) = .fromOwnedSlice(gnome1.genes);
    try tmp_genes.append(allocator, gene);
    gnome1.genes = try tmp_genes.toOwnedSlice(allocator);
    var genome_child2 = try gnome1.mateSinglepoint(allocator, rand, gnome2, genome_id);
    defer genome_child2.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 3), genome_child2.genes.len);
    try std.testing.expectEqual(@as(usize, 4), genome_child2.nodes.len);
    try std.testing.expectEqual(@as(usize, 3), genome_child2.traits.len);

    // set second Genome genes to first + one more
    tmp_genes = .empty;
    for (gnome1.genes) |gn| {
        try tmp_genes.append(allocator, try Gene.initCopy(allocator, gn, gn.link.trait, gene.link.in_node, gene.link.out_node));
    }
    try tmp_genes.append(allocator, try Gene.initConnectionGene(allocator, try Link.initWithTrait(allocator, gnome1.traits[2], 5.5, gnome1.nodes[2], gnome1.nodes[3], false), 4, 0, false));
    // append additional gene
    try tmp_genes.append(allocator, try Gene.initConnectionGene(allocator, try Link.initWithTrait(allocator, gnome2.traits[2], 5.5, gnome2.nodes[1], gnome2.nodes[3], true), 4, 0, false));
    // free gnome2 old genes
    for (gnome2.genes) |gn| {
        gn.deinit(allocator);
    }
    allocator.free(gnome2.genes);
    gnome2.genes = try tmp_genes.toOwnedSlice(allocator);
    var genome_child3 = try gnome1.mateSinglepoint(allocator, rand, gnome2, genome_id);
    defer genome_child3.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 4), genome_child3.genes.len);
    try std.testing.expectEqual(@as(usize, 4), genome_child3.nodes.len);
    try std.testing.expectEqual(@as(usize, 3), genome_child3.traits.len);
}

test "Genome mate singlepoint module" {
    const allocator = std.testing.allocator;
    // check equal sized gene pools
    var gnome1 = try buildTestGenome(allocator, 1);
    defer gnome1.deinit(allocator);
    var gnome2 = try buildTestModularGenome(allocator, 2);
    defer gnome2.deinit(allocator);

    var prng = std.Random.DefaultPrng.init(42);
    const rand = prng.random();

    const genome_id: i64 = 3;
    var genome_child = try gnome1.mateSinglepoint(allocator, rand, gnome2, genome_id);
    defer genome_child.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 6), genome_child.genes.len);
    try std.testing.expectEqual(@as(usize, 7), genome_child.nodes.len);
    try std.testing.expectEqual(@as(usize, 3), genome_child.traits.len);
    try std.testing.expectEqual(@as(usize, 1), genome_child.control_genes.?.len);
}

// Regression test for audit bug #11: inserting before the first element used to
// underflow the `usize` split-index loop.
test "Genome node insert at front and middle (regression #11)" {
    const allocator = std.testing.allocator;
    var nodes = try allocator.alloc(*NNode, 1);
    nodes[0] = try NNode.init(allocator, 5, .hidden);
    defer {
        for (nodes) |n| n.deinit(allocator);
        allocator.free(nodes);
    }
    nodes = try Genome.nodeInsert(allocator, nodes, try NNode.init(allocator, 3, .hidden));
    nodes = try Genome.nodeInsert(allocator, nodes, try NNode.init(allocator, 1, .hidden));
    nodes = try Genome.nodeInsert(allocator, nodes, try NNode.init(allocator, 4, .hidden));

    const expected = [_]i64{ 1, 3, 4, 5 };
    try std.testing.expectEqual(expected.len, nodes.len);
    for (nodes, expected) |n, id| try std.testing.expectEqual(id, n.id);
}

// Regression test for audit bug #11: same underflow in `geneInsert`.
test "Genome gene insert at front (regression #11)" {
    const allocator = std.testing.allocator;
    var gnome = try buildTestGenome(allocator, 1);
    defer gnome.deinit(allocator);
    const first_innov = gnome.genes[0].innovation_num;
    const new_gene = try Gene.initConnectionGene(allocator, try Link.initWithTrait(allocator, gnome.traits[2], 5.5, gnome.nodes[2], gnome.nodes[3], false), first_innov - 1, 0, false);
    gnome.genes = try Genome.geneInsert(allocator, gnome.genes, new_gene);

    try std.testing.expectEqual(@as(usize, 4), gnome.genes.len);
    try std.testing.expectEqual(first_innov - 1, gnome.genes[0].innovation_num);
    for (gnome.genes[1..], 0..) |gn, i| {
        try std.testing.expect(gn.innovation_num > gnome.genes[i].innovation_num);
    }
}

// Regression test for audit bug #16: the child's MIMO control gene must be linked to the
// child's own copies of the module IO nodes (goNEAT shares the parent's gene; Zig copies and re-links).
test "Genome mate modules re-links control gene to child nodes (regression #16)" {
    const allocator = std.testing.allocator;
    var gnome1 = try buildTestGenome(allocator, 1);
    defer gnome1.deinit(allocator);
    var gnome2 = try buildTestModularGenome(allocator, 2);
    defer gnome2.deinit(allocator);

    var prng = std.Random.DefaultPrng.init(42);
    const rand = prng.random();

    var child = try gnome1.mateMultipoint(allocator, rand, gnome2, 3, 1.0, 2.3);
    defer child.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 1), child.control_genes.?.len);
    const cg = child.control_genes.?[0];
    try std.testing.expect(cg != gnome2.control_genes.?[0]);
    try std.testing.expectEqual(@as(usize, 2), cg.control_node.incoming.items.len);
    try std.testing.expectEqual(@as(usize, 1), cg.control_node.outgoing.items.len);
    try std.testing.expectEqual(@as(usize, 3), cg.io_nodes.len);
    // every IO node of the child's module is one of the child's own nodes (not the parent's)
    for (cg.io_nodes) |io_node| {
        var found = false;
        for (child.nodes) |n| {
            if (n == io_node) found = true;
        }
        try std.testing.expect(found);
        for (gnome2.nodes) |n| try std.testing.expect(n != io_node);
    }
}

// Regression test for audit bug #16: when no module IO node is inherited, the child is a plain genome
// (goNEAT returns NewGenome when mateModules finds no intersecting modules).
test "Genome mate modules without intersection gives plain genome (regression #16)" {
    const allocator = std.testing.allocator;
    var gnome1 = try buildTestGenome(allocator, 1);
    defer gnome1.deinit(allocator);
    var gnome2 = try buildTestModularGenome(allocator, 2);
    defer gnome2.deinit(allocator);

    var prng = std.Random.DefaultPrng.init(42);
    const rand = prng.random();

    // parent 1 (non-modular) is fitter, so parent 2's excess genes (and module IO nodes) are not inherited
    var child = try gnome1.mateMultipoint(allocator, rand, gnome2, 3, 2.3, 1.0);
    defer child.deinit(allocator);

    try std.testing.expect(child.control_genes == null);
    try std.testing.expectEqual(@as(usize, 4), child.nodes.len);
}
