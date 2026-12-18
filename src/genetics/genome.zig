const std = @import("std");
const neat_log = @import("../log.zig");
const trait = @import("../trait.zig");
const neat_pop = @import("population.zig");
const root = @import("root.zig");
const opts = @import("../opts.zig");
const innov = @import("innovation.zig");
const net_node = @import("../network/nnode.zig");
const net_gene = @import("gene.zig");
const net_mimo = @import("mimo_gene.zig");
const utils = @import("../utils/utils.zig");

const NodeActivationType = @import("../math/activations.zig").NodeActivationType;
const randSign = @import("../math/root.zig").randSign;
const getReadableFile = utils.getReadableFile;
const getWritableFile = utils.getWritableFile;
const Options = opts.Options;
const InnovationType = root.InnovationType;
const MutatorType = root.MutatorType;
const GenomeCompatibilityMethod = opts.GenomeCompatibilityMethod;
const Trait = trait.Trait;
const num_trait_params = trait.num_trait_params;
const NNode = net_node.NNode;
const NodeNeuronType = @import("../network/root.zig").NodeNeuronType;
const Network = @import("../network/network.zig").Network;
const Gene = net_gene.Gene;
const Link = @import("../network/link.zig").Link;
const MIMOControlGene = net_mimo.MIMOControlGene;
const Innovation = innov.Innovation;
const Population = neat_pop.Population;

/// The errors returned by Genome operations, such as mutations, mating and checks of a Genome's consistency.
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
    /// The Genome's id.
    id: i64,
    /// The Traits (parameter sets) referenced by the Genome's nodes and genes, owned by the Genome.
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

    /// The JSON format of a Genome: its id, traits, nodes, genes and modules.
    pub const json = struct {
        /// A Genome as stored in JSON, before its nodes, genes and modules are linked to each other.
        pub const Serialized = struct {
            /// The Genome's id.
            id: i64,
            /// The Genome's nodes.
            nodes: []NNode.json.Serialized,
            /// The Genome's traits.
            traits: []*Trait,
            /// The Genome's genes, whose links refer to nodes and traits by id.
            genes: []Gene.json.Serialized,
            /// The Genome's control genes (modules), if any.
            modules: ?[]MIMOControlGene.json.Serialized,
        };

        /// Reads a Genome in the JSON format from the file at `path` (see `read`).
        pub fn readFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !*Genome {
            var file = try getReadableFile(io, path);
            defer file.close(io);
            var buf: [4096]u8 = undefined;
            var reader = file.reader(io, &buf);
            return read(allocator, &reader.interface);
        }

        /// Reads a Genome in the JSON format from `reader`. The caller owns the returned Genome.
        pub fn read(allocator: std.mem.Allocator, reader: *std.Io.Reader) !*Genome {
            var json_reader = std.json.Reader.init(allocator, reader);
            defer json_reader.deinit();
            // Parsed into an arena, and everything the genome keeps is copied out of it: if the JSON is
            // malformed and parsing fails partway, `std.json.parseFromTokenSourceLeaky` wouldn't free what it had
            // already allocated, whereas the arena of `parseFromTokenSource` is always freed.
            const parsed_json = try std.json.parseFromTokenSource(json.Serialized, allocator, &json_reader, .{});
            defer parsed_json.deinit();
            const parsed = parsed_json.value;

            // copy the traits; the nodes, genes and modules below refer to these copies
            const traits = try allocator.alloc(*Trait, parsed.traits.len);
            var trait_count: usize = 0;
            errdefer {
                for (traits[0..trait_count]) |t| t.deinit(allocator);
                allocator.free(traits);
            }
            for (parsed.traits) |t| {
                traits[trait_count] = try Trait.initCopy(allocator, t);
                trait_count += 1;
            }

            const nodes = try allocator.alloc(*NNode, parsed.nodes.len);
            var node_count: usize = 0;
            errdefer {
                for (nodes[0..node_count]) |n| n.deinit(allocator);
                allocator.free(nodes);
            }
            for (parsed.nodes) |n| {
                nodes[node_count] = try NNode.json.deserialize(allocator, n, traits);
                node_count += 1;
            }

            const genes = try allocator.alloc(*Gene, parsed.genes.len);
            var gene_count: usize = 0;
            errdefer {
                for (genes[0..gene_count]) |g| g.deinit(allocator);
                allocator.free(genes);
            }
            for (parsed.genes) |g| {
                genes[gene_count] = try Gene.json.deserialize(allocator, g, traits, nodes);
                gene_count += 1;
            }

            if (parsed.modules) |parsed_modules| {
                const modules = try allocator.alloc(*MIMOControlGene, parsed_modules.len);
                var module_count: usize = 0;
                errdefer {
                    for (modules[0..module_count]) |m| m.deinit(allocator);
                    allocator.free(modules);
                }
                for (parsed_modules) |m| {
                    modules[module_count] = try MIMOControlGene.json.deserialize(allocator, m, traits, nodes);
                    module_count += 1;
                }
                return Genome.initModular(allocator, parsed.id, traits, nodes, genes, modules);
            } else {
                return Genome.init(allocator, parsed.id, traits, nodes, genes);
            }
        }

        /// Writes this Genome in the JSON format to the file at `path`, creating any missing directories.
        pub fn writeFile(self: *const Genome, io: std.Io, path: []const u8) !void {
            var output_file = try getWritableFile(io, path);
            defer output_file.close(io);
            var buf: [4096]u8 = undefined;
            var writer = output_file.writer(io, &buf);
            try write(self, &writer.interface);
        }

        /// Writes this Genome in the JSON format to `writer`.
        pub fn write(self: *const Genome, writer: *std.Io.Writer) !void {
            try std.json.Stringify.value(self, .{}, writer);
            try writer.flush();
        }
    };

    /// The plain text format of a Genome: a `genomestart` line, its traits, nodes and genes, then a `genomeend` line.
    pub const neat = struct {
        /// Reads a Genome in the plain text format from the file at `path` (see `read`).
        pub fn readFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !*Genome {
            var file = try getReadableFile(io, path);
            defer file.close(io);
            var buffer: [4096]u8 = undefined;
            var reader = file.reader(io, &buffer);
            return read(allocator, &reader.interface);
        }

        /// Reads a Genome in the plain text format from `reader`, line by line.
        /// Comment lines (`/* ...`) are logged at the info level, and lines with an unknown keyword are skipped.
        ///
        /// Reading stops after the `genomeend` line, so the
        /// same reader can be passed again to read the next Genome (`Population.neat.read` relies on this).
        pub fn read(allocator: std.mem.Allocator, reader: *std.Io.Reader) !*Genome {
            var genome_id: i64 = 0;
            var trait_list: std.ArrayList(*Trait) = .empty;
            var node_list: std.ArrayList(*NNode) = .empty;
            var gene_list: std.ArrayList(*Gene) = .empty;
            errdefer {
                for (gene_list.items) |g| g.deinit(allocator);
                gene_list.deinit(allocator);
                for (node_list.items) |n| n.deinit(allocator);
                node_list.deinit(allocator);
                for (trait_list.items) |t| t.deinit(allocator);
                trait_list.deinit(allocator);
            }
            // a final line ending doesn't start another (empty) line
            // and a trailing '\r' is dropped from each line
            while (try reader.takeDelimiter('\n')) |raw_line| {
                const line = std.mem.trimEnd(u8, raw_line, "\r");
                var split = std.mem.splitScalar(u8, line, ' ');
                const first = split.first();
                const rest = split.rest();
                if (split.next() == null) {
                    neat_log.debug("line: [{s}] can not be split when reading Genome\n", .{line});
                    return error.MalformedGenomeFile;
                }

                if (std.mem.eql(u8, first, "/*")) {
                    // log comments with Info level
                    neat_log.info("{s}", .{line});
                } else if (std.mem.eql(u8, first, "trait")) {
                    const new_trait = try Trait.neat.deserialize(allocator, rest);
                    trait_list.append(allocator, new_trait) catch |err| {
                        new_trait.deinit(allocator);
                        return err;
                    };
                } else if (std.mem.eql(u8, first, "node")) {
                    const new_node = try NNode.neat.deserialize(allocator, rest, trait_list.items);
                    node_list.append(allocator, new_node) catch |err| {
                        new_node.deinit(allocator);
                        return err;
                    };
                } else if (std.mem.eql(u8, first, "gene")) {
                    const new_gene = try Gene.neat.deserialize(allocator, rest, trait_list.items, node_list.items);
                    gene_list.append(allocator, new_gene) catch |err| {
                        new_gene.deinit(allocator);
                        return err;
                    };
                } else if (std.mem.eql(u8, first, "genomeend")) {
                    genome_id = try std.fmt.parseInt(i64, rest, 10);
                    break;
                }
            }
            const traits = try trait_list.toOwnedSlice(allocator);
            errdefer {
                for (traits) |t| t.deinit(allocator);
                allocator.free(traits);
            }
            const nodes = try node_list.toOwnedSlice(allocator);
            errdefer {
                for (nodes) |n| n.deinit(allocator);
                allocator.free(nodes);
            }
            const genes = try gene_list.toOwnedSlice(allocator);
            errdefer {
                for (genes) |g| g.deinit(allocator);
                allocator.free(genes);
            }
            return Genome.init(allocator, genome_id, traits, nodes, genes);
        }

        /// Writes this Genome in the plain text format to the file at `path`, creating any missing directories.
        pub fn writeFile(self: *const Genome, io: std.Io, path: []const u8) !void {
            var output_file = try getWritableFile(io, path);
            defer output_file.close(io);
            var buffer: [4096]u8 = undefined;
            var writer = output_file.writer(io, &buffer);
            return write(self, &writer.interface);
        }

        /// Writes this Genome to `writer` in the plain text format. Control genes (modules) are not written.
        pub fn write(self: *const Genome, writer: *std.Io.Writer) std.Io.Writer.Error!void {
            // marks the start of genome encoding
            try writer.print("genomestart {d}\n", .{self.id});
            for (self.traits) |tr| {
                try writer.writeAll("trait ");
                try Trait.neat.write(tr, writer);
                try writer.writeByte('\n');
            }
            for (self.nodes) |nd| {
                try writer.writeAll("node ");
                try NNode.neat.write(nd, writer);
                try writer.writeByte('\n');
            }
            for (self.genes) |gn| {
                try writer.writeAll("gene ");
                try Gene.neat.write(gn, writer);
                try writer.writeByte('\n');
            }
            // marks the end of genome encoding
            try writer.print("genomeend {d}\n", .{self.id});
            try writer.flush();
        }
    };

    /// Allocates a new Genome with the given id, taking ownership of the traits `t`, nodes `n` and genes `g`. The
    /// caller owns it.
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

    /// Allocates a new modular Genome (see `init`), also taking ownership of the control genes `mimo`. The caller owns
    /// it.
    pub fn initModular(allocator: std.mem.Allocator, id: i64, t: []*Trait, n: []*NNode, g: []*Gene, mimo: []*MIMOControlGene) !*Genome {
        var genome: *Genome = try Genome.init(allocator, id, t, n, g);
        genome.control_genes = mimo;
        return genome;
    }

    /// Initializes a new Genome with `in` inputs, `out` outputs, `n` out of `max_hidden` hidden units, and random
    /// connectivity. If `recurrent` is true then recurrent connections will be included. The last input is a bias
    /// `link_prob` is the probability of a link. The resulting Genome is not modular.
    pub fn initRand(allocator: std.mem.Allocator, rand: std.Random, new_id: i64, in: i64, out: i64, n: i64, max_hidden: i64, recurrent: bool, link_prob: f64, opt: *const Options) !*Genome {
        const total_nodes = in + out + max_hidden;
        const matrix_dim: usize = @intCast(total_nodes * total_nodes);

        // init cxn matrix (will be randomized)
        const cm = try allocator.alloc(bool, matrix_dim);
        defer allocator.free(cm);

        // no nodes above this number for genome
        const max_node = in + n;
        const first_output: usize = @intCast(total_nodes - out + 1);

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
            errdefer new_node.deinit(allocator);
            new_node.trait = new_trait;
            try nodes.append(allocator, new_node);
        }

        // build hidden nodes (random activation from the registered node activators)
        i = @as(usize, @intCast(in)) + 1;
        while (i <= in + n) : (i += 1) {
            const new_node = try NNode.init(allocator, @as(i64, @intCast(i)), .hidden);
            errdefer new_node.deinit(allocator);
            new_node.trait = new_trait;
            try nodes.append(allocator, new_node);
            new_node.activation_type = try opt.randomNodeActivationType(rand);
        }

        // build the output nodes
        i = first_output;
        while (i <= total_nodes) : (i += 1) {
            const new_node = try NNode.init(allocator, @as(i64, @intCast(i)), .output);
            errdefer new_node.deinit(allocator);
            new_node.trait = new_trait;
            try nodes.append(allocator, new_node);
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
                        if (!recurrent) create_gene = false; // skip recurrent cxns
                    }

                    // add new cxn (gene) to genome
                    if (create_gene) {
                        // retrieve nodes
                        i = 0;
                        while (i < nodes.items.len and (in_node == null or out_node == null)) : (i += 1) {
                            const node_id = nodes.items[i].id;
                            if (node_id == row) in_node = nodes.items[i];
                            if (node_id == col) out_node = nodes.items[i];
                        }
                        // create gene
                        const weight: f64 = @as(f64, @floatFromInt(randSign(i32, rand))) * rand.float(f64);
                        const gene = try Gene.initWithTrait(allocator, new_trait, weight, in_node, out_node, flag_recurrent, @as(i64, @intCast(count)), weight);
                        errdefer gene.deinit(allocator);
                        // add gene to genome
                        try genes.append(allocator, gene);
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

    /// Frees the Genome's phenotype (if built), genes, nodes, traits and control genes, and the Genome itself.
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

    /// Writes the Genome's nodes, genes and traits, one per line, between `GENOME START` and `GENOME END` lines, for
    /// printing.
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

    /// Returns the number of enabled Genes (the expressed ones).
    pub fn extrons(self: *const Genome) i64 {
        var total: i64 = 0;
        for (self.genes) |gene| {
            if (gene.is_enabled) total += 1;
        }
        return total;
    }

    /// Tests equality of Genome against another Genome.
    pub fn isEql(self: *const Genome, og: *const Genome) !bool {
        if (self.traits.len != og.traits.len) {
            neat_log.debug("traits count mismatch: {d} != {d}", .{ self.traits.len, og.traits.len });
            return GenomeError.GenomeTraitsCountMismatch;
        }
        for (og.traits, 0..) |tr, i| {
            if (!tr.isEql(self.traits[i])) {
                neat_log.debug("traits mismatch, expected: {any}, but found: {any}", .{ tr, self.traits[i] });
                return GenomeError.GenomeTraitsMismatch;
            }
        }
        if (self.nodes.len != og.nodes.len) {
            neat_log.debug("nodes count mismatch: {d} != {d}", .{ self.nodes.len, og.nodes.len });
            return GenomeError.GenomeNodesCountMismatch;
        }
        for (og.nodes, 0..) |nd, i| {
            if (!nd.isEql(self.nodes[i])) {
                neat_log.debug("nodes mismatch, expected: {any}\n, but found: {any}", .{ nd, self.nodes[i] });
                return GenomeError.GenomeNodesMismatch;
            }
        }
        if (self.genes.len != og.genes.len) {
            neat_log.debug("genes count mismatch: {d} != {d}", .{ self.genes.len, og.genes.len });
            return GenomeError.GenomeGenesCountMismatch;
        }
        for (og.genes, 0..) |gen, i| {
            if (!gen.isEql(self.genes[i])) {
                neat_log.debug("genes mismatch, expected: {any}\n, but found: {any}", .{ gen, self.nodes[i] });
                return GenomeError.GenomeGenesMismatch;
            }
        }
        if ((self.control_genes == null and og.control_genes != null) or (self.control_genes != null and og.control_genes == null)) {
            neat_log.debug("control genes mismatch: {any} != {any}", .{ self.control_genes, og.control_genes });
            return GenomeError.GenomeControlGenesMismatch;
        }
        if (self.control_genes != null and og.control_genes != null) {
            if (self.control_genes.?.len != og.control_genes.?.len) {
                neat_log.debug("control genes count mismatch: {d} != {d}", .{ self.control_genes.?.len, og.control_genes.?.len });
                return GenomeError.GenomeControlGenesCountMismatch;
            }
            for (og.control_genes.?, 0..) |cg, i| {
                if (!cg.isEql(self.control_genes.?[i])) {
                    neat_log.debug("control genes mismatch, expected: {any}\n, but found: {any}", .{ cg, self.control_genes.?[i] });
                    return GenomeError.GenomeControlGenesMismatch;
                }
            }
        }

        return true;
    }

    /// Returns the Id of the final NNode in this Genome.
    pub fn getLastNodeId(self: *const Genome) !i64 {
        if (self.nodes.len == 0) {
            neat_log.debug("Genome has no nodes", .{});
            return GenomeError.GenomeHasNoNodes;
        }
        var id = self.nodes[self.nodes.len - 1].id;
        if (self.control_genes) |scg| {
            for (scg) |cg| {
                if (cg.control_node.id > id) id = cg.control_node.id;
            }
        }
        return id;
    }

    /// Returns the innovation number after the highest one of the Genome's last gene and last control gene. Returns
    /// `error.GenomeHasNoGenes` if the Genome has no genes.
    pub fn getNextGeneInnovNum(self: *const Genome) !i64 {
        var inn_num: i64 = 0;
        if (self.genes.len > 0) {
            inn_num = self.genes[self.genes.len - 1].innovation_num;
        } else {
            neat_log.debug("Genome has no genes", .{});
            return GenomeError.GenomeHasNoGenes;
        }
        // check control genes (if any)
        if (self.control_genes != null and self.control_genes.?.len > 0) {
            const c_inn_num = self.control_genes.?[self.control_genes.?.len - 1].innovation_num;
            if (c_inn_num > inn_num) inn_num = c_inn_num;
        }
        return inn_num + 1;
    }

    /// Inserts the node into this Genome's nodes, keeping them sorted by id, and maps its id to it.
    pub fn addNode(self: *Genome, allocator: std.mem.Allocator, node: *NNode) !void {
        self.nodes = try nodeInsert(allocator, self.nodes, node);
        try self.mapNodeId(allocator, node);
    }

    /// Inserts each of the nodes into this Genome (see `addNode`).
    pub fn addNodes(self: *Genome, allocator: std.mem.Allocator, nodes: []*NNode) !void {
        for (nodes) |n| try self.addNode(allocator, n);
    }

    /// Maps the node's id to the node, for lookups with `getNodeWithId`.
    pub fn mapNodeId(self: *Genome, allocator: std.mem.Allocator, node: *NNode) !void {
        try self.node_by_id_map.put(allocator, node.id, node);
    }

    /// Returns the complexity of the phenotype (Network) this Genome expresses: the number of nodes plus the
    /// number of links, counting only enabled genes and enabled MIMO control genes (as `genesis` does). Equal to
    /// `Network.complexity()` of the phenotype, but doesn't require the phenotype to be built.
    pub fn complexity(self: *const Genome) usize {
        var res = self.nodes.len;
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
    pub fn hasNode(self: *const Genome, node: ?*const NNode) !bool {
        if (node) |n| {
            const id = try self.getLastNodeId();
            if (n.id > id) return false;
            for (self.nodes) |sn| if (sn.id == n.id) return true;
        }
        return false;
    }

    /// Returns true if this Genome already includes provided Gene.
    pub fn hasGene(self: *const Genome, gene: *const Gene) !bool {
        const inn = try self.getNextGeneInnovNum();
        // gene has innovation num greater than found in this genome;
        // this means that this gene is not from this genome lineage
        if (gene.innovation_num >= inn) return false;
        // find genetically equal link in this genome to the provided gene
        for (self.genes) |g| {
            if (g.link.isGeneticallyEql(gene.link)) return true;
        }
        return false;
    }

    /// Generates a Network phenotype from this Genome with specified Id.
    pub fn genesis(self: *Genome, allocator: std.mem.Allocator, net_id: i64) !*Network {
        // the lists are sized up front, so `toOwnedSlice` hands them over without reallocating
        var in_count: usize = 0;
        var out_count: usize = 0;
        for (self.nodes) |n| {
            if (n.neuron_type == .input or n.neuron_type == .bias) {
                in_count += 1;
            } else if (n.neuron_type == .output) {
                out_count += 1;
            }
        }
        var in_list: std.ArrayList(*NNode) = try .initCapacity(allocator, in_count);
        errdefer in_list.deinit(allocator);
        var out_list: std.ArrayList(*NNode) = try .initCapacity(allocator, out_count);
        errdefer out_list.deinit(allocator);
        var all_list: std.ArrayList(*NNode) = try .initCapacity(allocator, self.nodes.len);
        errdefer all_list.deinit(allocator);

        var new_node: *NNode = undefined;
        // create the network nodes
        for (self.nodes) |n| {
            new_node = try NNode.initCopy(allocator, n, n.trait);
            if (n.neuron_type == .input or n.neuron_type == .bias) {
                in_list.appendAssumeCapacity(new_node);
            } else if (n.neuron_type == .output) {
                out_list.appendAssumeCapacity(new_node);
            }
            all_list.appendAssumeCapacity(new_node);
            n.phenotype_analogue = new_node;
        }

        if (self.genes.len == 0) {
            neat_log.debug("network built without GENES; the result can be unpredictable", .{});
            return GenomeError.NetworkBuiltWithoutGenes;
        }

        if (out_list.items.len == 0) {
            neat_log.debug("network without OUTPUTS; the result can be unpredictable. Genome: {f}", .{self});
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
        if (self.phenotype) |phenotype| phenotype.deinit(allocator);
        self.phenotype = new_net;
        return new_net;
    }

    /// Initializes a new Genome with the specified Id by copying an existing Genome.
    pub fn duplicate(self: *const Genome, allocator: std.mem.Allocator, new_id: i64) !*Genome {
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
                neat_log.debug("incoming node: {d} not found for gene {f}", .{ gn.link.in_node.?.id, gn });
                return GenomeError.IncomingNodeNotFound;
            }
            const out_node = root.nodeWithId(gn.link.out_node.?.id, nodes_dup);
            if (out_node == null) {
                neat_log.debug("outgoing node: {d} not found for gene {f}", .{ gn.link.out_node.?.id, gn });
                return GenomeError.OutgoingNodeNotFound;
            }
            // Find the duplicate of trait associated with this gene
            const assoc_trait = if (gn.link.trait) |t| root.traitWithId(t.id.?, traits_dup) else null;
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
                const assoc_trait = if (control_node.trait) |at| root.traitWithId(at.id.?, traits_dup) else null;
                var node_copy = try NNode.initCopy(allocator, control_node, assoc_trait);
                // add incoming links
                for (control_node.incoming.items) |l| {
                    const in_node = root.nodeWithId(l.in_node.?.id, nodes_dup);
                    if (in_node == null) {
                        neat_log.debug("incoming node: {d} not found for control node: {d}\n", .{ l.in_node.?.id, control_node.id });
                        return GenomeError.IncomingNodeNotFound;
                    }
                    const new_in_link = try Link.initCopy(allocator, l, in_node.?, node_copy);
                    try node_copy.incoming.append(allocator, new_in_link);
                }
                // add outgoing links
                for (control_node.outgoing.items) |l| {
                    const out_node = root.nodeWithId(l.out_node.?.id, nodes_dup);
                    if (out_node == null) {
                        neat_log.debug("outgoing node: {d} not found for control node: {d}\n", .{ l.out_node.?.id, control_node.id });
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
    pub fn verify(self: *const Genome) !bool {
        if (self.genes.len == 0) {
            neat_log.debug("Genome has no Genes\n", .{});
            return GenomeError.GenomeHasNoGenes;
        }
        if (self.nodes.len == 0) {
            neat_log.debug("Genome has no Nodes\n", .{});
            return GenomeError.GenomeHasNoNodes;
        }
        if (self.traits.len == 0) {
            neat_log.debug("Genome has no Traits\n", .{});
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
                if (in_node.id == self.nodes[i].id) input_found = true;
                if (out_node.id == self.nodes[i].id) out_found = true;
            }

            // check results
            if (!input_found) {
                neat_log.debug("missing input node of gene in the genome nodes list\n", .{});
                return GenomeError.GenomeMissingInputNode;
            }
            if (!out_found) {
                neat_log.debug("missing output node of gene in the genome nodes list\n", .{});
                return GenomeError.GenomeMissingOutputNode;
            }
        }
        // validate node's in order
        var last_id: i64 = 0;
        for (self.nodes) |n| {
            if (n.id < last_id) {
                neat_log.debug("nodes out of order in genome\n", .{});
                return GenomeError.GenomeNodesOutOfOrder;
            }
            last_id = n.id;
        }

        // validate no duplicate Genes
        for (self.genes) |gn| {
            for (self.genes) |gn2| {
                if (!std.meta.eql(gn, gn2) and gn.link.isGeneticallyEql(gn2.link)) {
                    neat_log.debug("duplicate genes found: {f} == {f}\n", .{ gn, gn2 });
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
                    neat_log.debug("two gene disables in a row\n", .{});
                    return GenomeError.GenomeConsecutiveGenesDisabled;
                }
                disabled = !gn.is_enabled;
            }
        }

        return true;
    }

    /// Inserts `n` into `nodes`, keeping them sorted by id, and returns the grown slice (`nodes` is reallocated with
    /// `allocator`). A null node is logged and ignored.
    pub fn nodeInsert(allocator: std.mem.Allocator, nodes: []*NNode, n: ?*NNode) ![]*NNode {
        var used_nodes = nodes;
        if (n == null) {
            neat_log.warn("GENOME: attempting to insert NIL node into genome nodes, recovered\n", .{});
            return used_nodes;
        }
        var idx: usize = used_nodes.len;
        // quick insert @ beginning or end
        if (idx == 0 or n.?.id >= used_nodes[idx - 1].id) {
            // quick insert at the end
        } else if (n.?.id <= used_nodes[0].id) {
            // insert first
            idx = 0;
        } else {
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
        }
        // grow the slice in place when the allocator can, then shift the tail up to make room
        const old_len = used_nodes.len;
        used_nodes = try allocator.realloc(used_nodes, old_len + 1);
        std.mem.copyBackwards(*NNode, used_nodes[idx + 1 ..], used_nodes[idx..old_len]);
        used_nodes[idx] = n.?;
        return used_nodes;
    }

    /// Inserts `g` into `genes`, keeping them sorted by innovation number, and returns the grown slice (`genes` is
    /// reallocated with `allocator`). A null gene is logged and ignored.
    pub fn geneInsert(allocator: std.mem.Allocator, genes: []*Gene, g: ?*Gene) ![]*Gene {
        var used_genes = genes;
        if (g == null) {
            neat_log.warn("GENOME: attempting to insert null Gene into genome Genes, recovered\n", .{});
            return used_genes;
        }
        var idx = used_genes.len;
        // quick insert @ beginning or end
        if (idx == 0 or g.?.innovation_num >= used_genes[idx - 1].innovation_num) {
            // quick insert at the end
        } else if (g.?.innovation_num <= used_genes[0].innovation_num) {
            // insert first
            idx = 0;
        } else {
            // find split idx
            var i = idx;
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
        }
        // grow the slice in place when the allocator can, then shift the tail up to make room
        const old_len = used_genes.len;
        used_genes = try allocator.realloc(used_genes, old_len + 1);
        std.mem.copyBackwards(*Gene, used_genes[idx + 1 ..], used_genes[idx..old_len]);
        used_genes[idx] = g.?;
        return used_genes;
    }

    /// This function gives a measure of compatibility between two Genomes by computing a linear combination of three
    /// characterizing variables of their compatibility. The three variables represent PERCENT DISJOINT GENES,
    /// PERCENT EXCESS GENES, MUTATIONAL DIFFERENCE WITHIN MATCHING GENES. So the formula for compatibility
    /// is:  disjoint_coeff * pdg + excess_coeff * peg + mutdiff_coeff * mdmg
    /// The three coefficients are global system parameters.
    /// The bigger returned value the less compatible the genomes.
    ///
    /// Fully compatible genomes has 0.0 returned.
    pub fn compatability(self: *const Genome, og: *const Genome, opt: *const Options) f64 {
        return switch (opt.gen_compat_method) {
            .linear => self.compatLinear(og, opt),
            .fast => self.compatFast(og, opt),
        };
    }

    /// Returns the compatibility of this Genome with `og` (see `compatability`) if it is less than `bound`, else null.
    /// When the compatibility coefficients are all non-negative, the computation stops as soon as the running total
    /// reaches `bound`, since the rest of the terms can only add to it; the value returned is otherwise the same as
    /// `compatability` returns. Used by `Population.speciate`, where only values below the threshold matter.
    pub fn compatabilityBelow(self: *const Genome, og: *const Genome, opt: *const Options, bound: f64) ?f64 {
        // `!(x >= 0)` is also true for NaN coefficients, which disable the early exit
        const can_stop_early = !(!(opt.disjoint_coeff >= 0) or !(opt.excess_coeff >= 0) or !(opt.mut_diff_coeff >= 0));
        const compat = if (can_stop_early) switch (opt.gen_compat_method) {
            .linear => self.compatLinearImpl(og, opt, true, bound),
            .fast => self.compatFastImpl(og, opt, true, bound),
        } else self.compatability(og, opt);
        return if (compat < bound) compat else null;
    }

    /// The compatibility checking method with linear performance depending on the size of the lognest genome in comparison.
    /// When genomes are small this method is compatible in performance with Genome#compatFast method.
    /// The compatibility formula remains the same: disjoint_coeff * pdg + excess_coeff * peg + mutdiff_coeff * mdmg
    /// where: pdg - PERCENT DISJOINT GENES, peg - PERCENT EXCESS GENES, and mdmg - MUTATIONAL DIFFERENCE WITHIN MATCHING GENES
    ///
    /// Fully compatible genomes has 0.0 returned.
    pub fn compatLinear(self: *const Genome, og: *const Genome, opt: *const Options) f64 {
        return self.compatLinearImpl(og, opt, false, 0);
    }

    /// `compatLinear`; when `bounded`, returns early with a partial total once it reaches `bound` (only valid for
    /// non-negative coefficients, see `compatabilityBelow`).
    fn compatLinearImpl(self: *const Genome, og: *const Genome, opt: *const Options, comptime bounded: bool, bound: f64) f64 {
        var num_disjoint: f64 = 0;
        var num_excess: f64 = 0;
        var mut_diff_total: f64 = 0;
        var num_matching: f64 = 0;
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
                num_excess += 1;
                i_2 += 1;
            } else if (i_2 >= size_2) {
                num_excess += 1;
                i_1 += 1;
            } else {
                gene_1 = self.genes[i_1];
                gene_2 = og.genes[i_2];
                const p1_innov = gene_1.innovation_num;
                const p2_innov = gene_2.innovation_num;

                if (p1_innov == p2_innov) {
                    num_matching += 1;
                    const mut_diff = @abs(gene_1.mutation_num - gene_2.mutation_num);
                    mut_diff_total += mut_diff;
                    i_1 += 1;
                    i_2 += 1;
                } else if (p1_innov < p2_innov) {
                    i_1 += 1;
                    num_disjoint += 1;
                } else if (p2_innov < p1_innov) {
                    i_2 += 1;
                    num_disjoint += 1;
                }
            }
            if (bounded) {
                // the final value adds the (non-negative) mutation difference term to this partial sum
                const partial = opt.disjoint_coeff * num_disjoint + opt.excess_coeff * num_excess;
                if (partial >= bound) return partial;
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
    pub fn compatFast(self: *const Genome, og: *const Genome, opt: *const Options) f64 {
        return self.compatFastImpl(og, opt, false, 0);
    }

    /// `compatFast`; when `bounded`, returns early with a partial total once it reaches `bound` (only valid for
    /// non-negative coefficients, see `compatabilityBelow`).
    fn compatFastImpl(self: *const Genome, og: *const Genome, opt: *const Options, comptime bounded: bool, bound: f64) f64 {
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
        var compat: f64 = 0;
        var mut_diff: f64 = 0;
        var list1_idx = @as(i64, @intCast(list1_count)) - 1;
        var list2_idx = @as(i64, @intCast(list2_count)) - 1;
        var gene_1 = self.genes[@intCast(list1_idx)];
        var gene_2 = og.genes[@intCast(list2_idx)];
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

            // the rest of the terms are non-negative, so the total can't drop below `bound` again
            if (bounded and compat >= bound) return compat;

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
        if (num_matching > 0) compat += mut_diff * opt.mut_diff_coeff / @as(f64, @floatFromInt(num_matching));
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
    pub fn mutateConnectSensors(self: *Genome, allocator: std.mem.Allocator, io: std.Io, rand: std.Random, innovations: *Population, _: *const Options) !bool {
        if (self.genes.len == 0) {
            neat_log.debug("GENOME ID: {d} ---- mutateConnectSensors FAILED; Genome has no Genes!", .{self.id});
            return false;
        }

        // find all sensors/outputs
        var sensors: std.ArrayList(*NNode) = .empty;
        defer sensors.deinit(allocator);
        var outputs: std.ArrayList(*NNode) = .empty;
        defer outputs.deinit(allocator);
        for (self.nodes) |n| switch (n.isSensor()) {
            true => try sensors.append(allocator, n),
            false => try outputs.append(allocator, n),
        };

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
            // store disconnected sensor
            if (!connected) try disconnected_sensors.append(allocator, sensor);
        }

        // if all sensors are connected - stop
        if (disconnected_sensors.items.len == 0) {
            neat_log.debug("GENOME ID: {d} ---- mutateConnectSensors FAILED; all sensors are connected!", .{self.id});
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
                    const new_weight = @as(f64, @floatFromInt(randSign(i32, rand))) * rand.float(f64) * 10;
                    // read next innovation id
                    const next_innov_id = innovations.getNextInnovationNumber();

                    // create new gene
                    gene = try Gene.initWithTrait(allocator, self.traits[trait_num], new_weight, sensor, output, false, next_innov_id, new_weight);

                    // add the innovation for created link
                    const new_innovation = try Innovation.initForLink(allocator, sensor.id, output.id, next_innov_id, new_weight, trait_num);
                    try innovations.storeInnovation(allocator, io, new_innovation);
                } else if (gene != null and try self.hasGene(gene.?)) {
                    neat_log.info("GENOME: Connect sensors innovation found [{any}] in the same genome [{d}] for gene: {f}\n{f}", .{ innovation_found, self.id, gene.?, self });
                    gene.?.deinit(allocator);
                    return false;
                }

                // add the new Gene to the Genome
                if (gene) |g| {
                    self.genes = try geneInsert(allocator, self.genes, g);
                    link_added = true;
                }
            }
        }
        return link_added;
    }

    /// Mutates this Genome by adding a link between two nodes that aren't linked yet (a recurrent one with probability
    /// `recur_only_prob`). The innovation is looked up in, or added to, the innovations of the current generation.
    /// Returns whether a link was added.
    pub fn mutateAddLink(self: *Genome, allocator: std.mem.Allocator, io: std.Io, rand: std.Random, innovations: *Population, opt: *const Options, generation: usize) !bool {
        const nodes_len = self.nodes.len;
        if (self.phenotype == null) {
            // build the phenotype (Network) on demand, using the generation as the network id
            _ = try self.genesis(allocator, @as(i64, @intCast(generation)));
        } else if (nodes_len == 0) {
            neat_log.debug("GENOME ID: {d} ---- mutate add link FAILED; cannot add link to Genome missing nodes (NNode)!", .{self.id});
            return GenomeError.GenomeHasNoNodes;
        }

        // decide whether to make link recurrent
        const do_recur = if (rand.float(f64) < opt.recur_only_prob) true else false;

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
                const loop_recur = if (rand.float(f64) > 0.5) true else false;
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
                    neat_log.debug("GENOME: LOOP DETECTED DURING A RECURRENCY CHECK -> node in: {f} <-> node out: {f}", .{ node1.?.phenotype_analogue, node2.?.phenotype_analogue });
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
                const trait_num = rand.uintLessThan(usize, self.traits.len);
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
                neat_log.info("GENOME: Mutate add link innovation found [{any}] in the same genome [{d}] for gene: {f}\n{f}\n", .{ innovation_found, self.id, gene.?, self });
                gene.?.deinit(allocator);
                return false;
            }

            // sanity check
            if (gene != null and gene.?.link.in_node.?.id == gene.?.link.out_node.?.id and !do_recur) {
                neat_log.warn("Recurent link created when recurency is not enabled: {f}", .{gene.?});
                neat_log.debug("wrong gene created\n{f}", .{self});
                gene.?.deinit(allocator);
                return GenomeError.WrongGeneCreated;
            }

            // add the new Gene to Genome
            if (gene) |g| self.genes = try geneInsert(allocator, self.genes, g);
        }
        return found;
    }

    /// Mutates this Genome by splitting a random enabled link with a new hidden node: the old link is disabled and
    /// replaced by a link into the node with weight 1 and a link out of it with the old weight. The innovation is
    /// looked up in, or added to, the innovations of the current generation. Returns whether a node was added.
    pub fn mutateAddNode(self: *Genome, allocator: std.mem.Allocator, io: std.Io, rand: std.Random, innovations: *Population, opt: *const Options) !bool {
        // it's possible to have network without any link
        if (self.genes.len == 0) return false;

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
                if (gene.?.is_enabled and gene.?.link.in_node.?.neuron_type != .bias) found = true;
                try_count += 1;
            }
        }
        if (!found or gene == null) {
            // failed to find appropriate gene
            neat_log.debug("GENOME ID: {d} ---- mutate add node FAILED; unable to find appropriate gene!", .{self.id});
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
            neat_log.debug("GENOME ID: {d} ---- mutate add node FAILED; Anomalous link found with either IN or OUT node not set!", .{self.id});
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
            neat_log.info("GENOME: Add node innovation found [{any}] in the same genome [{d}] for node [{d}]\n{f}\n", .{ innovation_found, self.id, node.?.id, self });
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

    /// Mutates the weights of this Genome's links by up to `power`: each one is perturbed (`gaussian`) or, with
    /// `gold_gaussian`, replaced with a random weight. `rate` scales how many links are mutated. Genes at the tail of
    /// the Genome, the newest ones, are mutated more often, and occasionally every weight is mutated severely.
    pub fn mutateLinkWeights(self: *const Genome, rand: std.Random, power: f64, rate: f64, mutation_type: MutatorType) !bool {
        if (self.genes.len == 0) {
            neat_log.debug("Genome has no genes", .{});
            return GenomeError.GenomeHasNoGenes;
        }

        // occassionally, really mix things up
        const severe = if (rand.float(f64) > 0.5) true else false;

        // walk through genes, perturbing their link's weights
        var num: f64 = 0;
        const genes_count: f64 = @floatFromInt(self.genes.len);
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
            } else if (genes_count >= 10 and num > end_part) {
                gauss_point = 0.5; // Mutate by modification % of connections
                cold_gauss_point = 0.3; // Mutate the rest by replacement % of the time
            } else {
                // 50% of the time, don't do any cold mutation
                gauss_point = 1 - rate;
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
            num += 1;
        }
        return true;
    }

    /// Mutates the parameters of a random trait of this Genome.
    pub fn mutateRandomTrait(self: *const Genome, rand: std.Random, ctx: *const Options) !bool {
        if (self.traits.len == 0) {
            neat_log.debug("Genome has no traits", .{});
            return GenomeError.GenomeHasNoTraits;
        }

        // choose random trait idx
        const trait_num = rand.uintLessThan(usize, self.traits.len);
        // retrieve and mutate trait
        self.traits[trait_num].mutate(rand, ctx.trait_mut_power, ctx.trait_param_mut_prob);
        return true;
    }

    /// Assigns a random trait to a random link, `times` times.
    pub fn mutateLinkTrait(self: *const Genome, rand: std.Random, times: usize) !bool {
        if (self.traits.len == 0 or self.genes.len == 0) {
            neat_log.debug("Genome has either no traits or genes", .{});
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

    /// Assigns a random trait to a random node, `times` times.
    pub fn mutateNodeTrait(self: *const Genome, rand: std.Random, times: usize) !bool {
        if (self.traits.len == 0 or self.nodes.len == 0) {
            neat_log.debug("Genome has either no traits or nodes", .{});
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

    /// Disables a random enabled gene, `times` times, but only when another enabled gene leaves the same input node, so
    /// that part of the network isn't cut off.
    pub fn mutateToggleEnable(self: *const Genome, rand: std.Random, times: usize) !bool {
        if (self.genes.len == 0) {
            neat_log.debug("Genome has no genes to toggle", .{});
            return GenomeError.GenomeHasNoGenes;
        }

        var i: usize = 0;
        while (i < times) : (i += 1) {
            // choose random gene
            const gene_num = rand.uintLessThan(usize, self.genes.len);

            const gene = self.genes[gene_num];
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

    /// Re-enables the first disabled gene, if any, and returns true. Returns `error.GenomeHasNoGenes` if the Genome has
    /// no genes.
    pub fn mutateGeneReenable(self: *const Genome) !bool {
        if (self.genes.len == 0) {
            neat_log.debug("Genome has no genes to re-enable", .{});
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

    /// Applies each non-structural mutation (traits, link weights, toggling and re-enabling genes) with its probability
    /// from the options. Returns whether any mutation was made.
    pub fn mutateAllNonstructural(self: *const Genome, rand: std.Random, ctx: *const Options) !bool {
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

    /// Mates this Genome with `og` by multipoint crossover: matching genes are inherited from either parent at random,
    /// and disjoint and excess genes from the fitter parent (by `fitness1` and `fitness2`). Returns the child Genome
    /// with id `genome_id`.
    pub fn mateMultipoint(self: *Genome, allocator: std.mem.Allocator, rand: std.Random, og: *Genome, genome_id: i64, fitness1: f64, fitness2: f64) !*Genome {
        // verify genomes have same trait count
        if (self.traits.len != og.traits.len) {
            neat_log.debug("Genomes has different traits count, {d} != {d}", .{ self.traits.len, og.traits.len });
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
                const node_trait_num: usize = if (node.trait) |t| @intCast(t.id.? - self.traits[0].id.?) else 0;

                // create a new node off of the sensor or output
                const o_node = try NNode.initCopy(allocator, node, new_traits[node_trait_num]);

                // add the node
                new_nodes = try nodeInsert(allocator, new_nodes, o_node);
                try child_nodes_map.put(allocator, o_node.id, o_node);
            }
        }

        // determine which genome is better
        const p1_better = if (fitness1 > fitness2 or (fitness1 == fitness2 and self.genes.len < og.genes.len)) true else false;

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
                if (p1_better) skip = true; // skip excess from the worse genome
            } else if (i_2 >= size2) {
                chosen_gene = self.genes[i_1];
                i_1 += 1;
                if (!p1_better) skip = true; // skip excess from the worse genome
            } else {
                const p1_gene = self.genes[i_1];
                const p2_gene = og.genes[i_2];

                // extract current innovation numbers
                const p1_innov = p1_gene.innovation_num;
                const p2_innov = p2_gene.innovation_num;

                if (p1_innov == p2_innov) {
                    chosen_gene = if (rand.float(f64) < 0.5) p1_gene else p2_gene;
                    // if one is disabled, the corresponding gene in the offspring will likely be disabled
                    if (!p1_gene.is_enabled or !p2_gene.is_enabled and rand.float(f64) < 0.75) disable = true;
                    i_1 += 1;
                    i_2 += 1;
                } else if (p1_innov < p2_innov) {
                    chosen_gene = p1_gene;
                    i_1 += 1;
                    if (!p1_better) skip = true; // skip disjoint from the worse genome
                } else {
                    chosen_gene = p2_gene;
                    i_2 += 1;
                    if (p1_better) skip = true; // skip disjoint from the worse genome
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
                    const in_node_trait_num: usize = if (in_node.trait) |t| @intCast(t.id.? - self.traits[0].id.?) else 0;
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
                    const out_node_trait_num: usize = if (out_node.trait) |t| @intCast(t.id.? - self.traits[0].id.?) else 0;
                    new_out_node = try NNode.initCopy(allocator, out_node, new_traits[out_node_trait_num]);
                    new_nodes = try nodeInsert(allocator, new_nodes, new_out_node);
                    try child_nodes_map.put(allocator, new_out_node.?.id, new_out_node.?);
                }

                // The subtracted number normalizes depending on whether traits start counting at 1 or 0
                const gene_trait_num: usize = if (chosen_gene.link.trait) |t| @intCast(t.id.? - self.traits[0].id.?) else 0;
                // add the gene
                var gene = try Gene.initCopy(allocator, chosen_gene, new_traits[gene_trait_num], new_in_node, new_out_node);
                if (disable) gene.is_enabled = false;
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

    /// Mates this Genome with `og` like `mateMultipoint`, except that matching genes are averaged into a new gene
    /// instead of being picked from one parent. Returns the child Genome with id `genome_id`.
    pub fn mateMultipointAvg(self: *Genome, allocator: std.mem.Allocator, rand: std.Random, og: *Genome, genome_id: i64, fitness1: f64, fitness2: f64) !*Genome {
        // verify both Genomes have same number of traits
        if (self.traits.len != og.traits.len) {
            neat_log.debug("Genomes has different traits count, {d} != {d}", .{ self.traits.len, og.traits.len });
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
                const node_trait_num: usize = if (node.trait) |t| @intCast(t.id.? - self.traits[0].id.?) else 0;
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
        const p1_better = if (fitness1 > fitness2 or (fitness1 == fitness2 and self.genes.len < og.genes.len)) true else false; // indicates whether the first genome is better or not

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
                if (p1_better) skip = true; // skip excess from the worse genome
            } else if (i_2 >= size2) {
                chosen_gene = self.genes[i_1];
                i_1 += 1;
                if (!p1_better) skip = true; // skip excess from the worse genome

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
                    if (!p1_gene.is_enabled or !p2_gene.is_enabled and rand.float(f64) < 0.75) avg_gene.is_enabled = false;
                    chosen_gene = avg_gene;
                    i_1 += 1;
                    i_2 += 1;
                } else if (p1_innov < p2_innov) {
                    chosen_gene = p1_gene;
                    i_1 += 1;
                    if (!p1_better) skip = true; // skip disjoint from the worse genome
                } else {
                    chosen_gene = p2_gene;
                    i_2 += 1;
                    if (p1_better) skip = true; // skip disjoint from the worse genome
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
                    const in_node_trait_num: usize = if (in_node.trait) |t| @intCast(t.id.? - self.traits[0].id.?) else 0;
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
                    const out_node_trait_num: usize = if (out_node.trait) |t| @intCast(t.id.? - self.traits[0].id.?) else 0;
                    new_out_node = try NNode.initCopy(allocator, out_node, new_traits[out_node_trait_num]);
                    new_nodes = try nodeInsert(allocator, new_nodes, new_out_node);
                    try child_nodes_map.put(allocator, new_out_node.?.id, new_out_node.?);
                }

                // the subtracted number normalizes depending on whether traits start counting at 1 or 0
                const gene_trait_num: usize = if (chosen_gene.link.trait) |t| @intCast(t.id.? - self.traits[0].id.?) else 0;
                // add the gene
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

    /// Mates this Genome with `og` by single point crossover: the genes before a random crossing point come from one
    /// parent and the rest from the other, with the gene at the crossing point averaged. Returns the child Genome with
    /// id `genome_id`.
    pub fn mateSinglepoint(self: *Genome, allocator: std.mem.Allocator, rand: std.Random, og: *Genome, genome_id: i64) !*Genome {
        // verify both Genomes have same number of traits
        if (self.traits.len != og.traits.len) {
            neat_log.debug("Genomes has different traits count, {d} != {d}", .{ self.traits.len, og.traits.len });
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
                const node_trait_num: usize = if (node.trait) |t| @intCast(t.id.? - self.traits[0].id.?) else 0;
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
                        avg_gene.link.trait = if (rand.float(f64) > 0.5) p1_gene.link.trait else p2_gene.link.trait;

                        // average weights
                        avg_gene.link.cxn_weight = (p1_gene.link.cxn_weight + p2_gene.link.cxn_weight) / 2;
                        avg_gene.link.in_node = if (rand.float(f64) > 0.5) p1_gene.link.in_node else p2_gene.link.in_node;
                        avg_gene.link.out_node = if (rand.float(f64) > 0.5) p1_gene.link.out_node else p2_gene.link.out_node;
                        avg_gene.link.is_recurrent = if (rand.float(f64) > 0.5) p1_gene.link.is_recurrent else p2_gene.link.is_recurrent;
                        avg_gene.innovation_num = p1_innov;
                        avg_gene.mutation_num = (p1_gene.mutation_num + p2_gene.mutation_num) / 2;
                        if (!p1_gene.is_enabled or !p2_gene.is_enabled and rand.float(f64) < 0.75) avg_gene.is_enabled = false;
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
                    const in_node_trait_num: usize = if (in_node.trait) |t| @intCast(t.id.? - self.traits[0].id.?) else 0;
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
                    const out_node_trait_num: usize = if (out_node.trait) |t| @intCast(t.id.? - self.traits[0].id.?) else 0;
                    new_out_node = try NNode.initCopy(allocator, out_node, new_traits[out_node_trait_num]);
                    new_nodes = try nodeInsert(allocator, new_nodes, new_out_node);
                    try child_nodes_map.put(allocator, new_out_node.?.id, new_out_node.?);
                }

                // add the gene
                const gene_trait_num: usize = if (chosen_gene.?.link.trait) |t| @intCast(t.id.? - self.traits[0].id.?) else 0;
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
    fn mateModules(self: *Genome, allocator: std.mem.Allocator, child_nodes: *std.AutoHashMapUnmanaged(i64, *NNode), og: *const Genome, new_traits: []const *Trait) !?ModuleMate {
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
                errdefer new_node.deinit(allocator);
                try extra_nodes.append(allocator, new_node);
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
            errdefer new_cg.deinit(allocator);
            try modules.append(allocator, new_cg);
        }

        const nodes = try extra_nodes.toOwnedSlice(allocator);
        errdefer allocator.free(nodes);
        return .{
            .nodes = nodes,
            .modules = try modules.toOwnedSlice(allocator),
        };
    }

    /// Maps a parent's trait to the matching child trait (by trait id offset, as done for nodes in crossover).
    fn childTrait(self: *const Genome, t: ?*const Trait, new_traits: []const *Trait) ?*Trait {
        const tr = t orelse return null;
        if (self.traits.len == 0 or tr.id == null or self.traits[0].id == null) return null;
        const offset = tr.id.? - self.traits[0].id.?;
        if (offset < 0 or offset >= @as(i64, @intCast(new_traits.len))) return null;
        return new_traits[@intCast(offset)];
    }

    /// Copies a MIMO control gene, re-linking its control node to the matching nodes in `child_nodes`.
    fn copyModuleForChild(allocator: std.mem.Allocator, cg: *MIMOControlGene, child_nodes: *const std.AutoHashMapUnmanaged(i64, *NNode), child_trait: ?*Trait) !*MIMOControlGene {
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
            errdefer new_link.deinit(allocator);
            try node_copy.incoming.append(allocator, new_link);
        }
        for (control_node.outgoing.items) |l| {
            const out_node = child_nodes.get(l.out_node.?.id) orelse return GenomeError.OutgoingNodeNotFound;
            const new_link = try Link.initCopy(allocator, l, node_copy, out_node);
            errdefer new_link.deinit(allocator);
            try node_copy.outgoing.append(allocator, new_link);
        }
        return MIMOControlGene.initCopy(allocator, cg, node_copy);
    }

    /// Appends the MIMO control genes whose IO nodes intersect with `nodes` to `out` (no copies are made).
    fn findModulesIntersection(allocator: std.mem.Allocator, nodes: *std.AutoHashMapUnmanaged(i64, *NNode), genes: []const *MIMOControlGene, out: *std.ArrayList(*MIMOControlGene)) !void {
        for (genes) |cg| {
            if (cg.hasIntersection(nodes)) try out.append(allocator, cg);
        }
    }

    /// Returns new traits averaging each trait of this Genome with the same trait of `og`. The caller owns them.
    pub fn mateTraits(self: *const Genome, allocator: std.mem.Allocator, og: *const Genome) ![]*Trait {
        var new_traits = try allocator.alloc(*Trait, self.traits.len);
        errdefer allocator.free(new_traits);
        for (self.traits, 0..) |tr, i| {
            new_traits[i] = try Trait.initTraitAvg(allocator, tr, og.traits[i]);
        }
        return new_traits;
    }

    /// Writes this Genome as a JSON object (used by `std.json`).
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
};

/// The modules (and their extra IO nodes) inherited by a child Genome during crossover.
pub const ModuleMate = struct {
    /// The IO nodes of the inherited modules that the child doesn't have yet.
    nodes: []*NNode,
    /// The inherited modules, linked to the child's nodes.
    modules: []*MIMOControlGene,
};

// test helper funcs

/// Builds the Genome used in tests, with id `id`: 3 traits, 2 inputs, a bias node and an output, linked by 3 genes. The
/// caller owns it.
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

/// Builds the test Genome (see `buildTestGenome`) with a control gene (module) added. The caller owns it.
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
    // sensors use the Null activation, hidden nodes a registered activator, genes carry the trait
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
    try std.testing.expectEqual(gnome.nodes.len, net.nodeCount());
    try std.testing.expectEqual(gnome.genes.len, net.linkCount());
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
    try std.testing.expectEqual(2, new_genome.id);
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

    try std.testing.expectEqual(2, new_gnome.id);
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
    const gene = try Gene.init(allocator, 1, new_in_node, new_out_node, false, 1, 1);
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
    const gene2 = try Gene.init(allocator, 1, new_in_node2, new_out_node2, false, 1, 1);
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
    const gene3 = try Gene.init(allocator, 1, new_in_node3, new_out_node3, false, 1, 1);
    const gene4 = try Gene.init(allocator, 1, new_in_node3, new_out_node3, false, 1, 1);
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
    try std.testing.expectEqual(5, gnome.genes.len);
    for (gnome.genes, 0..) |gn, i| {
        try std.testing.expectEqual(@as(i64, @intCast(i + 1)), gn.innovation_num);
    }
}

test "Genome compatLinear" {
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
    try std.testing.expectEqual(0, comp);

    // test incompatible
    var tmp_list: std.ArrayList(*Gene) = .fromOwnedSlice(gnome2.genes); // hacky means to append to slice
    var new_in_node = try NNode.init(allocator, 1, .input);
    defer new_in_node.deinit(allocator);
    var new_out_node = try NNode.init(allocator, 1, .output);
    defer new_out_node.deinit(allocator);
    const new_gene = try Gene.init(allocator, 1, new_in_node, new_out_node, false, 10, 1);
    try tmp_list.append(allocator, new_gene);
    gnome2.genes = try tmp_list.toOwnedSlice(allocator);
    comp = gnome1.compatability(gnome2, &options);
    try std.testing.expectEqual(0.5, comp);

    tmp_list = .fromOwnedSlice(gnome2.genes);
    var new_in_node1 = try NNode.init(allocator, 1, .input);
    defer new_in_node1.deinit(allocator);
    var new_out_node1 = try NNode.init(allocator, 1, .output);
    defer new_out_node1.deinit(allocator);
    const new_gene2 = try Gene.init(allocator, 1, new_in_node1, new_out_node1, false, 5, 1);
    try tmp_list.append(allocator, new_gene2);
    gnome2.genes = try tmp_list.toOwnedSlice(allocator);
    comp = gnome1.compatability(gnome2, &options);
    try std.testing.expectEqual(1, comp);

    gnome2.genes[1].mutation_num = 6;
    comp = gnome1.compatability(gnome2, &options);
    try std.testing.expectEqual(2, comp);
}

test "Genome compatFast" {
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
    try std.testing.expectEqual(0, comp);

    // test incompatible
    var tmp_list: std.ArrayList(*Gene) = .fromOwnedSlice(gnome2.genes); // hacky means to append to slice
    var new_in_node = try NNode.init(allocator, 1, .input);
    defer new_in_node.deinit(allocator);
    var new_out_node = try NNode.init(allocator, 1, .output);
    defer new_out_node.deinit(allocator);
    const new_gene = try Gene.init(allocator, 1, new_in_node, new_out_node, false, 10, 1);
    try tmp_list.append(allocator, new_gene);
    gnome2.genes = try tmp_list.toOwnedSlice(allocator);
    comp = gnome1.compatability(gnome2, &options);
    try std.testing.expectEqual(0.5, comp);

    tmp_list = .fromOwnedSlice(gnome2.genes);
    var new_in_node1 = try NNode.init(allocator, 1, .input);
    defer new_in_node1.deinit(allocator);
    var new_out_node1 = try NNode.init(allocator, 1, .output);
    defer new_out_node1.deinit(allocator);
    const new_gene2 = try Gene.init(allocator, 1, new_in_node1, new_out_node1, false, 5, 1);
    try tmp_list.append(allocator, new_gene2);
    gnome2.genes = try tmp_list.toOwnedSlice(allocator);
    comp = gnome1.compatability(gnome2, &options);
    try std.testing.expectEqual(1, comp);

    gnome2.genes[1].mutation_num = 6;
    comp = gnome1.compatability(gnome2, &options);
    try std.testing.expectEqual(2, comp);
}

test "Genome compatabilityBelow" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    var gnome1 = try buildTestGenome(allocator, 1);
    defer gnome1.deinit(allocator);
    var gnome2 = try buildTestGenome(allocator, 2);
    defer gnome2.deinit(allocator);
    // make the genomes differ: different mutation numbers and one gene left out of the second
    gnome2.genes[0].mutation_num += 3;
    const removed = gnome2.genes[gnome2.genes.len - 1];
    defer removed.deinit(allocator);
    gnome2.genes = try allocator.realloc(gnome2.genes, gnome2.genes.len - 1);

    for ([_]GenomeCompatibilityMethod{ .linear, .fast }) |method| {
        for ([_]f64{ 1, -1 }) |sign| {
            const options = Options{
                .disjoint_coeff = 0.5 * sign,
                .excess_coeff = 0.75,
                .mut_diff_coeff = 0.5,
                .gen_compat_method = method,
            };
            const full = gnome1.compatability(gnome2, &options);
            try std.testing.expect(full != 0);
            // below the bound: the same value as `compatability`
            try std.testing.expectEqual(full, gnome1.compatabilityBelow(gnome2, &options, full + 0.001));
            // at or above the bound (early exit or not): null
            try std.testing.expectEqual(null, gnome1.compatabilityBelow(gnome2, &options, full));
            try std.testing.expectEqual(null, gnome1.compatabilityBelow(gnome2, &options, 0.1));
            try std.testing.expectEqual(null, gnome1.compatabilityBelow(gnome2, &options, std.math.nan(f64)));
        }
    }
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
    try std.testing.expectEqual(0, comp);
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
    try std.testing.expectEqual(4, pop.next_innov_number.load(.unordered));
    try std.testing.expectEqual(1, pop.innovations.items.len);
    try std.testing.expectEqual(4, gnome1.genes.len);
    var gene = gnome1.genes[3];
    try std.testing.expectEqual(4, gene.innovation_num);
    try std.testing.expect(gene.link.is_recurrent);

    // add more NEURONS
    options.recur_only_prob = 0;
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
    try std.testing.expectEqual(5, pop.next_innov_number.load(.unordered));
    try std.testing.expectEqual(2, pop.innovations.items.len);
    try std.testing.expectEqual(5, gnome1.genes.len);

    gene = gnome1.genes[4];
    try std.testing.expectEqual(5, gene.innovation_num);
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
    try std.testing.expectEqual(4, gnome1.genes.len);
    try std.testing.expectEqual(1, pop.innovations.items.len);
    // one gene was added, expecting innovation + 1 (3+1)
    try std.testing.expectEqual(4, pop.next_innov_number.load(.unordered));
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
    try std.testing.expectEqual(5, pop.next_innov_number.load(.unordered));
    try std.testing.expectEqual(1, pop.innovations.items.len);
    try std.testing.expectEqual(5, gnome1.genes.len);
    try std.testing.expectEqual(5, gnome1.nodes.len);

    const added_node = gnome1.nodes[4];
    try std.testing.expectEqual(6, added_node.id);
    try std.testing.expectEqual(NodeActivationType.sigmoid_steepened, added_node.activation_type);
}

test "Genome mutate link weights" {
    const allocator = std.testing.allocator;
    var gnome1 = try buildTestGenome(allocator, 1);
    defer gnome1.deinit(allocator);

    var prng = std.Random.DefaultPrng.init(42);
    const rand = prng.random();

    const res = try gnome1.mutateLinkWeights(rand, 0.5, 1, .gaussian);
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
    try std.testing.expectEqual(1, mut_count);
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
    var fitness1: f64 = 1;
    var fitness2: f64 = 2.3;

    var prng = std.Random.DefaultPrng.init(42);
    const rand = prng.random();

    var genome_child = try gnome1.mateMultipoint(allocator, rand, gnome2, genome_id, fitness1, fitness2);
    defer genome_child.deinit(allocator);

    try std.testing.expectEqual(3, genome_child.genes.len);
    try std.testing.expectEqual(4, genome_child.nodes.len);
    try std.testing.expectEqual(3, genome_child.traits.len);

    // check unequal sized gene pools
    const new_gene = try Gene.initConnectionGene(allocator, try Link.initWithTrait(allocator, gnome1.traits[2], 5.5, gnome1.nodes[2], gnome1.nodes[3], false), 4, 0, true);
    var tmp_genes: std.ArrayList(*Gene) = .fromOwnedSlice(gnome1.genes);
    try tmp_genes.append(allocator, new_gene);
    gnome1.genes = try tmp_genes.toOwnedSlice(allocator);
    fitness1 = 15;
    fitness2 = 2.3;

    var genome_child2 = try gnome1.mateMultipoint(allocator, rand, gnome2, genome_id, fitness1, fitness2);
    defer genome_child2.deinit(allocator);
    try std.testing.expectEqual(3, genome_child2.genes.len);
    try std.testing.expectEqual(4, genome_child2.nodes.len);
    try std.testing.expectEqual(3, genome_child2.traits.len);
}

test "Genome mate multipoint modular" {
    const allocator = std.testing.allocator;
    // check equal sized gene pools
    var gnome1 = try buildTestGenome(allocator, 1);
    defer gnome1.deinit(allocator);
    var gnome2 = try buildTestModularGenome(allocator, 2);
    defer gnome2.deinit(allocator);
    const genome_id: i64 = 3;
    const fitness1: f64 = 1;
    const fitness2: f64 = 2.3;

    var prng = std.Random.DefaultPrng.init(42);
    const rand = prng.random();

    var genome_child = try gnome1.mateMultipoint(allocator, rand, gnome2, genome_id, fitness1, fitness2);
    defer genome_child.deinit(allocator);
    try std.testing.expectEqual(6, genome_child.genes.len);
    try std.testing.expectEqual(7, genome_child.nodes.len);
    try std.testing.expectEqual(3, genome_child.traits.len);
    try std.testing.expectEqual(1, genome_child.control_genes.?.len);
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
    var fitness1: f64 = 1;
    var fitness2: f64 = 2.3;
    var genome_child = try gnome1.mateMultipointAvg(allocator, rand, gnome2, genome_id, fitness1, fitness2);
    defer genome_child.deinit(allocator);

    try std.testing.expectEqual(3, genome_child.genes.len);
    try std.testing.expectEqual(4, genome_child.nodes.len);
    try std.testing.expectEqual(3, genome_child.traits.len);

    // check unequal sized gene pools
    const gene = try Gene.initConnectionGene(allocator, try Link.initWithTrait(allocator, gnome1.traits[2], 5.5, gnome1.nodes[2], gnome1.nodes[3], false), 4, 0, false);
    var tmp_genes: std.ArrayList(*Gene) = .fromOwnedSlice(gnome1.genes);
    try tmp_genes.append(allocator, gene);
    gnome1.genes = try tmp_genes.toOwnedSlice(allocator);
    const gene2 = try Gene.initConnectionGene(allocator, try Link.initWithTrait(allocator, gnome1.traits[2], 5.5, gnome1.nodes[1], gnome1.nodes[3], true), 4, 0, false);
    tmp_genes = .fromOwnedSlice(gnome2.genes);
    try tmp_genes.append(allocator, gene2);
    gnome2.genes = try tmp_genes.toOwnedSlice(allocator);

    fitness1 = 15;
    fitness2 = 2.3;
    var genome_child2 = try gnome1.mateMultipointAvg(allocator, rand, gnome2, genome_id, fitness1, fitness2);
    defer genome_child2.deinit(allocator);

    try std.testing.expectEqual(4, genome_child2.genes.len);
    try std.testing.expectEqual(4, genome_child2.nodes.len);
    try std.testing.expectEqual(3, genome_child2.traits.len);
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
    const fitness1: f64 = 1;
    const fitness2: f64 = 2.3;
    var genome_child = try gnome1.mateMultipointAvg(allocator, rand, gnome2, genome_id, fitness1, fitness2);
    defer genome_child.deinit(allocator);

    try std.testing.expectEqual(6, genome_child.genes.len);
    try std.testing.expectEqual(7, genome_child.nodes.len);
    try std.testing.expectEqual(3, genome_child.traits.len);
    try std.testing.expectEqual(1, genome_child.control_genes.?.len);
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

    try std.testing.expectEqual(3, genome_child.genes.len);
    try std.testing.expectEqual(4, genome_child.nodes.len);
    try std.testing.expectEqual(3, genome_child.traits.len);

    // check unequal sized gene pools
    const gene = try Gene.initConnectionGene(allocator, try Link.initWithTrait(allocator, gnome1.traits[2], 5.5, gnome1.nodes[2], gnome1.nodes[3], false), 4, 0, false);
    var tmp_genes: std.ArrayList(*Gene) = .fromOwnedSlice(gnome1.genes);
    try tmp_genes.append(allocator, gene);
    gnome1.genes = try tmp_genes.toOwnedSlice(allocator);
    var genome_child2 = try gnome1.mateSinglepoint(allocator, rand, gnome2, genome_id);
    defer genome_child2.deinit(allocator);

    try std.testing.expectEqual(3, genome_child2.genes.len);
    try std.testing.expectEqual(4, genome_child2.nodes.len);
    try std.testing.expectEqual(3, genome_child2.traits.len);

    // set second Genome genes to first + one more
    tmp_genes = .empty;
    for (gnome1.genes) |gn| {
        try tmp_genes.append(allocator, try Gene.initCopy(allocator, gn, gn.link.trait, gene.link.in_node, gene.link.out_node));
    }
    try tmp_genes.append(allocator, try Gene.initConnectionGene(allocator, try Link.initWithTrait(allocator, gnome1.traits[2], 5.5, gnome1.nodes[2], gnome1.nodes[3], false), 4, 0, false));
    // append additional gene
    try tmp_genes.append(allocator, try Gene.initConnectionGene(allocator, try Link.initWithTrait(allocator, gnome2.traits[2], 5.5, gnome2.nodes[1], gnome2.nodes[3], true), 4, 0, false));
    // free gnome2 old genes
    for (gnome2.genes) |gn| gn.deinit(allocator);

    allocator.free(gnome2.genes);
    gnome2.genes = try tmp_genes.toOwnedSlice(allocator);
    var genome_child3 = try gnome1.mateSinglepoint(allocator, rand, gnome2, genome_id);
    defer genome_child3.deinit(allocator);

    try std.testing.expectEqual(4, genome_child3.genes.len);
    try std.testing.expectEqual(4, genome_child3.nodes.len);
    try std.testing.expectEqual(3, genome_child3.traits.len);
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

    try std.testing.expectEqual(6, genome_child.genes.len);
    try std.testing.expectEqual(7, genome_child.nodes.len);
    try std.testing.expectEqual(3, genome_child.traits.len);
    try std.testing.expectEqual(1, genome_child.control_genes.?.len);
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

    try std.testing.expectEqual(4, gnome.genes.len);
    try std.testing.expectEqual(first_innov - 1, gnome.genes[0].innovation_num);
    for (gnome.genes[1..], 0..) |gn, i| {
        try std.testing.expect(gn.innovation_num > gnome.genes[i].innovation_num);
    }
}

// Regression test for audit bug #16: the child's MIMO control gene must be linked to the
// child's own copies of the module IO nodes, not to the parent's.
test "Genome mate modules re-links control gene to child nodes (regression #16)" {
    const allocator = std.testing.allocator;
    var gnome1 = try buildTestGenome(allocator, 1);
    defer gnome1.deinit(allocator);
    var gnome2 = try buildTestModularGenome(allocator, 2);
    defer gnome2.deinit(allocator);

    var prng = std.Random.DefaultPrng.init(42);
    const rand = prng.random();

    var child = try gnome1.mateMultipoint(allocator, rand, gnome2, 3, 1, 2.3);
    defer child.deinit(allocator);

    try std.testing.expectEqual(1, child.control_genes.?.len);
    const cg = child.control_genes.?[0];
    try std.testing.expect(cg != gnome2.control_genes.?[0]);
    try std.testing.expectEqual(2, cg.control_node.incoming.items.len);
    try std.testing.expectEqual(1, cg.control_node.outgoing.items.len);
    try std.testing.expectEqual(3, cg.io_nodes.len);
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
// without control genes.
test "Genome mate modules without intersection gives plain genome (regression #16)" {
    const allocator = std.testing.allocator;
    var gnome1 = try buildTestGenome(allocator, 1);
    defer gnome1.deinit(allocator);
    var gnome2 = try buildTestModularGenome(allocator, 2);
    defer gnome2.deinit(allocator);

    var prng = std.Random.DefaultPrng.init(42);
    const rand = prng.random();

    // parent 1 (non-modular) is fitter, so parent 2's excess genes (and module IO nodes) are not inherited
    var child = try gnome1.mateMultipoint(allocator, rand, gnome2, 3, 2.3, 1);
    defer child.deinit(allocator);

    try std.testing.expectEqual(null, child.control_genes);
    try std.testing.expectEqual(4, child.nodes.len);
}

/// The plain text encoding of `buildTestGenome(1)`.
const test_genome_str =
    \\genomestart 1
    \\trait 1 0.1 0 0 0 0 0 0 0
    \\trait 2 0.3 0 0 0 0 0 0 0
    \\trait 3 0.2 0 0 0 0 0 0 0
    \\node 1 0 1 1 null
    \\node 2 0 1 1 null
    \\node 3 0 1 3 sigmoid_steepened
    \\node 4 0 0 2 sigmoid_steepened
    \\gene 1 1 4 1.5 false 1 0 true
    \\gene 3 2 4 2.5 false 2 0 true
    \\gene 2 3 4 3.5 false 3 0 true
    \\genomeend 1
    \\
;

test "Trait.neat.write" {
    const allocator = std.testing.allocator;
    const params = [_]f64{ 0.40227575878298616, 0.0, 0.0, 0.0, 0.0, 0.3245553261200018, 0.0, 0.12248956525856575 };
    var t = try Trait.init(allocator, params.len);
    defer t.deinit(allocator);
    t.id = 2;
    @memcpy(t.params, &params);

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try Trait.neat.write(t, &out.writer);
    try std.testing.expectEqualStrings("2 0.40227575878298616 0 0 0 0 0.3245553261200018 0 0.12248956525856575", out.written());

    var failing: std.Io.Writer = .failing;
    try std.testing.expectError(error.WriteFailed, Trait.neat.write(t, &failing));
}

test "NNode.neat.write" {
    const allocator = std.testing.allocator;
    var t = try Trait.init(allocator, 8);
    defer t.deinit(allocator);
    t.id = 10;
    var node = try NNode.init(allocator, 1, .input);
    defer node.deinit(allocator);
    node.trait = t;

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try NNode.neat.write(node, &out.writer);
    try std.testing.expectEqualStrings("1 10 1 1 sigmoid_steepened", out.written());

    var failing: std.Io.Writer = .failing;
    try std.testing.expectError(error.WriteFailed, NNode.neat.write(node, &failing));
}

test "Gene.neat.write" {
    const allocator = std.testing.allocator;
    const weight: f64 = 1.1983046913458986;
    var t = try Trait.init(allocator, 8);
    defer t.deinit(allocator);
    t.id = 1;
    var in_node = try NNode.init(allocator, 1, .input);
    defer in_node.deinit(allocator);
    var out_node = try NNode.init(allocator, 4, .hidden);
    defer out_node.deinit(allocator);
    var gene = try Gene.initWithTrait(allocator, t, weight, in_node, out_node, false, 1, weight);
    defer gene.deinit(allocator);
    gene.is_enabled = false;

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try Gene.neat.write(gene, &out.writer);
    try std.testing.expectEqualStrings("1 1 4 1.1983046913458986 false 1 1.1983046913458986 false", out.written());

    var failing: std.Io.Writer = .failing;
    try std.testing.expectError(error.WriteFailed, Gene.neat.write(gene, &failing));
}

test "Genome.neat.write" {
    const allocator = std.testing.allocator;
    var genome = try buildTestGenome(allocator, 1);
    defer genome.deinit(allocator);

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try Genome.neat.write(genome, &out.writer);
    try std.testing.expectEqualStrings(test_genome_str, out.written());

    var failing: std.Io.Writer = .failing;
    try std.testing.expectError(error.WriteFailed, Genome.neat.write(genome, &failing));
}

test "Genome.neat.writeFile then readFile" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}/genomes/test_genome", .{tmp.sub_path});
    defer allocator.free(path);

    var genome = try buildTestGenome(allocator, 1);
    defer genome.deinit(allocator);
    try Genome.neat.writeFile(genome, io, path);

    var read_back = try Genome.neat.readFile(allocator, io, path);
    defer read_back.deinit(allocator);
    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try Genome.neat.write(read_back, &out.writer);
    try std.testing.expectEqualStrings(test_genome_str, out.written());
}

test "Genome.neat.read" {
    const allocator = std.testing.allocator;
    // reading stops after `genomeend`, so the next Genome can be read from the same reader
    var reader: std.Io.Reader = .fixed(test_genome_str ++ test_genome_str);
    for (0..2) |_| {
        var genome = try Genome.neat.read(allocator, &reader);
        defer genome.deinit(allocator);
        var out: std.Io.Writer.Allocating = .init(allocator);
        defer out.deinit();
        try Genome.neat.write(genome, &out.writer);
        try std.testing.expectEqualStrings(test_genome_str, out.written());
    }
    try std.testing.expectEqual(null, try reader.takeDelimiter('\n'));
}

test "Genome.neat.read error" {
    const allocator = std.testing.allocator;
    var failing: std.Io.Reader = .failing;
    try std.testing.expectError(error.ReadFailed, Genome.neat.read(allocator, &failing));

    var unsplittable: std.Io.Reader = .fixed("genomestart 1\ntrait\n");
    try std.testing.expectError(error.MalformedGenomeFile, Genome.neat.read(allocator, &unsplittable));

    // the traits and nodes read before the malformed gene are freed
    var malformed: std.Io.Reader = .fixed("genomestart 1\ntrait 1 0.1 0 0 0 0 0 0 0\nnode 1 0 1 1\ngene 1 1\n");
    try std.testing.expect(std.meta.isError(Genome.neat.read(allocator, &malformed)));
}

/// Writes the test modular genome as JSON (with traits, nodes, genes and modules); the caller frees the result.
fn testModularGenomeJson(allocator: std.mem.Allocator) ![]u8 {
    var genome = try buildTestModularGenome(allocator, 1);
    defer genome.deinit(allocator);
    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try Genome.json.write(genome, &out.writer);
    return out.toOwnedSlice();
}

fn readGenomeJson(allocator: std.mem.Allocator, text: []const u8) !void {
    var reader: std.Io.Reader = .fixed(text);
    const genome = try Genome.json.read(allocator, &reader);
    genome.deinit(allocator);
}

test "Genome.json.read frees everything when an allocation fails" {
    const text = try testModularGenomeJson(std.testing.allocator);
    defer std.testing.allocator.free(text);
    try std.testing.checkAllAllocationFailures(std.testing.allocator, readGenomeJson, .{text});
}

test "Genome.json.read frees a partially parsed genome" {
    const allocator = std.testing.allocator;
    const text = try testModularGenomeJson(allocator);
    defer allocator.free(text);
    // every proper prefix ending before the closing brace fails to parse after some of its values were allocated
    const end = std.mem.lastIndexOfScalar(u8, text, '}').?;
    for (1..end) |len| {
        try std.testing.expectError(error.UnexpectedEndOfInput, readGenomeJson(allocator, text[0..len]));
    }
}
