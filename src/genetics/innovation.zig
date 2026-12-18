const std = @import("std");

const InnovationType = @import("root.zig").InnovationType;

/// Innovation serves as a way to record innovations specifically, so that an innovation in one Genome can be
/// compared with other innovations in the same epoch, and if they are the same innovation, they can both be assigned the
/// same innovation number.
///
/// This can encode innovations that represent a new link forming, or a new node being added.  In each case, two
/// nodes fully specify the innovation and where it must have occurred (between them).
pub const Innovation = struct {
    /// The Id of NNode inputting into the Link where the innovation occurred.
    in_node_id: i64,
    /// The Id of NNode outputting from the Link where the innovation occurred.
    out_node_id: i64,
    /// The number assigned to the innovation.
    innovation_num: i64,
    /// If new node innovation, there are 2 innovations (Links) added for the new node.
    innnovation_num2: i64 = undefined,

    /// If Link is added, this is its weight.
    new_weight: f64 = undefined,
    /// If link is added, this is its connected Trait index.
    new_trait_num: usize = undefined,
    /// If new NNode created, this is its Id.
    new_node_id: i64 = undefined,

    /// If new NNode created, this is the innovation number of the Gene's Link it is being inserted into.
    old_innov_num: i64 = undefined,
    /// Flag indicating whether innovation is for recurrent Link.
    is_recurrent: bool = false,
    /// The type of innovation.
    innovation_type: InnovationType,

    /// Allocates a new Innovation for a node added on the link from `in_node_id` to `out_node_id`: the new node's id,
    /// the innovation numbers of its incoming and outgoing links, and the innovation number of the split link. The
    /// caller owns it.
    pub fn initForNode(allocator: std.mem.Allocator, in_node_id: i64, out_node_id: i64, innovation_num_1: i64, innovation_num_2: i64, new_node_id: i64, old_innovation_num: i64) !*Innovation {
        const self = try allocator.create(Innovation);
        self.* = .{
            .innovation_type = .new_node,
            .in_node_id = in_node_id,
            .out_node_id = out_node_id,
            .innovation_num = innovation_num_1,
            .innnovation_num2 = innovation_num_2,
            .new_node_id = new_node_id,
            .old_innov_num = old_innovation_num,
        };
        return self;
    }

    /// Allocates a new non-recurrent Innovation for a link from `in_node_id` to `out_node_id`, with its innovation
    /// number, weight and trait id. The caller owns it.
    pub fn initForLink(allocator: std.mem.Allocator, in_node_id: i64, out_node_id: i64, innovation_num: i64, weight: f64, trait_id: usize) !*Innovation {
        const self = try allocator.create(Innovation);
        self.* = .{
            .innovation_type = .new_link,
            .in_node_id = in_node_id,
            .out_node_id = out_node_id,
            .innovation_num = innovation_num,
            .new_weight = weight,
            .new_trait_num = trait_id,
        };
        return self;
    }

    /// Allocates a new Innovation for a link like `initForLink`, recurrent if `recur` is true. The caller owns it.
    pub fn initForRecurrentLink(allocator: std.mem.Allocator, in_node_id: i64, out_node_id: i64, innovation_num: i64, weight: f64, trait_id: usize, recur: bool) !*Innovation {
        const self = try allocator.create(Innovation);
        self.* = .{
            .innovation_type = .new_link,
            .in_node_id = in_node_id,
            .out_node_id = out_node_id,
            .innovation_num = innovation_num,
            .new_weight = weight,
            .new_trait_num = trait_id,
            .is_recurrent = recur,
        };
        return self;
    }

    /// Frees the Innovation.
    pub fn deinit(self: *const Innovation, allocator: std.mem.Allocator) void {
        allocator.destroy(self);
    }
};
