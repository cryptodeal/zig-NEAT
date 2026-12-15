const std = @import("std");
const NoveltyArchiveOptions = @import("./root.zig").NoveltyArchiveOptions;

/// NoveltyItem is the data holder for novel item's genome and phenotype
pub const NoveltyItem = struct {
    /// Flag indicating whether item was added to archive.
    added: bool = false,
    /// Generation when item was added to the archive.
    generation: usize = undefined,
    /// The id of the associated Organism.
    individual_id: u64 = undefined,
    /// Fitness score of the associated Organism.
    fitness: f64 = undefined,
    /// The novelty score of the item.
    novelty: f64 = undefined,
    /// The item's age.
    age: usize = undefined,
    /// The data associated with the item.
    data: std.ArrayList(f64),

    /// Initializes a new NoveltyItem.
    pub fn init(allocator: std.mem.Allocator) !*NoveltyItem {
        const self = try allocator.create(NoveltyItem);
        self.* = .{
            .data = .empty,
        };
        return self;
    }

    /// Frees all associated memory.
    pub fn deinit(self: *NoveltyItem, allocator: std.mem.Allocator) void {
        self.data.deinit(allocator);
        allocator.destroy(self);
    }

    /// Formats NoveltyItem for printing to writer.
    pub fn format(self: NoveltyItem, writer: *std.Io.Writer) std.Io.Writer.Error!void {
        try writer.print("Novelty: {d:.2} Fitness: {d:.6} Generation: {d} Individual: {d}\n", .{ self.novelty, self.fitness, self.generation, self.individual_id });
        try writer.print("\tPoint: ", .{});
        for (self.data.items) |d| {
            try writer.print(" {d:.3}", .{d});
        }
    }
};

/// ItemsDistance holds distance between two items
pub const ItemsDistance = struct {
    /// Distance between two NoveltyItems.
    distance: f64,
    /// The NoveltyItem from which distance was calculated.
    from: *NoveltyItem,
    /// The NoveltyItem to which distance was calculated.
    to: *NoveltyItem,

    /// Initializes a new ItemsDistance.
    pub fn init(allocator: std.mem.Allocator, from: *NoveltyItem, to: *NoveltyItem, distance: f64) !*ItemsDistance {
        const self = try allocator.create(ItemsDistance);
        self.* = .{
            .from = from,
            .to = to,
            .distance = distance,
        };
        return self;
    }

    /// Frees all associated memory.
    pub fn deinit(self: *ItemsDistance, allocator: std.mem.Allocator) void {
        allocator.destroy(self);
    }
};

/// Used to sort []ItemsDistance by distance.
pub fn itemsDistanceComparison(_: void, a: *ItemsDistance, b: *ItemsDistance) bool {
    return a.distance < b.distance;
}

/// Used to sort []*NoveltyItem by fitness; if fitness between two items is equal, falls back to sort by novelty score.
pub fn noveltyItemComparison(_: void, a: *NoveltyItem, b: *NoveltyItem) bool {
    if (a.fitness < b.fitness) {
        return true;
    } else if (a.fitness == b.fitness and a.novelty < b.novelty) {
        return true; // less novel is less
    }
    return false;
}

test "NoveltyItem format" {
    const allocator = std.testing.allocator;
    var res: std.ArrayList(u8) = .empty;
    defer res.deinit(allocator);

    var item = try NoveltyItem.init(allocator);
    defer item.deinit(allocator);
    try item.data.append(allocator, 100.1);
    try item.data.append(allocator, 123.9);
    item.generation = 1;
    item.individual_id = 10;
    item.fitness = 0.5;
    item.novelty = 25.35;
    item.age = 2;

    try res.print(allocator, "{f}", .{item});
    try std.testing.expectEqualSlices(u8, "Novelty: 25.35 Fitness: 0.500000 Generation: 1 Individual: 10\n\tPoint:  100.100 123.900", res.items);
}
