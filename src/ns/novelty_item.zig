const std = @import("std");
const NoveltyArchiveOptions = @import("./root.zig").NoveltyArchiveOptions;

/// A point in the behavior space of novelty search: the behavior data of an evaluated Organism, with its fitness and
/// novelty scores.
pub const NoveltyItem = struct {
    /// A novelty item as stored in JSON (`added` is not stored).
    pub const Serialized = struct {
        /// The generation when the item was added to the archive.
        generation: usize,
        /// The id of the associated Organism.
        individual_id: u64,
        /// The fitness score of the associated Organism.
        fitness: f64,
        /// The novelty score of the item.
        novelty: f64,
        /// The item's age, in generations.
        age: usize,
        /// The behavior data of the item (e.g. an agent's final position).
        data: []const f64,
    };

    /// Whether the item was added to the archive.
    added: bool = false,
    /// The generation in which the item was added to the archive.
    generation: usize = 0,
    /// The id of the associated Organism.
    individual_id: u64 = 0,
    /// The fitness score of the associated Organism.
    fitness: f64 = 0,
    /// The novelty score of the item.
    novelty: f64 = 0,
    /// The item's age, in generations.
    age: usize = 0,
    /// The behavior data of the item (e.g. an agent's final position), owned by the item.
    data: std.ArrayList(f64),

    /// Allocates a new NoveltyItem with no data and zero scores. The caller owns it.
    pub fn init(allocator: std.mem.Allocator) !*NoveltyItem {
        const self = try allocator.create(NoveltyItem);
        self.* = .{ .data = .empty };
        return self;
    }

    /// Frees the item's data and the item itself.
    pub fn deinit(self: *NoveltyItem, allocator: std.mem.Allocator) void {
        self.data.deinit(allocator);
        allocator.destroy(self);
    }

    /// Writes this NoveltyItem as a JSON object (the `std.json` hook); `added` is not written.
    pub fn jsonStringify(self: NoveltyItem, jws: anytype) !void {
        try jws.beginObject();
        try jws.objectField("generation");
        try jws.write(self.generation);
        try jws.objectField("individual_id");
        try jws.write(self.individual_id);
        try jws.objectField("fitness");
        try jws.write(self.fitness);
        try jws.objectField("novelty");
        try jws.write(self.novelty);
        try jws.objectField("age");
        try jws.write(self.age);
        try jws.objectField("data");
        try jws.write(self.data.items);
        try jws.endObject();
    }

    /// Writes the item's novelty, fitness, generation and Organism id, then its data on the next line.
    pub fn format(self: NoveltyItem, writer: *std.Io.Writer) std.Io.Writer.Error!void {
        try writer.print("Novelty: {d:.2} Fitness: {d:.6} Generation: {d} Individual: {d}\n", .{ self.novelty, self.fitness, self.generation, self.individual_id });
        try writer.print("\tPoint: ", .{});
        for (self.data.items) |d| {
            try writer.print(" {d:.3}", .{d});
        }
    }
};

/// The distance between two NoveltyItems in the behavior space.
pub const ItemsDistance = struct {
    /// The distance between the two items.
    distance: f64,
    /// The NoveltyItem from which distance was calculated.
    from: *NoveltyItem,
    /// The NoveltyItem to which distance was calculated.
    to: *NoveltyItem,

    /// Allocates a new ItemsDistance between `from` and `to`, which stay owned by the caller. The caller owns the
    /// result.
    pub fn init(allocator: std.mem.Allocator, from: *NoveltyItem, to: *NoveltyItem, distance: f64) !*ItemsDistance {
        const self = try allocator.create(ItemsDistance);
        self.* = .{
            .from = from,
            .to = to,
            .distance = distance,
        };
        return self;
    }

    /// Frees the ItemsDistance, but not its items.
    pub fn deinit(self: *const ItemsDistance, allocator: std.mem.Allocator) void {
        allocator.destroy(self);
    }
};

/// Returns true if `a` is closer than `b`; used to sort ItemsDistances by ascending distance.
pub fn itemsDistanceComparison(_: void, a: *const ItemsDistance, b: *const ItemsDistance) bool {
    return a.distance < b.distance;
}

/// Used to sort []*NoveltyItem by fitness; if fitness between two items is equal, falls back to sort by novelty score.
pub fn noveltyItemComparison(_: void, a: *const NoveltyItem, b: *const NoveltyItem) bool {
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
