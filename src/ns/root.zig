const std = @import("std");
const novelty_item = @import("novelty_item.zig");

/// The archive of novel items, scoring the novelty of individuals against it.
pub const NoveltyArchive = @import("novelty_archive.zig").NoveltyArchive;
/// The data of a novel item: its individual's fitness, novelty and behavior.
pub const NoveltyItem = novelty_item.NoveltyItem;
/// The distance between two novelty items.
pub const ItemsDistance = novelty_item.ItemsDistance;

/// The default number of nearest neighbors used to compute a novelty score.
pub const knn_novelty_score: usize = 15;

/// The default maximal number of items in the fittest items list.
pub const fittest_allowed_size: usize = 5;

/// The default minimal number of novelty items the archive starts from.
pub const archive_seed_amount: usize = 1;

/// NoveltyMetric is the type describing the function used to calculate
/// novelty score between two novelty items.
pub const NoveltyMetric = fn (*NoveltyItem, *NoveltyItem) f64;

/// NoveltyArchiveOptions defines options to be used by NoveltyArchive.
pub const NoveltyArchiveOptions = struct {
    /// How many nearest neighbors to consider for calculating novelty score, i.e., for how many
    /// neighbors to look at for N-nearest neighbor distance novelty.
    knn_novelty_score: usize = knn_novelty_score,
    /// The maximal allowed size for fittest items list.
    fittest_allowed_size: usize = fittest_allowed_size,
    /// The minimal number of novelty items the archive starts from.
    archive_seed_amount: usize = archive_seed_amount,

    /// Allocates new NoveltyArchiveOptions with the default values. The caller owns them.
    pub fn init(allocator: std.mem.Allocator) !*NoveltyArchiveOptions {
        const self = try allocator.create(NoveltyArchiveOptions);
        self.* = .{};
        return self;
    }

    /// Frees the NoveltyArchiveOptions.
    pub fn deinit(self: *const NoveltyArchiveOptions, allocator: std.mem.Allocator) void {
        allocator.destroy(self);
    }
};

test {
    _ = @import("novelty_archive.zig");
    _ = @import("novelty_item.zig");
}
