const std = @import("std");
const env = @import("environment.zig");

const VisualObject = env.VisualObject;

/// Returns the 16 visual objects of the retina problem: for each side, the five patterns with at most one pixel on are
/// valid on both sides, and the three patterns that are valid only on that side.
pub fn createRetinaDataset(allocator: std.mem.Allocator) ![]*VisualObject {
    var objs: std.ArrayList(*VisualObject) = .empty;
    errdefer {
        for (objs.items) |vo| vo.deinit(allocator);
        objs.deinit(allocator);
    }
    // set left side objects
    try objs.append(allocator, try VisualObject.init(allocator, .both, ". .\n. ."));
    try objs.append(allocator, try VisualObject.init(allocator, .both, ". .\n. o"));
    try objs.append(allocator, try VisualObject.init(allocator, .both, ". .\no ."));
    try objs.append(allocator, try VisualObject.init(allocator, .both, ". o\n. ."));
    try objs.append(allocator, try VisualObject.init(allocator, .both, "o .\n. ."));
    try objs.append(allocator, try VisualObject.init(allocator, .left, ". .\no o"));
    try objs.append(allocator, try VisualObject.init(allocator, .left, ". o\no o"));
    try objs.append(allocator, try VisualObject.init(allocator, .left, "o .\no o"));

    // set right side objects
    try objs.append(allocator, try VisualObject.init(allocator, .both, ". .\n. ."));
    try objs.append(allocator, try VisualObject.init(allocator, .both, ". .\n. o"));
    try objs.append(allocator, try VisualObject.init(allocator, .both, ". .\no ."));
    try objs.append(allocator, try VisualObject.init(allocator, .both, ". o\n. ."));
    try objs.append(allocator, try VisualObject.init(allocator, .both, "o .\n. ."));
    try objs.append(allocator, try VisualObject.init(allocator, .right, "o o\n. ."));
    try objs.append(allocator, try VisualObject.init(allocator, .right, "o o\no ."));
    try objs.append(allocator, try VisualObject.init(allocator, .right, "o o\n. o"));

    return objs.toOwnedSlice(allocator);
}

test "createRetinaDataset" {
    const allocator = std.testing.allocator;
    const dataset = try createRetinaDataset(allocator);
    defer {
        for (dataset) |vo| {
            vo.deinit(allocator);
        }
        allocator.free(dataset);
    }

    try std.testing.expectEqual(@as(usize, 16), dataset.len);
    for (dataset) |vo| {
        try std.testing.expectEqual(@as(usize, 4), vo.data.len);
    }

    // 5 objects valid on both sides plus 3 valid only on the left, then the same for the right
    var left_count: usize = 0;
    var right_count: usize = 0;
    var both_count: usize = 0;
    for (dataset) |vo| {
        switch (vo.side) {
            .left => left_count += 1,
            .right => right_count += 1,
            .both => both_count += 1,
        }
    }
    try std.testing.expectEqual(@as(usize, 3), left_count);
    try std.testing.expectEqual(@as(usize, 3), right_count);
    try std.testing.expectEqual(@as(usize, 10), both_count);
    for (dataset[0..8]) |vo| try std.testing.expect(vo.side != .right);
    for (dataset[8..]) |vo| try std.testing.expect(vo.side != .left);
}
