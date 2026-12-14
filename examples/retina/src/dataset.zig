const std = @import("std");
const env = @import("environment.zig");

const VisualObject = env.VisualObject;

pub fn createRetinaDataset(allocator: std.mem.Allocator) ![]*VisualObject {
    var objs: std.ArrayList(*VisualObject) = .empty;
    // set left side objects
    try objs.append(allocator, try VisualObject.init(allocator, .both, ". .\n. ."));
    try objs.append(allocator, try VisualObject.init(allocator, .both, ". .\n. o"));
    try objs.append(allocator, try VisualObject.init(allocator, .left, ". o\n. o"));
    try objs.append(allocator, try VisualObject.init(allocator, .both, ". o\n. ."));
    try objs.append(allocator, try VisualObject.init(allocator, .left, ". o\no o"));
    try objs.append(allocator, try VisualObject.init(allocator, .both, ". .\no ."));
    try objs.append(allocator, try VisualObject.init(allocator, .left, "o o\n. o"));
    try objs.append(allocator, try VisualObject.init(allocator, .both, "o .\n. ."));

    // set right side objects
    try objs.append(allocator, try VisualObject.init(allocator, .both, ". .\n. ."));
    try objs.append(allocator, try VisualObject.init(allocator, .both, "o .\n. ."));
    try objs.append(allocator, try VisualObject.init(allocator, .right, "o .\no ."));
    try objs.append(allocator, try VisualObject.init(allocator, .both, ". .\no ."));
    try objs.append(allocator, try VisualObject.init(allocator, .right, "o o\no ."));
    try objs.append(allocator, try VisualObject.init(allocator, .both, ". o\n. ."));
    try objs.append(allocator, try VisualObject.init(allocator, .right, "o .\no o"));
    try objs.append(allocator, try VisualObject.init(allocator, .both, ". .\n. o"));

    return objs.toOwnedSlice(allocator);
}

test "Create Retina DataSet" {
    const allocator = std.testing.allocator;
    const dataset = try createRetinaDataset(allocator);
    defer std.mem.free(allocator, dataset);

    try std.testing.expect(dataset.len == 16);
    for (dataset) |vo| {
        defer vo.deinit();
        try std.testing.expect(vo.data.len == 4);
    }
}
