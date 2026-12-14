const std = @import("std");

const GraphNode = @import("../graph/root.zig").GraphNode;
const Network = @import("network.zig").Network;

pub fn printAllActivationDepthPaths(n: *Network, writer: anytype) !void {
    _ = writer;
    _ = n;
    // TODO: implement
}

/// prints the given paths into specified writer
pub fn printPath(writer: *std.Io.Writer, paths: ?std.ArrayList(std.ArrayList(*GraphNode(i64, {})))) !void {
    if (paths == null) {
        return error.PathsAreEmpty;
    }
    for (paths.items) |p| {
        const l = p.items.len;
        for (p.items, 0..) |n, i| {
            if (i < l - 1) {
                try writer.print("{d} -> ", .{n.id});
            } else {
                try writer.print("{d}", .{n.id});
            }
        }
    }
}
