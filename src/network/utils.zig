const std = @import("std");

const GraphNode = @import("../graph/root.zig").GraphNode;
const Network = @import("network.zig").Network;
const NNode = @import("nnode.zig").NNode;

/// The graph node type used by `Network.graph`.
pub const NetworkGraphNode = GraphNode(i64, void);

/// Prints all paths used to find the maximal activation depth of the Network.
/// For modular Networks the paths are found with Johnson's all-pairs algorithm (as in
/// `Network.maxActivationDepthModular`), which needs `allocator` and `rand`; for plain
/// Networks every path from each output back to a sensor is printed.
pub fn printAllActivationDepthPaths(allocator: std.mem.Allocator, rand: std.Random, n: *Network, writer: *std.Io.Writer) !void {
    if (n.control_nodes.len > 0) {
        _ = try n.maxActivationDepthModularWithWriter(allocator, rand, writer);
        return;
    }

    const path = try allocator.alloc(i64, n.nodeCount());
    defer allocator.free(path);
    for (n.outputs) |node| {
        var path_index: usize = 0;
        try printDepthPaths(node, path, &path_index, writer);
    }
}

/// Port of goNEAT's `NNode.printDepthPaths`: walks back from `node` to the sensors and prints each
/// path found, from sensor to output.
fn printDepthPaths(node: *NNode, path: []i64, path_index: *usize, writer: *std.Io.Writer) !void {
    // mark the current node and store it in path
    node.visited = true;
    // reset `visited` even when a write fails, so the Network stays usable
    defer node.visited = false;
    path[path_index.*] = node.id;
    path_index.* += 1;
    defer path_index.* -= 1;

    if (node.isSensor()) {
        // destination reached
        var i: usize = path_index.*;
        while (i > 0) {
            i -= 1;
            if (i > 0) {
                try writer.print("{d} -> ", .{path[i]});
            } else {
                try writer.print("{d}", .{path[i]});
            }
        }
        try writer.writeAll("\n");
    } else {
        // visit parent nodes
        for (node.incoming.items) |l| {
            if (l.in_node.?.visited) {
                // was already visited (loop detected) - skipping
                continue;
            }
            try printDepthPaths(l.in_node.?, path, path_index, writer);
        }
    }
}

/// Prints the given paths into the specified writer, one path per line.
pub fn printPath(writer: *std.Io.Writer, paths: ?std.ArrayList(std.ArrayList(*NetworkGraphNode))) !void {
    if (paths == null) {
        return error.PathsAreEmpty;
    }
    for (paths.?.items) |p| {
        const l = p.items.len;
        for (p.items, 0..) |n, i| {
            if (i < l - 1) {
                try writer.print("{d} -> ", .{n.id});
            } else {
                try writer.print("{d}\n", .{n.id});
            }
        }
    }
}

const network = @import("network.zig");

fn logNetworkActivationPath(allocator: std.mem.Allocator, net: *Network) ![]u8 {
    var prng = std.Random.DefaultPrng.init(std.testing.random_seed);
    var aw: std.Io.Writer.Allocating = .init(allocator);
    defer aw.deinit();
    try aw.writer.writeAll("\n");
    try printAllActivationDepthPaths(allocator, prng.random(), net, &aw.writer);
    return aw.toOwnedSlice();
}

test "printAllActivationDepthPaths simple" {
    const allocator = std.testing.allocator;
    var net = try network.buildNetwork(allocator);
    defer net.deinit(allocator);

    const actual = try logNetworkActivationPath(allocator, net);
    defer allocator.free(actual);
    const expected = "\n1 -> 4 -> 7\n2 -> 4 -> 7\n2 -> 5 -> 6 -> 7\n3 -> 5 -> 6 -> 7\n2 -> 5 -> 6 -> 8\n3 -> 5 -> 6 -> 8\n";
    try std.testing.expectEqualStrings(expected, actual);
}

test "printAllActivationDepthPaths modular" {
    const allocator = std.testing.allocator;
    var net = try network.buildModularNetwork(allocator);
    defer net.deinit(allocator);

    const actual = try logNetworkActivationPath(allocator, net);
    defer allocator.free(actual);
    const expected = "\n1 -> 4 -> 6 -> 7 -> 8\n1 -> 4 -> 6 -> 7 -> 9\n---------------\n2 -> 5 -> 6 -> 7 -> 8\n2 -> 5 -> 6 -> 7 -> 9\n---------------\n3 -> 5 -> 6 -> 7 -> 8\n3 -> 5 -> 6 -> 7 -> 9\n---------------\n";
    try std.testing.expectEqualStrings(expected, actual);
}

test "printAllActivationDepthPaths modular write error" {
    const allocator = std.testing.allocator;
    var net = try network.buildModularNetwork(allocator);
    defer net.deinit(allocator);
    var prng = std.Random.DefaultPrng.init(std.testing.random_seed);
    var w: std.Io.Writer = .failing;
    try std.testing.expectError(error.WriteFailed, printAllActivationDepthPaths(allocator, prng.random(), net, &w));
}

test "printAllActivationDepthPaths plain write error" {
    const allocator = std.testing.allocator;
    var net = try network.buildNetwork(allocator);
    defer net.deinit(allocator);
    var prng = std.Random.DefaultPrng.init(std.testing.random_seed);
    var w: std.Io.Writer = .failing;
    try std.testing.expectError(error.WriteFailed, printAllActivationDepthPaths(allocator, prng.random(), net, &w));
    // the failed walk must not leave nodes marked as visited
    for (net.all_nodes) |node| try std.testing.expect(!node.visited);
}

fn inputToOutputPaths(allocator: std.mem.Allocator, net: *Network) !*@TypeOf(net.graph).AllShortestPaths {
    var prng = std.Random.DefaultPrng.init(std.testing.random_seed);
    return net.graph.johnsonAllPaths(allocator, prng.random());
}

test "printPath" {
    const allocator = std.testing.allocator;
    var net = try network.buildNetwork(allocator);
    defer net.deinit(allocator);

    var all_paths = try inputToOutputPaths(allocator, net);
    defer all_paths.deinit(allocator);
    var paths = try all_paths.allBetween(allocator, net.inputs[2].id, net.outputs[1].id);
    defer paths.deinit(allocator);
    try std.testing.expect(paths.paths != null);

    var aw: std.Io.Writer.Allocating = .init(allocator);
    defer aw.deinit();
    try printPath(&aw.writer, paths.paths);
    try std.testing.expectEqualStrings("3 -> 5 -> 6 -> 8", std.mem.trim(u8, aw.written(), " \n"));
}

test "printPath write error" {
    const allocator = std.testing.allocator;
    var net = try network.buildNetwork(allocator);
    defer net.deinit(allocator);

    var all_paths = try inputToOutputPaths(allocator, net);
    defer all_paths.deinit(allocator);
    var paths = try all_paths.allBetween(allocator, net.inputs[2].id, net.outputs[1].id);
    defer paths.deinit(allocator);
    try std.testing.expect(paths.paths != null);

    var w: std.Io.Writer = .failing;
    try std.testing.expectError(error.WriteFailed, printPath(&w, paths.paths));
}
