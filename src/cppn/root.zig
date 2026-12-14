const std = @import("std");

const Genome = @import("../genetics/genome.zig").Genome;
const Solver = @import("../network/solver.zig");
const FastNetworkLink = @import("../network/fast_network.zig").FastNetworkLink;
const getReadableFile = @import("../utils/utils.zig").getReadableFile;

// exports
/// Defines a hashable value for a given PointF instance
pub const PointFHash = @import("quad_tree.zig").PointFHash;
/// Defines a point with f64 precision coordinates.
pub const PointF = @import("quad_tree.zig").PointF;
/// Defines the quad-point in the 4 dimensional hypercube.
pub const QuadPoint = @import("quad_tree.zig").QuadPoint;
/// Defines a quad-tree node to model 4 dimensional hypercube.
pub const QuadNode = @import("quad_tree.zig").QuadNode;
pub const EvolvableSubstrate = @import("evolvable_substrate.zig").EvolvableSubstrate;
pub const EvolvableSubstrateLayout = @import("evolvable_substrate_layout.zig").EvolvableSubstrateLayout;
pub const MappedEvolvableSubstrateLayout = @import("evolvable_substrate_layout.zig").MappedEvolvableSubstrateLayout;
pub const SubstrateLayout = @import("substrate_layout.zig").SubstrateLayout;
pub const GridSubstrateLayout = @import("substrate_layout.zig").GridSubstrateLayout;
pub const Substrate = @import("substrate.zig").Substrate;

/// Reads CPPN from specified Genome and initializes Solver.
pub fn fastSolverGenomeFromFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !Solver {
    const genome = try Genome.fromJson(allocator, io, path);
    defer genome.deinit(allocator);
    _ = try genome.genesis(allocator, genome.id);
    return genome.phenotype.?.fastNetworkSolver(allocator);
}

/// Creates normalized by threshold value link between source and target nodes, given calculated CPPN output for their coordinates.
pub fn createThresholdNormalizedLink(allocator: std.mem.Allocator, cppn_output: f64, src_idx: usize, dst_idx: usize, link_threshold: f64, weight_range: f64) !*FastNetworkLink {
    var weight = (@abs(cppn_output) - link_threshold) / (1 - link_threshold); // normalize [0, 1]
    weight *= weight_range; // scale to fit given weight range
    if (std.math.signbit(cppn_output)) {
        weight *= -1;
    }
    return FastNetworkLink.init(allocator, src_idx, dst_idx, weight);
}

/// Creates link between source and target nodes, given calculated CPPN output for their coordinates.
pub fn createLink(allocator: std.mem.Allocator, cppn_output: f64, src_idx: usize, dst_idx: usize, weight_range: f64) !*FastNetworkLink {
    var weight = cppn_output;
    weight *= weight_range; // scale to fit given weight range
    return FastNetworkLink.init(allocator, src_idx, dst_idx, weight);
}

/// Calculates outputs of provided CPPN network Solver with given hypercube coordinates.
pub fn queryCPPN(allocator: std.mem.Allocator, coordinates: []f64, cppn: Solver) ![]f64 {
    // flush networks activation from previous run
    var res = try cppn.flush();
    if (!res) {
        std.log.debug("failed to flush CPPN network\n", .{});
        return error.FlushFailed;
    }
    // load inputs
    try cppn.loadSensors(coordinates);
    // do activations
    res = try cppn.recursiveSteps(allocator);
    if (!res) {
        std.log.debug("failed to relax CPPN network recursively\n", .{});
        return error.RecursiveActivationFailed;
    }
    return cppn.readOutputs(allocator);
}

/// Determines variance among CPPN values for certain hypercube region around specified node.
/// This variance is a heuristic indicator of the heterogeneity (i.e. presence of information) of a region.
pub fn nodeVariance(allocator: std.mem.Allocator, node: *QuadNode) !f64 {
    // quick check
    if (node.nodes.items.len == 0) {
        return 0;
    }

    const cppn_vals = try nodeCPPNValues(allocator, node);
    defer allocator.free(cppn_vals);

    // calculate median and variance
    var mean_w: f64 = 0;
    var variance: f64 = 0;
    for (cppn_vals) |w| {
        mean_w += w;
    }
    mean_w /= @as(f64, @floatFromInt(cppn_vals.len));

    for (cppn_vals) |w| {
        variance += std.math.pow(f64, w - mean_w, 2);
    }
    variance /= @as(f64, @floatFromInt(cppn_vals.len));

    return variance;
}

/// Collects the CPPN values stored in a given quadtree node. Used to
/// estimate the variance in a certain region of space around node
pub fn nodeCPPNValues(allocator: std.mem.Allocator, n: *QuadNode) ![]f64 {
    if (n.nodes.items.len > 0) {
        var accumulator: std.ArrayList(f64) = .empty;
        for (n.nodes.items) |p| {
            // go into child nodes
            const p_vals = try nodeCPPNValues(allocator, p);
            defer allocator.free(p_vals);
            try accumulator.appendSlice(allocator, p_vals);
        }
        return accumulator.toOwnedSlice(allocator);
    } else {
        var res = try allocator.alloc(f64, 1);
        res[0] = n.weight();
        return res;
    }
}

// test utils/tests

fn buildTree(allocator: std.mem.Allocator) !*QuadNode {
    var root = try QuadNode.init(allocator, 0, 0, 1, 1);
    try root.nodes.append(allocator, try QuadNode.init(allocator, -1, 1, 0.5, 2));
    try root.nodes.append(allocator, try QuadNode.init(allocator, -1, -1, 0.5, 2));
    try root.nodes.append(allocator, try QuadNode.init(allocator, 1, 1, 0.5, 2));
    try root.nodes.append(allocator, try QuadNode.init(allocator, 1, -1, 0.5, 2));
    fillW(root.nodes.items, 2);
    try root.nodes.items[0].nodes.append(allocator, try QuadNode.init(allocator, -1, 1, 0.5, 3));
    try root.nodes.items[0].nodes.append(allocator, try QuadNode.init(allocator, -1, -1, 0.5, 3));
    try root.nodes.items[0].nodes.append(allocator, try QuadNode.init(allocator, 1, 1, 0.5, 3));
    try root.nodes.items[0].nodes.append(allocator, try QuadNode.init(allocator, 1, -1, 0.5, 3));
    fillW(root.nodes.items[0].nodes.items, 1);
    return root;
}

fn fillW(nodes: []*QuadNode, factor: f64) void {
    for (nodes, 0..) |n, i| {
        n.cppn_out[0] = @as(f64, @floatFromInt(i)) * factor;
    }
}

pub fn checkNetworkSolverOutputs(allocator: std.mem.Allocator, solver: Solver, out_expected: []f64, delta: f64) !void {
    var signals = [_]f64{ 0.9, 5.2, 1.2, 0.6 };
    try solver.loadSensors(&signals);
    try std.testing.expect(try solver.recursiveSteps(allocator));
    const outs = try solver.readOutputs(allocator);
    defer allocator.free(outs);
    for (outs, 0..) |v, i| {
        try std.testing.expectApproxEqAbs(out_expected[i], v, delta);
    }
}

test "QuadNode node variance" {
    const allocator = std.testing.allocator;
    var root = try buildTree(allocator);
    defer root.deinit(allocator);

    // get variance and check results
    const variance = try nodeVariance(allocator, root);
    try std.testing.expectApproxEqAbs(@as(f64, 3.3877551020408165), variance, 1e-16);
}

test "QuadNode node CPPN values" {
    const allocator = std.testing.allocator;
    var root = try buildTree(allocator);
    defer root.deinit(allocator);

    // get CPPN values and test results
    const vals = try nodeCPPNValues(allocator, root);
    defer allocator.free(vals);

    try std.testing.expectEqual(@as(usize, 7), vals.len);

    const expected = [_]f64{ 0, 1, 2, 3, 2, 4, 6 };
    try std.testing.expectEqualSlices(f64, &expected, vals);
}

test "Solver from Genome file" {
    const allocator = std.testing.allocator;
    var solver = try fastSolverGenomeFromFile(allocator, std.testing.io, "data/test_cppn_hyperneat_genome.json");
    defer solver.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 7), solver.nodeCount());
    try std.testing.expectEqual(@as(usize, 7), solver.linkCount());

    // test query
    var coords = [_]f64{ 0, 0, 0.5, 0.5 };
    const outs = try queryCPPN(allocator, &coords, solver);
    defer allocator.free(outs);
    try std.testing.expectEqual(@as(usize, 1), outs.len);
    try std.testing.expectApproxEqAbs(@as(f64, 0.4864161653290716), outs[0], 1e-16);
}

test "Solver from Genome file with LEO" {
    const allocator = std.testing.allocator;
    var solver = try fastSolverGenomeFromFile(allocator, std.testing.io, "data/test_cppn_hyperneat_leo_genome.json");
    defer solver.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 9), solver.nodeCount());
    try std.testing.expectEqual(@as(usize, 11), solver.linkCount());

    // test query
    var coords = [_]f64{ 0, 0, 0.5, 0.5 };
    const outs = try queryCPPN(allocator, &coords, solver);
    defer allocator.free(outs);
    try std.testing.expectEqual(@as(usize, 2), outs.len);
    try std.testing.expectApproxEqAbs(@as(f64, 0.4117980729033359), outs[0], 1e-16);
    try std.testing.expectEqual(@as(f64, 1.0), outs[1]);
}

test {
    _ = @import("evolvable_substrate_layout.zig");
    _ = @import("evolvable_substrate.zig");
    _ = @import("substrate_layout.zig");
    _ = @import("substrate.zig");
}
