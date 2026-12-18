const std = @import("std");
const neat_log = @import("../log.zig");

const Genome = @import("../genetics/genome.zig").Genome;
const Solver = @import("../network/solver.zig");
const FastNetworkLink = @import("../network/fast_network.zig").FastNetworkLink;
const Network = @import("../network/network.zig").Network;
const NetworkSolver = @import("../network/network.zig").NetworkSolver;
const getReadableFile = @import("../utils/utils.zig").getReadableFile;

// exports
/// Hash map context that hashes and compares PointF values by x, y and z.
pub const PointFContext = @import("quad_tree.zig").PointFContext;
/// A hash map keyed by PointF value.
pub const PointFMap = @import("quad_tree.zig").PointFMap;
/// Defines a point with f64 precision coordinates.
pub const PointF = @import("quad_tree.zig").PointF;
/// Defines the quad-point in the 6 dimensional hypercube.
pub const QuadPoint = @import("quad_tree.zig").QuadPoint;
/// Defines a quad-tree node to model the hypercube.
pub const QuadNode = @import("quad_tree.zig").QuadNode;
/// The evolvable substrate of ES-HyperNEAT, whose hidden nodes are found from the CPPN's information.
pub const EvolvableSubstrate = @import("evolvable_substrate.zig").EvolvableSubstrate;
/// The layout interface of an EvolvableSubstrate's neurons.
pub const EvolvableSubstrateLayout = @import("evolvable_substrate_layout.zig").EvolvableSubstrateLayout;
/// An EvolvableSubstrateLayout that maps the hidden neurons' positions to their indices.
pub const MappedEvolvableSubstrateLayout = @import("evolvable_substrate_layout.zig").MappedEvolvableSubstrateLayout;
/// The layout interface of a Substrate's neurons.
pub const SubstrateLayout = @import("substrate_layout.zig").SubstrateLayout;
/// A SubstrateLayout placing the neurons of each type on a grid.
pub const GridSubstrateLayout = @import("substrate_layout.zig").GridSubstrateLayout;
/// The HyperNEAT substrate: neurons at fixed positions, linked by the weights the CPPN gives.
pub const Substrate = @import("substrate.zig").Substrate;
/// The graph builder interface collecting the nodes and edges of the network solvers created from substrates.
pub const SubstrateGraphBuilder = @import("substrate_graph_builder.zig").SubstrateGraphBuilder;
/// The graph builder writing and reading GraphML.
pub const SubstrateGraphMLBuilder = @import("substrate_graph_builder.zig").SubstrateGraphMLBuilder;
/// A node of the substrate graph.
pub const SubstrateGraphNode = @import("substrate_graph_builder.zig").SubstrateGraphNode;
/// A weighted edge of the substrate graph.
pub const SubstrateGraphEdge = @import("substrate_graph_builder.zig").SubstrateGraphEdge;

/// Reads CPPN from specified Genome and returns its phenotype Network. The caller owns the returned Network and frees
/// it with `Network.deinit`.
pub fn networkFromGenomeFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !*Network {
    const genome = try Genome.json.readFile(allocator, io, path);
    defer genome.deinit(allocator);
    const net = try genome.genesis(allocator, genome.id);
    // take the phenotype from the genome, so it outlives the genome
    genome.phenotype = null;
    return net;
}

/// Reads CPPN from specified Genome and returns a Solver backed by its phenotype Network. The Solver owns the Network.
pub fn solverGenomeFromFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !Solver {
    const net = try networkFromGenomeFile(allocator, io, path);
    errdefer net.deinit(allocator);
    return Solver.init(try NetworkSolver.initOwned(allocator, net));
}

/// Reads CPPN from specified Genome and initializes a FastModularNetworkSolver.
pub fn fastSolverGenomeFromFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !Solver {
    const genome = try Genome.json.readFile(allocator, io, path);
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
        neat_log.debug("failed to flush CPPN network\n", .{});
        return error.FlushFailed;
    }
    // load inputs
    try cppn.loadSensors(coordinates);
    // do activations
    res = try cppn.recursiveSteps(allocator);
    if (!res) {
        neat_log.debug("failed to relax CPPN network recursively\n", .{});
        return error.RecursiveActivationFailed;
    }
    return cppn.readOutputs(allocator);
}

/// Calculates outputs of provided CPPN network Solver with given hypercube coordinates, like `queryCPPN`, but
/// activates it `steps` times (`Solver.forwardSteps`) instead of finding its depth on every query
/// (`Solver.recursiveSteps`). With `steps` set to the CPPN's activation depth, the outputs are the same.
pub fn queryCPPNSteps(allocator: std.mem.Allocator, coordinates: []f64, cppn: Solver, steps: i64) ![]f64 {
    // flush networks activation from previous run
    var res = try cppn.flush();
    if (!res) {
        neat_log.debug("failed to flush CPPN network\n", .{});
        return error.FlushFailed;
    }
    // load inputs
    try cppn.loadSensors(coordinates);
    // do activations
    if (steps == 0) return error.ErrZeroActivationStepsRequested;
    res = try cppn.forwardSteps(allocator, @intCast(steps));
    if (!res) {
        neat_log.debug("failed to relax CPPN network recursively\n", .{});
        return error.RecursiveActivationFailed;
    }
    return cppn.readOutputs(allocator);
}

/// Determines the variance of the CPPN weights of the node's four children. This variance is a heuristic indicator of
/// the heterogeneity (i.e. presence of information) of a region. Returns 0 when the node has fewer than four children.
/// It is the unbiased sample variance (divided by n - 1).
pub fn nodeVariance(node: *const QuadNode) f64 {
    // quick check
    if (node.nodes.items.len < 4) {
        return 0;
    }

    // node always has four child nodes if any
    const children = node.nodes.items[0..4];
    var mean_w: f64 = 0;
    for (children) |child| mean_w += child.weight();
    mean_w /= 4;

    var variance: f64 = 0;
    for (children) |child| {
        const d = child.weight() - mean_w;
        variance += d * d;
    }
    return variance / 3;
}

/// Returns the CPPN weights stored in the leaves of the quad-tree under `n` (just `n`'s own weight if it has no
/// children), used to estimate the variance of a region. The caller owns the result.
pub fn nodeCPPNValues(allocator: std.mem.Allocator, n: *const QuadNode) ![]f64 {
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
    var root = try QuadNode.init(allocator, 0, 0, 1, 1, 1);
    try root.nodes.append(allocator, try QuadNode.init(allocator, -1, 1, 0.5, 0.5, 2));
    try root.nodes.append(allocator, try QuadNode.init(allocator, -1, -1, 0.5, 0.5, 2));
    try root.nodes.append(allocator, try QuadNode.init(allocator, 1, 1, 0.5, 0.5, 2));
    try root.nodes.append(allocator, try QuadNode.init(allocator, 1, -1, 0.5, 0.5, 2));
    fillW(root.nodes.items, 1);
    try root.nodes.items[0].nodes.append(allocator, try QuadNode.init(allocator, -1, 1, 0.5, 0.5, 3));
    try root.nodes.items[0].nodes.append(allocator, try QuadNode.init(allocator, -1, -1, 0.5, 0.5, 3));
    try root.nodes.items[0].nodes.append(allocator, try QuadNode.init(allocator, 1, 1, 0.5, 0.5, 3));
    try root.nodes.items[0].nodes.append(allocator, try QuadNode.init(allocator, 1, -1, 0.5, 0.5, 3));
    fillW(root.nodes.items[0].nodes.items, 1);
    return root;
}

fn fillW(nodes: []const *QuadNode, factor: f64) void {
    for (nodes, 0..) |n, i| {
        n.cppn_out[0] = @as(f64, @floatFromInt(i)) * factor;
    }
}

/// Loads test signals into the solver, activates it and checks that its outputs are within `delta` of `out_expected` (a
/// test helper).
pub fn checkNetworkSolverOutputs(allocator: std.mem.Allocator, solver: Solver, out_expected: []const f64, delta: f64) !void {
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
    const variance = nodeVariance(root);
    try std.testing.expectApproxEqAbs(@as(f64, 1.6666666666666667), variance, 1e-16);

    // only the four direct children count, not the grandchildren
    try std.testing.expectEqual(@as(f64, 0), nodeVariance(root.nodes.items[1]));
    root.nodes.items[0].nodes.items[3].cppn_out[0] = 100;
    try std.testing.expectApproxEqAbs(@as(f64, 1.6666666666666667), nodeVariance(root), 1e-16);
}

test "QuadNode node CPPN values" {
    const allocator = std.testing.allocator;
    var root = try buildTree(allocator);
    defer root.deinit(allocator);

    // get CPPN values and test results
    const vals = try nodeCPPNValues(allocator, root);
    defer allocator.free(vals);

    try std.testing.expectEqual(@as(usize, 7), vals.len);
    try std.testing.expectEqualSlices(f64, &.{ 0, 1, 2, 3, 1, 2, 3 }, vals);
}

test "Solver from Genome file" {
    const allocator = std.testing.allocator;
    var solver = try solverGenomeFromFile(allocator, std.testing.io, "data/test_cppn_hyperneat_genome.json");
    defer solver.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 9), solver.nodeCount());
    try std.testing.expectEqual(@as(usize, 8), solver.linkCount());

    // test query (x1, y1, z1, x2, y2, z2)
    var coords = [_]f64{ 0, 0, 0, 0.5, 0.5, 0 };
    const outs = try queryCPPN(allocator, &coords, solver);
    defer allocator.free(outs);
    try std.testing.expectEqual(@as(usize, 1), outs.len);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5660350876480438), outs[0], 1e-16);
}

test "Network from Genome file" {
    const allocator = std.testing.allocator;
    var net = try networkFromGenomeFile(allocator, std.testing.io, "data/test_cppn_hyperneat_genome.json");
    defer net.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 9), net.nodeCount());
    try std.testing.expectEqual(@as(usize, 8), net.linkCount());

    // query the Network through a NetworkSolver that does not own it (x1, y1, z1, x2, y2, z2)
    var net_solver: NetworkSolver = .{ .network = net };
    var coords = [_]f64{ 0, 0, 0, 0.5, 0.5, 0 };
    const outs = try queryCPPN(allocator, &coords, Solver.init(&net_solver));
    defer allocator.free(outs);
    try std.testing.expectEqual(@as(usize, 1), outs.len);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5660350876480438), outs[0], 1e-16);
}

test "queryCPPNSteps matches queryCPPN" {
    const allocator = std.testing.allocator;
    var net = try networkFromGenomeFile(allocator, std.testing.io, "data/test_cppn_hyperneat_genome.json");
    defer net.deinit(allocator);
    var net_solver: NetworkSolver = .{ .network = net };
    const depth = try net.maxActivationDepthCapped(0);

    var coords = [_]f64{ 0, 0, 0, 0.5, 0.5, 0 };
    for ([_]f64{ -1, -0.25, 0.5, 1 }) |x| {
        coords[3] = x;
        const expected = try queryCPPN(allocator, &coords, Solver.init(&net_solver));
        defer allocator.free(expected);
        const actual = try queryCPPNSteps(allocator, &coords, Solver.init(&net_solver), depth);
        defer allocator.free(actual);
        try std.testing.expectEqualSlices(f64, expected, actual);
    }
    try std.testing.expectError(error.ErrZeroActivationStepsRequested, queryCPPNSteps(allocator, &coords, Solver.init(&net_solver), 0));
}

test "Fast solver from Genome file" {
    const allocator = std.testing.allocator;
    var solver = try fastSolverGenomeFromFile(allocator, std.testing.io, "data/test_cppn_hyperneat_genome.json");
    defer solver.deinit(allocator);
    // the link from the BIAS neuron is stored as the hidden neuron's bias, and still counted as a link
    try std.testing.expectEqual(@as(usize, 9), solver.nodeCount());
    try std.testing.expectEqual(@as(usize, 8), solver.linkCount());
}

test "Solver from Genome file with LEO" {
    const allocator = std.testing.allocator;
    var solver = try solverGenomeFromFile(allocator, std.testing.io, "data/test_cppn_hyperneat_leo_genome.json");
    defer solver.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 11), solver.nodeCount());
    try std.testing.expectEqual(@as(usize, 15), solver.linkCount());

    // test query (x1, y1, z1, x2, y2, z2)
    var coords = [_]f64{ 0, 0, 0, 0.5, 0.5, 0 };
    const outs = try queryCPPN(allocator, &coords, solver);
    defer allocator.free(outs);
    try std.testing.expectEqual(@as(usize, 2), outs.len);
    try std.testing.expectApproxEqAbs(@as(f64, 0.048772132833345416), outs[0], 1e-16);
    try std.testing.expectEqual(@as(f64, 1.0), outs[1]);
}

test {
    _ = @import("quad_tree.zig");
    _ = @import("evolvable_substrate_layout.zig");
    _ = @import("evolvable_substrate.zig");
    _ = @import("substrate_layout.zig");
    _ = @import("substrate.zig");
    _ = @import("substrate_graph_builder.zig");
}
