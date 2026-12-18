const std = @import("std");
const zig_neat = @import("zigNEAT");
const neat_log = zig_neat.log;

const Genome = zig_neat.genetics.Genome;
const Network = zig_neat.network.Network;
const printAllActivationDepthPaths = zig_neat.network.printAllActivationDepthPaths;

const genome_complex_path = "data/genome_complex";
const genome_simple_path = "data/genome_simple";

/// Reads a genome from the given file and builds its network.
/// The returned genome owns the network (`genome.phenotype`).
fn buildNetworkFromGenome(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !struct { genome: *Genome, net: *Network } {
    var genome = try Genome.neat.readFile(allocator, io, path);
    errdefer genome.deinit(allocator);
    const net = try genome.genesis(allocator, 0);
    return .{ .genome = genome, .net = net };
}

fn logNetworkActivationPath(allocator: std.mem.Allocator, rand: std.Random, net: *Network) ![]u8 {
    var aw: std.Io.Writer.Allocating = .init(allocator);
    defer aw.deinit();
    try printAllActivationDepthPaths(allocator, rand, net, &aw.writer);
    return aw.toOwnedSlice();
}

/// Builds the networks of the simple and complex test genomes and logs the maximal activation depth and the activation
/// paths of each.
pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    var prng = std.Random.DefaultPrng.init(0);
    for ([_][]const u8{ genome_simple_path, genome_complex_path }) |path| {
        const built = try buildNetworkFromGenome(allocator, init.io, path);
        defer built.genome.deinit(allocator);
        const paths = try logNetworkActivationPath(allocator, prng.random(), built.net);
        defer allocator.free(paths);
        const depth = try built.net.maxActivationDepth(allocator, prng.random());
        neat_log.info("{s}: max activation depth {d}, activation paths:\n{s}", .{ path, depth, paths });
    }
}

test "Network maxActivationDepth from genome" {
    const allocator = std.testing.allocator;
    const built = try buildNetworkFromGenome(allocator, std.testing.io, genome_complex_path);
    defer built.genome.deinit(allocator);

    var prng = std.Random.DefaultPrng.init(std.testing.random_seed);
    const paths = try logNetworkActivationPath(allocator, prng.random(), built.net);
    defer allocator.free(paths);
    neat_log.debug("{s}", .{paths});

    const depth = try built.net.maxActivationDepth(allocator, prng.random());
    try std.testing.expectEqual(@as(i64, 9), depth);
}

test "Network maxActivationDepthCapped from genome" {
    const allocator = std.testing.allocator;
    const built = try buildNetworkFromGenome(allocator, std.testing.io, genome_complex_path);
    defer built.genome.deinit(allocator);

    const limit: i64 = 5;
    const depth = try built.net.maxActivationDepthCapped(limit);
    try std.testing.expectEqual(limit, depth);
}

test "printAllActivationDepthPaths simple genome" {
    const allocator = std.testing.allocator;
    const built = try buildNetworkFromGenome(allocator, std.testing.io, genome_simple_path);
    defer built.genome.deinit(allocator);

    var prng = std.Random.DefaultPrng.init(std.testing.random_seed);
    const paths = try logNetworkActivationPath(allocator, prng.random(), built.net);
    defer allocator.free(paths);
    const expected = "1 -> 6\n2 -> 6\n3 -> 6\n4 -> 6\n5 -> 6\n3 -> 9 -> 6\n1 -> 7\n2 -> 7\n3 -> 7\n4 -> 7\n5 -> 7\n";
    try std.testing.expectEqualStrings(expected, paths);
}
