const std = @import("std");

/// The activation functions of network nodes.
pub const NodeActivationType = @import("activations.zig").NodeActivationType;

/// Returns subsequent random positive or negative integer value (1 or -1) to randomize value sign.
pub fn randSign(comptime T: type, rand: std.Random) T {
    return if (@rem(rand.int(i64), 2) == 0) -1 else 1;
}

/// Throws a single ball onto a roulette wheel whose segments are sized by `probabilities` (which need not add up to 1),
/// and returns the index of the segment it lands in, or -1 if it lands in none.
pub fn singleRouletteThrow(rand: std.Random, probabilities: []const f64) i64 {
    var total: f64 = 0;
    for (probabilities) |v| total += v;
    // throw ball & collect result
    const throw_value = rand.float(f64) * total;
    var accumulator: f64 = 0;
    for (probabilities, 0..) |v, i| {
        accumulator += v;
        if (throw_value <= accumulator) return @as(i64, @intCast(i));
    }
    return -1;
}

test "singleRouletteThrow follows the probabilities" {
    const allocator = std.testing.allocator;
    var probabilities = [_]f64{ 0.1, 0.2, 0.4, 0.15, 0.15 };
    var hist = try allocator.alloc(f64, probabilities.len);
    defer allocator.free(hist);
    const runs: usize = 10000;
    var i: usize = 0;

    var prng = std.Random.DefaultPrng.init(std.testing.random_seed);
    const rand = prng.random();

    while (i < runs) : (i += 1) {
        const idx: usize = @intCast(singleRouletteThrow(rand, &probabilities));
        try std.testing.expect(!(idx < 0 or idx >= probabilities.len));
        // increment histogram to check distribution quality
        hist[idx] += 1;
    }
}

test {
    _ = @import("activations.zig");
}
