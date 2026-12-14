const std = @import("std");

pub const NodeActivationType = @import("activations.zig").NodeActivationType;

/// Returns subsequent random positive or negative integer value (1 or -1) to randomize value sign.
pub fn randSign(comptime T: type, rand: std.Random) T {
    const v = rand.int(i64);
    if (@rem(v, 2) == 0) {
        return @as(T, @intCast(-1));
    } else {
        return @as(T, @intCast(1));
    }
}

/// Performs a single thrown onto a roulette wheel where the wheel's space is unevenly divided.
/// The probability that a segment will be selected is given by that segment's value in the probabilities array.
/// Returns segment index or -1 if something goes awfully wrong
pub fn singleRouletteThrow(rand: std.Random, probabilities: []f64) i64 {
    var total: f64 = 0.0;

    for (probabilities) |v| {
        total += v;
    }

    // throw ball & collect result
    const throw_value = rand.float(f64) * total;

    var accumulator: f64 = 0.0;
    for (probabilities, 0..) |v, i| {
        accumulator += v;
        if (throw_value <= accumulator) {
            return @as(i64, @intCast(i));
        }
    }

    return -1;
}

test "network math tests" {
    const allocator = std.testing.allocator;
    var probabilities = [_]f64{ 0.1, 0.2, 0.4, 0.15, 0.15 };
    var hist = try allocator.alloc(f64, probabilities.len);
    defer allocator.free(hist);
    const runs: usize = 10000;
    var i: usize = 0;

    var prng = std.Random.DefaultPrng.init(std.testing.random_seed);
    const rand = prng.random();

    while (i < runs) : (i += 1) {
        const idx = @as(usize, @intCast(singleRouletteThrow(rand, &probabilities)));
        try std.testing.expect(!(idx < 0 or idx >= probabilities.len));
        // increment histogram to check distribution quality
        hist[idx] += 1;
    }
}

test {
    _ = @import("activations.zig");
    std.testing.refAllDecls(@This());
}
