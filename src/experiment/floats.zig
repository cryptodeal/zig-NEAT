const std = @import("std");
const neat_log = @import("../log.zig");

/// Returns the smallest value in the slice.
pub fn min(comptime T: type, x: []const T) T {
    if (x.len == 0) return std.math.nan(T);
    return std.mem.min(T, x);
}

/// Returns the greatest value in the slice.
pub fn max(comptime T: type, x: []const T) T {
    if (x.len == 0) return std.math.nan(T);
    return std.mem.max(T, x);
}

/// Returns the total of the values in the slice.
pub fn sum(comptime T: type, x: []const T) T {
    var res: T = 0;
    for (x) |v| res += v;
    return res;
}

/// Returns the average of the values in the slice.
pub fn mean(comptime T: type, x: []const T) T {
    if (x.len == 0) return std.math.nan(T);
    var total: T = 0;
    for (x) |v| total += v;

    return total / @as(T, @floatFromInt(x.len));
}

fn hasNan(comptime T: type, x: []const T) bool {
    var contains_nan = false;
    for (x) |v| if (std.math.isNan(v)) {
        contains_nan = true;
        break;
    };
    return contains_nan;
}

/// Returns the sample mean and unbiased variance of the values in the slice.
pub fn meanVariance(comptime T: type, x: []const T) [2]T {
    var res: [2]T = undefined;
    if (x.len == 0) {
        @memset(&res, std.math.nan(T));
        return res;
    }
    var ss: T = 0;
    var compensation: T = 0;
    res[0] = mean(T, x);
    for (x) |v| {
        const d = v - res[0];
        ss += d * d;
        compensation += d;
    }
    const unnormalized_variance: T = (ss - compensation * compensation / @as(T, @floatFromInt(x.len)));
    res[1] = unnormalized_variance / (@as(T, @floatFromInt(x.len)) - 1);
    return res;
}

/// Returns the middle value in the slice (50% quantile).
pub fn median(comptime T: type, x: []const T) !T {
    if (x.len == 0) return std.math.nan(T);
    return quantile(T, 0.5, .empirical, x, null);
}

/// Returns the 25% quantile of the values in the slice, or NaN if it is empty.
pub fn q25(comptime T: type, x: []const T) !T {
    if (x.len == 0) return std.math.nan(T);
    return quantile(T, 0.25, .empirical, x, null);
}

/// Returns the 75% quantile of the values in the slice, or NaN if it is empty.
pub fn q75(comptime T: type, x: []const T) !T {
    if (x.len == 0) return std.math.nan(T);
    return quantile(T, 0.75, .empirical, x, null);
}

/// Returns the variance of the values in the slice.
pub fn variance(comptime T: type, x: []const T) T {
    if (x.len == 0) return std.math.nan(T);
    return meanVariance(T, x)[1];
}

/// Returns the standard deviation of the values in the slice.
pub fn stdDev(comptime T: type, x: []const T) T {
    if (x.len == 0) return std.math.nan(T);
    const res = meanVariance(T, x);
    return @sqrt(res[1]);
}

// util functions used internally

fn isSorted(comptime T: type, x: []const T) bool {
    const n = x.len;
    var i = n - 1;
    while (i > 0) : (i -= 1) {
        if (x[i] < x[i - 1] or (std.math.isNan(x[i]) and !std.math.isNan(x[i - 1]))) return false;
    }
    return true;
}

/// List of supported CumulantKind values for the quantile function.
/// Constant values should match the R nomenclature. See
/// https://en.wikipedia.org/wiki/Quantile#Estimating_the_quantiles_of_a_population
pub const CumulantKind = enum(u8) {
    /// Treats the distribution as the actual empirical distribution.
    empirical,
    /// Linearly interpolates the empirical distribution between sample values, with a flat extrapolation.
    lin_interp,
};

fn quantile(comptime T: type, p: T, c: CumulantKind, x: []const T, weights: ?[]const T) !T {
    if (!(p >= 0 and p <= 1)) {
        neat_log.debug("percentile out of bounds", .{});
        return error.PercentileOutOfBounds;
    }
    if (weights != null and x.len != weights.?.len) {
        neat_log.debug("slice length mismatch", .{});
        return error.SliceLengthMismatch;
    }
    if (x.len == 0) {
        neat_log.debug("zero length slice", .{});
        return error.ZeroLengthSlice;
    }
    if (hasNan(T, x)) {
        // This is needed because the algorithm breaks otherwise.
        return std.math.nan(T);
    }
    if (!isSorted(T, x)) {
        neat_log.debug("x data are not sorted", .{});
        return error.DataNotSorted;
    }
    var sum_weights: T = undefined;
    if (weights) |_| {
        sum_weights = sum(T, weights.?);
    } else {
        sum_weights = @as(T, @floatFromInt(x.len));
    }
    return switch (c) {
        .empirical => empiricalQuantile(T, p, x, weights, sum_weights),
        .lin_interp => linInterpQuantile(T, p, x, weights, sum_weights),
    };
}

fn empiricalQuantile(comptime T: type, p: T, x: []const T, weights: ?[]const T, sum_weights: T) T {
    var cumsum: T = undefined;
    const fidx = p * sum_weights;
    for (0..x.len) |i| {
        if (weights) |w| {
            cumsum += w[i];
        } else {
            cumsum += 1;
        }
        if (cumsum >= fidx) return x[i];
    }
    unreachable;
}

fn linInterpQuantile(comptime T: type, p: T, x: []const T, weights: ?[]const T, sum_weights: T) T {
    var cumsum: T = undefined;
    const fidx = p * sum_weights;
    for (0..x.len) |i| {
        if (weights) |w| {
            cumsum += w[i];
        } else {
            cumsum += 1;
        }
        if (cumsum >= fidx) {
            if (i == 0) return x[0];
            var t = cumsum - fidx;
            if (weights != null) t /= weights.?[i];
            return t * x[i - 1] + (1 - t) * x[i];
        }
    }
    unreachable;
}
