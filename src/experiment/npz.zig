//! Writes an Experiment's results as a NumPy NPZ file: a ZIP archive with one `.npy` array of little-endian float64
//! values per entry, which `numpy.load` reads.
//!
//! The archive is streamed to a `std.Io.Writer` without allocating: every entry's values are computed from the
//! Experiment when they are written, and again for its CRC-32 and for the ZIP central directory, so nothing has to be
//! kept. The entries are stored uncompressed.

// goNEAT's `Experiment.WriteNPZ` deflates the entries instead; NumPy reads either.

const std = @import("std");

const Experiment = @import("experiment.zig").Experiment;
const Trial = @import("trial.zig").Trial;
const Generation = @import("generation.zig").Generation;

/// What an NPZ entry holds; see `writeNpz`.
const Kind = enum {
    trials_number,
    trials_fitness,
    trials_ages,
    trials_complexity,
    epoch_mean_fitnesses,
    epoch_mean_ages,
    epoch_mean_complexities,
    epoch_best_fitnesses,
    epoch_best_ages,
    epoch_best_complexities,
    epoch_diversity,

    const experiment_kinds = [_]Kind{
        .trials_number,
        .trials_fitness,
        .trials_ages,
        .trials_complexity,
    };

    const trial_kinds = [_]Kind{
        .epoch_mean_fitnesses,
        .epoch_mean_ages,
        .epoch_mean_complexities,
        .epoch_best_fitnesses,
        .epoch_best_ages,
        .epoch_best_complexities,
        .epoch_diversity,
    };
};

/// One NPZ entry: an array computed from the Experiment.
const Entry = struct {
    exp: *const Experiment,
    kind: Kind,
    /// The index of the Trial, for the per-trial arrays.
    trial_index: usize = 0,

    fn trial(self: Entry) *const Trial {
        return self.exp.trials.items[self.trial_index];
    }

    /// Writes the entry's file name in the archive, e.g. `trial_0_epoch_diversity`. It has no `.npy` extension:
    /// `numpy.load` gives the same keys either way.
    fn writeName(self: Entry, w: *std.Io.Writer) std.Io.Writer.Error!void {
        switch (self.kind) {
            .trials_number, .trials_fitness, .trials_ages, .trials_complexity => try w.writeAll(@tagName(self.kind)),
            else => try w.print("trial_{d}_{s}", .{ self.trial_index, @tagName(self.kind) }),
        }
    }

    fn nameLen(self: Entry) usize {
        return switch (self.kind) {
            .trials_number, .trials_fitness, .trials_ages, .trials_complexity => @tagName(self.kind).len,
            else => @as(usize, @intCast(std.fmt.count("trial_{d}_{s}", .{ self.trial_index, @tagName(self.kind) }))),
        };
    }

    /// The array's shape: `(rows,)`, or `(rows, 2)` for the per-trial mean and variance matrices.
    fn shape(self: Entry) struct { rows: usize, cols: ?usize } {
        return switch (self.kind) {
            .trials_number => .{ .rows = 1, .cols = null },
            .trials_fitness, .trials_ages, .trials_complexity => .{ .rows = self.exp.trials.items.len, .cols = 2 },
            else => .{ .rows = self.trial().generations.items.len, .cols = null },
        };
    }

    fn valueCount(self: Entry) usize {
        const s = self.shape();
        return s.rows * (s.cols orelse 1);
    }

    /// Writes the `.npy` file: its header, then the values.
    fn writeNpy(self: Entry, w: *std.Io.Writer) std.Io.Writer.Error!void {
        var header_buf: [npy_header_max]u8 = undefined;
        try w.writeAll(self.npyHeader(&header_buf));
        switch (self.kind) {
            .trials_number => try writeF64(w, @floatFromInt(self.exp.trials.items.len)),
            .trials_fitness, .trials_ages, .trials_complexity => {
                const stat: Stat = switch (self.kind) {
                    .trials_fitness => .mean_fitness,
                    .trials_ages => .mean_age,
                    else => .mean_complexity,
                };
                for (self.exp.trials.items) |t| {
                    const mv = meanVariance(t, stat);
                    try writeF64(w, mv[0]);
                    try writeF64(w, mv[1]);
                }
            },
            else => {
                const stat: Stat = switch (self.kind) {
                    .epoch_mean_fitnesses => .mean_fitness,
                    .epoch_mean_ages => .mean_age,
                    .epoch_mean_complexities => .mean_complexity,
                    .epoch_best_fitnesses => .best_fitness,
                    .epoch_best_ages => .best_age,
                    .epoch_best_complexities => .best_complexity,
                    else => .diversity,
                };
                for (self.trial().generations.items) |gen| try writeF64(w, stat.of(gen));
            },
        }
    }

    /// Formats the `.npy` version 1.0 header into `buf`; it is padded with spaces so the data starts at a
    /// multiple of 64 bytes, as NumPy does.
    fn npyHeader(self: Entry, buf: *[npy_header_max]u8) []const u8 {
        var w: std.Io.Writer = .fixed(buf);
        w.writeAll(npy_magic ++ [_]u8{ 1, 0, 0, 0 }) catch unreachable;
        const s = self.shape();
        w.print("{{'descr': '<f8', 'fortran_order': False, 'shape': ({d},", .{s.rows}) catch unreachable;
        if (s.cols) |cols| w.print(" {d}", .{cols}) catch unreachable;
        w.writeAll("), }") catch unreachable;
        while ((w.end + 1) % 64 != 0) w.writeByte(' ') catch unreachable;
        w.writeByte('\n') catch unreachable;
        std.mem.writeInt(u16, buf[8..10], @intCast(w.end - 10), .little);
        return w.buffered();
    }

    fn npySize(self: Entry) usize {
        var header_buf: [npy_header_max]u8 = undefined;
        return self.npyHeader(&header_buf).len + 8 * self.valueCount();
    }

    fn crc32(self: Entry) u32 {
        var buf: [256]u8 = undefined;
        var hashing: std.Io.Writer.Hashing(std.hash.Crc32) = .initHasher(.init(), &buf);
        self.writeNpy(&hashing.writer) catch unreachable;
        hashing.writer.flush() catch unreachable;
        return hashing.hasher.final();
    }
};

const npy_magic = "\x93NUMPY";
/// Room for the largest header: the dict with two 20-digit dimensions, padded to 128 bytes.
const npy_header_max = 128;

/// A value per Generation, or the statistic of a Trial that the mean and variance are found over.
const Stat = enum {
    mean_fitness,
    mean_age,
    mean_complexity,
    best_fitness,
    best_age,
    best_complexity,
    diversity,

    fn of(self: Stat, gen: *const Generation) f64 {
        return switch (self) {
            .mean_fitness => gen.average().fitness,
            .mean_age => gen.average().age,
            .mean_complexity => gen.average().complexity,
            .best_fitness => if (gen.champion) |c| c.fitness else 0,
            // 0 when the champion has no Species; only a Generation's own copy of its champion (see
            // `Generation.ownChampion`) is sure to have one
            .best_age => if (gen.champion != null and gen.owns_champion) @floatFromInt(gen.champion.?.species.age) else 0,
            .best_complexity => if (gen.champion) |c| @floatFromInt(c.genotype.complexity()) else 0,
            .diversity => @floatFromInt(gen.diversity),
        };
    }
};

/// Returns the mean and unbiased variance of the statistic over the Trial's Generations, as `floats.meanVariance`
/// does for a slice (NaN for no Generations), without collecting the values first.
fn meanVariance(t: *const Trial, stat: Stat) [2]f64 {
    const gens = t.generations.items;
    if (gens.len == 0) return .{ std.math.nan(f64), std.math.nan(f64) };
    const n: f64 = @floatFromInt(gens.len);
    var total: f64 = 0;
    for (gens) |gen| total += stat.of(gen);
    const m = total / n;
    var ss: f64 = 0;
    var compensation: f64 = 0;
    for (gens) |gen| {
        const d = stat.of(gen) - m;
        ss += d * d;
        compensation += d;
    }
    return .{ m, (ss - compensation * compensation / n) / (n - 1) };
}

fn writeF64(w: *std.Io.Writer, value: f64) std.Io.Writer.Error!void {
    try w.writeInt(u64, @bitCast(value), .little);
}

/// Calls `cb` with each entry, in order: the experiment arrays, then each Trial's.
fn forEachEntry(exp: *const Experiment, ctx: anytype, comptime cb: fn (@TypeOf(ctx), Entry) anyerror!void) anyerror!void {
    for (Kind.experiment_kinds) |kind| try cb(ctx, .{ .exp = exp, .kind = kind });
    for (0..exp.trials.items.len) |i| {
        for (Kind.trial_kinds) |kind| try cb(ctx, .{ .exp = exp, .kind = kind, .trial_index = i });
    }
}

/// The DOS date of 1980-01-01, the earliest a ZIP entry can have; the entries carry no real time.
const dos_date: u16 = (0 << 9) | (1 << 5) | 1;

const ArchiveWriter = struct {
    w: *std.Io.Writer,
    offset: u64 = 0,
    count: u64 = 0,

    fn writeLocal(self: *ArchiveWriter, entry: Entry) anyerror!void {
        const size = try zipSize(entry.npySize());
        const name_len = entry.nameLen();
        try writeLocalHeader(self.w, entry, size, name_len);
        try entry.writeNpy(self.w);
        self.offset += 30 + name_len + size;
        self.count += 1;
    }

    fn writeCentral(self: *ArchiveWriter, entry: Entry) anyerror!void {
        const size = try zipSize(entry.npySize());
        const name_len = entry.nameLen();
        const w = self.w;
        try w.writeInt(u32, 0x02014b50, .little);
        try w.writeInt(u16, 20, .little); // made by: version 2.0
        try w.writeInt(u16, 20, .little); // needed to extract: version 2.0
        try w.writeInt(u16, 0, .little); // flags
        try w.writeInt(u16, 0, .little); // method: stored
        try w.writeInt(u16, 0, .little); // time
        try w.writeInt(u16, dos_date, .little);
        try w.writeInt(u32, entry.crc32(), .little);
        try w.writeInt(u32, size, .little);
        try w.writeInt(u32, size, .little);
        try w.writeInt(u16, @intCast(name_len), .little);
        try w.writeInt(u16, 0, .little); // extra field length
        try w.writeInt(u16, 0, .little); // comment length
        try w.writeInt(u16, 0, .little); // disk number
        try w.writeInt(u16, 0, .little); // internal attributes
        try w.writeInt(u32, 0, .little); // external attributes
        try w.writeInt(u32, try zipSize(self.offset), .little);
        try entry.writeName(w);
        self.offset += 30 + name_len + size;
    }
};

fn writeLocalHeader(w: *std.Io.Writer, entry: Entry, size: u32, name_len: usize) std.Io.Writer.Error!void {
    try w.writeInt(u32, 0x04034b50, .little);
    try w.writeInt(u16, 20, .little); // needed to extract: version 2.0
    try w.writeInt(u16, 0, .little); // flags
    try w.writeInt(u16, 0, .little); // method: stored
    try w.writeInt(u16, 0, .little); // time
    try w.writeInt(u16, dos_date, .little);
    try w.writeInt(u32, entry.crc32(), .little);
    try w.writeInt(u32, size, .little);
    try w.writeInt(u32, size, .little);
    try w.writeInt(u16, @intCast(name_len), .little);
    try w.writeInt(u16, 0, .little); // extra field length
    try entry.writeName(w);
}

/// A size or offset must fit the 32 bits of a ZIP (not ZIP64) archive.
fn zipSize(value: u64) error{NpzTooLarge}!u32 {
    return std.math.cast(u32, value) orelse error.NpzTooLarge;
}

/// Writes the Experiment's results to `writer` as a NumPy NPZ file. It holds these arrays of float64 values, by name:
/// - `trials_number`: the number of Trials.
/// - `trials_fitness`, `trials_ages`, `trials_complexity`: per Trial (rows), the mean and variance (columns) of the
///   per-epoch mean fitness, age and complexity of the best organisms of each species.
/// - `trial_<i>_epoch_mean_fitnesses`, `..._mean_ages`, `..._mean_complexities`: per epoch of Trial `i`, the mean
///   fitness, age and complexity of the best organisms of each species.
/// - `trial_<i>_epoch_best_fitnesses`, `..._best_ages`, `..._best_complexities`: per epoch of Trial `i`, the champion's
///   fitness, species age and complexity (0 without a champion).
/// - `trial_<i>_epoch_diversity`: per epoch of Trial `i`, the number of species.
///
/// Returns `error.NpzTooLarge` if the archive would need ZIP64 (over 4 GiB or 65,535 entries).
pub fn writeNpz(writer: *std.Io.Writer, exp: *const Experiment) !void {
    const entry_count = Kind.experiment_kinds.len + Kind.trial_kinds.len * exp.trials.items.len;
    if (entry_count > std.math.maxInt(u16)) return error.NpzTooLarge;

    var archive: ArchiveWriter = .{ .w = writer };
    try forEachEntry(exp, &archive, ArchiveWriter.writeLocal);
    const central_start = archive.offset;

    var central: ArchiveWriter = .{ .w = writer };
    try forEachEntry(exp, &central, ArchiveWriter.writeCentral);
    var central_size: u64 = 0;
    {
        var counter: CentralSize = .{};
        try forEachEntry(exp, &counter, CentralSize.add);
        central_size = counter.size;
    }

    // end of central directory record
    try writer.writeInt(u32, 0x06054b50, .little);
    try writer.writeInt(u16, 0, .little); // this disk
    try writer.writeInt(u16, 0, .little); // disk with the central directory
    try writer.writeInt(u16, @intCast(entry_count), .little);
    try writer.writeInt(u16, @intCast(entry_count), .little);
    try writer.writeInt(u32, try zipSize(central_size), .little);
    try writer.writeInt(u32, try zipSize(central_start), .little);
    try writer.writeInt(u16, 0, .little); // comment length
}

const CentralSize = struct {
    size: u64 = 0,

    fn add(self: *CentralSize, entry: Entry) anyerror!void {
        self.size += 46 + entry.nameLen();
    }
};

// tests

const test_utils = @import("test_utils.zig");
const mean = @import("floats.zig").mean;
const floatsMeanVariance = @import("floats.zig").meanVariance;

/// A minimal NPZ reader for the tests: finds the named entry through the central directory, checks its CRC-32 and
/// `.npy` header, and returns its values.
const TestNpz = struct {
    data: []const u8,

    fn read(self: TestNpz, allocator: std.mem.Allocator, name: []const u8, expected_shape: []const u8) ![]f64 {
        const eocd = self.data[self.data.len - 22 ..];
        try std.testing.expectEqual(0x06054b50, std.mem.readInt(u32, eocd[0..4], .little));
        const count = std.mem.readInt(u16, eocd[10..12], .little);
        var pos: usize = std.mem.readInt(u32, eocd[16..20], .little);
        for (0..count) |_| {
            const cd = self.data[pos..];
            try std.testing.expectEqual(0x02014b50, std.mem.readInt(u32, cd[0..4], .little));
            const crc = std.mem.readInt(u32, cd[16..20], .little);
            const size = std.mem.readInt(u32, cd[20..24], .little);
            const name_len = std.mem.readInt(u16, cd[28..30], .little);
            const local_offset = std.mem.readInt(u32, cd[42..46], .little);
            const entry_name = cd[46 .. 46 + name_len];
            pos += 46 + name_len;
            if (!std.mem.eql(u8, entry_name, name)) continue;

            const local = self.data[local_offset..];
            try std.testing.expectEqual(0x04034b50, std.mem.readInt(u32, local[0..4], .little));
            try std.testing.expectEqualStrings(entry_name, local[30 .. 30 + name_len]);
            const npy = local[30 + name_len .. 30 + name_len + size];
            try std.testing.expectEqual(crc, std.hash.Crc32.hash(npy));

            try std.testing.expectEqualStrings(npy_magic ++ "\x01\x00", npy[0..8]);
            const header_len = std.mem.readInt(u16, npy[8..10], .little);
            try std.testing.expectEqual(0, (10 + header_len) % 64);
            const header = npy[10 .. 10 + header_len];
            var expected_dict_buf: [128]u8 = undefined;
            const expected_dict = try std.fmt.bufPrint(&expected_dict_buf, "{{'descr': '<f8', 'fortran_order': False, 'shape': {s}, }}", .{expected_shape});
            try std.testing.expectEqualStrings(expected_dict, std.mem.trimEnd(u8, header, " \n"));

            const body = npy[10 + header_len ..];
            const values = try allocator.alloc(f64, body.len / 8);
            for (values, 0..) |*v, i| v.* = @bitCast(std.mem.readInt(u64, body[i * 8 ..][0..8], .little));
            return values;
        }
        return error.EntryNotFound;
    }
};

fn expectEntry(allocator: std.mem.Allocator, npz: TestNpz, name: []const u8, shape_str: []const u8, expected: []const f64) !void {
    const values = try npz.read(allocator, name, shape_str);
    defer allocator.free(values);
    try std.testing.expectEqualSlices(f64, expected, values);
}

fn buildNpzTestExperiment(allocator: std.mem.Allocator) !*Experiment {
    var exp = try Experiment.init(allocator, 1);
    errdefer test_utils.deinitTestExperiment(allocator, exp);
    exp.name = "Test Encode Decode";
    for (0..3) |i| {
        const trial = try test_utils.buildTestTrial(allocator, i + 1, 10);
        exp.trials.append(allocator, trial) catch |err| {
            test_utils.deinitTestTrial(allocator, trial);
            return err;
        };
    }
    return exp;
}

test "writeNpz" {
    const allocator = std.testing.allocator;
    var exp = try buildNpzTestExperiment(allocator);
    defer test_utils.deinitTestExperiment(allocator, exp);
    // one Generation owns its champion, with a Species snapshot, so its species age is written
    const gen = exp.trials.items[0].generations.items[1];
    var sp = try @import("../genetics/species.zig").Species.init(allocator, 5);
    sp.age = 12;
    const original = gen.champion.?;
    original.species = sp;
    try gen.ownChampion(allocator);
    original.deinit(allocator);
    sp.deinit(allocator);
    defer {
        // `deinitTestExperiment` frees the champions not owned by their Generation; this one frees itself
        gen.deinit(allocator);
        _ = exp.trials.items[0].generations.orderedRemove(1);
    }

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try writeNpz(&out.writer, exp);
    const npz: TestNpz = .{ .data = out.written() };

    try expectEntry(allocator, npz, "trials_number", "(1,)", &.{3});

    // the mean and variance per trial of the per-epoch means
    var shape_buf: [32]u8 = undefined;
    const trials_shape = try std.fmt.bufPrint(&shape_buf, "({d}, 2)", .{exp.trials.items.len});
    inline for (.{ "trials_fitness", "trials_ages", "trials_complexity" }, .{ "fitness", "age", "complexity" }) |name, field| {
        var expected: [6]f64 = undefined;
        for (exp.trials.items, 0..) |t, i| {
            const avg = try t.average(allocator);
            defer avg.deinit(allocator);
            const mv = floatsMeanVariance(f64, @field(avg, field));
            expected[i * 2] = mv[0];
            expected[i * 2 + 1] = mv[1];
        }
        try expectEntry(allocator, npz, name, trials_shape, &expected);
    }

    for (exp.trials.items, 0..) |t, i| {
        var name_buf: [64]u8 = undefined;
        var epoch_shape_buf: [32]u8 = undefined;
        const epoch_shape = try std.fmt.bufPrint(&epoch_shape_buf, "({d},)", .{t.generations.items.len});

        const avg = try t.average(allocator);
        defer avg.deinit(allocator);
        try expectEntry(allocator, npz, try std.fmt.bufPrint(&name_buf, "trial_{d}_epoch_mean_fitnesses", .{i}), epoch_shape, avg.fitness);
        try expectEntry(allocator, npz, try std.fmt.bufPrint(&name_buf, "trial_{d}_epoch_mean_ages", .{i}), epoch_shape, avg.age);
        try expectEntry(allocator, npz, try std.fmt.bufPrint(&name_buf, "trial_{d}_epoch_mean_complexities", .{i}), epoch_shape, avg.complexity);

        const fitness = try t.championsFitness(allocator);
        defer allocator.free(fitness);
        try expectEntry(allocator, npz, try std.fmt.bufPrint(&name_buf, "trial_{d}_epoch_best_fitnesses", .{i}), epoch_shape, fitness);

        // the test champions have no Species (0), except the owned one
        const ages = try allocator.alloc(f64, t.generations.items.len);
        defer allocator.free(ages);
        for (t.generations.items, ages) |g, *a| a.* = if (g.owns_champion) @floatFromInt(g.champion.?.species.age) else 0;
        if (i == 0) try std.testing.expectEqual(12, ages[1]);
        try expectEntry(allocator, npz, try std.fmt.bufPrint(&name_buf, "trial_{d}_epoch_best_ages", .{i}), epoch_shape, ages);

        const complexities = try t.championsComplexities(allocator);
        defer allocator.free(complexities);
        try expectEntry(allocator, npz, try std.fmt.bufPrint(&name_buf, "trial_{d}_epoch_best_complexities", .{i}), epoch_shape, complexities);

        const diversity = try t.diversity(allocator);
        defer allocator.free(diversity);
        try expectEntry(allocator, npz, try std.fmt.bufPrint(&name_buf, "trial_{d}_epoch_diversity", .{i}), epoch_shape, diversity);
    }
}

test "writeNpz write error" {
    const allocator = std.testing.allocator;
    const exp = try buildNpzTestExperiment(allocator);
    defer test_utils.deinitTestExperiment(allocator, exp);

    var failing: std.Io.Writer = .failing;
    try std.testing.expectError(error.WriteFailed, writeNpz(&failing, exp));
}

test "writeNpz empty experiment and generations without champions" {
    const allocator = std.testing.allocator;
    var exp = try Experiment.init(allocator, 1);
    defer exp.deinit(allocator);
    const trial = try Trial.init(allocator, 0);
    try exp.trials.append(allocator, trial);
    const gen = try Generation.init(allocator, 0, 0);
    try trial.generations.append(allocator, gen);
    gen.diversity = 4;

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try writeNpz(&out.writer, exp);
    const npz: TestNpz = .{ .data = out.written() };
    try expectEntry(allocator, npz, "trials_number", "(1,)", &.{1});
    try expectEntry(allocator, npz, "trial_0_epoch_best_fitnesses", "(1,)", &.{0});
    try expectEntry(allocator, npz, "trial_0_epoch_best_complexities", "(1,)", &.{0});
    try expectEntry(allocator, npz, "trial_0_epoch_diversity", "(1,)", &.{4});
    // the means of no values are NaN, and so is the variance of one value
    const fitness = try npz.read(allocator, "trials_fitness", "(1, 2)");
    defer allocator.free(fitness);
    try std.testing.expect(std.math.isNan(fitness[0]) and std.math.isNan(fitness[1]));

    // no trials at all
    var empty = try Experiment.init(allocator, 2);
    defer empty.deinit(allocator);
    var empty_out: std.Io.Writer.Allocating = .init(allocator);
    defer empty_out.deinit();
    try writeNpz(&empty_out.writer, empty);
    const empty_npz: TestNpz = .{ .data = empty_out.written() };
    try expectEntry(allocator, empty_npz, "trials_number", "(1,)", &.{0});
    try expectEntry(allocator, empty_npz, "trials_ages", "(0, 2)", &.{});
}
