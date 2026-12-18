const std = @import("std");
const neat_log = @import("../log.zig");
const utils = @import("../utils/utils.zig");

const Organism = @import("../genetics/organism.zig").Organism;
const Population = @import("../genetics/population.zig").Population;
const Generation = @import("generation.zig").Generation;
const Experiment = @import("experiment.zig").Experiment;
const printAllActivationDepthPaths = @import("../network/utils.zig").printAllActivationDepthPaths;
const Network = @import("../network/network.zig").Network;

/// Creates the output directory for specific trial of the experiment using standard name.
pub fn createOutDirForTrial(writer: *std.Io.Writer, out_dir: []const u8, trial_id: usize) !void {
    try writer.print("{s}/{d}", .{ out_dir, trial_id });
}

/// Writes the genome of the organism to `<out_dir>/<trial id>/<genome_file>_<nodes>-<links>` in the plain text format,
/// where `<nodes>` and `<links>` are the node and link counts of its phenotype. Missing directories are created. The
/// file's path is written into `path_buf` and returned.
pub fn writeGenomePlain(allocator: std.mem.Allocator, io: std.Io, genome_file: []const u8, out_dir: []const u8, org: *Organism, epoch: *const Generation, path_buf: []u8) ![]const u8 {
    const phenotype = try org.getPhenotype(allocator);
    var path_writer: std.Io.Writer = .fixed(path_buf);
    try createOutDirForTrial(&path_writer, out_dir, epoch.trial_id);
    try path_writer.print("/{s}_{d}-{d}", .{ genome_file, phenotype.nodeCount(), phenotype.linkCount() });
    const path = path_writer.buffered();
    try Genome.neat.writeFile(org.genotype, io, path);
    return path;
}

/// Writes the phenotype of the organism to `<out_dir>/<trial id>/<genome_file>_<nodes>-<links>.dot` in the GraphViz DOT
/// format, where `<nodes>` and `<links>` are its node and link counts (see `Network.dot.write`). Missing directories
/// are created. The file's path is written into `path_buf` and returned.
pub fn writeGenomeDot(allocator: std.mem.Allocator, io: std.Io, genome_file: []const u8, out_dir: []const u8, org: *Organism, epoch: *const Generation, path_buf: []u8) ![]const u8 {
    const phenotype = try org.getPhenotype(allocator);
    var path_writer: std.Io.Writer = .fixed(path_buf);
    try createOutDirForTrial(&path_writer, out_dir, epoch.trial_id);
    try path_writer.print("/{s}_{d}-{d}.dot", .{ genome_file, phenotype.nodeCount(), phenotype.linkCount() });
    const path = path_writer.buffered();

    var file = try utils.getWritableFile(io, path);
    defer file.close(io);
    var buf: [4096]u8 = undefined;
    var writer = file.writer(io, &buf);
    try Network.dot.write(phenotype, &writer.interface);
    try writer.interface.flush();
    return path;
}

/// Writes the phenotype of the organism to `<out_dir>/<trial id>/<genome_file>_<nodes>-<links>.cyjs` in the Cytoscape
/// JSON format, where `<nodes>` and `<links>` are its node and link counts (see `Network.cytoscape.write`). Missing
/// directories are created. The file's path is written into `path_buf` and returned.
pub fn writeGenomeCytoscapeJson(allocator: std.mem.Allocator, io: std.Io, genome_file: []const u8, out_dir: []const u8, org: *Organism, epoch: *const Generation, path_buf: []u8) ![]const u8 {
    const phenotype = try org.getPhenotype(allocator);
    var path_writer: std.Io.Writer = .fixed(path_buf);
    try createOutDirForTrial(&path_writer, out_dir, epoch.trial_id);
    try path_writer.print("/{s}_{d}-{d}.cyjs", .{ genome_file, phenotype.nodeCount(), phenotype.linkCount() });
    const path = path_writer.buffered();

    var file = try utils.getWritableFile(io, path);
    defer file.close(io);
    var buf: [4096]u8 = undefined;
    var writer = file.writer(io, &buf);
    try Network.cytoscape.write(phenotype, &writer.interface);
    try writer.interface.flush();
    return path;
}

/// Writes the experiment's data to `<out_dir>/<experiment name>.dat` in zig-NEAT's binary experiment data format (see
/// `Experiment.binary.write`), as the examples do at the end of a run. Missing directories are created. The file's path
/// is written into `path_buf` and returned.
pub fn writeExperimentData(io: std.Io, out_dir: []const u8, exp: *const Experiment, path_buf: []u8) ![]const u8 {
    var path_writer: std.Io.Writer = .fixed(path_buf);
    try path_writer.print("{s}/{s}.dat", .{ out_dir, exp.name });
    const path = path_writer.buffered();
    try Experiment.binary.writeFile(exp, io, path);
    return path;
}

/// Writes the experiment's results to `<out_dir>/<experiment name>.npz` as a NumPy NPZ file (see
/// `Experiment.writeNpz`), as the examples do at the end of a run. Missing directories are created. The file's path is
/// written into `path_buf` and returned.
pub fn writeExperimentNpz(io: std.Io, out_dir: []const u8, exp: *const Experiment, path_buf: []u8) ![]const u8 {
    var path_writer: std.Io.Writer = .fixed(path_buf);
    try path_writer.print("{s}/{s}.npz", .{ out_dir, exp.name });
    const path = path_writer.buffered();

    var file = try utils.getWritableFile(io, path);
    defer file.close(io);
    var buf: [4096]u8 = undefined;
    var writer = file.writer(io, &buf);
    try Experiment.npz.write(exp, &writer.interface);
    try writer.interface.flush();
    return path;
}

/// Prepares the experiment's output directory: if `out_dir` already exists, it is renamed to
/// `<out_dir>-<YYYY-MM-DD>T<HH>_<MM>_<SS>` (the current local time) to keep the previous results, then `out_dir` is
/// created. Returns the backup's path, written into `path_buf`, or null if `out_dir` didn't exist. It fails if the
/// backup path already exists and isn't an empty directory.
///
/// The local time zone is read from `/etc/localtime`; where it can't be read (e.g. on Windows) UTC is used.
pub fn backupOutDir(allocator: std.mem.Allocator, io: std.Io, out_dir: []const u8, path_buf: []u8) !?[]const u8 {
    const cwd = std.Io.Dir.cwd();
    var backup: ?[]const u8 = null;
    if (cwd.access(io, out_dir, .{})) {
        const now = std.Io.Clock.real.now(io).toSeconds();
        var path_writer: std.Io.Writer = .fixed(path_buf);
        try writeBackupDirName(&path_writer, out_dir, now + localUtcOffset(allocator, io, now));
        const path = path_writer.buffered();
        try cwd.rename(out_dir, cwd, path, io);
        backup = path;
    } else |err| switch (err) {
        error.FileNotFound => {},
        else => return err,
    }
    try cwd.createDirPath(io, out_dir);
    return backup;
}

/// Writes `<out_dir>-<YYYY-MM-DD>T<HH>_<MM>_<SS>` for the given local time in seconds since the Unix epoch.
fn writeBackupDirName(writer: *std.Io.Writer, out_dir: []const u8, local_seconds: i64) !void {
    const epoch_seconds: std.time.epoch.EpochSeconds = .{ .secs = @intCast(@max(local_seconds, 0)) };
    const year_day = epoch_seconds.getEpochDay().calculateYearDay();
    const month_day = year_day.calculateMonthDay();
    const day_seconds = epoch_seconds.getDaySeconds();
    try writer.print("{s}-{d:0>4}-{d:0>2}-{d:0>2}T{d:0>2}_{d:0>2}_{d:0>2}", .{
        std.mem.trimEnd(u8, out_dir, "/"),
        year_day.year,
        month_day.month.numeric(),
        month_day.day_index + 1,
        day_seconds.getHoursIntoDay(),
        day_seconds.getMinutesIntoHour(),
        day_seconds.getSecondsIntoMinute(),
    });
}

/// Returns the local time zone's offset from UTC in seconds at the given time, read from `/etc/localtime`, or 0 if
/// it can't be read.
fn localUtcOffset(allocator: std.mem.Allocator, io: std.Io, now: i64) i32 {
    const data = std.Io.Dir.cwd().readFileAlloc(io, "/etc/localtime", allocator, .limited(1 << 20)) catch return 0;
    defer allocator.free(data);
    return tzOffset(allocator, data, now) catch 0;
}

/// Returns the UTC offset in seconds at the given time from the TZif data. Times after the last transition use its
/// offset.
fn tzOffset(allocator: std.mem.Allocator, tzif: []const u8, now: i64) !i32 {
    var reader: std.Io.Reader = .fixed(tzif);
    var tz = try std.tz.Tz.parse(allocator, &reader);
    defer tz.deinit();
    var offset: ?i32 = null;
    for (tz.transitions) |t| {
        if (t.ts > now) break;
        offset = t.timetype.offset;
    }
    if (offset) |o| return o;
    // before the first transition (or none): the first standard time type
    for (tz.timetypes) |tt| {
        if (!tt.isDst()) return tt.offset;
    }
    return if (tz.timetypes.len > 0) tz.timetypes[0].offset else 0;
}

/// Writes the population, Species by Species, to `<out_dir>/<trial id>/gen_<epoch id>` in the plain text format (see
/// `Population.neat.writeBySpecies`). Missing directories are created. The file's path is written into `path_buf` and
/// returned.
pub fn writePopulationPlain(allocator: std.mem.Allocator, io: std.Io, out_dir: []const u8, pop: *Population, epoch: *const Generation, path_buf: []u8) ![]const u8 {
    var path_writer: std.Io.Writer = .fixed(path_buf);
    try createOutDirForTrial(&path_writer, out_dir, epoch.trial_id);
    try path_writer.print("/gen_{d}", .{epoch.id});
    const path = path_writer.buffered();

    var file = try utils.getWritableFile(io, path);
    defer file.close(io);
    // population dumps run to megabytes, so a larger buffer saves write calls
    var buf: [64 * 1024]u8 = undefined;
    var writer = file.writer(io, &buf);
    try Population.neat.writeBySpecies(pop, allocator, &writer.interface);
    try writer.interface.flush();
    return path;
}

/// Logs the maximal activation depth of the organism's phenotype and, if `print_activation_path` is set, all the
/// activation paths used to find it. The depth is not logged for modular networks, whose depth can't be found this way;
/// their paths are still printed. `rand` is only used to print the paths of modular networks.
pub fn printActivationDepth(allocator: std.mem.Allocator, rand: std.Random, org: *Organism, print_activation_path: bool) !void {
    const phenotype = try org.getPhenotype(allocator);
    if (phenotype.maxActivationDepthCapped(0)) |depth| {
        neat_log.info("Activation depth of the winner: {d}\n", .{depth});
    } else |_| {}

    if (print_activation_path) {
        var out: std.Io.Writer.Allocating = .init(allocator);
        defer out.deinit();
        try out.writer.writeAll("Activation paths of the winner:\n");
        try printAllActivationDepthPaths(allocator, rand, phenotype, &out.writer);
        neat_log.info("{s}", .{out.written()});
    }
}

const Genome = @import("../genetics/genome.zig").Genome;
const buildTestGenome = @import("../genetics/genome.zig").buildTestGenome;
const buildTestModularGenome = @import("../genetics/genome.zig").buildTestModularGenome;
const readFile = utils.readFile;
const Options = @import("../opts.zig").Options;

test "writeGenomePlain" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const out_dir = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}/out", .{tmp.sub_path});
    defer allocator.free(out_dir);

    var org = try Organism.init(allocator, 1, try buildTestGenome(allocator, 1), 1);
    defer org.deinit(allocator);
    var epoch = try Generation.init(allocator, 4, 2);
    defer epoch.deinit(allocator);

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try writeGenomePlain(allocator, io, "xor_winner", out_dir, org, epoch, &path_buf);

    // the test genome's phenotype has 4 nodes and 3 links
    const expected_path = try std.fmt.allocPrint(allocator, "{s}/2/xor_winner_4-3", .{out_dir});
    defer allocator.free(expected_path);
    try std.testing.expectEqualStrings(expected_path, path);

    const written = try readFile(allocator, io, path);
    defer allocator.free(written);
    var expected: std.Io.Writer.Allocating = .init(allocator);
    defer expected.deinit();
    try Genome.neat.write(org.genotype, &expected.writer);
    try std.testing.expectEqualStrings(expected.written(), written);
}

test "writeGenomePlain path buffer too small" {
    const allocator = std.testing.allocator;
    var org = try Organism.init(allocator, 1, try buildTestGenome(allocator, 1), 1);
    defer org.deinit(allocator);
    var epoch = try Generation.init(allocator, 0, 0);
    defer epoch.deinit(allocator);

    var path_buf: [4]u8 = undefined;
    try std.testing.expectError(error.WriteFailed, writeGenomePlain(allocator, std.testing.io, "genome", "out", org, epoch, &path_buf));
}

test "writeGenomeDot" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const out_dir = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}/out", .{tmp.sub_path});
    defer allocator.free(out_dir);

    var org = try Organism.init(allocator, 1, try buildTestGenome(allocator, 1), 1);
    defer org.deinit(allocator);
    var epoch = try Generation.init(allocator, 4, 2);
    defer epoch.deinit(allocator);

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try writeGenomeDot(allocator, io, "xor_winner", out_dir, org, epoch, &path_buf);

    // the test genome's phenotype has 4 nodes and 3 links
    const expected_path = try std.fmt.allocPrint(allocator, "{s}/2/xor_winner_4-3.dot", .{out_dir});
    defer allocator.free(expected_path);
    try std.testing.expectEqualStrings(expected_path, path);

    const written = try readFile(allocator, io, path);
    defer allocator.free(written);
    var expected: std.Io.Writer.Allocating = .init(allocator);
    defer expected.deinit();
    try Network.dot.write(try org.getPhenotype(allocator), &expected.writer);
    try std.testing.expectEqualStrings(expected.written(), written);
    try std.testing.expect(std.mem.startsWith(u8, written, "strict digraph"));
    try std.testing.expectEqual(3, std.mem.count(u8, written, " -> "));
}

test "writeGenomeDot path buffer too small" {
    const allocator = std.testing.allocator;
    var org = try Organism.init(allocator, 1, try buildTestGenome(allocator, 1), 1);
    defer org.deinit(allocator);
    var epoch = try Generation.init(allocator, 0, 0);
    defer epoch.deinit(allocator);

    var path_buf: [4]u8 = undefined;
    try std.testing.expectError(error.WriteFailed, writeGenomeDot(allocator, std.testing.io, "genome", "out", org, epoch, &path_buf));
}

test "writeGenomeCytoscapeJson" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const out_dir = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}/out", .{tmp.sub_path});
    defer allocator.free(out_dir);

    var org = try Organism.init(allocator, 1, try buildTestGenome(allocator, 1), 1);
    defer org.deinit(allocator);
    var epoch = try Generation.init(allocator, 4, 2);
    defer epoch.deinit(allocator);

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try writeGenomeCytoscapeJson(allocator, io, "xor_winner", out_dir, org, epoch, &path_buf);

    // the test genome's phenotype has 4 nodes and 3 links
    const expected_path = try std.fmt.allocPrint(allocator, "{s}/2/xor_winner_4-3.cyjs", .{out_dir});
    defer allocator.free(expected_path);
    try std.testing.expectEqualStrings(expected_path, path);

    const written = try readFile(allocator, io, path);
    defer allocator.free(written);
    var expected: std.Io.Writer.Allocating = .init(allocator);
    defer expected.deinit();
    try Network.cytoscape.write(try org.getPhenotype(allocator), &expected.writer);
    try std.testing.expectEqualStrings(expected.written(), written);

    // the file is valid JSON with all the nodes and links
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, written, .{});
    defer parsed.deinit();
    const elements = parsed.value.object.get("elements").?.object;
    try std.testing.expectEqual(4, elements.get("nodes").?.array.items.len);
    try std.testing.expectEqual(3, elements.get("edges").?.array.items.len);
}

test "writeGenomeCytoscapeJson path buffer too small" {
    const allocator = std.testing.allocator;
    var org = try Organism.init(allocator, 1, try buildTestGenome(allocator, 1), 1);
    defer org.deinit(allocator);
    var epoch = try Generation.init(allocator, 0, 0);
    defer epoch.deinit(allocator);

    var path_buf: [4]u8 = undefined;
    try std.testing.expectError(error.WriteFailed, writeGenomeCytoscapeJson(allocator, std.testing.io, "genome", "out", org, epoch, &path_buf));
}

test "writeExperimentData" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const out_dir = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}/out", .{tmp.sub_path});
    defer allocator.free(out_dir);

    var exp = try Experiment.init(allocator, 3);
    defer exp.deinit(allocator);
    exp.name = "XOR";
    exp.rand_seed = 7;

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try writeExperimentData(io, out_dir, exp, &path_buf);
    const expected_path = try std.fmt.allocPrint(allocator, "{s}/XOR.dat", .{out_dir});
    defer allocator.free(expected_path);
    try std.testing.expectEqualStrings(expected_path, path);

    var decoded = try Experiment.binary.readFile(allocator, io, path);
    defer decoded.deinit(allocator);
    try std.testing.expectEqual(3, decoded.id);
    try std.testing.expectEqualStrings("XOR", decoded.name);
    try std.testing.expectEqual(7, decoded.rand_seed);

    var small_buf: [4]u8 = undefined;
    try std.testing.expectError(error.WriteFailed, writeExperimentData(io, out_dir, exp, &small_buf));
}

test "writeExperimentNpz" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const out_dir = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}/out", .{tmp.sub_path});
    defer allocator.free(out_dir);

    var exp = try Experiment.init(allocator, 3);
    defer exp.deinit(allocator);
    exp.name = "XOR";

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try writeExperimentNpz(io, out_dir, exp, &path_buf);
    const expected_path = try std.fmt.allocPrint(allocator, "{s}/XOR.npz", .{out_dir});
    defer allocator.free(expected_path);
    try std.testing.expectEqualStrings(expected_path, path);

    const written = try readFile(allocator, io, path);
    defer allocator.free(written);
    var expected: std.Io.Writer.Allocating = .init(allocator);
    defer expected.deinit();
    try Experiment.npz.write(exp, &expected.writer);
    try std.testing.expectEqualStrings(expected.written(), written);

    var small_buf: [4]u8 = undefined;
    try std.testing.expectError(error.WriteFailed, writeExperimentNpz(io, out_dir, exp, &small_buf));
}

test "writePopulationPlain" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const out_dir = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}/out", .{tmp.sub_path});
    defer allocator.free(out_dir);

    var opts = Options{ .compat_threshold = 0.5, .pop_size = 10 };
    var prng = std.Random.DefaultPrng.init(std.testing.random_seed);
    var gen = try buildTestGenome(allocator, 1);
    defer gen.deinit(allocator);
    var pop = try Population.init(allocator, prng.random(), gen, &opts);
    defer pop.deinit(allocator);

    var epoch = try Generation.init(allocator, 7, 3);
    defer epoch.deinit(allocator);

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try writePopulationPlain(allocator, io, out_dir, pop, epoch, &path_buf);

    const expected_path = try std.fmt.allocPrint(allocator, "{s}/3/gen_7", .{out_dir});
    defer allocator.free(expected_path);
    try std.testing.expectEqualStrings(expected_path, path);

    const written = try readFile(allocator, io, path);
    defer allocator.free(written);
    var expected: std.Io.Writer.Allocating = .init(allocator);
    defer expected.deinit();
    try Population.neat.writeBySpecies(pop, allocator, &expected.writer);
    try std.testing.expectEqualStrings(expected.written(), written);
    try std.testing.expect(std.mem.startsWith(u8, written, "/* Species #1 : (Size 10)"));
}

test "printActivationDepth" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(std.testing.random_seed);

    var org = try Organism.init(allocator, 1, try buildTestGenome(allocator, 1), 1);
    defer org.deinit(allocator);
    try printActivationDepth(allocator, prng.random(), org, false);
    try printActivationDepth(allocator, prng.random(), org, true);

    // modular networks only get their paths printed
    var modular_org = try Organism.init(allocator, 1, try buildTestModularGenome(allocator, 1), 1);
    defer modular_org.deinit(allocator);
    try printActivationDepth(allocator, prng.random(), modular_org, true);
}

test "backupOutDir" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const out_dir = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}/out", .{tmp.sub_path});
    defer allocator.free(out_dir);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;

    // a new directory: nothing to back up
    try std.testing.expectEqual(null, try backupOutDir(allocator, io, out_dir, &path_buf));
    try std.Io.Dir.cwd().access(io, out_dir, .{});

    // an existing one is renamed with its contents, and a new empty one is created
    const file_path = try std.fmt.allocPrint(allocator, "{s}/results.txt", .{out_dir});
    defer allocator.free(file_path);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = file_path, .data = "previous" });
    const backup = (try backupOutDir(allocator, io, out_dir, &path_buf)).?;
    try std.testing.expect(std.mem.startsWith(u8, backup, out_dir));
    try std.testing.expectEqual(out_dir.len + "-2006-01-02T15_04_05".len, backup.len);
    var backup_file_buf: [std.fs.max_path_bytes]u8 = undefined;
    const backup_file = try std.fmt.bufPrint(&backup_file_buf, "{s}/results.txt", .{backup});
    const data = try std.Io.Dir.cwd().readFileAlloc(io, backup_file, allocator, .unlimited);
    defer allocator.free(data);
    try std.testing.expectEqualStrings("previous", data);
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().access(io, file_path, .{}));
    try std.Io.Dir.cwd().access(io, out_dir, .{});

    // the path buffer is too small for the backup's path
    var small_buf: [8]u8 = undefined;
    try std.testing.expectError(error.WriteFailed, backupOutDir(allocator, io, out_dir, &small_buf));
}

test "backupOutDir directory name" {
    var buf: [64]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    // 2026-12-15 22:19:49 UTC
    try writeBackupDirName(&w, "out/", 1797373189);
    try std.testing.expectEqualStrings("out-2026-12-15T22_19_49", w.buffered());

    w = .fixed(&buf);
    try writeBackupDirName(&w, "results", 0);
    try std.testing.expectEqualStrings("results-1970-01-01T00_00_00", w.buffered());
}

test "backupOutDir time zone offset" {
    const allocator = std.testing.allocator;
    // a TZif v1 file with two transitions: -05:00 (EST) from 0, -06:00 (CST) from 1000
    var tzif: std.Io.Writer.Allocating = .init(allocator);
    defer tzif.deinit();
    const w = &tzif.writer;
    try w.writeAll("TZif");
    try w.writeByte(0); // version 1
    try w.splatByteAll(0, 15);
    // isutcnt, isstdcnt, leapcnt, timecnt, typecnt, charcnt
    for ([_]u32{ 0, 0, 0, 2, 2, 8 }) |n| try w.writeInt(u32, n, .big);
    try w.writeInt(i32, 0, .big);
    try w.writeInt(i32, 1000, .big);
    try w.writeByte(0);
    try w.writeByte(1);
    try w.writeInt(i32, -5 * 3600, .big);
    try w.writeByte(0);
    try w.writeByte(0);
    try w.writeInt(i32, -6 * 3600, .big);
    try w.writeByte(0);
    try w.writeByte(4);
    try w.writeAll("EST\x00CST\x00");

    try std.testing.expectEqual(-5 * 3600, try tzOffset(allocator, tzif.written(), 500));
    try std.testing.expectEqual(-6 * 3600, try tzOffset(allocator, tzif.written(), 1000));
    try std.testing.expectEqual(-6 * 3600, try tzOffset(allocator, tzif.written(), 1 << 40));
    try std.testing.expectEqual(-5 * 3600, try tzOffset(allocator, tzif.written(), -10));
    const junk: [64]u8 = @splat('x');
    try std.testing.expectError(error.BadHeader, tzOffset(allocator, &junk, 0));
}
