const std = @import("std");
const neat_log = @import("../log.zig");
const NodeActivationType = @import("../math/activations.zig").NodeActivationType;
const novelty_item = @import("novelty_item.zig");
const ns = @import("root.zig");
const opt = @import("../opts.zig");
const utils = @import("../utils/utils.zig");

const NoveltyMetric = ns.NoveltyMetric;
const NoveltyArchiveOptions = ns.NoveltyArchiveOptions;
const Organism = @import("../genetics/organism.zig").Organism;
const Population = @import("../genetics/population.zig").Population;
const Genome = @import("../genetics/genome.zig").Genome;
const buildTestGenome = @import("../genetics/genome.zig").buildTestGenome;
const NoveltyItem = novelty_item.NoveltyItem;
const ItemsDistance = novelty_item.ItemsDistance;
const Options = opt.Options;
const readFile = utils.readFile;
const getWritableFile = utils.getWritableFile;
const noveltyItemComparison = novelty_item.noveltyItemComparison;
const itemsDistanceComparison = novelty_item.itemsDistanceComparison;
// const logger = @constCast(opt.logger);

/// NoveltyArchive contains all the novel items we have encountered thus far.
/// Using a novelty metric we can determine how novel a new item is
/// compared to everything currently in the novelty set.
pub const NoveltyArchive = struct {
    /// All the novel items found so far.
    novel_items: std.ArrayList(*NoveltyItem),
    /// All novel items from the fittest organisms found so far.
    fittest_items: std.ArrayList(*NoveltyItem),
    /// Tracks all NoveltyItems created (used to free them after run finishes).
    encountered_items: std.ArrayList(*NoveltyItem),

    /// The current generation.
    generation: usize = 0,

    /// The measure of novelty.
    novelty_metric: *const NoveltyMetric,

    /// Count of novel items added during current generation.
    items_added_in_generation: usize = 0,
    /// The current generation index.
    generation_index: usize,

    /// The minimum threshold for a "novel item".
    novelty_threshold: f64,
    /// The minimal possible value of novelty threshold.
    novelty_floor: f64 = 0.25,

    /// The number of generations since an item was last added to the archive.
    timeout: usize = 0,
    /// The options for novelty archive.
    options: *NoveltyArchiveOptions,

    /// Allocates a new NoveltyArchive with the initial novelty threshold, the novelty metric and the options, taking
    /// ownership of `options`. The caller owns it.
    pub fn init(allocator: std.mem.Allocator, threshold: f64, metric: *const NoveltyMetric, options: *NoveltyArchiveOptions) !*NoveltyArchive {
        const self = try allocator.create(NoveltyArchive);
        self.* = .{
            .novel_items = .empty,
            .fittest_items = .empty,
            .encountered_items = .empty,
            .novelty_metric = metric,
            .novelty_threshold = threshold,
            .generation_index = options.archive_seed_amount,
            .options = options,
        };
        return self;
    }

    /// Frees the encountered items (which the novel and fittest item lists point into), the item lists, the options and
    /// the archive itself.
    pub fn deinit(self: *NoveltyArchive, allocator: std.mem.Allocator) void {
        for (self.encountered_items.items) |i| i.deinit(allocator);
        self.encountered_items.deinit(allocator);
        self.novel_items.deinit(allocator);
        self.fittest_items.deinit(allocator);
        self.options.deinit(allocator);
        allocator.destroy(self);
    }

    /// Evaluates the novelty of a single individual organism within population and update
    /// its fitness (only_fitness = true) or store individual's novelty item into archive.
    pub fn evaluateIndividualNovelty(self: *NoveltyArchive, allocator: std.mem.Allocator, org: *Organism, pop: *Population, only_fitness: bool) !void {
        if (org.data == null) {
            neat_log.info("WARNING! Found Organism without novelty point associated: {f}\nNovelty evaluation will be skipped for it. Probably winner found!", .{org});
            return;
        }

        var item: *NoveltyItem = @as(*NoveltyItem, @ptrCast(@alignCast(org.data.?)));
        var result: f64 = undefined;
        if (only_fitness) {
            // assign organism fitness according to average novelty within archive and population
            result = try self.noveltyAvgKNN(allocator, item, -1, pop);
            org.fitness = result;
        } else {
            // consider adding a point to archive based on dist to nearest neighbor
            result = try self.noveltyAvgKNN(allocator, item, 1, null);
            if (result > self.novelty_threshold or self.novel_items.items.len < self.options.archive_seed_amount) {
                try self.addNoveltyItem(allocator, item);
                item.age += 1;
            }
        }

        // store found values to the item
        item.novelty = result;
        item.generation = self.generation;
        org.data = item;
    }

    /// Evaluates the novelty of the whole population and update organisms fitness (only_fitness = true)
    /// or store each population individual's novelty items into archive.
    pub fn evaluatePopulationNovelty(self: *NoveltyArchive, allocator: std.mem.Allocator, pop: *Population, only_fitness: bool) !void {
        for (pop.organisms.items) |org| {
            try self.evaluateIndividualNovelty(allocator, org, pop, only_fitness);
        }
    }

    /// Maintains list of the fittest organisms so far.
    pub fn updateFittestWithOrganism(self: *NoveltyArchive, allocator: std.mem.Allocator, org: *const Organism) !void {
        if (org.data == null) {
            neat_log.debug("organism with no data provided", .{});
            return error.OrganismHasNoData;
        }

        if (self.fittest_items.items.len < self.options.fittest_allowed_size) {
            // store organism's novelty item into fittest
            const item: *NoveltyItem = @ptrCast(@alignCast(org.data.?));
            try self.fittest_items.append(allocator, item);

            // sort to have the most fit first
            std.mem.sort(*NoveltyItem, self.fittest_items.items, {}, noveltyItemComparison);
            std.mem.reverse(*NoveltyItem, self.fittest_items.items);
        } else {
            const last_item: *NoveltyItem = self.fittest_items.items[self.fittest_items.items.len - 1];
            const org_item: *NoveltyItem = @ptrCast(@alignCast(org.data.?));
            if (org_item.fitness > last_item.fitness) {
                // store organism's novelty item into fittest
                try self.fittest_items.append(allocator, org_item);

                // sort to have the most fit first
                std.mem.sort(*NoveltyItem, self.fittest_items.items, {}, noveltyItemComparison);
                std.mem.reverse(*NoveltyItem, self.fittest_items.items);

                self.fittest_items.shrinkAndFree(allocator, self.options.fittest_allowed_size);
            }
        }
    }

    /// The steady-state end of generation call.
    pub fn endOfGeneration(self: *NoveltyArchive) void {
        self.generation += 1;
        self.adjustArchiveSettings();
    }

    /// Adds novelty item to archive.
    pub fn addNoveltyItem(self: *NoveltyArchive, allocator: std.mem.Allocator, i: *NoveltyItem) !void {
        i.added = true;
        i.generation = self.generation;
        try self.novel_items.append(allocator, i);
        self.items_added_in_generation += 1;
    }

    /// Adjusts the novelty threshold to the rate at which items are added to the archive, at the end of a generation:
    /// it is lowered by 5% (down to `novelty_floor`) after 10 generations without additions, and raised by 20% when 4
    /// or more items were added in the generation.
    pub fn adjustArchiveSettings(self: *NoveltyArchive) void {
        if (self.items_added_in_generation == 0) {
            self.timeout += 1;
        } else {
            self.timeout = 0;
        }

        // if no individuals have been added for 10 generations lower the threshold
        if (self.timeout == 10) {
            self.novelty_threshold *= 0.95;
            if (self.novelty_threshold < self.novelty_floor) self.novelty_threshold = self.novelty_floor;
            self.timeout = 0;
        }

        // if more than four individuals added this generation raise threshold
        if (self.items_added_in_generation >= 4) self.novelty_threshold *= 1.2;

        self.items_added_in_generation = 0;
        self.generation_index = self.novel_items.items.len;
    }

    /// Returns the novelty score of `item`: its average distance to its `neighbors` nearest items (or
    /// `options.knn_novelty_score` if `neighbors` is negative) among the archive's novel items and, if given, the
    /// novelty items of the population's organisms. Returns 0 if there are fewer than `options.archive_seed_amount`
    /// items to compare with.
    pub fn noveltyAvgKNN(self: *NoveltyArchive, allocator: std.mem.Allocator, item: *NoveltyItem, neighbors: i64, pop: ?*const Population) !f64 {
        // Only the distances are needed, so they are kept in one buffer of floats (in the order `mapNovelty` and
        // `mapNoveltyInPopulation` list them) instead of an allocated `ItemsDistance` per item.
        var count_items = self.novel_items.items.len;
        if (pop) |p| count_items += p.organisms.items.len;
        const distances = try allocator.alloc(f64, count_items);
        defer allocator.free(distances);
        var length: usize = 0;
        var has_nan = false;
        for (self.novel_items.items) |nov| {
            distances[length] = self.novelty_metric(nov, item);
            has_nan = has_nan or std.math.isNan(distances[length]);
            length += 1;
        }
        if (pop) |p| {
            for (p.organisms.items) |org| {
                if (org.data) |d| {
                    const org_item: *NoveltyItem = @as(*NoveltyItem, @ptrCast(@alignCast(d)));
                    distances[length] = self.novelty_metric(org_item, item);
                    has_nan = has_nan or std.math.isNan(distances[length]);
                    length += 1;
                }
            }
        }

        const used_neighbors: usize = if (neighbors < 0) self.options.knn_novelty_score else @intCast(neighbors);

        var density: f64 = 0;
        if (length >= self.options.archive_seed_amount) {
            // the average of the `used_neighbors` smallest distances, added up from the smallest
            const k = @min(used_neighbors, length);
            var nearest_buf: [max_selected_neighbors]f64 = undefined;
            const nearest: []const f64 = if (!has_nan and k <= max_selected_neighbors)
                selectSmallest(distances[0..length], nearest_buf[0..k])
            else blk: {
                // sort by distance - minimal first; with a NaN the order is the one the sort leaves, as before
                std.mem.sort(f64, distances[0..length], {}, std.sort.asc(f64));
                break :blk distances[0..k];
            };
            var sum: f64 = 0;
            var count: f64 = 0;
            for (nearest) |d| {
                sum += d;
                count += 1;
            }

            // find average
            if (count > 0) density = sum / count;
        }
        return density;
    }

    /// Maps the novelty metric across the archive against provided item.
    pub fn mapNovelty(self: *NoveltyArchive, allocator: std.mem.Allocator, item: *NoveltyItem) ![]*ItemsDistance {
        var distances = try allocator.alloc(*ItemsDistance, self.novel_items.items.len);
        for (self.novel_items.items, 0..) |nov, i| {
            distances[i] = try ItemsDistance.init(allocator, nov, item, self.novelty_metric(nov, item));
        }
        return distances;
    }

    /// Maps the novelty metric across the archive and the current population.
    pub fn mapNoveltyInPopulation(self: *NoveltyArchive, allocator: std.mem.Allocator, item: *NoveltyItem, pop: *const Population) ![]*ItemsDistance {
        var distances: std.ArrayList(*ItemsDistance) = try .initCapacity(allocator, self.novel_items.items.len);
        for (self.novel_items.items) |nov| {
            const dist = try ItemsDistance.init(allocator, nov, item, self.novelty_metric(nov, item));
            distances.appendAssumeCapacity(dist);
        }

        for (pop.organisms.items) |org| {
            if (org.data) |d| {
                const org_item: *NoveltyItem = @as(*NoveltyItem, @ptrCast(@alignCast(d)));
                const dist = try ItemsDistance.init(allocator, org_item, item, self.novelty_metric(org_item, item));
                try distances.append(allocator, dist);
            }
        }

        return distances.toOwnedSlice(allocator);
    }

    /// The JSON format of a NoveltyArchive's novelty points and fittest items.
    pub const json = struct {
        /// Writes collected novelty points to `writer` as JSON.
        pub fn writeNoveltyPoints(self: *NoveltyArchive, writer: *std.Io.Writer) !void {
            if (self.novel_items.items.len == 0) return error.NoNovelItems;
            try std.json.Stringify.value(self.novel_items.items, .{}, writer);
        }

        /// Writes collected novelty points of individuals with maximal fitness found during evolution to `writer` as
        /// JSON.
        pub fn writeFittest(self: *NoveltyArchive, writer: *std.Io.Writer) !void {
            if (self.fittest_items.items.len == 0) return error.NoFittestItems;
            try std.json.Stringify.value(self.fittest_items.items, .{}, writer);
        }

        /// Writes collected novelty points to the file at `path` as JSON.
        pub fn writeNoveltyPointsFile(self: *NoveltyArchive, io: std.Io, path: []const u8) !void {
            if (self.novel_items.items.len == 0) return error.NoNovelItems;
            var output_file = try getWritableFile(io, path);
            defer output_file.close(io);
            var buf: [4096]u8 = undefined;
            var writer = output_file.writer(io, &buf);
            try writeNoveltyPoints(self, &writer.interface);
            try writer.interface.flush();
        }

        /// Writes collected novelty points of individuals with maximal fitness found during evolution
        /// to the file at `path` as JSON.
        pub fn writeFittestFile(self: *NoveltyArchive, io: std.Io, path: []const u8) !void {
            if (self.fittest_items.items.len == 0) return error.NoFittestItems;
            var output_file = try getWritableFile(io, path);
            defer output_file.close(io);
            var buf: [4096]u8 = undefined;
            var writer = output_file.writer(io, &buf);
            try writeFittest(self, &writer.interface);
            try writer.interface.flush();
        }
    };
};

// test utility functions

/// The most neighbors `NoveltyArchive.noveltyAvgKNN` selects without sorting all the distances.
const max_selected_neighbors = 64;

/// Fills `out` with the `out.len` smallest of `values` (none NaN), in ascending order: the same values as the first
/// `out.len` of `values` sorted in ascending order, found with an insertion into `out` per value.
fn selectSmallest(values: []const f64, out: []f64) []const f64 {
    if (out.len == 0) return out;
    var filled: usize = 0;
    for (values) |v| {
        if (filled == out.len) {
            if (!(v < out[filled - 1])) continue;
            filled -= 1; // the largest is dropped
        }
        var i = filled;
        while (i > 0 and v < out[i - 1]) : (i -= 1) out[i] = out[i - 1];
        out[i] = v;
        filled += 1;
    }
    return out[0..filled];
}

fn fillOrganismData(allocator: std.mem.Allocator, org: *Organism, novelty: f64, archive: *NoveltyArchive) !void {
    const nov_item = try allocator.create(NoveltyItem);
    var nov_data: std.ArrayList(f64) = .empty;
    try nov_data.append(allocator, 0.1);
    nov_item.* = .{
        .generation = org.generation,
        .fitness = org.fitness,
        .novelty = novelty,
        .data = nov_data,
    };
    try archive.encountered_items.append(allocator, nov_item);
    org.data = nov_item;
}

fn squareMetric(x: *const NoveltyItem, y: *const NoveltyItem) f64 {
    return (x.fitness - y.fitness) * (x.fitness - y.fitness);
}

fn createRandPopulation(allocator: std.mem.Allocator, rand: std.Random, in: usize, out: usize, max_hidden: usize, link_prob: f64, opts: *const Options, archive: *NoveltyArchive) !*Population {
    const pop = try Population.initRandom(allocator, rand, in, out, max_hidden, false, link_prob, opts);
    for (pop.organisms.items, 0..) |org, i| {
        const float_val = 0.1 * (1 + @as(f64, @floatFromInt(i)));
        org.fitness = float_val;
        try fillOrganismData(allocator, org, float_val, archive);
    }
    return pop;
}

// NoveltyArchive Unit tests
test "NoveltyArchive selectSmallest matches sorting" {
    var prng = std.Random.DefaultPrng.init(std.testing.random_seed);
    const rand = prng.random();
    var values: [200]f64 = undefined;
    var sorted: [200]f64 = undefined;
    var out: [max_selected_neighbors]f64 = undefined;
    for (0..20) |round| {
        // few distinct values in some rounds, to have ties
        for (&values) |*v| v.* = if (round % 2 == 0) rand.float(f64) else @floatFromInt(rand.uintLessThan(u8, 10));
        sorted = values;
        std.mem.sort(f64, &sorted, {}, std.sort.asc(f64));
        for ([_]usize{ 0, 1, 15, max_selected_neighbors }) |k| {
            try std.testing.expectEqualSlices(f64, sorted[0..k], selectSmallest(&values, out[0..k]));
        }
    }
    // fewer values than neighbors
    try std.testing.expectEqualSlices(f64, &[_]f64{ 1, 2, 3 }, selectSmallest(&[_]f64{ 3, 1, 2 }, out[0..5]));
}

test "NoveltyArchive update fittest with Organism" {
    const allocator = std.testing.allocator;
    const opts = try NoveltyArchiveOptions.init(allocator);
    var archive = try NoveltyArchive.init(allocator, 1, &squareMetric, opts);
    defer archive.deinit(allocator);

    var gen = try buildTestGenome(allocator, 1);
    defer gen.deinit(allocator);

    // used to free allocated organisms
    var orgs_list: std.ArrayList(*Organism) = .empty;
    defer orgs_list.deinit(allocator);
    defer for (orgs_list.items) |organism| {
        organism.deinit(allocator);
    };

    const org = try Organism.init(allocator, 0.1, try gen.duplicate(allocator, gen.id), 1);
    try orgs_list.append(allocator, org);
    try fillOrganismData(allocator, org, 0, archive);

    try archive.updateFittestWithOrganism(allocator, org);
    try std.testing.expectEqual(1, archive.fittest_items.items.len);

    var idx: usize = 2;
    while (idx <= opts.fittest_allowed_size) : (idx += 1) {
        const new_org = try Organism.init(allocator, 0.1 * @as(f64, @floatFromInt(idx)), try gen.duplicate(allocator, gen.id), 1);
        try orgs_list.append(allocator, new_org);
        try fillOrganismData(allocator, new_org, 0, archive);
        try archive.updateFittestWithOrganism(allocator, new_org);
    }

    for (archive.fittest_items.items, 0..) |item, i| {
        try std.testing.expectEqual(@as(f64, @floatFromInt(opts.fittest_allowed_size - i)) * 0.1, item.fitness);
    }

    // test update over allowed size
    const fitness: f64 = 0.6;
    const new_org = try Organism.init(allocator, fitness, try gen.duplicate(allocator, gen.id), 1);
    try orgs_list.append(allocator, new_org);
    try fillOrganismData(allocator, new_org, 0, archive);
    try archive.updateFittestWithOrganism(allocator, new_org);
    try std.testing.expectEqual(opts.fittest_allowed_size, archive.fittest_items.items.len);
    try std.testing.expectEqual(fitness, archive.fittest_items.items[0].fitness);
}

test "NoveltyArchive add NoveltyItem" {
    const allocator = std.testing.allocator;
    const opts = try NoveltyArchiveOptions.init(allocator);
    var archive = try NoveltyArchive.init(allocator, 1, &squareMetric, opts);
    defer archive.deinit(allocator);

    var org = try Organism.init(allocator, 0.1, try buildTestGenome(allocator, 1), 1);
    defer org.deinit(allocator);
    try fillOrganismData(allocator, org, 0, archive);

    // test add novelty item
    const item: *NoveltyItem = @ptrCast(@alignCast(org.data.?));
    try archive.addNoveltyItem(allocator, item);

    try std.testing.expectEqual(1, archive.novel_items.items.len);
    try std.testing.expect(archive.novel_items.items[0].added);
    try std.testing.expectEqual(archive.generation, archive.novel_items.items[0].generation);
    try std.testing.expectEqual(1, archive.items_added_in_generation);
}

test "NoveltyArchive evaluate individual" {
    const allocator = std.testing.allocator;
    var activators = [_]NodeActivationType{.sigmoid_steepened};
    var activators_prob = [_]f64{1};
    var neat_opts = Options{
        .node_activators = &activators,
        .node_activators_prob = &activators_prob,
        .compat_threshold = 0.5,
        .pop_size = 10,
    };

    var prng = std.Random.DefaultPrng.init(std.testing.random_seed);
    const rand = prng.random();

    const opts = try NoveltyArchiveOptions.init(allocator);
    var archive = try NoveltyArchive.init(allocator, 1, &squareMetric, opts);
    defer archive.deinit(allocator);
    archive.generation = 2;

    var pop = try createRandPopulation(allocator, rand, 3, 2, 5, 0.5, &neat_opts, archive);
    defer pop.deinit(allocator);

    // test evaluate only in archive
    const org = pop.organisms.items[0];
    try archive.evaluateIndividualNovelty(allocator, org, pop, false);
    try std.testing.expectEqual(1, archive.novel_items.items.len);
    try std.testing.expect(archive.novel_items.items[0].added);

    // check that data object properly filled
    const item: *NoveltyItem = @ptrCast(@alignCast(org.data.?));
    try std.testing.expect(item.added);
    try std.testing.expectEqual(archive.generation, item.generation);

    // test evaluate in population as well
    try archive.evaluateIndividualNovelty(allocator, org, pop, true);
    try std.testing.expectEqual(1, archive.novel_items.items.len);
    try std.testing.expect(org.fitness != 0.1);
}

test "NoveltyArchive evaluate Population" {
    const allocator = std.testing.allocator;
    var activators = [_]NodeActivationType{.sigmoid_steepened};
    var activators_prob = [_]f64{1};
    var neat_opts = Options{
        .node_activators = &activators,
        .node_activators_prob = &activators_prob,
        .compat_threshold = 0.5,
        .pop_size = 10,
    };

    var prng = std.Random.DefaultPrng.init(std.testing.random_seed);
    const rand = prng.random();

    const opts = try NoveltyArchiveOptions.init(allocator);
    var archive = try NoveltyArchive.init(allocator, 0.1, &squareMetric, opts);
    defer archive.deinit(allocator);
    archive.generation = 2;

    var pop = try createRandPopulation(allocator, rand, 3, 2, 5, 0.5, &neat_opts, archive);
    defer pop.deinit(allocator);

    // test update fitness scores
    try archive.evaluatePopulationNovelty(allocator, pop, true);
    for (pop.organisms.items, 0..) |org, i| {
        const not_expected: f64 = 0.1 * (1 + @as(f64, @floatFromInt(i)));
        try std.testing.expect(org.fitness != not_expected);
    }

    // test add to archive
    try archive.evaluatePopulationNovelty(allocator, pop, false);
    try std.testing.expectEqual(3, archive.novel_items.items.len);
}

/// Checks that the JSON holds the same items.
fn expectItemsEqual(allocator: std.mem.Allocator, expected: []const *NoveltyItem, json: []const u8) !void {
    const parsed = try std.json.parseFromSlice([]NoveltyItem.Serialized, allocator, json, .{});
    defer parsed.deinit();
    const actual = parsed.value;
    try std.testing.expectEqual(expected.len, actual.len);
    for (expected, actual) |ni, a| {
        try std.testing.expectEqual(ni.age, a.age);
        try std.testing.expectEqual(ni.novelty, a.novelty);
        try std.testing.expectEqual(ni.fitness, a.fitness);
        try std.testing.expectEqual(ni.generation, a.generation);
        try std.testing.expectEqual(ni.individual_id, a.individual_id);
        try std.testing.expectEqualSlices(f64, ni.data.items, a.data);
    }
}

test "NoveltyArchive.json.writeFittest" {
    const allocator = std.testing.allocator;
    var activators = [_]NodeActivationType{.sigmoid_steepened};
    var activators_prob = [_]f64{1};
    var neat_opts = Options{
        .node_activators = &activators,
        .node_activators_prob = &activators_prob,
        .compat_threshold = 0.5,
        .pop_size = 10,
    };

    var prng = std.Random.DefaultPrng.init(std.testing.random_seed);
    const rand = prng.random();

    const opts = try NoveltyArchiveOptions.init(allocator);
    var archive = try NoveltyArchive.init(allocator, 0.1, &squareMetric, opts);
    defer archive.deinit(allocator);
    archive.generation = 2;

    var pop = try createRandPopulation(allocator, rand, 3, 2, 5, 0.5, &neat_opts, archive);
    defer pop.deinit(allocator);

    try archive.evaluatePopulationNovelty(allocator, pop, true);
    try archive.updateFittestWithOrganism(allocator, pop.organisms.items[0]);

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try NoveltyArchive.json.writeFittest(archive, &out.writer);

    try expectItemsEqual(allocator, archive.fittest_items.items, out.written());
}

test "NoveltyArchive.json.writeFittest with no points" {
    const allocator = std.testing.allocator;
    const opts = try NoveltyArchiveOptions.init(allocator);
    var archive = try NoveltyArchive.init(allocator, 0.1, &squareMetric, opts);
    defer archive.deinit(allocator);

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try std.testing.expectError(error.NoFittestItems, NoveltyArchive.json.writeFittest(archive, &out.writer));
}

test "NoveltyArchive.json.writeNoveltyPoints" {
    const allocator = std.testing.allocator;
    var activators = [_]NodeActivationType{.sigmoid_steepened};
    var activators_prob = [_]f64{1};
    var neat_opts = Options{
        .node_activators = &activators,
        .node_activators_prob = &activators_prob,
        .compat_threshold = 0.5,
        .pop_size = 10,
    };

    var prng = std.Random.DefaultPrng.init(std.testing.random_seed);
    const rand = prng.random();

    const opts = try NoveltyArchiveOptions.init(allocator);
    var archive = try NoveltyArchive.init(allocator, 0.1, &squareMetric, opts);
    defer archive.deinit(allocator);
    archive.generation = 2;

    var pop = try createRandPopulation(allocator, rand, 3, 2, 5, 0.5, &neat_opts, archive);
    defer pop.deinit(allocator);

    try archive.evaluatePopulationNovelty(allocator, pop, false);
    try std.testing.expect(archive.novel_items.items.len > 0);

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try NoveltyArchive.json.writeNoveltyPoints(archive, &out.writer);

    try expectItemsEqual(allocator, archive.novel_items.items, out.written());
}

test "NoveltyArchive.json.writeNoveltyPoints with no points" {
    const allocator = std.testing.allocator;
    const opts = try NoveltyArchiveOptions.init(allocator);
    var archive = try NoveltyArchive.init(allocator, 0.1, &squareMetric, opts);
    defer archive.deinit(allocator);

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try std.testing.expectError(error.NoNovelItems, NoveltyArchive.json.writeNoveltyPoints(archive, &out.writer));
}

test "NoveltyArchive.json.writeNoveltyPointsFile and writeFittestFile" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var activators = [_]NodeActivationType{.sigmoid_steepened};
    var activators_prob = [_]f64{1};
    var neat_opts = Options{
        .node_activators = &activators,
        .node_activators_prob = &activators_prob,
        .compat_threshold = 0.5,
        .pop_size = 10,
    };

    var prng = std.Random.DefaultPrng.init(std.testing.random_seed);
    const rand = prng.random();

    const opts = try NoveltyArchiveOptions.init(allocator);
    var archive = try NoveltyArchive.init(allocator, 0.1, &squareMetric, opts);
    defer archive.deinit(allocator);
    archive.generation = 2;

    var pop = try createRandPopulation(allocator, rand, 3, 2, 5, 0.5, &neat_opts, archive);
    defer pop.deinit(allocator);
    try archive.evaluatePopulationNovelty(allocator, pop, false);
    try archive.updateFittestWithOrganism(allocator, pop.organisms.items[0]);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const points_path = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}/archive/points.json", .{tmp.sub_path});
    defer allocator.free(points_path);
    const fittest_path = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}/archive/fittest.json", .{tmp.sub_path});
    defer allocator.free(fittest_path);

    try NoveltyArchive.json.writeNoveltyPointsFile(archive, io, points_path);
    try NoveltyArchive.json.writeFittestFile(archive, io, fittest_path);

    const points_json = try readFile(allocator, io, points_path);
    defer allocator.free(points_json);
    try expectItemsEqual(allocator, archive.novel_items.items, points_json);
    const fittest_json = try readFile(allocator, io, fittest_path);
    defer allocator.free(fittest_json);
    try expectItemsEqual(allocator, archive.fittest_items.items, fittest_json);
}
