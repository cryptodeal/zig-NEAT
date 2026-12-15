const std = @import("std");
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
// TODO (@cryptodeal): Re-enable logger once properly implemented.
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

    /// The counter to keep track of how many gens since we've added to the archive
    timeout: usize = 0,
    /// The options for novelty archive.
    options: *NoveltyArchiveOptions,

    /// Initializes a new NoveltyArchive.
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

    /// Frees all associated memory.
    pub fn deinit(self: *NoveltyArchive, allocator: std.mem.Allocator) void {
        for (self.encountered_items.items) |i| {
            i.deinit(allocator);
        }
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
            // TODO (@cryptodeal): Re-enable logger once properly implemented.
            // logger.info("WARNING! Found Organism without novelty point associated: {any}\nNovelty evaluation will be skipped for it. Probably winner found!", .{org}, @src());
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
    pub fn updateFittestWithOrganism(self: *NoveltyArchive, allocator: std.mem.Allocator, org: *Organism) !void {
        if (org.data == null) {
            // TODO (@cryptodeal): Re-enable logger once properly implemented.
            // logger.err("organism with no data provided", .{}, @src());
            return error.OrganismHasNoData;
        }

        if (self.fittest_items.items.len < self.options.fittest_allowed_size) {
            // store organism's novelty item into fittest
            const item: *NoveltyItem = @as(*NoveltyItem, @ptrCast(@alignCast(org.data.?)));
            try self.fittest_items.append(allocator, item);

            // sort to have the most fit first
            std.mem.sort(*NoveltyItem, self.fittest_items.items, {}, noveltyItemComparison);
            std.mem.reverse(*NoveltyItem, self.fittest_items.items);
        } else {
            const last_item: *NoveltyItem = self.fittest_items.items[self.fittest_items.items.len - 1];
            const org_item: *NoveltyItem = @as(*NoveltyItem, @ptrCast(@alignCast(org.data.?)));
            if (org_item.fitness > last_item.fitness) {
                // store organism's novelty item into fittest
                try self.fittest_items.append(allocator, org_item);

                // sort to have the most fit first
                std.mem.sort(*NoveltyItem, self.fittest_items.items, {}, noveltyItemComparison);
                std.mem.reverse(*NoveltyItem, self.fittest_items.items);

                // remove less fit item
                // var items = try std.ArrayList(*NoveltyItem).initCapacity(allocator, self.options.fittest_allowed_size);
                // items.expandToCapacity();
                // @memcpy(items.items, self.fittest_items.items[0..self.options.fittest_allowed_size]);
                // self.fittest_items.deinit(allocator);
                // self.fittest_items = items;
                // TODO (@cryptodeal): verify that this behavior works correctly to replace the above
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

    /// Used to adjust dynamic novelty threshold depending on how many have been added to archive recently.
    pub fn adjustArchiveSettings(self: *NoveltyArchive) void {
        if (self.items_added_in_generation == 0) {
            self.timeout += 1;
        } else {
            self.timeout = 0;
        }

        // if no individuals have been added for 10 generations lower the threshold
        if (self.timeout == 10) {
            self.novelty_threshold *= 0.95;
            if (self.novelty_threshold < self.novelty_floor) {
                self.novelty_threshold = self.novelty_floor;
            }
            self.timeout = 0;
        }

        // if more than four individuals added this generation raise threshold
        if (self.items_added_in_generation >= 4) {
            self.novelty_threshold *= 1.2;
        }

        self.items_added_in_generation = 0;
        self.generation_index = self.novel_items.items.len;
    }

    /// Allows the K nearest neighbor novelty score calculation for given item within provided population.
    pub fn noveltyAvgKNN(self: *NoveltyArchive, allocator: std.mem.Allocator, item: *NoveltyItem, neighbors: i64, pop: ?*Population) !f64 {
        var novelties: []*ItemsDistance = undefined;
        if (pop) |p| {
            novelties = try self.mapNoveltyInPopulation(allocator, item, p);
        } else {
            novelties = try self.mapNovelty(allocator, item);
        }
        defer if (novelties.len > 0) {
            for (novelties) |n| n.deinit(allocator);
            allocator.free(novelties);
        };

        // sort by distance - minimal first
        std.mem.sort(*ItemsDistance, novelties, {}, itemsDistanceComparison);
        const length = novelties.len;
        var used_neighbors: usize = undefined;
        if (neighbors < 0) {
            used_neighbors = self.options.knn_novelty_score;
        } else {
            used_neighbors = @intCast(neighbors);
        }

        var density: f64 = 0;
        if (length >= self.options.archive_seed_amount) {
            var sum: f64 = 0;
            var count: f64 = 0;
            var i: usize = 0;
            while (count < @as(f64, @floatFromInt(used_neighbors)) and i < length) : (i += 1) {
                sum += novelties[i].distance;
                count += 1;
            }

            // find average
            if (count > 0) {
                density = sum / count;
            }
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
    pub fn mapNoveltyInPopulation(self: *NoveltyArchive, allocator: std.mem.Allocator, item: *NoveltyItem, pop: *Population) ![]*ItemsDistance {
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

    /// Dumps collected novelty points to file as JSON.
    pub fn dumpNoveltyPoints(self: *NoveltyArchive, io: std.Io, path: []const u8) !void {
        if (self.novel_items.items.len == 0) return error.NoNovelItems;
        var output_file = try getWritableFile(io, path);
        defer output_file.close(io);
        var buf: [4096]u8 = undefined;
        var writer = output_file.writer(io, &buf);
        try dumpNoveltyItems(self.novel_items.items, &writer.interface);
    }

    /// Dumps collected novelty points of individuals with maximal fitness found during evolution.
    pub fn dumpFittest(self: *NoveltyArchive, io: std.Io, path: []const u8) !void {
        if (self.fittest_items.items.len == 0) return error.NoNovelItems;
        var output_file = try getWritableFile(io, path);
        defer output_file.close(io);
        var buf: [4096]u8 = undefined;
        var writer = output_file.writer(io, &buf);
        try dumpNoveltyItems(self.fittest_items.items, &writer.interface);
    }

    fn dumpNoveltyItems(items: []*NoveltyItem, writer: *std.Io.Writer) !void {
        try std.json.Stringify.value(items, .{}, writer);
        try writer.flush();
    }
};

// test utility functions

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

fn squareMetric(x: *NoveltyItem, y: *NoveltyItem) f64 {
    return (x.fitness - y.fitness) * (x.fitness - y.fitness);
}

fn createRandPopulation(allocator: std.mem.Allocator, rand: std.Random, in: usize, out: usize, max_hidden: usize, link_prob: f64, opts: *Options, archive: *NoveltyArchive) !*Population {
    const pop = try Population.initRandom(allocator, rand, in, out, max_hidden, false, link_prob, opts);
    for (pop.organisms.items, 0..) |org, i| {
        const float_val = 0.1 * (1 + @as(f64, @floatFromInt(i)));
        org.fitness = float_val;
        try fillOrganismData(allocator, org, float_val, archive);
    }
    return pop;
}

// NoveltyArchive Unit tests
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
    try fillOrganismData(allocator, org, 0.0, archive);

    try archive.updateFittestWithOrganism(allocator, org);
    try std.testing.expectEqual(@as(usize, 1), archive.fittest_items.items.len);

    var idx: usize = 2;
    while (idx <= opts.fittest_allowed_size) : (idx += 1) {
        const new_org = try Organism.init(allocator, 0.1 * @as(f64, @floatFromInt(idx)), try gen.duplicate(allocator, gen.id), 1);
        try orgs_list.append(allocator, new_org);
        try fillOrganismData(allocator, new_org, 0.0, archive);
        try archive.updateFittestWithOrganism(allocator, new_org);
    }

    for (archive.fittest_items.items, 0..) |item, i| {
        try std.testing.expectEqual(@as(f64, @floatFromInt(opts.fittest_allowed_size - i)) * 0.1, item.fitness);
    }

    // test update over allowed size
    const fitness: f64 = 0.6;
    const new_org = try Organism.init(allocator, fitness, try gen.duplicate(allocator, gen.id), 1);
    try orgs_list.append(allocator, new_org);
    try fillOrganismData(allocator, new_org, 0.0, archive);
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
    try fillOrganismData(allocator, org, 0.0, archive);

    // test add novelty item
    const item: *NoveltyItem = @as(*NoveltyItem, @ptrCast(@alignCast(org.data.?)));
    try archive.addNoveltyItem(allocator, item);

    try std.testing.expectEqual(@as(usize, 1), archive.novel_items.items.len);
    try std.testing.expect(archive.novel_items.items[0].added);
    try std.testing.expectEqual(archive.generation, archive.novel_items.items[0].generation);
    try std.testing.expectEqual(@as(usize, 1), archive.items_added_in_generation);
}

test "NoveltyArchive evaluate individual" {
    const allocator = std.testing.allocator;
    var activators = [_]NodeActivationType{.sigmoid_steepened};
    var activators_prob = [_]f64{1.0};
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
    try std.testing.expectEqual(@as(usize, 1), archive.novel_items.items.len);
    try std.testing.expect(archive.novel_items.items[0].added);

    // check that data object properly filled
    const item: *NoveltyItem = @as(*NoveltyItem, @ptrCast(@alignCast(org.data.?)));
    try std.testing.expect(item.added);
    try std.testing.expectEqual(archive.generation, item.generation);

    // test evaluate in population as well
    try archive.evaluateIndividualNovelty(allocator, org, pop, true);
    try std.testing.expectEqual(@as(usize, 1), archive.novel_items.items.len);
    try std.testing.expect(org.fitness != 0.1);
}

test "NoveltyArchive evaluate Population" {
    const allocator = std.testing.allocator;
    var activators = [_]NodeActivationType{.sigmoid_steepened};
    var activators_prob = [_]f64{1.0};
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
    try std.testing.expectEqual(@as(usize, 3), archive.novel_items.items.len);
}
