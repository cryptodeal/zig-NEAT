const std = @import("std");
const math = @import("math/root.zig");

/// The number of parameters used in neurons that learn through habituation, sensitization or Hebbian-type processes.
pub const num_trait_params = 8;

/// Trait is a group of parameters that can be expressed as a group more than one time.
/// Traits save a genetic algorithm from having to search vast parameter landscapes on every
/// node. Instead, each node can simply point to a trait and those traits can evolve on their own.
pub const Trait = struct {
    /// The Trait Id.
    id: ?i64 = null,
    /// The learned Trait parameters.
    params: []f64,

    /// Initializes a new Trait with default parameters number (see: NumTraitParams above).
    pub fn init(allocator: std.mem.Allocator, length: usize) !*Trait {
        const t = try allocator.create(Trait);
        errdefer allocator.destroy(t);
        t.* = .{
            .params = try allocator.alloc(f64, length),
        };
        @memset(t.params, 0);
        return t;
    }

    /// Initializes a new Trait from JSON (used when reading Genome from file).
    pub fn fromJson(allocator: std.mem.Allocator, value: Trait) !*Trait {
        const t = try allocator.create(Trait);
        t.* = .{
            .id = value.id,
            .params = try allocator.dupe(f64, value.params),
        };
        return t;
    }

    /// Initializes a new Trait by copying an existing Trait.
    pub fn initCopy(allocator: std.mem.Allocator, trait: *Trait) !*Trait {
        var nt = try Trait.init(allocator, trait.params.len);
        nt.id = trait.id;
        @memcpy(nt.params, trait.params);
        return nt;
    }

    /// Initializes a new Trait by averaging two existing traits passed in as parameters.
    pub fn initTraitAvg(allocator: std.mem.Allocator, trait_1: *Trait, trait_2: *Trait) !*Trait {
        if (trait_1.params.len != trait_2.params.len) {
            std.log.debug("traits parameters number mismatch; {d} != {d}\n", .{ trait_1.params.len, trait_2.params.len });
            return error.TraitsParametersCountMismatch;
        }
        var nt = try Trait.init(allocator, trait_1.params.len);
        nt.id = trait_1.id;
        for (trait_1.params, 0..) |p, i| {
            nt.params[i] = (p + trait_2.params[i]) / 2.0;
        }
        return nt;
    }

    /// Initializes a new Trait from file (used when reading Genome from plain text file).
    pub fn readFromFile(allocator: std.mem.Allocator, data: []const u8) !*Trait {
        var self = try Trait.init(allocator, num_trait_params);
        errdefer self.deinit(allocator);
        var split = std.mem.splitScalar(u8, data, ' ');
        self.id = try std.fmt.parseInt(i64, split.first(), 10);
        var count: usize = 0;
        while (count < num_trait_params) : (count += 1) {
            const val = split.next();
            if (val == null) return error.MalformedTraitInGenomeFile;
            self.params[count] = try std.fmt.parseFloat(f64, val.?);
        }
        return self;
    }

    /// Frees all associated memory.
    pub fn deinit(self: *Trait, allocator: std.mem.Allocator) void {
        allocator.free(self.params);
        allocator.destroy(self);
    }

    /// Tests equality of Trait against another Trait.
    pub fn isEql(self: *Trait, t: *Trait) bool {
        if (self.params.len != t.params.len or self.id != t.id) {
            return false;
        }
        return std.mem.eql(f64, self.params, t.params);
    }

    /// Mutate perturbs the trait parameters slightly
    pub fn mutate(self: *Trait, rand: std.Random, mutation_power: f64, param_mutate_prob: f64) void {
        for (self.params) |*p| {
            if (rand.float(f64) > param_mutate_prob) {
                p.* += @as(f64, @floatFromInt(math.randSign(i32, rand))) * rand.float(f64) * mutation_power;
                if (p.* < 0) {
                    p.* = 0;
                }
            }
        }
    }

    /// Formats Trait for printing to writer.
    pub fn format(self: Trait, writer: *std.Io.Writer) !void {
        try writer.print("Trait #{any} (", .{self.id});
        for (self.params) |p| {
            try writer.print(" {d}", .{p});
        }
        return writer.print(" )", .{});
    }

    // /// For internal use only; parses Trait into format that can be serialized to JSON.
    // pub fn jsonify(self: *Trait) TraitJSON {
    //     return .{
    //         .id = self.id,
    //         .params = self.params,
    //     };
    // }
};

test "new trait average" {
    const allocator = std.testing.allocator;
    var t1 = try Trait.init(allocator, num_trait_params);
    defer t1.deinit(allocator);
    for (t1.params, 0..) |_, i| {
        t1.params[i] = @as(f64, @floatFromInt(i + 1));
    }
    var t2 = try Trait.init(allocator, num_trait_params);
    defer t2.deinit(allocator);
    for (t2.params, 0..) |_, i| {
        t2.params[i] = @as(f64, @floatFromInt(i + 2));
    }

    var new_trait = try Trait.initTraitAvg(allocator, t1, t2);
    defer new_trait.deinit(allocator);
    for (new_trait.params, 0..) |p, i| {
        const expected = (t1.params[i] + t2.params[i]) / 2.0;
        try std.testing.expect(expected == p);
    }
}

test "new trait copy" {
    const allocator = std.testing.allocator;
    var t1 = try Trait.init(allocator, num_trait_params);
    defer t1.deinit(allocator);
    t1.id = 1;
    for (t1.params, 0..) |_, i| {
        t1.params[i] = @as(f64, @floatFromInt(i + 1));
    }
    var t2 = try Trait.initCopy(allocator, t1);
    defer t2.deinit(allocator);
    try std.testing.expect(t1.id == t2.id);
    for (t2.params, 0..) |p, i| {
        try std.testing.expect(t1.params[i] == p);
    }
}

test {
    std.testing.refAllDecls(@This());
}
