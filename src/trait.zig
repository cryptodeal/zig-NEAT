const std = @import("std");
const neat_log = @import("log.zig");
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

    /// The plain text format of a Trait, as a `trait` line of a Genome.
    pub const neat = struct {
        /// Initializes a new Trait from file (used when reading Genome from plain text file).
        pub fn deserialize(allocator: std.mem.Allocator, data: []const u8) !*Trait {
            var self = try Trait.init(allocator, num_trait_params);
            errdefer self.deinit(allocator);
            var split = std.mem.splitScalar(u8, data, ' ');
            self.id = try std.fmt.parseInt(i64, split.first(), 10);
            for (0..num_trait_params) |count| {
                if (split.next()) |val| {
                    self.params[count] = try std.fmt.parseFloat(f64, val);
                } else return error.MalformedTraitInGenomeFile;
            }
            return self;
        }

        /// Writes the Trait in the plain text format: its id, then its parameters.
        pub fn write(self: *const Trait, writer: *std.Io.Writer) std.Io.Writer.Error!void {
            try writer.print("{d}", .{self.id orelse 0});
            for (self.params) |p| try writer.print(" {d}", .{p});
        }
    };

    /// Allocates a new Trait with `length` parameters, all 0. The caller owns it.
    pub fn init(allocator: std.mem.Allocator, length: usize) !*Trait {
        const t = try allocator.create(Trait);
        errdefer allocator.destroy(t);
        t.* = .{
            .params = try allocator.alloc(f64, length),
        };
        @memset(t.params, 0);
        return t;
    }

    /// Allocates a copy of `trait`, with the same id and parameters. The caller owns it.
    pub fn initCopy(allocator: std.mem.Allocator, trait: *const Trait) !*Trait {
        var nt = try Trait.init(allocator, trait.params.len);
        nt.id = trait.id;
        @memcpy(nt.params, trait.params);
        return nt;
    }

    /// Allocates a new Trait with the id of `trait_1` and the averages of the two Traits' parameters. Returns
    /// `error.TraitsParametersCountMismatch` if they have different numbers of parameters. The caller owns it.
    pub fn initTraitAvg(allocator: std.mem.Allocator, trait_1: *const Trait, trait_2: *const Trait) !*Trait {
        if (trait_1.params.len != trait_2.params.len) {
            neat_log.debug("traits parameters number mismatch; {d} != {d}\n", .{ trait_1.params.len, trait_2.params.len });
            return error.TraitsParametersCountMismatch;
        }
        var nt = try Trait.init(allocator, trait_1.params.len);
        nt.id = trait_1.id;
        for (trait_1.params, 0..) |p, i| {
            nt.params[i] = (p + trait_2.params[i]) / 2.0;
        }
        return nt;
    }

    /// Frees the Trait's parameters and the Trait itself.
    pub fn deinit(self: *const Trait, allocator: std.mem.Allocator) void {
        allocator.free(self.params);
        allocator.destroy(self);
    }

    /// Returns whether the two Traits have the same id and parameters.
    pub fn isEql(self: *const Trait, t: *const Trait) bool {
        if (self.params.len != t.params.len or self.id != t.id) {
            return false;
        }
        return std.mem.eql(f64, self.params, t.params);
    }

    /// Perturbs each of the Trait's parameters by a random amount of up to `mutation_power` in either direction,
    /// keeping it at or above 0. A parameter is skipped when a random draw is at or below `param_mutate_prob`.
    pub fn mutate(self: *const Trait, rand: std.Random, mutation_power: f64, param_mutate_prob: f64) void {
        for (self.params) |*p| {
            if (rand.float(f64) > param_mutate_prob) {
                p.* += @as(f64, @floatFromInt(math.randSign(i32, rand))) * rand.float(f64) * mutation_power;
                if (p.* < 0) p.* = 0;
            }
        }
    }

    /// Writes the Trait's id and parameters, as `Trait #id ( p1 p2 ... )`.
    pub fn format(self: Trait, writer: *std.Io.Writer) !void {
        try writer.print("Trait #{any} (", .{self.id});
        for (self.params) |p| {
            try writer.print(" {d}", .{p});
        }
        return writer.print(" )", .{});
    }
};

test "Trait.initTraitAvg" {
    const allocator = std.testing.allocator;
    var t1 = try Trait.init(allocator, num_trait_params);
    defer t1.deinit(allocator);
    for (t1.params, 0..) |_, i| {
        t1.params[i] = @floatFromInt(i + 1);
    }
    var t2 = try Trait.init(allocator, num_trait_params);
    defer t2.deinit(allocator);
    for (t2.params, 0..) |_, i| {
        t2.params[i] = @floatFromInt(i + 2);
    }

    var new_trait = try Trait.initTraitAvg(allocator, t1, t2);
    defer new_trait.deinit(allocator);
    for (new_trait.params, 0..) |p, i| {
        const expected = (t1.params[i] + t2.params[i]) / 2.0;
        try std.testing.expectEqual(expected, p);
    }
}

test "Trait.initCopy" {
    const allocator = std.testing.allocator;
    var t1 = try Trait.init(allocator, num_trait_params);
    defer t1.deinit(allocator);
    t1.id = 1;
    for (t1.params, 0..) |_, i| {
        t1.params[i] = @floatFromInt(i + 1);
    }
    var t2 = try Trait.initCopy(allocator, t1);
    defer t2.deinit(allocator);
    try std.testing.expect(t1.id == t2.id);
    for (t2.params, 0..) |p, i| {
        try std.testing.expectEqual(t1.params[i], p);
    }
}

test {
    std.testing.refAllDecls(@This());
}
