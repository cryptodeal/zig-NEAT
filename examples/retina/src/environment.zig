const std = @import("std");
const neat_log = @import("zigNEAT").log;

/// The side of the retina on which a VisualObject is a valid pattern.
pub const DetectionSide = enum {
    /// Valid to be detected only on the right side of the retina.
    right,
    /// Valid to be detected only on the left side of the retina.
    left,
    /// Valid to be detected on both sides of the retina.
    both,
};

/// The data set and evaluation settings of the modular retina experiment.
pub const Environment = struct {
    /// The data set of visual objects to classify, owned by the Environment.
    visual_objects: []*VisualObject,
    /// The number of pixels of each visual object.
    input_size: usize,

    /// Creates a new Retina Environment with a dataset of all possible Visual Object with specified
    /// number of inputs to be acquired from provided objects.
    pub fn init(allocator: std.mem.Allocator, data_set: []*VisualObject, input_size: usize) !*Environment {
        // check that provided visual objects has data points equal to the inputSize
        for (data_set) |o| {
            if (o.data.len != input_size) {
                neat_log.debug("all visual objects expected to have {d} data points, but found {d} at {f}\n", .{ input_size, o.data.len, o });
                return error.InvalidVisualObjectDataLength;
            }
        }
        const self: *Environment = try allocator.create(Environment);
        self.* = .{
            .visual_objects = data_set,
            .input_size = input_size,
        };
        return self;
    }

    /// Frees every visual object, the data set and the Environment itself.
    pub fn deinit(self: *const Environment, allocator: std.mem.Allocator) void {
        for (self.visual_objects) |o| o.deinit(allocator);
        allocator.free(self.visual_objects);
        allocator.destroy(self);
    }
};

/// A pattern of pixels shown to one side of the retina, with the side or sides on which it is valid.
pub const VisualObject = struct {
    /// The side or sides of the retina on which this pattern is valid.
    side: DetectionSide,
    /// The pattern's configuration string (see `init`).
    config: []const u8,

    /// The pixel values parsed from `config`, row by row, owned by the VisualObject.
    data: []f64, // the visual object is rectangular, it can be encoded as 1D array

    /// Allocates a VisualObject for `side` from `config`: rows of `o` (on) and `.` (off) pixels separated by spaces,
    /// one row per line. Returns `error.UnsupportedConfigurationCharacter` for any other pixel. The caller owns it.
    pub fn init(allocator: std.mem.Allocator, side: DetectionSide, config: []const u8) !*VisualObject {
        const self: *VisualObject = try allocator.create(VisualObject);
        // Setup visual object data multi-array from config string
        self.* = .{
            .side = side,
            .config = config,
            .data = try parseVisualObjectConfig(allocator, config),
        };
        return self;
    }

    /// Frees the VisualObject's data and the VisualObject itself.
    pub fn deinit(self: *const VisualObject, allocator: std.mem.Allocator) void {
        allocator.free(self.data);
        allocator.destroy(self);
    }

    /// Writes the detection side, then the config string on the next line.
    pub fn format(self: VisualObject, writer: *std.Io.Writer) !void {
        try writer.print("{s}\n{s}", .{ @tagName(self.side), self.config });
    }
};

/// The input value of a pixel that is ON: the -3/+3 encoding of the published retina experiments (Verbancsics &
/// Stanley 2011, Risi & Stanley 2012).
pub const on_value: f64 = 3.0;
/// The input value of a pixel that is OFF.
pub const off_value: f64 = -3.0;

/// Parses a config such as `"o .\n. o"` into the pixel values, row by row (`[on, off, off, on]`): `o` (on) is
/// `on_value` and `.` (off) is `off_value`. Returns `error.UnsupportedConfigurationCharacter` for any other pixel. The
/// caller owns the result.
fn parseVisualObjectConfig(allocator: std.mem.Allocator, config: []const u8) ![]f64 {
    var data: std.ArrayList(f64) = .empty;
    var new_line_iterator = std.mem.splitScalar(u8, config, '\n');
    while (new_line_iterator.next()) |line| {
        var chars_iterator = std.mem.splitScalar(u8, line, ' ');
        while (chars_iterator.next()) |char| {
            if (std.mem.eql(u8, char, "o")) {
                // pixel is ON
                try data.append(allocator, on_value);
            } else if (std.mem.eql(u8, char, ".")) {
                // pixel is OFF
                try data.append(allocator, off_value);
            } else {
                neat_log.debug("unsupported configuration character [{s}]\n", .{char});
                return error.UnsupportedConfigurationCharacter;
            }
        }
    }
    return data.toOwnedSlice(allocator);
}

test "parse VisualObject config" {
    const allocator = std.testing.allocator;

    inline for ([_]struct { config: []const u8, expected: [4]f64 }{
        .{ .config = ". o\n. o", .expected = [4]f64{ -3, 3, -3, 3 } },
        .{ .config = "o .\n. o", .expected = [4]f64{ 3, -3, -3, 3 } },
        .{ .config = "o .\n. .", .expected = [4]f64{ 3, -3, -3, -3 } },
        .{ .config = ". .\n. .", .expected = [4]f64{ -3, -3, -3, -3 } },
    }) |res| {
        const data = try parseVisualObjectConfig(allocator, res.config);
        defer allocator.free(data);
        try std.testing.expectEqualSlices(f64, &res.expected, data);
    }
}
