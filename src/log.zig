//! Leveled logger (`debug`, `info`, `warn`, `err` and `init`), implemented on top of `std.log`.
//!
//! The logger is initialized with a `Level` value, never a string:
//!
//! ```zig
//! const neat_log = @import("zigNEAT").log;
//! neat_log.init(.debug);
//! neat_log.info("generation {d}", .{gen});
//! ```
//!
//! The level names (`debug`, `info`, `warn`, `error`) are only read where text comes in: option files
//! (`Options.log_level`) and command lines (`Level.parse`, which zig-args uses for `Level` fields).
//!
//! Messages are filtered at runtime by the current `Level` (set with `init` or by loading `Options`), and are then
//! handed to `std.options.logFn` with the `.neat` scope. Applications can therefore format or redirect zig-NEAT's
//! output by overriding `std_options.logFn` in their root module.
//!
//! The runtime level is the only filter: `std.options.log_level` (which defaults to `.info` outside Debug builds) does
//! not drop zig-NEAT debug messages, so `log_level debug` behaves the same in every build mode.
//!
//! Nothing is printed while running tests (`builtin.is_test`).
const std = @import("std");
const builtin = @import("builtin");

/// The `std.log` scope used for all zig-NEAT log messages.
pub const scope = .neat;

/// The logger output level, named `debug`, `info`, `warn` or `error` in option files and on command lines.
pub const Level = enum {
    /// Output all messages.
    debug,
    /// Output messages with Info level and up.
    info,
    /// Output messages with Warn level and up.
    warn,
    /// Output only messages with Error level (named `error` in options and on the command line).
    err,

    /// Returns the equivalent `std.log.Level`.
    pub fn toStd(self: Level) std.log.Level {
        return switch (self) {
            .debug => .debug,
            .info => .info,
            .warn => .warn,
            .err => .err,
        };
    }

    /// Returns the name of this level (`debug`, `info`, `warn` or `error`).
    pub fn name(self: Level) []const u8 {
        return switch (self) {
            .err => "error",
            else => @tagName(self),
        };
    }

    /// Parses a level from its name (`debug`, `info`, `warn` or `error`), as found in option files and on command
    /// lines. zig-args calls it to parse `Level` command line options.
    pub fn parse(level_name: []const u8) error{UnsupportedLogLevel}!Level {
        const trimmed = std.mem.trim(u8, level_name, " \t\r\n");
        inline for (comptime std.enums.values(Level)) |level| {
            if (std.mem.eql(u8, trimmed, level.name())) return level;
        }
        return error.UnsupportedLogLevel;
    }

    /// Returns true if a message of `target` level is output when the logger is set to `self`.
    pub fn accepts(self: Level, target: Level) bool {
        return @backingInt(target) >= @backingInt(self);
    }

    /// Parses the level from its name in JSON options.
    pub fn jsonParse(allocator: std.mem.Allocator, source: anytype, _: std.json.ParseOptions) !Level {
        // parse the name without keeping an allocation (Options are parsed with a leaky allocator)
        const token = try source.nextAlloc(allocator, .alloc_if_needed);
        return switch (token) {
            .string => |level_name| parse(level_name) catch error.InvalidEnumTag,
            .allocated_string => |level_name| blk: {
                defer allocator.free(level_name);
                break :blk parse(level_name) catch error.InvalidEnumTag;
            },
            else => error.UnexpectedToken,
        };
    }

    /// Parses the level from its name in a JSON value.
    pub fn jsonParseFromValue(_: std.mem.Allocator, source: std.json.Value, _: std.json.ParseOptions) !Level {
        return switch (source) {
            .string => |level_name| parse(level_name) catch error.InvalidEnumTag,
            else => error.UnexpectedToken,
        };
    }

    /// Writes the level as its name.
    pub fn jsonStringify(self: Level, jws: anytype) !void {
        try jws.write(self.name());
    }
};

/// The default logger level (`Options.log_level` defaults to the same value).
pub const default_level: Level = .info;

/// The current logger level; atomic so that parallel epoch executors and parallel
/// evaluators may log while another thread changes the level.
var current_level: std.atomic.Value(u8) = .init(@as(u8, @backingInt(default_level)));

/// Initializes the logger with the given output level. It can be called again at any time to change the level. Loading
/// `Options` also calls it with `Options.log_level`.
pub fn init(level: Level) void {
    current_level.store(@as(u8, @backingInt(level)), .monotonic);
}

/// Returns the current logger level.
pub fn currentLevel() Level {
    return @fromBackingInt(@intCast(current_level.load(.monotonic)));
}

/// True while running tests. Kept runtime-known (not `const`) on purpose, so that log
/// calls are still semantically analyzed in tests and format string errors are caught.
var silenced: bool = builtin.is_test;

/// Returns true if messages of the given level are currently output. Always false in tests. Use it to skip building
/// expensive log messages.
pub fn enabled(level: Level) bool {
    if (silenced) return false;
    return currentLevel().accepts(level);
}

inline fn output(comptime level: Level, comptime format: []const u8, args: anytype) void {
    if (!enabled(level)) return;
    std.options.logFn(comptime level.toStd(), scope, format, args);
}

/// Outputs a message with Debug level.
pub fn debug(comptime format: []const u8, args: anytype) void {
    output(.debug, format, args);
}

/// Outputs a message with Info level.
pub fn info(comptime format: []const u8, args: anytype) void {
    output(.info, format, args);
}

/// Outputs a message with Warn level.
pub fn warn(comptime format: []const u8, args: anytype) void {
    output(.warn, format, args);
}

/// Outputs a message with Error level.
pub fn err(comptime format: []const u8, args: anytype) void {
    @branchHint(.cold);
    output(.err, format, args);
}

test "init sets the level" {
    defer init(default_level);
    for (std.enums.values(Level)) |level| {
        init(level);
        try std.testing.expectEqual(level, currentLevel());
    }
}

test "Level.parse accepts the level names" {
    const cases = [_]struct { []const u8, Level }{
        .{ "debug", .debug },
        .{ "info", .info },
        .{ "warn", .warn },
        .{ "error", .err },
        .{ " warn\n", .warn },
    };
    for (cases) |c| {
        try std.testing.expectEqual(c[1], try Level.parse(c[0]));
    }
    try std.testing.expectError(error.UnsupportedLogLevel, Level.parse("verbose"));
    try std.testing.expectError(error.UnsupportedLogLevel, Level.parse(""));
    try std.testing.expectError(error.UnsupportedLogLevel, Level.parse("err"));
}

test "Level.accepts outputs the level and the ones above it" {
    // debug accepts everything
    try std.testing.expect(Level.debug.accepts(.debug));
    try std.testing.expect(Level.debug.accepts(.info));
    try std.testing.expect(Level.debug.accepts(.warn));
    try std.testing.expect(Level.debug.accepts(.err));
    // info accepts info and up
    try std.testing.expect(!Level.info.accepts(.debug));
    try std.testing.expect(Level.info.accepts(.info));
    try std.testing.expect(Level.info.accepts(.warn));
    try std.testing.expect(Level.info.accepts(.err));
    // warn accepts warn and error
    try std.testing.expect(!Level.warn.accepts(.debug));
    try std.testing.expect(!Level.warn.accepts(.info));
    try std.testing.expect(Level.warn.accepts(.warn));
    try std.testing.expect(Level.warn.accepts(.err));
    // error accepts only error
    try std.testing.expect(!Level.err.accepts(.debug));
    try std.testing.expect(!Level.err.accepts(.info));
    try std.testing.expect(!Level.err.accepts(.warn));
    try std.testing.expect(Level.err.accepts(.err));
}

test "logger is silent in tests" {
    defer init(default_level);
    init(.debug);
    try std.testing.expect(!enabled(.debug));
    try std.testing.expect(!enabled(.err));
    // must not print (an `err` log would fail the test runner)
    debug("debug {d}", .{1});
    info("info {d}", .{2});
    warn("warn {d}", .{3});
    err("error {d}", .{4});
}

test "Level converts to std.log.Level" {
    try std.testing.expectEqual(std.log.Level.debug, Level.debug.toStd());
    try std.testing.expectEqual(std.log.Level.info, Level.info.toStd());
    try std.testing.expectEqual(std.log.Level.warn, Level.warn.toStd());
    try std.testing.expectEqual(std.log.Level.err, Level.err.toStd());
    try std.testing.expectEqualStrings("error", Level.err.name());
}

test "Level JSON uses the level names" {
    const allocator = std.testing.allocator;
    const parsed = try std.json.parseFromSlice(struct { log_level: Level }, allocator, "{\"log_level\":\"error\"}", .{});
    defer parsed.deinit();
    try std.testing.expectEqual(Level.err, parsed.value.log_level);
    try std.testing.expectError(error.InvalidEnumTag, std.json.parseFromSlice(Level, allocator, "\"err\"", .{}));
    const out = try std.json.Stringify.valueAlloc(allocator, Level.err, .{});
    defer allocator.free(out);
    try std.testing.expectEqualStrings("\"error\"", out);
}
