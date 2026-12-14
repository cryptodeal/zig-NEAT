//! Wraps `std.log` to provide granular control of logging output.
const builtin = @import("builtin");
const std = @import("std");

pub fn customLog(
    comptime level: std.log.Level,
    comptime scope: @TypeOf(.EnumLiteral),
    comptime format: []const u8,
    args: anytype,
) void {
    // logging to `stderr` from tests causes test to not exit cleanly regardless of test outcome
    if (builtin.is_test) return;
    std.log.defaultLog(level, scope, "[" ++ level.asText() ++ "] " ++ format ++ "\n", args) catch {};
}

/// output messages with `std.log.Level.debug` and up
pub fn debug(comptime msg: []const u8, args: anytype, src: ?std.builtin.SourceLocation) void {
    if (src) |s| {
        std.log.debug("({s}:{d}) " ++ msg, .{ s.file, src.line } ++ args);
    } else {
        std.log.debug(msg, args);
    }
}

/// output messages with `std.log.Level.err` and up
pub fn err(comptime msg: []const u8, args: anytype, src: ?std.builtin.SourceLocation) void {
    if (src) |s| {
        std.log.debug("({s}:{d}) " ++ msg, .{ s.file, src.line } ++ args);
    } else {
        std.log.debug(msg, args);
    }
}

/// output messages with `std.log.Level.info` and up
pub fn info(comptime msg: []const u8, args: anytype, src: ?std.builtin.SourceLocation) void {
    if (src) |s| {
        std.log.debug("({s}:{d}) " ++ msg, .{ s.file, src.line } ++ args);
    } else {
        std.log.debug(msg, args);
    }
}

/// output messages with `std.log.Level.warn` and up
pub fn warn(comptime msg: []const u8, args: anytype, src: ?std.builtin.SourceLocation) void {
    if (src) |s| {
        std.log.debug("({s}:{d}) " ++ msg, .{ s.file, src.line } ++ args);
    } else {
        std.log.debug(msg, args);
    }
}
