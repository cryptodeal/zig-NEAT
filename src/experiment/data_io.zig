//! Helpers for zig-NEAT's binary experiment data format (the `.dat` file, see `Experiment.binary.write`). All numbers are
//! little-endian; floats are written as their IEEE 754 bits, so they are read back exactly. Values are read with
//! `readSliceAll`, which works with a reader of any buffer size.

const std = @import("std");

/// Writes a little-endian u64.
pub fn writeU64(writer: *std.Io.Writer, value: u64) std.Io.Writer.Error!void {
    try writer.writeInt(u64, value, .little);
}

/// Reads a little-endian integer of type `T`.
pub fn readInt(comptime T: type, reader: *std.Io.Reader) std.Io.Reader.Error!T {
    var bytes: [@divExact(@typeInfo(T).int.bits, 8)]u8 = undefined;
    try reader.readSliceAll(&bytes);
    return std.mem.readInt(T, &bytes, .little);
}

/// Reads a little-endian u64.
pub fn readU64(reader: *std.Io.Reader) std.Io.Reader.Error!u64 {
    return readInt(u64, reader);
}

/// Reads a u64 that must fit in a usize.
pub fn readUsize(reader: *std.Io.Reader) !usize {
    return std.math.cast(usize, try readU64(reader)) orelse error.MalformedExperimentData;
}

/// Writes a little-endian i64.
pub fn writeI64(writer: *std.Io.Writer, value: i64) std.Io.Writer.Error!void {
    try writer.writeInt(i64, value, .little);
}

/// Reads a little-endian i64.
pub fn readI64(reader: *std.Io.Reader) std.Io.Reader.Error!i64 {
    return readInt(i64, reader);
}

/// Writes an f64 as its IEEE 754 bits, little-endian.
pub fn writeF64(writer: *std.Io.Writer, value: f64) std.Io.Writer.Error!void {
    try writer.writeInt(u64, @bitCast(value), .little);
}

/// Reads an f64 written by `writeF64`.
pub fn readF64(reader: *std.Io.Reader) std.Io.Reader.Error!f64 {
    return @bitCast(try readInt(u64, reader));
}

/// Writes a bool as one byte, 0 or 1.
pub fn writeBool(writer: *std.Io.Writer, value: bool) std.Io.Writer.Error!void {
    try writer.writeByte(@intFromBool(value));
}

/// Reads a bool written by `writeBool`. Returns `error.MalformedExperimentData` for a byte other than 0 or 1.
pub fn readBool(reader: *std.Io.Reader) !bool {
    return switch (try readInt(u8, reader)) {
        0 => false,
        1 => true,
        else => error.MalformedExperimentData,
    };
}

/// Writes the length, then each value.
pub fn writeF64Slice(writer: *std.Io.Writer, values: []const f64) std.Io.Writer.Error!void {
    try writeU64(writer, values.len);
    for (values) |v| try writeF64(writer, v);
}

/// Reads a slice written by `writeF64Slice`; the caller owns it.
pub fn readF64Slice(allocator: std.mem.Allocator, reader: *std.Io.Reader) ![]f64 {
    const len = try readUsize(reader);
    if (len == 0) return &.{};
    const values = try allocator.alloc(f64, len);
    errdefer allocator.free(values);
    for (values) |*v| v.* = try readF64(reader);
    return values;
}

/// Writes the length, then the bytes.
pub fn writeBytes(writer: *std.Io.Writer, bytes: []const u8) std.Io.Writer.Error!void {
    try writeU64(writer, bytes.len);
    try writer.writeAll(bytes);
}

/// Reads bytes written by `writeBytes`; the caller owns them.
pub fn readBytes(allocator: std.mem.Allocator, reader: *std.Io.Reader) ![]u8 {
    const len = try readUsize(reader);
    return reader.readAllocAll(allocator, len);
}
