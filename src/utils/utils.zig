const std = @import("std");

/// Given relative path from CWD, returns a writable file handle.
/// Caller is responsible for closing the file handle.
pub fn getWritableFile(io: std.Io, path: []const u8) !std.Io.File {
    const dir_path = std.fs.path.dirname(path);
    const file_name = std.fs.path.basename(path);
    if (dir_path) |dp| {
        var file_dir: std.Io.Dir = try std.Io.Dir.cwd().createDirPathOpen(io, dp, .{});
        defer file_dir.close(io);
        return file_dir.createFile(io, file_name, .{});
    } else return std.Io.Dir.cwd().createFile(io, file_name, .{});
}

/// Given relative path from CWD, returns a writable file handle.
/// Caller is responsible for closing the file handle.
pub fn getReadableFile(io: std.Io, path: []const u8) !std.Io.File {
    const dir_path = std.fs.path.dirname(path);
    const file_name = std.fs.path.basename(path);
    if (dir_path) |dp| {
        var file_dir: std.Io.Dir = try std.Io.Dir.cwd().createDirPathOpen(io, dp, .{});
        defer file_dir.close(io);
        return file_dir.openFile(io, file_name, .{});
    } else return std.Io.Dir.cwd().openFile(io, file_name, .{});
}

/// Given relative path from CWD, reads entire file into buffer. Caller is responsible for
/// freeing allocated memory of returned buffer.
pub fn readFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8) ![]u8 {
    const dir_path = std.fs.path.dirname(path);
    const file_name = std.fs.path.basename(path);
    if (dir_path) |dp| {
        var dir: std.Io.Dir = try std.Io.Dir.cwd().createDirPathOpen(io, dp, .{});
        defer dir.close(io);
        return dir.readFileAlloc(io, file_name, allocator, .unlimited);
    } else return std.Io.Dir.cwd().readFileAlloc(io, file_name, allocator, .unlimited);
}
