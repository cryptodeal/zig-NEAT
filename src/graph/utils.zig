const std = @import("std");

/// Returns the type of a map from vertex ids to indices (a string map for string ids).
pub fn IdxMapType(comptime IdType: type) type {
    return if (IdType == []const u8) std.StringHashMapUnmanaged(usize) else std.AutoHashMapUnmanaged(IdType, usize);
}

/// Compares two vertex ids (by contents for string ids).
pub fn idEql(comptime IdType: type, a: IdType, b: IdType) bool {
    return if (IdType == []const u8) std.mem.eql(u8, a, b) else a == b;
}

/// Returns the "infinite" weight of `WeightType`: infinity for floats, and the bits of f32 or f64 infinity for 32-bit
/// or 64-bit integers.
pub inline fn getInfValue(comptime WeightType: type) WeightType {
    const inf_u32: u32 = @bitCast(std.math.inf(f32));
    const inf_u64: u64 = @bitCast(std.math.inf(f64));
    return switch (WeightType) {
        f16, f32, f64 => |T| std.math.inf(T),
        i32 => @intCast(inf_u32),
        u32 => inf_u32,
        i64 => @intCast(inf_u64),
        u64 => inf_u64,
        else => |T| @compileError("Unsupported type for WeightType: " ++ @typeName(T)),
    };
}

test getInfValue {
    const types = [_]type{ f16, f32, f64 } ++ .{ i32, i64 } ++ .{ u32, u64 };
    inline for (types) |T| {
        _ = getInfValue(T); // just test for compilation errors
    }
}
