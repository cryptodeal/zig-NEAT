const std = @import("std");

pub fn IdxMapType(comptime IdType: type) type {
    return if (IdType == []const u8) std.StringHashMapUnmanaged(usize) else std.AutoHashMapUnmanaged(IdType, usize);
}

/// Compares two vertex ids (by contents for string ids).
pub fn idEql(comptime IdType: type, a: IdType, b: IdType) bool {
    return if (IdType == []const u8) std.mem.eql(u8, a, b) else a == b;
}

pub inline fn getInfValue(comptime WeightType: type) WeightType {
    comptime {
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
}

test getInfValue {
    comptime {
        const types = [_]type{ f16, f32, f64 } ++ .{ i32, i64 } ++ .{ u32, u64 };
        for (types) |T| {
            _ = getInfValue(T); // just test for compilation errors
        }
    }
}
