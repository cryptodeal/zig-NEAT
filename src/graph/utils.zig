const std = @import("std");

const LinearFifo = @import("linear_fifo.zig").LinearFifo;

pub fn IdxMapType(comptime IdType: type) type {
    return if (IdType == []const u8) std.StringHashMapUnmanaged(usize) else std.AutoHashMapUnmanaged(IdType, usize);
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

pub fn FifoQueue(comptime IdType: type, comptime Node: type) type {
    const ContainsMap = if (IdType == []const u8) std.StringHashMapUnmanaged(bool) else std.AutoHashMapUnmanaged(IdType, bool);

    return struct {
        queue: LinearFifo(*Node),
        map: ContainsMap,

        const Self = @This();
        pub fn init(allocator: std.mem.Allocator) !*Self {
            const self = try allocator.create(Self);
            self.* = .{
                .queue = .empty,
                .map = .empty,
            };
            return self;
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            self.map.deinit(allocator);
            self.queue.deinit(allocator);
            allocator.destroy(self);
        }

        pub fn count(self: *Self) usize {
            return self.queue.count;
        }

        pub fn contains(self: *Self, node: *Node) bool {
            return self.map.contains(node.id);
        }

        pub fn push(self: *Self, allocator: std.mem.Allocator, node: *Node) !void {
            if (self.map.contains(node.id)) {
                return;
            }
            try self.queue.writeItem(allocator, node);
            try self.map.put(allocator, node.id, true);
        }

        pub fn is_empty(self: *Self) bool {
            return self.queue.count == 0;
        }

        pub fn pop(self: *Self) ?*Node {
            const node = self.queue.readItem();
            if (node) |n| _ = self.map.remove(n.id);
            return node;
        }
    };
}
