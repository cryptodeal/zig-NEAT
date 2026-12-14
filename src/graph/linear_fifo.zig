const std = @import("std");

pub fn LinearFifo(comptime T: type) type {
    const autoalign = false;

    const powers_of_two = true;

    return struct {
        buf: []T,
        head: usize,
        count: usize,

        const Self = @This();

        pub const empty: Self = .{
            .buf = &.{},
            .head = 0,
            .count = 0,
        };

        pub fn deinit(self: Self, allocator: std.mem.Allocator) void {
            allocator.free(self.buf);
        }

        pub fn realign(self: *Self) void {
            if (self.buf.len - self.head >= self.count) {
                std.mem.copyForwards(T, self.buf[0..self.count], self.buf[self.head..][0..self.count]);
                self.head = 0;
            } else {
                var tmp: [std.heap.page_size_min / 2 / @sizeOf(T)]T = undefined;

                while (self.head != 0) {
                    const n = @min(self.head, tmp.len);
                    const m = self.buf.len - n;
                    @memcpy(tmp[0..n], self.buf[0..n]);
                    std.mem.copyForwards(T, self.buf[0..m], self.buf[n..][0..m]);
                    @memcpy(self.buf[m..][0..n], tmp[0..n]);
                    self.head -= n;
                }
            }
            { // set unused area to undefined
                const unused = std.mem.sliceAsBytes(self.buf[self.count..]);
                @memset(unused, undefined);
            }
        }

        /// Ensure that the buffer can fit at least `size` items
        pub fn ensureTotalCapacity(self: *Self, allocator: std.mem.Allocator, size: usize) !void {
            if (self.buf.len >= size) return;
            self.realign();
            const new_size = std.math.ceilPowerOfTwo(usize, size) catch return error.OutOfMemory;
            self.buf = try allocator.realloc(self.buf, new_size);
        }

        /// Makes sure at least `size` items are unused
        pub fn ensureUnusedCapacity(self: *Self, allocator: std.mem.Allocator, size: usize) error{OutOfMemory}!void {
            if (self.writableLength() >= size) return;

            return try self.ensureTotalCapacity(allocator, std.math.add(usize, self.count, size) catch return error.OutOfMemory);
        }

        /// Returns a writable slice from the 'read' end of the fifo
        fn readableSliceMut(self: Self, offset: usize) []T {
            if (offset > self.count) return &[_]T{};

            var start = self.head + offset;
            if (start >= self.buf.len) {
                start -= self.buf.len;
                return self.buf[start .. start + (self.count - offset)];
            } else {
                const end = @min(self.head + self.count, self.buf.len);
                return self.buf[start..end];
            }
        }

        /// Discard first `count` items in the fifo
        pub fn discard(self: *Self, count: usize) void {
            std.debug.assert(count <= self.count);
            { // set old range to undefined. Note: may be wrapped around
                const slice = self.readableSliceMut(0);
                if (slice.len >= count) {
                    const unused = std.mem.sliceAsBytes(slice[0..count]);
                    @memset(unused, undefined);
                } else {
                    const unused = std.mem.sliceAsBytes(slice[0..]);
                    @memset(unused, undefined);
                    const unused2 = std.mem.sliceAsBytes(self.readableSliceMut(slice.len)[0 .. count - slice.len]);
                    @memset(unused2, undefined);
                }
            }
            if (autoalign and self.count == count) {
                self.head = 0;
                self.count = 0;
            } else {
                var head = self.head + count;
                if (powers_of_two) {
                    // Note it is safe to do a wrapping subtract as
                    // bitwise & with all 1s is a noop
                    head &= self.buf.len -% 1;
                } else {
                    head %= self.buf.len;
                }
                self.head = head;
                self.count -= count;
            }
        }

        /// Read the next item from the fifo
        pub fn readItem(self: *Self) ?T {
            if (self.count == 0) return null;

            const c = self.buf[self.head];
            self.discard(1);
            return c;
        }

        /// Returns number of items available in fifo
        pub fn writableLength(self: Self) usize {
            return self.buf.len - self.count;
        }

        /// Update the tail location of the buffer (usually follows use of writable/writableWithSize)
        pub fn update(self: *Self, count: usize) void {
            std.debug.assert(self.count + count <= self.buf.len);
            self.count += count;
        }

        /// Write a single item to the fifo
        pub fn writeItem(self: *Self, allocator: std.mem.Allocator, item: T) !void {
            try self.ensureUnusedCapacity(allocator, 1);
            return self.writeItemAssumeCapacity(item);
        }

        pub fn writeItemAssumeCapacity(self: *Self, item: T) void {
            var tail = self.head + self.count;
            if (powers_of_two) {
                tail &= self.buf.len - 1;
            } else {
                tail %= self.buf.len;
            }
            self.buf[tail] = item;
            self.update(1);
        }
    };
}

test "LinearFifo(u8) discard(0) from empty buffer should not error on overflow" {
    var fifo: LinearFifo(u8) = .empty;
    defer fifo.deinit(std.testing.allocator);

    // If overflow is not explicitly allowed this will crash in debug / safe mode
    fifo.discard(0);
}

test LinearFifo {
    const allocator = std.testing.allocator;
    inline for ([_]type{ u1, u8, u16, u64 }) |T| {
        const FifoType = LinearFifo(T);
        var fifo: FifoType = .empty;
        defer fifo.deinit(allocator);

        {
            try fifo.writeItem(allocator, 1);
            try fifo.writeItem(allocator, 0);
            try fifo.writeItem(allocator, 1);
            try std.testing.expectEqual(@as(T, 1), fifo.readItem().?);
            try std.testing.expectEqual(@as(T, 0), fifo.readItem().?);
            try std.testing.expectEqual(@as(T, 1), fifo.readItem().?);
        }
    }
}
