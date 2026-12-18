const std = @import("std");
const env = @import("environment.zig");

const Point = env.Point;

/// The result of one maze agent's simulation, recorded for later analysis.
pub const AgentRecord = struct {
    /// The ID of the Agent: its number among the agents evaluated in the trial.
    agent_id: usize = undefined,
    /// The Agent's X position at the end of the simulation.
    x: f64 = undefined,
    /// The Agent's Y position at the end of the simulation.
    y: f64 = undefined,
    /// The fitness of the Agent.
    fitness: f64 = undefined,
    /// Whether the Agent reached the maze exit.
    got_exit: bool = false,
    /// The population generation in which the Agent was evaluated.
    generation: usize = undefined,
    /// The novelty score of the Agent.
    novelty: f64 = undefined,

    /// The ID of the Species the Agent belongs to.
    species_id: usize = undefined,
    /// The age of the Agent's Species when the record was made.
    species_age: usize = undefined,

    /// Allocates an AgentRecord with undefined values. The caller owns it.
    pub fn init(allocator: std.mem.Allocator) !*AgentRecord {
        const self = try allocator.create(AgentRecord);
        self.* = .{};
        return self;
    }

    /// Frees the AgentRecord.
    pub fn deinit(self: *const AgentRecord, allocator: std.mem.Allocator) void {
        allocator.destroy(self);
    }
};

fn readIntLittleAny(stream: anytype, comptime T: type) !T {
    const BiggerInt = @Int(@typeInfo(T).int.signedness, 8 * @as(usize, ((@bitSizeOf(T) + 7)) / 8));
    return @as(T, @truncate(try stream.readIntLittle(BiggerInt)));
}

/// The records of the maze agents evaluated in a trial, and the path of the agent that solved the maze.
pub const RecordStore = struct {
    /// The records of the evaluated agents, owned by the RecordStore.
    records: std.ArrayList(*AgentRecord),
    /// The points of the solver agent's path, owned by the RecordStore.
    solver_path_points: std.ArrayList(*Point),

    /// Allocates an empty RecordStore. The caller owns it.
    pub fn init(allocator: std.mem.Allocator) !*RecordStore {
        const self = try allocator.create(RecordStore);
        self.* = .{
            .records = .empty,
            .solver_path_points = .empty,
        };
        return self;
    }

    /// Frees every record and path point, the lists and the RecordStore itself.
    pub fn deinit(self: *RecordStore, allocator: std.mem.Allocator) void {
        for (self.records.items) |item| {
            item.deinit(allocator);
        }
        self.records.deinit(allocator);
        for (self.solver_path_points.items) |item| {
            item.deinit(allocator);
        }
        self.solver_path_points.deinit(allocator);
        allocator.destroy(self);
    }

    /// Writes the records, then the solver path points, to `writer` in a little-endian binary format: each list starts
    /// with its length as a u64, and each value is written as 8 bytes (1 byte for `got_exit`).
    pub fn write(self: *RecordStore, writer: *std.Io.Writer) !void {
        // write records
        try writer.writeInt(u64, self.records.items.len, .little);
        for (self.records.items) |item| {
            try writer.writeInt(u64, item.agent_id, .little);
            try writer.writeInt(u64, @bitCast(item.x), .little);
            try writer.writeInt(u64, @bitCast(item.y), .little);
            try writer.writeInt(u64, @bitCast(item.fitness), .little);
            try writer.writeByte(@intFromBool(item.got_exit));
            try writer.writeInt(u64, item.generation, .little);
            try writer.writeInt(u64, @bitCast(item.novelty), .little);
            try writer.writeInt(u64, item.species_id, .little);
            try writer.writeInt(u64, item.species_age, .little);
        }
        // write solver path points
        try writer.writeInt(u64, self.solver_path_points.items.len, .little);
        for (self.solver_path_points.items) |item| {
            try writer.writeInt(u64, @bitCast(item.x), .little);
            try writer.writeInt(u64, @bitCast(item.y), .little);
        }
    }

    /// Reads a RecordStore written by `write` from `reader`. The caller owns it.
    pub fn read(allocator: std.mem.Allocator, reader: *std.Io.Reader) !*RecordStore {
        const new_store = try allocator.create(RecordStore);

        // read AgentRecords into ArrayList
        const records_len = std.mem.readInt(u64, &(try reader.take(@sizeOf(u64)))[0..@sizeOf(u64)].*, .little);
        var records: std.ArrayList(*AgentRecord) = try .initCapacity(allocator, records_len);
        var i: usize = 0;
        while (i < records_len) : (i += 1) {
            var record = try AgentRecord.init(allocator);
            record.agent_id = std.mem.readInt(u64, &(try reader.take(@sizeOf(u64)))[0..@sizeOf(u64)].*, .little);
            record.x = @as(f64, @bitCast(std.mem.readInt(u64, &(try reader.take(@sizeOf(u64)))[0..@sizeOf(u64)].*, .little)));
            record.y = @as(f64, @bitCast(std.mem.readInt(u64, &(try reader.take(@sizeOf(u64)))[0..@sizeOf(u64)].*, .little)));
            record.fitness = @as(f64, @bitCast(std.mem.readInt(u64, &(try reader.take(@sizeOf(u64)))[0..@sizeOf(u64)].*, .little)));
            record.got_exit = (try reader.take(1))[0] != 0;
            record.generation = std.mem.readInt(u64, &(try reader.take(@sizeOf(u64)))[0..@sizeOf(u64)].*, .little);
            record.novelty = @as(f64, @bitCast(std.mem.readInt(u64, &(try reader.take(@sizeOf(u64)))[0..@sizeOf(u64)].*, .little)));
            record.species_id = std.mem.readInt(u64, &(try reader.take(@sizeOf(u64)))[0..@sizeOf(u64)].*, .little);
            record.species_age = std.mem.readInt(u64, &(try reader.take(@sizeOf(u64)))[0..@sizeOf(u64)].*, .little);
            records.appendAssumeCapacity(record);
        }
        const points_len = std.mem.readInt(u64, &(try reader.take(@sizeOf(u64)))[0..@sizeOf(u64)].*, .little);
        var solver_path_points: std.ArrayList(*Point) = try .initCapacity(allocator, points_len);
        i = 0;
        while (i < points_len) : (i += 1) {
            const x = @as(f64, @bitCast(std.mem.readInt(u64, &(try reader.take(@sizeOf(u64)))[0..@sizeOf(u64)].*, .little)));
            const y = @as(f64, @bitCast(std.mem.readInt(u64, &(try reader.take(@sizeOf(u64)))[0..@sizeOf(u64)].*, .little)));
            const point = try Point.initCoords(allocator, x, y);
            solver_path_points.appendAssumeCapacity(point);
        }
        new_store.* = .{
            .records = records,
            .solver_path_points = solver_path_points,
        };
        return new_store;
    }
};

test "RecordStore write then read" {
    const allocator = std.testing.allocator;
    var rs = try RecordStore.init(allocator);
    defer rs.deinit(allocator);

    var r1 = try AgentRecord.init(allocator);
    r1.agent_id = 0;
    r1.x = 1;
    r1.y = 2;
    r1.fitness = 4;
    r1.generation = 1;
    r1.novelty = 0;
    r1.species_id = 1;
    r1.species_age = 1;
    try rs.records.append(allocator, r1);

    var r2 = try AgentRecord.init(allocator);
    r2.agent_id = 1;
    r2.x = 10;
    r2.y = 20;
    r2.fitness = 40;
    r2.generation = 1;
    r2.novelty = 0;
    r2.species_id = 1;
    r2.species_age = 1;
    try rs.records.append(allocator, r2);

    var r3 = try AgentRecord.init(allocator);
    r3.agent_id = 2;
    r3.x = 11;
    r3.y = 21;
    r3.fitness = 41;
    r3.generation = 1;
    r3.novelty = 0;
    r3.species_id = 1;
    r3.species_age = 1;
    try rs.records.append(allocator, r3);

    var r4 = try AgentRecord.init(allocator);
    r4.agent_id = 3;
    r4.x = 12;
    r4.y = 22;
    r4.fitness = 42;
    r4.generation = 1;
    r4.novelty = 0;
    r4.species_id = 1;
    r4.species_age = 1;
    try rs.records.append(allocator, r4);

    const pt1 = try Point.initCoords(allocator, 0, 1);
    try rs.solver_path_points.append(allocator, pt1);

    const pt2 = try Point.initCoords(allocator, 2, 3);
    try rs.solver_path_points.append(allocator, pt2);

    const pt3 = try Point.initCoords(allocator, 4, 5);
    try rs.solver_path_points.append(allocator, pt3);

    var og_bytes: std.ArrayList(u8) = .empty;
    defer og_bytes.deinit(allocator);

    // write to arraylist

    var aw: std.Io.Writer.Allocating = .fromArrayList(allocator, &og_bytes);
    try rs.write(&aw.writer);
    og_bytes = aw.toArrayList();

    // init RecordStore from binary data stream
    var stream: std.Io.Reader = .fixed(og_bytes.items);
    var new_res = try RecordStore.read(allocator, &stream);
    defer new_res.deinit(allocator);

    // check that the read values are the same as the written values
    var new_bytes: std.ArrayList(u8) = .empty;
    defer new_bytes.deinit(allocator);
    var nw: std.Io.Writer.Allocating = .fromArrayList(allocator, &new_bytes);
    try new_res.write(&nw.writer);
    new_bytes = nw.toArrayList();

    try std.testing.expectEqualSlices(u8, og_bytes.items, new_bytes.items);
}
