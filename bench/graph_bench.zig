//! Benchmarks for `zigNEAT.graph` and the `Network` functions built on it.
//!
//! Run from the repository root with `zig build bench` (always built with ReleaseFast).
//! For each benchmark it prints the mean time per iteration, the number of allocations
//! and bytes allocated in one iteration, and a digest of the results of the first iteration,
//! so that two runs (e.g. before and after a change) can be checked for identical results.

const std = @import("std");
const zig_neat = @import("zigNEAT");

const Genome = zig_neat.genetics.Genome;
const Network = zig_neat.network.Network;
const NNode = zig_neat.network.NNode;
const Graph = zig_neat.graph.Graph(i64, void, f64);

const genome_complex_path = "examples/performance/data/genome_complex";
const genome_simple_path = "examples/performance/data/genome_simple";

/// Wraps an allocator and counts the calls made through it.
const CountingAllocator = struct {
    child: std.mem.Allocator,
    allocs: u64 = 0,
    resizes: u64 = 0,
    frees: u64 = 0,
    bytes: u64 = 0,

    fn allocator(self: *CountingAllocator) std.mem.Allocator {
        return .{ .ptr = self, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }

    fn reset(self: *CountingAllocator) void {
        self.allocs = 0;
        self.resizes = 0;
        self.frees = 0;
        self.bytes = 0;
    }

    fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const self: *CountingAllocator = @ptrCast(@alignCast(ctx));
        self.allocs += 1;
        self.bytes += len;
        return self.child.rawAlloc(len, alignment, ret_addr);
    }

    fn resize(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *CountingAllocator = @ptrCast(@alignCast(ctx));
        self.resizes += 1;
        if (new_len > memory.len) self.bytes += new_len - memory.len;
        return self.child.rawResize(memory, alignment, new_len, ret_addr);
    }

    fn remap(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *CountingAllocator = @ptrCast(@alignCast(ctx));
        self.resizes += 1;
        if (new_len > memory.len) self.bytes += new_len - memory.len;
        return self.child.rawRemap(memory, alignment, new_len, ret_addr);
    }

    fn free(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        const self: *CountingAllocator = @ptrCast(@alignCast(ctx));
        self.frees += 1;
        self.child.rawFree(memory, alignment, ret_addr);
    }
};

/// Context shared by all benchmarks.
const Ctx = struct {
    io: std.Io,
    counting: *CountingAllocator,
    /// Set only during the first iteration of a benchmark; results are hashed into it.
    hasher: ?*std.hash.Wyhash = null,

    fn gpa(self: *Ctx) std.mem.Allocator {
        return self.counting.allocator();
    }

    fn hash(self: *Ctx, value: anytype) void {
        if (self.hasher) |h| h.update(std.mem.asBytes(&value));
    }
};

const GraphKind = enum {
    /// Random directed graph with cycles and positive integer weights in [1, 3].
    cyclic_positive,
    /// Random DAG with weights in [-2, 5] (negative edges, but no negative cycles).
    dag_mixed,
};

/// Builds a deterministic random graph with `n` nodes and about `degree` out edges per node.
fn buildGraph(allocator: std.mem.Allocator, n: usize, degree: usize, kind: GraphKind) !Graph {
    var prng = std.Random.DefaultPrng.init(0xC0FFEE + n);
    const rand = prng.random();
    var graph: Graph = .empty;
    errdefer graph.deinit(allocator);
    // ids are spread out (and not inserted in order) like NEAT node ids
    for (0..n) |i| {
        const src: i64 = @intCast(i * 7 + 1);
        for (0..degree) |_| {
            const j: usize = switch (kind) {
                .cyclic_positive => rand.uintLessThan(usize, n),
                .dag_mixed => if (i + 1 < n) i + 1 + rand.uintLessThan(usize, @min(n - i - 1, 64)) else continue,
            };
            if (j == i) continue;
            const w: f64 = switch (kind) {
                .cyclic_positive => @floatFromInt(rand.intRangeAtMost(i32, 1, 3)),
                .dag_mixed => @floatFromInt(rand.intRangeAtMost(i32, -2, 5)),
            };
            try graph.addEdge(allocator, src, {}, @intCast(j * 7 + 1), {}, w);
        }
    }
    return graph;
}

/// Returns the ids of the graph's vertices, sorted ascending (independent of the graph's layout).
fn sortedIds(allocator: std.mem.Allocator, graph: *Graph) ![]i64 {
    var ids: std.ArrayList(i64) = .empty;
    var it = graph.vertices.keyIterator();
    while (it.next()) |k| try ids.append(allocator, k.*);
    std.mem.sort(i64, ids.items, {}, std.sort.asc(i64));
    return ids.toOwnedSlice(allocator);
}

fn hashNodes(ctx: *Ctx, nodes: []const *Graph.Node) void {
    ctx.hash(nodes.len);
    for (nodes) |node| ctx.hash(node.id);
}

// ---------------------------------------------------------------------------------------------
// Graph benchmarks

const GraphBench = struct {
    n: usize,
    degree: usize,
    kind: GraphKind,
    graph: Graph = undefined,
    ids: []i64 = &.{},
    /// The source and target pairs used by the `between` and `allBetween` benchmarks.
    pairs: [][2]i64 = &.{},

    fn setup(self: *GraphBench, allocator: std.mem.Allocator) !void {
        self.graph = try buildGraph(allocator, self.n, self.degree, self.kind);
        self.ids = try sortedIds(allocator, &self.graph);
        var prng = std.Random.DefaultPrng.init(42);
        const rand = prng.random();
        const num_pairs = @min(self.ids.len * self.ids.len, 64);
        self.pairs = try allocator.alloc([2]i64, num_pairs);
        for (self.pairs) |*p| {
            p.* = .{ self.ids[rand.uintLessThan(usize, self.ids.len)], self.ids[rand.uintLessThan(usize, self.ids.len)] };
        }
    }

    fn teardown(self: *GraphBench, allocator: std.mem.Allocator) void {
        self.graph.deinit(allocator);
        allocator.free(self.ids);
        allocator.free(self.pairs);
    }
};

fn benchBuild(ctx: *Ctx, b: *GraphBench) !void {
    var graph = try buildGraph(ctx.gpa(), b.n, b.degree, b.kind);
    defer graph.deinit(ctx.gpa());
    ctx.hash(graph.N);
}

fn benchBfs(ctx: *Ctx, b: *GraphBench) !void {
    var res = try b.graph.bfs(ctx.gpa());
    defer res.deinit(ctx.gpa());
    hashNodes(ctx, res.items);
}

fn benchDfs(ctx: *Ctx, b: *GraphBench) !void {
    var res = try b.graph.dfs(ctx.gpa());
    defer res.deinit(ctx.gpa());
    hashNodes(ctx, res.items);
}

fn benchTopo(ctx: *Ctx, b: *GraphBench) !void {
    var res = try b.graph.topoSort(ctx.gpa());
    defer res.deinit(ctx.gpa());
    hashNodes(ctx, res.items);
}

fn benchTarjan(ctx: *Ctx, b: *GraphBench) !void {
    var res = try b.graph.tarjan(ctx.gpa());
    defer {
        for (res.items) |*scc| scc.deinit(ctx.gpa());
        res.deinit(ctx.gpa());
    }
    ctx.hash(res.items.len);
    for (res.items) |scc| hashNodes(ctx, scc.items);
}

fn hashShortest(ctx: *Ctx, b: *GraphBench, sp: anytype, reach_limit: f64) !void {
    if (ctx.hasher == null) return;
    for (b.ids) |id| {
        const w = sp.weightTo(id);
        ctx.hash(w);
        if (w < reach_limit) {
            var p = try sp.pathTo(ctx.gpa(), id);
            defer p.deinit(ctx.gpa());
            ctx.hash(p.weight);
            hashNodes(ctx, p.path.items);
        }
    }
}

fn benchDijkstra(ctx: *Ctx, b: *GraphBench) !void {
    var sp = try b.graph.dijkstraShortestPath(ctx.gpa(), b.ids[0]);
    defer sp.deinit(ctx.gpa());
    try hashShortest(ctx, b, sp, 1e9);
}

fn benchBellmanFord(ctx: *Ctx, b: *GraphBench) !void {
    var sp = try b.graph.bellmanFord(ctx.gpa(), b.ids[0]);
    defer sp.deinit(ctx.gpa());
    try hashShortest(ctx, b, sp, std.math.inf(f64));
}

fn benchMooreBellmanFord(ctx: *Ctx, b: *GraphBench) !void {
    var sp = try b.graph.mooreBellmanFord(ctx.gpa(), b.ids[0]);
    defer sp.deinit(ctx.gpa());
    try hashShortest(ctx, b, sp, std.math.inf(f64));
}

fn hashAllShortest(ctx: *Ctx, b: *GraphBench, paths: anytype, rand: std.Random) !void {
    if (ctx.hasher == null) return;
    for (b.ids) |src| for (b.ids) |dst| ctx.hash(paths.weight(src, dst));
    for (b.pairs) |p| {
        // unreachable pairs are skipped
        if (std.math.isInf(paths.weight(p[0], p[1])) and p[0] != p[1]) continue;
        var bt = try paths.between(ctx.gpa(), rand, p[0], p[1]);
        defer bt.deinit(ctx.gpa());
        ctx.hash(bt.weight);
        ctx.hash(bt.unique);
        if (bt.path) |path| hashNodes(ctx, path.items);
    }
}

fn benchFloydWarshall(ctx: *Ctx, b: *GraphBench) !void {
    var paths = try b.graph.floydWarshall(ctx.gpa());
    defer paths.deinit(ctx.gpa());
    var prng = std.Random.DefaultPrng.init(7);
    try hashAllShortest(ctx, b, paths, prng.random());
}

fn benchJohnson(ctx: *Ctx, b: *GraphBench) !void {
    var prng = std.Random.DefaultPrng.init(7);
    var paths = try b.graph.johnsonAllPaths(ctx.gpa(), prng.random());
    defer paths.deinit(ctx.gpa());
    try hashAllShortest(ctx, b, paths, prng.random());
}

/// Johnson once (untimed setup is not possible since the paths are what allBetween reads, so
/// this measures `allBetween` over all sample pairs on top of a precomputed all-pairs tree).
const AllBetweenBench = struct {
    inner: GraphBench,
    paths: *Graph.AllShortestPaths = undefined,

    fn setup(self: *AllBetweenBench, allocator: std.mem.Allocator) !void {
        try self.inner.setup(allocator);
        var prng = std.Random.DefaultPrng.init(7);
        self.paths = try self.inner.graph.johnsonAllPaths(allocator, prng.random());
    }

    fn teardown(self: *AllBetweenBench, allocator: std.mem.Allocator) void {
        self.paths.deinit(allocator);
        self.inner.teardown(allocator);
    }
};

fn benchAllBetween(ctx: *Ctx, b: *AllBetweenBench) !void {
    for (b.inner.pairs) |p| {
        var all = try b.paths.allBetween(ctx.gpa(), p[0], p[1]);
        defer all.deinit(ctx.gpa());
        ctx.hash(all.weight);
        if (all.paths) |ps| {
            ctx.hash(ps.items.len);
            for (ps.items) |path| hashNodes(ctx, path.items);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Network benchmarks

const NetBench = struct {
    /// The genome file to build the network from, or null for the modular test network.
    path: ?[]const u8,
    genome: ?*Genome = null,
    net: *Network = undefined,

    fn setup(self: *NetBench, allocator: std.mem.Allocator, io: std.Io) !void {
        if (self.path) |p| {
            self.genome = try Genome.neat.readFile(allocator, io, p);
            self.net = try self.genome.?.genesis(allocator, 0);
        } else {
            self.net = try buildModularNetwork(allocator);
        }
    }

    fn teardown(self: *NetBench, allocator: std.mem.Allocator) void {
        if (self.genome) |g| g.deinit(allocator) else self.net.deinit(allocator);
    }
};

/// Builds the Network graph the same way `Network.init`/`Network.initModular` do.
fn benchNetGraphBuild(ctx: *Ctx, b: *NetBench) !void {
    const allocator = ctx.gpa();
    var graph: Graph = .empty;
    defer graph.deinit(allocator);
    for (b.net.all_nodes) |node| {
        for (node.outgoing.items) |edge| {
            try graph.addEdge(allocator, edge.in_node.?.id, {}, edge.out_node.?.id, {}, edge.cxn_weight);
        }
    }
    for (b.net.control_nodes) |node| {
        for (node.incoming.items) |edge| {
            try graph.addEdge(allocator, edge.in_node.?.id, {}, edge.out_node.?.id, {}, edge.cxn_weight);
        }
        for (node.outgoing.items) |edge| {
            try graph.addEdge(allocator, edge.in_node.?.id, {}, edge.out_node.?.id, {}, edge.cxn_weight);
        }
    }
    ctx.hash(graph.N);
}

/// Full phenotype construction from the genome (includes `Network.init`); `genesis` also frees
/// the genome's previous phenotype, so this measures one build plus one teardown.
/// Invalidates `b.net`: use a `NetBench` of its own.
fn benchGenesis(ctx: *Ctx, b: *NetBench) !void {
    const net = try b.genome.?.genesis(ctx.gpa(), 1);
    ctx.hash(net.all_nodes.len);
}

fn benchMaxDepth(ctx: *Ctx, b: *NetBench) !void {
    var prng = std.Random.DefaultPrng.init(3);
    ctx.hash(try b.net.maxActivationDepth(ctx.gpa(), prng.random()));
}

fn benchMaxDepthCapped(ctx: *Ctx, b: *NetBench) !void {
    ctx.hash(try b.net.maxActivationDepthCapped(0));
}

fn benchMaxDepthModular(ctx: *Ctx, b: *NetBench) !void {
    var prng = std.Random.DefaultPrng.init(3);
    ctx.hash(try b.net.maxActivationDepthModular(ctx.gpa(), prng.random()));
}

fn benchPrintPaths(ctx: *Ctx, b: *NetBench) !void {
    var prng = std.Random.DefaultPrng.init(3);
    var aw: std.Io.Writer.Allocating = .init(ctx.gpa());
    defer aw.deinit();
    try zig_neat.network.printAllActivationDepthPaths(ctx.gpa(), prng.random(), b.net, &aw.writer);
    if (ctx.hasher) |h| h.update(aw.written());
}

/// Copy of the modular test network from `src/network/network.zig`.
fn buildModularNetwork(allocator: std.mem.Allocator) !*Network {
    var all_nodes = try allocator.alloc(*NNode, 8);
    all_nodes[0] = try NNode.init(allocator, 1, .input);
    all_nodes[1] = try NNode.init(allocator, 2, .input);
    all_nodes[2] = try NNode.init(allocator, 3, .bias);
    all_nodes[3] = try NNode.init(allocator, 4, .hidden);
    all_nodes[4] = try NNode.init(allocator, 5, .hidden);
    all_nodes[5] = try NNode.init(allocator, 7, .hidden);
    all_nodes[6] = try NNode.init(allocator, 8, .output);
    all_nodes[7] = try NNode.init(allocator, 9, .output);

    var control_nodes = try allocator.alloc(*NNode, 1);
    control_nodes[0] = try NNode.init(allocator, 6, .hidden);
    control_nodes[0].activation_type = .multiply_module;
    _ = try control_nodes[0].addIncoming(allocator, all_nodes[3], 1);
    _ = try control_nodes[0].addIncoming(allocator, all_nodes[4], 1);
    _ = try control_nodes[0].addOutgoing(allocator, all_nodes[5], 1);

    all_nodes[3].activation_type = .linear;
    _ = try all_nodes[3].connectFrom(allocator, all_nodes[0], 15);
    _ = try all_nodes[3].connectFrom(allocator, all_nodes[2], 10);
    all_nodes[4].activation_type = .linear;
    _ = try all_nodes[4].connectFrom(allocator, all_nodes[1], 5);
    _ = try all_nodes[4].connectFrom(allocator, all_nodes[2], 1);
    all_nodes[5].activation_type = .null;
    all_nodes[6].activation_type = .linear;
    _ = try all_nodes[6].connectFrom(allocator, all_nodes[5], 4.5);
    all_nodes[7].activation_type = .linear;
    _ = try all_nodes[7].connectFrom(allocator, all_nodes[5], 13);

    const in = try allocator.alloc(*NNode, 3);
    @memcpy(in, all_nodes[0..3]);
    const out = try allocator.alloc(*NNode, 2);
    @memcpy(out, all_nodes[6..8]);
    return Network.initModular(allocator, in, out, all_nodes, control_nodes, 0);
}

// ---------------------------------------------------------------------------------------------
// Runner

const time_budget_ns: i96 = 400 * std.time.ns_per_ms;
const max_iters: u64 = 100_000;

fn run(ctx: *Ctx, out: *std.Io.Writer, name: []const u8, state: anytype, comptime func: anytype) !void {
    var hasher = std.hash.Wyhash.init(0);
    // first iteration: digest the results
    ctx.hasher = &hasher;
    try func(ctx, state);
    ctx.hasher = null;
    // second iteration: count the allocations (without the digest's own)
    ctx.counting.reset();
    try func(ctx, state);
    const allocs = ctx.counting.allocs;
    const bytes = ctx.counting.bytes;

    var iters: u64 = 0;
    const start = std.Io.Timestamp.now(ctx.io, .awake);
    var elapsed: i96 = 0;
    while (iters < max_iters and (iters < 3 or elapsed < time_budget_ns)) {
        try func(ctx, state);
        iters += 1;
        elapsed = start.untilNow(ctx.io, .awake).nanoseconds;
    }
    const ns_per_iter = @as(f64, @floatFromInt(elapsed)) / @as(f64, @floatFromInt(iters));
    try out.print("| {s:<34} | {d:>12.1} | {d:>9} | {d:>11} | {x:0>16} |\n", .{ name, ns_per_iter / 1000.0, allocs, bytes, hasher.final() });
    try out.flush();
}

/// Runs the graph and Network benchmarks and prints a table of their time, allocations and digests.
pub fn main(init: std.process.Init) !void {
    var counting: CountingAllocator = .{ .child = std.heap.smp_allocator };
    var ctx: Ctx = .{ .io = init.io, .counting = &counting };
    const setup_alloc = std.heap.smp_allocator;

    var buf: [4096]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(init.io, &buf);
    const out = &stdout.interface;

    try out.print("| {s:<34} | {s:>12} | {s:>9} | {s:>11} | {s:<16} |\n", .{ "benchmark", "us/iter", "allocs", "bytes", "digest" });
    try out.print("|{s:-<36}|{s:->14}|{s:->11}|{s:->13}|{s:-<18}|\n", .{ "", "", "", "", "" });

    // Network benchmarks
    {
        var simple: NetBench = .{ .path = genome_simple_path };
        try simple.setup(setup_alloc, init.io);
        defer simple.teardown(setup_alloc);
        var complex: NetBench = .{ .path = genome_complex_path };
        try complex.setup(setup_alloc, init.io);
        defer complex.teardown(setup_alloc);
        var modular: NetBench = .{ .path = null };
        try modular.setup(setup_alloc, init.io);
        defer modular.teardown(setup_alloc);

        try run(&ctx, out, "net graph build simple", &simple, benchNetGraphBuild);
        try run(&ctx, out, "net graph build complex", &complex, benchNetGraphBuild);
        try run(&ctx, out, "net graph build modular", &modular, benchNetGraphBuild);
        try run(&ctx, out, "maxActivationDepth simple", &simple, benchMaxDepth);
        try run(&ctx, out, "maxActivationDepth complex", &complex, benchMaxDepth);
        try run(&ctx, out, "maxActivationDepth modular", &modular, benchMaxDepth);
        try run(&ctx, out, "maxActivationDepthCapped complex", &complex, benchMaxDepthCapped);
        try run(&ctx, out, "maxActivationDepthModular simple", &simple, benchMaxDepthModular);
        try run(&ctx, out, "maxActivationDepthModular complex", &complex, benchMaxDepthModular);
        try run(&ctx, out, "printAllActDepthPaths simple", &simple, benchPrintPaths);
        try run(&ctx, out, "printAllActDepthPaths complex", &complex, benchPrintPaths);
        try run(&ctx, out, "printAllActDepthPaths modular", &modular, benchPrintPaths);

        // the genome's phenotype is replaced on every iteration, so use a separate genome; the
        // first phenotype was allocated by `setup_alloc`, so it must be replaced once first
        var genesis: NetBench = .{ .path = genome_complex_path };
        try genesis.setup(setup_alloc, init.io);
        genesis.genome.?.phenotype.?.deinit(setup_alloc);
        genesis.genome.?.phenotype = null;
        defer genesis.genome.?.deinit(ctx.gpa());
        try run(&ctx, out, "genesis complex", &genesis, benchGenesis);
    }

    // Graph benchmarks
    inline for (.{ 50, 500, 5000 }) |n| {
        var cyc: GraphBench = .{ .n = n, .degree = 3, .kind = .cyclic_positive };
        try cyc.setup(setup_alloc);
        defer cyc.teardown(setup_alloc);
        var dag: GraphBench = .{ .n = n, .degree = 3, .kind = .dag_mixed };
        try dag.setup(setup_alloc);
        defer dag.teardown(setup_alloc);
        const p = std.fmt.comptimePrint("{d}", .{n});

        try run(&ctx, out, "build cyclic " ++ p, &cyc, benchBuild);
        try run(&ctx, out, "bfs cyclic " ++ p, &cyc, benchBfs);
        try run(&ctx, out, "dfs cyclic " ++ p, &cyc, benchDfs);
        try run(&ctx, out, "toposort dag " ++ p, &dag, benchTopo);
        try run(&ctx, out, "tarjan cyclic " ++ p, &cyc, benchTarjan);
        try run(&ctx, out, "dijkstra cyclic " ++ p, &cyc, benchDijkstra);
        try run(&ctx, out, "mooreBellmanFord dag " ++ p, &dag, benchMooreBellmanFord);
        try run(&ctx, out, "mooreBellmanFord cyclic " ++ p, &cyc, benchMooreBellmanFord);
        if (n <= 500) {
            try run(&ctx, out, "bellmanFord dag " ++ p, &dag, benchBellmanFord);
            try run(&ctx, out, "bellmanFord cyclic " ++ p, &cyc, benchBellmanFord);
            try run(&ctx, out, "floydWarshall cyclic " ++ p, &cyc, benchFloydWarshall);
            try run(&ctx, out, "johnson dag " ++ p, &dag, benchJohnson);
            try run(&ctx, out, "johnson cyclic " ++ p, &cyc, benchJohnson);
        }
    }
    inline for (.{ 50, 500 }) |n| {
        const p = std.fmt.comptimePrint("{d}", .{n});
        var ab_cyc: AllBetweenBench = .{ .inner = .{ .n = n, .degree = 3, .kind = .cyclic_positive } };
        try ab_cyc.setup(setup_alloc);
        defer ab_cyc.teardown(setup_alloc);
        try run(&ctx, out, "allBetween x64 cyclic " ++ p, &ab_cyc, benchAllBetween);
        var ab_dag: AllBetweenBench = .{ .inner = .{ .n = n, .degree = 3, .kind = .dag_mixed } };
        try ab_dag.setup(setup_alloc);
        defer ab_dag.teardown(setup_alloc);
        try run(&ctx, out, "allBetween x64 dag " ++ p, &ab_dag, benchAllBetween);
    }
}
