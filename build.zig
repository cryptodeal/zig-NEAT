const std = @import("std");

/// Builds the zigNEAT module, its tests, the benchmarks and the API documentation.
pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const mod = b.addModule("zigNEAT", .{
        .root_source_file = b.path("src/zigNEAT.zig"),
        .target = target,
        .optimize = optimize,
    });

    const mod_tests = b.addTest(.{
        .root_module = mod,
    });

    const run_mod_tests = b.addRunArtifact(mod_tests);

    const test_step = b.step("test", "Run tests");
    test_step.dependOn(&run_mod_tests.step);

    // `zig build bench`: graph and Network benchmarks, always built with ReleaseFast
    const bench_mod = b.createModule(.{
        .root_source_file = b.path("src/zigNEAT.zig"),
        .target = target,
        .optimize = .ReleaseFast,
    });
    const bench_exe = b.addExecutable(.{
        .name = "graph_bench",
        .root_module = b.createModule(.{
            .root_source_file = b.path("bench/graph_bench.zig"),
            .target = target,
            .optimize = .ReleaseFast,
            .imports = &.{.{ .name = "zigNEAT", .module = bench_mod }},
        }),
    });
    const run_bench = b.addRunArtifact(bench_exe);
    const bench_step = b.step("bench", "Run the graph and Network benchmarks (ReleaseFast)");
    bench_step.dependOn(&run_bench.step);

    const docs = b.step("docs", "Generate the zigNEAT API documentation in zig-out/web/docs");
    const docs_object = b.addObject(.{ .name = "zigNEAT", .root_module = mod });
    const install_docs = b.addInstallDirectory(.{
        .source_dir = docs_object.getEmittedDocs(),
        .install_dir = .prefix,
        .install_subdir = "web/docs",
    });
    docs.dependOn(&install_docs.step);
}
