const std = @import("std");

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

    const docs = b.step("docs", "Generate the zigNEAT API documentation in zig-out/docs/api");
    const docs_object = b.addObject(.{ .name = "zigNEAT", .root_module = mod });
    const install_docs = b.addInstallDirectory(.{
        .source_dir = docs_object.getEmittedDocs(),
        .install_dir = .prefix,
        .install_subdir = "web/docs",
    });
    docs.dependOn(&install_docs.step);
}
