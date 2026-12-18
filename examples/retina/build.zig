const std = @import("std");

/// Builds the example executable, with a `run` step that runs it and a `test` step that runs its tests.
pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const zigNEAT = b.dependency("zigNEAT", .{
        .target = target,
        .optimize = optimize,
    });
    const args = b.dependency("args", .{ .target = target, .optimize = optimize });

    const exe = b.addExecutable(.{
        .name = "retina_example",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "zigNEAT", .module = zigNEAT.module("zigNEAT") },
                .{ .name = "args", .module = args.module("args") },
            },
        }),
    });

    b.installArtifact(exe);

    const run_cmd = b.addRunArtifact(exe);

    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();

    const run_step = b.step("run", "Run the app");
    run_step.dependOn(&run_cmd.step);

    const mod_tests = b.addTest(.{
        .root_module = exe.root_module,
    });

    const run_mod_tests = b.addRunArtifact(mod_tests);

    const test_step = b.step("test", "Run tests");
    test_step.dependOn(&run_mod_tests.step);
}
