const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const library_module = b.addModule("NVFP4_dequantizer", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
    });

    const bench_exe = b.addExecutable(.{
        .name = "benchmark",
        .root_module = b.createModule(.{
            .root_source_file = b.path("benchmark/benchmark.zig"),
            .target = target,
            .optimize = .ReleaseFast,
            .imports = &.{
                .{ .name = "NVFP4_dequantizer", .module = library_module },
            },
        }),
    });

    b.installArtifact(bench_exe);

    const run_step = b.step("benchmark", "Run the benchmark");

    const run_bench = b.addRunArtifact(bench_exe);
    run_step.dependOn(&run_bench.step);

    run_bench.step.dependOn(b.getInstallStep());

    run_bench.addPassthruArgs();

    const unit_tests = b.addTest(.{
        .name = "unit_tests",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/root.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const run_unit_tests = b.addRunArtifact(unit_tests);
    const integration_test = b.addTest(.{
        .name = "integration_test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/integration_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "NVFP4_dequantizer", .module = library_module },
            },
        }),
    });
    const run_integration_test = b.addRunArtifact(integration_test);
    run_integration_test.setCwd(b.path("."));
    run_integration_test.addFileInput(b.path("tests/fixtures/tiny_nvfp4_compressed_tensors.safetensors"));
    run_integration_test.addFileInput(b.path("tests/fixtures/tiny_nvfp4_modelopt.safetensors"));
    const test_step = b.step("test", "Run unit and integration tests");
    test_step.dependOn(&run_unit_tests.step);
    test_step.dependOn(&run_integration_test.step);
}
