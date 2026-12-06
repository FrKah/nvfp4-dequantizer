const std = @import("std");
const reference = @import("reference.zig");
const NVFP4_dequantizer = @import("NVFP4_dequantizer");
const NVFP4Loader = NVFP4_dequantizer.NVFP4Loader;

const compressed_tensors_fixture_path: []const u8 = "tests/fixtures/tiny_nvfp4_compressed_tensors.safetensors";
const modelopt_fixture_path: []const u8 = "tests/fixtures/tiny_nvfp4_modelopt.safetensors";

fn computeExpectedValues(allocator: std.mem.Allocator, io: std.Io, file: std.Io.File) ![]f32 {
    var reader_buffer: [256]u8 = undefined;
    var header_loader: NVFP4Loader = try NVFP4Loader.init(allocator, io, file, &reader_buffer, 1);
    defer header_loader.deinit();
    return reference.decodeAllTensorsReference(allocator, io, file, header_loader.tensors_infos);
}

fn expectLoaderMatchesReference(fixture_path: []const u8) !void {
    const alloc: std.mem.Allocator = std.testing.allocator;
    const io: std.Io = std.testing.io;
    const file: std.Io.File = try std.Io.Dir.cwd().openFile(io, fixture_path, .{});
    defer file.close(io);
    const file_buffer = try alloc.alloc(u8, 2048);
    defer alloc.free(file_buffer);

    const expected_result: []f32 = try computeExpectedValues(alloc, io, file);
    defer alloc.free(expected_result);
    for ([_]usize{ 1, 2, 3, 8 }) |worker_count| {
        var loader = try NVFP4Loader.init(alloc, io, file, file_buffer, worker_count);
        defer loader.deinit();
        const interface = &loader.interface;
        const result_byte_slice: []u8 = try interface.allocRemaining(
            alloc,
            .unlimited,
        );
        defer alloc.free(result_byte_slice);
        const result: []align(1) const f32 = std.mem.bytesAsSlice(f32, result_byte_slice);
        try std.testing.expectEqual(expected_result.len, result.len);
        for (expected_result, result) |expected_value, value| {
            try std.testing.expectEqual(expected_value, value);
        }
    }
}

test "compressed-tensors fixture matches the reference" {
    try expectLoaderMatchesReference(compressed_tensors_fixture_path);
}

test "ModelOpt fixture matches the reference" {
    try expectLoaderMatchesReference(modelopt_fixture_path);
}
