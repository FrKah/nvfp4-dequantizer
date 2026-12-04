const std = @import("std");
const reference = @import("reference.zig");
const NVFP4_dequantizer = @import("NVFP4_dequantizer");
const NVFP4Loader = NVFP4_dequantizer.NVFP4Loader;
const NVFP4TensorInfo = NVFP4_dequantizer.NVFP4TensorInfo;

const fixture_path: []const u8 = "tests/fixtures/tiny_nvfp4.safetensors";

fn computeExpectedValues(allocator: std.mem.Allocator, io: std.Io, file: std.Io.File) ![]f32 {
    var reader_buffer: [256]u8 = undefined;
    var header_loader: NVFP4Loader = try NVFP4Loader.init(allocator, io, file, &reader_buffer, 1);
    defer header_loader.deinit();
    return reference.decodeAllTensorsReference(allocator, io, file, header_loader.tensors_infos);
}

test "decoderIntegrationTest" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const file = try std.Io.Dir.cwd().openFile(io, fixture_path, .{});
    defer file.close(io);
    const file_buffer = try alloc.alloc(u8, 2048);
    defer alloc.free(file_buffer);

    const expected_result = try computeExpectedValues(alloc, io, file);
    defer alloc.free(expected_result);
    for ([_]usize{ 1, 2, 3 }) |worker_count| {
        var NVFP4_Loader = try NVFP4Loader.init(alloc, io, file, file_buffer, worker_count);
        defer NVFP4_Loader.deinit();
        const interface = &NVFP4_Loader.interface;
        const result_byte_slice = try interface.allocRemaining(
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
