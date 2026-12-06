const std = @import("std");
const NVFP4TensorInfo = @import("NVFP4_dequantizer").NVFP4TensorInfo;

const fp4_decoding_lookup = [16]f32{
    0, 0.5,  1,  1.5,  2,  3,  4,  6,
    0, -0.5, -1, -1.5, -2, -3, -4, -6,
};

fn decodeBlockScaleReference(scale_byte: u8) f32 {
    const exponent_bits: i32 = (scale_byte >> 3) & 0b1111;
    const mantissa: f32 = @floatFromInt(scale_byte & 0b111);
    const magnitude: f32 = if (exponent_bits == 0)
        std.math.ldexp(mantissa / 8.0, -6)
    else
        std.math.ldexp(1.0 + mantissa / 8.0, exponent_bits - 7);
    return if (scale_byte >> 7 == 1) -magnitude else magnitude;
}

pub fn decodeAllTensorsReference(
    allocator: std.mem.Allocator,
    io: std.Io,
    file: std.Io.File,
    tensors_infos: []const NVFP4TensorInfo,
) ![]f32 {
    var decoded_values_list: std.ArrayList(f32) = .empty;
    errdefer decoded_values_list.deinit(allocator);

    for (tensors_infos) |tensor_info| {
        const tensor_value_count: usize = @intCast(tensor_info.row_count * tensor_info.column_count);

        const tensor_weights_bytes: []u8 = try allocator.alloc(u8, tensor_value_count / 2);
        defer allocator.free(tensor_weights_bytes);
        _ = try file.readPositionalAll(io, tensor_weights_bytes, tensor_info.weights_start_position);

        const tensor_scales_bytes: []u8 = try allocator.alloc(u8, tensor_value_count / 16);
        defer allocator.free(tensor_scales_bytes);
        _ = try file.readPositionalAll(io, tensor_scales_bytes, tensor_info.scales_start_position);

        var global_tensor_scale_bytes: [4]u8 = undefined;
        _ = try file.readPositionalAll(io, &global_tensor_scale_bytes, tensor_info.tensor_scale_start_position);
        const global_tensor_scale: f32 = @bitCast(std.mem.readInt(u32, &global_tensor_scale_bytes, .little));
        const tensor_scale_multiplier: f32 = switch (tensor_info.format) {
            .compressed_tensors => 1.0 / global_tensor_scale,
            .modelopt => global_tensor_scale,
        };

        for (0..tensor_value_count) |value_index| {
            const weights_byte: u8 = tensor_weights_bytes[value_index / 2];
            const fp4_code: u8 = if (value_index % 2 == 0) weights_byte & 0xF else weights_byte >> 4;
            const decoded_block_scale: f32 = decodeBlockScaleReference(tensor_scales_bytes[value_index / 16]);
            const scale_factor: f32 = tensor_scale_multiplier * decoded_block_scale;
            try decoded_values_list.append(allocator, fp4_decoding_lookup[fp4_code] * scale_factor);
        }
    }
    return decoded_values_list.toOwnedSlice(allocator);
}
