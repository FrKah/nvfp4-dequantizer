const std = @import("std");
const NVFP4TensorInfo = @import("NVFP4TensorInfo.zig");

const OffsetPair = struct {
    data_offsets: [2]u64,
};

const FormatKeys = struct {
    format: NVFP4TensorInfo.Format,
    weights_suffix: []const u8,
    scales_suffix: []const u8,
    tensor_scale_suffix: []const u8,
};

const supported_formats = [_]FormatKeys{
    .{
        .format = .compressed_tensors,
        .weights_suffix = ".weight_packed",
        .scales_suffix = ".weight_scale",
        .tensor_scale_suffix = ".weight_global_scale",
    },
    .{
        .format = .modelopt,
        .weights_suffix = ".weight",
        .scales_suffix = ".weight_scale",
        .tensor_scale_suffix = ".weight_scale_2",
    },
};

const HeaderEntry = struct {
    dtype: []const u8,
    shape: []const u64,
    data_offsets: [2]u64,
};

fn detectTensorFormat(allocator: std.mem.Allocator, json_hashmap: std.json.ObjectMap, key: []const u8) !?FormatKeys {
    for (supported_formats) |format_keys| {
        if (!std.mem.endsWith(u8, key, format_keys.weights_suffix)) continue;
        const tensor_name: []const u8 = key[0 .. key.len - format_keys.weights_suffix.len];
        const tensor_scale_key: []u8 = try std.fmt.allocPrint(allocator, "{s}{s}", .{ tensor_name, format_keys.tensor_scale_suffix });
        const scales_key: []u8 = try std.fmt.allocPrint(allocator, "{s}{s}", .{ tensor_name, format_keys.scales_suffix });
        if (json_hashmap.contains(tensor_scale_key) and json_hashmap.contains(scales_key)) return format_keys;
    }
    return null;
}

pub fn readHeaderFromFile(allocator: std.mem.Allocator, file: *std.Io.Reader) ![]u8 {
    const header_length: usize = @intCast(try file.takeInt(u64, .little));
    const header_content: []u8 = try file.readAllocAll(allocator, header_length);
    return header_content;
}

pub fn parseHeader(allocator: std.mem.Allocator, header_content: []const u8) ![]NVFP4TensorInfo {
    const parsed_header = try std.json.parseFromSlice(std.json.Value, allocator, header_content, .{});
    const json_hashmap = try switch (parsed_header.value) {
        .object => |json_hashmap| json_hashmap,
        else => error.JsonRootIsntObject,
    };
    const full_header_length = header_content.len + 8;
    var tensor_list: std.ArrayList(NVFP4TensorInfo) = .empty;
    for (json_hashmap.keys(), json_hashmap.values()) |key, value| {
        const format_keys: FormatKeys = try detectTensorFormat(allocator, json_hashmap, key) orelse continue;
        const tensor_name: []const u8 = key[0 .. key.len - format_keys.weights_suffix.len];

        const weight_header_entry = try std.json.parseFromValueLeaky(HeaderEntry, allocator, value, .{});
        const weights_start_position = full_header_length + weight_header_entry.data_offsets[0];
        const weights_end_position = full_header_length + weight_header_entry.data_offsets[1];
        const row_count = weight_header_entry.shape[0];
        const column_count = weight_header_entry.shape[1] * 2;

        const scales_key = try std.fmt.allocPrint(allocator, "{s}{s}", .{ tensor_name, format_keys.scales_suffix });
        const scales_value = json_hashmap.get(scales_key) orelse return error.MissingScales;
        const scales_offsets_pair = try std.json.parseFromValueLeaky(OffsetPair, allocator, scales_value, .{ .ignore_unknown_fields = true });
        const scales_start_position = full_header_length + scales_offsets_pair.data_offsets[0];
        const scales_end_position = full_header_length + scales_offsets_pair.data_offsets[1];

        const global_tensor_scale_key = try std.fmt.allocPrint(allocator, "{s}{s}", .{ tensor_name, format_keys.tensor_scale_suffix });
        const global_tensor_scale_value = json_hashmap.get(global_tensor_scale_key) orelse return error.MissingGlobalScale;
        const global_tensor_scale_offsets_pair = try std.json.parseFromValueLeaky(OffsetPair, allocator, global_tensor_scale_value, .{ .ignore_unknown_fields = true });
        const global_tensor_scale_start_position = full_header_length + global_tensor_scale_offsets_pair.data_offsets[0];

        const tensor: NVFP4TensorInfo = .{
            .name = tensor_name,
            .format = format_keys.format,
            .row_count = row_count,
            .column_count = column_count,
            .weights_start_position = weights_start_position,
            .weights_end_position = weights_end_position,
            .scales_start_position = scales_start_position,
            .scales_end_position = scales_end_position,
            .tensor_scale_start_position = global_tensor_scale_start_position,
            .tensor_scale_multiplier = 0.0,
        };
        try tensor_list.append(allocator, tensor);
    }
    return tensor_list.items;
}

pub fn readGlobalScales(io: std.Io, file: std.Io.File, tensor_infos: []NVFP4TensorInfo) !void {
    for (tensor_infos) |*tensor_info| {
        var bytes: [4]u8 = undefined;
        _ = try file.readPositionalAll(io, &bytes, tensor_info.tensor_scale_start_position);
        const stored_tensor_scale: f32 = @bitCast(std.mem.readInt(u32, &bytes, .little));
        tensor_info.tensor_scale_multiplier = switch (tensor_info.format) {
            .compressed_tensors => 1.0 / stored_tensor_scale,
            .modelopt => stored_tensor_scale,
        };
    }
}

test "parseHeaderCompressedTensor" {
    var arena_allocator: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_allocator.deinit();
    const arena: std.mem.Allocator = arena_allocator.allocator();

    const header_content: []const u8 =
        \\{
        \\ "__metadata__": {"format": "pt"},
        \\ "layer.weight_packed": {"dtype": "U8", "shape": [2, 16], "data_offsets": [0, 32]},
        \\ "layer.weight_scale": {"dtype": "F8_E4M3", "shape": [2, 2], "data_offsets": [32, 36]},
        \\ "layer.weight_global_scale": {"dtype": "F32", "shape": [1], "data_offsets": [36, 40]},
        \\ "layer.input_global_scale": {"dtype": "F32", "shape": [1], "data_offsets": [40, 44]},
        \\ "norm.weight": {"dtype": "BF16", "shape": [4], "data_offsets": [44, 52]}
        \\}
    ;
    const tensors_infos: []NVFP4TensorInfo = try parseHeader(arena, header_content);
    const data_section_start: u64 = 8 + header_content.len;
    try std.testing.expectEqual(@as(usize, 1), tensors_infos.len);
    const tensor_info: NVFP4TensorInfo = tensors_infos[0];
    try std.testing.expectEqual(NVFP4TensorInfo.Format.compressed_tensors, tensor_info.format);
    try std.testing.expectEqualStrings("layer", tensor_info.name);
    try std.testing.expectEqual(@as(u64, 2), tensor_info.row_count);
    try std.testing.expectEqual(@as(u64, 32), tensor_info.column_count);
    try std.testing.expectEqual(data_section_start + 0, tensor_info.weights_start_position);
    try std.testing.expectEqual(data_section_start + 32, tensor_info.weights_end_position);
    try std.testing.expectEqual(data_section_start + 32, tensor_info.scales_start_position);
    try std.testing.expectEqual(data_section_start + 36, tensor_info.scales_end_position);
    try std.testing.expectEqual(data_section_start + 36, tensor_info.tensor_scale_start_position);
}

test "parseHeaderModelOpt" {
    var arena_allocator: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_allocator.deinit();
    const arena: std.mem.Allocator = arena_allocator.allocator();

    const header_content: []const u8 =
        \\{
        \\ "__metadata__": {"format": "pt"},
        \\ "layer.weight": {"dtype": "U8", "shape": [2, 16], "data_offsets": [0, 32]},
        \\ "layer.weight_scale": {"dtype": "F8_E4M3", "shape": [2, 2], "data_offsets": [32, 36]},
        \\ "layer.weight_scale_2": {"dtype": "F32", "shape": [1], "data_offsets": [36, 40]},
        \\ "layer.input_global_scale": {"dtype": "F32", "shape": [1], "data_offsets": [40, 44]},
        \\ "norm.weight": {"dtype": "BF16", "shape": [4], "data_offsets": [44, 52]}
        \\}
    ;
    const tensors_infos: []NVFP4TensorInfo = try parseHeader(arena, header_content);
    const data_section_start: u64 = 8 + header_content.len;
    try std.testing.expectEqual(@as(usize, 1), tensors_infos.len);
    const tensor_info: NVFP4TensorInfo = tensors_infos[0];
    try std.testing.expectEqual(NVFP4TensorInfo.Format.modelopt, tensor_info.format);
    try std.testing.expectEqualStrings("layer", tensor_info.name);
    try std.testing.expectEqual(@as(u64, 2), tensor_info.row_count);
    try std.testing.expectEqual(@as(u64, 32), tensor_info.column_count);
    try std.testing.expectEqual(data_section_start + 0, tensor_info.weights_start_position);
    try std.testing.expectEqual(data_section_start + 32, tensor_info.weights_end_position);
    try std.testing.expectEqual(data_section_start + 32, tensor_info.scales_start_position);
    try std.testing.expectEqual(data_section_start + 36, tensor_info.scales_end_position);
    try std.testing.expectEqual(data_section_start + 36, tensor_info.tensor_scale_start_position);
}
