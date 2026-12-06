const std = @import("std");
const Io = std.Io;
const header_handling = @import("header_handling.zig");
const NVFP4TensorInfo = @import("NVFP4TensorInfo.zig");
const decoding = @import("decoding.zig");

const NVFP4Loader = @This();

const Chunk = struct {
    tensor_info_index: u32,
    first_block_position_in_tensor: u64, // first 16-value block of this chunk, relative to the tensor start
    block_count: u32,
};
const ChunkBuffers = struct {
    weights_reading_buffer: []u8,
    scales_reading_buffer: []u8,
    decoded_values: []f32,
    decoded_value_count: usize = 0,
};
// Types for multithreading
const DecodeChunkError = Io.File.ReadPositionalError;
const DecodeChunkFuture = Io.Future(DecodeChunkError!usize);

const header_reading_buffer_size: usize = 1000;

const value_count_per_block: usize = 16;
const weights_byte_count_per_block: usize = value_count_per_block / 2;
const scale_byte_count_per_block: usize = 1;

const block_count_per_chunk: usize = 32 * 1024;
const weights_byte_count_per_chunk: usize = block_count_per_chunk * weights_byte_count_per_block;
const scales_byte_count_per_chunk: usize = block_count_per_chunk * scale_byte_count_per_block;
const decoded_value_count_per_chunk: usize = block_count_per_chunk * value_count_per_block;

pub const max_worker_count: usize = 64;

arena_allocator: std.heap.ArenaAllocator,
io: std.Io,
file: std.Io.File,
interface: std.Io.Reader,

tensors_infos: []NVFP4TensorInfo,

chunks: []Chunk,
next_chunk_index: usize = 0,
chunk_buffers: []ChunkBuffers,
current_chunk_bytes_length: usize = 0, // in bytes
current_chunk_bytes_delivered: usize = 0,

// Multithreading
worker_count: usize,
current_batch_chunk_count: usize = 0,
current_batch_position: usize = 0,

const vtable: std.Io.Reader.VTable = .{ .stream = stream };
pub fn init(
    allocator: std.mem.Allocator,
    io: std.Io,
    file: std.Io.File,
    buffer: []u8,
    worker_count: usize,
) !NVFP4Loader {
    if (worker_count == 0 or worker_count > max_worker_count) {
        return error.InvalidWorkerCount;
    }
    var arena_allocator: std.heap.ArenaAllocator = .init(allocator);
    errdefer arena_allocator.deinit();

    // Header parsing
    const arena = arena_allocator.allocator();
    const file_reader_buffer_slice = try arena.alloc(u8, header_reading_buffer_size);
    var file_reader: std.Io.File.Reader = file.reader(io, file_reader_buffer_slice);
    const file_reader_interface_ptr: *std.Io.Reader = &file_reader.interface;
    const header_content = try header_handling.readHeaderFromFile(arena, file_reader_interface_ptr);
    const tensors_infos = try header_handling.parseHeader(arena, header_content);

    // Fill in the global scales
    try header_handling.readGlobalScales(io, file, tensors_infos);

    // Fill the chunk list that will be used to distribute decoding work
    var chunk_list: std.ArrayList(Chunk) = .empty;
    for (tensors_infos, 0..) |tensor_info, i| {
        const total_blocks = tensor_info.row_count * tensor_info.column_count / value_count_per_block;
        var first: u64 = 0;
        while (first < total_blocks) : (first += block_count_per_chunk) {
            try chunk_list.append(arena, .{
                .tensor_info_index = @intCast(i),
                .first_block_position_in_tensor = first,
                .block_count = @intCast(@min(block_count_per_chunk, total_blocks - first)),
            });
        }
    }

    // Buffers
    const chunk_buffers = try arena.alloc(ChunkBuffers, worker_count);
    for (chunk_buffers) |*buffers| {
        buffers.* = .{
            .weights_reading_buffer = try arena.alloc(u8, weights_byte_count_per_chunk),
            .scales_reading_buffer = try arena.alloc(u8, scales_byte_count_per_chunk),
            .decoded_values = try arena.alloc(f32, decoded_value_count_per_chunk),
        };
    }

    return .{
        .arena_allocator = arena_allocator,
        .io = io,
        .file = file,
        .interface = .{ .vtable = &vtable, .buffer = buffer, .seek = 0, .end = 0 },
        .tensors_infos = tensors_infos,
        .chunks = chunk_list.items,
        .chunk_buffers = chunk_buffers,
        .current_chunk_bytes_length = 0,
        .current_chunk_bytes_delivered = 0,
        .worker_count = worker_count,
    };
}

pub fn deinit(self: *NVFP4Loader) void {
    self.arena_allocator.deinit();
}

fn stream(r: *std.Io.Reader, w: *std.Io.Writer, limit: std.Io.Limit) std.Io.Reader.StreamError!usize {
    const self: *NVFP4Loader = @alignCast(@fieldParentPtr("interface", r));

    if (self.current_chunk_bytes_delivered == self.current_chunk_bytes_length) {
        const next_batch_position: usize = self.current_batch_position + 1;
        if (self.current_batch_chunk_count != 0 and next_batch_position < self.current_batch_chunk_count) {
            self.current_batch_position = next_batch_position;
        } else {
            if (self.next_chunk_index == self.chunks.len) return error.EndOfStream;
            self.decodeNextBatch() catch return error.ReadFailed;
        }

        const current_buffers: *ChunkBuffers = &self.chunk_buffers[self.current_batch_position];
        self.current_chunk_bytes_length = current_buffers.decoded_value_count * @sizeOf(f32);
        self.current_chunk_bytes_delivered = 0;
    }

    const current_buffers: *ChunkBuffers = &self.chunk_buffers[self.current_batch_position];
    const decoded_chunk_bytes: []const u8 = std.mem.sliceAsBytes(current_buffers.decoded_values);
    const remaining_bytes = decoded_chunk_bytes[self.current_chunk_bytes_delivered..self.current_chunk_bytes_length];
    const bytes_written = try w.write(limit.sliceConst(remaining_bytes));
    self.current_chunk_bytes_delivered += bytes_written;
    return bytes_written;
}

fn decodeChunk(io: Io, file: Io.File, tensor_info: NVFP4TensorInfo, chunk: Chunk, weights_reading_buffer: []u8, scales_reading_buffer: []u8, decoded_buffer: []f32) DecodeChunkError!usize {
    const computed_chunk_weights_slice = weights_reading_buffer[0 .. chunk.block_count * weights_byte_count_per_block];
    const computed_chunk_scales_slice = scales_reading_buffer[0..chunk.block_count];

    const weights_position = tensor_info.weights_start_position + chunk.first_block_position_in_tensor * weights_byte_count_per_block;
    _ = try file.readPositionalAll(io, computed_chunk_weights_slice, weights_position);
    const scales_position = tensor_info.scales_start_position + chunk.first_block_position_in_tensor;
    _ = try file.readPositionalAll(io, computed_chunk_scales_slice, scales_position);

    const tensor_scale_multiplier: f32 = tensor_info.tensor_scale_multiplier;

    for (0..chunk.block_count) |block_index| {
        const weights_bytes = computed_chunk_weights_slice[block_index * weights_byte_count_per_block ..][0..weights_byte_count_per_block];
        const scale_bytes = computed_chunk_scales_slice[block_index];
        const decoded_block_scale = decoding.decodeBlockScale(scale_bytes);
        const scale_factor = tensor_scale_multiplier * decoded_block_scale;
        const scale_factor_vec: @Vector(value_count_per_block, f32) = @splat(scale_factor);
        decoded_buffer[block_index * value_count_per_block ..][0..value_count_per_block].* = decoding.decodeWeightsBlock(weights_bytes) * scale_factor_vec;
    }
    return chunk.block_count * value_count_per_block;
}

fn decodeNextBatch(self: *NVFP4Loader) !void {
    const remaining_chunk_count: usize = self.chunks.len - self.next_chunk_index;
    const current_batch_chunk_count: usize = @min(self.worker_count, remaining_chunk_count);

    var futures: [max_worker_count]DecodeChunkFuture = undefined;
    // Cancel everything if we encounter an error
    var started_count: usize = 0;
    errdefer for (futures[0..started_count]) |*future| {
        _ = future.cancel(self.io) catch {};
    };

    for (0..current_batch_chunk_count) |batch_position| {
        const chunk: Chunk = self.chunks[self.next_chunk_index + batch_position];
        const tensor_info: NVFP4TensorInfo = self.tensors_infos[chunk.tensor_info_index];
        const buffers: *ChunkBuffers = &self.chunk_buffers[batch_position];
        futures[batch_position] = try self.io.concurrent(decodeChunk, .{
            self.io,
            self.file,
            tensor_info,
            chunk,
            buffers.weights_reading_buffer,
            buffers.scales_reading_buffer,
            buffers.decoded_values,
        });
        started_count += 1;
    }

    var first_error_encountered: ?DecodeChunkError = null;
    for (futures[0..started_count], self.chunk_buffers[0..started_count]) |*future, *buffers| {
        if (future.await(self.io)) |decoded_value_count| {
            buffers.decoded_value_count = decoded_value_count;
        } else |err| {
            if (first_error_encountered == null) first_error_encountered = err;
        }
    }
    if (first_error_encountered) |err| {
        return err;
    }

    self.next_chunk_index += current_batch_chunk_count;
    self.current_batch_chunk_count = current_batch_chunk_count;
    self.current_batch_position = 0;
}
