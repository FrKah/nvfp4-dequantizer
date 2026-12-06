const NVFP4TensorInfo = @This();

pub const Format = enum { compressed_tensors, modelopt };

name: []const u8,
format: Format,
row_count: u64,
column_count: u64,
weights_start_position: u64,
weights_end_position: u64,
scales_start_position: u64,
scales_end_position: u64,
tensor_scale_start_position: u64,
tensor_scale_multiplier: f32 = 0.0,
