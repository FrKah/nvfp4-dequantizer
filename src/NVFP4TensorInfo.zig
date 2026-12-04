const NVFP4TensorInfo = @This();

name: []const u8,
row_count: u64,
column_count: u64,
weights_start_position: u64,
weights_end_position: u64,
scales_start_position: u64,
scales_end_position: u64,
global_tensor_scale_start_position: u64,
global_tensor_scale: f32 = 0.0,
