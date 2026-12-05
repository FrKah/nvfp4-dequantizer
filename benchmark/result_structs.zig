pub const RunMeasure = struct {
    name: []const u8,

    // All times stored in nanoseconds.
    init_time: u64,
    read_time: u64,
    deinit_time: u64,

    bytes_read: u64,
};
pub const BenchmarkResults = struct {
    name: []const u8,
    average_init_time: u64,
    average_read_time: u64,
    average_deinit_time: u64,
    longest_init_time: u64,
    longest_read_time: u64,
    longest_deinit_time: u64,

    average_throughput: f64,
};
