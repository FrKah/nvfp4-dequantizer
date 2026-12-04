const std = @import("std");
const NVFP4Dequantizer = @import("NVFP4_dequantizer");
const result_structs = @import("result_structs.zig");
const RunMeasure = result_structs.RunMeasure;
const BenchmarkResults = result_structs.BenchmarkResults;

const warmup_number: usize = 5;
const run_number: usize = 20;

fn measure_run(
    io: std.Io,
    allocator: std.mem.Allocator,
    safetensors_file: std.Io.File,
    file_buffer: []u8,
    worker_count: usize,
    discarding_writer_ptr: *std.Io.Writer,
) !RunMeasure {
    const init_start_timestamp = std.Io.Timestamp.now(io, .awake);
    var dequantizer = try NVFP4Dequantizer.NVFP4Loader.init(
        allocator,
        io,
        safetensors_file,
        file_buffer,
        worker_count,
    );
    const reader = &dequantizer.interface;
    const init_duration = init_start_timestamp.untilNow(io, .awake);
    const init_time: u64 = @intCast(init_duration.toNanoseconds());

    const read_start_timestamp = std.Io.Timestamp.now(io, .awake);
    const bytes_written = try reader.streamRemaining(discarding_writer_ptr);
    _ = bytes_written;
    const read_duration = read_start_timestamp.untilNow(io, .awake);
    const read_time: u64 = @intCast(read_duration.toNanoseconds());

    const deinit_start_timestamp = std.Io.Timestamp.now(io, .awake);
    dequantizer.deinit();
    const deinit_duration = deinit_start_timestamp.untilNow(io, .awake);
    const deinit_time: u64 = @intCast(deinit_duration.toNanoseconds());

    return .{
        .name = "default",
        .init_time = init_time,
        .read_time = read_time,
        .deinit_time = deinit_time,
    };
}

fn produceResultFromMeasures(run_info_list: std.ArrayList(RunMeasure)) BenchmarkResults {
    var init_time_sum: u64 = 0;
    var read_time_sum: u64 = 0;
    var deinit_time_sum: u64 = 0;
    var longest_init_time: u64 = 0;
    var longest_read_time: u64 = 0;
    var longest_deinit_time: u64 = 0;
    for (run_info_list.items) |run_info| {
        init_time_sum += run_info.init_time;
        read_time_sum += run_info.read_time;
        deinit_time_sum += run_info.deinit_time;
        longest_init_time = @max(longest_init_time, run_info.init_time);
        longest_read_time = @max(longest_read_time, run_info.read_time);
        longest_deinit_time = @max(longest_deinit_time, run_info.deinit_time);
    }
    const average_init_time = init_time_sum / run_number;
    const average_read_time = read_time_sum / run_number;
    const average_deinit_time = deinit_time_sum / run_number;
    return .{
        .name = "DefaultName",
        .average_init_time = average_init_time,
        .average_read_time = average_read_time,
        .average_deinit_time = average_deinit_time,
        .longest_init_time = longest_init_time,
        .longest_read_time = longest_read_time,
        .longest_deinit_time = longest_deinit_time,
    };
}
fn printBenchmarkResults(stdout_interface: *std.Io.Writer, benchmark_results: BenchmarkResults) !void {
    try stdout_interface.print("Averages :\n init_time :{d}\n read_time : {d}\n deinit_time : {d}\n", .{
        benchmark_results.average_init_time,
        benchmark_results.average_read_time,
        benchmark_results.average_deinit_time,
    });
    try stdout_interface.print("Longest :\n init_time :{d}\n read_time : {d}\n deinit_time : {d}\n", .{
        benchmark_results.longest_init_time,
        benchmark_results.longest_read_time,
        benchmark_results.longest_deinit_time,
    });
}

pub fn main(init: std.process.Init) !void {
    const arena_allocator = init.arena;
    const allocator = arena_allocator.allocator();
    const io = init.io;

    const stdout = std.Io.File.stdout();
    var stdout_buffer: [200]u8 = undefined;
    var stdout_writer = stdout.writer(io, &stdout_buffer);
    const stdout_interface_ptr = &stdout_writer.interface;
    const args = try init.minimal.args.toSlice(allocator);
    if (args.len < 2) {
        return error.SafetensorsPathNotProvided;
    }

    var worker_count: usize = 1;
    if (args.len == 3) {
        worker_count = try std.fmt.parseInt(usize, args[2], 10);
    }

    const safetensors_file = try std.Io.Dir.cwd().openFile(io, args[1], .{});

    const file_buffer = try allocator.alloc(u8, 2000);

    var discarding_buffer: [1]u8 = undefined;
    var discarding = std.Io.Writer.Discarding.init(&discarding_buffer);
    const discarding_writer = &discarding.writer;

    var run_times_list: std.ArrayList(RunMeasure) = .empty;

    for (0..warmup_number) |_| {
        _ = try measure_run(
            io,
            init.gpa,
            safetensors_file,
            file_buffer,
            worker_count,
            discarding_writer,
        );
    }
    for (0..run_number) |_| {
        const current_run_measure = try measure_run(
            io,
            init.gpa,
            safetensors_file,
            file_buffer,
            worker_count,
            discarding_writer,
        );
        try run_times_list.append(allocator, current_run_measure);
    }
    const benchmark_results = produceResultFromMeasures(run_times_list);
    try printBenchmarkResults(stdout_interface_ptr, benchmark_results);
    try stdout_writer.flush();
}
