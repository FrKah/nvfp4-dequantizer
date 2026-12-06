- Zig version: 0.18.0-dev.1165+ce87507d5
- Run the benchmark: `zig build benchmark -- <relative_path_to_your_model> <max_worker_count>` (benchmark measures every worker count from 1 to max_worker_count)
- Run the tests: `zig build test`

## Architecture overview
My library is built around a struct called NVFP4Loader, which implements std.Io.Reader (as its interface field).
The tensors_infos field of NVFP4Loader gives the name and shape of each tensor, so the caller has a way to know what the bounds and names of each tensor are (because just having a continuous stream of decoded NVFP4 weights wouldn't be usable).

Here is what using my library looks like:
1. The user opens a .safetensors file and calls NVFP4Loader.init with an allocator, the file and a worker count. This parses the header, splits every NVFP4 tensor into chunks and allocates the decoding buffers.
2. The user reads from loader.interface like any std.Io.Reader. Chunks are decoded in parallel batches as reading progresses, and the f32 values come out in order.
3. Finally, the user calls deinit, which frees everything in one call.

## Assumptions
### This dequantizer assumes the compressed-tensors or modelopt format
When looking into the NVFP4 format, I discovered that there were at least two conventions for the header JSON key names and tensor scales (not the block-level scales but the global scales).

My current header parser supports both the compressed-tensors or ModelOpt formats because they seemed to be the most common (for example, most models I found on Hugging Face used compressed-tensors). The format is detected per tensor from the header keys, so the user doesn't need to specify it.
Any other NVFP4 convention is not supported: its tensors don't match any entry of the supported_formats table in header_handling.zig, so they are skipped (for example, NVIDIA tensors whose block scales are stored compressed as nvfp4_csf).

### The provided .safetensors files are assumed to be valid
I assumed it wasn't the role of my dequantizer to ensure the files are correctly formatted.

## Multithreading and SIMD
### Decoding work breakdown
Tensors are split into chunks and then chunks are decoded in batches by the chosen number of workers. The choice of chunk size is key as it determines the memory used by the decoder (as decoding buffers grow with chunk size). The size of a chunk must also be big enough so that the cost of starting a task stays negligible.

### SIMD is used when decoding each "block"
Since for every NVFP4 tensor there is one scale per sixteen consecutive weights (packed in 8 bytes), I use vector instructions to decode each block using a bitwise approach.
I only used SIMD at the block level. At this level 16 weights of a block share one scale, so one block fits naturally in one vector of 16 fp32 values.
Processing several blocks per vector might help on AVX-512 hardware, but I had no way to measure it, as I am on an AVX2 machine, so I kept the simpler design.

### Multithreading
This implementation uses multithreading very simply: there is no latency-hiding mechanism like decoding chunks while serving the previous ones. When decoding a new batch of chunks, we just wait for every thread to be done. This makes errors simple to handle. This also makes deinit very simple as all multithreaded work is contained within one function.

## Testing
The unit tests cover the decoding functions and header parsing:
- For weights all possible values are tested with comparison against a lookup table (since E2M1 can represent only 16 different values).
- For block scales all 256 possible values are tested with comparison against a reference implementation (arithmetic).
- For header parsing, a small hand-written header checks that only NVFP4 tensors are kept and that offsets are converted to absolute file positions. 

The integration tests rely on the comparison with a reference implementation that uses arithmetic to decode block scales and a lookup table for weights. As this reference is written differently, it is unlikely to make the same mistakes as the SIMD bit manipulation.
These tests use two fixture, one per format, containing 4 NVFP4 tensors, one of which spans two chunks, plus BF16 tensors that must be ignored.

## Benchmark
My machine specs:
- CPU: Intel Core i7-1260P (12 cores 16 threads, 4 P-cores with 2 threads each and 8 E-cores)
- RAM: 16 GB LPDDR5

I used a 2 GB file from Hugging Face.

Results:

| Worker count | Throughput |
| --- | --- |
| 1 | 8.90 GB/s |
| 2 | 13.77 GB/s |
| 3 | 16.37 GB/s |
| 4 | 18.44 GB/s |
| 5 | 19.29 GB/s |
| 6 | 18.21 GB/s |
| 7 | 15.59 GB/s |
| 8 | 16.04 GB/s |

Each measured metric is the average of 20 runs for a given number of workers with 5 warmup runs before it (so the file is at least partly in the OS cache). 
- Throughput measures the decoded f32 output bytes per second.

Throughput scales up to 5 workers before dropping. I think this may be due to my hybrid CPU: beyond about 4–5 workers, some chunks run on my slower E-cores, and since each batch waits for its slowest chunk, the P-cores sit idle. 
Distributing chunks dynamically, so that a worker picks the next chunk as soon as it is free, should avoid this.