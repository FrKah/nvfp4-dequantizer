
## This dequantizer assumes the compressed-tensors format
When looking into the NVFP4 format, I discovered that there were two conventions for the header JSON key names and tensor scales (not the block-level scales but the global scales).

My current header parser assumes the compressed-tensors format because it seemed to be the most common (for example, the model I found on Hugging Face used it). This means:
- it divides by the tensor scale to decode the weights.
- it uses the ".weight_scale" and ".weight_global_scale" naming suffixes to find the relevant scales and tensor scale for each .weight_packed (one .weight_packed entry describing where to find the weights for one tensor).

## Decoding work breakdown
Tensors are split into chunks and then chunks are decoded in batches by the chosen number of workers. The choice of chunk size is key as it determines the memory used by the decoder (as decoding buffers grow with chunk size). The size of a chunk must also be big enough so that the cost of starting a task stays negligible.

## Parallelism
This implementation uses multithreading very simply: there is no latency-hiding mechanism like decoding chunks while serving the previous ones. When decoding a new batch of chunks, we just wait for every thread to be done, this makes errors simple to handle. This also makes deinit very simple as all multithreaded work is contained within one function.

## SIMD is used when decoding each "block"
Since for every NVFP4 tensor there is one scale per sixteen consecutive weights (packed in 8 bytes), I use vector instructions to decode each block using a bitwise approach.
I only used SIMD at the block level, At this level 16 weights of a block share one scale, so one block fits naturally in one vector of 16 fp32 floats.
Processing several blocks per vector might help on AVX-512 hardware, but I had no way to measure it as I am on an AVX2 machine so I kept the simpler design.

## The provided .safetensors files are assumed to be valid
I assumed it wasn't the role of my dequantizer to ensure the files are correctly formatted.

## Testing
The integration tests rely on the comparison with a reference implementation that uses arithmetic to decode block scales and a lookup table for weights. As this reference is written differently it is unlikely make the same mistake as the SIMD bit manipulation.
