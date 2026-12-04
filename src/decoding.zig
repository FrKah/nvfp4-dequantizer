const std = @import("std");

pub fn decodeWeightsBlock(weights: *const [8]u8) @Vector(16, f32) {
    const weights_vec: @Vector(8, u8) = weights[0..8].*;
    const shift_vec: @Vector(8, u3) = @splat(4);
    const mask_vec: @Vector(8, u8) = @splat(0xF);

    // Low part of each byte
    const lo_vec: @Vector(8, u8) = weights_vec & mask_vec;

    // High part of each byte
    const hi_vec: @Vector(8, u8) = weights_vec >> shift_vec;

    // Combine to form final vector
    const unpacked_u8_vec: @Vector(16, u8) = std.simd.interlace(.{ lo_vec, hi_vec });
    const fp4_codes_vec: @Vector(16, u32) = unpacked_u8_vec;

    // Masks and const vectors
    const magnitude_mask_vec: @Vector(16, u32) = @splat(0b0111);
    const sign_mask_vec: @Vector(16, u32) = @splat(0b1000);
    const mantissa_mask_vec: @Vector(16, u32) = @splat(0b0001);
    const one_vec: @Vector(16, u32) = @splat(1);
    const two_vec: @Vector(16, u32) = @splat(2);
    const zero_vec: @Vector(16, u32) = @splat(0);

    // Get all the parts of the float
    const magnitude_vec: @Vector(16, u32) = fp4_codes_vec & magnitude_mask_vec;
    const exponent_vec: @Vector(16, u32) = magnitude_vec >> @as(@Vector(16, u5), @splat(1));
    const mantissa_vec: @Vector(16, u32) = magnitude_vec & mantissa_mask_vec;
    const is_negative_vec: @Vector(16, bool) = (fp4_codes_vec & sign_mask_vec) != zero_vec;

    const is_subnormal_vec: @Vector(16, bool) = magnitude_vec < two_vec;
    const normal_shift_vec: @Vector(16, u5) = @intCast(exponent_vec -| one_vec);
    const normal_doubled_magnitude_vec: @Vector(16, u32) = (mantissa_vec | two_vec) << normal_shift_vec;
    const doubled_magnitude_vec: @Vector(16, u32) = @select(u32, is_subnormal_vec, magnitude_vec, normal_doubled_magnitude_vec);

    // Apply the sign
    const doubled_magnitude_i32_vec: @Vector(16, i32) = @intCast(doubled_magnitude_vec);
    const doubled_value_vec: @Vector(16, i32) = @select(i32, is_negative_vec, -doubled_magnitude_i32_vec, doubled_magnitude_i32_vec);

    // Convert to float and undo the doubling
    const doubled_value_f32_vec: @Vector(16, f32) = @floatFromInt(doubled_value_vec);
    const half_vec: @Vector(16, f32) = @splat(0.5);
    return doubled_value_f32_vec * half_vec;
}

pub fn decodeBlockScale(scale_byte: u8) f32 {
    const scale_bits: u32 = scale_byte;
    const sign_bit: u32 = (scale_bits >> 7) & 0b1;
    const exponent_bits: u32 = (scale_bits >> 3) & 0b1111;
    const mantissa_bits: u32 = scale_bits & 0b111;
    const f32_sign_bits: u32 = sign_bit << 31;

    // Subnormals (in fp8 that aren't anymore in fp32)
    if (exponent_bits == 0) {
        const magnitude: f32 = @as(f32, @floatFromInt(mantissa_bits)) / 512.0;
        return if (sign_bit == 1) -magnitude else magnitude;
    }

    // Normal
    const f32_exponent_bits: u32 = exponent_bits + (127 - 7);
    const f32_mantissa_bits: u32 = mantissa_bits << (23 - 3);
    return @bitCast(f32_sign_bits | (f32_exponent_bits << 23) | f32_mantissa_bits);
}

test "decodeWeightsBlock" {
    // Test every value is decoded correctly
    const weights = [8]u8{
        // Poistive values
        0b0001_0000,
        0b0011_0010,
        0b0101_0100,
        0b0111_0110,
        // Negative values
        0b1001_1000,
        0b1011_1010,
        0b1101_1100,
        0b1111_1110,
    };
    const expected_values = [16]f32{
        0, 0.5,  1,  1.5,  2,  3,  4,  6,
        0, -0.5, -1, -1.5, -2, -3, -4, -6,
    };
    const decoded_values: [16]f32 = decodeWeightsBlock(&weights);
    try std.testing.expectEqualSlices(f32, &expected_values, &decoded_values);
}

test "decodeBlockScale" {
    for (0..256) |byte_index| {
        const scale_byte: u8 = @intCast(byte_index);
        const sign_bit: u8 = scale_byte >> 7;
        const exponent_bits: i32 = (scale_byte >> 3) & 0b1111;
        const mantissa_bits: f32 = @floatFromInt(scale_byte & 0b111);

        const magnitude: f32 = if (exponent_bits == 0)
            std.math.ldexp(mantissa_bits / 8.0, -6)
        else
            std.math.ldexp(1.0 + mantissa_bits / 8.0, exponent_bits - 7);
        const expected_value: f32 = if (sign_bit == 1) -magnitude else magnitude;

        try std.testing.expectEqual(expected_value, decodeBlockScale(scale_byte));
    }
}
