// Unit tests for quantization specific functions - quantize, dequantize and dot product

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#undef NDEBUG
#include <assert.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <math.h>
#include <stdio.h>
#include <string>
#include <cstring>
#include <thread>
#include <vector>

#if defined(_MSC_VER)
#pragma warning(disable: 4244 4267) // possible loss of data
#endif

constexpr float MAX_QUANTIZATION_REFERENCE_ERROR = 0.0001f;
constexpr float MAX_QUANTIZATION_TOTAL_ERROR = 0.002f;
constexpr float MAX_QUANTIZATION_TOTAL_ERROR_BINARY = 0.025f;
constexpr float MAX_QUANTIZATION_TOTAL_ERROR_TERNARY = 0.01f;
constexpr float MAX_QUANTIZATION_TOTAL_ERROR_2BITS = 0.0075f;
constexpr float MAX_QUANTIZATION_TOTAL_ERROR_3BITS = 0.0040f;
constexpr float MAX_QUANTIZATION_TOTAL_ERROR_3BITS_XXS = 0.0050f;
constexpr float MAX_QUANTIZATION_TOTAL_ERROR_FP4 = 0.0030f;
constexpr float MAX_DOT_PRODUCT_ERROR = 0.02f;
constexpr float MAX_DOT_PRODUCT_ERROR_LOWBIT = 0.04f;
constexpr float MAX_DOT_PRODUCT_ERROR_FP4 = 0.03f;
constexpr float MAX_DOT_PRODUCT_ERROR_BINARY = 0.40f;
constexpr float MAX_DOT_PRODUCT_ERROR_TERNARY = 0.15f;

static const char* RESULT_STR[] = {"ok", "FAILED"};


// Generate synthetic data
static void generate_data(float offset, size_t n, float * dst, float amplitude = 2.0f) {
    for (size_t i = 0; i < n; i++) {
        dst[i] = 0.1 + amplitude*std::cos(i + offset);
    }
}

// Calculate RMSE between two float arrays
static float array_rmse(const float * a1, const float * a2, size_t n) {
    double sum = 0;
    for (size_t i = 0; i < n; i++) {
        double diff = a1[i] - a2[i];
        sum += diff * diff;
    }
    return std::sqrt(sum) / n;
}

// Total quantization error on test data
static float total_quantization_error(const ggml_type_traits * qfns, const ggml_type_traits_cpu * qfns_cpu, size_t test_size, const float * test_data) {
    std::vector<uint8_t> tmp_q(2*test_size);
    std::vector<float> tmp_out(test_size);

    qfns_cpu->from_float(test_data, tmp_q.data(), test_size);
    qfns->to_float(tmp_q.data(), tmp_out.data(), test_size);
    return array_rmse(test_data, tmp_out.data(), test_size);
}

// Total quantization error on test data
static float reference_quantization_error(const ggml_type_traits * qfns, const ggml_type_traits_cpu * qfns_cpu, size_t test_size, const float * test_data) {
    std::vector<uint8_t> tmp_q(2*test_size);
    std::vector<float> tmp_out(test_size);
    std::vector<float> tmp_out_ref(test_size);

    // FIXME: why is done twice?
    qfns_cpu->from_float(test_data, tmp_q.data(), test_size);
    qfns->to_float(tmp_q.data(), tmp_out.data(), test_size);

    qfns->from_float_ref(test_data, tmp_q.data(), test_size);
    qfns->to_float(tmp_q.data(), tmp_out_ref.data(), test_size);

    return array_rmse(tmp_out.data(), tmp_out_ref.data(), test_size);
}

static float dot_product(const float * a1, const float * a2, size_t test_size) {
    double sum = 0;
    for (size_t i = 0; i < test_size; i++) {
        sum += a1[i] * a2[i];
    }
    return sum;
}

// Total dot product error
static float dot_product_error(const ggml_type_traits_cpu * qfns_cpu, ggml_type src0_type, size_t test_size,
                               const float * test_data1, const float * test_data2,
                               const float * test_data3, const float * test_data4,
                               const int nrc) {
    const auto * vdot = ggml_get_type_traits_cpu(qfns_cpu->vec_dot_type);
    const size_t pad  = 64;
    const size_t bx   = ggml_row_size(src0_type, test_size) + pad;
    const size_t by   = ggml_row_size(qfns_cpu->vec_dot_type, test_size) + pad;

    std::vector<uint8_t> tmp_q1(bx * nrc);
    std::vector<uint8_t> tmp_q2(by * nrc);

    qfns_cpu->from_float(test_data1, tmp_q1.data(), test_size);
    vdot->from_float(test_data2, tmp_q2.data(), test_size);

    if (nrc == 1) {
        float result = INFINITY;
        qfns_cpu->vec_dot(test_size, &result, 0, tmp_q1.data(), 0, tmp_q2.data(), 0, 1);

        const float dot_ref = dot_product(test_data1, test_data2, test_size);
        return std::fabs(result - dot_ref) / test_size;
    }

    // nrc == 2: kernel computes a 2x2 dot product matrix
    // Output layout: s[0]=dot(vx0,vy0), s[1]=dot(vx1,vy0), s[bs]=dot(vx0,vy1), s[bs+1]=dot(vx1,vy1)
    // row and output strides are padded, same as in the mul_mat path
    qfns_cpu->from_float(test_data3, tmp_q1.data() + bx, test_size);
    vdot->from_float(test_data4, tmp_q2.data() + by, test_size);

    const size_t bs = 16;
    std::vector<float> result(bs + 2, INFINITY);
    qfns_cpu->vec_dot(test_size, result.data(), bs, tmp_q1.data(), bx, tmp_q2.data(), by, 2);

    const float ref00 = dot_product(test_data1, test_data2, test_size);
    const float ref10 = dot_product(test_data3, test_data2, test_size);
    const float ref01 = dot_product(test_data1, test_data4, test_size);
    const float ref11 = dot_product(test_data3, test_data4, test_size);

    const auto err = [test_size](float val, float ref) {
        const float e = std::fabs(val - ref) / test_size;
        return std::isfinite(e) ? e : INFINITY;
    };

    return std::max({err(result[0], ref00), err(result[1], ref10), err(result[bs], ref01), err(result[bs + 1], ref11)});
}

static int test_vec_dot_f32(bool verbose) {
    const auto * f32 = ggml_get_type_traits_cpu(GGML_TYPE_F32);
    int num_failed = 0;
    for (int n : {1, 2, 3, 5, 7, 8, 15, 16, 17, 31, 33, 63, 67, 127, 129, 193, 255, 1023}) {
        std::vector<float> a(n);
        std::vector<float> b(n);
        generate_data(0.0, n, a.data());
        generate_data(1.0, n, b.data());

        float result = 0.0f;
        f32->vec_dot(n, &result, 0, a.data(), 0, b.data(), 0, 1);
        const float ref = dot_product(a.data(), b.data(), n);
        const float error = std::fabs(result - ref) / n;

        const bool failed = !(error < MAX_QUANTIZATION_REFERENCE_ERROR);
        num_failed += failed;
        if (failed || verbose) {
            printf(" f32 vec_dot n=%4d:                 %s (ref=%f got=%f err=%f)\n",
                   n, RESULT_STR[failed], ref, result, error);
        }
    }
    return num_failed;
}

// Positive finite E4M3 values in encoding order, from OCP FP8 rev. 1.1, section 5.1.
static const float F8_E4M3_VALUES[] = {
    0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
    0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
    0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
    0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
    0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
    0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
    0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
    1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
    2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
    4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
    8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
    32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
    64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
    128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f,
    256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f,
};

static uint8_t fp32_to_f8_e4m3_ref(float value) {
    if (std::isnan(value)) {
        return 0x7F;
    }
    const uint8_t sign = std::signbit(value) ? 0x80 : 0;
    const double magnitude = std::fabs((double) value);
    if (magnitude >= F8_E4M3_VALUES[126]) {
        return sign | 126;
    }
    int nearest = 0;
    double distance = magnitude;
    for (int i = 1; i < 127; ++i) {
        const double candidate = std::fabs(magnitude - F8_E4M3_VALUES[i]);
        if (candidate < distance || (candidate == distance && (i & 1) == 0)) {
            nearest = i;
            distance = candidate;
        }
    }
    return sign | (uint8_t) nearest;
}

static int test_f8_e4m3(bool verbose) {
    static_assert(sizeof(ggml_fp8_e4m3_t) == 1);

    const auto * traits = ggml_get_type_traits(GGML_TYPE_F8_E4M3);
    const auto * traits_cpu = ggml_get_type_traits_cpu(GGML_TYPE_F8_E4M3);
    std::vector<uint8_t> encoded(256);
    std::vector<uint8_t> roundtrip(256);
    std::vector<float> decoded(256);
    int num_failed = 0;

    const bool traits_failed = traits->blck_size != 1 || traits->type_size != sizeof(ggml_fp8_e4m3_t) || traits->is_quantized;
    num_failed += traits_failed;
    if (verbose || traits_failed) {
        printf("f8_e4m3 scalar type traits:          %s\n", RESULT_STR[traits_failed]);
    }

    for (int i = 0; i < 256; ++i) {
        encoded[i] = (uint8_t) i;
    }
    traits->to_float(encoded.data(), decoded.data(), decoded.size());
    traits_cpu->from_float(decoded.data(), roundtrip.data(), decoded.size());

    for (int i = 0; i < 256; ++i) {
        const bool is_nan = (i & 0x7F) == 0x7F;
        const float expected = is_nan ? NAN : std::copysign(F8_E4M3_VALUES[i & 0x7F], i & 0x80 ? -1.0f : 1.0f);
        const bool decode_failed = is_nan ? !std::isnan(decoded[i])
            : decoded[i] != expected || (expected == 0.0f && std::signbit(decoded[i]) != std::signbit(expected));
        const bool encode_failed = !is_nan && roundtrip[i] != encoded[i];
        if (decode_failed || encode_failed) {
            num_failed++;
            if (verbose) {
                printf("f8_e4m3 code 0x%02x failed: decoded=%f expected=%f roundtrip=0x%02x\n",
                        i, decoded[i], expected, roundtrip[i]);
            }
        }
    }

    std::vector<float> inputs;
    for (float value : F8_E4M3_VALUES) {
        inputs.push_back(value);
        inputs.push_back(-value);
    }
    for (int i = 0; i < 126; ++i) {
        const float midpoint = (F8_E4M3_VALUES[i] + F8_E4M3_VALUES[i + 1]) / 2.0f;
        for (float value : {std::nextafter(midpoint, -INFINITY), midpoint, std::nextafter(midpoint, INFINITY)}) {
            inputs.push_back(value);
            inputs.push_back(-value);
        }
    }
    for (float value : {std::numeric_limits<float>::denorm_min(), std::numeric_limits<float>::max(),
                       std::nextafter(448.0f, INFINITY), std::nextafter(464.0f, -INFINITY), 464.0f,
                       std::nextafter(464.0f, INFINITY), INFINITY, NAN}) {
        inputs.push_back(value);
        inputs.push_back(-value);
    }

    std::vector<uint8_t> quantized(inputs.size());
    std::vector<uint8_t> quantized_ref(inputs.size());
    traits_cpu->from_float(inputs.data(), quantized.data(), inputs.size());
    traits->from_float_ref(inputs.data(), quantized_ref.data(), inputs.size());
    for (size_t i = 0; i < inputs.size(); ++i) {
        const uint8_t expected = fp32_to_f8_e4m3_ref(inputs[i]);
        if (quantized[i] != expected || quantized_ref[i] != expected) {
            num_failed++;
            if (verbose) {
                printf("f8_e4m3 input %a failed: encoded=0x%02x reference=0x%02x expected=0x%02x\n",
                       inputs[i], quantized[i], quantized_ref[i], expected);
            }
        }
    }

    for (int n : {0, 1, 7, 8, 15, 16, 31, 32, 63, 64, 65, 129, 257}) {
        std::vector<uint8_t> x(n + 1);
        std::vector<float> y(n + 1);
        double expected = 0.0;
        for (int i = 0; i < n; ++i) {
            const uint8_t code = (uint8_t) (i % 254 + (i % 254 >= 127));
            x[i + 1] = code;
            y[i + 1] = (i % 7 - 3) * 0.125f;
            expected += std::copysign(F8_E4M3_VALUES[code & 0x7F], code & 0x80 ? -1.0f : 1.0f) * y[i + 1];
        }
        float actual;
        traits_cpu->vec_dot(n, &actual, 0, x.data() + 1, 0, y.data() + 1, 0, 1);
        const bool failed = std::fabs(actual - expected) > 1e-5 * std::max(1.0, std::fabs(expected));
        num_failed += failed;
        if (verbose || failed) {
            printf("f8_e4m3 dot n=%d:                  %s (ref=%f got=%f)\n", n, RESULT_STR[failed], expected, actual);
        }
    }

    for (uint8_t code : {0x7F, 0xFF}) {
        std::vector<uint8_t> x(65, 0);
        std::vector<float> y(65, 1.0f);
        x[0] = x.back() = code;
        float actual;
        traits_cpu->vec_dot(x.size(), &actual, 0, x.data(), 0, y.data(), 0, 1);
        num_failed += !std::isnan(actual);
    }

    if (verbose || num_failed) {
        printf("f8_e4m3 exhaustive conversion:      %s (%d failures)\n", RESULT_STR[num_failed != 0], num_failed);
    }
    return num_failed;
}

static int test_vec_dot_q(bool verbose) {
    int num_failed = 0;

    const size_t test_size = 32 * 128;

    std::vector<float> test_data(test_size);
    std::vector<float> test_data2(test_size);
    std::vector<float> test_data3(test_size);
    std::vector<float> test_data4(test_size);

    generate_data(0.0, test_data.size(), test_data.data());
    generate_data(1.0, test_data2.size(), test_data2.data());
    generate_data(3.0, test_data3.size(), test_data3.data(), 1.0f);
    generate_data(4.0, test_data4.size(), test_data4.data(), 1.5f);

    for (int i = 0; i < GGML_TYPE_COUNT; i++) {
        ggml_type type = (ggml_type) i;
        const auto * qfns = ggml_get_type_traits(type);
        const auto * qfns_cpu = ggml_get_type_traits_cpu(type);

        // deprecated - skip
        if (qfns->blck_size == 0) {
            continue;
        }

        const ggml_type ei = (ggml_type)i;

        printf("Testing %s\n", ggml_type_name((ggml_type) i));
        ggml_quantize_init(ei);

        if (qfns_cpu->from_float && qfns->to_float) {
            const float total_error = total_quantization_error(qfns, qfns_cpu, test_size, test_data.data());
            const float max_quantization_error =
                type == GGML_TYPE_Q1_0    ? MAX_QUANTIZATION_TOTAL_ERROR_BINARY :
                type == GGML_TYPE_TQ1_0   ? MAX_QUANTIZATION_TOTAL_ERROR_TERNARY :
                type == GGML_TYPE_TQ2_0   ? MAX_QUANTIZATION_TOTAL_ERROR_TERNARY :
                type == GGML_TYPE_Q2_0    ? MAX_QUANTIZATION_TOTAL_ERROR_TERNARY :
                type == GGML_TYPE_PTQ1_0  ? MAX_QUANTIZATION_TOTAL_ERROR_TERNARY :
                type == GGML_TYPE_TQ1_58  ? MAX_QUANTIZATION_TOTAL_ERROR_TERNARY :
                type == GGML_TYPE_Q2_K    ? MAX_QUANTIZATION_TOTAL_ERROR_2BITS :
                type == GGML_TYPE_IQ2_S   ? MAX_QUANTIZATION_TOTAL_ERROR_2BITS :
                type == GGML_TYPE_Q3_K    ? MAX_QUANTIZATION_TOTAL_ERROR_3BITS :
                type == GGML_TYPE_IQ3_S   ? MAX_QUANTIZATION_TOTAL_ERROR_3BITS :
                type == GGML_TYPE_IQ3_XXS ? MAX_QUANTIZATION_TOTAL_ERROR_3BITS_XXS :
                type == GGML_TYPE_NVFP4 || type == GGML_TYPE_FP4 ? MAX_QUANTIZATION_TOTAL_ERROR_FP4 : MAX_QUANTIZATION_TOTAL_ERROR;
            bool failed = !(total_error < max_quantization_error);
            num_failed += failed;
            if (failed || verbose) {
                printf("%5s absolute quantization error:    %s (%f)\n", ggml_type_name(type), RESULT_STR[failed], total_error);
            }

            const float reference_error = reference_quantization_error(qfns, qfns_cpu, test_size, test_data.data());
            failed = !(reference_error < MAX_QUANTIZATION_REFERENCE_ERROR);
            num_failed += failed;
            if (failed || verbose) {
                printf("%5s reference implementation error: %s (%f)\n", ggml_type_name(type), RESULT_STR[failed], reference_error);
            }

            const float vec_dot_error = dot_product_error(qfns_cpu, type, test_size, test_data.data(), test_data2.data(), nullptr, nullptr, 1);
            const float max_allowed_error = type == GGML_TYPE_Q2_K || type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_XXS ||
                type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ2_S
                ? MAX_DOT_PRODUCT_ERROR_LOWBIT
                : type == GGML_TYPE_Q1_0
                ? MAX_DOT_PRODUCT_ERROR_BINARY
                : type == GGML_TYPE_TQ1_0 || type == GGML_TYPE_TQ2_0 || type == GGML_TYPE_Q2_0 || type == GGML_TYPE_PTQ1_0 || type == GGML_TYPE_TQ1_58
                ? MAX_DOT_PRODUCT_ERROR_TERNARY
                : type == GGML_TYPE_NVFP4 || type == GGML_TYPE_FP4
                ? MAX_DOT_PRODUCT_ERROR_FP4
                : MAX_DOT_PRODUCT_ERROR;
            failed = !(vec_dot_error < max_allowed_error);
            num_failed += failed;
            if (failed || verbose) {
                printf("%5s dot product error:              %s (%f)\n", ggml_type_name(type), RESULT_STR[failed], vec_dot_error);
            }

            // Test nrc=2 path for types that support it
            if (qfns_cpu->nrows == 2) {
                const float vec_dot_error_nrc2 = dot_product_error(qfns_cpu, type, test_size, test_data.data(), test_data2.data(), test_data3.data(), test_data4.data(), 2);
                failed = !(vec_dot_error_nrc2 < max_allowed_error);
                num_failed += failed;
                if (failed || verbose) {
                    printf("%5s dot product error (nrc=2):    %s (%f)\n", ggml_type_name(type), RESULT_STR[failed], vec_dot_error_nrc2);
                }
            }
        }
    }

    return num_failed;
}

// q8_0 nrc=2: bytes 0-7,16-23 and bytes 8-15,24-31 of a block nearly cancel (+-2e5 each, small block sum), so fp32 conversion of the partial sums loses precision.
// Adjacent blocks use different scales, odd block count tests the tail.
static int test_vec_dot_q8_0_nrc2_cancel(bool verbose) {
    const auto * qfns_cpu = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    if (qfns_cpu->nrows != 2) {
        return 0;
    }

    struct block_q8_0 {
        ggml_fp16_t d;
        int8_t qs[32];
    };

    const int nb = 129;
    const int n  = nb * 32;
    GGML_ASSERT(ggml_row_size(GGML_TYPE_Q8_0, n) == nb * sizeof(block_q8_0));

    uint32_t seed = 12345;
    const auto rnd = [&seed](int lo, int hi) {
        seed = seed * 1664525u + 1013904223u;
        return lo + (int) ((seed >> 8) % (uint32_t) (hi - lo + 1));
    };

    std::vector<block_q8_0> x(2 * nb);
    std::vector<block_q8_0> y(2 * nb);
    for (int r = 0; r < 2; ++r) {
        for (int i = 0; i < nb; ++i) {
            block_q8_0 & bx = x[r * nb + i];
            block_q8_0 & by = y[r * nb + i];
            bx.d = ggml_fp32_to_fp16(0.01f * (1 + (i + r) % 7));
            by.d = ggml_fp32_to_fp16(0.02f * (1 + (2 * i + r) % 5));
            for (int j = 0; j < 32; ++j) {
                bx.qs[j] = ((j / 8) % 2 ? -1 : 1) * rnd(100, 127);
                by.qs[j] = rnd(100, 127);
            }
        }
    }

    const size_t bs = 16;
    std::vector<float> s(bs + 2, INFINITY);
    qfns_cpu->vec_dot(n, s.data(), bs, x.data(), nb * sizeof(block_q8_0), y.data(), nb * sizeof(block_q8_0), 2);

    int num_failed = 0;
    for (int ry = 0; ry < 2; ++ry) {
        for (int rx = 0; rx < 2; ++rx) {
            double ref = 0;
            double ref_abs = 0;
            for (int i = 0; i < nb; ++i) {
                const block_q8_0 & bx = x[rx * nb + i];
                const block_q8_0 & by = y[ry * nb + i];
                int sumi = 0;
                for (int j = 0; j < 32; ++j) {
                    sumi += bx.qs[j] * by.qs[j];
                }
                const double c = (double) ggml_fp16_to_fp32(bx.d) * ggml_fp16_to_fp32(by.d) * sumi;
                ref += c;
                ref_abs += std::fabs(c);
            }
            const float got = s[ry * bs + rx];
            const double err = std::fabs(got - ref) / ref_abs;
            const bool failed = !(err < 1e-6);
            num_failed += failed;
            if (failed || verbose) {
                printf(" q8_0 nrc=2 cancellation [%d][%d]:  %s (ref=%f got=%f rel_err=%g)\n", ry, rx, RESULT_STR[failed], ref, got, err);
            }
        }
    }

    return num_failed;
}

// In every group, all values with importance are equal, and the max (0) has none.
// The scale search in make_qkx3_quants then fits min == max and passes inf/nan to nearest_int (#29804).
static int test_quantize_imatrix_degenerate(bool verbose) {
    const int64_t n = 256;
    std::vector<float> x(n);
    std::vector<float> imatrix(n);
    std::vector<float> out(n);
    int num_failed = 0;

    printf("Testing degenerate imatrix:\n");
    for (ggml_type type : {GGML_TYPE_Q2_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q4_1, GGML_TYPE_Q5_1}) {
        const int64_t group = type == GGML_TYPE_Q2_K ? 16 : 32;
        for (int64_t i = 0; i < n; ++i) {
            const int64_t g = i / group;
            const int64_t p = i % group;
            const bool important = p % 3 == 1;
            x[i] = important ? -0.02f*(g + 1) : (p % 2 ? -1.0f : 0.0f);
            imatrix[i] = important ? 1.0f : 0.0f;
        }
        printf("  - %s\n", ggml_type_name(type));

        std::vector<uint8_t> q(ggml_row_size(type, n));
        ggml_quantize_init(type);
        ggml_quantize_chunk(type, x.data(), q.data(), 0, 1, n, imatrix.data());
        ggml_get_type_traits(type)->to_float(q.data(), out.data(), n);

        const bool failed = !std::all_of(out.begin(), out.end(), [](float v) { return std::isfinite(v); });
        num_failed += failed;
        if (failed || verbose) {
            printf("%5s imatrix degenerate groups:      %s\n", ggml_type_name(type), RESULT_STR[failed]);
        }
    }

    return num_failed;
}

// Weights that are already ternary with one scale per 128 elements must survive a
// PTQ1_0 round trip exactly. The scales are exact in fp16, so any difference is a codec bug.
static int test_ptq1_0_roundtrip(bool verbose) {
    const auto * qfns     = ggml_get_type_traits(GGML_TYPE_PTQ1_0);
    const auto * qfns_cpu = ggml_get_type_traits_cpu(GGML_TYPE_PTQ1_0);
    static_assert(GGML_TYPE_PTQ1_0 == 143, "published PTQ1_0 tensor type");
    if (qfns->blck_size != 128 || qfns->type_size != 28 || ggml_blck_size(GGML_TYPE_TQ1_0) != 256) {
        return 1;
    }

    int byte_failures = 0;
    for (int value : {0, 1, -1}) {
        std::vector<float> block(128, (float) value);
        std::vector<uint8_t> encoded(28);
        qfns->from_float_ref(block.data(), encoded.data(), 128);
        // the scale is a ggml_half in host byte order, so compare against the host encoding of 0 or 1
        const ggml_fp16_t d = ggml_fp32_to_fp16(value == 0 ? 0.0f : 1.0f);
        uint8_t d_bytes[2];
        memcpy(d_bytes, &d, sizeof(d_bytes));
        for (size_t i = 0; i < encoded.size(); ++i) {
            const uint8_t expected = i < 24 ? (value == 0 ? 128 : value == 1 ? 255 : 0) :
                                     i < 26 ? (value == 0 ? 127 : value == 1 ? 253 : 0) :
                                     d_bytes[i - 26];
            byte_failures += encoded[i] != expected;
        }
    }
    if (byte_failures || verbose) {
        printf("ptq1_0 published block bytes:        %s (%d differing bytes)\n", RESULT_STR[byte_failures != 0], byte_failures);
    }

    const int n_blocks = 64;
    const int n        = n_blocks * 128;

    std::vector<float>   x(n), y(n);
    std::vector<uint8_t> q(ggml_row_size(GGML_TYPE_PTQ1_0, n));

    uint32_t seed = 1;
    for (int b = 0; b < n_blocks; b++) {
        const float scale = 0.25f * (1 + b % 8);
        for (int i = 0; i < 128; i++) {
            seed = seed * 1103515245u + 12345u;
            x[b*128 + i] = scale * (float) ((int) ((seed >> 16) % 3) - 1);
        }
        x[b*128 + b % 128] = scale; // keep the block maximum at the scale
    }

    qfns_cpu->from_float(x.data(), q.data(), n);
    qfns->to_float(q.data(), y.data(), n);

    int n_diff = 0;
    for (int i = 0; i < n; i++) {
        n_diff += x[i] != y[i];
    }

    const bool failed = n_diff != 0;
    if (failed || verbose) {
        printf("%5s ternary round trip:            %s (%d of %d values differ)\n", ggml_type_name(GGML_TYPE_PTQ1_0), RESULT_STR[failed], n_diff, n);
    }
    return failed || byte_failures != 0;
}

static int test_tq1_58_roundtrip(bool verbose) {
    const auto * qfns     = ggml_get_type_traits(GGML_TYPE_TQ1_58);
    const auto * qfns_cpu = ggml_get_type_traits_cpu(GGML_TYPE_TQ1_58);
    if (qfns->blck_size != 256 || qfns->type_size != 53 || qfns->to_float == nullptr || qfns->from_float_ref == nullptr) {
        return 1;
    }

    const int n_blocks = 32;
    const int n        = n_blocks * 256;
    std::vector<float>   x(n), y(n);
    std::vector<uint8_t> q(ggml_row_size(GGML_TYPE_TQ1_58, n));

    uint32_t seed = 7;
    for (int b = 0; b < n_blocks; b++) {
        const ggml_fp16_t d16 = ggml_fp32_to_fp16(0.25f * (1 + b % 8));
        const float scale = ggml_fp16_to_fp32(d16);
        for (int i = 0; i < 256; i++) {
            seed = seed * 1103515245u + 12345u;
            x[b*256 + i] = scale * (float) ((int) ((seed >> 16) % 3) - 1);
        }
        x[b*256 + b % 256] = scale;
    }

    qfns_cpu->from_float(x.data(), q.data(), n);
    qfns->to_float(q.data(), y.data(), n);
    int n_diff = 0;
    for (int i = 0; i < n; i++) {
        n_diff += x[i] != y[i];
    }
    const bool failed = n_diff != 0;
    if (failed || verbose) {
        printf("%5s ternary round trip:            %s (%d of %d values differ)\n", ggml_type_name(GGML_TYPE_TQ1_58), RESULT_STR[failed], n_diff, n);
    }
    return failed;
}

static int test_tq1_58_imatrix(bool verbose) {
    const auto * qfns = ggml_get_type_traits(GGML_TYPE_TQ1_58);
    const int64_t nrow = 4;
    const int64_t n_per_row = 256;
    std::vector<float> x((size_t) (nrow * n_per_row), 0.1f);
    for (int64_t r = 0; r < nrow; ++r) {
        x[(size_t) (r * n_per_row)] = 1.0f + 0.25f * (float) r;
    }
    // imatrix has one importance weight per input column (length n_per_row), shared across all rows.
    std::vector<float> w((size_t) n_per_row, 0.0f);
    w[0] = 1.0f;
    const size_t row_bytes = ggml_row_size(GGML_TYPE_TQ1_58, n_per_row);
    std::vector<uint8_t> q0((size_t) nrow * row_bytes);
    std::vector<uint8_t> q1(q0.size());
    ggml_quantize_init(GGML_TYPE_TQ1_58);
    ggml_quantize_chunk(GGML_TYPE_TQ1_58, x.data(), q0.data(), 0, nrow, n_per_row, nullptr);
    ggml_quantize_chunk(GGML_TYPE_TQ1_58, x.data(), q1.data(), 0, nrow, n_per_row, w.data());
    std::vector<float> y0((size_t) (nrow * n_per_row)), y1((size_t) (nrow * n_per_row));
    qfns->to_float(q0.data(), y0.data(), nrow * n_per_row);
    qfns->to_float(q1.data(), y1.data(), nrow * n_per_row);
    bool failed = false;
    for (int64_t r = 0; r < nrow; ++r) {
        const float expected = 1.0f + 0.25f * (float) r;
        const size_t base = (size_t) (r * n_per_row);
        if (std::fabs(y1[base + 0] - expected) > 1e-3f ||
            std::fabs(y1[base + 1]) > 1e-4f ||
            std::fabs(y0[base + 1] - 0.1f) > 1e-2f) {
            failed = true;
        }
    }
    if (failed || verbose) {
        printf("%5s imatrix weighting (4 rows):    %s (row3 weighted %f/%f, unweighted %f)\n",
               ggml_type_name(GGML_TYPE_TQ1_58), RESULT_STR[failed], y1[3*256], y1[3*256 + 1], y0[3*256 + 1]);
    }
    return failed;
}

static int test_fp4_and_tq1_58_validate(bool verbose) {
    int num_failed = 0;
    {
        std::vector<float> x(256, 0.5f);
        std::vector<uint8_t> q(ggml_row_size(GGML_TYPE_FP4, 256));
        ggml_get_type_traits(GGML_TYPE_FP4)->from_float_ref(x.data(), q.data(), 256);
        const bool ok_valid = ggml_validate_row_data(GGML_TYPE_FP4, q.data(), q.size());
        // Corrupt the first block's FP16 scale (bytes 0..1) to NaN (0x7E00).
        q[0] = 0x00;
        q[1] = 0x7E;
        const bool ok_nan = !ggml_validate_row_data(GGML_TYPE_FP4, q.data(), q.size());
        const bool failed = !ok_valid || !ok_nan;
        num_failed += failed;
        if (failed || verbose) {
            printf("%5s validate_row_data:             %s\n", ggml_type_name(GGML_TYPE_FP4), RESULT_STR[failed]);
        }
    }
    {
        std::vector<float> x(256, 0.5f);
        std::vector<uint8_t> q(ggml_row_size(GGML_TYPE_TQ1_58, 256));
        ggml_get_type_traits(GGML_TYPE_TQ1_58)->from_float_ref(x.data(), q.data(), 256);
        const bool ok_valid = ggml_validate_row_data(GGML_TYPE_TQ1_58, q.data(), q.size());
        // Corrupt the first block's FP16 scale (bytes 51..52) to NaN (0x7E00).
        q[51] = 0x00;
        q[52] = 0x7E;
        const bool ok_nan = !ggml_validate_row_data(GGML_TYPE_TQ1_58, q.data(), q.size());
        const bool failed = !ok_valid || !ok_nan;
        num_failed += failed;
        if (failed || verbose) {
            printf("%5s validate_row_data:             %s\n", ggml_type_name(GGML_TYPE_TQ1_58), RESULT_STR[failed]);
        }
    }
    return num_failed;
}

static int test_tq1_58_cpu_cache(bool verbose) {
    const auto * tq1 = ggml_get_type_traits_cpu(GGML_TYPE_TQ1_58);
    const auto * q8k = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
    if (tq1 == nullptr || q8k == nullptr || tq1->vec_dot == nullptr || q8k->from_float == nullptr) {
        return 1;
    }

    const int nblocks = 8;
    const int n       = nblocks * 256;
    const size_t row_bytes = ggml_row_size(GGML_TYPE_TQ1_58, n);
    const size_t blk_bytes = ggml_type_size(GGML_TYPE_TQ1_58);
    std::vector<float> xa(n), xb(n), yf(n);
    for (int i = 0; i < n; ++i) {
        xa[i] = (i % 3 == 0) ? 0.5f : (i % 3 == 1 ? -0.25f : 0.0f);
        xb[i] = (i % 3 == 0) ? -0.5f : (i % 3 == 1 ? 0.25f : 0.0f);
        yf[i] = 0.01f * (float) ((i % 17) - 8);
    }

    std::vector<uint8_t> qa(row_bytes);
    std::vector<uint8_t> qb(row_bytes);
    std::vector<uint8_t> qy(ggml_row_size(GGML_TYPE_Q8_K, n));
    tq1->from_float(xa.data(), qa.data(), n);
    tq1->from_float(xb.data(), qb.data(), n);
    q8k->from_float(yf.data(), qy.data(), n);

    // 1. Full in-place overwrite (signature change)
    float s_a = 0.0f, s_b = 0.0f, s_ref = 0.0f;
    tq1->vec_dot(n, &s_a, sizeof(float), qa.data(), 0, qy.data(), 0, 1);
    memcpy(qa.data(), qb.data(), qa.size());
    tq1->vec_dot(n, &s_b, sizeof(float), qa.data(), 0, qy.data(), 0, 1);
    tq1->vec_dot(n, &s_ref, sizeof(float), qb.data(), 0, qy.data(), 0, 1);

    const float tol = 1e-4f * std::max(1.0f, std::fabs(s_ref));
    bool failed = std::fabs(s_b - s_ref) > tol || std::fabs(s_a - s_ref) <= tol;

    // 2. Scale-only mutation on block 0 (qs untouched, only fp16 scale d doubled)
    std::vector<uint8_t> qs_mod = qb;
    float s_scale_before = 0.0f, s_scale_after = 0.0f;
    tq1->vec_dot(n, &s_scale_before, sizeof(float), qs_mod.data(), 0, qy.data(), 0, 1);
    {
        ggml_fp16_t d16;
        memcpy(&d16, qs_mod.data() + 51, sizeof(d16));
        d16 = ggml_fp32_to_fp16(ggml_fp16_to_fp32(d16) * 2.0f);
        memcpy(qs_mod.data() + 51, &d16, sizeof(d16));
    }
    tq1->vec_dot(n, &s_scale_after, sizeof(float), qs_mod.data(), 0, qy.data(), 0, 1);
    std::vector<uint8_t> qs_mod_copy = qs_mod;
    float s_scale_ref = 0.0f;
    tq1->vec_dot(n, &s_scale_ref, sizeof(float), qs_mod_copy.data(), 0, qy.data(), 0, 1);
    if (std::fabs(s_scale_after - s_scale_ref) > tol || std::fabs(s_scale_after - s_scale_before) <= tol) {
        failed = true;
    }

    // 3. Partial-row mutation on an unsampled block (block 1 of 8) via ggml_backend_tensor_set,
    //    and host from_ptr buffer free invalidation (mmap unload path).
    {
        ggml_init_params p = { /*mem_size=*/ 1024 * 1024, /*mem_buffer=*/ nullptr, /*no_alloc=*/ true };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_TQ1_58, n);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
        tq1->from_float(xa.data(), qa.data(), n);
        ggml_backend_tensor_set(t, qa.data(), 0, row_bytes);

        float s_before = 0.0f, s_after = 0.0f, s_expected = 0.0f;
        tq1->vec_dot(n, &s_before, sizeof(float), t->data, 0, qy.data(), 0, 1);
        // Mutate ONLY block 1 (offset > 0, not in {0, 4, 7} sampled blocks) so signature does not change;
        // interval-overlap invalidation in ggml_backend_tensor_set must evict the cached row.
        ggml_backend_tensor_set(t, qb.data() + 1 * blk_bytes, 1 * blk_bytes, blk_bytes);
        tq1->vec_dot(n, &s_after, sizeof(float), t->data, 0, qy.data(), 0, 1);
        std::vector<uint8_t> q_expected = qa;
        memcpy(q_expected.data() + 1 * blk_bytes, qb.data() + 1 * blk_bytes, blk_bytes);
        tq1->vec_dot(n, &s_expected, sizeof(float), q_expected.data(), 0, qy.data(), 0, 1);
        if (std::fabs(s_after - s_expected) > tol || std::fabs(s_after - s_before) <= tol) {
            if (verbose) {
                printf("  partial-row set_tensor invalidation FAILED (before=%f after=%f expected=%f)\n", s_before, s_after, s_expected);
            }
            failed = true;
        }
        ggml_backend_buffer_free(buf);

        // Verify from_ptr (mmap-style) buffer free also invalidates cached rows on unsampled block 1.
        alignas(64) std::vector<uint8_t> raw_storage(row_bytes + 64, 0);
        uintptr_t aligned_addr = ((uintptr_t) raw_storage.data() + 31u) & ~(uintptr_t) 31u;
        uint8_t * mapped_ptr = (uint8_t *) aligned_addr;
        memcpy(mapped_ptr, qa.data(), row_bytes);
        ggml_backend_buffer_t mapped_buf = ggml_backend_cpu_buffer_from_ptr(mapped_ptr, row_bytes);
        float s_map_before = 0.0f, s_map_after = 0.0f;
        tq1->vec_dot(n, &s_map_before, sizeof(float), mapped_ptr, 0, qy.data(), 0, 1);
        ggml_backend_buffer_free(mapped_buf);
        memcpy(mapped_ptr + 1 * blk_bytes, qb.data() + 1 * blk_bytes, blk_bytes);
        tq1->vec_dot(n, &s_map_after, sizeof(float), mapped_ptr, 0, qy.data(), 0, 1);
        if (std::fabs(s_map_after - s_expected) > tol || std::fabs(s_map_after - s_map_before) <= tol) {
            if (verbose) {
                printf("  from_ptr free invalidation FAILED (before=%f after=%f expected=%f)\n", s_map_before, s_map_after, s_expected);
            }
            failed = true;
        }
        ggml_free(ctx);
    }

    // 4. Multi-threaded stress: concurrent vec_dot readers while another thread repeatedly
    //    populates and frees a separate host buffer (triggering range invalidation).
    {
        std::atomic<bool> stop{false};
        std::atomic<bool> bad{false};
        std::vector<std::thread> readers;
        for (int th = 0; th < 4; ++th) {
            readers.emplace_back([&]() {
                while (!stop.load(std::memory_order_relaxed)) {
                    float val = 0.0f;
                    tq1->vec_dot(n, &val, sizeof(float), qb.data(), 0, qy.data(), 0, 1);
                    if (std::fabs(val - s_ref) > tol) {
                        bad.store(true, std::memory_order_relaxed);
                    }
                }
            });
        }
        alignas(64) uint8_t scratch_raw[4096];
        uintptr_t scratch_addr = ((uintptr_t) scratch_raw + 31u) & ~(uintptr_t) 31u;
        uint8_t * scratch = (uint8_t *) scratch_addr;
        memcpy(scratch, qa.data(), row_bytes);
        for (int iter = 0; iter < 64; ++iter) {
            ggml_backend_buffer_t tmp_buf = ggml_backend_cpu_buffer_from_ptr(scratch, row_bytes);
            float tmp_s = 0.0f;
            tq1->vec_dot(n, &tmp_s, sizeof(float), scratch, 0, qy.data(), 0, 1);
            ggml_backend_buffer_free(tmp_buf);
        }
        stop.store(true, std::memory_order_relaxed);
        for (auto & th : readers) {
            th.join();
        }
        if (bad.load()) {
            failed = true;
        }
    }

    if (failed || verbose) {
        printf("%5s CPU row cache invalidation:    %s (a=%f, b=%f, ref=%f)\n",
               ggml_type_name(GGML_TYPE_TQ1_58), RESULT_STR[failed], s_a, s_b, s_ref);
    }
    return failed;
}

static int test_tq1_58_cpu_range_cache(bool verbose) {
    const auto * tq1 = ggml_get_type_traits_cpu(GGML_TYPE_TQ1_58);
    const auto * q8k = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
    if (tq1 == nullptr || q8k == nullptr || tq1->vec_dot == nullptr || q8k->from_float == nullptr) {
        return 1;
    }

    const int nblocks = 8;
    const int n       = nblocks * 256;
    const int nrows   = 4;
    const size_t row_bytes = ggml_row_size(GGML_TYPE_TQ1_58, n);
    std::vector<float> yf(n);
    for (int i = 0; i < n; ++i) {
        yf[i] = 0.01f * (float) ((i % 19) - 9);
    }
    std::vector<uint8_t> qy(ggml_row_size(GGML_TYPE_Q8_K, n));
    q8k->from_float(yf.data(), qy.data(), n);

    std::vector<uint8_t> rows((size_t) nrows * row_bytes);
    std::vector<float> ref(nrows);
    for (int r = 0; r < nrows; ++r) {
        std::vector<float> xf(n);
        for (int i = 0; i < n; ++i) {
            xf[i] = 0.5f * std::cos(0.03f * (float) (i + 7 * r)) + 0.2f * (float) (r - 1);
        }
        tq1->from_float(xf.data(), rows.data() + (size_t) r * row_bytes, n);
        tq1->vec_dot(n, &ref[r], sizeof(float), rows.data() + (size_t) r * row_bytes, 0, qy.data(), 0, 1);
    }

    ggml_init_params ip = { 16 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * src1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, 1);
    ggml_tensor * src0 = ggml_new_tensor_2d(ctx, GGML_TYPE_TQ1_58, n, nrows);
    ggml_tensor * dst  = ggml_mul_mat(ctx, src0, src1);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);

    ggml_backend_t backend = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(backend, 4);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(src1, yf.data(), 0, ggml_nbytes(src1));
    ggml_backend_tensor_set(src0, rows.data(), 0, ggml_nbytes(src0));

    std::vector<float> out(nrows);
    ggml_backend_graph_compute(backend, gf);
    ggml_backend_tensor_get(dst, out.data(), 0, ggml_nbytes(dst));
    const float tol = 1e-4f * std::max(1.0f, std::fabs(ref[0]));
    bool failed = false;
    for (int r = 0; r < nrows; ++r) {
        if (std::fabs(out[r] - ref[r]) > tol) {
            failed = true;
        }
    }

    // Mutate one row through the backend API and verify range invalidation refreshes the shadow.
    std::vector<uint8_t> alt(row_bytes);
    {
        std::vector<float> xf(n);
        for (int i = 0; i < n; ++i) {
            xf[i] = -0.4f * std::sin(0.05f * (float) i);
        }
        tq1->from_float(xf.data(), alt.data(), n);
    }
    float alt_ref = 0.0f;
    tq1->vec_dot(n, &alt_ref, sizeof(float), alt.data(), 0, qy.data(), 0, 1);
    const int mutate_row = 2;
    ggml_backend_tensor_set(src0, alt.data(), (size_t) mutate_row * row_bytes, row_bytes);
    ggml_backend_graph_compute(backend, gf);
    ggml_backend_tensor_get(dst, out.data(), 0, ggml_nbytes(dst));
    if (std::fabs(out[mutate_row] - alt_ref) > tol) {
        failed = true;
    }
    for (int r = 0; r < nrows; ++r) {
        if (r != mutate_row && std::fabs(out[r] - ref[r]) > tol) {
            failed = true;
        }
    }

    // Concurrent readers of the range-cached tensor while the main thread repeatedly
    // invalidates and re-prepares the range through backend tensor writes and graph computes.
    {
        ggml_backend_tensor_set(src0, rows.data(), 0, ggml_nbytes(src0));
        ggml_backend_graph_compute(backend, gf);
        std::atomic<bool> stop{false};
        std::atomic<bool> bad{false};
        std::vector<std::thread> readers;
        for (int th = 0; th < 4; ++th) {
            readers.emplace_back([&]() {
                while (!stop.load(std::memory_order_relaxed)) {
                    for (int r = 0; r < nrows; ++r) {
                        float got = 0.0f;
                        tq1->vec_dot(n, &got, sizeof(float), (const uint8_t *) src0->data + (size_t) r * row_bytes, 0, qy.data(), 0, 1);
                        if (std::fabs(got - ref[r]) > tol) {
                            bad.store(true, std::memory_order_relaxed);
                        }
                    }
                }
            });
        }
        for (int iter = 0; iter < 16; ++iter) {
            ggml_backend_tensor_set(src0, rows.data() + (size_t) mutate_row * row_bytes, (size_t) mutate_row * row_bytes, row_bytes);
            ggml_backend_graph_compute(backend, gf);
        }
        stop.store(true, std::memory_order_relaxed);
        for (auto & th : readers) {
            th.join();
        }
        if (bad.load()) {
            failed = true;
        }
    }

    // Growing range at the same base address: register a 2-row prefix view first,
    // then compute the full 4-row tensor and verify all 4 rows + mutation of row 3.
    {
        ggml_init_params vp = { 16 * 1024 * 1024, nullptr, true };
        ggml_context * vctx = ggml_init(vp);
        ggml_tensor * v_src1 = ggml_new_tensor_2d(vctx, GGML_TYPE_F32, n, 1);
        ggml_tensor * v_src0 = ggml_new_tensor_2d(vctx, GGML_TYPE_TQ1_58, n, nrows);
        ggml_tensor * v_prefix = ggml_view_2d(vctx, v_src0, n, 2, row_bytes, 0);
        ggml_tensor * v_sub    = ggml_view_2d(vctx, v_src0, n, 2, row_bytes, row_bytes);
        ggml_tensor * v_dst_pre  = ggml_mul_mat(vctx, v_prefix, v_src1);
        ggml_tensor * v_dst_full = ggml_mul_mat(vctx, v_src0,   v_src1);
        ggml_tensor * v_dst_sub  = ggml_mul_mat(vctx, v_sub,    v_src1);

        ggml_cgraph * gf_pre  = ggml_new_graph(vctx);
        ggml_cgraph * gf_full = ggml_new_graph(vctx);
        ggml_cgraph * gf_sub  = ggml_new_graph(vctx);
        ggml_build_forward_expand(gf_pre,  v_dst_pre);
        ggml_build_forward_expand(gf_full, v_dst_full);
        ggml_build_forward_expand(gf_sub,  v_dst_sub);

        ggml_backend_buffer_t vbuf = ggml_backend_alloc_ctx_tensors(vctx, backend);
        ggml_backend_tensor_set(v_src1, yf.data(), 0, ggml_nbytes(v_src1));
        ggml_backend_tensor_set(v_src0, rows.data(), 0, ggml_nbytes(v_src0));

        // 1. Register small prefix [0..1] first
        std::vector<float> out2(2), out4(nrows);
        ggml_backend_graph_compute(backend, gf_pre);
        ggml_backend_tensor_get(v_dst_pre, out2.data(), 0, ggml_nbytes(v_dst_pre));
        if (std::fabs(out2[0] - ref[0]) > tol || std::fabs(out2[1] - ref[1]) > tol) {
            failed = true;
        }
        // 2. Grow to full [0..3] at the same base address
        ggml_backend_graph_compute(backend, gf_full);
        ggml_backend_tensor_get(v_dst_full, out4.data(), 0, ggml_nbytes(v_dst_full));
        for (int r = 0; r < nrows; ++r) {
            if (std::fabs(out4[r] - ref[r]) > tol) {
                failed = true;
            }
        }
        // 3. Aligned sub-view [1..2] inside full range must reuse without corruption
        ggml_backend_graph_compute(backend, gf_sub);
        ggml_backend_tensor_get(v_dst_sub, out2.data(), 0, ggml_nbytes(v_dst_sub));
        if (std::fabs(out2[0] - ref[1]) > tol || std::fabs(out2[1] - ref[2]) > tol) {
            failed = true;
        }
        // 4. Mutate row 3 (outside the original 2-row prefix) and row 1 (inside sub-view)
        ggml_backend_tensor_set(v_src0, alt.data(), (size_t) 3 * row_bytes, row_bytes);
        ggml_backend_graph_compute(backend, gf_full);
        ggml_backend_tensor_get(v_dst_full, out4.data(), 0, ggml_nbytes(v_dst_full));
        if (std::fabs(out4[3] - alt_ref) > tol) {
            failed = true;
        }
        ggml_backend_tensor_set(v_src0, alt.data(), (size_t) 1 * row_bytes, row_bytes);
        ggml_backend_graph_compute(backend, gf_sub);
        ggml_backend_tensor_get(v_dst_sub, out2.data(), 0, ggml_nbytes(v_dst_sub));
        if (std::fabs(out2[0] - alt_ref) > tol || std::fabs(out2[1] - ref[2]) > tol) {
            failed = true;
        }

        ggml_backend_buffer_free(vbuf);
        ggml_free(vctx);
    }

    // Separate clean ctx for mul_mat_id range cache test (2 experts x nrows)
    {
        ggml_init_params mp = { 16 * 1024 * 1024, nullptr, true };
        ggml_context * mctx = ggml_init(mp);
        ggml_tensor * id_src0 = ggml_new_tensor_3d(mctx, GGML_TYPE_TQ1_58, n, nrows, 2);
        ggml_tensor * id_src1 = ggml_new_tensor_3d(mctx, GGML_TYPE_F32, n, 1, 1);
        ggml_tensor * id_ids  = ggml_new_tensor_2d(mctx, GGML_TYPE_I32, 2, 1);
        ggml_tensor * id_dst  = ggml_mul_mat_id(mctx, id_src0, id_src1, id_ids);
        ggml_cgraph * gf_id   = ggml_new_graph(mctx);
        ggml_build_forward_expand(gf_id, id_dst);

        ggml_backend_buffer_t mbuf = ggml_backend_alloc_ctx_tensors(mctx, backend);
        std::vector<uint8_t> experts(2 * (size_t) nrows * row_bytes);
        memcpy(experts.data(), rows.data(), (size_t) nrows * row_bytes);
        memcpy(experts.data() + (size_t) nrows * row_bytes, rows.data(), (size_t) nrows * row_bytes);
        memcpy(experts.data() + ((size_t) nrows + 1) * row_bytes, alt.data(), row_bytes);
        const int32_t ids_data[2] = { 0, 1 };
        ggml_backend_tensor_set(id_src0, experts.data(), 0, ggml_nbytes(id_src0));
        ggml_backend_tensor_set(id_src1, yf.data(), 0, ggml_nbytes(id_src1));
        ggml_backend_tensor_set(id_ids,  ids_data,  0, ggml_nbytes(id_ids));

        std::vector<float> id_out(2 * nrows);
        ggml_backend_graph_compute(backend, gf_id);
        ggml_backend_tensor_get(id_dst, id_out.data(), 0, ggml_nbytes(id_dst));
        for (int r = 0; r < nrows; ++r) {
            if (std::fabs(id_out[r] - ref[r]) > tol) {
                failed = true;
            }
            const float exp1 = (r == 1) ? alt_ref : ref[r];
            if (std::fabs(id_out[nrows + r] - exp1) > tol) {
                failed = true;
            }
        }
        ggml_backend_buffer_free(mbuf);
        ggml_free(mctx);
    }

    ggml_backend_buffer_free(buf);
    ggml_backend_free(backend);
    ggml_free(ctx);

    if (failed || verbose) {
        printf("%5s CPU range cache:               %s\n", ggml_type_name(GGML_TYPE_TQ1_58), RESULT_STR[failed]);
    }
    return failed;
}

static int test_quantize_q8_k_signed_max_tie(bool verbose) {
    const auto * q8k = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
    if (q8k == nullptr || q8k->from_float == nullptr) {
        return 1;
    }

    constexpr int n = 256;
    const size_t row_size = ggml_row_size(GGML_TYPE_Q8_K, n);
    std::vector<float> x(n, 0.0f);
    std::vector<uint8_t> y(row_size);
    bool failed = false;

    // The reference uses the first element in memory order for the signed max.
    // Exercise ties whose first occurrence is in a higher SIMD lane than a later one.
    const struct { int first; int second; float first_sign; } cases[] = {
        { 1, 32, -1.0f },
        { 3, 16, -1.0f },
        { 17, 48, -1.0f },
        { 17, 32,  1.0f },
        { 0, 16,  1.0f },
    };
    for (const auto & c : cases) {
        std::fill(x.begin(), x.end(), 0.0f);
        x[c.first]  = c.first_sign;
        x[c.second] = -c.first_sign;
        q8k->from_float(x.data(), y.data(), n);

        const int8_t q_first  = (int8_t) y[4 + c.first];
        const int8_t q_second = (int8_t) y[4 + c.second];
        // The signed max is always quantized to -127 and its opposite to +127.
        const int8_t exp_first  = -127;
        const int8_t exp_second = 127;
        if (q_first != exp_first || q_second != exp_second) {
            if (verbose) {
                printf("  tie case first=%d second=%d sign=%g: q_first=%d q_second=%d (expected %d, %d)\n",
                       c.first, c.second, (double) c.first_sign, (int) q_first, (int) q_second, (int) exp_first, (int) exp_second);
            }
            failed = true;
        }
    }

    if (failed || verbose) {
        printf(" q8_K signed max tie:             %s\n", RESULT_STR[failed]);
    }
    return failed;
}

int main(int argc, char * argv[]) {
    bool verbose = false;

    std::string arg;
    for (int i = 1; i < argc; i++) {
        arg = argv[i];

        if (arg == "-v") {
            verbose = true;
        } else {
            fprintf(stderr, "error: unknown argument: %s\n", arg.c_str());
            return 1;
        }
    }

    ggml_cpu_init();

    int num_failed = 0;

    num_failed += test_vec_dot_f32(verbose);
    num_failed += test_f8_e4m3(verbose);
    num_failed += test_vec_dot_q(verbose);
    num_failed += test_vec_dot_q8_0_nrc2_cancel(verbose);
    num_failed += test_quantize_imatrix_degenerate(verbose);
    num_failed += test_ptq1_0_roundtrip(verbose);
    num_failed += test_tq1_58_roundtrip(verbose);
    num_failed += test_tq1_58_imatrix(verbose);
    num_failed += test_fp4_and_tq1_58_validate(verbose);
    num_failed += test_tq1_58_cpu_cache(verbose);
    num_failed += test_tq1_58_cpu_range_cache(verbose);
    num_failed += test_quantize_q8_k_signed_max_tie(verbose);

    if (num_failed || verbose) {
        printf("%d tests failed\n", num_failed);
    }

    return num_failed > 0;
}
