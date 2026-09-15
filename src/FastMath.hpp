// FastMath.hpp
#ifndef FAST_MATH_HPP
#define FAST_MATH_HPP

#include <cstdint>
#include <cmath>
#include "JetConfig.hpp"

#ifdef ESP32
#include "esp_attr.h"
#define PERF_CRITICAL IRAM_ATTR
#else
#define PERF_CRITICAL 
#endif

// The textured rasteriser is PERF_CRITICAL like the flat one, but which of the two runs is a
// RUNTIME decision (material->diffuseMap != nullptr), so the linker cannot drop it from a scene
// that never textures anything -- it just sits in IRAM. On the S3 that is not a spare resource:
// IRAM-resident code and static data share one D/IRAM region with the framebuffer, and
// drawTexturedTriangle is 11,626 bytes of it. -DJET_TEXTURED_IRAM=0 leaves the function fully
// callable in flash, which costs a scene with textures some fetch stalls and costs a scene
// without them nothing at all. Default 1: no existing build changes.
#ifndef JET_TEXTURED_IRAM
#define JET_TEXTURED_IRAM 1
#endif
#if JET_TEXTURED_IRAM
#define PERF_CRITICAL_TEXTURED PERF_CRITICAL
#else
#define PERF_CRITICAL_TEXTURED
#endif

// The three hottest FLASH-resident Scene functions on the S3, measured with the sampling profiler
// (997 Hz, esp32-perf x1-flat-444, 2026-09-15): prepareFrame 2.6 % of core 0 self time at a 34.7 %
// instruction-fetch stall share and 4,390 bytes of code, cullObject 2.0 % / 15.9 % / 2,306 B,
// rasterizeBandImpl 1.7 % / 17.6 % / 1,438 B. ~8.1 KB total.
//
// Size is the thing to rank by, NOT the stall share. Measured the same day on the same project: a
// 148-byte loop moved to IRAM gained 0.00 fps while a 272-byte one gained +0.75, and the smaller
// one had shown a perfectly convincing 14.3 % stall share -- a hardware stall counter charges an
// interval to the PC where it ENDED, so a short function standing behind a slow one inherits
// stalls it never caused. valley_sky_rows (87 B) shows 32.7 % here and is not a candidate.
//
// Default 0: this costs D/IRAM, which on the S3 is the same region as the framebuffer, and a
// project that is not frame-rate bound should not pay it. No existing build changes.
#ifndef JET_SCENE_HOT_IRAM
#define JET_SCENE_HOT_IRAM 0
#endif
#if JET_SCENE_HOT_IRAM
#define PERF_CRITICAL_SCENE PERF_CRITICAL
#else
#define PERF_CRITICAL_SCENE
#endif

// Scene::reserveQueues makes FIVE std::vector allocations (render queue, buckets, y spans, painter's
// order, band lists). Through plain malloc their placement is the allocator's choice, and on an
// ESP32-S3 with PSRAM that choice ignores the internal-first threshold: measured 2026-09-15
// (esp32-perf, open-ble-iram-general), the caller raised it with heap_caps_malloc_extmem_enable(128 KB)
// immediately before the reserve and the queue still landed in PSRAM at 0x3c1ef2a4 -- while a probe at
// that same point got all five sizes with an explicit MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT, first try.
// A render queue in PSRAM costs that project 6-9 fps mesh-bound (~1 fps column-bound).
//
// JET_QUEUE_CAPS=1 asks for each of the five BY CAPABILITY instead (src/QueueCaps.hpp). The reason a
// capability request reaches memory malloc cannot is a gap in MALLOC_CAP_DEFAULT, not the threshold --
// the header derives it from IDF source. If a queue cannot be placed internally it says so, with the
// size, and takes a general-heap block: a silent PSRAM landing becomes a visible outcome.
//
// Default 0: this changes where a queue lives and how a failure is reported, and a project that is
// not placement-bound should not have that decided for it. No existing build changes.
#ifndef JET_QUEUE_CAPS
#define JET_QUEUE_CAPS 0
#endif

// Optionally define USE_ESP_DSP before including this header to enable DSP-optimized dot product
//#define USE_ESP_DSP 1

#if defined(USE_ESP_DSP) && USE_ESP_DSP == 1
extern "C"
{
#include "dsps.h" // Include ESP32 DSP library
}
#endif

namespace FastMath
{
    inline int64_t initialEstimate(int64_t value)
    {
        // Provide an initial rough estimate for the inverse sqrt using bit shifting or a lookup table
        // Example: use a bit-shifting heuristic or simple fixed-point estimation
        return 1 << 16; // Placeholder value; replace with a better estimate
    }

    inline int64_t PERF_CRITICAL approximateSqrt(int64_t value)
    {
        // Delegated to std::sqrt; the FPU on every target Jet runs on (Xtensa LX7,
        // ARM Cortex-M/A, x86) makes this a single instruction — no slower than the
        // previous single-Newton-step approximation, and actually correct.
        if (value <= 0) return 0;
        return static_cast<int64_t>(std::sqrt(static_cast<double>(value)));
    }

    inline int64_t initialEstimateFixedPoint(int64_t value, int32_t fixedPointShift)
    {
        // Provide an initial rough estimate for the square root using bit shifting or a lookup table
        return value > 0 ? (1 << (fixedPointShift + 8)) / (value >> (fixedPointShift + 4)) : 1 << (fixedPointShift / 2); // Better initial estimate to reduce flickering
    }

    inline int64_t approximateInverseSqrt(int64_t value)
    {
        // 1/sqrt via std::sqrt; avoids the broken Newton step from the placeholder
        // initial estimate that produced near-constant output.
        if (value <= 0) return 0;
        const double s = std::sqrt(static_cast<double>(value));
        return s > 0.0 ? static_cast<int64_t>(1.0 / s) : 0;
    }

    inline int64_t approximateSqrtFixedPoint(int64_t value, int32_t fixedPointShift)
    {
        // Use a simplified method to find the approximate square root in fixed-point
        int64_t approx = initialEstimateFixedPoint(value, fixedPointShift); // Initial estimate from a LUT or bit-shifting trick
        // Optional refinement to improve precision
        approx = (approx + (value >> fixedPointShift) / approx) >> 1;
        return approx;
    }

    /**
     * @brief Manual implementation of the dot product.
     *
     * Calculates the dot product of two 3D vectors using standard arithmetic.
     *
     * @param nx Normal vector component X
     * @param ny Normal vector component Y
     * @param nz Normal vector component Z
     * @param dirX Directional light component X
     * @param dirY Directional light component Y
     * @param dirZ Directional light component Z
     * @return int32_t Clamped dot product result
     */
    inline int32_t PERF_CRITICAL dotProduct_manual(int32_t nx, int32_t ny, int32_t nz,
                                     int32_t dirX, int32_t dirY, int32_t dirZ)
    {
        int32_t dp = nx * dirX + ny * dirY + nz * dirZ;
        return (dp > 0) ? dp : 0; // Clamp to [0, ∞)
    }

    /**
     * @brief DSP-optimized implementation of the dot product.
     *
     * Utilizes the ESP32 DSP library's hardware-accelerated dot product function.
     *
     * @param nx Normal vector component X (scaled to int16_t)
     * @param ny Normal vector component Y (scaled to int16_t)
     * @param nz Normal vector component Z (scaled to int16_t)
     * @param dirX Directional light component X (scaled to int16_t)
     * @param dirY Directional light component Y (scaled to int16_t)
     * @param dirZ Directional light component Z (scaled to int16_t)
     * @return int32_t Clamped dot product result
     */
    inline int32_t dotProduct_dsp(int32_t nx, int32_t ny, int32_t nz,
                                  int32_t dirX, int32_t dirY, int32_t dirZ)
    {
#if defined(USE_ESP_DSP) && USE_ESP_DSP == 1
        // Convert 32-bit integers to 16-bit with scaling if necessary
        // Ensure that nx, ny, nz, dirX, dirY, dirZ are within int16_t range after scaling
        int16_t src1[3] = {static_cast<int16_t>(nx), static_cast<int16_t>(ny), static_cast<int16_t>(nz)};
        int16_t src2[3] = {static_cast<int16_t>(dirX), static_cast<int16_t>(dirY), static_cast<int16_t>(dirZ)};
        int16_t dest = 0;
        int8_t shift = 0; // Adjust shift based on your fixed-point scaling

        // Perform dot product using DSP function
        esp_err_t result = dsps_dotprod_s16(src1, src2, &dest, 3, 1, 1, 1, shift);
        if (result != ESP_OK)
        {
            return 0; // Handle error appropriately, possibly logging or defaulting to 0
        }

        // Convert the result back to 32-bit and clamp
        int32_t dp = static_cast<int32_t>(dest);
        return (dp > 0) ? dp : 0; // Clamp to [0, ∞)
#else
        // If DSP is not enabled, fallback to manual implementation
        return dotProduct_manual(nx, ny, nz, dirX, dirY, dirZ);
#endif
    }

    /**
     * @brief Unified dot product function.
     *
     * Selects the DSP-optimized or manual implementation based on the USE_ESP_DSP define.
     *
     * @param nx Normal vector component X
     * @param ny Normal vector component Y
     * @param nz Normal vector component Z
     * @param dirX Directional light component X
     * @param dirY Directional light component Y
     * @param dirZ Directional light component Z
     * @return int32_t Clamped dot product result
     */
    inline int32_t dotProduct(int32_t nx, int32_t ny, int32_t nz,
                              int32_t dirX, int32_t dirY, int32_t dirZ)
    {
#if defined(USE_ESP_DSP) && USE_ESP_DSP == 1
        return dotProduct_dsp(nx, ny, nz, dirX, dirY, dirZ);
#else
        return dotProduct_manual(nx, ny, nz, dirX, dirY, dirZ);
#endif
    }

} // namespace FastMath

#endif // FAST_MATH_HPP
