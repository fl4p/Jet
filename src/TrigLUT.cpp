#include "TrigLUT.hpp"
#include "FastMath.hpp"
#include <cmath>
#include <limits>
// JET_TRIG_TABLE_ATTR: placement attribute for the lookup tables (~31 KB of .bss). Empty by default; an ESP32-S3
// build with CONFIG_SPIRAM_ALLOW_BSS_SEG_EXTERNAL_MEMORY passes -DJET_TRIG_TABLE_ATTR=EXT_RAM_BSS_ATTR to keep them out of
// the 341 KB internal DRAM segment (esp32-perf, 2026-09-14: BLE + the scene overflowed it). They are filled lazily and read a
// few hundred times a frame, so a PSRAM line per lookup is in the noise.
#ifdef ESP_PLATFORM
#include "esp_attr.h"
#endif
#ifndef JET_TRIG_TABLE_ATTR
#define JET_TRIG_TABLE_ATTR
#endif

namespace Renderer {

JET_TRIG_TABLE_ATTR int32_t sin_table[ANGLE_MAX];
JET_TRIG_TABLE_ATTR int32_t tan_table[ANGLE_MAX];

#if FLOAT_CAMERA_ANGLES
JET_TRIG_TABLE_ATTR float float_sin_table[FLOAT_SIN_ANGLE_MAX];
#if FLOAT_TAN_CACHE_SCALE > 1
JET_TRIG_TABLE_ATTR float float_tan_table[FLOAT_TAN_ANGLE_MAX];
#endif
#endif

void initializeTrigTables() {
    for (int i = 0; i < ANGLE_MAX; ++i) {
        double radians = i * M_PI / 180.0;
        sin_table[i] = static_cast<int32_t>(std::sin(radians) * FIXED_POINT_SCALE);
        
        // Calculate cos using sin with phase shift
        double cos_val = std::sin((i + 90) * M_PI / 180.0);
        int32_t cos = static_cast<int32_t>(cos_val * FIXED_POINT_SCALE);
        
        // Handle tan() calculation
        if (cos != 0) {
            tan_table[i] = (sin_table[i] * FIXED_POINT_SCALE) / cos;
        } else {
            tan_table[i] = INT32_MAX;
        }
    }

    #if FLOAT_CAMERA_ANGLES
    for (int i = 0; i < FLOAT_SIN_ANGLE_MAX; ++i) {
        double degrees = static_cast<double>(i) / FLOAT_SIN_SUBDIVISIONS;
        double radians = degrees * M_PI / 180.0;
        float_sin_table[i] = static_cast<float>(std::sin(radians));
    }

    #if FLOAT_TAN_CACHE_SCALE > 1
    for (int i = 0; i < FLOAT_TAN_ANGLE_MAX; ++i) {
        double degrees = static_cast<double>(i) / FLOAT_TAN_SUBDIVISIONS;
        double radians = degrees * M_PI / 180.0;
        float cos_val = std::cos(radians);
        if (std::abs(cos_val) > 1e-6) {
            float_tan_table[i] = static_cast<float>(std::sin(radians) / cos_val);
        } else {
            float_tan_table[i] = std::copysign(std::numeric_limits<float>::max(), std::sin(radians));
        }
    }
    #endif
    #endif
}

} // namespace Renderer
