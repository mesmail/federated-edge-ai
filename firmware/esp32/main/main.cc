// fedge node firmware (ESP-IDF). STATUS: written and host-tested in parts;
// NOT yet built or run on physical ESP32 hardware (see README.md).
//
// 1. Self-test: runs the golden window exported by fedge/tinyml/export.py and
//    prints the score next to the host-computed expected score.
// 2. Latency benchmark: 100 invocations, prints min/mean invoke time.
// 3. Main loop: every sample period, read sensors, push into the window,
//    and score once the window is full. Sensor drivers are stubs.
#include <cmath>
#include <cstdio>

#include "anomaly_detector.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "golden_window.h"
#include "model_data.h"
#include "sensor_window.h"

namespace {
const char* kTag = "fedge";
constexpr int kSamplePeriodMs = 10 * 60 * 1000;  // 10 min, matches training cadence

// PLACEHOLDER: replace with real drivers (e.g. SHT3x temp/RH, SCD4x CO2,
// INA219/PZEM power, PIR-derived occupancy). Returns NaN on read failure,
// which SensorWindow forward-fills. Channel order must match kMean/kStd.
void ReadSensors(float* s) {
  for (int c = 0; c < fedge::kChannels; ++c) s[c] = NAN;
}
}  // namespace

extern "C" void app_main(void) {
  static fedge::AnomalyDetector detector;
  if (!detector.Init()) {
    ESP_LOGE(kTag, "detector init failed");
    return;
  }

  // --- 1. Golden-vector self-test (parity with host INT8 TFLite) ---
  fedge::SensorWindow<fedge::kWindow, fedge::kChannels> win;
  for (int r = 0; r < fedge::kWindow; ++r) win.Push(&fedge::kGoldenRawWindow[r * fedge::kChannels]);
  static float x[fedge::kInputDim];
  win.Standardised(fedge::kMean, fedge::kStd, x);
  fedge::Detection d = detector.Run(x);
  ESP_LOGI(kTag, "golden: score=%.6f expected_int8=%.6f anomaly=%d", d.score,
           fedge::kGoldenExpectedScoreInt8, d.anomaly);

  // --- 2. Latency benchmark ---
  int64_t sum = 0, best = INT64_MAX;
  for (int i = 0; i < 100; ++i) {
    d = detector.Run(x);
    sum += d.invoke_us;
    if (d.invoke_us < best) best = d.invoke_us;
  }
  ESP_LOGI(kTag, "invoke latency over 100 runs: mean=%lld us min=%lld us; arena_used=%u B",
           (long long)(sum / 100), (long long)best, (unsigned)detector.ArenaUsedBytes());

  // --- 3. Main loop ---
  fedge::SensorWindow<fedge::kWindow, fedge::kChannels> live;
  float s[fedge::kChannels];
  while (true) {
    ReadSensors(s);
    if (live.Push(s) && live.Full()) {
      live.Standardised(fedge::kMean, fedge::kStd, x);
      d = detector.Run(x);
      // JSON line; an MQTT publisher (esp-mqtt over TLS) is planned, not implemented.
      printf("{\"score\":%.5f,\"threshold\":%.5f,\"anomaly\":%s,\"invoke_us\":%lld}\n", d.score,
             fedge::kThreshold, d.anomaly ? "true" : "false", (long long)d.invoke_us);
    }
    vTaskDelay(pdMS_TO_TICKS(kSamplePeriodMs));
  }
}
