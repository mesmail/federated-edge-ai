// TFLite Micro wrapper for the INT8 autoencoder.
#pragma once
#include <cstddef>
#include <cstdint>

#include "model_data.h"

namespace tflite {
class MicroInterpreter;
}

namespace fedge {

struct Detection {
  float score;     // reconstruction MSE in standardised units
  bool anomaly;    // score > kThreshold
  int64_t invoke_us;
};

class AnomalyDetector {
 public:
  // Arena size is a working assumption; the true requirement is printed by
  // Init() via arena_used_bytes() and must be recorded from real hardware.
  static constexpr size_t kArenaSize = 8 * 1024;

  bool Init();
  // x: standardised window, kInputDim floats.
  Detection Run(const float* x);
  size_t ArenaUsedBytes() const;

 private:
  tflite::MicroInterpreter* interpreter_ = nullptr;
};

}  // namespace fedge
