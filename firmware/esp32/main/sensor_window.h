// Portable (no ESP-IDF / TFLM dependency) sliding-window preprocessing.
// Mirrors fedge/data/dataset.py: forward-fill missing readings, then
// standardise with the node's own mean/std. Unit-tested on the host
// (firmware/esp32/test_host).
#pragma once
#include <cmath>
#include <cstddef>

namespace fedge {

template <int W, int C>
class SensorWindow {
 public:
  // Push one sample (C channels). NaN marks a missing reading, which is
  // replaced by the last valid value of that channel (forward fill).
  // Returns false if a channel has never had a valid reading yet.
  bool Push(const float* sample) {
    for (int c = 0; c < C; ++c) {
      float v = sample[c];
      if (std::isnan(v)) {
        if (!has_last_[c]) return false;
        v = last_[c];
      }
      last_[c] = v;
      has_last_[c] = true;
      buf_[head_][c] = v;
    }
    head_ = (head_ + 1) % W;
    if (count_ < W) ++count_;
    return true;
  }

  bool Full() const { return count_ == W; }

  // Write the standardised window, oldest row first, row-major (W*C floats).
  void Standardised(const float* mean, const float* std_dev, float* out) const {
    for (int i = 0; i < W; ++i) {
      const int r = (head_ + i) % W;  // oldest first once full
      for (int c = 0; c < C; ++c) out[i * C + c] = (buf_[r][c] - mean[c]) / std_dev[c];
    }
  }

 private:
  float buf_[W][C] = {};
  float last_[C] = {};
  bool has_last_[C] = {};
  int head_ = 0;
  int count_ = 0;
};

// Mean squared error between the standardised input x (float, unclipped)
// and the dequantised reconstruction. Using the float input (not the
// int8-clipped one) keeps out-of-range anomalies visible to the score.
float ReconstructionMse(const float* x, const float* recon, int n);

}  // namespace fedge
