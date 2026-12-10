#include "sensor_window.h"

namespace fedge {
float ReconstructionMse(const float* x, const float* recon, int n) {
  double acc = 0.0;
  for (int i = 0; i < n; ++i) {
    const double d = static_cast<double>(recon[i]) - x[i];
    acc += d * d;
  }
  return static_cast<float>(acc / n);
}
}  // namespace fedge
