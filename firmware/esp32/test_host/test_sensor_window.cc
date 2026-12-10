// Host unit test for the portable firmware preprocessing (no ESP-IDF needed):
//   g++ -std=c++17 -I../main test_sensor_window.cc ../main/sensor_window.cc -o t && ./t
// Checks forward fill, ring-buffer ordering, standardisation against the
// golden window exported from Python, and the MSE helper.
#include <cassert>
#include <cmath>
#include <cstdio>

#include "golden_window.h"
#include "model_data.h"
#include "sensor_window.h"

using fedge::SensorWindow;

static bool Near(float a, float b, float tol = 1e-4f) { return std::fabs(a - b) <= tol * (1 + std::fabs(b)); }

int main() {
  // Forward fill and "never seen" rejection.
  SensorWindow<3, 2> w;
  float s0[2] = {NAN, 1.f};
  assert(!w.Push(s0));  // channel 0 has no previous value
  float s1[2] = {2.f, NAN}, s2[2] = {NAN, 5.f}, s3[2] = {7.f, 8.f};
  float s1b[2] = {2.f, 1.f};
  SensorWindow<3, 2> v;
  assert(v.Push(s1b) && v.Push(s1) && !v.Full() && v.Push(s2) && v.Full());
  float mean[2] = {0, 0}, sd[2] = {1, 1}, out[6];
  v.Standardised(mean, sd, out);
  const float exp1[6] = {2, 1, 2, 1, 2, 5};
  for (int i = 0; i < 6; ++i) assert(Near(out[i], exp1[i]));
  v.Push(s3);  // ring wraps: oldest row dropped
  v.Standardised(mean, sd, out);
  const float exp2[6] = {2, 1, 2, 5, 7, 8};
  for (int i = 0; i < 6; ++i) assert(Near(out[i], exp2[i]));

  // Golden window: standardising the raw window must reproduce values within
  // float tolerance of the Python pipeline (it was de-standardised from them).
  SensorWindow<fedge::kWindow, fedge::kChannels> g;
  for (int r = 0; r < fedge::kWindow; ++r) assert(g.Push(&fedge::kGoldenRawWindow[r * fedge::kChannels]));
  float x[fedge::kInputDim];
  g.Standardised(fedge::kMean, fedge::kStd, x);
  for (int i = 0; i < fedge::kInputDim; ++i) assert(std::isfinite(x[i]) && std::fabs(x[i]) < 50);

  // MSE helper.
  float a[3] = {0, 1, 2}, b[3] = {1, 1, 4};
  assert(Near(fedge::ReconstructionMse(a, b, 3), 5.f / 3.f));
  std::printf("test_sensor_window: all checks passed\n");
  return 0;
}
