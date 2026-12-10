#include "anomaly_detector.h"

#include <cmath>
#include <new>

#include "esp_log.h"
#include "esp_timer.h"
#include "sensor_window.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

namespace fedge {
namespace {
const char* kTag = "fedge_ad";
alignas(16) uint8_t g_arena[AnomalyDetector::kArenaSize];
alignas(tflite::MicroInterpreter) uint8_t g_interp_buf[sizeof(tflite::MicroInterpreter)];
}  // namespace

bool AnomalyDetector::Init() {
  const tflite::Model* model = tflite::GetModel(g_model_data);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    ESP_LOGE(kTag, "schema version %lu != %d", (unsigned long)model->version(), TFLITE_SCHEMA_VERSION);
    return false;
  }
  // The exported model uses FULLY_CONNECTED only (ReLU is fused); see
  // results/tinyml/export_report.json "int8_ops".
  static tflite::MicroMutableOpResolver<1> resolver;
  resolver.AddFullyConnected();
  interpreter_ = new (g_interp_buf) tflite::MicroInterpreter(model, resolver, g_arena, kArenaSize);
  if (interpreter_->AllocateTensors() != kTfLiteOk) {
    ESP_LOGE(kTag, "AllocateTensors failed; increase kArenaSize");
    return false;
  }
  TfLiteTensor* in = interpreter_->input(0);
  if (in->type != kTfLiteInt8 || in->dims->data[1] != kInputDim) {
    ESP_LOGE(kTag, "unexpected input tensor");
    return false;
  }
  ESP_LOGI(kTag, "model %u bytes, arena used %u / %u bytes", g_model_data_len,
           (unsigned)interpreter_->arena_used_bytes(), (unsigned)kArenaSize);
  return true;
}

size_t AnomalyDetector::ArenaUsedBytes() const {
  return interpreter_ ? interpreter_->arena_used_bytes() : 0;
}

Detection AnomalyDetector::Run(const float* x) {
  TfLiteTensor* in = interpreter_->input(0);
  for (int i = 0; i < kInputDim; ++i) {
    int q = static_cast<int>(std::lround(x[i] / kInputScale)) + kInputZeroPoint;
    in->data.int8[i] = static_cast<int8_t>(q < -128 ? -128 : (q > 127 ? 127 : q));
  }
  const int64_t t0 = esp_timer_get_time();
  const TfLiteStatus st = interpreter_->Invoke();
  const int64_t dt = esp_timer_get_time() - t0;
  if (st != kTfLiteOk) {
    ESP_LOGE(kTag, "Invoke failed");
    return {NAN, false, dt};
  }
  static float recon[kInputDim];
  const TfLiteTensor* out = interpreter_->output(0);
  for (int i = 0; i < kInputDim; ++i) recon[i] = (out->data.int8[i] - kOutputZeroPoint) * kOutputScale;
  const float mse = ReconstructionMse(x, recon, kInputDim);
  return {mse, mse > kThreshold, dt};
}

}  // namespace fedge
