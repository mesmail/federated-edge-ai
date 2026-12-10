"""TensorFlow Lite export, INT8 quantisation, parity check and C-array generation.

    python -m fedge.tinyml.export --artifact artifacts/node0 --out firmware/esp32/main

Steps:

1. Rebuild the Keras autoencoder from the artifact weights.
2. Convert to FP32 TFLite and to full-integer INT8 TFLite (post-training
   quantisation, representative dataset = the node's own validation windows,
   int8 input and output tensors).
3. Run both with the TFLite interpreter on the node's test windows,
   re-calibrate the threshold on validation windows *with the quantised model*
   (as the device would) and compare detection metrics with the NumPy float
   reference.
4. Record model bytes, operator list, and a tensor-memory estimate.
5. Emit ``model_data.h/.cc`` (flatbuffer as a C array + preprocessing
   constants) for the ESP32 firmware.

Everything here runs on the host. Memory figures are ESTIMATES from the
TFLite model; the true TFLM arena size must be measured on the device with
``interpreter.arena_used_bytes()`` (see firmware/esp32/README.md).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np

from fedge.artifact import ModelArtifact
from fedge.eval.metrics import binary_metrics, safe_auc, threshold_from_validation
from fedge.models.autoencoder import build_autoencoder, reconstruction_error


def to_keras(art: ModelArtifact):
    d = art.weights[0].shape[0]
    model = build_autoencoder(d, art.weights[0].shape[1], art.weights[2].shape[1], 1e-3)
    model.set_weights(art.weights)
    return model


def convert(model, rep_data: np.ndarray | None) -> bytes:
    import tensorflow as tf

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    if rep_data is not None:
        def gen():
            for i in range(min(len(rep_data), 300)):
                yield [rep_data[i:i + 1].astype(np.float32)]
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = gen
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.int8
        conv.inference_output_type = tf.int8
    return conv.convert()


class TFLiteScorer:
    """Scores windows with a TFLite model exactly as the firmware does."""

    def __init__(self, flatbuffer: bytes) -> None:
        import tensorflow as tf

        # Builtin reference kernels, no XNNPACK delegate: closer to what TFLM executes.
        self.interp = tf.lite.Interpreter(
            model_content=flatbuffer, num_threads=1,
            experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
        self.interp.allocate_tensors()
        self.inp = self.interp.get_input_details()[0]
        self.out = self.interp.get_output_details()[0]

    def _q(self, x: np.ndarray, det: dict) -> np.ndarray:
        if det["dtype"] == np.int8:
            s, z = det["quantization"]
            return np.clip(np.round(x / s + z), -128, 127).astype(np.int8)
        return x.astype(np.float32)

    def _dq(self, y: np.ndarray, det: dict) -> np.ndarray:
        if det["dtype"] == np.int8:
            s, z = det["quantization"]
            return (y.astype(np.float32) - z) * s
        return y

    def reconstruct(self, x: np.ndarray) -> np.ndarray:
        self.interp.set_tensor(self.inp["index"], self._q(x[None, :], self.inp))
        self.interp.invoke()
        return self._dq(self.interp.get_tensor(self.out["index"]), self.out)[0]

    def scores(self, X: np.ndarray) -> np.ndarray:
        return np.array([np.mean((self.reconstruct(x) - x) ** 2) for x in X], np.float32)

    def ops(self) -> list[str]:
        return sorted({d["op_name"] for d in self.interp._get_ops_details()})

    def peak_activation_bytes(self) -> int:
        """Largest (input + output) int8 activation pair over consecutive layers.

        For a sequential MLP this is the minimum activation memory a planner
        that reuses buffers can achieve. TFLM adds per-op/runtime overhead on
        top; the real arena size must be measured on hardware.
        """
        dims = []
        for t in self.interp.get_tensor_details():
            shape = list(t["shape"])
            if len(shape) == 2 and shape[0] == 1 and np.dtype(t["dtype"]) == np.int8:
                dims.append(int(shape[1]))
        # tensors appear in graph order for this sequential model; dedupe consecutive repeats
        seq = [d for i, d in enumerate(dims) if i == 0 or d != dims[i - 1]]
        return max((a + b for a, b in zip(seq, seq[1:])), default=0)


def _detection(scores_val, scores_test, y_test, q):
    thr = threshold_from_validation(scores_val, q)
    m = binary_metrics(y_test, scores_test > thr)
    return {"f1": m["f1"], "precision": m["precision"], "recall": m["recall"], "fpr": m["fpr"],
            "auc": safe_auc(y_test, scores_test), "threshold": thr}


def c_array(name: str, data: bytes) -> str:
    rows = [", ".join(f"0x{b:02x}" for b in data[i:i + 12]) for i in range(0, len(data), 12)]
    return f"alignas(16) const unsigned char {name}[] = {{\n  " + ",\n  ".join(rows) + f"\n}};\nconst unsigned int {name}_len = {len(data)};\n"


def write_c_sources(out_dir: Path, tflite_int8: bytes, art: ModelArtifact, scorer: TFLiteScorer,
                    threshold_int8: float) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    s_in, z_in = scorer.inp["quantization"]
    s_out, z_out = scorer.out["quantization"]
    C, W = len(art.channels), art.window
    floats = lambda a: ", ".join(f"{float(v):.6g}f" for v in a)
    header = f"""// AUTO-GENERATED by fedge/tinyml/export.py - do not edit by hand.
// Model trained on SYNTHETIC smart-building data. Constants are this node's
// local calibration (normalisation statistics and threshold).
#pragma once
#include <cstdint>

namespace fedge {{
constexpr int kWindow = {W};
constexpr int kChannels = {C};  // {", ".join(art.channels)}
constexpr int kInputDim = kWindow * kChannels;
extern const float kMean[kChannels];
extern const float kStd[kChannels];
constexpr float kThreshold = {threshold_int8:.8g}f;  // MSE threshold, calibrated with the INT8 model
constexpr float kInputScale = {s_in:.8g}f;
constexpr int kInputZeroPoint = {int(z_in)};
constexpr float kOutputScale = {s_out:.8g}f;
constexpr int kOutputZeroPoint = {int(z_out)};
}}  // namespace fedge

extern const unsigned char g_model_data[];
extern const unsigned int g_model_data_len;
"""
    body = f"""// AUTO-GENERATED by fedge/tinyml/export.py - do not edit by hand.
#include "model_data.h"

namespace fedge {{
const float kMean[kChannels] = {{{floats(art.mean)}}};
const float kStd[kChannels] = {{{floats(art.std)}}};
}}  // namespace fedge

{c_array("g_model_data", tflite_int8)}"""
    (out_dir / "model_data.h").write_text(header)
    (out_dir / "model_data.cc").write_text(body)


def export(artifact_dir: str, out_dir: str, report_path: str | None) -> dict:
    import tensorflow as tf

    tf.keras.utils.set_random_seed(0)
    art = ModelArtifact.load(artifact_dir)
    cal = np.load(Path(artifact_dir) / "calibration.npz")
    Xval, Xte, yte = cal["val"], cal["test"], cal["test_y"]
    model = to_keras(art)
    fb_f32 = convert(model, None)
    fb_i8 = convert(model, Xval)
    q = 0.99
    ref = _detection(reconstruction_error(art.weights, Xval), reconstruction_error(art.weights, Xte), yte, q)
    sc32, sc8 = TFLiteScorer(fb_f32), TFLiteScorer(fb_i8)
    r32 = _detection(sc32.scores(Xval), sc32.scores(Xte), yte, q)
    s8_val, s8_te = sc8.scores(Xval), sc8.scores(Xte)
    r8 = _detection(s8_val, s8_te, yte, q)
    agree = float(np.mean((s8_te > r8["threshold"]) == (reconstruction_error(art.weights, Xte) > ref["threshold"])))

    def lat(scorer):
        x = Xte[0]
        for _ in range(20):
            scorer.reconstruct(x)
        t = []
        for _ in range(500):
            t0 = time.perf_counter()
            scorer.reconstruct(x)
            t.append(time.perf_counter() - t0)
        return float(np.median(t) * 1e6)

    n_params = int(sum(w.size for w in art.weights))
    report = {
        "NOTE": "Host-side results on SYNTHETIC data. No ESP32 hardware measurement has been made.",
        "n_params": n_params,
        "weights_fp32_bytes": 4 * n_params,
        "weights_int8_bytes_approx": n_params,  # int8 weights; biases are int32 in TFLite
        "tflite_fp32_bytes": len(fb_f32),
        "tflite_int8_bytes": len(fb_i8),
        "int8_ops": sc8.ops(),
        "int8_peak_activation_bytes_estimate": sc8.peak_activation_bytes(),
        "n_test_windows": int(len(yte)),
        "detection_numpy_fp32": ref,
        "detection_tflite_fp32": r32,
        "detection_tflite_int8": r8,
        "int8_vs_fp32_decision_agreement": agree,
        "host_tflite_latency_us": {"fp32": lat(sc32), "int8": lat(sc8)},
        "input_quantization": list(map(float, sc8.inp["quantization"])),
        "output_quantization": list(map(float, sc8.out["quantization"])),
    }
    write_c_sources(Path(out_dir), fb_i8, art, sc8, r8["threshold"])
    Path(artifact_dir, "model_int8.tflite").write_bytes(fb_i8)
    Path(artifact_dir, "model_fp32.tflite").write_bytes(fb_f32)
    # Golden test vector for on-device parity checking (firmware self-test).
    gx = Xte[int(np.argmax(yte))] if yte.any() else Xte[0]
    raw = gx.reshape(art.window, -1) * art.std + art.mean
    golden = {"raw_window": raw.round(5).tolist(), "expected_score_int8": float(sc8.scores(gx[None])[0]),
              "expected_score_fp32": float(reconstruction_error(art.weights, gx[None])[0])}
    report["golden"] = {k: v for k, v in golden.items() if k != "raw_window"}
    vals = ", ".join(f"{v:.5f}f" for v in raw.ravel())
    Path(out_dir, "golden_window.h").write_text(
        "// AUTO-GENERATED by fedge/tinyml/export.py. One SYNTHETIC test window (raw units).\n"
        "#pragma once\n#include \"model_data.h\"\nnamespace fedge {\n"
        f"constexpr float kGoldenRawWindow[kInputDim] = {{{vals}}};\n"
        f"constexpr float kGoldenExpectedScoreInt8 = {golden['expected_score_int8']:.8g}f;\n"
        f"constexpr float kGoldenExpectedScoreFp32 = {golden['expected_score_fp32']:.8g}f;\n}}\n")
    Path(artifact_dir, "golden_window.json").write_text(json.dumps(golden, indent=1))
    if report_path:
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        Path(report_path).write_text(json.dumps(report, indent=1))
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", default="artifacts/node0")
    ap.add_argument("--out", default="firmware/esp32/main")
    ap.add_argument("--report", default="results/tinyml/export_report.json")
    a = ap.parse_args()
    print(json.dumps(export(a.artifact, a.out, a.report), indent=1))


if __name__ == "__main__":
    main()
