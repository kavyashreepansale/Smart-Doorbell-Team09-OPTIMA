"""Gesture Recognition module (reuses Assignment 3/4 PTQ8 int8 MLP & team_motion.py)."""
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from Assignment3_4_Gesture.team_motion import CH, WINDOW, get_window, test_list
from hub.config import GESTURE_CLASSES, GESTURE_MODEL_PATH, TEAM_ID
from hub.schemas import GestureResult


class GestureModule:
    """Runs exact integer forward pass matching doorbell_gesture/mlp.h for PTQ8/QAT2 or float32."""

    def __init__(self, model_path: Path = GESTURE_MODEL_PATH, team: int = TEAM_ID):
        self.model_path = Path(model_path)
        self.team = team
        self.classes: List[str] = list(GESTURE_CLASSES)
        self.model_data: Optional[Dict[str, np.ndarray]] = None
        self.kind: str = ""
        self.name: str = ""
        self.bits: int = 8
        self.loaded = False
        self.load_error: Optional[str] = None
        self._test_items = test_list(self.team)
        self._load()

    def _load(self) -> None:
        if not self.model_path.exists():
            self.load_error = f"Missing gesture model: {self.model_path}"
            return
        try:
            d = np.load(self.model_path, allow_pickle=False)
            self.model_data = {k: d[k] for k in d.files}
            self.kind = str(self.model_data["kind"])
            self.name = str(self.model_data["name"])
            self.bits = int(self.model_data["bits"]) if "bits" in self.model_data else 32
            self.loaded = True
        except Exception as exc:
            self.load_error = f"Failed to load gesture model: {exc}"
            self.loaded = False

    @staticmethod
    def _round_half_up(x: np.ndarray) -> np.ndarray:
        """Matches C `floorf(x + 0.5f)` used in mlp.h."""
        return np.floor(x.astype(np.float32) + np.float32(0.5))

    def _forward_int8(self, window_int16: np.ndarray) -> np.ndarray:
        d = self.model_data
        mu = d["mu"].astype(np.float32)
        sd = d["sd"].astype(np.float32)
        x_norm = ((window_int16.astype(np.float32) - mu[None, :]) / sd[None, :]).ravel()
        in_scale0 = np.float32(float(d["in_scale0"]))
        a = np.clip(self._round_half_up(x_norm / in_scale0), -127, 127).astype(np.int32)

        n_layers = 0
        while f"Wq{n_layers}" in d:
            n_layers += 1

        for l in range(n_layers):
            W = d[f"Wq{l}"].astype(np.int32)
            b = d[f"bq{l}"].astype(np.int32)
            acc = b + W @ a
            if l < n_layers - 1:
                req = np.float32(
                    float(d[f"in_scale{l}"]) * float(d[f"w_scale{l}"]) / float(d[f"in_scale{l + 1}"])
                )
                a = np.clip(self._round_half_up(acc.astype(np.float32) * req), 0, 127).astype(np.int32)
            else:
                out_scale = np.float32(float(d[f"in_scale{n_layers - 1}"]) * float(d[f"w_scale{n_layers - 1}"]))
                return acc.astype(np.float32) * out_scale
        return np.zeros(len(self.classes), dtype=np.float32)

    def _forward_float(self, window_int16: np.ndarray) -> np.ndarray:
        d = self.model_data
        mu = d["mu"].astype(np.float32)
        sd = d["sd"].astype(np.float32)
        a = ((window_int16.astype(np.float32) - mu[None, :]) / sd[None, :]).ravel()
        n_layers = 0
        while f"W{n_layers}" in d:
            n_layers += 1
        for l in range(n_layers):
            W = d[f"W{l}"].astype(np.float32)
            b = d[f"b{l}"].astype(np.float32)
            a = W @ a + b
            if l < n_layers - 1:
                a = np.maximum(a, 0.0)
        return a

    def list_test_samples(self) -> List[Dict[str, Any]]:
        return [
            {"test_index": idx, "window_id": int(wid), "label": str(label)}
            for idx, (wid, label) in enumerate(self._test_items)
        ]

    def predict_window(
        self,
        window: np.ndarray,
        input_source: str = "generated_sample",
        true_label: Optional[str] = None,
        window_id: Optional[int] = None,
    ) -> GestureResult:
        if not self.loaded or self.model_data is None:
            return GestureResult(
                input_source=input_source,
                prediction={},
                status="failure",
                error=self.load_error or "Gesture model not loaded",
            )
        try:
            arr = np.asarray(window)
            if arr.shape != (WINDOW, CH):
                raise ValueError(f"Expected window shape ({WINDOW}, {CH}), got {arr.shape}")
            if not np.issubdtype(arr.dtype, np.integer):
                arr = np.clip(np.round(arr), -32768, 32767).astype(np.int16)
            else:
                arr = arr.astype(np.int16)

            scores = self._forward_int8(arr) if self.kind == "int8" else self._forward_float(arr)
            pred_idx = int(np.argmax(scores))
            exp_s = np.exp(scores - np.max(scores))
            probs = exp_s / np.sum(exp_s)
            pred_label = self.classes[pred_idx]

            out: Dict[str, Any] = {
                "predicted_class": pred_label,
                "confidence": round(float(probs[pred_idx]), 4),
                "model_name": self.name,
                "model_kind": self.kind,
                "weight_bits": self.bits,
                "scores": {self.classes[i]: round(float(scores[i]), 4) for i in range(len(self.classes))},
            }
            if window_id is not None:
                out["window_id"] = window_id
            if true_label is not None:
                out["true_label"] = true_label
                out["is_correct"] = pred_label == true_label
            return GestureResult(input_source=input_source, prediction=out, status="success")
        except Exception as exc:
            return GestureResult(input_source=input_source, prediction={}, status="failure", error=str(exc))

    def predict_test_sample(self, test_index: int) -> GestureResult:
        if not isinstance(test_index, int) or not (0 <= test_index < len(self._test_items)):
            return GestureResult(
                input_source="dataset_sample",
                prediction={},
                status="failure",
                error=f"Invalid test_index {test_index}; must be integer in 0..{len(self._test_items) - 1}",
            )
        wid, label = self._test_items[test_index]
        win = get_window(self.team, wid, test=True)
        return self.predict_window(win, input_source="dataset_sample", true_label=label, window_id=int(wid))
