"""Audio Command Recognition module (reuses Assignment 2 dataset & nearest-centroid pipeline)."""
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from Assignment2_Audio.audio_utils import features as extract_log_mel
from hub.config import AUDIO_CLASSES, AUDIO_DATASET_PATH
from hub.schemas import AudioResult


class AudioModule:
    """Nearest-centroid classifier on 80-D log-mel clip vectors (40 mean + 40 std), matching mission5_analysis.py."""

    CLIPS_PER_CLASS = 24
    FRAMES_PER_CLIP = 49

    def __init__(self, dataset_path: Path = AUDIO_DATASET_PATH):
        self.dataset_path = Path(dataset_path)
        self.classes: List[str] = list(AUDIO_CLASSES)
        self.clip_feats: Optional[np.ndarray] = None
        self.clip_labels: Optional[np.ndarray] = None
        self.mu: Optional[np.ndarray] = None
        self.sd: Optional[np.ndarray] = None
        self.centroids: Optional[np.ndarray] = None
        self.loaded = False
        self.load_error: Optional[str] = None
        self._load()

    @staticmethod
    def _clip_vectors(feat_3d: np.ndarray) -> np.ndarray:
        """Convert (N, 49, 40) log-mel frames into (N, 80) [mean, std] vectors."""
        return np.concatenate([feat_3d.mean(axis=1), feat_3d.std(axis=1)], axis=1)

    def _load(self) -> None:
        if not self.dataset_path.exists():
            self.load_error = f"Missing audio dataset: {self.dataset_path}"
            return
        try:
            ds = np.load(self.dataset_path)
            feats = ds["features"]
            label_ids = ds["label_id"]
            if "classes" in ds:
                self.classes = [str(c) for c in ds["classes"]]
            n_clips = feats.shape[0] // self.FRAMES_PER_CLIP
            self.clip_feats = feats.reshape(n_clips, self.FRAMES_PER_CLIP, 40).astype(np.float32)
            self.clip_labels = label_ids.reshape(n_clips, self.FRAMES_PER_CLIP)[:, 0].astype(np.int32)

            train_mask = np.array([(cid % self.CLIPS_PER_CLASS) < 16 for cid in range(n_clips)])
            X_all = self._clip_vectors(self.clip_feats)
            X_train = X_all[train_mask]
            y_train = self.clip_labels[train_mask]

            self.mu = X_train.mean(axis=0, keepdims=True)
            self.sd = np.maximum(X_train.std(axis=0, keepdims=True), 1e-8)
            X_tr_norm = (X_train - self.mu) / self.sd
            self.centroids = np.stack([X_tr_norm[y_train == c].mean(axis=0) for c in range(len(self.classes))])
            self.loaded = True
        except Exception as exc:
            self.load_error = f"Failed to initialize audio classifier: {exc}"
            self.loaded = False

    def list_samples(self) -> List[Dict[str, Any]]:
        if not self.loaded or self.clip_labels is None:
            return []
        out = []
        for cid, lid in enumerate(self.clip_labels):
            split = "train" if (cid % self.CLIPS_PER_CLASS) < 16 else "test"
            out.append({"clip_id": cid, "label": self.classes[int(lid)], "split": split})
        return out

    def _classify_frames(self, frames_2d: np.ndarray) -> Dict[str, Any]:
        vec = self._clip_vectors(frames_2d[None, :, :])
        vec_norm = (vec - self.mu) / self.sd
        dists = np.sum((vec_norm[:, None, :] - self.centroids[None, :, :]) ** 2, axis=2)[0]
        pred_idx = int(np.argmin(dists))
        scaled = -dists / max(float(vec_norm.shape[1]) * 0.25, 1.0)
        scaled -= np.max(scaled)
        probs = np.exp(scaled) / np.sum(np.exp(scaled))
        return {
            "predicted_class": self.classes[pred_idx],
            "confidence": round(float(probs[pred_idx]), 4),
            "centroid_distances": {self.classes[i]: round(float(dists[i]), 3) for i in range(len(self.classes))},
        }

    def predict_dataset_clip(self, clip_id: int) -> AudioResult:
        if not self.loaded or self.clip_feats is None or self.clip_labels is None:
            return AudioResult(
                input_source="dataset_sample",
                prediction={},
                status="failure",
                error=self.load_error or "Audio module not loaded",
            )
        if not isinstance(clip_id, int) or not (0 <= clip_id < len(self.clip_feats)):
            return AudioResult(
                input_source="dataset_sample",
                prediction={},
                status="failure",
                error=f"Invalid clip_id {clip_id}; must be integer in 0..{len(self.clip_feats) - 1}",
            )
        pred = self._classify_frames(self.clip_feats[clip_id])
        true_label = self.classes[int(self.clip_labels[clip_id])]
        pred["clip_id"] = clip_id
        pred["true_label"] = true_label
        pred["split"] = "train" if (clip_id % self.CLIPS_PER_CLASS) < 16 else "test"
        pred["is_correct"] = pred["predicted_class"] == true_label
        return AudioResult(input_source="dataset_sample", prediction=pred, status="success")

    def predict_waveform(self, waveform: np.ndarray, fs: int = 16000, source: str = "generated_sample") -> AudioResult:
        if not self.loaded:
            return AudioResult(
                input_source=source,
                prediction={},
                status="failure",
                error=self.load_error or "Audio module not loaded",
            )
        try:
            x = np.asarray(waveform, dtype=np.float32).ravel()
            if x.size < 480:
                raise ValueError(f"Waveform too short ({x.size} samples); need at least 480 samples")
            win = 480 if fs == 16000 else int(0.03 * fs)
            hop = 320 if fs == 16000 else int(0.02 * fs)
            nfft = 512 if fs == 16000 else 256
            frames = extract_log_mel(x, fs=fs, win=win, hop=hop, nfft=nfft, mels=40)
            if frames.shape[0] == 0:
                raise ValueError("No log-mel frames extracted from waveform")
            pred = self._classify_frames(frames)
            pred["frames_extracted"] = int(frames.shape[0])
            return AudioResult(input_source=source, prediction=pred, status="success")
        except Exception as exc:
            return AudioResult(input_source=source, prediction={}, status="failure", error=str(exc))

    def predict_wav_file(self, wav_path: Path) -> AudioResult:
        try:
            with wave.open(str(wav_path), "rb") as w:
                fs = w.getframerate()
                raw = w.readframes(w.getnframes())
                sw = w.getsampwidth()
                if sw != 2:
                    raise ValueError(f"Expected 16-bit PCM WAV, got {sw * 8}-bit")
                arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32767.0
                if w.getnchannels() > 1:
                    arr = arr.reshape(-1, w.getnchannels()).mean(axis=1)
            return self.predict_waveform(arr, fs=fs, source="wav_file")
        except Exception as exc:
            return AudioResult(input_source="wav_file", prediction={}, status="failure", error=str(exc))
