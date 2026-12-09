# backtalk: talk to your Claude Code agent out loud.
# Copyright (C) 2026 Jared Rhodenizer
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Voice ID: who is speaking on a phone call, as numbers only.

Every phone utterance is turned into a speaker embedding (a unit vector)
and scored, by cosine, against the owner's stored voiceprint. Three
outcomes: "match", "no_match", "unsure". Unsure is NOT the owner: no
voiceprint, too little speech, a failed embedding and a score between the
two cut-offs all come back unsure (fail closed).

NO AUDIO IS EVER WRITTEN ANYWHERE. Enrollment takes each utterance's
embedding in memory and keeps only that; the pcm is never stored, and the
file on disk holds the L2-normalised mean of the embeddings. The file
lives outside every git repo (config voiceprint_path). The bus file
.voice_voiceprint carries the status only, never a vector.

Speaker verification is not anti-spoofing: a recording of the owner's
voice played back would pass. Accepted for kids in a car (spec 9).

THE MODEL. WeSpeaker ResNet34 trained on VoxCeleb, the project's own ONNX
export, from https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34
(revision ff1ac5bca8ef11e90662b879aa923979e0bd277b, file
voxceleb_resnet34.onnx, card licence Apache-2.0, sha256
9fea6516d7ad6bf0a76c7689f5a49b65d330fad6dde96c91bb4435ffbfe056a1). It is
never committed: it sits in a per-user folder outside every repo,
%LOCALAPPDATA%\\backtalk\\models\\wespeaker\\ on Windows. The hash is checked
before the file is loaded, and it is loaded only by onnxruntime on the
CPU. A missing or different file means no embedder, so every verdict is
unsure. Features: 80-bin Kaldi fbank, 25 ms / 10 ms, hamming window, no
dither, on int16-scaled samples, then per-utterance mean subtraction, as
WeSpeaker's own inference does.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from typing import Literal, Protocol

import numpy as np

from backtalk import signals
from backtalk.vlog import log

Verdict = Literal["match", "no_match", "unsure"]

MODEL_ID = "wespeaker-voxceleb-resnet34-onnx@9fea6516"
MODEL_SHA256 = ("9fea6516d7ad6bf0a76c7689f5a49b65"
                "d330fad6dde96c91bb4435ffbfe056a1")
MODEL_FILE = "voxceleb_resnet34.onnx"
SAMPLE_RATE = 16000

# Enrollment rules (spec 6.5, plan Task 3.2).
DESK_MIN_UTTERANCE_S = 2.0
DESK_UTTERANCES = 6
DESK_TOTAL_S = 30.0
CAR_UTTERANCES = 4
WINDOW_ALREADY_OPEN = "an enrollment window is already open"


def default_model_path() -> str:
    base = os.environ.get("LOCALAPPDATA") or os.path.join(
        os.path.expanduser("~"), ".local", "share")
    return os.path.join(base, "backtalk", "models", "wespeaker", MODEL_FILE)


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    if not np.isfinite(n) or n <= 0.0:
        raise ValueError("zero or non-finite vector")
    return (v / n).astype(np.float32)


class Embedder(Protocol):
    model_id: str
    dim: int

    def embed(self, pcm: np.ndarray) -> np.ndarray:
        """16 kHz mono int16 in, L2-normalised float32 (dim,) out."""
        ...


class WeSpeakerEmbedder:
    """The WeSpeaker ResNet34 ONNX model, built lazily on first use, CPU
    only. Thread-safe: one session, one lock."""

    model_id = MODEL_ID
    dim = 256

    def __init__(self, model_path: str | None = None):
        self.model_path = model_path or default_model_path()
        self._session = None
        self._lock = threading.Lock()

    def _load(self):
        with open(self.model_path, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        if digest != MODEL_SHA256:
            raise RuntimeError("voice ID model file hash does not match")
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.log_severity_level = 3
        return ort.InferenceSession(self.model_path, sess_options=opts,
                                    providers=["CPUExecutionProvider"])

    @staticmethod
    def _fbank(pcm: np.ndarray) -> np.ndarray:
        import kaldi_native_fbank as knf
        opts = knf.FbankOptions()
        opts.frame_opts.samp_freq = SAMPLE_RATE
        opts.frame_opts.frame_length_ms = 25
        opts.frame_opts.frame_shift_ms = 10
        opts.frame_opts.dither = 0.0
        opts.frame_opts.window_type = "hamming"
        opts.mel_opts.num_bins = 80
        fb = knf.OnlineFbank(opts)
        # WeSpeaker feeds Kaldi fbank int16-scaled samples, not [-1, 1].
        fb.accept_waveform(SAMPLE_RATE,
                           np.asarray(pcm, dtype=np.float32).reshape(-1))
        fb.input_finished()
        n = fb.num_frames_ready
        if n < 1:
            raise ValueError("too short to embed")
        feats = np.stack([fb.get_frame(i) for i in range(n)]).astype(
            np.float32)
        return feats - feats.mean(axis=0, keepdims=True)

    def embed(self, pcm: np.ndarray) -> np.ndarray:
        feats = self._fbank(pcm)
        with self._lock:
            if self._session is None:
                self._session = self._load()
            out = self._session.run(None, {"feats": feats[None, :, :]})[0]
        return _unit(out[0])


class VoicePrint:
    """The stored voiceprint: centroids only, never audio. File format
    (plan, Global Constraints): {"model", "dim", "created", "updated",
    "centroids": {"desk": [float...], "car": [float...] | null},
    "samples": {"desk": int, "car": int}}."""

    KEYS = {"model", "dim", "created", "updated", "centroids", "samples"}

    def __init__(self, model: str, dim: int, desk=None, car=None,
                 desk_samples: int = 0, car_samples: int = 0,
                 created: float | None = None,
                 updated: float | None = None):
        now = time.time()
        self.model = str(model)
        self.dim = int(dim)
        self.desk = None if desk is None else _unit(desk)
        self.car = None if car is None else _unit(car)
        self.desk_samples = int(desk_samples)
        self.car_samples = int(car_samples)
        self.created = float(created if created is not None else now)
        self.updated = float(updated if updated is not None else now)

    @property
    def enrolled(self) -> bool:
        return self.desk is not None

    @classmethod
    def load(cls, path, model_id) -> "VoicePrint | None":
        """None on missing, unreadable, malformed or another model's file:
        all of them mean not enrolled."""
        try:
            with open(path, encoding="utf-8") as f:
                rec = json.load(f)
            if not isinstance(rec, dict) or set(rec) != cls.KEYS:
                return None
            if rec["model"] != model_id:
                return None
            dim = int(rec["dim"])
            cents, samples = rec["centroids"], rec["samples"]

            def vec(x):
                if x is None:
                    return None
                if (not isinstance(x, list) or len(x) != dim
                        or not all(isinstance(v, float) for v in x)):
                    raise ValueError("bad centroid")
                return np.array(x, dtype=np.float32)

            desk = vec(cents["desk"])
            if desk is None:
                return None
            return cls(rec["model"], dim, desk=desk, car=vec(cents.get("car")),
                       desk_samples=int(samples["desk"]),
                       car_samples=int(samples["car"]),
                       created=float(rec["created"]),
                       updated=float(rec["updated"]))
        except Exception:
            return None

    def save(self, path):
        """Atomic: temp file then replace. Floats only."""
        rec = {
            "model": self.model,
            "dim": self.dim,
            "created": self.created,
            "updated": self.updated,
            "centroids": {
                "desk": None if self.desk is None
                else [float(x) for x in self.desk],
                "car": None if self.car is None
                else [float(x) for x in self.car],
            },
            "samples": {"desk": self.desk_samples, "car": self.car_samples},
        }
        folder = os.path.dirname(os.path.abspath(path))
        os.makedirs(folder, exist_ok=True)
        tmp = str(path) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(rec, f)
        os.replace(tmp, path)

    def score(self, vec) -> float:
        """Max cosine over the centroids present (desk, and car once
        enrolled). Both sides are unit vectors."""
        v = _unit(vec)
        return max(float(c @ v) for c in (self.desk, self.car)
                   if c is not None)


class Verifier:
    """Scores one utterance at a time against the stored voiceprint."""

    def __init__(self, embedder: Embedder, path, accept: float,
                 reject: float, min_speech_s: float):
        self.embedder = embedder
        self.path = str(path)
        self.accept = float(accept)
        self.reject = float(reject)
        self.min_speech_s = float(min_speech_s)
        self.voiceprint = VoicePrint.load(self.path, embedder.model_id)

    @property
    def enrolled(self) -> bool:
        return self.voiceprint is not None and self.voiceprint.enrolled

    def embed(self, pcm) -> np.ndarray | None:
        """The utterance's embedding, or None if the model failed (which
        callers treat as unsure). Never raises."""
        try:
            return _unit(self.embedder.embed(pcm))
        except Exception as exc:
            log(f"[voiceid] embedding failed ({type(exc).__name__})")
            return None

    def assess(self, pcm, speech_s: float) -> tuple[Verdict, np.ndarray | None]:
        """(verdict, embedding or None). The embedding is handed back for
        the caller's in-memory use only (enrollment, per-call labels)."""
        if not self.enrolled:
            log("[voiceid] verdict=unsure (not enrolled)")
            return "unsure", None
        if speech_s < self.min_speech_s:
            log(f"[voiceid] speech={speech_s:.2f} verdict=unsure (too short)")
            return "unsure", None
        vec = self.embed(pcm)
        if vec is None:
            return "unsure", None
        score = self.voiceprint.score(vec)
        if score >= self.accept:
            verdict = "match"
        elif score < self.reject:
            verdict = "no_match"
        else:
            verdict = "unsure"
        log(f"[voiceid] score={score:.3f} verdict={verdict}")
        return verdict, vec

    def verdict(self, pcm, speech_s: float) -> Verdict:
        return self.assess(pcm, speech_s)[0]


class Enrollment:
    """One enrollment window at a time, held in memory.

    desk: opened only from desktop Settings (the enroll_open control).
    Needs DESK_UTTERANCES utterances of at least DESK_MIN_UTTERANCE_S and
    DESK_TOTAL_S of speech in total inside the window; then the
    normalised mean becomes the desk centroid, REPLACING any old print
    (car centroid included: a new voice starts over), and the window
    closes.

    car: only with a desk print. An utterance counts only if it already
    verifies as a match against the current print, so it can refine the
    owner's print over the car's mic but never enroll a new voice. After
    CAR_UTTERANCES the car centroid is saved and the window closes.

    `clock` is wall time (the window's `until` goes on the bus for the
    GUI to show)."""

    def __init__(self, verifier: Verifier, clock=time.time):
        self.verifier = verifier
        self.clock = clock
        self.stage = None
        self.window_id = None
        self.until = 0.0
        self._vecs: list[np.ndarray] = []
        self._speech = 0.0

    @property
    def closed(self) -> bool:
        if self.stage is not None and self.clock() >= self.until:
            self._close()
        return self.stage is None

    def _close(self):
        self.stage = None
        self.window_id = None
        self._vecs = []
        self._speech = 0.0
        self.publish()

    def status(self) -> dict:
        vp = self.verifier.voiceprint
        return {
            "enrolled": self.verifier.enrolled,
            "model": vp.model if vp is not None else None,
            "desk_samples": vp.desk_samples if vp is not None else 0,
            "car_samples": vp.car_samples if vp is not None else 0,
            "window": None if self.stage is None
            else {"stage": self.stage, "until": self.until},
        }

    def publish(self):
        signals.voiceprint_status(self.status())

    def open(self, stage, window_id, seconds=300):
        if not self.closed:
            return False, WINDOW_ALREADY_OPEN
        if stage not in ("desk", "car"):
            return False, "unknown enrollment stage"
        if stage == "car" and not self.verifier.enrolled:
            return False, "no desk voiceprint yet"
        self.stage = stage
        self.window_id = str(window_id)
        self.until = float(self.clock()) + float(seconds)
        self._vecs = []
        self._speech = 0.0
        log(f"[voiceid] enrollment window open stage={stage} "
            f"seconds={int(seconds)}")
        self.publish()
        return True, None

    def offer(self, pcm, speech_s: float):
        """One utterance inside the window. Returns a line to speak, or
        None (no window, or a car sample that did not verify). The pcm is
        not kept: only its embedding is."""
        if self.closed:
            return None
        if self.stage == "desk":
            if speech_s < DESK_MIN_UTTERANCE_S:
                return "That one was too short. Say a full sentence."
            vec = self.verifier.embed(pcm)
            del pcm
            if vec is None:
                return "I missed that one. Keep going."
            self._vecs.append(vec)
            self._speech += float(speech_s)
            if (len(self._vecs) >= DESK_UTTERANCES
                    and self._speech >= DESK_TOTAL_S):
                self._save_desk()
                return "Voiceprint saved. That's you on file."
            return "Got that. Keep going."
        verdict, vec = self.verifier.assess(pcm, speech_s)
        del pcm
        if verdict != "match" or vec is None:
            return None
        self._vecs.append(vec)
        if len(self._vecs) >= CAR_UTTERANCES:
            self._save_car()
            return "Car voiceprint saved."
        return "Got that. Keep going."

    def _save_desk(self):
        emb = self.verifier.embedder
        old = self.verifier.voiceprint
        centroid = _unit(np.mean(np.stack(self._vecs), axis=0))
        vp = VoicePrint(emb.model_id, emb.dim, desk=centroid,
                        desk_samples=len(self._vecs))
        vp.save(self.verifier.path)
        self.verifier.voiceprint = vp
        if old is not None:
            log("[voiceid] voiceprint replaced")
        log(f"[voiceid] desk voiceprint saved samples={len(self._vecs)} "
            f"speech={self._speech:.1f}")
        self._close()

    def _save_car(self):
        vp = self.verifier.voiceprint
        vp.car = _unit(np.mean(np.stack(self._vecs), axis=0))
        vp.car_samples = len(self._vecs)
        vp.updated = time.time()
        vp.save(self.verifier.path)
        log(f"[voiceid] car voiceprint saved samples={len(self._vecs)}")
        self._close()
