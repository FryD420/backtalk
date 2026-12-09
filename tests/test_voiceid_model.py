# backtalk: talk to your Claude Code agent out loud.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The one real-model check for voice ID (Task 3.2).

Loads the WeSpeaker ResNet34 ONNX export on the CPU and embeds synthetic
tones generated in memory (never saved, nobody's voice). Asserts the
shape, the unit norm and that the same input gives the same embedding.
Prints SKIP and exits 0 when onnxruntime, kaldi-native-fbank or the model
file is not present on this machine.

Run:  .venv/Scripts/python tests/test_voiceid_model.py
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    import kaldi_native_fbank  # noqa: F401
    import onnxruntime  # noqa: F401
except ImportError as exc:
    print(f"SKIP: {exc.name} is not installed")
    sys.exit(0)

from backtalk import voiceid  # noqa: E402

if not os.path.isfile(voiceid.default_model_path()):
    print("SKIP: the WeSpeaker model file is not on this machine")
    sys.exit(0)

failures = []


def check(name, ok):
    print(("ok   " if ok else "FAIL ") + name)
    if not ok:
        failures.append(name)


def tone(freq, seconds=3.0):
    t = np.arange(int(16000 * seconds)) / 16000.0
    rng = np.random.default_rng(int(freq))
    x = 0.3 * np.sin(2 * np.pi * freq * t) + 0.02 * rng.standard_normal(t.size)
    return (x * 32767).astype(np.int16)


emb = voiceid.WeSpeakerEmbedder()
a, b = tone(220.0), tone(1250.0)
t0 = time.perf_counter()
va = emb.embed(a)
first = time.perf_counter() - t0
t0 = time.perf_counter()
va2 = emb.embed(a)
again = time.perf_counter() - t0
vb = emb.embed(b)
print(f"   timing: first embed {first:.3f} s (includes load), "
      f"then {again:.3f} s per 3 s utterance on CPU")

check("1. the shape is (dim,)", va.shape == (emb.dim,) and vb.shape == (emb.dim,))
check("2. the norm is 1 within 1e-4",
      all(abs(float(np.linalg.norm(v)) - 1.0) < 1e-4 for v in (va, vb)))
check("3. the same input gives a cosine above 0.999", float(va @ va2) > 0.999)
check("4. two different tones are not identical", float(va @ vb) < 0.999)
check("5. float32 out", va.dtype == np.float32)

print()
print("FAILED: " + ", ".join(failures) if failures else "ALL PASS")
sys.exit(1 if failures else 0)
