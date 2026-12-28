# backtalk: talk to your Claude Code agent out loud.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Voice ID and enrollment, embedding only (Task 3.2).

Every phone utterance is scored against Joe's stored voiceprint (an
embedding: numbers only, never audio) and comes back match, no_match or
unsure. Unsure is NOT Joe (fail closed). Enrollment keeps embeddings in
memory and saves only their normalised mean.

A fake embedder stands in for the model: one fixed unit vector per fake
speaker plus a little noise, picked by the first sample of the fake pcm.
No mic, no recording, no model. Every signals path and the voiceprint
file point at a temp folder; the live bus is never touched. Check 0 reads
the config defaults alone, never this machine's backtalk.json or overlay.

Run:  .venv/Scripts/python tests/test_voiceid.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backtalk import signals  # noqa: E402

tmp = tempfile.mkdtemp(prefix="backtalk-voiceid-")
for name in [n for n in dir(signals)
             if n.startswith("_") and n.endswith("_FILE")]:
    setattr(signals, name,
            os.path.join(tmp, os.path.basename(getattr(signals, name))))

from backtalk import config, voiceid  # noqa: E402


def defaults_only():
    """config.load() over an empty backtalk.json and no overlay, restoring
    the real paths after: the same isolation as test_local_overlay.py.
    Check 0 is about the shipped DEFAULTS. Loading this machine's own
    backtalk.json and backtalk.local.json failed it on any machine whose
    overlay sets one of those keys, such as phone_line_port 8797 for a
    machine with the phone line on."""
    d = tempfile.mkdtemp(prefix="backtalk-voiceid-cfg-")
    shared = os.path.join(d, "backtalk.json")
    with open(shared, "w", encoding="utf-8") as f:
        json.dump({}, f)
    old = config.CONFIG_PATH, config.LOCAL_CONFIG_PATH
    try:
        config.CONFIG_PATH = Path(shared)
        config.LOCAL_CONFIG_PATH = Path(d) / "backtalk.local.json"
        return config.load()
    finally:
        config.CONFIG_PATH, config.LOCAL_CONFIG_PATH = old


CFG = defaults_only()

failures = []


def check(name, ok):
    print(("ok   " if ok else "FAIL ") + name)
    if not ok:
        failures.append(name)


LOGS = []
voiceid.log = lambda line: LOGS.append(line)

cwd_before = set(os.listdir(os.getcwd()))
tmp_before = set(os.listdir(tmp))
systmp = tempfile.gettempdir()
systmp_before = set(os.listdir(systmp))

DIM = 256
rng = np.random.default_rng(7)


def unit(v):
    return (v / np.linalg.norm(v)).astype(np.float32)


JOE = unit(rng.standard_normal(DIM))
_o = rng.standard_normal(DIM)
_o = unit(_o - (_o @ JOE) * JOE)            # orthogonal to Joe
STRANGER = _o
MIDDLE = unit(0.55 * JOE + np.sqrt(1 - 0.55 ** 2) * _o)   # cos 0.55 to Joe
SPEAKERS = {1: JOE, 2: STRANGER, 3: MIDDLE}


class FakeEmbedder:
    model_id = "fake-model-1"
    dim = DIM

    def __init__(self):
        self.calls = 0
        self.rng = np.random.default_rng(11)

    def embed(self, pcm):
        self.calls += 1
        base = SPEAKERS[int(pcm[0])]
        noise = self.rng.standard_normal(DIM) * (0.1 / np.sqrt(DIM))
        return unit(base + noise)


def pcm_of(speaker, seconds=3.0):
    a = np.zeros(int(16000 * seconds), dtype=np.int16)
    a[0] = speaker
    return a


joe_pcm, stranger_pcm, middle_pcm = pcm_of(1), pcm_of(2), pcm_of(3)
vp_path = os.path.join(tmp, "voiceprint.json")

# --- config defaults
check("0. config carries the voice ID defaults",
      CFG.get("voiceid_min_speech_s") == 1.0
      and CFG.get("phone_line_port") == 0
      and CFG.get("phone_barge_in") is False
      and isinstance(CFG.get("voiceprint_path"), str)
      and CFG["voiceprint_path"].endswith("voiceprint.json")
      and 0 < CFG.get("voiceid_reject") < CFG.get("voiceid_accept") < 1)

emb = FakeEmbedder()


def make_verifier():
    return voiceid.Verifier(emb, vp_path, accept=0.70, reject=0.40,
                            min_speech_s=1.0)


# --- 1. not enrolled
v = make_verifier()
verdicts = [v.verdict(p, 3.0) for p in (joe_pcm, stranger_pcm, middle_pcm)]
check("1. not enrolled: every verdict is unsure (fail closed)",
      all(x == "unsure" for x in verdicts))


class Clock:
    def __init__(self):
        self.t = 1_000_000.0

    def __call__(self):
        return self.t


clock = Clock()
e = voiceid.Enrollment(v, clock)
ok, err = e.open("desk", "e-000000000001")
check("1b. a desk window opens", (ok, err) == (True, None) and not e.closed)

# --- 11. a second window while one is open
r = e.open("desk", "e-000000000002")
check("11. opening a second window while one is open is refused",
      r == (False, "an enrollment window is already open"))

# --- 4. desk needs 6 x >= 2 s and 30 s in total
short_line = e.offer(joe_pcm, 1.5)          # under 2 s: not counted
for _ in range(5):
    e.offer(joe_pcm, 5.0)
saved_after_5 = os.path.exists(vp_path)
line6 = e.offer(joe_pcm, 5.0)
saved_after_6 = os.path.exists(vp_path)
check("4. desk enrollment needs 6 x 2 s and 30 s in total",
      saved_after_5 is False and saved_after_6 is True)
check("4b. a spoken line comes back for each sample, the window closes",
      isinstance(short_line, str) and isinstance(line6, str) and e.closed)

# 30 s total rule on its own: 6 x 2.5 s is not enough
vp2_dir = tempfile.mkdtemp(prefix="backtalk-voiceid-b-")
vp2 = os.path.join(vp2_dir, "voiceprint.json")
v2 = voiceid.Verifier(emb, vp2, accept=0.70, reject=0.40, min_speech_s=1.0)
e2 = voiceid.Enrollment(v2, clock)
e2.open("desk", "e-000000000003")
for _ in range(6):
    e2.offer(joe_pcm, 2.5)
check("4c. six 2.5 s samples (15 s) do not save; 30 s total is required",
      not os.path.exists(vp2))
for _ in range(6):
    e2.offer(joe_pcm, 2.5)
check("4d. twelve 2.5 s samples (30 s) save", os.path.exists(vp2))

# --- 2/3. enrolled verdicts
check("2. under min_speech_s is unsure even for Joe",
      v.verdict(joe_pcm, 0.6) == "unsure")
j = v.verdict(joe_pcm, 3.0)
s = v.verdict(stranger_pcm, 3.0)
m = v.verdict(middle_pcm, 3.0)
check("3. Joe matches, a stranger does not, the middle is unsure",
      (j, s, m) == ("match", "no_match", "unsure"))
score_lines = [x for x in LOGS if x.startswith("[voiceid] score=")]
check("3b. every score is logged as a number only",
      len(score_lines) >= 3
      and all(x.split()[1].startswith("score=")
              and float(x.split()[1][6:]) == float(x.split()[1][6:])
              for x in score_lines)
      and any("verdict=match" in x for x in score_lines))

# --- 7. file keys and floats
with open(vp_path, encoding="utf-8") as f:
    rec = json.load(f)
KEYS = {"model", "dim", "created", "updated", "centroids", "samples"}
check("7. the voiceprint file holds only the documented keys and floats",
      set(rec) == KEYS
      and all(isinstance(x, float) for x in rec["centroids"]["desk"])
      and len(rec["centroids"]["desk"]) == DIM
      and rec["centroids"]["car"] is None
      and rec["samples"] == {"desk": 6, "car": 0}
      and rec["model"] == "fake-model-1" and rec["dim"] == DIM)
desk = np.array(rec["centroids"]["desk"])
check("7b. the desk centroid is L2-normalised",
      abs(np.linalg.norm(desk) - 1.0) < 1e-5)

# --- 8. wrong model, missing, unreadable
check("8. a wrong-model file loads as not enrolled",
      voiceid.VoicePrint.load(vp_path, "other-model") is None)
check("8b. a missing file loads as not enrolled",
      voiceid.VoicePrint.load(os.path.join(tmp, "nope.json"),
                              "fake-model-1") is None)
bad = os.path.join(vp2_dir, "bad.json")
with open(bad, "w", encoding="utf-8") as f:
    f.write("{not json")
check("8c. an unreadable file loads as not enrolled",
      voiceid.VoicePrint.load(bad, "fake-model-1") is None)
vp_loaded = voiceid.VoicePrint.load(vp_path, "fake-model-1")
check("8d. the right model loads enrolled and scores Joe high",
      vp_loaded is not None and vp_loaded.enrolled
      and vp_loaded.score(JOE) > 0.9)

# --- 6. car stage
ok_car, _ = e.open("car", "e-000000000004")
before = len(e._vecs)
e.offer(stranger_pcm, 3.0)
e.offer(middle_pcm, 3.0)
car_samples_after_stranger = len(e._vecs) - before
check("6. car stage refuses a voice that does not match the desk print",
      ok_car and car_samples_after_stranger == 0)
for _ in range(3):
    e.offer(joe_pcm, 3.0)
with open(vp_path, encoding="utf-8") as f:
    rec3 = json.load(f)
check("6b. car centroid not saved after 3 accepted", rec3["centroids"]["car"]
      is None)
e.offer(joe_pcm, 3.0)
with open(vp_path, encoding="utf-8") as f:
    rec4 = json.load(f)
check("6c. car centroid saved after 4 accepted, desk untouched",
      isinstance(rec4["centroids"]["car"], list)
      and rec4["samples"] == {"desk": 6, "car": 4}
      and rec4["centroids"]["desk"] == rec["centroids"]["desk"]
      and e.closed)

# car can't open without a desk print
vp3 = os.path.join(vp2_dir, "none.json")
v3 = voiceid.Verifier(emb, vp3, accept=0.70, reject=0.40, min_speech_s=1.0)
r3 = voiceid.Enrollment(v3, clock).open("car", "e-000000000005")
check("6d. car stage refuses to open with no desk print", r3[0] is False)

# --- 5. window timeout
e.open("desk", "e-000000000006")
e.offer(joe_pcm, 5.0)
clock.t += 301
n_before = emb.calls
late = e.offer(joe_pcm, 3.0)
check("5. the window closes after 300 s and refuses late samples",
      late is None and e.closed and emb.calls == n_before)

# --- re-enrolling replaces and logs
e.open("desk", "e-000000000007")
for _ in range(6):
    e.offer(joe_pcm, 5.0)
with open(vp_path, encoding="utf-8") as f:
    rec5 = json.load(f)
check("5b. re-enrolling replaces the print and logs it",
      "[voiceid] voiceprint replaced" in LOGS
      and rec5["samples"] == {"desk": 6, "car": 0})

# --- 10. status file
with open(signals._VOICEPRINT_FILE, encoding="utf-8") as f:
    status = json.load(f)
check("10. .voice_voiceprint never contains a vector",
      "centroids" not in status
      and set(status) == {"ts", "enrolled", "model", "desk_samples",
                          "car_samples", "window"}
      and status["enrolled"] is True and status["window"] is None)
signals.voiceprint_status({"enrolled": True, "model": "m",
                           "desk_samples": 1, "car_samples": 0,
                           "window": None, "centroids": {"desk": [0.1]}})
with open(signals._VOICEPRINT_FILE, encoding="utf-8") as f:
    status2 = json.load(f)
check("10b. a record carrying centroids is stripped before writing",
      "centroids" not in status2)
e.open("car", "e-000000000008")
with open(signals._VOICEPRINT_FILE, encoding="utf-8") as f:
    status3 = json.load(f)
check("10c. an open window is published with its stage and wall time",
      status3["window"] == {"stage": "car", "until": clock.t + 300})
check("10d. heartbeat_stop removes .voice_voiceprint",
      "_VOICEPRINT_FILE" in open(signals.__file__, encoding="utf-8").read()
      .split("def heartbeat_stop")[1].split("\ndef ")[0])
e.close()

# --- 12. desk consistency guard: a second voice mixed into the samples
vp4 = os.path.join(vp2_dir, "mixed.json")
v4 = voiceid.Verifier(emb, vp4, accept=0.70, reject=0.40, min_speech_s=1.0)
e4 = voiceid.Enrollment(v4, clock)
e4.open("desk", "e-000000000009")
for _ in range(5):
    e4.offer(joe_pcm, 5.0)
mixed_line = e4.offer(stranger_pcm, 5.0)
saved_mixed = os.path.exists(vp4)
inconsistent = [x for x in LOGS if "desk samples inconsistent" in x]
check("12. a second voice in the desk samples refuses the save",
      saved_mixed is False and isinstance(mixed_line, str)
      and not e4.closed and len(inconsistent) == 1
      and "dropped=1 of=6" in inconsistent[0])
e4.offer(joe_pcm, 5.0)
rec_m = voiceid.VoicePrint.load(vp4, "fake-model-1")
check("12b. the odd sample is dropped; Joe's next sample saves a clean print",
      rec_m is not None and rec_m.desk_samples == 6
      and float(rec_m.desk @ JOE) > 0.95)
e5 = voiceid.Enrollment(
    voiceid.Verifier(emb, os.path.join(vp2_dir, "mid.json"), accept=0.70,
                     reject=0.40, min_speech_s=1.0), clock)
e5.open("desk", "e-00000000000a")
for _ in range(5):
    e5.offer(joe_pcm, 5.0)
e5.offer(middle_pcm, 5.0)
check("12c. a sample 0.55 from Joe (over 0.25 under the median) is refused",
      not os.path.exists(os.path.join(vp2_dir, "mid.json")))
e5.close()

# --- 13. nonsense cut-offs fail closed
LOGS.clear()
for acc, rej in ((0.40, 0.70), (1.5, 0.4), (0.7, 0.0), (float("nan"), 0.4)):
    vb = voiceid.Verifier(emb, vp_path, accept=acc, reject=rej,
                          min_speech_s=1.0)
    check(f"13. cut-offs accept={acc} reject={rej}: Joe is unsure",
          vb.enrolled and vb.verdict(joe_pcm, 3.0) == "unsure"
          and vb.verdict(joe_pcm, 3.0) == "unsure")
check("13b. bad cut-offs are logged once per verifier",
      sum("bad cut-offs" in x for x in LOGS) == 4)

# --- 14. a model that will not load is tried once, then cached
LOGS.clear()
broken = voiceid.WeSpeakerEmbedder(
    model_path=os.path.join(vp2_dir, "missing.onnx"))
loads = []
_real_load = broken._load
broken._load = lambda: (loads.append(1), _real_load())[1]
vbroken = voiceid.Verifier(broken, vp_path, accept=0.70, reject=0.40,
                           min_speech_s=1.0)
vbroken.voiceprint = voiceid.VoicePrint.load(vp_path, "fake-model-1")
outs = [vbroken.verdict(joe_pcm, 3.0) for _ in range(5)]
check("14. a missing model file is read once, logged once, unsure always",
      outs == ["unsure"] * 5 and len(loads) == 1
      and sum("model unavailable" in x for x in LOGS) == 1)

# --- 15. enrollment is safe across threads
import threading  # noqa: E402

vp6 = os.path.join(vp2_dir, "threads.json")
v6 = voiceid.Verifier(emb, vp6, accept=0.70, reject=0.40, min_speech_s=1.0)
e6 = voiceid.Enrollment(v6, clock)
e6.open("desk", "e-00000000000b")
go = threading.Event()
lines = []


def worker():
    go.wait()
    lines.append(e6.offer(joe_pcm, 5.0))


threads = [threading.Thread(target=worker) for _ in range(16)]
for t in threads:
    t.start()
go.set()
for t in threads:
    t.join()
rec6 = voiceid.VoicePrint.load(vp6, "fake-model-1")
check("15. sixteen concurrent offers save exactly one 6-sample print",
      rec6 is not None and rec6.desk_samples == 6 and e6.closed
      and sum(1 for x in lines if x is None) == 10
      and isinstance(getattr(e6, "_lock", None), type(threading.RLock())))

# --- logs carry numbers, never vectors
check("10e. no log line carries a vector",
      all(len(x) < 120 and "[" not in x[10:] for x in LOGS))

# --- 9. no audio anywhere
new_files = ((set(os.listdir(tmp)) - tmp_before)
             | (set(os.listdir(os.getcwd())) - cwd_before))
check("9. no audio anywhere: temp dir and cwd gain only voiceprint.json "
      "and .voice_voiceprint",
      new_files == {"voiceprint.json", ".voice_voiceprint"})
if new_files != {"voiceprint.json", ".voice_voiceprint"}:
    print("   new files:", sorted(new_files))
AUDIO = (".wav", ".npy", ".npz", ".pcm", ".flac", ".raw", ".ogg", ".mp3")
sys_new = (set(os.listdir(systmp)) - systmp_before
           - {os.path.basename(vp2_dir)})
check("9b. the system temp dir gains no audio file",
      not any(n.lower().endswith(AUDIO) for n in sys_new))
check("9c. the second temp folder holds only json",
      all(n.endswith(".json") for n in os.listdir(vp2_dir)))

print()
print("FAILED: " + ", ".join(failures) if failures else "ALL PASS")
sys.exit(1 if failures else 0)
