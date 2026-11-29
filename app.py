"""Elderly Remote Assistance: local demo server running the real models.

Fall Agent (CNN)      models/cnn_fall.keras  (+ cnn_norm.npz, 8 features x 30 frames)
Routine Agent (LSTM)  models/lstm_routine.keras (autoencoder; anomaly score = reconstruction MSE)
Decision Agent (RF)   models/random_forest_alert.joblib (fall_probability, anomaly_score, inactivity_min)
"""
import os, warnings
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, joblib, keras
from flask import Flask, jsonify, request, send_file

BASE = Path(__file__).parent
M = BASE / "models"
FALL_TH, ROUT_TH = 0.2, 0.01343
HEIGHT_COL, STAND_MM = 5, 1900.0   # feature 5 = H (mm); shown as % of a standing height

cnn = keras.models.load_model(M / "cnn_fall.keras", compile=False)
lstm = keras.models.load_model(M / "lstm_routine.keras", compile=False)
rf = joblib.load(M / "random_forest_alert.joblib")
norm = np.load(M / "cnn_norm.npz")
W = np.load(M / "example_windows.npz")
D = np.load(M / "example_days.npz")

def fall_prob(w):
    x = ((w - norm["mu"]) / norm["sd"]).astype("float32")[None]
    return float(cnn.predict(x, verbose=0).ravel()[0])

def routine_score(day):
    x = day.astype("float32")[None]
    return float(((x - lstm.predict(x, verbose=0)) ** 2).mean())

# Pick example windows once: the falls that recover vs. stay down, and a calm normal window.
_fp = [fall_prob(w) for w in W["fall"]]
_cand = [i for i, p in enumerate(_fp) if p > FALL_TH] or list(range(len(_fp)))
_end = {i: W["fall"][i][-6:, HEIGHT_COL].mean() for i in _cand}
FALL_UP, FALL_DOWN = max(_end, key=_end.get), min(_end, key=_end.get)
_np = [fall_prob(w) for w in W["normal"]]
NORMAL_W = int(np.argmin(_np))
NORMAL_DAY, ABN_DAY = D["normal"][0], D["lying_6h"][0]

def lying_range(day):
    h = [i for i in range(8, 22) if day[i][0] > 0.5]  # daytime only: night sleep is normal
    # longest run of lying hours during the day
    best, cur = (None, None), None
    for i in h + [99]:
        if cur and i == cur[1] + 1: cur = (cur[0], i)
        else:
            if cur and (best[0] is None or cur[1] - cur[0] > best[1] - best[0]): best = cur
            cur = (i, i)
    if best[0] is None or best[1] - best[0] < 3: return None
    return [best[0], best[1] + 1]

def analyse(window, day, inact):
    p, s = fall_prob(window), routine_score(day)
    proba = rf.predict_proba([[p, s, inact]])[0]
    k = int(rf.classes_[int(np.argmax(proba))])
    key, cls = [("none", "ok"), ("rel", "warn"), ("samu", "alert")][k]
    heights = np.clip(window[:, HEIGHT_COL] / STAND_MM * 100, 0, 105).round(1).tolist()
    return {"fallP": round(p, 4), "rScore": round(s, 5), "inact": int(inact),
            "heights": heights, "day": np.round(day * 100).astype(int).tolist(),
            "lyRange": lying_range(day) if s > ROUT_TH else None,
            "decision": {"key": key, "cls": cls, "conf": int(round(float(proba.max()) * 100))}}

# Day arrays are fractions (0..1); the page expects percentages, converted above.
SCEN = {
    "fine":    lambda: analyse(W["normal"][NORMAL_W], NORMAL_DAY, 3),
    "getsup":  lambda: analyse(W["fall"][FALL_UP], NORMAL_DAY, 2),
    "down":    lambda: analyse(W["fall"][FALL_DOWN], NORMAL_DAY, 45),
    "routine": lambda: analyse(W["normal"][NORMAL_W], ABN_DAY, 5),
}

app = Flask(__name__)

@app.get("/")
def index():
    return send_file(BASE / "index.html")

@app.post("/api/analyse")
def api():
    q = request.get_json(force=True) or {}
    if "scenario" in q and q["scenario"] in SCEN:
        return jsonify(SCEN[q["scenario"]]())
    c = q.get("custom", {})
    w = W["fall"][FALL_DOWN] if c.get("fall") else W["normal"][NORMAL_W]
    d = ABN_DAY if c.get("abn") else NORMAL_DAY
    return jsonify(analyse(w, d, max(0, min(120, int(c.get("inact", 0))))))

if __name__ == "__main__":
    print("Open http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000)
