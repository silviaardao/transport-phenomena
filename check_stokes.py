"""
Check stokes_bubble.py against known answers, without clicking.

1. Hand calculations from the lab guide (5 cm / 250 px, 4 cm in 2 s, ...).
2. A synthetic video: a 5 cm ruler of 250 px and a bubble of radius 10 px
   (0.2 cm) rising at 100 px/s (2 cm/s). The clicks are simulated by finding
   the dark bubble in each displayed frame.

Run:  python check_stokes.py
"""
import builtins
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # no windows needed
import cv2
import numpy as np

import stokes_bubble as sb

# ---------- 1. Hand calculations ----------
assert abs(sb.calibration_factor((0, 0), (250, 0), 5.0) - 0.020) < 1e-12        # 0.020 cm/px
assert abs(sb.heights_cm([500, 400], 0.020)[1] - 2.0) < 1e-12                   # 100 px -> 2 cm
v, _, _ = sb.fit_terminal_velocity(np.array([0.0, 1.0, 2.0]), np.array([0.0, 2.0, 4.0]))
assert abs(v - 2.0) < 1e-12                                                     # 4 cm in 2 s
mu = sb.stokes_viscosity(0.002, 0.02, 1260.0, rho_gas=1.2, g=9.81)
assert abs(mu - 2 * 0.002**2 * (1260 - 1.2) * 9.81 / (9 * 0.02)) < 1e-12
print(f"Hand checks passed (example mu = {mu:.4f} Pa s)")

# ---------- 2. Synthetic video ----------
FPS, W, H = 30, 640, 480
RULER = ((100, 450), (350, 450))      # 250 px  = 5 cm
R_PX, SPEED_PX_S, Y0 = 10, 100, 400   # bubble: x = 320, y = Y0 - 100 t


def bubble_y(frame):
    return Y0 - SPEED_PX_S * frame / FPS


tmp = Path(tempfile.mkdtemp())
video = tmp / "synthetic_bubble.mp4"
writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
for f in range(90):                    # 3 s
    img = np.full((H, W, 3), 255, np.uint8)
    cv2.line(img, RULER[0], RULER[1], (0, 0, 0), 2)
    cv2.circle(img, (320, round(bubble_y(f))), R_PX, (60, 60, 60), -1)
    writer.write(img)
writer.release()

sb.CALIBRATION_FILE = tmp / "calibration.json"
sb.RESULTS_DIR = tmp / "results"
sys.argv = ["stokes_bubble.py", str(video)]


def find_bubble(fig):
    """Centre and radius of the dark bubble in the displayed image (ignores the ruler)."""
    img = fig.axes[0].images[0].get_array()
    dark = img[:430].mean(axis=2) < 128
    ys, xs = np.nonzero(dark)
    return xs.mean(), ys.mean(), (xs.max() - xs.min()) / 2   # edge-to-edge distance


state = {"radius_clicks": []}


def fake_wait_for_input(fig):
    title = fig.axes[0].get_title()
    if title.startswith("CALIBRATION"):
        n = len(fig.axes[0].lines)          # one marker per click so far
        return ("click", *RULER[n])
    if title.startswith("BUBBLE"):
        x, y, _ = find_bubble(fig)
        return ("click", x, y)
    if title.startswith("RADIUS"):
        x, y, r = find_bubble(fig)
        n = len(fig.axes[0].lines)
        return ("click", x - r if n == 0 else x + r, y)
    if title.startswith("FIT RANGE"):
        return ("key", "enter")
    raise RuntimeError(title)


answers = {"Bubble number": "1", "Real length": "5", "Fluid name": "test",
           "Liquid density": "1260 5", "Reuse": "n"}
builtins.input = lambda q: next(v for k, v in answers.items() if k in q)
sb.wait_for_input = fake_wait_for_input
sb.main()

import json
r = json.loads((sb.RESULTS_DIR / "synthetic_bubble_bubble1" / "results.json").read_text())
expected_mu = sb.stokes_viscosity(0.002, 0.02, 1260.0)
print("\nExpected: s = 0.02 cm/px, v_t = 2.000 cm/s, R = 0.200 cm, "
      f"mu = {expected_mu:.4f} Pa s")
assert abs(r["s_cm_per_px"] - 0.02) < 1e-9
assert abs(r["terminal_velocity_cm_s"] - 2.0) < 0.02, r["terminal_velocity_cm_s"]
assert abs(r["radius_cm"] - 0.2) < 0.01, r["radius_cm"]
assert abs(r["viscosity_Pa_s"] - expected_mu) / expected_mu < 0.1
print("Synthetic-video check passed.")
