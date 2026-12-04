"""
Check stokes_bubble.py against known answers, without clicking.

1. Hand calculations from the lab guide (5 cm / 250 px, 4 cm in 2 s, ...).
2. A synthetic video: a 5 cm ruler of 250 px and a bubble of radius 10 px
   (0.2 cm) rising at 100 px/s (2 cm/s). The bubble is clicked once and then
   tracked automatically ("t"); the other clicks are simulated by finding the
   dark bubble in the displayed frame. Density: 2.52 g in 2 mL = 1260 kg/m^3.
3. A synthetic video with a VARIABLE frame rate (needs ffmpeg; skipped without it): frames
   16.7 ms apart for the first half and 33.3 ms apart for the second half, like glycerol.MOV.
   Checks that the real frame times are read, that any frame can be shown in any order
   (each frame carries its number as two grey patches) and that v_t = 2.000 cm/s comes out
   with the bubble clicked on every frame shown, while t = frame / fps would be wrong.
4. Optional, with --videos: the same random-access check on the real ../../qide videos/*.MOV.

Run:  python check_stokes.py            (from the lab1_stokes folder)
      python check_stokes.py --videos   (also check the real videos; about 1 min each)
"""
import builtins
import csv
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # no windows needed
import cv2
import numpy as np

import stokes_bubble as sb

ORIGINAL_ARGV = list(sys.argv)       # sys.argv is changed below to run the program

# ---------- 1. Hand calculations ----------
assert abs(sb.calibration_factor((0, 0), (250, 0), 5.0) - 0.020) < 1e-12        # 0.020 cm/px
assert abs(sb.heights_cm([500, 400], 0.020)[1] - 2.0) < 1e-12                   # 100 px -> 2 cm
v, _, _ = sb.fit_terminal_velocity(np.array([0.0, 1.0, 2.0]), np.array([0.0, 2.0, 4.0]))
assert abs(v - 2.0) < 1e-12                                                     # 4 cm in 2 s
mu = sb.stokes_viscosity(0.002, 0.02, 1260.0, rho_gas=1.2, g=9.81)
assert abs(mu - 2 * 0.002**2 * (1260 - 1.2) * 9.81 / (9 * 0.02)) < 1e-12
rho, rho_err = sb.density([6.52, 6.52], [4.0, 4.0], 2.0, 0.01, 0.1)
assert abs(rho - 1260) < 1e-9                                                   # 2.52 g / 2 mL
assert abs(rho_err - 1260 * np.hypot(np.sqrt(2) * 0.01 / 2.52, 0.1 / 2)) < 1e-9
v, v_err = sb.point_velocities(np.array([0.0, 1.0, 2.0]), np.array([0.0, 2.0, 4.0]), 0.02, 0)
assert np.allclose(v, 2.0) and abs(v_err[1] - np.sqrt(2) * 0.02 * sb.POSITION_ERROR_PX / 2) < 1e-12
original_choose_fit_range = sb.choose_fit_range
sb.choose_fit_range = lambda t, h: [float(t[0]), float(t[-1])]
assert sb.reselect_fit_range({"clicks": [[0, 0, 10], [30, 0, 8], [60, 0, 5]],
                              "fps": 30, "s_cm_per_px": 0.1}) == [0.0, 2.0]
sb.choose_fit_range = original_choose_fit_range
# Error budget: 10 % radius spread -> 20 %; calibration counted once (mu ~ s)
b = sb.error_budget(0.2, 0.02, 2.0, 0.1, 1001.2, 50.0, s_rel=0.03)
assert np.allclose([b["radius"], b["velocity"], b["density"], b["calibration"]],
                   [0.20, 0.05, 0.05, 0.03])
assert abs(sb.viscosity_uncertainty(1.0, 0.2, 0.02, 2.0, 0.1, 1001.2, 50.0, 0.03)
           - np.sqrt(0.2**2 + 0.05**2 + 0.05**2 + 0.03**2)) < 1e-12
# Schiller-Naumann: the result must satisfy mu (1 + 0.15 Re^0.687) = mu_Stokes
mu_sn, re_sn = sb.schiller_naumann_viscosity(0.1, 0.002, 0.08, 1260.0)
assert abs(mu_sn * (1 + 0.15 * re_sn**0.687) - 0.1) < 1e-9 and mu_sn < 0.1
assert abs(re_sn - 1260 * 0.08 * 0.004 / mu_sn) < 1e-9
# Wall factor (Haberman-Sayre): K(0) = 1; K(0.1) by hand from the formula = 1.2633
assert abs(sb.wall_factor(0.0) - 1) < 1e-12
assert abs(sb.wall_factor(0.1) - 0.99999241 / 0.79157020) < 1e-6
# Fluid viscosity: bubbles 1.0, 1.2, 0.8 Pa s -> mean 1.0, std 0.2; systematic 5 % -> 0.05;
# total sqrt(0.2^2 + 0.05^2). With one bubble the random part is its own random error.
mean, std, sem, sys_abs, total = sb.fluid_viscosity([1.0, 1.2, 0.8], [0.1] * 3, 0.05)
assert np.allclose([mean, std, sem, sys_abs, total],
                   [1.0, 0.2, 0.2 / np.sqrt(3), 0.05, np.hypot(0.2, 0.05)])
assert np.allclose(sb.fluid_viscosity([2.0], [0.3], 0.1), [2.0, 0.3, 0.3, 0.2, np.hypot(0.3, 0.2)])
# Calibration with N intervals of d = 1.7 ± 0.05 cm: sigma_L = N sigma_d, so sigma_L/L = sigma_d/d
assert abs(sb.calibration_error(4 * 1.7, 1e9, 4 * 0.05) / (4 * 1.7 / 1e9) - 0.05 / 1.7) < 1e-9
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
sb.FLUIDS_FILE = tmp / "fluids.json"
sb.FRAME_TIMES_DIR = tmp / "frame_times"
sb.TRACK_BOX_PX = 12                  # about the synthetic bubble radius (10 px)
sb.FLUIDS_FILE.write_text('{"empty_syringe_g": [4.0], "volume_mL": 2.0, "scale_error_g": 0.01, '
                          '"syringe_error_mL": 0.1, "water": {"full_syringe_g": [6.52]}}')
assert abs(sb.fluid_density("water", "silvia")[0] - 1260) < 1e-9
sb.FLUIDS_FILE.write_text(
    '{"silvia": {"empty_syringe_g": [4.0], "volume_mL": 2.0, "scale_error_g": 0.01, '
    '"syringe_error_mL": 0.1, "fluids": {"water": {"full_syringe_g": [6.52]}}}, '
    '"carmen": {"measurements": {"weight_syringe_g": [4.0], '
    '"weight_water_plus_syringe_g": [6.52], "vol_water_mL": 2.0}, '
    '"measurement_errors": {"weight_syringe_g": 0.01, '
    '"weight_water_plus_syringe_g": 0.01, "vol_water_mL": 0.1}}}')
assert abs(sb.fluid_density("water", "silvia")[0] - 1260) < 1e-9
carmen_rho, carmen_rho_err = sb.fluid_density("water", "carmen")
assert abs(carmen_rho - 1260) < 1e-9
assert abs(carmen_rho_err - 1000 * (0.02 / 2 + 2.52 * 0.1 / 2**2)) < 1e-9
assert sb.fluid_density("oil", "carmen") is None
sys.argv = ["stokes_bubble.py", str(video)]


def find_bubble(fig, vertical=False):
    """Centre and horizontal (or vertical) half-size of the dark bubble in the displayed
    image (ignores the ruler)."""
    img = fig.axes[0].images[0].get_array()
    dark = img[:430].mean(axis=2) < 128
    ys, xs = np.nonzero(dark)
    half = (ys.max() - ys.min()) / 2 if vertical else (xs.max() - xs.min()) / 2
    return xs.mean(), ys.mean(), half


bubble_events = iter([None, ("key", "t"), ("key", "enter")])  # click once, track, finish


def fake_wait_for_input(fig):
    title = fig.axes[0].get_title()
    if title.startswith("CALIBRATION"):
        n = len(fig.axes[0].lines)          # one marker per click so far
        return ("click", *RULER[n])
    if title.startswith("BUBBLE"):
        event = next(bubble_events)
        if event is None:
            x, y, _ = find_bubble(fig)
            return ("click", x, y)
        return event
    if title.startswith("RADIUS"):                 # top and bottom edges
        x, y, r = find_bubble(fig, vertical=True)
        n = len(fig.axes[0].lines)
        return ("click", x, y - r if n == 0 else y + r)
    if title.startswith("FIT RANGE"):
        return ("key", "enter")
    raise RuntimeError(title)


answers = {"Fluid to evaluate": "water", "Data source": "carmen", "Bubble number": "1",
           "Number of intervals": "1", "Distance between consecutive": "5",
           "Uncertainty of d": "0.05", "Calibrate now": "y", "Reuse": "n"}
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
assert r["n_points"] >= 40, r["n_points"]                  # tracked automatically
assert abs(r["rho_liquid_kg_m3"] - 1260) < 1e-9
assert r["data_source"] == "carmen"
assert abs(r["viscosity_Pa_s"] - expected_mu) / expected_mu < 0.1
print("Synthetic-video check passed.")

# Click repeatability (--click-error): 10 simulated clicks on the same edge, with known std
sb.CLICK_ERROR_FILE = tmp / "click_repeatability.json"
rep_x = 300 + np.array([0, 1, -1, 2, -2, 0, 1, -1, 0.5, -0.5])
rep_y = 200 + np.array([1, 0, 0, -1, 2, -2, 1, -1, 0, 0])
rep_clicks = iter(zip(rep_x, rep_y))
sb.wait_for_input = lambda fig: ("click", *next(rep_clicks))
for _ in range(2):                                  # twice: runs are added, not overwritten
    rep_clicks = iter(zip(rep_x, rep_y))
    sx, sy = sb.click_repeatability(sb.Video(video))
assert abs(sx - rep_x.std(ddof=1)) < 1e-9 and abs(sy - rep_y.std(ddof=1)) < 1e-9
assert len(json.loads(sb.CLICK_ERROR_FILE.read_text())["runs"]) == 2
print(f"PASS  click repeatability: std x = {sx:.3f} px, y = {sy:.3f} px "
      f"(expected {rep_x.std(ddof=1):.3f}, {rep_y.std(ddof=1):.3f}); runs are appended")


# ---------- 3. Variable frame rate ----------
def frame_code(img):
    """Frame number written in the frame as two grey patches (0, 15, ..., 225 each)."""
    lo, hi = img[455:475, 10:30].mean(), img[455:475, 40:60].mean()
    return int(round(lo / 15)) + 16 * int(round(hi / 15))


def jumbled(n):
    """Frame numbers in an order with jumps forwards and backwards."""
    return [5, n - 1, 0, n // 2, 3, n // 2 + 1, n // 3, 1]


def check_random_access(video, reference, label):
    """Frames read in a jumbled order must be the frames read in order.
    reference[k](image) is True if image is frame k."""
    order = jumbled(video.n_frames)
    for k in order:
        got = video.read(k)
        assert reference[k](got), f"{label}: frame {k} wrong after a jump"
    print(f"PASS  {label}: {len(order)} frames read in jumbled order are the right frames")


if shutil.which("ffmpeg") is None:
    print("\nSKIP  variable-frame-rate check: ffmpeg is not installed.")
else:
    vfr = tmp / "vfr"
    vfr.mkdir()
    # 1 s at 60 fps (60 frames), then 1.5 s at 30 fps (45 frames); times in units of 1/60 s
    ticks = np.concatenate([np.arange(60), 60 + 2 * np.arange(45)])
    times = ticks / 60
    for k, t in enumerate(times):
        img = np.full((H, W, 3), 255, np.uint8)
        cv2.line(img, RULER[0], RULER[1], (0, 0, 0), 2)
        # bubble widened 1.5x horizontally, as by the cylinder: the radius must come from
        # the vertical diameter (20 px = 0.4 cm -> R = 0.2 cm), not the horizontal one
        cv2.ellipse(img, (320, round(Y0 - SPEED_PX_S * t)), (round(1.5 * R_PX), R_PX), 0, 0, 360,
                    (60, 60, 60), -1)
        img[455:475, 10:30] = 15 * (k % 16)
        img[455:475, 40:60] = 15 * (k // 16)
        cv2.imwrite(str(vfr / f"{k:04d}.png"), img)
    video = tmp / "vfr_bubble.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-framerate", "60", "-i", str(vfr / "%04d.png"),
                    "-vf", "setpts='if(lt(N,60),N,60+2*(N-60))'", "-fps_mode", "passthrough",
                    "-bf", "0", "-c:v", "mpeg4", "-q:v", "2", "-video_track_timescale", "600",
                    str(video)], check=True)

    v = sb.Video(video)
    assert v.n_frames == len(times), (v.n_frames, len(times))
    err = np.abs((v.times - v.times[0]) - times).max()
    print(f"\nPASS  real frame times read: max error {1000 * err:.2f} ms over {v.n_frames} frames "
          f"(intervals {1000 * np.diff(v.times).min():.1f}-{1000 * np.diff(v.times).max():.1f} ms)")
    assert err < 0.002
    check_random_access(v, [lambda img, k=k: frame_code(img) == k for k in range(len(times))],
                        "synthetic VFR video")
    assert v.later(0, 0.05) == 3 and v.later(70, 0.05) == 72 and v.later(72, -0.05) == 70

    # Whole program, the bubble clicked on every frame shown (one every STEP_SECONDS)
    n_clicks = [0]

    def fake_wait_vfr(fig):
        title = fig.axes[0].get_title()
        if title.startswith("BUBBLE"):
            n_clicks[0] += 1
            if n_clicks[0] > 60:
                return ("key", "enter")
            x, y, _ = find_bubble(fig)
            return ("click", x, y)
        return fake_wait_for_input(fig)

    sb.wait_for_input = fake_wait_vfr
    sys.argv = ["stokes_bubble.py", str(video)]
    # Calibration on 5 intervals of 1.00 ± 0.01 cm (the 250 px ruler is 5 cm):
    # L = 5 cm, sigma_L = 5 x 0.01 = 0.05 cm. Cylinder inner diameter 2.0 cm -> d/D = 0.2.
    answers.update({"Number of intervals": "5", "Distance between consecutive": "1",
                    "Uncertainty of d": "0.01"})
    fl = json.loads(sb.FLUIDS_FILE.read_text())
    fl["cylinders"] = {"vfr_bubble.mp4": {"mark_spacing_cm": 1.0, "mark_spacing_err_cm": 0.01,
                                          "inner_diameter_cm": 2.0}}
    sb.FLUIDS_FILE.write_text(json.dumps(fl))
    sb.main()
    r = json.loads((sb.RESULTS_DIR / "vfr_bubble_bubble1" / "results.json").read_text())
    m = json.loads((sb.RESULTS_DIR / "vfr_bubble_bubble1" / "measurements.json").read_text())
    frames, _, y_px, t_real = np.array(m["clicks"]).T
    fit = (t_real >= r["fit_range_s"][0]) & (t_real <= r["fit_range_s"][1])
    v_wrong = np.polyfit(frames[fit] / v.fps, (y_px[0] - y_px[fit]) * 0.02, 1)[0]  # same points
    print(f"PASS  VFR video: v_t = {r['terminal_velocity_cm_s']:.3f} cm/s (expected 2.000) from "
          f"{r['n_points']} clicks; t = frame / fps would give {v_wrong:.3f} cm/s")
    assert abs(r["terminal_velocity_cm_s"] - 2.0) < 0.02, r["terminal_velocity_cm_s"]
    assert abs(v_wrong - 2.0) > 0.2                      # the check would notice the old method

    cal = json.loads(sb.CALIBRATION_FILE.read_text())["vfr_bubble.mp4"]
    assert cal["n_intervals"] == 5 and abs(cal["length_cm"] - 5) < 1e-12
    assert abs(cal["length_err_cm"] - 0.05) < 1e-12 and abs(r["s_cm_per_px"] - 0.02) < 1e-9
    print(f"PASS  calibration 5 intervals x 1.00 ± 0.01 cm: L = {cal['length_cm']} ± "
          f"{cal['length_err_cm']:.2f} cm, s = {r['s_cm_per_px']:.4f} cm/px")
    # A corrected sigma_d in fluids.json is used instead of the one saved in calibration.json
    # (no new clicks): sigma_d 0.01 -> 0.03 cm gives sigma_L = 5 x 0.03 = 0.15 cm.
    fl["cylinders"]["vfr_bubble.mp4"]["mark_spacing_err_cm"] = 0.03
    sb.FLUIDS_FILE.write_text(json.dumps(fl))
    s_new, s_err_new = sb.video_calibration({"video": "vfr_bubble.mp4"})
    expected = sb.calibration_error(5.0, cal["d_pixels"], 0.15)
    assert abs(s_new - 0.02) < 1e-9 and abs(s_err_new - expected) < 1e-15, (s_err_new, expected)
    assert abs(s_err_new - sb.calibration_error(5.0, cal["d_pixels"], 0.05)) > 1e-6
    print(f"PASS  sigma_d taken from fluids.json, not calibration.json: sigma_s = {s_err_new:.5f} "
          f"cm/px (expected {expected:.5f})")
    fl["cylinders"]["vfr_bubble.mp4"]["mark_spacing_err_cm"] = 0.01
    sb.FLUIDS_FILE.write_text(json.dumps(fl))
    assert abs(r["radius_cm"] - 0.2) < 0.01, r["radius_cm"]
    print(f"PASS  radius from the vertical diameter: R = {r['radius_cm']:.3f} cm (expected 0.200; "
          "the horizontal one would give 0.300)")
    K = sb.wall_factor(2 * r["radius_cm"] / 2.0)       # d/D with D = 2.0 cm
    assert abs(r["diameter_ratio_bubble_cylinder"] - 2 * r["radius_cm"] / 2.0) < 1e-12
    assert abs(r["wall_factor_haberman_sayre"] - K) < 1e-12
    assert abs(r["viscosity_wall_corrected_Pa_s"] - r["viscosity_Pa_s"] / K) < 1e-12
    print(f"PASS  wall effect reported apart: d/D = {r['diameter_ratio_bubble_cylinder']:.3f}, "
          f"K = {K:.3f}, mu_Stokes = {r['viscosity_Pa_s']:.4f} Pa s kept as the result")
    # "water" with the literature mu 0.001 Pa s: Re is far above 1 -> flagged, value kept
    assert r["stokes_regime"] is False and r["reynolds_literature_mu"] > 1
    print(f"PASS  Re = {r['reynolds']:.3g} (Stokes mu), {r['reynolds_literature_mu']:.3g} "
          "(literature mu): flagged outside the Stokes regime")

    # Excluding a whole bubble needs a written reason; it is listed, not deleted
    p = sb.RESULTS_DIR / "synthetic_bubble_bubble1" / "measurements.json"
    m1 = json.loads(p.read_text())
    m1["exclude_bubble"] = "test: excluded on purpose"
    p.write_text(json.dumps(m1))
    sb.reanalyse_all()
    with open(sb.RESULTS_DIR / "excluded_bubbles.csv") as fh:
        assert "test: excluded on purpose" in fh.read()
    with open(sb.RESULTS_DIR / "summary.csv") as fh:
        text = fh.read()
    assert "synthetic_bubble_bubble1" not in text and "vfr_bubble_bubble1" in text
    with open(sb.RESULTS_DIR / "summary_by_fluid.csv") as fh:
        row = next(csv.DictReader(fh))
    assert row["valid_viscosity"].startswith("no")
    print("PASS  excluded bubble listed with its reason; fluid outside the Stokes regime marked "
          "'valid_viscosity = no' in summary_by_fluid.csv")


# ---------- 4. Real videos (optional) ----------
if "--videos" in ORIGINAL_ARGV:
    for path in sorted((Path(__file__).resolve().parent.parent.parent / "qide videos").glob("*.MOV")):
        v = sb.Video(path)
        n = v.n_frames
        wanted = set(jumbled(n))
        cap, thumbs, k = cv2.VideoCapture(str(path)), {}, 0
        while k <= max(wanted) and cap.grab():          # reference: frames read in order
            if k in wanted:
                thumbs[k] = cv2.resize(cv2.cvtColor(cap.retrieve()[1], cv2.COLOR_BGR2RGB), (216, 384))
            k += 1
        cap.release()
        dt = np.diff(v.times)
        print(f"\n{path.name}: {n} frames, {v.times[-1] - v.times[0]:.2f} s, frame interval "
              f"{1000 * dt.min():.1f}-{1000 * dt.max():.1f} ms, image {v.read(0).shape[1]}x"
              f"{v.read(0).shape[0]} (width x height)")
        check_random_access(v, {k: (lambda img, k=k: np.array_equal(
            cv2.resize(img, (216, 384)), thumbs[k])) for k in wanted}, path.name)

print("\nALL CHECKS PASSED")
