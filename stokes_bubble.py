"""
Lab 1 - Stokes drag: track a rising bubble by hand and estimate the liquid viscosity.

Set VIDEO_PATH below to use the same video each time, or pass a video path on the
command line to override it. If neither is set, you will be asked for the path.

Steps: calibrate (click two ends of a known length) -> click the bubble centre in
successive frames -> click the bubble edges to measure its radius -> pick the
constant-speed part of the motion -> results are saved in results/<video>_bubble<N>/.
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

# ---------------- Settings you may change ----------------
VIDEO_PATH = ""       # e.g. r"C:\Users\you\Videos\bubbles.mp4"
STEP_SECONDS = 0.15   # time between clicked frames; make it smaller for faster bubbles
FPS_OVERRIDE = None   # e.g. 240 if a slow-motion video reports the wrong frame rate
N_RADIUS = 3          # number of frames on which the bubble diameter is measured
RHO_GAS = 1.2         # air density, kg/m^3
G = 9.81              # gravity, m/s^2

HERE = Path(__file__).resolve().parent
CALIBRATION_FILE = HERE / "calibration.json"
RESULTS_DIR = HERE / "results"

# Free the arrow keys and "q" from Matplotlib's shortcuts; we use them for navigation.
plt.rcParams["keymap.back"] = []
plt.rcParams["keymap.forward"] = []
plt.rcParams["keymap.quit"] = []


# ---------------- Physics and calculations ----------------
def calibration_factor(p1, p2, length_cm):
    """s = L_cm / d_pixels  [cm/pixel]."""
    d_pixels = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
    return length_cm / d_pixels


def heights_cm(y_pixels, s):
    """Height risen since the first click, in cm. Image y grows downwards."""
    y = np.asarray(y_pixels, dtype=float)
    return (y[0] - y) * s


def fit_terminal_velocity(t, h):
    """Straight-line fit h = v t + b. Returns v, b and the standard error of v."""
    v, b = np.polyfit(t, h, 1)
    if len(t) > 2:
        residuals = h - (v * t + b)
        v_se = np.sqrt(np.sum(residuals**2) / (len(t) - 2) / np.sum((t - t.mean()) ** 2))
    else:
        v_se = float("nan")
    return v, b, v_se


def stokes_viscosity(R_m, vt_m_s, rho_liquid, rho_gas=RHO_GAS, g=G):
    """mu = 2 R^2 (rho_l - rho_g) g / (9 v_t), all in SI units -> Pa s."""
    return 2 * R_m**2 * (rho_liquid - rho_gas) * g / (9 * vt_m_s)


def viscosity_uncertainty(mu, R, R_std, vt, vt_std, rho_liquid, rho_std, rho_gas=RHO_GAS):
    """Error propagation: (s_mu/mu)^2 = (2 s_R/R)^2 + (s_v/v)^2 + (s_rho/(rho_l-rho_g))^2."""
    rel = np.sqrt((2 * R_std / R) ** 2 + (vt_std / vt) ** 2
                  + (rho_std / (rho_liquid - rho_gas)) ** 2)
    return mu * rel


# ---------------- Small helpers ----------------
def ask(question, default=None):
    prompt = f"{question} [{default}]: " if default is not None else f"{question}: "
    answer = input(prompt).strip()
    return answer if answer else str(default)


def ask_yes(question, default=True):
    return ask(question + " (y/n)", "y" if default else "n").lower().startswith("y")


def ask_number_with_std(question):
    """Read 'value' or 'value std' (e.g. '1260 5'). Returns (value, std)."""
    numbers = [float(x) for x in ask(question).replace("±", " ").replace(",", " ").split()]
    return numbers[0], (numbers[1] if len(numbers) > 1 else 0.0)


def read_frame(cap, index):
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if ok else None


def new_figure(figsize=(9, 7)):
    fig, ax = plt.subplots(figsize=figsize)
    plt.show(block=False)
    return fig, ax


def wait_for_input(fig):
    """Wait for one left click or key press in the figure.
    Returns ("click", x, y), ("key", name) or ("closed",)."""
    result = []

    def on_click(event):
        toolbar = fig.canvas.toolbar
        if toolbar is not None and toolbar.mode != "":   # zoom/pan active: not a measurement
            return
        if event.inaxes and event.button == 1:
            result.append(("click", event.xdata, event.ydata))
            fig.canvas.stop_event_loop()

    def on_key(event):
        result.append(("key", event.key))
        fig.canvas.stop_event_loop()

    def on_close(event):
        result.append(("closed",))
        fig.canvas.stop_event_loop()

    ids = [fig.canvas.mpl_connect("button_press_event", on_click),
           fig.canvas.mpl_connect("key_press_event", on_key),
           fig.canvas.mpl_connect("close_event", on_close)]
    fig.canvas.draw_idle()
    fig.canvas.start_event_loop(timeout=-1)
    for i in ids:
        fig.canvas.mpl_disconnect(i)
    return result[0] if result else ("closed",)


def click_points(fig, ax, n, title):
    """Collect n clicked points; each is marked as you click."""
    points = []
    while len(points) < n:
        ax.set_title(f"{title}  (point {len(points) + 1} of {n})\n"
                     "Tip: zoom with the toolbar, then switch zoom OFF before clicking")
        event = wait_for_input(fig)
        if event[0] == "closed":
            sys.exit("Window closed - stopped.")
        if event[0] == "click":
            points.append((event[1], event[2]))
            ax.plot(event[1], event[2], "c+", ms=16, mew=2)
    return points


# ---------------- Interactive steps ----------------
def get_video_path():
    if len(sys.argv) > 1:
        text = sys.argv[1]
    elif VIDEO_PATH:
        text = VIDEO_PATH
    else:
        text = ask("Video file (you can drag it into this terminal)")
    path = Path(text.strip().strip("'\"").replace("\\ ", " ")).expanduser()
    if not path.exists():
        sys.exit(f"Video not found: {path}")
    return path


def get_calibration(video_path, frame):
    """Return s [cm/pixel]: reuse a saved value or click two points of known length."""
    saved = json.loads(CALIBRATION_FILE.read_text()) if CALIBRATION_FILE.exists() else {}
    key = video_path.name
    if key in saved:
        s = saved[key]["s_cm_per_px"]
        if ask_yes(f"Reuse saved calibration for {key} (s = {s:.5f} cm/pixel)?"):
            return s
    elif saved:
        last = list(saved)[-1]
        s = saved[last]["s_cm_per_px"]
        if ask_yes(f"Reuse the calibration of {last} (s = {s:.5f} cm/pixel)? "
                   "Only if the camera and container did not move", default=False):
            saved[key] = dict(saved[last], copied_from=last)
            CALIBRATION_FILE.write_text(json.dumps(saved, indent=2))
            return s

    fig, ax = new_figure()
    ax.imshow(frame)
    p1, p2 = click_points(fig, ax, 2, "CALIBRATION: click both ends of a known length")
    plt.close(fig)
    length_cm = float(ask("Real length between those two points, in cm"))
    d_pixels = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
    s = calibration_factor(p1, p2, length_cm)
    print(f"Calibration: {length_cm} cm / {d_pixels:.1f} pixels = {s:.5f} cm/pixel")
    saved[key] = {"length_cm": length_cm, "d_pixels": d_pixels, "s_cm_per_px": s,
                  "points_px": [list(p1), list(p2)]}
    CALIBRATION_FILE.write_text(json.dumps(saved, indent=2))
    return s


def click_bubble(cap, n_frames, fps):
    """Show one frame every STEP_SECONDS and record the clicked bubble centre.
    Keys: right = skip, left = back, up/down = jump 10 steps,
    backspace = delete point on this frame, Enter = finish."""
    step = max(1, round(STEP_SECONDS * fps))
    print(f"Showing one frame every {step} frames ({step / fps:.3f} s).")
    points = {}   # frame index -> (x, y)
    index = 0
    fig, ax = new_figure()
    image = ax.imshow(read_frame(cap, 0))
    trail, = ax.plot([], [], "r.", ms=6)
    current, = ax.plot([], [], "y+", ms=18, mew=2)
    print("Click the bubble centre. Right arrow = skip frame, left = back, "
          "up/down = jump 10 steps, backspace = delete point, Enter = finish.")
    while True:
        frame = read_frame(cap, index)
        if frame is None:
            break
        image.set_data(frame)
        trail.set_data([p[0] for p in points.values()], [p[1] for p in points.values()])
        here = points.get(index)
        current.set_data([here[0]] if here else [], [here[1]] if here else [])
        ax.set_title(f"BUBBLE  frame {index}/{n_frames - 1}   t = {index / fps:.3f} s   "
                     f"({len(points)} points)\nclick centre | → skip | ← back | "
                     "↑↓ jump | backspace delete | Enter finish")
        event = wait_for_input(fig)
        if event[0] == "click":
            points[index] = (event[1], event[2])
            index += step
        elif event[0] == "closed" or event[1] in ("enter", "escape"):
            break
        elif event[1] == "right":
            index += step
        elif event[1] == "left":
            index = max(0, index - step)
        elif event[1] == "up":
            index += 10 * step
        elif event[1] == "down":
            index = max(0, index - 10 * step)
        elif event[1] == "backspace":
            points.pop(index, None)
        if index >= n_frames:
            break
    plt.close(fig)
    return [[f, x, y] for f, (x, y) in sorted(points.items())]


def measure_radius(cap, clicks):
    """On N_RADIUS frames, click two opposite edges of the bubble (its diameter)."""
    chosen = sorted(set(np.linspace(0, len(clicks) - 1, N_RADIUS).round().astype(int)))
    fig, ax = new_figure()
    edges = []
    for i in chosen:
        f, x, y = clicks[i]
        frame = read_frame(cap, f)
        half = 0.06 * max(frame.shape[:2])
        ax.clear()
        ax.imshow(frame)
        ax.set_xlim(x - half, x + half)
        ax.set_ylim(y + half, y - half)
        p1, p2 = click_points(fig, ax, 2, f"RADIUS (frame {f}): click two opposite bubble edges")
        edges.append([f, p1[0], p1[1], p2[0], p2[1]])
    plt.close(fig)
    return edges


def choose_fit_range(t, h):
    """Click the start and end of the straight part of h(t). Enter = second half."""
    fig, ax = new_figure((8, 5))
    ax.plot(t, h, "o")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Height (cm)")
    ax.grid(True)
    ax.set_title("FIT RANGE: click START and END of the constant-speed (straight) part\n"
                 "Enter = use the second half of the data")
    picks = []
    while len(picks) < 2:
        event = wait_for_input(fig)
        if event[0] == "click":
            picks.append(float(event[1]))
            ax.axvline(event[1], color="r", ls="--")
        elif event[0] == "closed" or event[1] == "enter":
            break
    plt.close(fig)
    if len(picks) < 2:
        return [float(t[len(t) // 2]), float(t[-1])]
    return [min(picks), max(picks)]


# ---------------- Analysis and output ----------------
def analyse(m, out_dir):
    frames, x_px, y_px = np.array(m["clicks"], dtype=float).T
    t = frames / m["fps"]
    s = m["s_cm_per_px"]
    h = heights_cm(y_px, s)
    v = np.gradient(h, t)

    t1, t2 = m["fit_range_s"]
    in_fit = (t >= t1) & (t <= t2)
    if in_fit.sum() < 3:
        sys.exit("Fewer than 3 points in the fit range - choose a wider range.")
    vt, b, vt_se = fit_terminal_velocity(t[in_fit], h[in_fit])

    diam_px = np.array([np.hypot(x2 - x1, y2 - y1) for _, x1, y1, x2, y2 in m["radius_clicks"]])
    R_cm = s * diam_px / 2
    R_mean = R_cm.mean()
    R_std = R_cm.std(ddof=1) if len(R_cm) > 1 else 0.0

    rho, rho_std = m["rho_liquid"], m["rho_liquid_std"]
    mu = stokes_viscosity(R_mean / 100, vt / 100, rho)
    mu_unc = viscosity_uncertainty(mu, R_mean, R_std, vt, vt_se, rho, rho_std)
    reynolds = rho * (vt / 100) * (2 * R_mean / 100) / mu

    # Data table
    with open(out_dir / "positions.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "time_s", "x_px", "y_px", "height_cm", "velocity_cm_s", "in_fit"])
        for row in zip(frames.astype(int), t, x_px, y_px, h, v, in_fit.astype(int)):
            w.writerow([f"{val:.6g}" if isinstance(val, float) else val for val in row])

    # Plots
    name = out_dir.name
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(t, h, "o", label="measured")
    ax.plot(t[in_fit], vt * t[in_fit] + b, "r-", lw=2,
            label=f"linear fit: $v_t$ = {vt:.3f} ± {vt_se:.3f} cm/s")
    ax.axvspan(t1, t2, color="r", alpha=0.08)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Height above first point (cm)")
    ax.set_title(f"Bubble position vs time — {name}")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "position_vs_time.png", dpi=200)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(t, v, "o-", label="point velocity (finite differences)")
    ax.axhline(vt, color="r", lw=2, label=f"terminal velocity = {vt:.3f} cm/s")
    ax.axvspan(t1, t2, color="r", alpha=0.08)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Velocity (cm/s)")
    ax.set_ylim(min(0, v.min()) * 1.2, max(v.max(), vt) * 1.3)
    ax.set_title(f"Bubble velocity vs time — {name}")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "velocity_vs_time.png", dpi=200)

    results = {"fluid": m["fluid"], "rho_liquid_kg_m3": rho, "rho_liquid_std_kg_m3": rho_std,
               "s_cm_per_px": s, "fps": m["fps"], "n_points": int(len(t)),
               "fit_range_s": [t1, t2], "n_fit_points": int(in_fit.sum()),
               "radius_cm_each": R_cm.tolist(), "radius_cm": R_mean, "radius_std_cm": R_std,
               "terminal_velocity_cm_s": vt, "terminal_velocity_se_cm_s": vt_se,
               "viscosity_Pa_s": mu, "viscosity_unc_Pa_s": mu_unc, "reynolds": reynolds}
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    update_summary(name, results)

    print(f"\n===== Results for {name} ({m['fluid']}) =====")
    print(f"Calibration      s   = {s:.5f} cm/pixel")
    print(f"Points clicked       = {len(t)}  (fit uses {in_fit.sum()} between {t1:.3f} and {t2:.3f} s)")
    print(f"Bubble radius    R   = {R_mean:.4f} ± {R_std:.4f} cm  ({len(R_cm)} measurements)")
    print(f"Terminal speed   v_t = {vt:.4f} ± {vt_se:.4f} cm/s  (± = fit standard error)")
    print(f"Liquid density   rho = {rho:g} ± {rho_std:g} kg/m^3")
    print(f"Viscosity        mu  = {mu:.4g} ± {mu_unc:.2g} Pa s")
    print(f"Reynolds number  Re  = {reynolds:.3g}  (Stokes law needs Re << 1)")
    print(f"Saved in {out_dir}")
    plt.show()


def update_summary(name, r):
    """Keep one row per bubble in results/summary.csv and print mean ± std per fluid."""
    path = RESULTS_DIR / "summary.csv"
    rows = {}
    if path.exists():
        with open(path, newline="") as fh:
            rows = {row["bubble"]: row for row in csv.DictReader(fh)}
    rows[name] = {"bubble": name, "fluid": r["fluid"],
                  "rho_kg_m3": f"{r['rho_liquid_kg_m3']:g}",
                  "R_cm": f"{r['radius_cm']:.5g}", "R_std_cm": f"{r['radius_std_cm']:.3g}",
                  "vt_cm_s": f"{r['terminal_velocity_cm_s']:.5g}",
                  "vt_se_cm_s": f"{r['terminal_velocity_se_cm_s']:.3g}",
                  "mu_Pa_s": f"{r['viscosity_Pa_s']:.5g}",
                  "mu_unc_Pa_s": f"{r['viscosity_unc_Pa_s']:.3g}",
                  "Re": f"{r['reynolds']:.3g}"}
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[name]))
        w.writeheader()
        w.writerows(rows.values())

    print("\nAll bubbles so far (results/summary.csv), mean ± std per fluid:")
    for fluid in sorted({row["fluid"] for row in rows.values()}):
        group = [row for row in rows.values() if row["fluid"] == fluid]
        print(f"  {fluid} ({len(group)} bubbles)")
        for key, unit in (("R_cm", "cm"), ("vt_cm_s", "cm/s"), ("mu_Pa_s", "Pa s")):
            vals = np.array([float(row[key]) for row in group])
            std = vals.std(ddof=1) if len(vals) > 1 else 0.0
            print(f"    {key:8s} = {vals.mean():.4g} ± {std:.2g} {unit}")


def main():
    video_path = get_video_path()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        sys.exit(f"OpenCV could not open {video_path}")
    fps = FPS_OVERRIDE or cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video {video_path.name}: {fps:.3f} fps, {n_frames} frames ({n_frames / fps:.2f} s)")

    bubble = ask("Bubble number (to track several bubbles in one video)", "1")
    out_dir = RESULTS_DIR / f"{video_path.stem}_bubble{bubble}"
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = out_dir / "measurements.json"

    if saved.exists() and ask_yes("Reuse the saved clicks for this bubble (no new clicking)?"):
        m = json.loads(saved.read_text())
    else:
        m = {"video": video_path.name, "fps": fps, "step_seconds": STEP_SECONDS}
        m["s_cm_per_px"] = get_calibration(video_path, read_frame(cap, 0))
        m["clicks"] = click_bubble(cap, n_frames, fps)
        if len(m["clicks"]) < 3:
            sys.exit("Need at least 3 bubble positions.")
        m["radius_clicks"] = measure_radius(cap, m["clicks"])
        m["fluid"] = ask("Fluid name (e.g. glycerol)", "water")
        m["rho_liquid"], m["rho_liquid_std"] = ask_number_with_std(
            "Liquid density in kg/m^3 (optionally followed by its std, e.g. '1260 5')")
        frames, _, y_px = np.array(m["clicks"], dtype=float).T
        m["fit_range_s"] = choose_fit_range(frames / fps, heights_cm(y_px, m["s_cm_per_px"]))
        saved.write_text(json.dumps(m, indent=2))
    cap.release()
    analyse(m, out_dir)


if __name__ == "__main__":
    main()
