"""
Lab 1 - Stokes drag: track rising bubbles and estimate the viscosity of each liquid.

Run:   python lab1_stokes/stokes_bubble.py  [path/to/video.mp4]   measure a new bubble
       python lab1_stokes/stokes_bubble.py --all                  redo every saved bubble
Set VIDEO_PATH below to use the same video each time. If no path is given, you are asked for it.

Steps: calibrate (click two ends of a known length) -> click the bubble once and press "t"
to track it automatically (or click it frame by frame) -> click the bubble edges to measure
its radius -> choose the fluid -> pick the constant-speed part of the motion.
Results (with error bars) are saved in results/<video>_bubble<N>/, including one figure
with the position and the velocity v(t) of the bubble against time.
The liquid densities are calculated from the mass and volume measurements in fluids.json.
"""
import csv
import json
import re
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

# ---------------- Settings you may change ----------------
VIDEO_PATH = ""          # e.g. r"C:\Users\you\Videos\bubbles.mp4"
STEP_SECONDS = 0.05      # time between points (clicked or tracked); smaller = more points
FPS_OVERRIDE = None      # e.g. 240 if a slow-motion video reports the wrong frame rate
N_RADIUS = 3             # number of frames on which the bubble diameter is measured
POSITION_ERROR_PX = 1.5  # uncertainty of each bubble position, in pixels
RULER_ERROR_CM = 0.05    # uncertainty of the calibration length (half of a 1 mm division)
TRACK_BOX_PX = 6         # half size of the patch that recognises the bubble (≈ its radius in px)
TRACK_SEARCH_PX = 25     # how far the bubble may be from its predicted position, in pixels
TRACK_MIN_SCORE = 0.5    # tracking stops when the match is worse than this (0 to 1)
BACKGROUND_SECONDS = 5   # frames within ± this time make the still background
RHO_GAS = 1.2            # air density, kg/m^3
G = 9.81                 # gravity, m/s^2

HERE = Path(__file__).resolve().parent
CALIBRATION_FILE = HERE / "calibration.json"
FLUIDS_FILE = HERE / "fluids.json"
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


def calibration_error(length_cm, d_pixels):
    """sigma_s from the ruler error and the error of the two clicked ends."""
    s = length_cm / d_pixels
    return s * np.hypot(RULER_ERROR_CM / length_cm, np.sqrt(2) * POSITION_ERROR_PX / d_pixels)


def heights_cm(y_pixels, s):
    """Height risen since the first point, in cm. Image y grows downwards."""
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


def point_velocities(t, h, s, s_err):
    """Velocity at each point (central differences) and its error from the position errors."""
    v = np.gradient(h, t)
    dt = np.empty_like(t)                     # time span used by each finite difference
    dt[1:-1] = t[2:] - t[:-2]
    dt[0], dt[-1] = t[1] - t[0], t[-1] - t[-2]
    v_err = np.hypot(np.sqrt(2) * s * POSITION_ERROR_PX / dt, v * s_err / s)
    return v, v_err


def standard_error(values):
    a = np.asarray(values, dtype=float)
    return a.std(ddof=1) / np.sqrt(len(a)) if len(a) > 1 else 0.0


def density(full_g, empty_g, volume_mL, scale_error_g, syringe_error_mL):
    """rho = (mean full syringe - mean empty syringe) / V, in kg/m^3.
    Mass error: standard error of both sets of weighings plus the scale error of each.
    Volume error: the syringe reading error."""
    m = np.mean(full_g) - np.mean(empty_g)
    m_err = np.sqrt(standard_error(full_g) ** 2 + standard_error(empty_g) ** 2
                    + 2 * scale_error_g**2)
    rho = 1000 * m / volume_mL
    return float(rho), float(rho * np.hypot(m_err / m, syringe_error_mL / volume_mL))


def carmen_density(fluid, data):
    """Return Carmen's density and linearly propagated error in kg/m^3.

    Repeated weight readings are averaged. Uncertainties use the requested
    first-order sum of absolute derivative contributions, not quadrature.
    """
    measurements = data.get("measurements", {})
    errors = data.get("measurement_errors", {})
    full_key = f"weight_{fluid}_plus_syringe_g"
    volume_key = f"vol_{fluid}_mL"
    required = (measurements.get("weight_syringe_g"), measurements.get(full_key),
                measurements.get(volume_key), errors.get("weight_syringe_g"),
                errors.get(full_key), errors.get(volume_key))
    if any(value is None for value in required):
        return None

    empty_values, full_values, volume = required[:3]
    if not empty_values or not full_values:
        return None
    empty_g = float(np.mean(empty_values))
    full_g = float(np.mean(full_values))
    volume_mL = float(volume)
    if volume_mL <= 0:
        return None

    empty_error_g, full_error_g, volume_error_mL = map(float, required[3:])
    if min(empty_error_g, full_error_g, volume_error_mL) < 0:
        return None

    mass_g = full_g - empty_g
    if mass_g <= 0:
        return None
    rho = 1000 * mass_g / volume_mL
    rho_error = 1000 * (
        (full_error_g + empty_error_g) / volume_mL
        + abs(mass_g) * volume_error_mL / volume_mL**2
    )
    return float(rho), float(rho_error)


def stokes_viscosity(R_m, vt_m_s, rho_liquid, rho_gas=RHO_GAS, g=G):
    """mu = 2 R^2 (rho_l - rho_g) g / (9 v_t), all in SI units -> Pa s."""
    return 2 * R_m**2 * (rho_liquid - rho_gas) * g / (9 * vt_m_s)


def viscosity_uncertainty(mu, R, R_std, vt, vt_std, rho_liquid, rho_std, s_rel=0.0,
                          rho_gas=RHO_GAS):
    """(s_mu/mu)^2 = (2 s_R/R)^2 + (s_v/v)^2 + (s_rho/(rho_l-rho_g))^2 + (s_s/s)^2.
    The calibration s enters once because mu ~ R^2/v ~ s^2/s = s."""
    rel = np.sqrt((2 * R_std / R) ** 2 + (vt_std / vt) ** 2
                  + (rho_std / (rho_liquid - rho_gas)) ** 2 + s_rel**2)
    return mu * rel


# ---------------- Small helpers ----------------
def clean(text):
    """Remove arrow-key codes (e.g. ^[[A) typed by mistake in the terminal."""
    return re.sub(r"\x1b\[[0-9;]*[A-Za-z]|[\x00-\x1f]", "", text).strip()


def ask(question, default=None):
    prompt = f"{question} [{default}]: " if default is not None else f"{question}: "
    answer = clean(input(prompt))
    return answer if answer else str(default)


def ask_yes(question, default=True):
    return ask(question + " (y/n)", "y" if default else "n").lower().startswith("y")


def ask_number_with_std(question):
    """Read 'value' or 'value std' (e.g. '1260 5'). Returns (value, std)."""
    numbers = [float(x) for x in ask(question).replace("±", " ").replace(",", " ").split()]
    return numbers[0], (numbers[1] if len(numbers) > 1 else 0.0)


def load_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def read_frame(cap, index):
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if ok else None


def new_figure(figsize=(9, 7)):
    fig, ax = plt.subplots(figsize=figsize)
    plt.show(block=False)
    print("  -> A figure window is open (it may be behind VS Code). Click and press keys there.")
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


# ---------------- Automatic tracking ----------------
def gray(frame):
    return cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY).astype(np.float32)


def background(cap, start, fps, n_frames):
    """Still image without bubbles: median of 31 frames within ±BACKGROUND_SECONDS."""
    span = BACKGROUND_SECONDS * fps
    frames = [read_frame(cap, f) for f in
              np.linspace(max(0, start - span), min(n_frames - 1, start + span), 31).astype(int)]
    return np.median([gray(f) for f in frames if f is not None], axis=0)


def track_bubble(cap, start, x, y, step, n_frames, fps):
    """Follow the bubble clicked at (x, y) on frame `start`, every `step` frames.
    The still background (graduations, ruler) is subtracted, so only moving things remain.
    In each frame it looks, near the predicted position, for the patch that best matches
    the bubble as it looked when clicked. Stops when the match gets poor or the bubble
    moves down (it reached the surface or was lost)."""
    b, r = TRACK_BOX_PX, TRACK_SEARCH_PX
    bg = background(cap, start, fps, n_frames)
    img = gray(read_frame(cap, start)) - bg
    H, W = img.shape
    cx, cy = round(x), round(y)
    if not (b <= cx < W - b and b <= cy < H - b):
        return {}
    template = img[cy - b:cy + b + 1, cx - b:cx + b + 1]
    found, vx, vy = {}, 0.0, 0.0
    for f in range(start + step, n_frames, step):
        frame = read_frame(cap, f)
        if frame is None:
            break
        px, py = round(x + vx), round(y + vy)            # predicted position
        x0, y0, x1, y1 = px - b - r, py - b - r, px + b + r + 1, py + b + r + 1
        if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
            break
        patch = gray(frame)[y0:y1, x0:x1] - bg[y0:y1, x0:x1]
        score = cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED)
        _, best, _, (mx, my) = cv2.minMaxLoc(score)
        nx, ny = x0 + mx + b + (x - cx), y0 + my + b + (y - cy)
        if best < TRACK_MIN_SCORE or ny > y + 2:
            break
        vx, vy, x, y = nx - x, ny - y, nx, ny
        cx, cy = round(x), round(y)
        found[f] = (float(x), float(y))
    return found


# ---------------- Interactive steps ----------------
def get_video_path(data_source, fluid):
    if len(sys.argv) > 1:
        text = sys.argv[1]
    elif VIDEO_PATH:
        text = VIDEO_PATH
    else:
        data = load_json(FLUIDS_FILE).get(data_source, {})
        text = data.get("video_paths", {}).get(fluid, "")
        if not text:
            text = ask(f"Video file for {data_source}'s {fluid} data "
                       "(you can drag it into this terminal)")
        else:
            text = str(HERE.parent / text)          # paths in fluids.json start at the repo folder
    path = Path(text.strip().strip("'\"").replace("\\ ", " ")).expanduser()
    if not path.exists():
        sys.exit(f"Video not found: {path}")
    return path


def get_calibration(video_path, frame):
    """Return s [cm/pixel]: reuse a saved value or click two points of known length."""
    saved = load_json(CALIBRATION_FILE)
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
    """Show one frame every STEP_SECONDS and record the bubble centre.
    Click = mark centre, t = track automatically from the last click,
    right/left = one step, up/down = 1 s, backspace = delete point, Enter = finish."""
    step = max(1, round(STEP_SECONDS * fps))
    jump = max(step, round(fps / step) * step)        # about 1 s, a whole number of steps
    print(f"Showing one frame every {step} frames ({step / fps:.3f} s).")
    print("Go to the frame where the bubble is clearly visible, click its centre and press t "
          "to track it automatically. Check the red points with the left arrow and click to "
          "correct any of them. Enter = finish.")
    points = {}   # frame index -> (x, y)
    index, last_click = 0, None
    fig, ax = new_figure()
    image = ax.imshow(read_frame(cap, 0))
    trail, = ax.plot([], [], "r.", ms=4)
    current, = ax.plot([], [], "y+", ms=18, mew=2)
    while True:
        frame = read_frame(cap, index)
        if frame is None:
            break
        image.set_data(frame)
        trail.set_data([p[0] for p in points.values()], [p[1] for p in points.values()])
        here = points.get(index)
        current.set_data([here[0]] if here else [], [here[1]] if here else [])
        ax.set_title(f"BUBBLE  frame {index}/{n_frames - 1}   t = {index / fps:.3f} s   "
                     f"({len(points)} points)\nclick centre | t auto-track | → ← step | "
                     "↑↓ 1 s | backspace delete | Enter finish", fontsize=10)
        event = wait_for_input(fig)
        if event[0] == "click":
            points[index] = (event[1], event[2])
            last_click = index
            index += step
        elif event[0] == "closed" or event[1] in ("enter", "escape"):
            break
        elif event[1] == "t":
            if last_click is None:
                print("Click the bubble centre first, then press t.")
                continue
            print("Tracking...")
            found = track_bubble(cap, last_click, *points[last_click], step, n_frames, fps)
            points.update(found)
            print(f"Tracked {len(found)} more points from frame {last_click}.")
            if found:
                index = max(found)                   # show where the tracking stopped
        elif event[1] == "right":
            index += step
        elif event[1] == "left":
            index = max(0, index - step)
        elif event[1] == "up":
            index += jump
        elif event[1] == "down":
            index = max(0, index - jump)
        elif event[1] == "backspace":
            points.pop(index, None)
        index = min(index, (n_frames - 1) // step * step)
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


def choose_option(question, choices):
    """Ask for one option by name or number, returning its normalized name."""
    print(question)
    for i, choice in enumerate(choices, 1):
        print(f"  {i}. {choice}")
    while True:
        answer = clean(ask(f"{question} ({'/'.join(choices)})")).lower()
        if answer.isdigit() and 1 <= int(answer) <= len(choices):
            return choices[int(answer) - 1]
        for choice in choices:
            if answer == choice.lower():
                return choice
        print(f"Choose one of: {', '.join(choices)}.")


def choose_fluid(m, fluid, data_source):
    """Set the selected fluid and reject datasets without complete density inputs."""
    m["fluid"] = fluid
    m["data_source"] = data_source
    measured = fluid_density(fluid, data_source)
    if measured is None:
        if data_source == "carmen":
            sys.exit("Carmen's density measurements are incomplete or invalid. "
                     f"Check the measurements and their errors in {FLUIDS_FILE}.")
        sys.exit(f"No density measurements for '{fluid}' in {data_source}'s dataset "
                 f"in {FLUIDS_FILE}.")


def fluid_density(name, data_source="silvia"):
    """(rho, sigma_rho) in kg/m^3 from the selected dataset, or None."""
    data = load_json(FLUIDS_FILE)
    dataset = data.get(data_source)
    if data_source == "carmen":
        return carmen_density(name, dataset) if dataset else None
    if dataset is None and "empty_syringe_g" in data:
        # Support older flat fluids.json files, including the synthetic-video check.
        dataset = data
    if not dataset:
        return None
    fluids = dataset.get("fluids", dataset)
    f = fluids.get(name)
    if (not f or not f.get("full_syringe_g") or not dataset.get("empty_syringe_g")
            or not dataset.get("volume_mL")):
        return None
    if "scale_error_g" not in dataset or "syringe_error_mL" not in dataset:
        return None
    return density(f["full_syringe_g"], dataset["empty_syringe_g"], dataset["volume_mL"],
                   dataset["scale_error_g"], dataset["syringe_error_mL"])


def choose_fit_range(t, h):
    """Click the start and end of the straight part of h(t). Enter = second half."""
    fig, ax = new_figure((8, 5))
    ax.plot(t, h, "o", ms=3)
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


def reselect_fit_range(m):
    """Choose a new fit range from the positions in saved measurements."""
    frames, _, y_px = np.array(m["clicks"], dtype=float).T
    return choose_fit_range(frames / m["fps"], heights_cm(y_px, m["s_cm_per_px"]))


# ---------------- Analysis and output ----------------
def analyse(m, out_dir, show=True):
    m["fluid"] = clean(m["fluid"])
    frames, x_px, y_px = np.array(m["clicks"], dtype=float).T
    t = frames / m["fps"]
    s = m["s_cm_per_px"]
    cal = load_json(CALIBRATION_FILE).get(m["video"], {})
    s_err = calibration_error(cal["length_cm"], cal["d_pixels"]) if "d_pixels" in cal else 0.0
    h = heights_cm(y_px, s)
    h_err = np.hypot(s * POSITION_ERROR_PX, h * s_err / s)
    v, v_err = point_velocities(t, h, s, s_err)

    t1, t2 = m["fit_range_s"]
    in_fit = (t >= t1) & (t <= t2)
    if in_fit.sum() < 3:
        sys.exit("Fewer than 3 points in the fit range - choose a wider range.")
    vt, b, vt_se = fit_terminal_velocity(t[in_fit], h[in_fit])
    vt_err = np.hypot(vt_se, vt * s_err / s)          # fit error + calibration error

    diam_px = np.array([np.hypot(x2 - x1, y2 - y1) for _, x1, y1, x2, y2 in m["radius_clicks"]])
    R_cm = s * diam_px / 2
    R_mean = R_cm.mean()
    R_std = R_cm.std(ddof=1) if len(R_cm) > 1 else 0.0
    R_err = np.hypot(R_std, R_mean * s_err / s)

    measured = fluid_density(m["fluid"], m.get("data_source", "silvia"))
    rho, rho_std = measured if measured else (m["rho_liquid"], m["rho_liquid_std"])
    mu = stokes_viscosity(R_mean / 100, vt / 100, rho)
    mu_unc = viscosity_uncertainty(mu, R_mean, R_std, vt, vt_se, rho, rho_std, s_err / s)
    reynolds = rho * (vt / 100) * (2 * R_mean / 100) / mu

    # Data table
    with open(out_dir / "positions.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "time_s", "x_px", "y_px", "height_cm", "height_err_cm",
                    "velocity_cm_s", "velocity_err_cm_s", "in_fit"])
        for row in zip(frames.astype(int), t, x_px, y_px, h, h_err, v, v_err, in_fit.astype(int)):
            w.writerow([f"{val:.6g}" if isinstance(val, float) else val for val in row])

    # Plots: position (top) and velocity (bottom) against the same time axis
    name = out_dir.name
    fig, (ax, ax_v) = plt.subplots(2, 1, figsize=(7, 8), sharex=True)
    ax.errorbar(t, h, yerr=h_err, fmt="o", ms=3, capsize=2, elinewidth=0.8, label="measured")
    ax.plot(t[in_fit], vt * t[in_fit] + b, "r-", lw=2,
            label=f"linear fit: $v_t$ = {vt:.3f} ± {vt_err:.3f} cm/s")
    ax.axvspan(t1, t2, color="r", alpha=0.08)
    ax.set_ylabel("Height above first point (cm)")
    ax.set_title(f"Bubble position and velocity vs time — "
                 f"{m.get('data_source', 'silvia').capitalize()} {m['fluid']}, {name}", fontsize=9)
    ax.grid(True)
    ax.legend()

    ax_v.errorbar(t, v, yerr=v_err, fmt="o-", ms=3, lw=1.5, capsize=2, elinewidth=0.8,
                  label="velocity v(t) (central differences)")
    ax_v.axhline(vt, color="r", ls="--", lw=2,
                 label=f"terminal velocity = {vt:.3f} ± {vt_err:.3f} cm/s")
    ax_v.axhspan(vt - vt_err, vt + vt_err, color="r", alpha=0.15)
    ax_v.axhline(0, color="k", lw=0.8)
    ax_v.axvspan(t1, t2, color="r", alpha=0.08)
    ax_v.set_xlabel("Time (s)")
    ax_v.set_ylabel("Velocity (cm/s)")
    ax_v.set_ylim(min(0, np.percentile(v - v_err, 2)) * 1.2, np.percentile(v + v_err, 98) * 1.2)
    ax_v.grid(True)
    ax_v.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "position_velocity_vs_time.png", dpi=200)

    results = {"fluid": m["fluid"], "data_source": m.get("data_source", "silvia"),
               "rho_liquid_kg_m3": rho, "rho_liquid_std_kg_m3": rho_std,
               "s_cm_per_px": s, "s_err_cm_per_px": s_err, "fps": m["fps"],
               "n_points": int(len(t)), "fit_range_s": [t1, t2], "n_fit_points": int(in_fit.sum()),
               "radius_cm_each": R_cm.tolist(), "radius_cm": R_mean, "radius_err_cm": R_err,
               "terminal_velocity_cm_s": vt, "terminal_velocity_err_cm_s": vt_err,
               "viscosity_Pa_s": mu, "viscosity_unc_Pa_s": mu_unc, "reynolds": reynolds}
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))

    print(f"\n===== Results for {name} ({m['fluid']}) =====")
    print(f"Calibration      s   = {s:.5f} ± {s_err:.5f} cm/pixel")
    print(f"Points           n   = {len(t)}  (fit uses {in_fit.sum()} between {t1:.3f} and {t2:.3f} s)")
    print(f"Bubble radius    R   = {R_mean:.4f} ± {R_err:.4f} cm  ({len(R_cm)} measurements)")
    print(f"Terminal speed   v_t = {vt:.4f} ± {vt_err:.4f} cm/s")
    print(f"Data source          = {m.get('data_source', 'silvia').capitalize()}")
    print(f"Liquid density   rho = {rho:.1f} ± {rho_std:.1f} kg/m^3"
          f"{'  (from fluids.json)' if measured else '  (typed in)'}")
    print(f"Viscosity        mu  = {mu:.4g} ± {mu_unc:.2g} Pa s")
    print(f"Reynolds number  Re  = {reynolds:.3g}  (Stokes law needs Re << 1)")
    if reynolds > 0.5:
        print("  WARNING: Re is not << 1, so Stokes' law is not accurate for this bubble.")
    print(f"Saved in {out_dir}")
    if show:
        plt.show()
    plt.close("all")
    return name, results


def write_summary(all_results):
    """results/summary.csv (one row per bubble), mean ± std per fluid and a comparison plot."""
    path = RESULTS_DIR / "summary.csv"
    rows = {}
    if path.exists():
        with open(path, newline="") as fh:
            rows = {row["bubble"]: row for row in csv.DictReader(fh)}
    for name, r in all_results:
        rows[name] = {"bubble": name, "fluid": r["fluid"],
                      "data_source": r.get("data_source", "silvia"),
                      "rho_kg_m3": f"{r['rho_liquid_kg_m3']:.5g}",
                      "rho_err_kg_m3": f"{r['rho_liquid_std_kg_m3']:.3g}",
                      "R_cm": f"{r['radius_cm']:.5g}", "R_err_cm": f"{r['radius_err_cm']:.3g}",
                      "vt_cm_s": f"{r['terminal_velocity_cm_s']:.5g}",
                      "vt_err_cm_s": f"{r['terminal_velocity_err_cm_s']:.3g}",
                      "mu_Pa_s": f"{r['viscosity_Pa_s']:.5g}",
                      "mu_unc_Pa_s": f"{r['viscosity_unc_Pa_s']:.3g}",
                      "Re": f"{r['reynolds']:.3g}", "n_points": r["n_points"]}
    fields = list(rows[all_results[0][0]])
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, restval="", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows.values())

    print("\nAll bubbles (results/summary.csv), mean ± std per data source and fluid:")
    groups = sorted({(row.get("data_source", "silvia"), row["fluid"])
                     for row in rows.values()})
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, (data_source, fluid) in enumerate(groups):
        group = [row for row in rows.values()
                 if row.get("data_source", "silvia") == data_source and row["fluid"] == fluid]
        print(f"  {data_source.capitalize()} — {fluid} ({len(group)} bubbles)")
        for key, unit in (("R_cm", "cm"), ("vt_cm_s", "cm/s"), ("mu_Pa_s", "Pa s")):
            vals = np.array([float(row[key]) for row in group])
            std = vals.std(ddof=1) if len(vals) > 1 else 0.0
            print(f"    {key:8s} = {vals.mean():.4g} ± {std:.2g} {unit}")
        mu = np.array([float(row["mu_Pa_s"]) for row in group])
        mu_err = np.array([float(row.get("mu_unc_Pa_s") or 0) for row in group])
        x = i + np.linspace(-0.15, 0.15, len(group)) if len(group) > 1 else [i]
        ax.errorbar(x, mu, yerr=mu_err, fmt="o", capsize=3)
        ax.hlines(mu.mean(), i - 0.25, i + 0.25, colors="k")
    ax.set_xticks(range(len(groups)), [f"{source.capitalize()} {fluid}"
                                       for source, fluid in groups], rotation=30, ha="right")
    ax.set_yscale("log")
    ax.set_ylabel("Viscosity μ (Pa s)")
    ax.set_title("Viscosity of each bubble (line = mean per fluid)")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "viscosity_by_fluid.png", dpi=200)
    plt.close(fig)


def reanalyse_all():
    """Redo every saved bubble without clicking (e.g. after changing errors in fluids.json)."""
    done = [analyse(json.loads(p.read_text()), p.parent, show=False)
            for p in sorted(RESULTS_DIR.glob("*/measurements.json"))]
    if not done:
        sys.exit("No saved bubbles in results/.")
    write_summary(done)


def main():
    if "--all" in sys.argv:
        return reanalyse_all()
    fluid = choose_option("Fluid to evaluate", ["water", "oil", "glycerol"])
    data_source = choose_option("Data source", ["silvia", "carmen"])
    video_path = get_video_path(data_source, fluid)
    m = {}
    choose_fluid(m, fluid, data_source)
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
        m["fluid"] = fluid
        m["data_source"] = data_source
        if ask_yes("Choose the fit range again using these saved bubble positions?", default=False):
            m["fit_range_s"] = reselect_fit_range(m)
        saved.write_text(json.dumps(m, indent=2))
    else:
        m.update({"video": video_path.name, "fps": fps, "step_seconds": STEP_SECONDS})
        m["s_cm_per_px"] = get_calibration(video_path, read_frame(cap, 0))
        m["clicks"] = click_bubble(cap, n_frames, fps)
        if len(m["clicks"]) < 3:
            sys.exit("Need at least 3 bubble positions.")
        m["radius_clicks"] = measure_radius(cap, m["clicks"])
        frames, _, y_px = np.array(m["clicks"], dtype=float).T
        m["fit_range_s"] = choose_fit_range(frames / fps, heights_cm(y_px, m["s_cm_per_px"]))
        saved.write_text(json.dumps(m, indent=2))
    cap.release()
    result = analyse(m, out_dir)
    write_summary([result])


if __name__ == "__main__":
    main()
