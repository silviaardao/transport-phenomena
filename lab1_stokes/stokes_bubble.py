"""
Lab 1 - Stokes drag: track rising bubbles and estimate the viscosity of each liquid.

Run:   python lab1_stokes/stokes_bubble.py  [path/to/video.mp4]   measure a new bubble
       python lab1_stokes/stokes_bubble.py --calibrate path/to/video  calibrate (or recalibrate) a video
       python lab1_stokes/stokes_bubble.py --click-error path/to/video  click one edge 10 times -> std
       python lab1_stokes/stokes_bubble.py --all                  redo every saved bubble
Set VIDEO_PATH below to use the same video each time. If no path is given, you are asked for it.

Steps: calibrate (click two ends of a known length; can be postponed) -> click the bubble
centre frame by frame (or click it once and press "t" to track it) -> click the bubble edges
to measure its radius -> pick the constant-speed part of the motion.
Time: every frame gets its real timestamp from the video (phone videos can have a variable
frame rate), so t is correct even when the frames are not equally spaced in time.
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
STEP_SECONDS = 0.05     # time between points (clicked or tracked); smaller = more points
N_RADIUS = 3             # number of frames on which the bubble diameter is measured
POSITION_ERROR_PX = 1.5  # uncertainty of each bubble position, in pixels
RULER_ERROR_CM = 0.05    # default uncertainty of the calibration length (asked when calibrating)
TRACK_BOX_PX = 6         # half size of the patch that recognises the bubble (≈ its radius in px)
TRACK_SEARCH_PX = 25     # how far the bubble may be from its predicted position, in pixels
TRACK_MIN_SCORE = 0.5    # tracking stops when the match is worse than this (0 to 1)
BACKGROUND_SECONDS = 5   # frames within ± this time make the still background
RHO_GAS = 1.2            # air density, kg/m^3
G = 9.81                 # gravity, m/s^2
RHO_WATER_LIT = 998.0    # water density at 20 °C, kg/m^3 (to calibrate the syringe volume)
MU_LITERATURE = {"water": 0.0010, "glycerol": 1.41}   # Pa s at about 20 °C
# No literature value for the oil: its type was not recorded.

HERE = Path(__file__).resolve().parent
CALIBRATION_FILE = HERE / "calibration.json"
FLUIDS_FILE = HERE / "fluids.json"
RESULTS_DIR = HERE / "results"
FRAME_TIMES_DIR = HERE / "frame_times"   # real timestamp of every frame, one file per video
CLICK_ERROR_FILE = HERE / "click_repeatability.json"   # repeated clicks on one edge (--click-error)

# Free the arrow keys and "q" from Matplotlib's shortcuts; we use them for navigation.
plt.rcParams["keymap.back"] = []
plt.rcParams["keymap.forward"] = []
plt.rcParams["keymap.quit"] = []


# ---------------- Physics and calculations ----------------
def calibration_factor(p1, p2, length_cm):
    """s = L_cm / d_pixels  [cm/pixel]."""
    d_pixels = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
    return length_cm / d_pixels


def calibration_error(length_cm, d_pixels, length_err_cm=RULER_ERROR_CM):
    """sigma_s from the error of the known length and the error of the two clicked ends."""
    s = length_cm / d_pixels
    return s * np.hypot(length_err_cm / length_cm, np.sqrt(2) * POSITION_ERROR_PX / d_pixels)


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


def error_budget(R, R_std, vt, vt_std, rho_liquid, rho_std, s_rel=0.0, rho_gas=RHO_GAS):
    """Relative contribution of each source to sigma_mu/mu. Each source is counted once:
    R_std = spread of the radius clicks and vt_std = standard error of the fit slope, both
    WITHOUT the calibration; the calibration s enters once because mu ~ R^2/v ~ s^2/s = s."""
    return {"radius": 2 * R_std / R, "velocity": vt_std / vt,
            "density": rho_std / (rho_liquid - rho_gas), "calibration": s_rel}


def viscosity_uncertainty(mu, R, R_std, vt, vt_std, rho_liquid, rho_std, s_rel=0.0,
                          rho_gas=RHO_GAS):
    """(s_mu/mu)^2 = (2 s_R/R)^2 + (s_v/v)^2 + (s_rho/(rho_l-rho_g))^2 + (s_s/s)^2."""
    budget = error_budget(R, R_std, vt, vt_std, rho_liquid, rho_std, s_rel, rho_gas)
    return mu * float(np.sqrt(sum(x**2 for x in budget.values())))


def schiller_naumann_viscosity(mu_stokes, R_m, vt_m_s, rho_liquid, n_iter=100):
    """Viscosity with the finite-Re drag F = 6 pi mu R v (1 + 0.15 Re^0.687), Re = rho v 2R / mu.
    Solved by iteration: mu = mu_stokes / (1 + 0.15 Re(mu)^0.687). Returns (mu, Re)."""
    mu = mu_stokes
    for _ in range(n_iter):
        re = rho_liquid * vt_m_s * 2 * R_m / mu
        mu = mu_stokes / (1 + 0.15 * re**0.687)
    return mu, rho_liquid * vt_m_s * 2 * R_m / mu


def wall_factor(diameter_ratio):
    """Haberman & Sayre (1958) wall-correction factor K for a rigid sphere moving along the
    axis of a cylinder at low Re, lambda = d_sphere / D_cylinder:
    K = (1 - 0.75857 l^5) / (1 - 2.1050 l + 2.0865 l^3 - 1.7068 l^5 + 0.72603 l^6).
    The walls slow the sphere: v_measured = v_unbounded / K, so mu = mu_Stokes / K.
    Stated for lambda up to about 0.6; outside that, the value is only indicative."""
    lam = diameter_ratio
    return (1 - 0.75857 * lam**5) / (1 - 2.1050 * lam + 2.0865 * lam**3 - 1.7068 * lam**5
                                     + 0.72603 * lam**6)


def fluid_viscosity(mu_values, mu_random_each, systematic_rel):
    """Viscosity of one fluid from several bubbles.
    Random part (different for each bubble: radius clicks, velocity fit): the standard
    deviation of the bubbles' mu (for one bubble, its own random error).
    Systematic part (the same for every bubble of the fluid: calibration s, density):
    sigma_sys = mean(mu) * sqrt((sigma_s/s)^2 + (sigma_rho/(rho_l - rho_g))^2). It does not
    get smaller by averaging bubbles, so it is added after averaging:
    sigma_mu = sqrt(sigma_random^2 + sigma_sys^2).
    Returns mean, sigma_random (std), standard error of the mean, sigma_sys, sigma_total."""
    mu = np.asarray(mu_values, dtype=float)
    mean = float(mu.mean())
    if len(mu) > 1:
        random_std = float(mu.std(ddof=1))
        sem = random_std / np.sqrt(len(mu))
    else:
        random_std = sem = float(np.asarray(mu_random_each, dtype=float)[0])
    sys_abs = mean * systematic_rel
    return mean, random_std, float(sem), sys_abs, float(np.hypot(random_std, sys_abs))


def water_normalised_density(rho, data_source="silvia"):
    """Density with the syringe volume calibrated with water: V_eff = m_water / 998 kg/m^3,
    i.e. rho * 998 / rho_water(measured). Returns None if water was not weighed."""
    water = fluid_density("water", data_source)
    return None if water is None else rho * RHO_WATER_LIT / water[0]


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


def fmt(value, spec):
    """Format a number for the CSV tables; empty if there is no value."""
    return "" if value is None else format(value, spec)


def cylinder_info(video_name):
    """Settings of the cylinder filmed in this video (fluids.json, "cylinders"): spacing of
    its long scale marks and their uncertainty, and its inner diameter (None = not known)."""
    return load_json(FLUIDS_FILE).get("cylinders", {}).get(video_name, {})


class Video:
    """A video whose frames are identified by their real timestamps (PTS).

    Phone videos can have a variable frame rate (glycerol.MOV alternates 16.7 and 33.3 ms
    between frames), so t = frame / fps can be wrong by seconds, and in such a video OpenCV
    lands on the wrong frame when asked for a frame number. What OpenCV does report correctly
    is the timestamp of the frame it has just read. So:
    - the timestamps of all frames are read once, in order, and saved in
      frame_times/<video>.json (it takes a few seconds for a 4K video);
    - to show frame k, the video jumps to a time a little before frame k and reads forward
      until the timestamp of the frame read is that of frame k."""

    MAX_FORWARD = 400    # frames read forward instead of jumping

    def __init__(self, path):
        self.path = Path(path)
        self.name = self.path.name
        self.cap = cv2.VideoCapture(str(self.path))
        if not self.cap.isOpened():
            sys.exit(f"OpenCV could not open {self.path}")
        self.times = self._frame_times()
        self.n_frames = len(self.times)
        self.fps = (self.n_frames - 1) / (self.times[-1] - self.times[0])   # mean frame rate
        self.next = 0                      # index of the frame that the next grab returns
        self.last = None                   # (index, image) of the last frame returned

    def _frame_times(self):
        cache = FRAME_TIMES_DIR / f"{self.name}.json"
        size = self.path.stat().st_size
        if cache.exists():
            saved = json.loads(cache.read_text())
            if saved.get("size_bytes") == size:
                return np.array(saved["times_s"])
        print(f"Reading every frame of {self.name} once to get its real time...")
        times = []
        while self.cap.grab():
            times.append(self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
        self._reopen()
        if len(times) < 2 or np.any(np.diff(times) <= 0):
            sys.exit(f"Could not read increasing frame times from {self.name}.")
        FRAME_TIMES_DIR.mkdir(exist_ok=True)
        dt = np.diff(times)
        cache.write_text(json.dumps({
            "video": self.name, "size_bytes": size, "n_frames": len(times),
            "source": "OpenCV CAP_PROP_POS_MSEC of each frame, read in order",
            "min_max_frame_interval_ms": [round(1000 * dt.min(), 2), round(1000 * dt.max(), 2)],
            "times_s": [round(t, 6) for t in times]}, indent=1))
        return np.array(times)

    def _reopen(self):
        self.cap.release()
        self.cap = cv2.VideoCapture(str(self.path))
        self.next = 0

    def _grab(self):
        """Grab the next frame and return its index, found from its timestamp."""
        if not self.cap.grab():
            raise RuntimeError(f"{self.name}: could not read past frame {self.next - 1}")
        t = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        i = int(np.argmin(np.abs(self.times - t)))
        if abs(self.times[i] - t) > 1e-4:
            raise RuntimeError(f"{self.name}: frame time {t:.4f} s is not in the frame list")
        self.next = i + 1
        return i

    def read(self, k):
        """Frame k as an RGB image."""
        k = int(min(max(k, 0), self.n_frames - 1))
        if self.last is not None and self.last[0] == k:
            return self.last[1]
        i = self.next - 1
        if not (self.next <= k <= self.next + self.MAX_FORWARD):
            back = 0.5                      # seconds before frame k
            while True:
                start = self.times[k] - back
                if start <= self.times[0]:
                    self._reopen()
                    i = -1
                    break
                self.cap.set(cv2.CAP_PROP_POS_MSEC, 1000 * start)
                i = self._grab()
                if i <= k:
                    break
                back *= 2                   # landed after frame k: jump further back
        while i < k:
            i = self._grab()
        if i != k:
            raise RuntimeError(f"{self.name}: wanted frame {k}, got {i}")
        ok, frame = self.cap.retrieve()
        self.last = (k, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if ok else None)
        return self.last[1]

    def later(self, k, seconds):
        """Index of the first frame at least `seconds` after frame k (or before, if < 0)."""
        target = self.times[k] + seconds
        j = np.searchsorted(self.times, target - 1e-6) if seconds >= 0 else \
            np.searchsorted(self.times, target + 1e-6, side="right") - 1
        return int(min(max(j, 0), self.n_frames - 1))


def read_frame(video, index):
    return video.read(index)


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


def get_calibration(video):
    """Return s [cm/pixel]: reuse a saved value, click two points of known length, or
    None to calibrate later (the clicks are in pixels, so they can be measured first)."""
    saved = load_json(CALIBRATION_FILE)
    key = video.name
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
    if not ask_yes("Calibrate now? Answer n if the real length is not known yet; calibrate "
                   "later with --calibrate"):
        return None
    return calibrate(video)


def calibrate(video):
    """Click two long marks of the cylinder's scale, N intervals apart, on a chosen frame.
    Length L = N * d, with d the distance between consecutive long marks. The uncertainty of
    d is the same in every interval (systematic), so it adds up linearly: sigma_L = N sigma_d,
    i.e. sigma_L / L = sigma_d / d. (For a ruler or any other known length: N = 1, d = L.)
    Saved in calibration.json under the video's file name."""
    fig, ax = new_figure()
    index, points = 0, []
    image = ax.imshow(read_frame(video, index))
    while len(points) < 2:
        ax.set_title(f"CALIBRATION (frame {index}): click two LONG marks of the scale, "
                     f"N intervals apart (point {len(points) + 1} of 2)\n↑↓ other frame (1 s) | "
                     "zoom with the toolbar, then switch zoom OFF before clicking")
        event = wait_for_input(fig)
        if event[0] == "closed":
            sys.exit("Window closed - stopped.")
        if event[0] == "click":
            points.append((float(event[1]), float(event[2])))
            ax.plot(event[1], event[2], "c+", ms=16, mew=2)
        elif event[1] in ("up", "down") and not points:
            index = video.later(index, 1.0 if event[1] == "up" else -1.0)
            image.set_data(read_frame(video, index))
    plt.close(fig)
    p1, p2 = points
    cyl = cylinder_info(video.name)
    n_int = int(ask("Number of intervals N between the two clicked marks"))
    spacing = float(ask("Distance between consecutive long marks d, in cm",
                        cyl.get("mark_spacing_cm")).replace(",", "."))
    spacing_err = float(ask("Uncertainty of d (per interval), in cm",
                            cyl.get("mark_spacing_err_cm", RULER_ERROR_CM)).replace(",", "."))
    if cyl.get("note"):
        print(f"  Note for {video.name}: {cyl['note']}")
    length_cm, length_err = n_int * spacing, n_int * spacing_err
    d_pixels = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
    s = calibration_factor(p1, p2, length_cm)
    print(f"Calibration: L = {n_int} x {spacing} cm = {length_cm:.4g} ± {length_err:.3g} cm "
          f"over {d_pixels:.1f} pixels -> s = {s:.5f} cm/pixel "
          f"(sigma_s/s = {calibration_error(length_cm, d_pixels, length_err) / s:.1%})")
    saved = load_json(CALIBRATION_FILE)
    saved[video.name] = {"n_intervals": n_int, "mark_spacing_cm": spacing,
                         "mark_spacing_err_cm": spacing_err,
                         "length_cm": length_cm, "length_err_cm": length_err,
                         "d_pixels": d_pixels, "s_cm_per_px": s, "frame": index,
                         "points_px": [list(p1), list(p2)]}
    CALIBRATION_FILE.write_text(json.dumps(saved, indent=2))
    return s


def click_repeatability(video, n_clicks=10):
    """Click the same bubble edge n_clicks times on one frame. The standard deviation of the
    clicked x and y (ddof = 1) measures how repeatable a click is, to choose
    POSITION_ERROR_PX. Every run is added to click_repeatability.json (nothing is overwritten);
    POSITION_ERROR_PX itself is not changed."""
    fig, ax = new_figure()
    index, points = 0, []
    image = ax.imshow(read_frame(video, index))
    moves = {"up": 1.0, "down": -1.0, "right": STEP_SECONDS, "left": -STEP_SECONDS}
    while len(points) < n_clicks:
        ax.set_title(f"CLICK ERROR (frame {index}): click the SAME bubble edge {n_clicks} times "
                     f"(click {len(points) + 1} of {n_clicks})\n↑↓ 1 s, → ← 0.05 s before the "
                     "first click | zoom, then switch zoom OFF before clicking", fontsize=10)
        event = wait_for_input(fig)
        if event[0] == "closed":
            sys.exit("Window closed - stopped.")
        if event[0] == "click":
            points.append((float(event[1]), float(event[2])))
            ax.plot(event[1], event[2], "r+", ms=10, mew=1)
        elif event[1] in moves and not points:
            index = video.later(index, moves[event[1]])
            image.set_data(read_frame(video, index))
    plt.close(fig)
    p = np.array(points)
    std_x, std_y = p.std(axis=0, ddof=1)
    print(f"{n_clicks} clicks on frame {index} of {video.name}:")
    print(f"  standard deviation  x: {std_x:.2f} px   y: {std_y:.2f} px   "
          f"(currently POSITION_ERROR_PX = {POSITION_ERROR_PX} px; change it at the top of "
          "stokes_bubble.py if you decide to)")
    runs = load_json(CLICK_ERROR_FILE).get("runs", []) if CLICK_ERROR_FILE.exists() else []
    runs.append({"video": video.name, "frame": index, "n_clicks": n_clicks,
                 "points_px": points, "std_x_px": float(std_x), "std_y_px": float(std_y)})
    CLICK_ERROR_FILE.write_text(json.dumps({"_help": "Repeated clicks on the same bubble edge "
                                            "(stokes_bubble.py --click-error); std with ddof=1.",
                                            "runs": runs}, indent=2))
    return float(std_x), float(std_y)


def click_bubble(video):
    """Show one frame every STEP_SECONDS (of real time) and record the bubble centre.
    Click = mark centre, t = track automatically from the last click,
    right/left = one step, up/down = 1 s, , . = one frame, backspace = delete point,
    Enter = finish. Each point is saved as [frame, x, y, t] with t the frame's real time."""
    step = max(1, round(STEP_SECONDS * video.fps))   # frames per step for the tracking
    print(f"Showing one frame every {STEP_SECONDS} s (mean frame rate {video.fps:.2f} fps).")
    print("Go to the frame where the bubble is clearly visible and click its centre on every "
          "frame (the next frame is shown after each click). Or click it once and press t to "
          "track it automatically, then check the red points with the left arrow and click to "
          "correct any of them. Enter = finish.")
    points = {}   # frame index -> (x, y)
    index, last_click = 0, None
    fig, ax = new_figure()
    image = ax.imshow(read_frame(video, 0))
    trail, = ax.plot([], [], "r.", ms=4)
    current, = ax.plot([], [], "y+", ms=18, mew=2)
    while True:
        frame = read_frame(video, index)
        if frame is None:
            break
        image.set_data(frame)
        trail.set_data([p[0] for p in points.values()], [p[1] for p in points.values()])
        here = points.get(index)
        current.set_data([here[0]] if here else [], [here[1]] if here else [])
        ax.set_title(f"BUBBLE  frame {index}/{video.n_frames - 1}   "
                     f"t = {video.times[index]:.3f} s   ({len(points)} points)\n"
                     "click centre | t auto-track | → ← step | ↑↓ 1 s | . , 1 frame | "
                     "backspace delete | Enter finish", fontsize=10)
        event = wait_for_input(fig)
        if event[0] == "click":
            points[index] = (event[1], event[2])
            last_click = index
            index = video.later(index, STEP_SECONDS)
        elif event[0] == "closed" or event[1] in ("enter", "escape"):
            break
        elif event[1] == "t":
            if last_click is None:
                print("Click the bubble centre first, then press t.")
                continue
            print("Tracking...")
            found = track_bubble(video, last_click, *points[last_click], step,
                                 video.n_frames, video.fps)
            points.update(found)
            print(f"Tracked {len(found)} more points from frame {last_click}.")
            if found:
                index = max(found)                   # show where the tracking stopped
        elif event[1] in ("right", "left", "up", "down"):
            seconds = {"right": STEP_SECONDS, "left": -STEP_SECONDS, "up": 1.0, "down": -1.0}
            index = video.later(index, seconds[event[1]])
        elif event[1] in (".", ","):
            index = min(max(index + (1 if event[1] == "." else -1), 0), video.n_frames - 1)
        elif event[1] == "backspace":
            points.pop(index, None)
    plt.close(fig)
    return [[f, x, y, round(float(video.times[f]), 6)] for f, (x, y) in sorted(points.items())]


def measure_radius(video, clicks):
    """On N_RADIUS frames, click two opposite edges of the bubble (its diameter)."""
    chosen = sorted(set(np.linspace(0, len(clicks) - 1, N_RADIUS).round().astype(int)))
    fig, ax = new_figure()
    edges = []
    for i in chosen:
        f, x, y = clicks[i][:3]
        frame = read_frame(video, f)
        half = 0.06 * max(frame.shape[:2])
        ax.clear()
        ax.imshow(frame)
        ax.set_xlim(x - half, x + half)
        ax.set_ylim(y + half, y - half)
        p1, p2 = click_points(fig, ax, 2, f"RADIUS (frame {f}): click the TOP and the BOTTOM "
                                          "edge of the bubble (vertical diameter)")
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


def choose_fit_range(t, h, ylabel="Height (cm)"):
    """Click the start and end of the straight part of h(t). Enter = second half."""
    fig, ax = new_figure((8, 5))
    ax.plot(t, h, "o", ms=3)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(ylabel)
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


def click_times(clicks, fps):
    """Time of each point: the real frame time saved with the click ([frame, x, y, t]);
    older measurements without it ([frame, x, y]) use frame / fps."""
    a = np.array(clicks, dtype=float)
    return a[:, 3] if a.shape[1] > 3 else a[:, 0] / fps


def reselect_fit_range(m):
    """Choose a new fit range from the positions in saved measurements."""
    y_px = np.array(m["clicks"], dtype=float)[:, 2]
    t = click_times(m["clicks"], m["fps"])
    if not m.get("s_cm_per_px"):         # not calibrated yet: the fit range is a time range
        return choose_fit_range(t, heights_cm(y_px, 1.0), "Height (pixels, not calibrated yet)")
    return choose_fit_range(t, heights_cm(y_px, m["s_cm_per_px"]))


def video_calibration(m):
    """(s, sigma_s) for the video of these measurements, or None if it is not calibrated yet.
    One calibration per video: the one saved in calibration.json (with its clicked points)."""
    cal = load_json(CALIBRATION_FILE).get(m["video"], {})
    s = cal.get("s_cm_per_px", m.get("s_cm_per_px"))
    if s is None:
        return None
    if m.get("s_cm_per_px") and abs(s - m["s_cm_per_px"]) > 1e-3 * s:
        print(f"  Note: using the saved calibration of {m['video']} (s = {s:.5f} cm/px) instead "
              f"of the value stored with this bubble ({m['s_cm_per_px']:.5f} cm/px).")
    if "d_pixels" not in cal:
        return s, 0.0
    length_cm, length_err = cal["length_cm"], cal.get("length_err_cm", RULER_ERROR_CM)
    # The mark spacing d and its error are taken from fluids.json ("cylinders") when the
    # calibration saved N: L = N d, sigma_L = N sigma_d. So a corrected d or sigma_d in
    # fluids.json is used without re-clicking; the clicked points (d_pixels) are unchanged.
    cyl = cylinder_info(m["video"])
    n = cal.get("n_intervals")
    if n and "mark_spacing_cm" in cyl and "mark_spacing_err_cm" in cyl:
        new_length, new_err = n * cyl["mark_spacing_cm"], n * cyl["mark_spacing_err_cm"]
        if abs(new_length - length_cm) > 1e-9 or abs(new_err - length_err) > 1e-9:
            print(f"  Note: {m['video']}: using L = {new_length:g} ± {new_err:g} cm from "
                  f"fluids.json (calibration.json has {length_cm:g} ± {length_err:g} cm).")
        length_cm, length_err = new_length, new_err
        s = length_cm / cal["d_pixels"]
    return s, calibration_error(length_cm, cal["d_pixels"], length_err)


# ---------------- Analysis and output ----------------
def analyse(m, out_dir, show=True):
    m["fluid"] = clean(m["fluid"])
    # Points listed in "exclude_frames" (e.g. a click on a neighbouring bubble) are kept in
    # measurements.json but not used; the reason is written in "notes".
    excluded = set(m.get("exclude_frames", []))
    clicks = [c for c in m["clicks"] if int(c[0]) not in excluded]
    a = np.array(clicks, dtype=float)
    frames, x_px, y_px = a[:, 0], a[:, 1], a[:, 2]
    t = click_times(clicks, m["fps"])
    calibration = video_calibration(m)
    if calibration is None:
        print(f"  {out_dir.name}: {m['video']} is not calibrated yet - run "
              f"python lab1_stokes/stokes_bubble.py --calibrate <path to {m['video']}>")
        return None
    s, s_err = calibration
    h = heights_cm(y_px, s)
    h_err = np.hypot(s * POSITION_ERROR_PX, h * s_err / s)
    v, v_err = point_velocities(t, h, s, s_err)

    t1, t2 = m["fit_range_s"]
    in_fit = (t >= t1) & (t <= t2)
    if in_fit.sum() < 3:
        sys.exit("Fewer than 3 points in the fit range - choose a wider range.")
    vt, b, vt_se = fit_terminal_velocity(t[in_fit], h[in_fit])
    vt_err = np.hypot(vt_se, vt * s_err / s)          # fit error + calibration error

    # Diameter clicked on N_RADIUS frames. New measurements ("radius_axis": "vertical") use
    # only the vertical distance |y2 - y1|: the round cylinder acts as a lens that widens the
    # image horizontally but not vertically. Older measurements used the clicked distance.
    # A click with both ends on the same point (0 px) is a mistake, so it is skipped.
    excluded_r = set(m.get("exclude_radius_frames", []))
    vertical = m.get("radius_axis") == "vertical"
    diam_px = np.array([abs(y2 - y1) if vertical else np.hypot(x2 - x1, y2 - y1)
                        for f, x1, y1, x2, y2 in m["radius_clicks"] if int(f) not in excluded_r])
    if np.any(diam_px < 1):
        print(f"  Note: {np.sum(diam_px < 1)} radius click(s) of 0 px skipped - re-measure them.")
        diam_px = diam_px[diam_px >= 1]
    R_cm = s * diam_px / 2
    R_mean = R_cm.mean()
    R_std = R_cm.std(ddof=1) if len(R_cm) > 1 else 0.0   # standard deviation of the clicks
    R_err = np.hypot(R_std, R_mean * s_err / s)          # total, including the calibration

    data_source = m.get("data_source", "silvia")
    measured = fluid_density(m["fluid"], data_source)
    rho, rho_std = measured if measured else (m["rho_liquid"], m["rho_liquid_std"])
    mu = stokes_viscosity(R_mean / 100, vt / 100, rho)
    budget = error_budget(R_mean, R_std, vt, vt_se, rho, rho_std, s_err / s)
    mu_unc = viscosity_uncertainty(mu, R_mean, R_std, vt, vt_se, rho, rho_std, s_err / s)
    reynolds = rho * (vt / 100) * (2 * R_mean / 100) / mu
    mu_sn, re_sn = schiller_naumann_viscosity(mu, R_mean / 100, vt / 100, rho)
    # Re with the literature viscosity (the Stokes mu is biased when Re is not small)
    mu_lit = MU_LITERATURE.get(m["fluid"])
    re_lit = rho * (vt / 100) * (2 * R_mean / 100) / mu_lit if mu_lit else None
    rho_wn = water_normalised_density(rho, data_source) if measured else None
    # Stokes' law needs Re < 1. Re is computed with the Stokes mu and with the literature mu
    # (if the Stokes mu is too high, Re with it is too low); both must be below 1.
    re_max = max(reynolds, re_lit or 0)
    stokes_regime = re_max < 1
    # Wall effect, reported apart (does not replace the Stokes result):
    # lambda = bubble diameter / cylinder inner diameter, mu_wall = mu_Stokes / K(lambda).
    D_cyl = cylinder_info(m["video"]).get("inner_diameter_cm")
    ratio = 2 * R_mean / D_cyl if D_cyl else None
    K = wall_factor(ratio) if ratio is not None and ratio < 1 else None
    # Random errors (differ from bubble to bubble) and systematic ones (same for all bubbles
    # of a video/fluid: calibration and density)
    rel_random = float(np.hypot(budget["radius"], budget["velocity"]))
    rel_systematic = float(np.hypot(budget["calibration"], budget["density"]))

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
    ax.set_title(f"Bubble position and velocity vs time — {data_source.capitalize()} "
                 f"{m['fluid']}, {name.rsplit('_', 1)[-1]} ({m['video']})"
                 + ("" if stokes_regime else "\nOUTSIDE THE STOKES REGIME (Re > 1): "
                    "the Stokes mu is not a valid viscosity"), fontsize=8)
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

    results = {"fluid": m["fluid"], "data_source": data_source,
               "rho_liquid_kg_m3": rho, "rho_liquid_std_kg_m3": rho_std,
               "s_cm_per_px": s, "s_err_cm_per_px": s_err, "fps": m["fps"],
               "n_points": int(len(t)), "fit_range_s": [t1, t2], "n_fit_points": int(in_fit.sum()),
               "radius_cm_each": R_cm.tolist(), "radius_cm": R_mean,
               "radius_std_cm": R_std, "radius_err_cm": R_err,
               "terminal_velocity_cm_s": vt, "terminal_velocity_se_cm_s": vt_se,
               "terminal_velocity_err_cm_s": vt_err,
               "viscosity_Pa_s": mu, "viscosity_unc_Pa_s": mu_unc,
               "mu_rel_error_budget": budget, "reynolds": reynolds, "reynolds_literature_mu": re_lit,
               "viscosity_schiller_naumann_Pa_s": mu_sn, "reynolds_schiller_naumann": re_sn,
               "rho_water_normalised_kg_m3": rho_wn,
               "mu_rel_random": rel_random, "mu_rel_systematic": rel_systematic,
               "radius_axis": "vertical" if vertical else "clicked distance",
               "stokes_regime": bool(stokes_regime),
               "cylinder_inner_diameter_cm": D_cyl, "diameter_ratio_bubble_cylinder": ratio,
               "wall_factor_haberman_sayre": K,
               "viscosity_wall_corrected_Pa_s": mu / K if K else None,
               "_errors": "radius_std / terminal_velocity_se exclude the calibration and are the "
                          "values used in the propagation; radius_err / terminal_velocity_err "
                          "include it (for the plots). mu_rel_random = radius and velocity; "
                          "mu_rel_systematic = calibration and density (shared by all bubbles "
                          "of the fluid).",
               "_wall": "viscosity_wall_corrected is mu_Stokes / K (Haberman-Sayre, rigid "
                        "sphere on the cylinder axis, low Re, lambda <= 0.6). Reported apart; "
                        "the Stokes value is the result."}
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
    print("  sigma_mu/mu from: " + ", ".join(f"{k} {100 * v:.1f} %" for k, v in budget.items()))
    print(f"  random (radius, velocity) {100 * rel_random:.1f} %, systematic (calibration, "
          f"density) {100 * rel_systematic:.1f} %")
    print(f"Reynolds number  Re  = {reynolds:.3g} with the Stokes mu"
          + (f", {re_lit:.3g} with the literature mu" if re_lit else "")
          + "  (Stokes law needs Re < 1)")
    if not stokes_regime:
        print("  OUTSIDE THE STOKES REGIME (Re > 1): this mu is not a valid viscosity.")
    print(f"Finite-Re (Schiller-Naumann) mu = {mu_sn:.4g} Pa s  (Re = {re_sn:.3g})")
    if ratio is None:
        print(f"Wall effect: cylinder inner diameter of {m['video']} not set in fluids.json "
              "(cylinders) - ratio and correction not computed.")
    else:
        print(f"Bubble / cylinder diameter d/D = {ratio:.3f}"
              + (f"; wall factor K = {K:.3f}, mu / K = {mu / K:.4g} Pa s (reported apart)"
                 if K else "; d/D >= 1, no wall factor")
              + ("  [d/D > 0.6: outside the range of the formula]" if ratio > 0.6 else ""))
    print(f"Saved in {out_dir}")
    if show:
        plt.show()
    plt.close("all")
    return name, results


def write_summary(all_results, fresh=False):
    """results/summary.csv (one row per bubble), results/summary_by_fluid.csv (mean ± std
    across bubbles of each fluid) and a comparison plot. fresh=True drops old rows."""
    path = RESULTS_DIR / "summary.csv"
    rows = {}
    if path.exists() and not fresh:
        with open(path, newline="") as fh:
            rows = {row["bubble"]: row for row in csv.DictReader(fh)}
    for name, r in all_results:
        b = r.get("mu_rel_error_budget", {})
        rows[name] = {"bubble": name, "fluid": r["fluid"],
                      "data_source": r.get("data_source", "silvia"),
                      "rho_kg_m3": f"{r['rho_liquid_kg_m3']:.5g}",
                      "rho_err_kg_m3": f"{r['rho_liquid_std_kg_m3']:.3g}",
                      "s_cm_per_px": f"{r['s_cm_per_px']:.5g}",
                      "s_err_cm_per_px": f"{r['s_err_cm_per_px']:.3g}",
                      "R_cm": f"{r['radius_cm']:.5g}",
                      "R_std_cm": f"{r.get('radius_std_cm', float('nan')):.3g}",
                      "R_err_cm": f"{r['radius_err_cm']:.3g}",
                      "vt_cm_s": f"{r['terminal_velocity_cm_s']:.5g}",
                      "vt_se_cm_s": f"{r.get('terminal_velocity_se_cm_s', float('nan')):.3g}",
                      "vt_err_cm_s": f"{r['terminal_velocity_err_cm_s']:.3g}",
                      "mu_Pa_s": f"{r['viscosity_Pa_s']:.5g}",
                      "mu_unc_Pa_s": f"{r['viscosity_unc_Pa_s']:.3g}",
                      **{f"rel_err_{k}": f"{v:.3f}" for k, v in b.items()},
                      "Re": f"{r['reynolds']:.3g}",
                      "Re_lit": (f"{r['reynolds_literature_mu']:.3g}"
                                 if r.get("reynolds_literature_mu") else ""),
                      "mu_SN_Pa_s": f"{r.get('viscosity_schiller_naumann_Pa_s', float('nan')):.4g}",
                      "Re_SN": f"{r.get('reynolds_schiller_naumann', float('nan')):.3g}",
                      "rho_water_norm_kg_m3": (f"{r['rho_water_normalised_kg_m3']:.5g}"
                                               if r.get("rho_water_normalised_kg_m3") else ""),
                      "rel_err_random": fmt(r.get("mu_rel_random"), ".3f"),
                      "rel_err_systematic": fmt(r.get("mu_rel_systematic"), ".3f"),
                      "stokes_regime": ("" if r.get("stokes_regime") is None
                                        else "yes" if r["stokes_regime"] else "no (Re > 1)"),
                      "d_over_D": fmt(r.get("diameter_ratio_bubble_cylinder"), ".3f"),
                      "wall_factor_K": fmt(r.get("wall_factor_haberman_sayre"), ".3f"),
                      "mu_wall_corrected_Pa_s": fmt(r.get("viscosity_wall_corrected_Pa_s"), ".4g"),
                      "radius_axis": r.get("radius_axis", ""),
                      "n_points": r["n_points"]}
    fields = list(rows[all_results[0][0]])
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, restval="", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows.values())

    # Each fluid: mean ± standard deviation across its bubbles, and the viscosity with its
    # random and systematic parts combined after averaging (fluid_viscosity)
    keys = ("R_cm", "vt_cm_s", "mu_SN_Pa_s", "Re", "Re_lit", "d_over_D", "mu_wall_corrected_Pa_s")
    with open(RESULTS_DIR / "summary_by_fluid.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["fluid", "n_bubbles", "mu_Pa_s_mean", "mu_random_std_Pa_s",
                    "mu_random_sem_Pa_s", "mu_systematic_rel", "mu_systematic_Pa_s",
                    "mu_total_Pa_s", "stokes_regime_all_bubbles", "valid_viscosity"]
                   + [f"{k}_{x}" for k in keys for x in ("mean", "std")])
        for fluid in sorted({row["fluid"] for row in rows.values()}):
            group = [row for row in rows.values() if row["fluid"] == fluid]
            mu = [float(row["mu_Pa_s"]) for row in group]
            mu_rand = [float(row["mu_Pa_s"]) * float(row.get("rel_err_random") or "nan")
                       for row in group]
            sys_rel = float(np.mean([float(row.get("rel_err_systematic") or "nan")
                                     for row in group]))
            mean, std, sem, sys_abs, total = fluid_viscosity(mu, mu_rand, sys_rel)
            regime = all(row.get("stokes_regime") == "yes" for row in group)
            stats = []
            for k in keys:
                vals = np.array([float(row.get(k) or "nan") for row in group])
                stats += [f"{vals.mean():.4g}" if np.isfinite(vals).any() else "",
                          f"{vals.std(ddof=1):.2g}" if len(vals) > 1 and np.isfinite(vals).all()
                          else ""]
            w.writerow([fluid, len(group), f"{mean:.4g}", f"{std:.2g}", f"{sem:.2g}",
                        f"{sys_rel:.3f}", f"{sys_abs:.2g}", f"{total:.2g}",
                        "yes" if regime else "no",
                        "yes" if regime else "no: outside the Stokes regime (Re > 1)"] + stats)
            print(f"  {fluid}: mu = {mean:.4g} ± {total:.2g} Pa s (random std {std:.2g}, "
                  f"systematic {sys_abs:.2g}; {len(group)} bubbles)"
                  + ("" if regime else "  -> OUTSIDE THE STOKES REGIME: not a valid viscosity"))

    print("\nAll bubbles (results/summary.csv), mean ± std per data source and fluid:")
    groups = sorted({(row.get("data_source", "silvia"), row["fluid"])
                     for row in rows.values()})
    fig, ax = plt.subplots(figsize=(3.8, 2.6))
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
        x = i + np.linspace(-0.15, 0.15, len(group)) if len(group) > 1 else np.array([i])
        outside = np.array([row.get("stokes_regime", "").startswith("no") for row in group])
        line = ax.errorbar(x[~outside], mu[~outside], yerr=mu_err[~outside], fmt="o", capsize=3)
        color = line[0].get_color() if (~outside).any() else None
        if outside.any():                          # hollow markers: not a valid viscosity
            label = "outside Stokes regime (Re > 1)"
            ax.errorbar(x[outside], mu[outside], yerr=mu_err[outside], fmt="o", mfc="none",
                        capsize=3, color=color,
                        label=None if label in ax.get_legend_handles_labels()[1] else label)
        ax.hlines(mu.mean(), i - 0.25, i + 0.25, colors="k")
        if fluid in MU_LITERATURE:
            ax.hlines(MU_LITERATURE[fluid], i - 0.35, i + 0.35, colors="r", linestyles="--",
                      label="literature, 20 °C" if i == 0 else None)
    one_source = len({source for source, _ in groups}) == 1
    ax.set_xticks(range(len(groups)), [fluid if one_source else f"{source.capitalize()} {fluid}"
                                       for source, fluid in groups],
                  rotation=0 if one_source else 30, ha="center" if one_source else "right")
    ax.set_yscale("log")
    ax.set_ylabel("Viscosity μ (Pa s)")
    ax.set_title("Viscosity of each bubble", fontsize=9)
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "viscosity_by_fluid.png", dpi=200)
    plt.close(fig)


def representative_bubbles():
    """One bubble per fluid: the one whose viscosity is the median of that fluid."""
    by_fluid = {}
    for p in sorted(RESULTS_DIR.glob("*/results.json")):
        if json.loads((p.parent / "measurements.json").read_text()).get("exclude_bubble"):
            continue
        r = json.loads(p.read_text())
        by_fluid.setdefault(r["fluid"], []).append((r["viscosity_Pa_s"], p.parent))
    order = [f for f in ("water", "oil", "glycerol") if f in by_fluid] + \
            [f for f in by_fluid if f not in ("water", "oil", "glycerol")]
    return [sorted(by_fluid[f])[(len(by_fluid[f]) - 1) // 2][1] for f in order]


def plot_all_bubbles(path=None, folders=None):
    """One compact figure for the report: height (top) and velocity (bottom) vs time, side by
    side, for one representative bubble per fluid (or the given folders).
    Saved as results/position_velocity_all.png."""
    folders = folders or representative_bubbles()
    if not folders:
        return
    fig, axes = plt.subplots(2, len(folders), figsize=(2.6 * len(folders), 3.2),
                             sharex="col", squeeze=False)
    for k, folder in enumerate(folders):
        with open(folder / "positions.csv", newline="") as fh:
            rows = list(csv.DictReader(fh))
        d = {key: np.array([float(r[key]) for r in rows]) for key in rows[0]}
        r = json.loads((folder / "results.json").read_text())
        fit = d["in_fit"] == 1
        vt, vt_err = r["terminal_velocity_cm_s"], r["terminal_velocity_err_cm_s"]
        b = np.mean(d["height_cm"][fit] - vt * d["time_s"][fit])
        ax, ax_v = axes[0, k], axes[1, k]
        ax.errorbar(d["time_s"], d["height_cm"], yerr=d["height_err_cm"], fmt="o", ms=2.5,
                    capsize=1.5, elinewidth=0.7)
        ax.plot(d["time_s"][fit], vt * d["time_s"][fit] + b, "r-", lw=1.5)
        ax.set_title(f"({'abcdefgh'[k]}) {r['fluid'].capitalize()}, "
                     f"{folder.name.rsplit('_', 1)[-1].replace('bubble', 'bubble ')}", fontsize=8)
        ax_v.errorbar(d["time_s"], d["velocity_cm_s"], yerr=d["velocity_err_cm_s"], fmt="o-",
                      ms=2.5, lw=1, capsize=1.5, elinewidth=0.7)
        ax_v.axhline(vt, color="r", ls="--", lw=1.2)
        ax_v.axhspan(vt - vt_err, vt + vt_err, color="r", alpha=0.15)
        ax_v.text(0.03, 0.05, f"$v_t$ = {vt:.1f} ± {vt_err:.1f} cm/s", transform=ax_v.transAxes,
                  fontsize=7, color="r")
        ax_v.set_ylim(0, max(d["velocity_cm_s"] + d["velocity_err_cm_s"]) * 1.15)
        ax_v.set_xlabel("Time (s)", fontsize=8)
        for a in (ax, ax_v):
            a.grid(True, alpha=0.4)
            a.tick_params(labelsize=7)
            a.axvspan(*r["fit_range_s"], color="r", alpha=0.07)
    axes[0, 0].set_ylabel("Height h (cm)", fontsize=8)
    axes[1, 0].set_ylabel("Velocity v (cm/s)", fontsize=8)
    fig.tight_layout(h_pad=0.4, w_pad=0.6)
    fig.savefig(path or RESULTS_DIR / "position_velocity_all.png", dpi=300)
    plt.close(fig)


def reanalyse_all():
    """Redo every saved bubble without clicking (e.g. after changing errors in fluids.json).
    Bubbles whose video is not calibrated yet are skipped. A whole bubble is left out only if
    its measurements.json has "exclude_bubble": "<reason>"; it is listed with its reason in
    results/excluded_bubbles.csv (its clicks are kept)."""
    done, excluded = [], []
    for p in sorted(RESULTS_DIR.glob("*/measurements.json")):
        m = json.loads(p.read_text())
        if m.get("exclude_bubble"):
            print(f"  {p.parent.name}: EXCLUDED - {m['exclude_bubble']}")
            excluded.append((p.parent.name, m.get("fluid", ""), m["exclude_bubble"]))
            continue
        result = analyse(m, p.parent, show=False)
        if result is not None:
            done.append(result)
    with open(RESULTS_DIR / "excluded_bubbles.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([("bubble", "fluid", "reason")] + excluded)
    if not done:
        sys.exit("No calibrated bubbles in results/.")
    write_summary(done, fresh=True)
    plot_all_bubbles()


def open_video(video_path):
    video = Video(video_path)
    dt = np.diff(video.times)
    print(f"Video {video.name}: {video.n_frames} frames, {video.times[-1] - video.times[0]:.2f} s, "
          f"mean {video.fps:.2f} fps (time between frames {1000 * dt.min():.1f}-"
          f"{1000 * dt.max():.1f} ms; the real time of each frame is used)")
    return video


def main():
    if "--all" in sys.argv:
        return reanalyse_all()
    if "--calibrate" in sys.argv or "--click-error" in sys.argv:
        args = [a for a in sys.argv[1:] if not a.startswith("--")]
        path = Path((args[0] if args else ask("Video file")).strip().strip("'\""))
        if not path.expanduser().exists():
            sys.exit(f"Video not found: {path}")
        video = open_video(path.expanduser())
        if "--click-error" in sys.argv:
            return click_repeatability(video)
        calibrate(video)
        print("Now run python lab1_stokes/stokes_bubble.py --all to analyse its bubbles.")
        return
    fluid = choose_option("Fluid to evaluate", ["water", "oil", "glycerol"])
    data_source = choose_option("Data source", ["silvia", "carmen"])
    video_path = get_video_path(data_source, fluid)
    m = {}
    choose_fluid(m, fluid, data_source)
    video = open_video(video_path)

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
        m.update({"video": video_path.name, "fps": video.fps, "step_seconds": STEP_SECONDS,
                  "time_base": "real time of each frame (frame_times/<video>.json); "
                               "clicks are [frame, x_px, y_px, t_s]"})
        m["s_cm_per_px"] = get_calibration(video)
        m["clicks"] = click_bubble(video)
        if len(m["clicks"]) < 3:
            sys.exit("Need at least 3 bubble positions.")
        m["radius_clicks"] = measure_radius(video, m["clicks"])
        m["radius_axis"] = "vertical"     # R = |y_bottom - y_top| / 2 (see analyse)
        m["fit_range_s"] = reselect_fit_range(m)
        saved.write_text(json.dumps(m, indent=2))
    video.cap.release()
    result = analyse(m, out_dir)
    if result is None:
        print(f"Clicks saved in {saved}. After calibrating, run "
              "python lab1_stokes/stokes_bubble.py --all")
        return
    write_summary([result])


if __name__ == "__main__":
    main()
