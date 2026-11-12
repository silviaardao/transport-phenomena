
"""
Lab 2 - Diffusion: relative ink concentration from a video of dye spreading in water.

Run:   python lab2_diffusion/diffusion.py [path/to/video.mp4]   analyse one video (cold, hot, reference)
       python lab2_diffusion/diffusion.py --compare            compare every analysed video (hot vs cold)
Set VIDEO_PATH below to use the same video each time. If no path is given, you are asked for it.

A. Concentration vs time: a fixed measurement region and a clear-water reference region.
   C(t) = 1 - I_m(t) / I_r(t), with I the mean grayscale intensity of each region.
   Uneven lighting is corrected first: every pixel is divided by the same pixel in a
   "blank" frame of clear water taken before the drop.
B. Concentration vs position: at >= 3 chosen times, the intensity along a narrow strip that
   crosses the ink (averaged across its width): C(x) = 1 - I(x) / I_r. Positions in cm with
   the calibration s = L_cm / d_pixels.
C is an intensity-based relative measure, not an absolute concentration.
Results are saved in lab2_diffusion/results/<video>/.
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
VIDEO_PATH = ""            # e.g. "../videos/diffusion_cold.mp4"
STEP_SECONDS = 1.0         # time between points of the concentration-vs-time curve
STRIP_HALF_WIDTH_PX = 5    # the strip is 2*5+1 = 11 pixels wide
MIN_PROFILES = 3           # number of times for the concentration-vs-position plot (at least)
FPS_OVERRIDE = None        # e.g. 30 if the video reports a wrong frame rate

HERE = Path(__file__).resolve().parent
CALIBRATION_FILE = HERE / "calibration.json"
RESULTS_DIR = HERE / "results"

# Free the arrow keys and "q" from Matplotlib's shortcuts; we use them for navigation.
plt.rcParams["keymap.back"] = []
plt.rcParams["keymap.forward"] = []
plt.rcParams["keymap.quit"] = []


# ---------------- Calculations ----------------
def relative_concentration(I_m, I_r):
    """C = 1 - I_m / I_r. Dye darkens the water, so more dye -> lower I -> higher C."""
    return 1 - np.asarray(I_m, dtype=float) / np.asarray(I_r, dtype=float)


def calibration_factor(p1, p2, length_cm):
    """s = L_cm / d_pixels  [cm/pixel]."""
    return length_cm / float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))


def to_gray(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)


def box_mean(gray, box):
    """Mean intensity inside box = [x0, y0, x1, y1] (pixels)."""
    x0, y0, x1, y1 = box
    return float(gray[y0:y1, x0:x1].mean())


def strip_profile(gray, p1, p2, half_width=STRIP_HALF_WIDTH_PX):
    """Intensity along the line p1 -> p2 (one sample per pixel), averaged across
    2*half_width+1 pixels perpendicular to it. Returns (distance from p1 in px, intensity)."""
    p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
    length = float(np.hypot(*(p2 - p1)))
    u = (p2 - p1) / length                       # unit vector along the strip
    n = np.array([-u[1], u[0]])                  # unit vector across the strip
    along = np.arange(int(length) + 1, dtype=float)
    across = np.arange(-half_width, half_width + 1, dtype=float)
    xs = p1[0] + along[:, None] * u[0] + across[None, :] * n[0]
    ys = p1[1] + along[:, None] * u[1] + across[None, :] * n[1]
    values = cv2.remap(gray, xs.astype(np.float32), ys.astype(np.float32), cv2.INTER_LINEAR)
    return along, values.mean(axis=1)


def blank_image(video_path, blank_frame):
    """Grayscale frame of clear water before the drop (None = no lighting correction)."""
    if blank_frame is None:
        return None
    cap = cv2.VideoCapture(str(video_path))
    g = to_gray(read_frame(cap, blank_frame, rgb=False))
    cap.release()
    return np.maximum(g, 1)                         # avoid dividing by 0


def corrected(gray, blank):
    """Uneven lighting correction: each pixel divided by the same pixel in the blank frame,
    so a pixel with no ink is 1 everywhere in the dish, wherever the light is weaker."""
    return gray if blank is None else gray / blank


def concentration_vs_time(video_path, meas_box, ref_box, t0_frame, step_frames, fps,
                          blank_frame=None):
    """Read the video from t0 on, every step_frames frames.
    Returns rows (time_s, frame, I_m, I_r, C)."""
    blank = blank_image(video_path, blank_frame)
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, t0_frame)
    rows, f = [], t0_frame
    while cap.grab():                             # grab() skips frames quickly without decoding
        if (f - t0_frame) % step_frames == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            g = corrected(to_gray(frame), blank)
            I_m, I_r = box_mean(g, meas_box), box_mean(g, ref_box)
            rows.append(((f - t0_frame) / fps, f, I_m, I_r, float(relative_concentration(I_m, I_r))))
        f += 1
    cap.release()
    return rows


def concentration_vs_position(video_path, frames, p1, p2, ref_box, s, t0_frame, fps,
                              blank_frame=None):
    """One profile per frame. x is measured from the middle of the strip, in cm.
    Returns rows (time_s, x_cm, I_strip, I_r, C)."""
    blank = blank_image(video_path, blank_frame)
    cap = cv2.VideoCapture(str(video_path))
    rows = []
    for f in frames:
        frame = read_frame(cap, f, rgb=False)
        g = corrected(to_gray(frame), blank)
        along, I = strip_profile(g, p1, p2)
        I_r = box_mean(g, ref_box)
        x_cm = (along - along[-1] / 2) * s
        C = relative_concentration(I, I_r)
        t = (f - t0_frame) / fps
        rows += [(t, float(x), float(i), I_r, float(c)) for x, i, c in zip(x_cm, I, C)]
    cap.release()
    return rows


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


def load_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def read_frame(cap, index, rgb=True):
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    if not ok:
        return None
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if rgb else frame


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


def click_points(fig, ax, n, title, color="c"):
    """Collect n clicked points; each is marked as you click."""
    points = []
    while len(points) < n:
        ax.set_title(f"{title}  (point {len(points) + 1} of {n})\n"
                     "Tip: zoom with the toolbar, then switch zoom OFF before clicking", fontsize=10)
        event = wait_for_input(fig)
        if event[0] == "closed":
            sys.exit("Window closed - stopped.")
        if event[0] == "click":
            points.append((float(event[1]), float(event[2])))
            ax.plot(event[1], event[2], "+", color=color, ms=16, mew=2)
    return points


def box_from_corners(p1, p2):
    x0, x1 = sorted((round(p1[0]), round(p2[0])))
    y0, y1 = sorted((round(p1[1]), round(p2[1])))
    return [x0, y0, max(x1, x0 + 1), max(y1, y0 + 1)]


def draw_selections(ax, m):
    """Measurement region (yellow), reference region (cyan) and strip (magenta)."""
    for key, color, label in (("measure_box", "y", "measurement"), ("reference_box", "c", "reference")):
        if key in m:
            x0, y0, x1, y1 = m[key]
            ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=color, lw=2))
            ax.text(x0, y0 - 5, label, color=color, fontsize=9)
    if "strip_px" in m:
        (xa, ya), (xb, yb) = m["strip_px"]
        ax.plot([xa, xb], [ya, yb], "m-", lw=2)
        ax.text(xb, yb, "strip", color="m", fontsize=9)


# ---------------- Interactive steps ----------------
def get_video_path():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    text = args[0] if args else VIDEO_PATH or ask("Video file (you can drag it into this terminal)")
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
                   "Only if the camera and dish did not move", default=False):
            saved[key] = dict(saved[last], copied_from=last)
            CALIBRATION_FILE.write_text(json.dumps(saved, indent=2))
            return s

    fig, ax = new_figure()
    ax.imshow(frame)
    p1, p2 = click_points(fig, ax, 2, "CALIBRATION: click both ends of a known length "
                                      "(e.g. the Petri-dish diameter or a ruler)")
    plt.close(fig)
    length_cm = float(ask("Real length between those two points, in cm").replace(",", "."))
    d_pixels = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
    s = calibration_factor(p1, p2, length_cm)
    print(f"Calibration: {length_cm} cm / {d_pixels:.1f} pixels = {s:.5f} cm/pixel")
    saved[key] = {"length_cm": length_cm, "d_pixels": d_pixels, "s_cm_per_px": s,
                  "points_px": [list(p1), list(p2)]}
    CALIBRATION_FILE.write_text(json.dumps(saved, indent=2))
    return s


def pick_frames(cap, n_frames, fps, title, n_min, start=0):
    """Browse the video and pick frames with Enter.
    → ← = 1 s, ↑ ↓ = 10 s, . , = one frame, Enter = pick this frame, q = finish."""
    fig, ax = new_figure()
    image = ax.imshow(read_frame(cap, start))
    picked, index = [], start
    while True:
        frame = read_frame(cap, index)
        if frame is not None:
            image.set_data(frame)
        ax.set_title(f"{title}\nframe {index}/{n_frames - 1}   t = {index / fps:.2f} s from video "
                     f"start   picked: {len(picked)}\n→ ← 1 s | ↑ ↓ 10 s | . , 1 frame | "
                     f"Enter pick{' | q finish' if n_min > 1 else ''}", fontsize=10)
        event = wait_for_input(fig)
        if event[0] == "closed":
            sys.exit("Window closed - stopped.")
        if event[0] == "click":
            continue
        key = event[1]
        moves = {"right": fps, "left": -fps, "up": 10 * fps, "down": -10 * fps, ".": 1, ",": -1}
        if key in moves:
            index = int(min(max(index + round(moves[key]), 0), n_frames - 1))
        elif key == "enter" and index not in picked:
            picked.append(index)
            print(f"  picked frame {index} (t = {index / fps:.2f} s from video start)")
            if n_min == 1:
                break
        elif key in ("q", "escape"):
            if len(picked) >= n_min:
                break
            print(f"  pick at least {n_min} frames ({len(picked)} so far).")
    plt.close(fig)
    return sorted(picked)


def select_regions(fig, ax, frame, m):
    """Click the measurement region, the clear-water reference region and the strip.
    `frame` is the t = 0 frame: the drop is still small, so clear water is easy to see."""
    for key in ("measure_box", "reference_box", "strip_px"):
        m.pop(key, None)
    ax.clear()
    ax.imshow(frame)
    m["measure_box"] = box_from_corners(*click_points(
        fig, ax, 2, "MEASUREMENT REGION: click two opposite corners of a small box\n"
                    "next to the drop, where the ink will arrive later", "y"))
    draw_selections(ax, m)
    m["reference_box"] = box_from_corners(*click_points(
        fig, ax, 2, "REFERENCE REGION: click two opposite corners of a box of clear water\n"
                    "FAR from the drop (the ink must never reach it), inside the dish", "c"))
    draw_selections(ax, m)
    m["strip_px"] = [list(p) for p in click_points(
        fig, ax, 2, "STRIP: click both ends of a line through the drop centre\n"
                    "long enough to cover the ink at the latest time (x = 0 is the middle)", "m")]
    draw_selections(ax, m)


def region_problems(m, video_path, min_side=6, max_ink=0.03):
    """Reasons why the selections would give wrong (e.g. negative) concentrations."""
    problems = []
    for key, name in (("measure_box", "measurement"), ("reference_box", "reference")):
        x0, y0, x1, y1 = m[key]
        if min(x1 - x0, y1 - y0) < min_side:
            problems.append(f"the {name} box is too thin ({x1 - x0} x {y1 - y0} px); "
                            f"make it at least {min_side} px each side")
    a, b = m["measure_box"], m["reference_box"]
    if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
        problems.append("the reference box overlaps the measurement box")
    # The reference must still be clear water at the latest time: C = 1 - I/I_blank there
    blank = blank_image(video_path, m.get("blank_frame"))
    if blank is not None:
        cap = cv2.VideoCapture(str(video_path))
        last = corrected(to_gray(read_frame(cap, max(m["profile_frames"]), rgb=False)), blank)
        cap.release()
        ink = 1 - box_mean(last, m["reference_box"])
        if ink > max_ink:
            problems.append(f"at the latest time the reference box already has ink "
                            f"(C = {ink:.2f}); place it farther from the drop")
    return problems


# ---------------- Analysis and output ----------------
def write_csv(path, header, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows([[f"{v:.6g}" if isinstance(v, float) else v for v in row] for row in rows])


def read_csv(path):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def analyse(m, video_path, out_dir, show=True):
    fps, t0 = m["fps"], m["t0_frame"]
    step = max(1, round(m["step_seconds"] * fps))
    label = f"{m['label']} ({Path(m['video']).stem})"

    print("A. Reading the video for concentration vs time...")
    rows_t = concentration_vs_time(video_path, m["measure_box"], m["reference_box"], t0, step, fps,
                                   m.get("blank_frame"))
    write_csv(out_dir / "concentration_vs_time.csv",
              ["time_s", "frame", "I_measure", "I_reference", "C_relative"], rows_t)
    t, _, _, _, C = np.array(rows_t).T
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(t, C, "o-", ms=3)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("Time since injection (s)")
    ax.set_ylabel(r"Relative concentration $C = 1 - I_m/I_r$ (–)")
    ax.set_title(f"Relative concentration vs time — {label}", fontsize=10)
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(out_dir / "concentration_vs_time.png", dpi=200)

    print("B. Concentration vs position...")
    rows_x = concentration_vs_position(video_path, m["profile_frames"], *m["strip_px"],
                                       m["reference_box"], m["s_cm_per_px"], t0, fps,
                                       m.get("blank_frame"))
    write_csv(out_dir / "concentration_vs_position.csv",
              ["time_s", "x_cm", "I_strip", "I_reference", "C_relative"], rows_x)
    plot_profiles(plt.subplots(figsize=(7, 4.5))[1], read_csv(out_dir / "concentration_vs_position.csv"))
    plt.gca().set_title(f"Relative concentration vs position — {label}", fontsize=10)
    plt.gcf().tight_layout()
    plt.gcf().savefig(out_dir / "concentration_vs_position.png", dpi=200)

    # Picture of the selections, to check them and to show in the report
    cap = cv2.VideoCapture(str(video_path))
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(read_frame(cap, max(m["profile_frames"])))
    cap.release()
    draw_selections(ax, m)
    ax.set_title(f"Selections — {label}", fontsize=10)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "selections.png", dpi=150)

    print(f"\n===== {label} =====")
    print(f"Calibration  s = {m['s_cm_per_px']:.5f} cm/pixel")
    print(f"C vs time:   {len(t)} points over {t[-1]:.1f} s, C from {C[0]:.3f} to {C[-1]:.3f} "
          f"(max {C.max():.3f} at t = {t[C.argmax()]:.1f} s)")
    print(f"C vs x:      {len(m['profile_frames'])} profiles at t = "
          + ", ".join(f"{(f - t0) / fps:.1f}" for f in m["profile_frames"]) + " s")
    print(f"Saved in {out_dir}")
    if show:
        plt.show()
    plt.close("all")


def plot_profiles(ax, d, normalize=False):
    for t in np.unique(d["time_s"]):
        sel = d["time_s"] == t
        C = d["C_relative"][sel]
        ax.plot(d["x_cm"][sel], C / C.max() if normalize else C, lw=1.5, label=f"t = {t:.0f} s")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("Position along the strip, x (cm)")
    ax.set_ylabel(r"Normalised concentration $C/C_{max}$ (–)" if normalize
                  else r"Relative concentration $C = 1 - I/I_r$ (–)")
    ax.grid(True)
    ax.legend(fontsize=8)


def compare():
    """Hot vs cold: all C(t) curves on one plot, and the profiles of each video side by side.
    Also a normalised version (each curve divided by its own maximum) to compare the shapes."""
    runs = []
    for p in sorted(RESULTS_DIR.glob("*/measurements.json")):
        if (p.parent / "concentration_vs_time.csv").exists():
            m = json.loads(p.read_text())
            runs.append((f"{m['label']} ({Path(m['video']).stem})", p.parent))
    if not runs:
        sys.exit("No analysed videos in lab2_diffusion/results/.")

    for normalize, suffix in ((False, ""), (True, "_normalized")):
        what = "Normalised concentration" if normalize else "Relative concentration"
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for label, folder in runs:
            d = read_csv(folder / "concentration_vs_time.csv")
            C = d["C_relative"]
            ax.plot(d["time_s"], C / C.max() if normalize else C, "-", lw=1.5, label=label)
        ax.set_xlabel("Time since injection (s)")
        ax.set_ylabel(r"Normalised concentration $C/C_{max}$ (–)" if normalize
                      else r"Relative concentration $C = 1 - I_m/I_r$ (–)")
        ax.set_title(f"{what} vs time — comparison")
        ax.grid(True)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / f"comparison_vs_time{suffix}.png", dpi=200)

        fig, axes = plt.subplots(1, len(runs), figsize=(5 * len(runs), 4.5), sharey=True, squeeze=False)
        for ax, (label, folder) in zip(axes[0], runs):
            plot_profiles(ax, read_csv(folder / "concentration_vs_position.csv"), normalize)
            ax.set_title(label, fontsize=10)
        fig.suptitle(f"{what} vs position — comparison")
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / f"comparison_vs_position{suffix}.png", dpi=200)
    print(f"Saved comparison_vs_time(_normalized).png and comparison_vs_position(_normalized).png "
          f"in {RESULTS_DIR}")
    plt.show()


def choose_regions(cap, video_path, m):
    """Draw the regions on the t = 0 frame (drop still small), all in one window.
    After drawing, the checks are shown in the window: Enter = accept, r = draw again."""
    frame = read_frame(cap, m["t0_frame"])
    fig, ax = new_figure()
    while True:
        select_regions(fig, ax, frame, m)
        problems = region_problems(m, video_path)
        if problems:
            text = "WARNING:\n" + "\n".join("- " + p for p in problems) + \
                   "\nr = draw again (recommended) | Enter = accept anyway"
            print("Problems with the regions:\n  - " + "\n  - ".join(problems))
        else:
            text = "Regions OK.  Enter = accept | r = draw again"
        ax.set_title(text, fontsize=9, color="red" if problems else "green")
        while True:
            event = wait_for_input(fig)
            if event[0] == "closed":
                sys.exit("Window closed - stopped.")
            if event[0] == "key" and event[1] in ("enter", "r"):
                break
        if event[1] == "enter":
            plt.close(fig)
            return


def main():
    if "--compare" in sys.argv:
        return compare()
    video_path = get_video_path()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        sys.exit(f"OpenCV could not open {video_path}")
    fps = FPS_OVERRIDE or cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video {video_path.name}: {fps:.3f} fps, {n_frames} frames ({n_frames / fps:.1f} s)")

    out_dir = RESULTS_DIR / video_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = out_dir / "measurements.json"
    m = json.loads(saved.read_text()) if saved.exists() else None
    if m and ask_yes("Reuse the saved selections for this video (no new clicking)?"):
        pass
    elif m and ask_yes("Keep the saved times (blank, t = 0, profiles) and only redraw the regions?"):
        choose_regions(cap, video_path, m)
        saved.write_text(json.dumps(m, indent=2))
    else:
        name = video_path.stem.lower()
        guess = "hot" if "hot" in name else "cold" if "cold" in name else "reference"
        m = {"video": video_path.name, "fps": fps, "step_seconds": STEP_SECONDS,
             "strip_half_width_px": STRIP_HALF_WIDTH_PX,
             "label": ask("Condition (cold / hot / reference)", guess)}
        m["blank_frame"] = pick_frames(cap, n_frames, fps, "BLANK: go to a frame of clear water "
                                       "BEFORE the drop (no hand in view) and press Enter", 1)[0]
        m["t0_frame"] = pick_frames(cap, n_frames, fps, "t = 0: go to the first frame with the "
                                    "drop in the water and no hand in view, press Enter", 1,
                                    start=m["blank_frame"])[0]
        m["profile_frames"] = pick_frames(
            cap, n_frames, fps, f"PROFILE TIMES: press Enter on at least {MIN_PROFILES} frames "
            "(e.g. early, middle, late), then q", MIN_PROFILES, start=m["t0_frame"])
        choose_regions(cap, video_path, m)
        m["s_cm_per_px"] = get_calibration(video_path, read_frame(cap, m["t0_frame"]))
        saved.write_text(json.dumps(m, indent=2))
    cap.release()
    analyse(m, video_path, out_dir)


if __name__ == "__main__":
    main()
