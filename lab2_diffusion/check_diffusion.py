"""
Checks for diffusion.py.  Run:  python lab2_diffusion/check_diffusion.py

1. The guide's hand calculations: I_m = 80, I_r = 100 -> C = 0.20;  5 cm / 250 px = 0.020 cm/px.
2. A synthetic video with a known answer: a dye spot spreading as a 2D Gaussian,
   c(r, t) = A tau/(t + tau) exp(-r^2 / (4 D (t + tau))), drawn as I = 200 L(x) b(t) (1 - c).
   The lighting is uneven, L(x) = 1 - 0.3 x / width (30 % darker on one side), and changes
   with time, b(t) (like a phone's auto-exposure). The first BLANK_FRAMES frames are clear
   water. Dividing by the blank frame and by the reference region must cancel both, so the
   program must return C = c.
"""
import tempfile
from pathlib import Path

import cv2
import numpy as np

import diffusion as d

S = 0.020                      # cm/pixel of the synthetic video (5 cm = 250 px)
A, D, TAU = 0.8, 4.0, 5.0      # peak, diffusion coefficient (px^2/s), initial width time (s)
FPS, SECONDS, SIZE = 10, 30, 300
CX = CY = 150
BLANK_FRAMES = 10             # clear water before the drop; t = 0 at frame 10


def c_exact(x, y, t):
    return A * TAU / (t + TAU) * np.exp(-((x - CX) ** 2 + (y - CY) ** 2) / (4 * D * (t + TAU)))


def make_video(path):
    y, x = np.mgrid[0:SIZE, 0:SIZE].astype(float)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (SIZE, SIZE))
    light = 1 - 0.3 * x / SIZE                               # uneven lighting
    for f in range(BLANK_FRAMES + FPS * SECONDS):
        t = (f - BLANK_FRAMES) / FPS
        b = 1 - 0.15 * np.sin(f / FPS / 4)                   # lighting drift
        c = c_exact(x, y, t) if t >= 0 else 0
        gray = np.clip(200 * light * b * (1 - c), 0, 255).astype(np.uint8)
        writer.write(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
    writer.release()


def check(name, value, expected, tol):
    ok = abs(value - expected) <= tol
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {value:.4f} (expected {expected:.4f} ± {tol})")
    return ok


def main():
    ok = check("C for I_m = 80, I_r = 100", float(d.relative_concentration(80, 100)), 0.20, 1e-12)
    ok &= check("s for 5 cm / 250 px", d.calibration_factor((0, 0), (250, 0), 5.0), 0.020, 1e-12)

    video = Path(tempfile.mkdtemp()) / "synthetic_diffusion.avi"
    make_video(video)
    meas = [CX + 20, CY - 3, CX + 27, CY + 4]                # 7x7 box, 23.5 px right of the centre
    ref = [5, 5, 40, 40]                                     # clear-water corner
    rows = d.concentration_vs_time(video, meas, ref, BLANK_FRAMES, FPS, FPS, blank_frame=0)
    t = np.array([r[0] for r in rows])
    C = np.array([r[4] for r in rows])
    yy, xx = np.mgrid[meas[1]:meas[3], meas[0]:meas[2]]
    C_true = np.array([c_exact(xx, yy, ti).mean() for ti in t])
    ok &= check("C(t) max deviation from exact", float(np.abs(C - C_true).max()), 0, 0.02)
    ok &= check("C(t) time axis: last time (s)", float(t[-1]), SECONDS - 1, 1e-9)
    raw = d.concentration_vs_time(video, meas, ref, BLANK_FRAMES, FPS, FPS)   # no correction
    print(f"      (without the lighting correction the deviation would be "
          f"{np.abs(np.array([r[4] for r in raw]) - C_true).max():.3f})")

    frames = [BLANK_FRAMES + f for f in (50, 150, 250)]      # t = 5, 15, 25 s
    p1, p2 = (CX - 100, CY), (CX + 100, CY)                  # strip centred on the spot
    rows = np.array(d.concentration_vs_position(video, frames, p1, p2, ref, S, BLANK_FRAMES, FPS,
                                                blank_frame=0))
    for f in frames:
        tf = (f - BLANK_FRAMES) / FPS
        sel = rows[:, 0] == tf
        x_cm, C = rows[sel, 1], rows[sel, 4]
        w = np.arange(-d.STRIP_HALF_WIDTH_PX, d.STRIP_HALF_WIDTH_PX + 1)   # same strip width
        C_true = c_exact(CX + x_cm[:, None] / S, CY + w[None, :], tf).mean(axis=1)
        ok &= check(f"C(x) at t = {tf:.0f} s, max deviation", float(np.abs(C - C_true).max()), 0, 0.02)
        half = x_cm[C >= C.max() / 2]                          # full width at half maximum
        ok &= check(f"   peak centre (cm)", float(half.max() + half.min()) / 2, 0, S)
        fwhm_true = 2 * np.sqrt(4 * D * (tf + TAU) * np.log(2)) * S
        ok &= check(f"   FWHM (cm)", float(half.max() - half.min()), fwhm_true, 2 * S)
    # Effective diffusivity: sigma^2 = 2 D (t + tau) per axis, D = 4 px^2/s = 0.0016 cm^2/s.
    # (a) Exact profiles: tests the FWHM -> sigma^2 -> D calculation itself.
    times = np.arange(5, 30, 2.5)
    x_px = np.arange(-100, 101, 1.0)
    fit = d.effective_diffusivity(times, [d.fwhm(x_px * S, c_exact(CX + x_px, CY, tw))
                                          for tw in times])
    ok &= check("effective D from exact profiles (cm^2/s)", fit["D_cm2_s"], D * S**2,
                0.01 * D * S**2)
    ok &= check("   sigma^2 vs t is linear (1 = yes)",
                float(fit["shape"] == "linear (diffusive)"), 1, 0)
    # (b) From the synthetic video. JPEG compression and 8-bit grey levels distort the late,
    # faint profiles (peak C ~ 0.12, i.e. ~24 grey levels), which makes D about 10 % low,
    # so the tolerance is 15 %. With a lossless video the error is 2-6 %.
    frames = [BLANK_FRAMES + f for f in range(50, 300, 25)]  # t = 5 ... 27.5 s
    rows = np.array(d.concentration_vs_position(video, frames, p1, p2, ref, S, BLANK_FRAMES, FPS,
                                                blank_frame=0))
    times = np.unique(rows[:, 0])
    widths = [d.fwhm(rows[rows[:, 0] == tw, 1], rows[rows[:, 0] == tw, 4]) for tw in times]
    fit = d.effective_diffusivity(times, widths)
    ok &= check("effective D from the video (cm^2/s)", fit["D_cm2_s"], D * S**2,
                0.15 * D * S**2)
    ok &= check("FWHM of a sampled Gaussian (sigma = 1)",
                d.fwhm(np.linspace(-5, 5, 201), np.exp(-np.linspace(-5, 5, 201) ** 2 / 2)),
                2.3548, 0.002)
    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")


if __name__ == "__main__":
    main()
