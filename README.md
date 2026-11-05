# transport-phenomena

Python programs for the UC3M Transport Phenomena laboratories (2026), written with an AI
coding agent (Claude Code in VS Code). The full prompt history is in [prompts.md](prompts.md).

## Setup

- Python 3.14 (`.venv`), with the packages in [requirements.txt](requirements.txt):
  `python -m pip install -r requirements.txt`
- Tested with NumPy 2.5.4, Matplotlib 3.11.2 and OpenCV 5.0.0 on macOS.
- **Videos are not stored in this repository.** Keep them in a folder outside the project,
  e.g. `../videos/`. Video files (`.mp4`, `.mov`, …) are listed in `.gitignore`.

## Lab 1 — Stokes drag (rising bubbles): `stokes_bubble.py`

Run it with the VS Code **Run Python File** button, or from the terminal:

```bash
python stokes_bubble.py ../videos/stokes_reference.mp4
```

If you give no path, the program asks for one (you can drag the video into the terminal).

1. **Bubble number**: use 1, 2, 3… to track several bubbles in the same video.
2. **Calibration**: click both ends of a known length (a ruler in the same plane as the
   bubble), then type that length in cm. The factor `s = L_cm / d_pixels` is saved in
   `calibration.json`. Next time you can reuse it for the same video, or reuse
   another video's calibration if the camera did not move. Answer "n" to recalibrate.
3. **Bubble positions**: click the bubble centre. The program then moves forward
   `STEP_SECONDS` (0.15 s by default). Keys: → skip, ← back, ↑/↓ jump 10 steps, Backspace deletes
   the point on this frame, Enter finishes.
   To zoom, use the magnifier in the toolbar. **Click the magnifier again to turn zoom
   off before you click the bubble.** The zoom stays the same between frames.
4. **Radius**: on 3 frames, click two opposite edges of the bubble.
5. **Fluid name and density** (kg/m³, optionally with its std, e.g. `1260 5`).
6. **Fit range**: on the position–time plot, click the start and end of the straight
   (constant-speed) part. Press Enter instead to use the second half of the data.

### Method
- Time: `t = frame / fps` (set `FPS_OVERRIDE` at the top of the script for slow-motion
  videos whose file reports the wrong frame rate).
- Height: `h = (y_first − y) · s` in cm (upwards is positive).
- Point velocity: finite differences of h(t). Terminal velocity `v_t`: slope of a linear fit
  of h(t) over the chosen range (± its standard error).
- Radius: mean ± std of the diameters measured on 3 frames, divided by 2.
- Viscosity: `μ = 2 R² (ρ_l − ρ_g) g / (9 v_t)` in SI units, with ρ_g = 1.2 kg/m³ and
  g = 9.81 m/s². The uncertainty is propagated as
  `(σ_μ/μ)² = (2σ_R/R)² + (σ_v/v_t)² + (σ_ρ/(ρ_l − ρ_g))²`.
- Reynolds number `Re = ρ_l v_t 2R / μ` is printed to check that Stokes' law applies (Re ≪ 1).

### Output: `results/<video>_bubble<N>/`
- `measurements.json`: all clicks and settings. If you run the program again you can reuse
  them and reproduce the results without clicking again.
- `positions.csv`: frame, time, pixel position, height (cm), velocity (cm/s).
- `position_vs_time.png`, `velocity_vs_time.png`
- `results.json`: R, v_t, μ and their uncertainties, and Re.
- `results/summary.csv`: one row per bubble. The terminal also prints mean ± std per fluid,
  for the table in the report.

### Verification
`python check_stokes.py` checks the guide's hand calculations (5 cm / 250 px = 0.020 cm/px,
4 cm in 2 s = 2 cm/s). It also runs the whole program on a synthetic video with known
answers (s = 0.020 cm/px, v_t = 2.000 cm/s, R = 0.200 cm), with the clicks simulated.
All checks pass.

## Lab 2 — Diffusion
*(coming next)*
