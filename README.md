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
python stokes_bubble.py ../videos/stokes_reference.mp4   # measure a new bubble
python stokes_bubble.py --all                            # redo every saved bubble, no clicking
```

If you give no path, the program uses `VIDEO_PATH` (top of the script) or asks for one
(you can drag the video into the terminal). Figure windows may open **behind VS Code**:
click and press keys in the figure window, not in the terminal.

1. **Bubble number**: use 1, 2, 3… to track several bubbles in the same video.
2. **Calibration**: click both ends of a known length (a ruler in the same plane as the
   bubble), then type that length in cm. The factor `s = L_cm / d_pixels` is saved in
   `calibration.json`. Next time you can reuse it for the same video, or reuse
   another video's calibration if the camera did not move. Answer "n" to recalibrate.
   Use a long length (several cm): the calibration error is usually the largest one.
3. **Bubble positions**: go to the frame where the bubble is clearly visible (↑/↓ jump 1 s,
   →/← one step of `STEP_SECONDS` = 0.05 s), click its centre and press **t**: the bubble
   is tracked automatically until it reaches the surface. Check the red points with ←,
   click to correct a point, Backspace deletes it, Enter finishes. You can also click
   every frame by hand. To zoom, use the magnifier in the toolbar and **click it again to
   turn zoom off before you click the bubble.**
4. **Radius**: on 3 frames, click two opposite edges of the bubble.
5. **Fluid**: `glycerol`, `water` or `oil`. The density is calculated from
   [fluids.json](fluids.json). For a fluid not listed there, type its density.
6. **Fit range**: on the position–time plot, click the start and end of the straight
   (constant-speed) part. Press Enter instead to use the second half of the data.

### Densities: `fluids.json`
The empty syringe and the syringe filled with `volume_mL` (2 mL) of each liquid were
weighed several times. `ρ = (mean full − mean empty) / V`. Errors: digital scale = its
resolution (0.01 g); analog syringe = half of its smallest division (0.2 mL / 2 = 0.1 mL).
After changing any value, run `python stokes_bubble.py --all`.

### Method
- Time: `t = frame / fps` (set `FPS_OVERRIDE` for slow-motion videos whose file reports
  the wrong frame rate).
- Automatic tracking: the still background (median of 31 frames within ±5 s) is
  subtracted, so the graduations disappear and only the moving bubble remains. In each
  frame the program looks, near the predicted position, for the patch that best matches
  the clicked bubble (OpenCV template matching). It stops when the match is poor or the
  bubble stops rising. `TRACK_BOX_PX` should be about the bubble radius in pixels.
- Height: `h = (y_first − y) · s` in cm (upwards is positive).
- Point velocity: central differences `v_i = (h_{i+1} − h_{i−1}) / (t_{i+1} − t_{i−1})`.
- Terminal velocity `v_t`: slope of a linear fit of h(t) over the chosen range.
- Radius: mean of the diameters measured on 3 frames, divided by 2.
- Viscosity: `μ = 2 R² (ρ_l − ρ_g) g / (9 v_t)` in SI units, with ρ_g = 1.2 kg/m³ and
  g = 9.81 m/s².
- Reynolds number `Re = ρ_l v_t 2R / μ` checks that Stokes' law applies (Re ≪ 1). The
  program warns when Re > 0.5.

### Error bars
- Each position: `σ_px` = `POSITION_ERROR_PX` (1.5 px).
- Calibration: `σ_s/s = √((σ_L/L)² + (√2 σ_px/d)²)`, with σ_L = `RULER_ERROR_CM` (0.05 cm).
- Height: `σ_h = √((s σ_px)² + (h σ_s/s)²)`.
- Point velocity: `σ_v = √((√2 s σ_px / Δt)² + (v σ_s/s)²)`, Δt = time span of the difference.
- `v_t`: standard error of the fit combined with the calibration error.
- R: std of the 3 diameters / 2, combined with the calibration error.
- Density: `σ_m² = SE_full² + SE_empty² + 2 σ_scale²` (SE = std/√n), and
  `σ_ρ/ρ = √((σ_m/m)² + (σ_V/V)²)`.
- Viscosity: `(σ_μ/μ)² = (2σ_R/R)² + (σ_v/v_t)² + (σ_ρ/(ρ_l − ρ_g))² + (σ_s/s)²`, where
  σ_R and σ_v here are without the calibration part, because μ ∝ R²/v ∝ s.

### Output: `results/<video>_bubble<N>/`
- `measurements.json`: all clicks and settings. If you run the program again you can reuse
  them and reproduce the results without clicking again.
- `positions.csv`: frame, time, pixel position, height and velocity with their errors.
- `position_vs_time.png`, `velocity_vs_time.png` (with error bars).
- `results.json`: R, v_t, ρ, μ and their uncertainties, and Re.
- `results/summary.csv`: one row per bubble; the terminal prints mean ± std per fluid.
- `results/viscosity_by_fluid.png`: μ of every bubble, grouped by fluid.

### Verification
`python check_stokes.py` checks the guide's hand calculations (5 cm / 250 px = 0.020 cm/px,
4 cm in 2 s = 2 cm/s), the density (2.52 g / 2 mL = 1260 kg/m³) and the error formulas.
It also runs the whole program on a synthetic video with known answers
(s = 0.020 cm/px, v_t = 2.000 cm/s, R = 0.200 cm): the bubble is clicked once and tracked
automatically. All checks pass. On the real oil video the tracking follows the bubble from
one click to the surface (22 points), giving the same speed as the hand clicks (7.5 cm/s).

## Lab 2 — Diffusion
*(coming next)*
