# Lab 1 — Stokes drag (rising bubbles)

Program: `stokes_bubble.py`. Run every command from the **repository folder**.

Run it with the VS Code **Run Python File** button, or from the terminal:

```bash
python lab1_stokes/stokes_bubble.py                # measure a new bubble
python lab1_stokes/stokes_bubble.py --calibrate "../qide videos/oil.MOV"   # calibrate a video
python lab1_stokes/stokes_bubble.py --click-error "../qide videos/oil.MOV" # click one edge 10 times
python lab1_stokes/stokes_bubble.py --all          # redo every saved bubble, no clicking
cd lab1_stokes && python check_stokes.py           # verification (add --videos to test the .MOV files)
```

**Videos used for the report (Dec 2026):** `oil.MOV`, `water.MOV` and `glycerol.MOV` (iPhone 14,
3840×2160 HEVC, recorded 24 Sep 2026), kept in `../qide videos/` next to the repository (not in
git). Their paths are in [fluids.json](fluids.json). The bubbles are measured **by hand** (clicks).

The program first asks for the **fluid** (water, oil, glycerol) and the **data source**
(`silvia` or `carmen`: whose densities and videos to use). The video is taken from the
command line, from `VIDEO_PATH` (top of the script), or from `video_paths` in
[fluids.json](fluids.json) (paths relative to the repository folder, e.g.
`videos_carmen/water.mp4`); otherwise it asks for it (you can drag the video into the terminal). Figure windows may open **behind VS Code**:
click and press keys in the figure window, not in the terminal.

1. **Bubble number**: use 1, 2, 3… to track several bubbles in the same video.
2. **Calibration**: click two **long marks** of the cylinder's scale, N intervals apart
   (↑/↓ change the frame before the first click; use marks as far apart as possible), then
   type N, the distance d between consecutive long marks and its uncertainty σ_d (defaults
   for each video in `cylinders` in [fluids.json](fluids.json): water 1.0 ± 0.05 cm,
   glycerol 1.7 ± 0.05 cm, oil 1.5 ± 0.15 cm — oil not confirmed). L = N·d and
   σ_L = N·σ_d (the same error in every interval). The factor `s = L_cm / d_pixels` is saved in
   `calibration.json`. Next time you can reuse it for the same video, or reuse
   another video's calibration if the camera did not move. Answer "n" to recalibrate.
   Use a long length (several cm): the calibration error is usually the largest one.
   **If the real length is not known yet**, answer "n" to "Calibrate now?": the clicks are
   saved in pixels, and later `--calibrate <video>` followed by `--all` gives the results.
3. **Bubble positions**: go to the frame where the bubble is clearly visible (↑/↓ jump 1 s,
   →/← one step of `STEP_SECONDS` = 0.05 s, `.`/`,` one frame) and click its centre; after
   each click the frame 0.05 s later is shown. Click the bubble on every frame until it
   reaches the surface, then press Enter. Backspace deletes the point on the frame shown;
   click again to correct it. (Optional: click once and press **t** to track the bubble
   automatically; check every red point with ←.) To zoom, use the magnifier in the toolbar
   and **click it again to turn zoom off before you click the bubble**; the zoom is kept
   from frame to frame.
4. **Radius**: on 3 frames, click the **top** and the **bottom** edge of the bubble. Only the
   vertical distance is used: the round cylinder widens the image horizontally.
5. **Fluid**: `glycerol`, `water` or `oil`. The density is calculated from
   [fluids.json](fluids.json). For a fluid not listed there, type its density.
6. **Fit range**: on the position–time plot, click the start and end of the straight
   (constant-speed) part. Press Enter instead to use the second half of the data.

### Densities: `fluids.json`
One block per person (`silvia`, `carmen`). Silvia: the empty syringe and the syringe filled with `volume_mL` (2 mL) of each liquid were
weighed several times. `ρ = (mean full − mean empty) / V`. Errors: digital scale = its
resolution (0.01 g); analog syringe = half of its smallest division (0.2 mL / 2 = 0.1 mL).
Carmen: one weighing each, `ρ = 1000 (m_full − m_empty) / V` with a linear (sum of absolute
derivatives) error. After changing any value, run `python lab1_stokes/stokes_bubble.py --all`.

### Method
- Time: the **real time of each frame** (its timestamp), not `frame / fps`. Phone videos can
  have a variable frame rate: `glycerol.MOV` alternates 16.7 and 33.3 ms between frames
  (mean 53.6 fps, labelled 29.97 fps), so `frame / fps` would be wrong by up to 2.3 s.
  The first time a video is opened, every frame is read once in order and its timestamp
  saved in `frame_times/<video>.json`; each click is saved as `[frame, x, y, t]`. In such a
  video OpenCV also lands on the wrong frame when asked for a frame number, so the program
  jumps to a slightly earlier time and reads forward until the frame's timestamp is the
  right one. (Older measurements saved as `[frame, x, y]` still use `frame / fps`.)
- Automatic tracking: the still background (median of 31 frames within ±5 s) is
  subtracted, so the graduations disappear and only the moving bubble remains. In each
  frame the program looks, near the predicted position, for the patch that best matches
  the clicked bubble (OpenCV template matching). It stops when the match is poor or the
  bubble stops rising. `TRACK_BOX_PX` should be about the bubble radius in pixels.
- Height: `h = (y_first − y) · s` in cm (upwards is positive).
- Point velocity: central differences `v_i = (h_{i+1} − h_{i−1}) / (t_{i+1} − t_{i−1})`.
- Terminal velocity `v_t`: slope of a linear fit of h(t) over the chosen range.
- Radius: mean of the **vertical** diameters `|y_bottom − y_top|` measured on 3 frames,
  divided by 2 (measurements saved before Dec 2026 used the clicked distance).
- Viscosity: `μ = 2 R² (ρ_l − ρ_g) g / (9 v_t)` in SI units, with ρ_g = 1.2 kg/m³ and
  g = 9.81 m/s². This Stokes value is **the result**; the quantities below are reported
  apart and do not replace it.
- Reynolds number `Re = ρ_l v_t 2R / μ`, with the Stokes μ and with the literature μ (if
  the Stokes μ is too high, Re with it is too low). Literature μ: water and glycerol only;
  the oil has none because its type was not recorded, so its Re uses the Stokes μ only. If either is above 1 the bubble is
  **outside the Stokes regime**: its μ is kept and shown (hollow marker in
  `viscosity_by_fluid.png`) but marked as not a valid viscosity, and a fluid is
  `valid_viscosity = no` in `summary_by_fluid.csv` unless all its bubbles have Re < 1.
- Wall effect: λ = d/D (bubble diameter / cylinder inner diameter, `inner_diameter_cm` in
  `cylinders` in fluids.json; not computed while it is `null`). Haberman–Sayre factor for a
  rigid sphere on the axis of a cylinder at low Re,
  `K = (1 − 0.75857 λ⁵) / (1 − 2.1050 λ + 2.0865 λ³ − 1.7068 λ⁵ + 0.72603 λ⁶)`;
  the walls slow the bubble, so `μ_wall = μ_Stokes / K`. Stated for λ ≤ 0.6.
- Schiller–Naumann finite-Re viscosity: `μ_SN = μ_Stokes / (1 + 0.15 Re^0.687)`, iterated.
- Excluding a whole bubble: add `"exclude_bubble": "<reason>"` to its measurements.json. It is
  then left out of the summaries and listed with the reason in `results/excluded_bubbles.csv`;
  its clicks are kept.

### Error bars
- Each position: `σ_px` = `POSITION_ERROR_PX` (1.5 px, set at the top of stokes_bubble.py).
  To choose it: `--click-error <video>` shows a frame (↑↓ 1 s, →← 0.05 s before the first
  click); click the same bubble edge 10 times and it prints the standard deviation of the
  clicked x and y (ddof = 1). Each run is added to `click_repeatability.json`; the
  setting itself is not changed by the program.
- Uncertainty of a reading: digital instrument = its resolution (scale 0.01 g); analogue =
  half its smallest division (syringe 0.1 mL, ruler 0.05 cm, cylinder mark spacing per video).
- Calibration: `σ_s/s = √((σ_L/L)² + (√2 σ_px/d_px)²)` with `L = N·d` and `σ_L = N·σ_d`,
  so `σ_L/L = σ_d/d` (it does not get smaller with more intervals; the pixel term does).
- Height: `σ_h = √((s σ_px)² + (h σ_s/s)²)`.
- Point velocity: `σ_v = √((√2 s σ_px / Δt)² + (v σ_s/s)²)`, Δt = time span of the difference.
- `v_t`: standard error of the fit combined with the calibration error.
- R: std of the 3 diameters / 2, combined with the calibration error.
- Density: `σ_m² = SE_full² + SE_empty² + 2 σ_scale²` (SE = std/√n), and
  `σ_ρ/ρ = √((σ_m/m)² + (σ_V/V)²)`.
- Viscosity of one bubble: `(σ_μ/μ)² = (2σ_R/R)² + (σ_v/v_t)² + (σ_ρ/(ρ_l − ρ_g))² + (σ_s/s)²`,
  where σ_R and σ_v here are without the calibration part, because μ ∝ R²/v ∝ s²/s = s
  (the calibration enters once). Random part (changes from bubble to bubble):
  `(σ_μ/μ)_rand = √((2σ_R/R)² + (σ_v/v_t)²)`. Systematic part (the same for every bubble
  of a fluid): `(σ_μ/μ)_sys = √((σ_s/s)² + (σ_ρ/(ρ_l − ρ_g))²)`.
- Viscosity of a fluid (n bubbles): `μ̄` = mean of the bubbles;
  random `σ_rand` = standard deviation of the bubbles' μ (one bubble: its own random error;
  the standard error σ_rand/√n is also given); systematic `σ_sys = μ̄ (σ_μ/μ)_sys`, which
  does **not** decrease with n because every bubble shares the same s and ρ;
  `σ_μ = √(σ_rand² + σ_sys²)`.

### Output: `lab1_stokes/results/<video>_bubble<N>/`
- `measurements.json`: all clicks and settings. If you run the program again you can reuse
  them and reproduce the results without clicking again.
- `positions.csv`: frame, time, pixel position, height and velocity with their errors.
- `position_velocity_vs_time.png`: h(t) and v(t) with error bars, v_t as a dashed line.
- `results.json`: R, v_t, ρ, μ and their uncertainties, the error budget of μ (radius,
  velocity, density, calibration) and its random and systematic parts, Re, whether the
  bubble is in the Stokes regime, d/D, K and μ/K, the finite-Re (Schiller–Naumann)
  viscosity and the density normalised to water.
- `results/summary.csv`: one row per bubble (rewritten from scratch by `--all`).
- `results/summary_by_fluid.csv`: per fluid, μ̄ with σ_rand, σ_rand/√n, σ_sys and the
  total σ_μ, whether it is a valid viscosity (Stokes regime), and mean ± std of R, v_t, Re,
  d/D and μ/K.
- `results/excluded_bubbles.csv`: bubbles left out and why.
- `results/viscosity_by_fluid.png`: μ of every bubble, grouped by fluid, with the literature
  values of water and glycerol (none for the oil).

Points in `measurements.json` listed in `exclude_frames` (bubble positions) or
`exclude_radius_frames` (radius clicks) are kept but not used; the reason is in `notes`.
A radius click of 0 px is skipped. Each video uses the clicked marks saved in
`calibration.json` (N and d_px), with the mark spacing d and σ_d of `cylinders` in
fluids.json: `L = N·d`, `σ_L = N·σ_d`. Correcting d or σ_d in fluids.json therefore needs no
new clicks; `--all` prints a note when it differs from the value saved in calibration.json.

### Automatic measurement of the three videos (`auto_measure.py`) — not used

> **Not used for the report.** On checking the frames (Dec 2026), many of the bubble widths
> detected automatically touch the edge of the analysed region, so these radii are not
> reliable. Its results are kept in `results_auto_nov/` for the record only. The bubbles are
> measured by hand in the 4K videos instead (see above).
`python lab1_stokes/auto_measure.py` measures every bubble in `oil.mp4`, `water.mp4` and
`glycerol.mp4` (in the Labs folder, next to the repository) without clicking, then
`python lab1_stokes/stokes_bubble.py --all` analyses them. It stabilises the video against the
ruler, gets the scale from the period of the ruler's 1 cm ticks, subtracts a moving background,
finds each rising bubble as a straight line in the height–time image and saves its centre and
horizontal edges on every frame (same `measurements.json` format as the clicks). The regions of
each video (cylinder, ruler) are set in `VIDEOS` at the top of the file. Earlier bubbles from
other videos are kept in `results_previous/`.

### Verification
`python lab1_stokes/check_stokes.py` checks the guide's hand calculations (5 cm / 250 px = 0.020 cm/px,
4 cm in 2 s = 2 cm/s), the density (2.52 g / 2 mL = 1260 kg/m³) and the error formulas.
It also runs the whole program on a synthetic video with known answers
(s = 0.020 cm/px, v_t = 2.000 cm/s, R = 0.200 cm): the bubble is clicked once and tracked
automatically. It also checks the error budget and the Schiller–Naumann iteration.
All checks pass. On Silvia's glycerol video the tracking follows bubble 11 from one click
to the surface (22 points), with the same speed as the hand clicks within 2 %.

Variable frame rate (needs ffmpeg, only for the check): a synthetic video with 60 frames
16.7 ms apart and then 45 frames 33.3 ms apart. The frame times are read exactly, frames
read in a jumbled order are the right ones, and clicking the bubble on every frame shown
gives v_t = 2.000 cm/s (expected 2.000), where `t = frame / fps` would give 2.811 cm/s.
With `--videos`, frames of `oil.MOV`, `water.MOV` and `glycerol.MOV` read in a jumbled order
are identical to the same frames read in order, and the images are upright (2160×3840).
