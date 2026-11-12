# Context for writing the lab reports (state on 12 Nov 2026)

This file summarises everything done so far for the UC3M course *C2.257.15547 Transport
Phenomena in Biomedical Engineering*, Labs I and II. It is meant to be read by an AI assistant
(or a teammate) helping to write the reports. Team: Silvia and Carmen. Numbers are current
values and may change as the analysis is refined.

---

## 1. What is required

### Report template (both labs)
Title · Abstract (one paragraph, ≤250 words) · Introduction (rationale, objectives) ·
Materials and Methods · Results and Discussion (subsections per objective, figures with
captions and axes with units, discuss failures and improvements, extra data in an Annex) ·
Conclusions (summary, main finding, follow-up experiments) · References.
Style: no first person (passive voice), concise, figures preferred over tables, numbered pages.
Suggested writing order: Methods → Results → Discussion → Conclusions → Introduction → Abstract → Title.

### Lab I guide: Viscosity (max 2 pages)
- Objective: viscosity of several fluids from the terminal velocity of rising air bubbles,
  **with emphasis on uncertainty estimation and error propagation**.
- Theory: F_D = 6πμRv_t; v_t = 2gR²(ρ_s − ρ)/(9μ).
- Materials listed: water, glycerol, olive oil, liquid soap, vial, syringes, balance, phone, ruler.
  (We measured water, oil and glycerol, no soap.)
- Errors needed for density, radius and terminal velocity (x̄ ± σ); ≥5 repeats for physical
  measurements (density); μ ± σ_μ by error propagation.
- Required table: Quantity | Mean | Std. Dev. | Units for density, radius, v_t, viscosity.
- Report must include: abstract, **position vs time plots**, the table, uncertainty analysis,
  **discussion of deviations from theoretical values**, conclusions. All quantities with units
  and uncertainties.

### Lab II guide: Diffusion (max 2 pages)
- Objective: molecular diffusion in water and the effect of temperature, by image analysis.
- Procedure: Petri dish with 2–3 mm of water, cold and hot runs, drop of dye near the centre,
  record until dye reaches the edge, fixed camera, reference distance in the image.
- Analysis: concentration vs time at a chosen location; concentration vs distance at several
  times; compare hot and cold.
- **No uncertainty propagation required.** Discuss error sources: convection currents,
  non-uniform illumination, camera positioning, image segmentation/threshold, variations in
  dye injection.
- Report must include: abstract, C vs t plot, C vs x plot, hot vs cold comparison, limitations,
  conclusions. All axes with units.

### AI workflow (course Guide 2)
Code is written by an AI coding agent (Claude Code here). The chronological prompt history,
including corrections, is in `prompts.md` and is submitted with the code.

---

## 2. Repository

```
transport-phenomena/
├── README.md, prompts.md, requirements.txt (numpy, matplotlib, opencv-python)
├── setup/setup_check.py          Guide 1 installation check
├── lab1_stokes/                  stokes_bubble.py, check_stokes.py, fluids.json,
│                                 calibration.json, results/
└── lab2_diffusion/               diffusion.py, check_diffusion.py, calibration.json, results/
```
Videos live in `videos/` (git-ignored). Python 3.14, NumPy 2.5.4, Matplotlib 3.11.2, OpenCV 5.0.0.
Git history: set-up 22 Oct; Lab 1 code and data 5 Nov (Silvia and Carmen); Lab 2 code,
repo reorganisation and results 12 Nov.

---

## 3. Lab I: Stokes viscosity from rising bubbles

### Method (as implemented in `stokes_bubble.py`)
1. **Density by weighing a syringe.**
   - Silvia: empty syringe weighed 5×, then filled with 2 mL of each liquid, 5–6 weighings
     each. ρ = (mean full − mean empty)/V. Scale error 0.01 g (digital resolution); syringe
     error 0.1 mL (half of the 0.2 mL division).
     σ_m² = SE_full² + SE_empty² + 2σ_scale²; σ_ρ/ρ = √((σ_m/m)² + (σ_V/V)²).
   - Carmen: one weighing per fluid (syringe 4 g; water 5 mL, oil and glycerol 4 mL), linear
     error (sum of absolute derivatives).
2. **Video**: phone, ~60 fps (Silvia) / 30 fps (Carmen). Time t = frame/fps.
3. **Calibration**: click both ends of a known ruler length; s = L_cm/d_px (cm/px).
   σ_s/s = √((σ_L/L)² + (√2σ_px/d)²), σ_L = 0.05 cm, σ_px = 1.5 px.
4. **Tracking**: click the bubble once; the still background (median of 31 frames within ±5 s)
   is subtracted so the cylinder graduations disappear; the bubble is then found in each frame
   by OpenCV template matching near the predicted position, every 0.05 s, until it reaches
   the surface. Points can be corrected by hand.
5. Height h = (y_first − y)·s. Point velocity by central differences, with error bars.
6. **Terminal velocity** v_t = slope of a linear fit of h(t) over the constant-speed range
   chosen by the user (standard error of fit combined with calibration error).
7. **Radius**: two opposite edges clicked on 3 frames; R = mean diameter/2, σ from the std.
8. **Viscosity** μ = 2R²(ρ_l − ρ_g)g/(9v_t), ρ_g = 1.2 kg/m³, g = 9.81 m/s².
   (σ_μ/μ)² = (2σ_R/R)² + (σ_v/v_t)² + (σ_ρ/(ρ_l − ρ_g))² + (σ_s/s)²
   (calibration counted once, because μ ∝ R²/v ∝ s).
9. **Reynolds** Re = ρ_l v_t 2R/μ, to check Stokes' law applies (warning if Re > 0.5).
10. **Verification** (`check_stokes.py`): the guide's hand calculations (5 cm/250 px =
    0.020 cm/px; 4 cm in 2 s = 2 cm/s; 2.52 g/2 mL = 1260 kg/m³), error formulas, and a
    synthetic video with known s, v_t and R that the program recovers. All pass. On the real oil
    video, automatic tracking gave the same speed as hand clicking (7.5 cm/s).

Outputs per bubble: `position_velocity_vs_time.png` (h(t) and v(t) panels, v_t dashed line),
`positions.csv`, `results.json`, `measurements.json`; plus `results/summary.csv` and
`results/viscosity_by_fluid.png`.

### Densities (Silvia, 2 mL)
| Fluid | ρ (kg/m³) | Literature (~20 °C) |
|---|---|---|
| Oil | 982 ± 50 | olive oil ≈ 910–920 |
| Water | 1053 ± 53 | 998 |
| Glycerol | 1332 ± 67 | 1261 (pure) |
All three are ~5 % high, which suggests a systematic error (syringe volume reading, dead
volume, or drops on the outside). Carmen's glycerol: 1240 ± 36 kg/m³.

### Current bubble results
| Bubble | Data | R (cm) | v_t (cm/s) | μ (Pa·s) | Re | Fit |
|---|---|---|---|---|---|---|
| Oil, bubble 11 | Silvia | 0.188 ± 0.016 | 7.55 ± 0.43 | 0.100 ± 0.015 | 2.8 | 5 points, 15.14–15.90 s |
| Glycerol, bubble 1 | Silvia | 0.248 ± 0.052 | 14.7 ± 4.0 | 0.121 ± 0.059 | 8.0 | 5 points, 4.25–4.45 s |
| Glycerol, bubble 1 | Carmen | 0.341 | 11.1 | 0.28 ± 0.55 | 3.3 | 86 tracked points |
No water result yet. `summary.csv` currently lists only the two Silvia bubbles.

Literature for comparison: olive oil ≈ 0.08 Pa·s; pure glycerol ≈ 1.4 Pa·s at 20 °C
(falls quickly with water content and temperature); water ≈ 0.001 Pa·s.

### Points for the discussion (deviations from theory)
- **Re > 1 for every bubble** (2.8–8), so Stokes' law (Re ≪ 1) is not strictly valid.
  Bubbles were too large/fast. In water Re would be in the hundreds or more, so Stokes cannot
  be applied at all.
- **Glycerol is about 5–12× below the literature value.** Possible causes: water absorbed
  (glycerol is hygroscopic), large bubbles outside the Stokes regime, wall effects in a narrow
  vial, too short a fit range (Silvia's fit uses 0.2 s), and temperature.
- An air bubble is not a rigid sphere: with a mobile interface the Hadamard–Rybczynski drag
  gives μ = R²Δρg/(3v_t), 1.5× the Stokes value.
- The guide's formula is written for a falling sphere (ρ_s − ρ); for a rising bubble the
  driving force is (ρ_l − ρ_g).
- Dominant uncertainties: radius (enters squared, few pixels across) and calibration.
  Carmen's glycerol has σ_μ > μ, so its fit range and radius clicks need checking.
- Improvements: smaller bubbles (fine needle), wider column, calibration ruler in the bubble
  plane, more bubbles per fluid, a thermometer, fresh glycerol, falling steel spheres of known
  size as an alternative.

### Still to do for Lab I
- Measure more bubbles per fluid (mean ± std across bubbles) and a water bubble.
- Recheck Carmen's glycerol fit and the density systematic error.
- Decide whether to remeasure with smaller bubbles or present Re > 1 as a limitation.

---

## 4. Lab II: Ink diffusion in hot and cold water

### Experiment (12 Nov 2026)
| | `videos/diffusion_hot.MP4` | `videos/diffusion_cold.MP4` |
|---|---|---|
| Length | 170 s, 24 fps, 576×1024 | 302 s, 24 fps, 576×1024 |
| Blank (clear water) frame | 20 | 8 |
| t = 0 (first frame without hand in view) | frame 196 (8.2 s) | frame 184 (7.7 s) |
| Calibration: dish outer diameter 10 cm | 393 px → 0.0254 cm/px | 392 px → 0.0255 cm/px |
| Measurement region | 9×9 px, 0.8 cm right of the drop centre | same |
| Profile times | 10, 60, 120, 160 s | same |
Water temperatures were not recorded in the repo (add them if known).

### Method (as implemented in `diffusion.py`)
1. Grayscale intensity (0–255).
2. **Uneven lighting correction**: each frame divided pixel by pixel by a blank frame of clear
   water before the drop. Without it, clear water read C ≈ 0.08 and C ≈ −0.2 near the wall.
3. **C vs time**: every 1 s, C(t) = 1 − I_m/I_r, I_m = mean of the measurement region,
   I_r = mean of a reference region of clear water in the same frame (cancels auto-exposure).
4. **C vs position**: along a strip through the drop (11 px wide, averaged across),
   C(x) = 1 − I(x)/I_r, x = 0 at the strip middle, x in cm.
5. Regions are drawn on the t = 0 frame; the program checks that boxes are ≥6 px, do not
   overlap and that the reference stays clear (C < 0.03) at the last profile time.
6. C is a relative optical measure, not mol/L.
7. **Verification** (`check_diffusion.py`): the guide's case (I_m = 80, I_r = 100 → C = 0.20),
   calibration, and a synthetic video of a spreading 2D Gaussian with uneven, time-varying
   lighting: C(t) recovered within 0.004 (0.16 without correction), C(x) within 0.015, centre
   and width correct. All pass.

Outputs: per video `selections.png`, `concentration_vs_time.csv/.png`,
`concentration_vs_position.csv/.png`; and `results/comparison_vs_time.png`,
`results/comparison_vs_position.png`, plus normalised versions
`results/comparison_vs_time_normalized.png` and `results/comparison_vs_position_normalized.png`
(each curve divided by its own maximum, C/C_max, to compare shapes and spreading rates
independently of the absolute ink intensity). Earlier runs with bad selections (reference box
on the ink, 1-px boxes, which gave negative C) were deleted; the valid runs are
`diffusion_hot/` and `diffusion_cold/`.
- Normalised C(t): hot reaches 0.8·C_max at ~50 s, cold at ~75 s. Normalised C(x): between
  t = 10 s and 160 s the hot profile widens clearly more than the cold one.

### Results
- At 0.8 cm from the centre: hot water reaches C ≈ 0.27 after ~75 s; cold water reaches only
  C ≈ 0.13 after ~120 s and then decreases as the ink spreads beyond the point.
- Width of the profile above half maximum (FWHM), t = 10 → 160 s:
  hot 1.02 → 1.93 cm; cold 1.05 → 1.53 cm. **Hot spreads about twice as fast.**

### Points for the discussion
- Consistent with Stokes–Einstein, D = k_BT/(6πμr): higher T and lower μ give larger D.
- **Rough effective diffusivity** (not yet in the code): for a Gaussian, σ = FWHM/2.355 and
  σ² = σ₀² + 2Dt. From the widths: D_hot ≈ 1.6×10⁻³ cm²/s, D_cold ≈ 0.75×10⁻³ cm²/s,
  ratio ≈ 2.2. Molecular dye diffusivities are ~10⁻⁵ cm²/s (10⁻⁹ m²/s), so the observed
  spreading is ~100× faster: it is **dominated by convection** (drop momentum, thermal currents,
  evaporation), more so in hot water. If the water temperatures are known, the predicted
  Stokes–Einstein ratio (T_h/μ_h)/(T_c/μ_c) can be compared (e.g. 50 °C vs 10 °C ≈ 2.7).
- Limitations: C is an optical intensity, not linear with concentration at high ink density
  (Beer–Lambert); t = 0 is a few seconds after injection (hand in view); phone auto-exposure;
  single run per condition; drop size/injection not controlled; slight camera move between
  videos (separate calibrations); 2D spreading in a thin layer, measured along a 1D strip.
- Improvements: thermometer, locked exposure and fixed lighting, gel (agarose) to suppress
  convection, replicates, calibration curve with known ink dilutions, fit D in the code.

### Still to do for Lab II
- Add the water temperatures; optionally add an effective-D fit (σ² vs t) to `diffusion.py`.
- Delete or ignore the bad early result folders.

---

## 5. Suggested figures (2-page limit)
- Lab I: Fig. 1 h(t) and v(t) for one representative bubble per fluid; Table 1 (Quantity |
  Mean | Std | Units per fluid); optionally Fig. 2 μ per bubble vs literature.
- Lab II: Fig. 1 C(t) hot vs cold; Fig. 2 C(x) hot vs cold at 10/60/120/160 s; optional
  Fig. 0 the frame with regions (can go in the Annex).
