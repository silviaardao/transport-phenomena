# Lab 2 — Diffusion (ink spreading in water)

Program: `diffusion.py`. Run every command from the **repository folder**.

```bash
python lab2_diffusion/diffusion.py videos/diffusion_hot.MP4       # analyse one video
python lab2_diffusion/diffusion.py videos/diffusion_cold.MP4
python lab2_diffusion/diffusion.py --compare                      # hot vs cold comparison plots
python lab2_diffusion/diffusion.py --all                          # redo both videos, no clicking
python lab2_diffusion/check_diffusion.py                          # verification
```

Answer **y** to "Reuse the saved selections" to redo the plots without clicking. Answer
**n** to make your own selections:

1. **Condition**: `cold`, `hot` or `reference` (used in the plot labels).
2. **Blank**: browse the video (→/← 1 s, ↑/↓ 10 s, `.`/`,` one frame) and press **Enter** on
   a frame of clear water before the drop, with no hand in view.
3. **t = 0**: press Enter on the first frame with the drop in the water and no hand in view.
4. **Profile times**: press Enter on at least 3 frames (early, middle, late), then **q**.
5. On the last chosen frame, click two opposite corners of the **measurement region**
   (where the ink arrives), two corners of a **reference region** of clear water that the
   ink never reaches, and both ends of a **strip** crossing the ink (its middle on the
   drop: x = 0 is the middle of the strip).
6. **Calibration**: click both ends of a known length (the Petri-dish diameter) and type
   it in cm. Saved in `lab2_diffusion/calibration.json`.

## Our experiment (12 Nov 2026)

| | `videos/diffusion_hot.MP4` | `videos/diffusion_cold.MP4` |
|---|---|---|
| Length | 170 s, 24 fps, 576×1024 | 302 s, 24 fps, 576×1024 |
| Blank frame | 20 | 8 |
| t = 0 (first frame without the hand) | frame 196 (8.2 s) | frame 184 (7.7 s) |
| Calibration: dish outer diameter 10 cm | 393 px → 0.0254 cm/px | 392 px → 0.0255 cm/px |
| Measurement region | 9×9 px, 0.8 cm right of the drop centre | same |
| Profile times | 10, 60, 120, 160 s | same |

The camera moved slightly between the videos, so each has its own calibration. The same
distance and the same times are used in both so they can be compared directly.

Results (`--compare`):
- At 0.8 cm from the centre, C reaches a plateau of ≈0.28 after about 80 s in hot water. In
  cold water it reaches only 0.14, after about 125 s, and then decreases as the ink spreads further.
- Width of the profile where C is above half its maximum (FWHM), from t = 10 s to 160 s:
  hot 1.06 → 1.98 cm, cold 1.07 → 1.54 cm. The hot drop spreads about twice as fast.
- Effective diffusivity from σ² = σ0² + 2Dt (σ = FWHM/2.355, 16 times every 10 s):
  hot (1.44 ± 0.10)×10⁻³ cm²/s, cold (0.68 ± 0.04)×10⁻³ cm²/s. σ² grows slower than
  linearly in both (fast early spreading that slows down), so this is not pure diffusion.

## Method
- Intensity: grayscale value (0–255).
- **Uneven lighting correction**: every pixel is first divided by the same pixel in the
  blank frame (clear water, before the drop). Without ink, every pixel of the dish is then
  1, even where the light is weaker. Without this step, our videos showed C ≈ 0.08 where
  there was no ink, and C ≈ −0.2 near the dish wall.
- Concentration vs time: every `STEP_SECONDS` (1 s), `C(t) = 1 − I_m(t)/I_r(t)` with I_m the
  mean of the measurement region and I_r the mean of the reference region in the same
  frame. Dividing by the reference cancels changes of the overall lighting (e.g. the
  phone's auto-exposure).
- Concentration vs position: along the strip, one sample per pixel, averaged across its
  width (2·`STRIP_HALF_WIDTH_PX`+1 = 11 px); `C(x) = 1 − I(x)/I_r`, x = pixels · s in cm.
- C is an intensity-based relative measure, not a concentration in mol/L. No uncertainty
  propagation is required for this lab.
- t = 0 is the first frame without the hand in view, a few seconds after the drop was
  added (the hand hides the dish during the injection).

## Output: `lab2_diffusion/results/<video>/`
- `measurements.json` (selections), `selections.png` (regions and strip drawn on the frame).
- `concentration_vs_time.csv` / `.png`, `concentration_vs_position.csv` / `.png`.
- `width_vs_time.csv` / `.png` and `diffusion_fit.json` (effective D with its standard error).
- `lab2_diffusion/results/comparison_vs_time.png`, `comparison_vs_position.png` (also
  `_normalized`) and `comparison_width_vs_time.png` (`--compare`).

## Verification
`python lab2_diffusion/check_diffusion.py` checks the guide's case (I_m = 80, I_r = 100 →
C = 0.20) and 5 cm / 250 px = 0.020 cm/px. It also makes a synthetic video of a spot
spreading as a 2D Gaussian with known concentration. The lighting is uneven (30 % darker
on one side) and changes over time, and there are clear-water frames before the drop.
The program recovers C(t) within 0.004 (without the lighting correction the error would be
0.16), the three C(x) profiles within 0.015, the peak centre at x = 0 and the profile width
within one pixel. All checks pass.
