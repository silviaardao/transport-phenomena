# Lab I · Rising bubbles and Stokes viscosity

## AI prompts and examples for video analysis

These prompts are based on the original project log. They were translated where needed and lightly edited for clarity. The list also includes examples based on the analysis workflow.

### 1. Checking the Python setup

Can you make a setup script that imports NumPy, Matplotlib and OpenCV, prints their versions, and plots y = x² for x from 0 to 4? Label the axes, save the plot and display it. Add the three packages to requirements.txt and use the Python interpreter I already selected.

### 2. Initial Python tool

Let’s go with the option where you write the Python code for analysing the bubble videos.

### 3. Clicking on bubbles

Can you explain how the program works? When the video window opens, it asks me to click on the bubbles, but it does things I don’t expect. What should I click, and in what order?

### 4. Frame navigation

The video jumps too far between clicks and zooms in on the wrong thing. Can you fix that so I can follow the same bubble from one frame to the next?

### 5. How to use the video

Can you walk me through how to use the program with one of our videos?

### 6. Three liquids and error bars

We have glycerol, water and oil, plus the mass and volume measurements from the balance and syringe. We can update the measurement uncertainties later. Can you make the program work for all three liquids and generate position and velocity plots with error bars? We need enough points to follow each bubble properly.

### 7. Syringe measurements

Here are the measurements for the density calculation. The empty syringe weighed 3.93, 3.92, 3.95, 3.96 and 3.92 g. The balance uncertainty is 0.01 g. We used 2 mL with an uncertainty of 0.1 mL, since the syringe marks are 0.2 mL apart. The full-syringe readings in grams are:

- Oil: 5.88, 5.90, 5.93, 5.90, 5.89
- Water: 6.06, 6.04, 6.03, 6.04, 6.05, 6.03
- Glycerol: 6.59, 6.58, 6.63, 6.62, 6.58

### 8. Velocity over time

Can you plot how the velocity changes over time as well as showing the terminal velocity?

### 9. Plot styling

Can you connect the velocity points with a line and use a dashed line for the terminal velocity?

### 10. Uncertainty and frame timing

For oil, the overall viscosity uncertainty is 15%, but the radius term alone gives 17%. Can you check whether the radius uses a standard deviation or a standard error, and whether the velocity uncertainty already includes calibration? Count each source once. Also, check the frame timing with ffprobe, especially for variable frame rates, and recalculate terminal velocity and viscosity if the time base changes. Can you check why the uncertainty for one glycerol bubble is larger than its viscosity estimate? Look at the radius clicks and the fit range. If any additional bubbles were measured, include them in the analysis and calculate the mean and standard deviation by fluid. As optional outputs, add the Schiller–Naumann estimate and the water-normalised density to the results CSV.

### 11. Glycerol and the zero click

That video is glycerol. For Carmen’s bubble, drop the radius click that gave zero.

### 12. Which videos to use

Let’s use just three videos, one for each liquid, without separating them by who recorded them. The files are oil, water and glycerol.mp4 in the Biotransport Labs folder.

### 13. Checking questionable measurements

Can you check whether we picked the wrong points for some of the bubbles? I’m especially unsure about the measurements from the water video.

### 14. Starting over with the new videos

I’ve added a folder called qide videos with recordings that look better. Can you tell me what steps to follow to recalculate the bubble measurements?

### 15. Measuring the new recordings

Which script should I open to measure the new videos? I don’t remember what we have or how to start the measurements.

### 16. Automatic measurements and crop boundaries

Please leave out the old automatic measurements. A lot of the measured widths touch the edge of the crop, so I don’t trust them. The new 4K videos are in the qide videos folder.

### 17. Manual tracking and real timestamps

I’ll measure the bubbles by clicking through the MOV files myself. Please use the actual timestamp for each frame. The glycerol video alternates between 16.7 and 33.3 ms, while water and oil are steady at about 60 fps. Check that OpenCV opens the 4K HEVC videos with the correct rotation. I’ll measure the scale on the cylinders and send it separately.

### 18. Radius, scale and exclusions

Use half the vertical diameter for the radius. I’ll click the top and bottom because the cylinder stretches the image horizontally. For calibration, let me click two long marks and enter the number of intervals between them. The spacings are 1.0 cm for water, 1.7 cm for glycerol and a provisional 1.5 cm for oil. Use the balance resolution and half a division for the analogue readings. Use 0.01 g for the balance, 0.1 mL for the syringe and 0.05 cm for the ruler. At this stage, use 0.05 cm per interval for water and glycerol and a provisional 0.15 cm for oil. Treat the scale uncertainty as shared across bubbles and show me how it propagates. Calculate Reynolds numbers and keep any wall-effect calculation separate from the Stokes estimate. If a bubble is excluded, record the reason. I’ll assess click variability by marking the same edge several times. Please run check_stokes.py and tell me how to start measuring.

### 19. Click repeatability

Can you add a mode where I click the same bubble edge ten times on one frame and get the standard deviation? I want to use that to choose POSITION_ERROR_PX.

### 20. Updating the oil calibration

I measured the 1.5 cm spacing for the oil video with a millimetre ruler. Set mark_spacing_err_cm to 0.05 in fluids.json, remove the provisional note and check that --all uses the updated value from the configuration. Then rerun it with the same clicks.

### 21. Verification

Can you run all the check_*.py scripts and tell me the results?

### 22. Keeping the clicks and timestamps together

Can you save the frame, its actual timestamp and the coordinates for each click so we can reproduce the height–time curve from the saved measurements?

### 23. Fitting the terminal speed

Can you fit a straight line to the part of the height–time curve where the bubble speed is roughly constant? Use the slope as the terminal speed and show which points went into the fit.

### 24. Checking the selected points

Can you make it possible to leave out a position point or a radius frame if it belongs to a different bubble? Keep the original clicks and log the reason so we can see exactly what changed.

### 25. Combining the uncertainty terms

For each fluid, can you show the spread between bubbles separately from the shared density and calibration uncertainty? Then combine them in quadrature for the value in the summary table.

### 26. Checking the timing with a synthetic video

Can you test the tracking code on a synthetic video with uneven frame intervals and a known speed? I want to check that the fitted speed comes back correctly and that jumping to a saved frame shows the same image.

### 27. Aligning the GitHub repository with the submission

```text
Alinea mi repositorio de GitHub con las entregas de Lab1 y Lab2.
URL del repo: <PEGA LA URL; si no existe, créalo privado con gh>

Fuente de verdad: lab1_stokes.zip y lab2_diffusion.zip, dentro de las carpetas
"Lab1_Silvia..." y "Lab2_Silvia...". No modifiques los ZIP ni los PDF.

1. Antes de nada, añade este prompt al final de lab1_prompts.md y lab2_prompts.md.
2. Clona el repo en una carpeta temporal nueva.
3. Haz que lab1_stokes/ y lab2_diffusion/ del repo sean idénticas al contenido
   de cada ZIP (elimina del repo los archivos sobrantes dentro de esas dos carpetas).
4. Copia lab1_prompts.md y lab2_prompts.md a la raíz del repo.
5. No subas vídeos, entornos virtuales ni __pycache__. Revisa que .gitignore no
   excluya ningún archivo de los ZIP (json, csv).
6. Enséñame git status y espera mi OK. Después haz commit y push.
7. Verifica: clona de nuevo desde GitHub en otra carpeta, descomprime los ZIP
   aparte y ejecuta diff -r entre cada carpeta y su ZIP, y cmp con los prompts.
   Muéstrame la salida y el hash del último commit.
```
