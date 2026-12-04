# Lab II · Ink spreading in hot and cold water

## AI prompts and examples for video analysis

These prompts are based on the original project log. They were translated where needed and lightly edited for clarity. The list also includes examples based on the analysis workflow.

### 1. Checking the Python setup

Can you make a setup script that imports NumPy, Matplotlib and OpenCV, prints their versions, and plots y = x² for x from 0 to 4? Label the axes, save the plot and display it. Add the three packages to requirements.txt and use the Python interpreter I already selected.

### 2. Starting the diffusion analysis

Can we set up a folder for the diffusion lab and start building the video analysis? We’re doing that lab today.

### 3. Trying the first recording

I have the measurement reference and the video on my laptop. Can we try running the analysis on that recording?

### 4. Hot and cold recordings

We recorded hot and cold water. Do we need the other video to compare them? I’ll look for it.

### 5. Adding the cold-water video

I’ve put the second video, the cold-water one, in my Downloads folder.

### 6. Generating the diffusion plots

Can we run the analysis and see what the diffusion plots look like?

### 7. Selecting the regions earlier

The concentration plots are coming out negative because we’re drawing the box after the ink has already spread. Can you let us select the regions while the drop is still small? This is affecting both the time and position plots.

### 8. Repeated selection windows

The selection tool keeps asking me to draw more boxes. Can you fix the loop so I know when to redraw a box and when the selections are accepted?

### 9. Normalised comparisons

I like the comparison plots against time and position. Can we also make normalised versions where each curve is divided by its own maximum, so we can compare their shapes?

### 10. Keeping the current set of results

I only want to keep the new result folders. Can you remove the older ones?

### 11. Fitting the spreading rate

Can you get the full width at half maximum at each profile time, divide it by 2.355 to get the Gaussian-equivalent width, and fit squared width against time for hot and cold water? Use half the slope for the apparent spreading coefficient and include its standard error. Check how close the trend is to linear. Add units where they apply and label relative concentration as dimensionless. Then run the verification scripts.

### 12. Verification

Can you run all the check_*.py scripts and tell me the results?

### 13. Correcting the uneven lighting

Can you let me select a clear-water frame before the ink drop and use it to correct uneven lighting? Use the 10 cm dish diameter to convert pixels to centimetres.

### 14. Picking the time origin and the profile frames

Can we set time zero to the first frame where the drop is visible and the hand is out of the way? For the position plots, I want to compare the profiles at 10, 60, 120 and 160 seconds.

### 15. Calculating relative concentration

Can you calculate 1 − I/I_ref using the mean intensity in the measurement region or along the strip, with a separate clear-water region for I_ref? Save the selected regions so we can rerun both videos with the same choices.

### 16. Checking the frame rate

Can you compare the timestamps with the frame rate in the video header? If the measured mean is closer to 24 fps than 25 fps, check how much difference that makes to the time axis.

### 17. Making the comparisons easier to read

Can you label the comparison curves hot and cold, label time from the first analysed frame, and move the legend so it doesn’t cover the data?

### 18. Rerunning the analysis and checking the fit

Can you rerun both videos with the saved selections and check that the CSV and JSON results match? Also try the width calculation on a synthetic Gaussian profile where we already know the expected answer.

### 19. Aligning the GitHub repository with the submission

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
