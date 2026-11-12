*Text file for storing prompts for AI agent*


Create setup_check.py. Import NumPy, Matplotlib and OpenCV (cv2), and print their versions. Use NumPy
to create x = 0, 1, 2, 3, 4 and plot y = x squared. Label the axes, save setup_check.png and display the
plot. Also create requirements.txt listing numpy, matplotlib and opencv-python. Use the selected Python
interpreter; do not install packages or change unrelated files.


---

## Labs 1 and 2 — prompts to the AI coding agent

### 2026-11-05 — Prompt 1
*(Attached: Transport_Phenomena_Guide_2_AI_Labs.pdf, LabII_Diffusion_2026.pdf,
Transport_Phenomena_Guide_1_Setup.pdf, Lab_I_Viscosity_2026.pdf)*

These are the instructions for my labs. You have access to the GitHub repository, right?

### 2026-11-05 — Prompt 2
We will follow the second option: you write the code, and you log my prompts to you in prompts.md the same way I would for Copilot. You count as an AI coding agent.

*(Result: the AI agent wrote stokes_bubble.py and check_stokes.py for Lab 1.)*

### 2026-11-05 — Prompt 3
¿Puedes explicarme cómo está funcionando el programa? Cuando se me abre el editor de vídeo no funciona. Me pide clickear las bubbles pero hace cosas raras, no entiendo qué tengo que hacer.

*(Result: the AI agent explained the clicking workflow of stokes_bubble.py; no code changed.)*

### 2026-11-05 — Prompt 4
Veo que salta muy rápido de punto a punto y que hace zoom en algo que no debería.

*(Result: the video is 60 fps and a bubble crosses the cylinder in about 2.5 s, so jumping 150 frames per click showed each bubble only once. The AI agent replaced FRAME_STEP with STEP_SECONDS = 0.15 s, which gives 9 frames per click at 60 fps.)*

### 2026-11-05 — Prompt 5
Explain how to work with the video.

*(Result: the AI agent explained step by step how to load a video and measure a bubble with stokes_bubble.py; no code changed.)*

### 2026-11-05 — Prompt 6
Vale, haz todo esto. Tenemos glicerol, agua y aceite. Tenemos datos de masa, volumen y errores de medida de cada jeringuilla y báscula con la que medimos las cosas. La báscula es digital y la jeringuilla es analógica. Te podemos pasar los errores de medida luego y los cambiamos. Queremos hacer un programa que te deje analizar los tres fluidos y que dé la gráfica de posición frente a tiempo y también la gráfica de la velocidad lineal de manera automática y con barras de error. Necesitamos bastantes puntos para que al menos sea preciso.

*(Result: the AI agent added automatic tracking (click the bubble once, press "t"; the still background is subtracted and the bubble is found by template matching), STEP_SECONDS = 0.05 s, error bars on the position and velocity plots, error propagation including the calibration, densities from fluids.json, a comparison plot of the three fluids and `--all` to redo every saved bubble. A first version of the tracking got stuck on the cylinder's graduations; subtracting the background fixed it.)*

### 2026-11-05 — Prompt 7
Lab fluidos - densidades

Jeringuilla vacía: 3,93 g; 3,92 g; 3,95 g; 3,96 g; 3,92 g (0,01 g de error).
Volumen que hemos cogido: 2 mL. Error: 0,1 mL (cada barrita son 0,2 mL).
Con aceite: 5,88 g; 5,9; 5,93; 5,9; 5,89.
Con agua: 6,06; 6,04; 6,03; 6,04; 6,05; 6,03.
Con glicerol: 6,59; 6,58; 6,63; 6,62; 6,58.

*(Result: the AI agent stored the weighings in fluids.json and changed the density to ρ = (mean full − mean empty syringe) / 2 mL: oil 982 ± 50, water 1053 ± 53, glycerol 1332 ± 67 kg/m³. It also removed arrow-key codes typed by mistake in the terminal from the fluid name.)*

### 2026-11-05 — Prompt 8
You need to plot velocity vs time apart from terminal velocity.

*(Result: the velocity plot already existed but was saved in a separate window and file. The AI agent merged position and velocity into one figure with two panels sharing the time axis (position_velocity_vs_time.png), so v(t) is always shown under the terminal-velocity fit.)*

### 2026-11-05 — Prompt 9
And the final plot, can you make it look like an actual curve (so include a line), and for the terminal velocity include a dashed line?

*(Result: the AI agent joined the v(t) points with a line and drew the terminal velocity as a red dashed line.)*

### 2026-11-12 — Prompt 10
Could we now build a folder for the diffusion lab? We are performing the diffusion lab analysis today.

*(Result: the AI agent created the diffusion/ folder with diffusion.py, which does both analyses of the guide: relative concentration vs time, C = 1 − I_m/I_r from a measurement and a clear-water reference region, and vs position along a strip at 3 or more times, calibrated in cm. It also added `--compare` for hot vs cold plots, and check_diffusion.py. A first version of the check failed at t = 5 s because it ignored that the strip is averaged over 11 px; the check was corrected to average the exact answer over the same width.)*

### 2026-11-12 — Prompt 11
I have the measurement reference and the video in my laptop folder. We can try. Also make sure that the folder and repo structure is clear, because my teammate and I want to share it and we both want to understand it.

*(Result: the AI agent found the diffusion video in Downloads and ran the program on it with test selections; all outputs were produced. It reorganised the repository into setup/, lab1_stokes/ and lab2_diffusion/ (renamed from diffusion/), each with its own README, program, check, calibration and results, and a root README with the folder map. Video paths in fluids.json now start at the repository folder. All checks still pass.)*

### 2026-11-12 — Prompt 12
Also, it was cold and hot water. I am assuming we need another video. I will find it and let you know.

### 2026-11-12 — Prompt 13
The second video (cold water) has just been uploaded to my Downloads folder.

*(Result: the AI agent identified the first video as hot water and the new one as cold water, and copied both to videos/diffusion_hot.MP4 and videos/diffusion_cold.MP4; the videos/ folder is ignored by git.)*

### 2026-11-12 — Prompt 14
OK. Can we run it and try to obtain the diffusion graphs?

*(The AI agent asked two questions. Answers: the reference length is the Petri-dish diameter, 10 cm; yes, correct the uneven lighting by dividing by a frame of clear water taken before the drop.)*

*(Result: the AI agent added the lighting correction (a "blank" frame chosen before t = 0) and tested it with a synthetic video with uneven lighting: the error went from 0.16 to 0.004. One check (peak position at t = 25 s) failed because the top of the broad profile is flat; it was changed to the centre of the half-maximum width. The agent then chose the selections for both videos (blank frame, t = 0 after the hand leaves, measurement region 0.8 cm from the drop centre, reference region of clear water, strip through the drop, profiles at 10, 60, 120 and 160 s) and saved them, so they can be reproduced or changed. Result: the hot-water drop spreads about twice as fast as the cold one (half-maximum width 1.02 → 1.93 cm vs 1.05 → 1.53 cm between 10 and 160 s).)*

### 2026-11-12 — Prompt 15
Problema: la gráfica nos está saliendo negativa, porque estamos haciendo el cuadrado una vez que la concentración ya está expandida. Tienes que hacer que nos deje dibujar el cuadrado cuando aún la gota es pequeña, no sé si me explico, para que las gráficas, tanto de espacio como de tiempo, no tengan valores negativos de concentración.

*(Result: the AI agent found that in that run the reference box had been drawn on top of the ink (so C = 1 − I/I_r < 0 wherever the measurement was lighter than the inked reference) and the measurement box was only 1 pixel tall. The regions are now drawn on the t = 0 frame, when the drop is still small. After drawing, the program checks that each box is at least 6 px per side, that the boxes do not overlap, and that the reference box is still clear water at the latest profile time (C < 0.03); otherwise it asks to draw them again. A new option keeps the saved times and only redraws the regions. The earlier hot and cold selections pass the new checks, and all checks still pass.)*

### 2026-11-12 — Prompt 16
Está buggeado. Me pide miles de cajas.

*(Result: the AI agent found that when the checks failed, the reason was printed only in the terminal and a new window opened again, so it looked like the program kept asking for boxes with no explanation. Now everything happens in one window: after the three selections, the checks are shown in the window title (green if OK, red with the reasons if not), and the user presses Enter to accept (even with warnings) or r to draw again. It was tested with simulated clicks: a bad selection, then r, then a good selection and Enter.)*

### 2026-11-12 — Prompt 17
Me gustan los resultados de comparison vs time y comparison vs position. En general todo está bastante bien. Vamos a probar a crear una gráfica normalizada, dividiendo las curvas por el máximo, para comparar escalas.

*(Result: the AI agent added a normalised version of both comparison plots (each curve divided by its own maximum, C/C_max), saved as comparison_vs_time_normalized.png and comparison_vs_position_normalized.png next to the original ones when running `python lab2_diffusion/diffusion.py --compare`.)*

### 2026-11-12 — Prompt 18
Quiero solo incluir las carpetas nuevas. Las demás las quiero borrar.

*(Result: the AI agent deleted the two old result folders from before the region fix (01ecae06… and d843058b…) and regenerated the four comparison plots with only diffusion_hot and diffusion_cold.)*
