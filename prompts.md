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
