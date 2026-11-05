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
