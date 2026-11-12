# transport-phenomena

Python programs for the UC3M Transport Phenomena laboratories (2026), written with an AI
coding agent (Claude Code in VS Code). The full prompt history is in [prompts.md](prompts.md).

## Folder structure

```
transport-phenomena/
├── README.md              this file: overview and setup
├── prompts.md             chronological prompt history (submitted with the code)
├── requirements.txt       Python packages
├── setup/                 Guide 1 installation check (setup_check.py)
├── lab1_stokes/           Lab 1 - Stokes drag, rising bubbles -> viscosity
│   ├── README.md          how to use it, method, error bars
│   ├── stokes_bubble.py   the program
│   ├── check_stokes.py    verification with known answers
│   ├── fluids.json        density weighings (Silvia's and Carmen's) and video paths
│   ├── calibration.json   saved cm/pixel factors, one per video
│   └── results/           one folder per bubble + summary.csv, viscosity_by_fluid.png
├── lab2_diffusion/        Lab 2 - ink diffusion in cold and hot water
│   ├── README.md          how to use it and method
│   ├── diffusion.py       the program (concentration vs time and vs position)
│   ├── check_diffusion.py verification with known answers
│   ├── calibration.json   saved cm/pixel factors (created on first use)
│   └── results/           one folder per video + hot vs cold comparison plots
└── videos/                your videos (NOT uploaded: ignored by git, see below)
```

Each lab folder is self-contained: its program, its check, its settings and its results.
Instructions for each lab are in its own README:
[Lab 1](lab1_stokes/README.md) · [Lab 2](lab2_diffusion/README.md).

## Setup

- Python 3.14 (`.venv`), with the packages in [requirements.txt](requirements.txt):
  `python -m pip install -r requirements.txt`
- Tested with NumPy 2.5.4, Matplotlib 3.11.2 and OpenCV 5.0.0 on macOS.
- `python setup/setup_check.py` prints the package versions and saves a test plot.
- Run every command from this repository folder (the folder that contains this README).
  Figure windows may open **behind VS Code**: click and press keys in the figure window.

## Videos

Videos are too large for GitHub and are **never committed**. Each of us keeps them on
their own computer, in a `videos/` folder inside the repository (any folder whose name
starts with `videos` or `Videos` is ignored by git, as are `.mp4`, `.mov` and `.avi` files).
Share videos with each other directly (e.g. AirDrop or Drive), not through git.

## Working together

- `git pull` before starting, commit and `git push` when you finish, so we do not overwrite
  each other's results.
- The saved selections (`measurements.json`) and calibrations are committed, so the other
  person can reproduce the results from the same video without clicking again.
