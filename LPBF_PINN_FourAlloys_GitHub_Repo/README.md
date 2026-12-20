# Multi-Alloy LPBF Physics-Informed Neural Networks (PINN) Benchmark

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![CPU-Only](https://img.shields.io/badge/Hardware-CPU--Only%20NumPy-orange.svg)](#)


> **Physics-Informed Neural Networks for Multi-Alloy Melt-Pool Width and Depth Prediction in Laser Powder Bed Fusion**  
> Alloys: **Ti-6Al-4V, SS316L, IN718, and IN625**

## Key Results
- **3-D Moving-Frame FDM Verification**: Agrees with the exact analytical `erfc` conduction solution within **0.09%–0.32%** across all four alloys, with grid sensitivity **≤ 0.5%** (width) and **≤ 0.4%** (depth) between 12 µm and 8 µm cells.
- **Single-Parameter Calibration (69 Published Tracks, 6 DOIs)**: Reproduces SS316L conduction tracks within **4.6% W / 7.5% D MAPE** and independent IN625 depth within **6.9% MAPE**, while quantifying a **−47.6% depth bias** across 12 deep keyhole tracks ($D/W > 0.75$).
- **Compact Hybrid PINN (2,273 Parameters, Pure NumPy Analytical Backprop)**: Reproduces 8 µm FDM melt-pool width and depth across 16 measured cases with **2.10% mean $|\Delta W|$** and **1.41% mean $|\Delta D|$** (relative $L^2$ field error 0.038–0.224).
- **Dimensionless Error Scaling**: Relative $L^2$ field error correlates strongly with source amplitude $B_0$ (**Spearman $\rho = 0.74$**) and moderately with Péclet number $Pe$ (**Spearman $\rho = 0.50$**).

## Repository Structure
```text
LPBF_PINN_FourAlloys_GitHub_Repo/
├── README.md
├── LICENSE
├── requirements.txt
├── notebooks/
│   └── PINN_LPBF_Ti64_SS316L_IN718_IN625_Extended.ipynb   # Self-contained, pre-executed
├── src/
│   └── lpbf_pinn_pipeline.py                              # Standalone CPU-only Python pipeline
├── data/                                                  # 9 verified CSV tables
├── tables/                                                # 9 publication-ready LaTeX tables
├── figures/                                               # 300-DPI PNG & vector PDF figures + Graphical Abstract + Video stills
├── animations/                                            # 5 simulation animations (MP4 H.264 + GIF)
```

## Quick Start
```bash
pip install -r requirements.txt
python3 src/lpbf_pinn_pipeline.py
jupyter notebook notebooks/PINN_LPBF_Ti64_SS316L_IN718_IN625_Extended.ipynb
```

## Animations Included
1. `Video_1_Pool_Formation_4Alloys.mp4` (.gif): Transient 3-D FDM melt-pool start-up across Ti-6Al-4V, SS316L, IN718, and IN625.
2. `Video_2_PINN_vs_FDM_16Cases_Sweep.mp4` (.gif): 16-case FDM vs. PINN top-view and cross-section comparison with experimental overlays.
3. `Video_3_PINN_3D_MeltPool_Rotation.mp4` (.gif): 360° rotating 3-D $\theta = 1$ liquidus melt-pool surfaces.
4. `Video_4_Dimensionless_Pe_B0_Regime_Sweep.mp4` (.gif): Ordered $B_0$ sweep illustrating $L^2$ field error scaling and width parity.
5. `Video_5_CrossAlloy_Process_Window_Map.mp4` (.gif): Linear energy density ($P/v$) sweep across the conduction-to-keyhole boundary ($D/W = 0.75$).

## Maintainer
Maintained by **kunaldewangan19**, Department of Mechanical Engineering, National Institute of Technology Raipur, India.
