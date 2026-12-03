# 3D Linear Track Reconstruction with Hough Transform, SVD, and Numba

Jonas François  
University of Strasbourg — 2025–2026

## Overview
Event-by-event reconstruction of 3D linear hit tracks and identification of nearly parallel track pairs from detector hit coordinates stored in HDF5 files.
The pipeline combines angle-discretized Hough projections, Numba-accelerated clustering under resolution-derived uncertainties, singular value decomposition (SVD) linearity filtering with leave-one-out refinement, and directional cosine checks.

## Features
- Event-level HDF5 hit slicing and multiplicity filtering (`n_hits <= 100`)
- Discretized angular Hough projections (`theta` and `phi`) with uncertainty bounds propagated from detector spatial resolutions (`sigma_x`, `sigma_y`, `sigma_z`)
- Native code compilation via `@njit(cache=True)` for sorting and hit-clustering loops
- SVD principal-component linearity filtering (`lambda`) with leave-one-out outlier rejection on multi-hit clusters
- Overlap deduplication across candidate tracks and detection of nearly parallel track pairs (`cos_alpha_min`)
- Acquisition window calculation, event rate estimation, and text summary export (`resultats_analyse.txt`)

## Implementation
The analysis pipeline is implemented in Python using `numpy`, `numba`, `h5py`, and `tqdm`.
Resolution tolerances, angular step sizes, linearity thresholds, minimum inter-plane spacing (`dz_min`), and parallelism thresholds can be adjusted directly in the script configuration. Input HDF5 datasets and generated output files are kept local and excluded from version control.

## Context
Developed in the context of research and internship work in subatomic/particle physics at the University of Strasbourg (2025–2026).
This repository is intended as a portfolio and code-structure reference rather than a data release. The reconstruction workflow and numerical implementation may be extended further, notably through refined track-fitting models, vectorized or compiled SVD/clustering stages, and automated test cases on synthetic benchmarks.

## Acknowledgements
I would like to express my gratitude to João Pedro Athayde Marcondes de André and Eric Baussan for their supervision and guidance throughout this work.
I also acknowledge the Neutrino Research Group of the Department of Research in Subatomic Physics (DRS), Institut Pluridisciplinaire Hubert Curien (IPHC), CNRS and University of Strasbourg, for providing the scientific environment in which this work was carried out.

## Author
Jonas François  
University of Strasbourg
