# Global Classification of Storm Structures Using Self-Organising Maps

## Overview

This repository contains the code, data-processing workflows, and analysis associated with my thesis on the **global classification of precipitation systems using satellite observations and unsupervised machine learning**.

The study uses observations from the Global Precipitation Measurement (GPM) mission, specifically the Dual-frequency Precipitation Radar (DPR) onboard the GPM Core Observatory, to investigate the global diversity of storm structures.

A custom database of storm features was constructed from GPM-DPR measurements. Self-Organising Maps (SOMs) were then applied as an unsupervised learning technique to identify recurrent storm morphologies based on physically meaningful descriptors.

The resulting classifications reveal gradients in storm structure, ranging from compact and intense convective cores to large, stratiform-dominated systems. The identified clusters show correspondence with established convective system categories described by Houze:

- **Deep Convective Cores (DCC)**
- **Wide Convective Cores (WCC)**
- **Broad Stratiform Regions (BSR)**

The spatial and temporal distributions of the identified storm types are further investigated across seasons and Köppen–Geiger climate zones.

## Repository Structure

### Directory descriptions

| Directory | Description |
|---|---|
| `CFAD/` | Contoured Frequency by Altitude Diagrams (CFADs) used to investigate the vertical structure of precipitation systems. |
| `Houze/` | Analysis related to the classification of convective systems following Houze's framework (DCC, WCC, BSR). |
| `Koeppen/` | Analysis of storm distributions across Köppen–Geiger climate zones. |
| `SOM/` | Self-Organising Map implementation, training, and related analyses. |
| `SOM_Pmean_gt_1_with_random_init/` | SOM experiments using a precipitation mean threshold and random initialisation. |
| `analysis/` | Analysis of the resulting storm classifications and their distributions. |
| `df_with_bmus/` | DataFrames containing storm features and their associated Best Matching Units (BMUs). |
| `figs/` | Figures generated throughout the analysis. |
| `gpm_storm/` | Processing and analysis of GPM-derived storm data. |
| `old/` | Previous versions of scripts and archived analyses. |
| `scripts/` | General scripts used for data processing and analysis. |
| `trained_soms/` | Saved trained Self-Organising Map models. |

## Methodology

The main workflow of the study consists of the following steps:

1. **GPM-DPR data processing:** Extraction and processing of storm observations from GPM-DPR measurements.
2. **Storm feature database:** Construction of a database containing physically meaningful descriptors of individual storm structures.
3. **SOM training:** Application of Self-Organising Maps to identify recurrent patterns in the storm feature space.
4. **Storm classification:** Identification and interpretation of the resulting SOM clusters.
5. **Comparison with Houze classification:** Investigation of the correspondence between SOM-derived clusters and established convective system categories.
6. **Climatological analysis:** Examination of the spatial and seasonal distribution of storm types across Köppen–Geiger climate zones.
7. **Visualisation:** Generation of figures and diagnostics to interpret the resulting storm classifications.

## Data

The analysis is based on observations from the **Global Precipitation Measurement (GPM) mission**, focusing on the Dual-frequency Precipitation Radar (DPR) onboard the GPM Core Observatory.

The GPM-DPR provides vertical precipitation reflectivity profiles, enabling the investigation of the vertical and horizontal structure of precipitation systems.

The storm feature database used in this study was constructed from these satellite observations.

Please note that the original GPM data are not necessarily included in this repository. Refer to the official [NASA GPM data portal](https://gpm.nasa.gov/data) for access to the satellite observations.


## Reproducibility

The repository contains the scripts, intermediate datasets, trained SOM models, and figures used throughout the thesis.

For reproducibility, the general workflow is:

1. Prepare the required GPM-DPR input data.
2. Run the storm feature extraction and database construction scripts.
3. Load or train the Self-Organising Maps.
4. Assign storm observations to their corresponding Best Matching Units (BMUs).
5. Perform the classification, climatological analysis, and visualisation.

The exact execution order and configuration depend on the individual scripts.

## Scientific Context

This work builds on established research into the structure and organisation of precipitation systems, particularly the classification framework developed by Houze.

By combining satellite-based precipitation observations with unsupervised machine learning, the study aims to provide a complementary perspective on the global diversity of storm structures.

## Acknowledgements

This work uses data from the NASA/JAXA Global Precipitation Measurement (GPM) mission and builds upon the scientific contributions of researchers working on precipitation systems, satellite remote sensing, and unsupervised machine learning.
