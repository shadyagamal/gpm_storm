# Global Classification of Storm Structures Using Self-Organising Maps

## Overview

This repository contains the code and analysis developed for my thesis on the global classification of precipitation systems using satellite observations and unsupervised machine learning.

The study investigates the global diversity of storm structures using observations from the Global Precipitation Measurement (GPM) mission, with a particular focus on the Dual-frequency Precipitation Radar (DPR) onboard the GPM Core Observatory.

A custom database of storm features was constructed from GPM-DPR measurements. Self-Organising Maps (SOMs) were then trained using physically meaningful descriptors to identify recurrent storm morphologies.

The resulting clusters reveal distinct gradients in storm structure, ranging from compact and intense convective cores to large, stratiform-dominated systems. Their characteristics are compared with the established convective system classification framework proposed by Houze, including:

- Deep Convective Cores (DCC)
- Wide Convective Cores (WCC)
- Broad Stratiform Regions (BSR)

Finally, the spatial and seasonal distributions of the identified storm types are investigated across different Köppen–Geiger climate zones.

## Repository Structure
### Main directories

| Directory | Description |
|---|---|
| `CFAD/` | Analysis of vertical precipitation structure using Contoured Frequency by Altitude Diagrams. |
| `Houze/` | Comparison of SOM classifications with the convective system categories defined by Houze. |
| `Koeppen/` | Analysis of storm distributions across Köppen–Geiger climate zones. |
| `SOM/` | Self-Organising Map experiments and related analysis. |
| `SOM_Pmean_gt_1_with_random_init/` | SOM experiments using a mean precipitation threshold and random initialisation. |
| `analysis/` | Analysis and interpretation of the resulting storm classifications. |
| `df_with_bmus/` | DataFrames containing storm features and their associated Best Matching Units (BMUs). |
| `figs/` | Figures generated throughout the research. |
| `gpm_storm/` | GPM-derived storm data and related processing. |
| `old/` | Previous or deprecated versions of scripts and analyses. |
| `scripts/` | Scripts used for data processing and analysis. |
| `trained_soms/` | Saved trained SOM models. |

## Methodology

The research workflow can be divided into the following main steps:

1. **GPM-DPR observations:** Acquisition and processing of satellite precipitation radar measurements.
2. **Storm feature extraction:** Construction of a database containing physically meaningful storm descriptors.
3. **Unsupervised classification:** Training of Self-Organising Maps to identify recurring storm morphologies.
4. **Cluster interpretation:** Characterisation of the resulting SOM clusters and their physical properties.
5. **Comparison with established classifications:** Investigation of the relationship between SOM clusters and the DCC, WCC and BSR categories proposed by Houze.
6. **Climatological analysis:** Investigation of seasonal and geographical variations across Köppen–Geiger climate zones.
7. **Visualisation:** Generation of figures and diagnostics to interpret the identified storm structures.

## Background and Acknowledgements

This thesis builds upon existing work and software developed by Gionata Ghiggi, particularly the [GPM-API repository](https://github.com/ghiggi/gpm_api).

GPM-API provides Python tools for downloading, reading, processing and visualising data from the Global Precipitation Measurement mission. It served as an important foundation for working with GPM observations throughout this research.

The present repository contains the thesis-specific processing, analyses, SOM experiments and results developed on top of this existing framework.

I gratefully acknowledge Gionata for developing the GPM-API and the scientific work that made this research possible.

## Data

The study uses observations from the NASA/JAXA Global Precipitation Measurement (GPM) mission, focusing on the Dual-frequency Precipitation Radar (DPR).

Access to the satellite observations is available through the [NASA GPM data portal](https://gpm.nasa.gov/data).

The processed storm database and intermediate datasets used in this study are organised within the repository, where available.

## Software and Dependencies

The analysis was developed in Python and relies on scientific computing and data analysis libraries.

The project also builds upon [GPM-API](https://github.com/ghiggi/gpm_api), which provides the interface used to work with GPM satellite products.


## Citation and References

Relevant scientific references and software dependencies should be acknowledged when using or extending this repository.

In particular:

- GPM-API: https://github.com/ghiggi/gpm_api
- GPM mission: https://gpm.nasa.gov/
- GPM-API documentation: https://gpm-api.readthedocs.io/en/latest/

For the scientific classification framework, refer to the relevant publications by Houze.

