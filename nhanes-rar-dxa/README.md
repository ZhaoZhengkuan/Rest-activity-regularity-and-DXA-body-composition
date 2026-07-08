# Rest–Activity Rhythm and DXA Body Composition (NHANES)

Analysis and figure code for a cross-sectional study of objectively measured rest–activity
rhythm (RAR) metrics and dual-energy X-ray absorptiometry (DXA) measures of body composition
and bone mineral density in US adults, using the National Health and Nutrition Examination
Survey (NHANES 2011–2014).

This repository contains **code only**. It ships **no participant data and no derived data
tables** — every figure and result is regenerated locally from public NHANES files that you
download yourself.

## What the code does
- Computes five nonparametric RAR metrics (IS, IV, RA, M10, L5) from hourly wrist-accelerometry
  (MIMS) data, using the canonical van Someren normalization with bounded interdaily stability.
- Builds the analytic samples (whole-body DXA body composition, ages 20–59; femur/spine BMD,
  2013–2014, ages ≥40).
- Fits survey-weighted linear models with Taylor-series linearization (NHANES stratification and
  PSU clustering) across a four-model adjustment hierarchy culminating in adjustment for total
  activity (Model 4).
- Applies Benjamini–Hochberg FDR control within each outcome family.
- Runs prespecified sex-stratified, interaction, and sensitivity analyses.
- Writes all results as CSVs into `results/`.
- Regenerates every manuscript figure from those CSVs (`make_figures.py`), including
  editable-text SVG and PDF vector output.

## Repository layout
```
.
├── src/c3_nhanes_rar_dxa/     # analysis package
│   ├── rar.py                 # nonparametric RAR metrics (bounded IS, M10/L5, IV, RA)
│   ├── dxa.py                 # DXA body-composition & BMD derivations
│   ├── survey.py              # survey-weighted OLS w/ Taylor linearization + BH-FDR
│   ├── io.py                  # NHANES .XPT loading / merging
│   └── pipeline.py            # end-to-end analysis driver (writes results/)
├── make_figures.py            # regenerates Figures 1–5 and S1 from results/
├── requirements.txt
├── LICENSE
├── data/raw/                  # <- put downloaded NHANES .XPT files here (git-ignored)
└── figures/                   # <- rendered figures land here (git-ignored)
```

## Data availability
This analysis uses publicly available NHANES 2011–2012 and 2013–2014 data from the US National
Center for Health Statistics (https://www.cdc.gov/nchs/nhanes/). Download the relevant
accelerometry, DXA, demographic, and questionnaire `.XPT` files and place them in `data/raw/`.
No individual-level data are included in or redistributed by this repository.

## Installation
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

**1. Reproduce the analysis from raw NHANES files** (writes result tables to `results/`):
```python
from c3_nhanes_rar_dxa.pipeline import PipelinePaths, run_pipeline
paths = PipelinePaths(project_root=".", nhanes_root="data/raw", output_root="results")
run_pipeline(paths)
```

**2. Regenerate all figures from the result tables:**
```bash
python make_figures.py --results results --out figures
```
Each figure is written as 600-dpi TIFF (LZW), 300-dpi PNG, and editable-text SVG and PDF.

## Statistical notes
- NHANES MEC examination weights are used (two-year weights halved for the pooled 2011–2014
  body-composition analyses; undivided two-year weights for the single-cycle BMD analyses).
- Variance is estimated by Taylor-series linearization; degrees of freedom are the number of
  PSUs minus the number of strata.
- Exposures and outcomes are z-standardized; coefficients are SD-per-SD.
- Multiplicity is controlled by Benjamini–Hochberg FDR within each outcome family (15 tests each
  for body composition and BMD).

## Citation
If you use this code, please cite the associated article once published. A permanent archive
(e.g. a Zenodo DOI) can be linked here on acceptance.

## License
MIT (see `LICENSE`).
