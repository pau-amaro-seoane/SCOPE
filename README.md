# SCOPE: Stellar Collision Outcome Predictor and Estimator

A machine learning framework for predicting outcomes of stellar collisions using Random Forest classification and regression. 

The repository contains a comprehensive machine learning framework designed to predict the outcomes of stellar collisions with high accuracy. Built on scikit-learn, the system employs an ensemble approach combining:

1. **Random Forest Classification** (300 trees) to predict:
   - Binary collision outcomes (1 remnant = merger, 2 remnants = fly-by)
   - Class probabilities for statistical analysis

2. **Configurable Regression** (Random Forest or Gradient Boosting) to predict:
   - Final remnant masses (M₁, M₂)
   - Unbound mass lost during collision (M_lost)
   - Mass conservation through physics-informed postprocessing

### Context

Stellar collisions are fundamental astrophysical processes that:
- Drive evolution in dense stellar environments (nuclear star clusters, globular clusters)
- Produce exotic objects 
- Contribute to gas reservoirs for AGN feeding
- May produce observable electromagnetic transients

Traditional hydrodynamic simulations (e.g., SPH) are computationally expensive (hours to days per simulation). This ML framework achieves comparable accuracy in milliseconds, enabling:

- Implementation into other codes, like a stellar-dynamics one to treat collisions more realistically
- Real-time analysis for transient follow-up (this will be addressed in the future, or not)

### Comparison to traditional SPH

| Method               | Speed       | Accuracy (R²) | Physics Constraints |
|----------------------|-------------|---------------|----------------------|
| SPH Simulation       | ~24 hrs     | 1.0           | Full                 |
| This ML Framework    | ~10 ms      | 0.97-0.98     | Enforced postprocessing |


### Validation approach

The framework employs:
1. **Stratified sampling**: Preserves outcome class ratios
2. **Physical sanity checks**:
   - Energy conservation bounds
   - Angular momentum consistency
3. **Out-of-sample testing**:
   - Trained on 13k simulations
   - Validated on 3k held-out collisions
   - Cross-validated across mass ratio regimes

### Extension potential (future work)

The modular design supports:
- Adding new physics modules (e.g., stellar evolution tracks)
- Incorporating other ML architectures (Graph NNs for SPH data)
- Connecting to observational pipelines (e.g., ZTF, LSST alert streams)

This framework bridges the gap between computationally expensive hydrodynamic simulations and the need for rapid, accurate predictions in time-domain astrophysics and galactic dynamics research.

## Overview

A machine learning tool for predicting stellar collision outcomes using Random Forest classification and configurable regression (Random Forest or Gradient Boosting). The model predicts:

- Number of remnants (1 or 2)
- Final masses of remnants  
- Unbound mass lost during collision

## Installation

### Requirements
- Python 3.6+
- Required packages:
  ```
  numpy>=1.21.0
  pandas>=1.3.0
  scikit-learn>=1.0.0
  matplotlib>=3.5.0
  seaborn>=0.11.0
  ```
- LaTeX (optional, for plot text rendering)

### Setup
```bash
python -m venv stellar-env
source stellar-env/bin/activate  # Linux/Mac
stellar-env\Scripts\activate     # Windows
pip install -r requirements.txt
```

## Usage

### Training Mode
```bash
python stellar_collision.py --train --datafile <path> [options]
```

**Options**:
- `--regressor_type`: `random_forest` (default) or `gradient_boosting`
- `--font`: Base font size for plots (default: 11)

### Prediction Mode
```bash
python stellar_collision.py --predict --m1 <mass> --m2 <mass> --b <param> (--vrel_kms <vel> or --vrel_vsun <vel>)
```

**Velocity Units**:
- `--vrel_kms`: Velocity in km/s
- `--vrel_vsun`: Velocity in solar escape units (436.5 km/s = 1.0)

## Data Format

Training data should be a whitespace-separated file with header:
```
# Columns:
# Coll_id Mini1 Mini2 Vrel_inf ImpParam Mfin1 Mfin2 Nstar dM dE dL dTheta
2 1.000 1.000 0.200 0.000 0.000 1.840 1 0.080 1.000 1.000 0.000
```

## Model Details

### Classification
- **Algorithm**: Random Forest (300 trees)
- **Features**:
  - Initial masses (Mini1, Mini2)
  - Relative velocity (Vrel_inf)
  - Impact parameter (ImpParam)
- **Output**: Remnant count (1 or 2) with probabilities

### Regression
**Options**:
1. **Random Forest** (default):
   - 300 trees
   - Mean squared error splitting

2. **Gradient Boosting**:
   - 500 trees  
   - Huber loss (δ=1.0)
   - Learning rate 0.1

## Output Examples

### Training Output
```
Classification Accuracy: 0.9628
Mass Loss Prediction R^2: 0.9783
Model saved to stellar_collision_model.pkl
```

### Prediction Output
```
============================================
STELLAR COLLISION PREDICTION RESULTS
============================================
Primary mass (m1):        2.000 M☉
Secondary mass (m2):      1.500 M☉  
Relative velocity:        600.0 km/s
Impact parameter (b):     0.200

OUTCOME:
Remnants:                 1 remnant with mass 3.217 M☉
Mass lost:                0.283 M☉ (8.09% of total)
Probability (1 remnant):  96.72%
Probability (2 remnants): 3.28%
============================================
```

## Visualization

The script generates:
1. `feature_importance.pdf`: Relative importance of input parameters
2. `confusion_matrix.pdf`: Classification performance

## Troubleshooting

**Common Issues**:
1. **LaTeX errors**: Set `rcParams['text.usetex'] = False` in code
2. **File not found**: Verify data file path exists
3. **Memory errors**: Reduce tree count or dataset size

## Citation

If you use this software in your research, please cite:

```bibtex
@software{stellar_collision_predictor,
  author = {Amaro-Seoane, Pau},
  title = {Stellar Collision Outcome Predictor},
  year = {2025},
  publisher = {blablabla},
  journal = {GitHub repository}
}
```

## License

BSD 3-Clause License

Copyright (c) 2023, Pau Amaro Seoane  
All rights reserved.

## References
1. Amaro Seoane (2025) to be submitted
2. <a href="https://scikit-learn.org/stable/index.html">scikit-learn documentation</a>
3. <a href="https://ui.adsabs.harvard.edu/abs/2005MNRAS.358.1133F/abstract">"A comprehensive set of simulations of high-velocity collisions between main-sequence stars ", Freitag and Benz 2005</a>
4. <a href="https://astro-gr.org/stellar-collisions/">MODEST Working Group on Stellar collisions</a>
