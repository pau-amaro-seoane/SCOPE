# SCOPE: Stellar Collision Outcome Predictor and Estimator

## Overview

SCOPE is a machine learning framework for predicting outcomes of stellar collisions, including:
- Number of remnants (1 or 2 stars)
- Mass loss during collision
- Final system parameters

The toolkit consists of three specialized components:

| Component | Purpose | Key Features |
|-----------|---------|--------------|
| `scope_core.py` | Core ML pipeline | Training/prediction, model serialization, feature engineering |
| `scope_eval.py` | Model evaluation | Diagnostic plots, performance metrics, threshold analysis |
| `scope_test_pred.py` | Case testing | Extreme/regular case validation |

## Features

### Enhanced evaluation capabilities
- **Advanced feature engineering support**:
  - Physics-based features (total mass, mass ratio, energies)
  - Polynomial feature expansion
  - Combined physics+polynomial features
- **Comprehensive model diagnostics**:
  - ROC curves with optimal threshold analysis
  - Youden's J statistic threshold evaluation
  - Residual analysis plots
- **Visualizations**:
  - LaTeX typesetting for all mathematical expressions
  - Configurable font sizes and styles

## Installation

```bash
git clone https://github.com/pau-amaro-seoane/SCOPE.git
cd SCOPE
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Requirements:
- Python 3.8+
- numpy, pandas, scikit-learn>=1.0
- matplotlib, seaborn
- LaTeX (for publication-quality plots)

## Usage

### 1. Core functionality (`scope_core.py`)

**Train a new model:**
```bash
python scope_core.py --train --datafile ./data/summary.txt   \
    [--feature_engineering none|physics|polynomial|combined] \
    [--regressor_type random_forest|gradient_boosting]       \
    [--prediction_thres {0p5,youden,optimal}]                \
    [--font FONT]
```

   Note that the `summary.txt` datafile is a requirement to train SCOPE. 
   This is the summary file from the 16,000 SPH simulations of
   https://ui.adsabs.harvard.edu/abs/2005MNRAS.358.1133F/abstract


**Make predictions:**
```bash
python scope_core.py --predict --m1 1.5 --m2 2.0 --vrel_kms 500 --b 0.3
```

### 2. Model evaluation (`scope_eval.py`)

Generate comprehensive evaluation plots:
```bash
python scope_eval.py --data ./data/summary.txt \
    --model stellar_collision_model.pkl \
    --output results/
```

**Output includes:**
- `mass_loss_comparison.pdf` - Predicted vs true mass loss with RMSE/R²
- `confusion_matrix.pdf` - Standard classification performance
- `optimal_confusion_matrix.pdf` - Using ROC-optimized threshold
- `youden_confusion_matrix.pdf` - Using Youden's J statistic threshold  
- `roc_curve.pdf` - With AUC score and threshold markers
- `residuals_plot.pdf` - Regression error analysis
- `feature_importance.pdf` - Top influential parameters

### 3. Case testing (`scope_test_pred.py`)

Test specific scenarios:
```bash
python scope_test_pred.py --case extreme --model stellar_collision_model.pkl
```

**Available test modes:**
- `--case extreme`: High-velocity/low-impact cases
- `--case normal`: Typical collision scenarios
- `--custom`: Specify custom parameters

## Data format

Input data should contain these columns:
```
Coll_id, Mini1, Mini2, Vrel_inf, ImpParam, Mfin1, Mfin2, Nstar, dM, dE, dL, dTheta
```

## Methodology

### Machine Learning Approach
- **Classifier**: Random Forest (300 trees) for remnant prediction
- **Regressor**: Gradient Boosting (500 trees) for mass loss
- **Feature Engineering**:
  - Base features: Initial masses (m₁, m₂), relative velocity (v∞), impact parameter (b)
  - Physics features: Total mass, mass ratio, kinetic/binding energies
  - Polynomial features: Quadratic terms and interactions

### Physical units
- Masses: Solar masses (Msun)
- Velocities: km/s or v_esc(Sun) units (436.5 km/s)
- Impact parameter: Normalized [0-1]

## Examples

### Training Output
```text
Training model...
Accuracy: 0.9427
R² Score: 0.8813
Model saved to stellar_collision_model.pkl
```

### Evaluation Output
```text
Generating evaluation plots...
- ROC AUC: 0.9812
- Optimal threshold: 0.42 (FPR=0.08, TPR=0.95)
- Mass loss RMSE: 0.0234
Plots saved to results/ directory
```

## License

If you use this software for your research, please cite:

1. Freitag, Marc ; Benz, Willy: "A comprehensive set of simulations of high-velocity collisions between main-sequence stars", MNRAS Volume 358, Issue 4, pp. 1133-1158, 2005
```
@ARTICLE{2005MNRAS.358.1133F,
       author = {{Freitag}, Marc and {Benz}, Willy},
        title = "{A comprehensive set of simulations of high-velocity collisions between main-sequence stars}",
      journal = {\mnras},
     keywords = {hydrodynamics, methods: numerical, stars: interiors, Galaxy: centre, galaxies: nuclei, galaxies: star clusters, Astrophysics},
         year = 2005,
        month = apr,
       volume = {358},
       number = {4},
        pages = {1133-1158},
          doi = {10.1111/j.1365-2966.2005.08770.x},
archivePrefix = {arXiv},
       eprint = {astro-ph/0403621},
 primaryClass = {astro-ph},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2005MNRAS.358.1133F},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}
```
2. Pedregosa et al.: "Scikit-learn: Machine Learning in Python", JMLR 12, pp. 2825-2830, 2011
```
@article{scikit-learn,
  title={Scikit-learn: Machine Learning in {P}ython},
  author={Pedregosa, F. and Varoquaux, G. and Gramfort, A. and Michel, V.
          and Thirion, B. and Grisel, O. and Blondel, M. and Prettenhofer, P.
          and Weiss, R. and Dubourg, V. and Vanderplas, J. and Passos, A. and
          Cournapeau, D. and Brucher, M. and Perrot, M. and Duchesnay, E.},
  journal={Journal of Machine Learning Research},
  volume={12},
  pages={2825--2830},
  year={2011}
}
```
3.

Author: Pau Amaro Seoane, amaro@riseup.net

License: ISC license

Copyright (c) 2025, Pau Amaro Seoane

Permission to use, copy, modify, and/or distribute this software for any
purpose with or without fee is hereby granted, provided that the above
copyright notice and this permission notice appear in all copies.

THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH
REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND
FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY SPECIAL, DIRECT,
INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM
LOSS OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR
OTHER TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR
PERFORMANCE OF THIS SOFTWARE.
