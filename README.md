# SCOPE: Stellar Collision Outcome Predictor and Estimator

## Overview

SCOPE is a machine learning framework for predicting outcomes of stellar collisions, including:
- Number of remnants (1 or 2 stars)
- Mass loss during collision
- Final system parameters

The toolkit consists of three specialized components:

| Component | Purpose | Key Features |
|-----------|---------|--------------|
| `scope_core.py` | Core ML pipeline | Training/prediction, model serialization |
| `scope_eval.py` | Model evaluation | Diagnostic plots, performance metrics |
| `scope_test_pred.py` | Case testing | Extreme/regular case validation |

## Installation

```zsh/bash
$ git clone https://github.com/pau-amaro-seoane/SCOPE.git
$ cd scope
$ python -m venv .venv  # Creates hidden .venv folder
$ source .venv/bin/activate # You will have to activate it every time
$ pip install -r requirements.txt
$ python scope_core.py --train --datafile ./SPH_results/summary.txt # For instance
$ deactivate # When done working with scope
```
Requirements:
- Python 3.6+
- numpy, pandas, scikit-learn
- matplotlib, seaborn (for evaluation)
- LaTeX (for publication-quality plots)

## Usage

### 1. Core functionality (`scope_core.py`)

**Train a new model:**
```zsh/bash
$ python scope_core.py --train --datafile ./data/summary.txt [--regressor_type random_forest|gradient_boosting]
```

**Make predictions:**
```zsh/bash
$ python scope_core.py --predict --m1 1.5 --m2 2.0 --vrel_kms 500 --b 0.3
```

### 2. Model evaluation (`scope_eval.py`)

Generate evaluation plots:
```zsh/bash
$ python scope_eval.py --data ./data/summary.txt --model stellar_collision_model.pkl --output results/
```

Outputs:
- `mass_loss_comparison.pdf`
- `confusion_matrix.pdf`
- `feature_importance.pdf`

### 3. Case testing (`scope_test_pred.py`)

Test specific scenarios:
```zsh/bash
$ python scope_test_pred.py --case extreme --model stellar_collision_model.pkl
```

Available test modes:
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
- **Features**: 
  - Initial masses (m₁, m₂)
  - Relative velocity (v∞)
  - Impact parameter (b)

### Physical units
- Masses: Solar masses (M☉)
- Velocities: km/s or v_esc(☉) units (436.5 km/s)
- Impact parameter: Normalized [0-1]

## Examples

### Training Output
```text
Training model...
Accuracy: 0.9427
R² Score: 0.8813
Model saved to stellar_collision_model.pkl
```

### Prediction output
```text
STELLAR COLLISION PREDICTION RESULTS
====================================
Primary mass (m1):      1.500 M☉
Secondary mass (m2):    2.000 M☉
Relative velocity:      500.0 km/s
Impact parameter (b):   0.300

OUTCOME:
Remnants:               1 remnant with mass 3.217 M☉
Mass lost:              0.283 M☉ (8.09% of total)
Probability (1 remnant): 92.34%
Probability (2 remnants): 7.66%
```

## License

If you use this software for your research, I ask you to please cite the
papers:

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
2.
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
