# SCOPE: Stellar Collision Outcome Predictor and Estimator

## Overview

SCOPE is a machine learning framework for predicting outcomes of stellar collisions, including:
- Number of remnants (1 or 2 stars)
- Mass loss during collision
- Final system parameters

The toolkit consists of three specialized components:

- Predicts remnant count (1 or 2 stars) with probability estimates
- Estimates mass loss during collision
- Supports multiple feature engineering approaches
- Includes hyperparameter tuning capability
- Handles both training and prediction modes
- Provides detailed evaluation metrics
- Advanced feature engineering support:
  - Physics-based features (total mass, mass ratio, energies)
  - Polynomial feature expansion
  - Combined physics+polynomial features
- Comprehensive model diagnostics:
  - ROC curves with optimal threshold analysis
  - Youden's J statistic threshold evaluation
  - Residual analysis plots
- **Visualizations**:
  - LaTeX typesetting for all mathematical expressions
  - Configurable font sizes and styles

## Installation

SCOPE supports Python 3.8 through 3.12. Choose one of these methods:

### Method 1: Automated Setup (Recommended)
```bash
# Clone repository
git clone https://github.com/pau-amaro-seoane/SCOPE.git
cd SCOPE

# Run installation script (handles all Python versions)
chmod +x setup_env.sh
./setup_env.sh
```

### Method 2: Manual Installation
For custom environments or advanced users:
```bash
python3 -m venv .venv
source .venv/bin/activate

# Core packages (version-aware)
if python3 -c "import sys; print(sys.version_info.minor >= 12)"; then
    pip install --pre numpy scikit-learn matplotlib
else
    pip install numpy scikit-learn matplotlib
fi

# Remaining dependencies
pip install -r requirements.txt
```

### Python Version Notes
| Version | Requirements |
|---------|--------------|
| 3.8-3.11 | Standard packages |
| 3.12 | Requires `--pre` flag for NumPy/SciKit-Learn |

### Troubleshooting
**Issue**: `externally-managed-environment` error  
**Fix**: Always use a virtual environment:
```bash
deactivate  # Exit any existing environment
rm -rf .venv
python3 -m venv .venv
source .venv/bin/activate
```

**Issue**: Missing `mpl_toolkits`  
**Resolution**: This comes automatically with matplotlib - no separate installation needed.

### Development Installation
For contributors or custom modifications:
```bash
pip install -e .  # Editable install
pip install -r dev_requirements.txt  # Testing/linting tools
```

### Verification
Confirm successful installation with:
```bash
python -c "import numpy, sklearn, matplotlib; print(f'Versions: numpy={numpy.__version__}, sklearn={sklearn.__version__}, matplotlib={matplotlib.__version__}')"
```

## Quick Usage

You first need to train the model to obtain the pickle file, like:

```bash
python scope_core.py --train --datafile ./SPH_results/summary.txt --feature_engineering combined
```

I suggest combined because it is slightly better. This will output the following:

```bash
Training model...
Applied physics-based feature engineering
Original features: 4
Transformed features: 9
Applied combined feature engineering (physics + polynomial)
Original features: 4
Physics features: 9
Transformed features: 54

Classification accuracy: 1.0000

Classification report:
              precision    recall  f1-score   support

           0       1.00      1.00      1.00      5182
           1       1.00      1.00      1.00      6344

    accuracy                           1.00     11526
   macro avg       1.00      1.00      1.00     11526
weighted avg       1.00      1.00      1.00     11526


Mass loss prediction R^2: 0.9776
Using regressor type: random_forest
Mass loss prediction RMSE: 0.0386

============================================================
FEATURE IMPORTANCE (CLASSIFIER)
============================================================

Ranked features by importance:
1. Vrel_inf ImpParam: 0.1603
2. ImpParam^2: 0.0651
3. ImpParam: 0.0626
4. ImpParam kinetic_energy: 0.0455
5. mass_ratio angular_momentum: 0.0382
6. Vrel_inf: 0.0346
7. Vrel_inf angular_momentum: 0.0342
8. ImpParam mass_ratio: 0.0313
9. Vrel_inf^2: 0.0310
10. ImpParam angular_momentum: 0.0272
11. angular_momentum: 0.0262
12. Vrel_inf mass_ratio: 0.0241
13. Mini1 ImpParam: 0.0229
14. ImpParam binding_energy: 0.0206
15. ImpParam total_mass: 0.0190
16. total_mass^2: 0.0180
17. Vrel_inf kinetic_energy: 0.0173
18. total_mass: 0.0173
19. Mini2 ImpParam: 0.0173
20. Mini2 total_mass: 0.0171
21. angular_momentum binding_energy: 0.0152
22. Mini2 binding_energy: 0.0144
23. Mini1 angular_momentum: 0.0134
24. Vrel_inf total_mass: 0.0132
25. Mini1 Mini2: 0.0132
26. total_mass angular_momentum: 0.0128
27. kinetic_energy: 0.0122
28. total_mass binding_energy: 0.0119
29. Vrel_inf binding_energy: 0.0114
30. mass_ratio kinetic_energy: 0.0112
31. Mini2 Vrel_inf: 0.0111
32. Mini1 total_mass: 0.0106
33. Mini2 angular_momentum: 0.0105
34. Mini2: 0.0101
35. Mini1 Vrel_inf: 0.0100
36. Mini2^2: 0.0091
37. Mini2 kinetic_energy: 0.0084
38. binding_energy: 0.0076
39. total_mass kinetic_energy: 0.0076
40. binding_energy^2: 0.0070
41. Mini1 binding_energy: 0.0060
42. Mini1 kinetic_energy: 0.0055
43. kinetic_energy binding_energy: 0.0052
44. kinetic_energy^2: 0.0042
45. total_mass mass_ratio: 0.0033
46. mass_ratio binding_energy: 0.0032
47. Mini1 mass_ratio: 0.0031
48. angular_momentum^2: 0.0030
49. mass_ratio^2: 0.0029
50. mass_ratio: 0.0026
51. Mini2 mass_ratio: 0.0026
52. Mini1: 0.0025
53. Mini1^2: 0.0024
54. kinetic_energy angular_momentum: 0.0023

Threshold values calculated:
- 0p5: 0.5000
- youden: 0.6133
- optimal: 0.6133

Model saved to stellar_collision_model.pkl
```

Now you have already trained the algorithm, you have generated the pickle file `You first need to train the model to obtain the pickle file, like:

```bash
$ python scope_core.py --train --datafile ./SPH_results/summary.txt --feature_engineering combined
```

I suggest combined because it is slightly better. This will output the following:

```bash
Training model...
Applied physics-based feature engineering
Original features: 4
Transformed features: 9
Applied combined feature engineering (physics + polynomial)
Original features: 4
Physics features: 9
Transformed features: 54

Classification accuracy: 1.0000

Classification report:
              precision    recall  f1-score   support

           0       1.00      1.00      1.00      5182
           1       1.00      1.00      1.00      6344

    accuracy                           1.00     11526
   macro avg       1.00      1.00      1.00     11526
weighted avg       1.00      1.00      1.00     11526


Mass loss prediction R^2: 0.9776
Using regressor type: random_forest
Mass loss prediction RMSE: 0.0386

============================================================
FEATURE IMPORTANCE (CLASSIFIER)
============================================================

Ranked features by importance:
1. Vrel_inf ImpParam: 0.1603
2. ImpParam^2: 0.0651
3. ImpParam: 0.0626
4. ImpParam kinetic_energy: 0.0455
5. mass_ratio angular_momentum: 0.0382
6. Vrel_inf: 0.0346
7. Vrel_inf angular_momentum: 0.0342
8. ImpParam mass_ratio: 0.0313
9. Vrel_inf^2: 0.0310
10. ImpParam angular_momentum: 0.0272
11. angular_momentum: 0.0262
12. Vrel_inf mass_ratio: 0.0241
13. Mini1 ImpParam: 0.0229
14. ImpParam binding_energy: 0.0206
15. ImpParam total_mass: 0.0190
16. total_mass^2: 0.0180
17. Vrel_inf kinetic_energy: 0.0173
18. total_mass: 0.0173
19. Mini2 ImpParam: 0.0173
20. Mini2 total_mass: 0.0171
21. angular_momentum binding_energy: 0.0152
22. Mini2 binding_energy: 0.0144
23. Mini1 angular_momentum: 0.0134
24. Vrel_inf total_mass: 0.0132
25. Mini1 Mini2: 0.0132
26. total_mass angular_momentum: 0.0128
27. kinetic_energy: 0.0122
28. total_mass binding_energy: 0.0119
29. Vrel_inf binding_energy: 0.0114
30. mass_ratio kinetic_energy: 0.0112
31. Mini2 Vrel_inf: 0.0111
32. Mini1 total_mass: 0.0106
33. Mini2 angular_momentum: 0.0105
34. Mini2: 0.0101
35. Mini1 Vrel_inf: 0.0100
36. Mini2^2: 0.0091
37. Mini2 kinetic_energy: 0.0084
38. binding_energy: 0.0076
39. total_mass kinetic_energy: 0.0076
40. binding_energy^2: 0.0070
41. Mini1 binding_energy: 0.0060
42. Mini1 kinetic_energy: 0.0055
43. kinetic_energy binding_energy: 0.0052
44. kinetic_energy^2: 0.0042
45. total_mass mass_ratio: 0.0033
46. mass_ratio binding_energy: 0.0032
47. Mini1 mass_ratio: 0.0031
48. angular_momentum^2: 0.0030
49. mass_ratio^2: 0.0029
50. mass_ratio: 0.0026
51. Mini2 mass_ratio: 0.0026
52. Mini1: 0.0025
53. Mini1^2: 0.0024
54. kinetic_energy angular_momentum: 0.0023

Threshold values calculated:
- 0p5: 0.5000
- youden: 0.6133
- optimal: 0.6133

Model saved to stellar_collision_model.pkl
``` 

Now you have already trained the algorithm, you have generated the pickle file stellar_collision_model.pkl

```bash
python scope_core.py --predict --m1 1.5 --m2 2.0 (--vrel_kms 500 | --vrel_vsun 1.145) --b 0.3
``` 

with vrel the relative velocity in km/s or normalised to the escape velocity of the Sun; m1 and m2 are the masses in Msun and b is the impact parameter.

```bash
python scope_core.py --predict --m1 1.5 --m2 2.0 --vrel_kms 500 --b 0.3
```
This will create the following output

```bash              
Making prediction...
Applied physics-based feature engineering
Original features: 4
Transformed features: 9
Applied combined feature engineering (physics + polynomial)
Original features: 4
Physics features: 9
Transformed features: 54

============================================================
STELLAR COLLISION PREDICTION RESULTS
============================================================

Primary mass (m1):        1.500 Msun
Secondary mass (m2):      2.000 Msun
Relative velocity:        500.0 km/s
Impact parameter (b):     0.300
Threshold method:         optimal (0.6133)

OUTCOME:
Remnants:                 1 remnant with mass 3.176 Msun
Mass lost:                0.324 Msun (9.25% of total)
Probability (1 remnant):  99.00%
Probability (2 remnants): 1.00%
============================================================
```  

## Usage

### 1. Core functionality (`scope_core.py`)

The tool operates in three main modes:

1. **Training mode** (`--train`):
```bash
python scope_core.py --train --datafile ./SPH_results/summary.txt \
     [--regressor_type random_forest|gradient_boosting] \
     [--feature_engineering none|polynomial|physics|combined] \
     [--prediction_thres {0p5,youden,optimal}]
```
   Note that the `summary.txt` datafile is a requirement to train SCOPE. 
   This is the summary file from the 16,000 SPH simulations of
   https://ui.adsabs.harvard.edu/abs/2005MNRAS.358.1133F/abstract

2. **Prediction mode** (`--predict`):
```bash
python scope_core.py --predict --m1 1.5 --m2 2.0 \
    (--vrel_kms 500 | --vrel_vsun 1.145) --b 0.3
```

3. **Hyperparameter tuning** (`--fine-tune`):
```bash
python scope_core.py --fine-tune --datafile ./SPH_results/summary.txt
```

### Feature engineering options

The `--feature_engineering` parameter controls how input features are transformed:

1. `none` (default): Basic features (m1, m2, vrel, b)
2. `polynomial`: Adds quadratic terms and interactions
3. `physics`: Adds physically motivated features:
   - Total mass (m1 + m2)
   - Mass ratio (min(m1,m2)/max(m1,m2))
   - Kinetic energy (m1×m2×v²)
   - Angular momentum (b×m1×m2×v)
   - Binding energy (m1×m2/(m1+m2))
4. `combined`: Applies both physics and polynomial transformations

### Prediction Threshold Options

The `--prediction_thres` parameter chooses between:

1. `0p5`: Default 0.5 threshold (assumes balanced classes)
2. `youden`: Maximizes TPR-FPR (Youden's J statistic)
3. `optimal`: Minimizes distance to perfect classification

## Model Evaluation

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

## Data Requirements

Training data should contain these columns:
```
Coll_id, Mini1, Mini2, Vrel_inf, ImpParam, Mfin1, Mfin2, Nstar, dM, dE, dL, dTheta
```

Note: Vrel_inf should be in units of 436.5 km/s (solar escape velocity)

## Implementation Notes

- Uses random forest classifier with 300 trees (default)
- Regression options: random forest (300 trees) or gradient boosting (500 trees)
- Implements gini impurity for node splitting
- Automatically converts velocity units
- Produces detailed evaluation metrics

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

## Citation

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

## License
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
