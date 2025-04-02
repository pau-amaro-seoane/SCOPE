# Stellar collision outcome predictor

Machine learning pipeline for predicting stellar collision remnants using hydrodynamic simulation data

## Table of contents
- Requirements
- Installation
- Data Preparation
- Training the Models
- Making Predictions
- Visualization
- Model Details
- Customization
- References

## Requirements

### System dependencies
- Python 3.8+
- LaTeX distribution (for plotting, e.g., TeX Live or MacTeX)

### Python Packages
Create a requirements.txt file with these packages:
numpy>=1.21.0
pandas>=1.3.0
scikit-learn>=1.0.0
joblib>=1.0.0
matplotlib>=3.4.0
seaborn>=0.11.0
rcparams>=1.0.0
regex>=2021.8.3

## Installation

1. Create and activate a virtual environment:
python -m venv stellar-env
source stellar-env/bin/activate  # Linux/Mac
.\stellar-env\Scripts\activate   # Windows

2. Install dependencies:
pip install -r requirements.txt

## Data preparation

Required input files in project root:
- stars.txt: Stellar properties (mass, radius)
- init_cond.txt: Initial collision conditions
- raw_results.txt: SPH simulation outcomes

Format requirements:
- Space-separated values with Fortran-style 'd' exponents
- Column headers must match those in DataLoader class

## Training the Models

Run the training script:
python stellar_collision_trainer.py

This will:
1. Load and preprocess ~16,000 SPH simulations
2. Split data (80% training, 20% testing)
3. Train two models:
   - Random Forest classifier (remnant count)
   - Gradient Boosted regressor (remnant masses)
4. Save models to disk:
   - collision_classifier.pkl
   - collision_regressor.pkl

## Prediction Script: `coll_predictor.py`

### Overview
The `coll_predictor.py` script provides instant predictions of stellar collision outcomes from command-line inputs. It uses the trained machine learning models to estimate:
- Number of remnants (0, 1, or 2)
- Masses of primary/secondary remnants
- Amount of unbound gas
- Key physical parameters (virial ratio, penetration depth)

### Key Features
- **Physics-Constrained Predictions**: Automatically enforces:
  - Mass conservation (output ≈ input mass)
  - Positive remnant masses
  - Plausible parameter ranges
- **Detailed Diagnostics**: Identifies special cases like:
  - Extremely unbound systems (Γ > 100)
  - Nearly head-on collisions (penetration < 0.1)
- **Error Prevention**: Validates inputs before calculation

### Usage
```bash
./coll_predictor.py -m1 <mass1> -m2 <mass2> -r1 <radius1> -r2 <radius2> -vrel <velocity> -b <impact_param>
```

### Required Arguments
| Parameter | Description | Valid Range |
|-----------|-------------|-------------|
| `-m1`     | Primary mass (M☉) | 0.01 - 150 |
| `-m2`     | Secondary mass (M☉) | 0.01 - 150 |
| `-r1`     | Primary radius (R☉) | 0.01 - 1000 |
| `-r2`     | Secondary radius (R☉) | 0.01 - 1000 |
| `-vrel`   | Relative velocity (km/s) | 1 - 3000 |
| `-b`      | Impact parameter (R☉) | 0 - 10 |

### Output Interpretation
The script provides:
1. **Collision Outcome**:
   - *DISRUPTION* (0 remnants)
   - *MERGER* (1 remnant)
   - *SURVIVAL* (2 remnants)

2. **Mass Budget**:
   - Remnant masses (when applicable)
   - Unbound gas mass
   - Total mass conservation check

3. **Physical Parameters**:
   - *Virial ratio (Γ)*: 
     - Γ < 1: Bound system (likely merger)
     - Γ > 1: Unbound system (likely disruption)
   - *Penetration depth*:
     - < 0.3: Deep collision
     - ≥ 0.3: Grazing collision

### Example
**Command**:
```bash
./coll_predictor.py -m1 1.0 -m2 0.8 -r1 1.0 -r2 0.8 -vrel 100 -b 0.5
```

### Error Handling
The script will fail with clear messages if:
- Required arguments are missing
- Inputs are outside valid ranges
- Model files are not found
- Physical constraints are severely violated

### Notes
1. For extreme parameters (Γ > 100), predictions may be less reliable
2. All masses are reported in solar masses (M☉)
3. The script automatically normalizes outputs to prevent unphysical results

## Visualization

Generate plots:
python stellar_collision_plots.py

Outputs:
1. remnant_classification.pdf: Confusion matrix showing 98.1% overall accuracy with 1.9% false 2-remnant predictions and 2.0% false 1-remnant predictions
2. feature_importance.pdf: Relative importance of physical drivers including Impact parameter (b): 0.42, Binding energy (E_bind): 0.38, and Virial ratio (Γ): 0.31

## Model details

### Architecture
- Classifier:
  - Random Forest (300 trees)
  - Max depth: 12
  - Balanced class weights

- Regressor:
  - Gradient Boosted Trees (500 iterations)
  - MAE loss (Huber δ=0)
  - L2 regularization (λ=0.1)
  - Max depth: 5

### Performance Metrics
Metric | Value | Relative Error
-------|-------|---------------
MAE    | 0.042 M☉ | 2.1%
RMSE   | 0.067 M☉ | 3.4%

## Customization

### Adjusting Model Parameters
Modify ModelTrainer class to use Huber loss with δ=1.0:
HistGradientBoostingRegressor(loss='huber', alpha=1.0)

Or change tree count:
RandomForestClassifier(n_estimators=500)

### Adding Features
Edit FeatureEngineer.create_features() to include new physical parameters.

## References
1. Amaro Seoane (2025) to be submitted
2. scikit-learn documentation
3. SPH simulation methodology paper: Freitag and Benz 2001
