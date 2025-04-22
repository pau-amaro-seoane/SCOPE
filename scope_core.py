#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
SCOPE: Stellar Collision Outcome Predictor and Estimator
=========================================================

A machine learning tool for predicting the outcomes of stellar collisions using
random forest classification and regression. The model predicts whether a
collision will result in one or two remnants and estimates the mass loss based
on initial conditions.

Key features
------------
- Predicts remnant count (1 or 2 stars) with probability estimates
- Estimates mass loss during collision
- Supports multiple feature engineering approaches
- Includes hyperparameter tuning capability
- Handles both training and prediction modes
- Provides detailed evaluation metrics

If uou use this software for your research, please cite these papers
as well as the software itself:

1. https://ui.adsabs.harvard.edu/abs/2005MNRAS.358.1133F/abstract
   SCOPE benefits from the SPH simulations of this paper.

2. [additional paper reference]

3. [additional paper reference]

Copyright (c) 2025, Pau Amaro Seoane, amaro@riseup.net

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

Installation
------------

$ git clone https://github.com/pau-amaro-seoane/SCOPE.git
$ cd scope
$ python -m venv .venv
$ source .venv/bin/activate
$ pip install -r requirements.txt

Core functionality
-----------------
The tool operates in three main modes:

1. Training mode (--train):

   $ python scope_core.py --train --datafile ./SPH_results/summary.txt \
         [--regressor_type random_forest|gradient_boosting]            \
         [--feature_engineering none|polynomial|physics|combined]      \
         [--prediction_thres {0p5,youden,optimal}]                     \
         [--font FONT]

   Note that the summary.txt datafile is a requirement to train SCOPE. 
   This is the summary file from the 16,000 SPH simulations of
   https://ui.adsabs.harvard.edu/abs/2005MNRAS.358.1133F/abstract

2. Prediction mode (--predict):

   $ python scope_core.py --predict --m1 1.5 --m2 2.0 \
        (--vrel_kms 500 | --vrel_vsun 1.145) --b 0.3


3. Hyperparameter tuning (--fine-tune):

   $ python scope_core.py --fine-tune --datafile ./SPH_results/summary.txt

4. Getting help:

   $ python scope_core.py --help

Feature engineering options
--------------------------
The --feature_engineering parameter controls how input features are transformed:

1. none (default): uses basic features (m1, m2, vrel, b)
2. polynomial: adds quadratic terms and interactions (m1², m2², m1×m2, etc.)
3. physics: adds physically motivated features:
   - total mass (m1 + m2)
   - mass ratio (min(m1,m2)/max(m1,m2))
   - kinetic energy (m1×m2×v²)
   - angular momentum (b×m1×m2×v)
   - binding energy (m1×m2/(m1+m2))
4. combined: applies both physics and polynomial transformations

Example with physics features:

   $ python scope_core.py --train --datafile data.txt --feature_engineering physics

Prediction threshold options
-----------------------------
The --prediction_thres parameter chooses between one of three possibilities:

1. 0p5     - An artificial, hard-linked threshold, artificial
             The 0.5 threshold assumes:

             (a) Balanced classes: Equal numbers of 1-remnant and 2-remnant collisions.
             (b) Equal costs: Misclassifying a 1-remnant as 2 (or vice versa) is equally bad.

             This has a series of issues,

             (a) Stellar collision outcomes are likely imbalanced (e.g., more 1-remnant events).
             (b) The physical cost of misclassification may not be symmetric 
                 (e.g., falsely predicting 2 remnants might be worse for follow-up observations).
          
2. youden  - Based on Youden J-statistics; Maximizes the vertical distance between ROC curve and the diagonal.

             t_youden=argmax[ TPR(t)−FPR(t) ]

3. optimal - Min. Euclidean Distance; The optimal threshold should minimize the expected "cost"

             t_opt=argmin[ sqrt( (0−FPR(t))^2+(1−TPR(t))^2 ) ]

Input parameters
---------------
For training:
--datafile: path to training data (space-separated format)
--regressor_type: random_forest (faster) or gradient_boosting (more accurate)
--feature_engineering: feature transformation method (see above)

For prediction:
--m1, --m2: stellar masses in solar masses (Msun)
--b: impact parameter (0=head-on, 1=grazing)
velocity: either --vrel_kms (km/s) or --vrel_vsun (solar escape velocity units)

Data requirements
----------------
Training data should contain these columns:

Coll_id, Mini1, Mini2, Vrel_inf, ImpParam, Mfin1, Mfin2, Nstar, dM, dE, dL, dTheta


Note: Vrel_inf should be in units of 436.5 km/s (solar escape velocity)

Output details
-------------
For training:
- Model accuracy and feature importance
- Saved model file (stellar_collision_model.pkl)
- Hyperparameter optimization results (when using --fine-tune)

For prediction:
- Predicted number of remnants (1 or 2)
- Probability estimates for each outcome
- Predicted mass lost (fraction and absolute value)
- Final system mass(es)

Implementation notes
-------------------
- Uses random forest classifier with 300 trees (default)
- Regression options: random forest (300 trees) or gradient boosting (500 trees)
- Implements gini impurity for node splitting
- Automatically converts velocity units
- Produces detailed evaluation metrics
- Handles both training and prediction modes

Dependencies
------------
- python 3.8+
- numpy, pandas, scikit-learn>=1.0
- matplotlib, seaborn
- latex
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_curve
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
import argparse
import sys
import warnings
import pickle
from pathlib import Path
import json
import os
from tqdm import tqdm

# Constants
VELOCITY_CONVERSION = 436.5  # km/s per unit (solar escape velocity)
MODEL_FILE = 'stellar_collision_model.pkl'
HYPERPARAMS_FILE = 'best_hyperparameters.json'

def load_data(filename):
    """Load stellar collision data"""
    columns = [
        'Coll_id', 'Mini1', 'Mini2', 'Vrel_inf', 'ImpParam',
        'Mfin1', 'Mfin2', 'Nstar', 'dM', 'dE', 'dL', 'dTheta'
    ]
    try:
        data = pd.read_csv(
            filename,
            sep=r'\s+',
            comment='#',
            header=None,
            names=columns,
            skiprows=18
        )
        return data.apply(pd.to_numeric, errors='ignore')
    except Exception as e:
        print(f"Error loading data: {e}", file=sys.stderr)
        sys.exit(1)

def fine_tune_hyperparameters(X, y, X_mass):
    """Perform grid search to find optimal hyperparameters"""
    # Split data consistently
    X_train, X_test, y_train, y_test, mass_train, mass_test = train_test_split(
        X, y, X_mass['dM'], 
        test_size=0.1875, 
        random_state=42
    )
    
    # Normalize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Define parameter grids with more focused ranges based on previous best results
    clf_param_grid = {
        'n_estimators': [150, 194, 195, 196, 200],
        'max_depth': [None, 5, 10],
        'min_samples_split': [1, 2, 3],
        'min_samples_leaf': [1, 2]
    }
    
    reg_param_grid = {
        'n_estimators': [300, 371, 372, 373, 400],
        'max_depth': [10, 19, 20, 21, 30],
        'min_samples_split': [1,2, 3],
        'min_samples_leaf': [1, 2]
    }
    
    # Grid search for classifier with progress bar
    print("Fine-tuning Random Forest Classifier...")
    clf_grid = GridSearchCV(
        RandomForestClassifier(random_state=42),
        clf_param_grid,
        cv=5,
        n_jobs=-1,
        scoring='accuracy',
        verbose=1  # Add verbosity to show progress
    )
    
    with tqdm(total=len(clf_param_grid['n_estimators']) * 
              len(clf_param_grid['max_depth']) * 
              len(clf_param_grid['min_samples_split']) * 
              len(clf_param_grid['min_samples_leaf']), 
              desc="Classifier Grid Search") as pbar:
        clf_grid.fit(X_train_scaled, y_train)
        pbar.update(pbar.total)  # Ensure the progress bar completes
    
    # Grid search for regressor with progress bar
    print("Fine-tuning Random Forest Regressor...")
    reg_grid = GridSearchCV(
        RandomForestRegressor(random_state=42),
        reg_param_grid,
        cv=5,
        n_jobs=-1,
        scoring='r2',
        verbose=1  # Add verbosity to show progress
    )
    
    with tqdm(total=len(reg_param_grid['n_estimators']) * 
              len(reg_param_grid['max_depth']) * 
              len(reg_param_grid['min_samples_split']) * 
              len(reg_param_grid['min_samples_leaf']), 
              desc="Regressor Grid Search") as pbar:
        reg_grid.fit(X_train_scaled, mass_train)
        pbar.update(pbar.total)  # Ensure the progress bar completes
    
    # Print results
    print("\n" + "="*60)
    print("HYPERPARAMETER OPTIMIZATION RESULTS")
    print("="*60)
    
    print("\nBest Classifier Parameters:")
    for param, value in clf_grid.best_params_.items():
        print(f"{param}: {value}")
    print(f"Best Classifier Score: {clf_grid.best_score_:.4f}")
    
    print("\nBest Regressor Parameters:")
    for param, value in reg_grid.best_params_.items():
        print(f"{param}: {value}")
    print(f"Best Regressor Score: {reg_grid.best_score_:.4f}")
    
    print("="*60)
    
    # Save best hyperparameters to file
    best_params = {
        'classifier_params': clf_grid.best_params_,
        'regressor_params': reg_grid.best_params_
    }
    
    with open(HYPERPARAMS_FILE, 'w') as f:
        json.dump(best_params, f, indent=4)
    
    print(f"\nBest hyperparameters saved to {HYPERPARAMS_FILE}")
    return best_params

def apply_feature_engineering(X, feature_engineering_type):
    """Apply feature engineering to the input features"""
    if feature_engineering_type == 'polynomial':
        # Create polynomial features (degree 2)
        poly = PolynomialFeatures(degree=2, include_bias=False)
        X_transformed = poly.fit_transform(X)
        
        # Get feature names for better interpretability
        feature_names = ['Mini1', 'Mini2', 'Vrel_inf', 'ImpParam']
        poly_features = poly.get_feature_names_out(feature_names)
        
        print(f"Applied polynomial feature engineering (degree 2)")
        print(f"Original features: {len(feature_names)}")
        print(f"Transformed features: {len(poly_features)}")
        print(f"New feature names: {poly_features}")
        
        return X_transformed, poly_features
    
    elif feature_engineering_type == 'physics':
        # Create physics-based features
        X_df = pd.DataFrame(X, columns=['Mini1', 'Mini2', 'Vrel_inf', 'ImpParam'])
        
        # Add total mass
        X_df['total_mass'] = X_df['Mini1'] + X_df['Mini2']
        
        # Add mass ratio
        X_df['mass_ratio'] = X_df.apply(lambda row: min(row['Mini1'], row['Mini2']) / max(row['Mini1'], row['Mini2']), axis=1)
        
        # Add kinetic energy proxy (m1*m2*v^2)
        X_df['kinetic_energy'] = X_df['Mini1'] * X_df['Mini2'] * X_df['Vrel_inf']**2
        
        # Add angular momentum proxy (b*m1*m2*v)
        X_df['angular_momentum'] = X_df['ImpParam'] * X_df['Mini1'] * X_df['Mini2'] * X_df['Vrel_inf']
        
        # Add gravitational binding energy proxy (m1*m2/(m1+m2))
        X_df['binding_energy'] = (X_df['Mini1'] * X_df['Mini2']) / X_df['total_mass']
        
        print(f"Applied physics-based feature engineering")
        print(f"Original features: 4")
        print(f"Transformed features: {X_df.shape[1]}")
        return X_df.values, X_df.columns.tolist()
    
    elif feature_engineering_type == 'combined':
        # First apply physics-based features
        X_physics, physics_features = apply_feature_engineering(X, 'physics')
        
        # Apply polynomial features (degree 2)
        poly = PolynomialFeatures(degree=2, include_bias=False)
        X_transformed = poly.fit_transform(X_physics)
        
        poly_features = poly.get_feature_names_out(physics_features)
        
        print(f"Applied combined feature engineering (physics + polynomial)")
        print(f"Original features: 4")
        print(f"Physics features: {X_physics.shape[1]}")
        print(f"Transformed features: {len(poly_features)}")
        
        return X_transformed, poly_features
    
    else:
        # No feature engineering, return original features
        return X, ['Mini1', 'Mini2', 'Vrel_inf', 'ImpParam']

def train_and_evaluate(X, y, X_mass, font_size, regressor_type='random_forest', clf_params=None, reg_params=None, feature_engineering=None):
    """Train models and evaluate performance"""
    # Apply feature engineering if specified
    if feature_engineering:
        X_transformed, feature_names = apply_feature_engineering(X, feature_engineering)
    else:
        X_transformed = X
        feature_names = ['Primary mass (m1)', 'Secondary mass (m2)', 'Relative velocity', 'Impact parameter (b)']
    
    # Split data consistently
    X_train, X_test, y_train, y_test, mass_train, mass_test = train_test_split(
        X_transformed, y, X_mass['dM'], 
        test_size=0.1875, 
        random_state=42
    )
    
    # Normalize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Try to load best hyperparameters if not provided
    if clf_params is None or reg_params is None:
        try:
            if os.path.exists(HYPERPARAMS_FILE):
                print(f"Loading best hyperparameters from {HYPERPARAMS_FILE}")
                with open(HYPERPARAMS_FILE, 'r') as f:
                    best_params = json.load(f)
                if clf_params is None:
                    clf_params = best_params['classifier_params']
                if reg_params is None:
                    reg_params = best_params['regressor_params']
        except Exception as e:
            print(f"Warning: Could not load hyperparameters: {e}")

    # Classification model (always Random Forest)
    if clf_params is None:
        clf_model = RandomForestClassifier(
            n_estimators=300,
            criterion='gini',
            max_features='sqrt',
            random_state=42,
            n_jobs=-1
        )
    else:
        # Use optimized parameters
        clf_params['random_state'] = 42
        clf_params['n_jobs'] = -1
        clf_model = RandomForestClassifier(**clf_params)
    
    clf_model.fit(X_train_scaled, y_train)

    # Regression model (configurable)
    if regressor_type == 'gradient_boosting':
        reg_model = GradientBoostingRegressor(
            n_estimators=500,
            loss='huber', # ← Uses *fixed* Huber δ=1.0 internally
            max_depth=5,
            random_state=42
        )
    else:  # random_forest
        if reg_params is None:
            reg_model = RandomForestRegressor(
                n_estimators=300,
                random_state=42,
                n_jobs=-1
            )
        else:
            # Use optimized parameters
            reg_params['random_state'] = 42
            reg_params['n_jobs'] = -1
            reg_model = RandomForestRegressor(**reg_params)
    
    reg_model.fit(X_train_scaled, mass_train)

    # Calculate and store thresholds
    y_proba = clf_model.predict_proba(X_train_scaled)[:, 1]
    fpr, tpr, thresholds = roc_curve(y_train, y_proba)
    threshold_data = {
        '0p5': 0.5,
        'youden': thresholds[np.argmax(tpr - fpr)],
        'optimal': thresholds[np.argmin(np.sqrt(fpr**2 + (1-tpr)**2))]
    }

    y_pred = (y_proba >= threshold_data['optimal']).astype(int)
    print(f"\nClassification accuracy: {accuracy_score(y_train, y_pred):.4f}")
    print("\nClassification report:")
    print(classification_report(y_train, y_pred))

    # Evaluate regression
    mass_pred = reg_model.predict(X_test_scaled)
    print(f"\nMass loss prediction R^2: {reg_model.score(X_test_scaled, mass_test):.4f}")
    print(f"Using regressor type: {regressor_type}")
    
    # Calculate and print RMSE for mass loss prediction
    rmse = np.sqrt(np.mean((mass_pred - mass_test) ** 2))
    print(f"Mass loss prediction RMSE: {rmse:.4f}")
    
    # Print feature importance for classifier
    print("\n" + "="*60)
    print("FEATURE IMPORTANCE (CLASSIFIER)")
    print("="*60)
    importances = clf_model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    print("\nRanked features by importance:")
    for i, idx in enumerate(indices):
        if i < len(feature_names):
            print(f"{i+1}. {feature_names[idx]}: {importances[idx]:.4f}")
    
    print("\nThreshold values calculated:")
    for name, value in threshold_data.items():
        print(f"- {name}: {value:.4f}")

    # Store original feature names and transformation info for prediction
    model_dict = {
        'classifier': clf_model, 
        'regressor': reg_model, 
        'scaler': scaler,
        'feature_engineering': feature_engineering,
        'original_features': ['Mini1', 'Mini2', 'Vrel_inf', 'ImpParam'],
        'thresholds': threshold_data
    }
    
    return model_dict

def save_model(model_dict):
    """Save trained models to file"""
    with open(MODEL_FILE, 'wb') as f:
        pickle.dump(model_dict, f)

def load_model():
    """Load trained models from file"""
    try:
        with open(MODEL_FILE, 'rb') as f:
            return pickle.load(f)
    except FileNotFoundError:
        print(f"Error: Model file '{MODEL_FILE}' not found. Please train the model first.", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error loading model: {e}", file=sys.stderr)
        sys.exit(1)

def predict_collision(model_dict, m1, m2, velocity, b, vel_units='kms', threshold_method='optimal'):
    # Convert velocity
    vrel = velocity/VELOCITY_CONVERSION if vel_units == 'kms' else velocity
    input_data = np.array([[m1, m2, vrel, b]])
    
    # Apply the same feature engineering that was used during training
    if 'feature_engineering' in model_dict and model_dict['feature_engineering']:
        input_data_transformed, _ = apply_feature_engineering(input_data, model_dict['feature_engineering'])
    else:
        input_data_transformed = input_data
    
    # Scale input data using the same scaler used during training
    input_data_scaled = model_dict['scaler'].transform(input_data_transformed)

    # Make predictions
    proba = model_dict['classifier'].predict_proba(input_data_scaled)[0]
    threshold = model_dict['thresholds'].get(threshold_method, model_dict['thresholds']['optimal'])
    remnant_pred = 1 if proba[1] >= threshold else 0
    mass_loss = model_dict['regressor'].predict(input_data_scaled)[0]
    
    # Ensure mass loss is within reasonable bounds
    mass_loss = max(0.0, min(1.0, mass_loss))
    
    total_mass = m1 + m2
    final_mass = total_mass * (1 - mass_loss)

    # Determine output based on remnant count
    if remnant_pred == 0:  # 1 remnant
        remnant_desc = f"1 remnant with mass {final_mass:.3f} Msun"
    else:  # 2 remnants
        remnant_desc = f"2 remnants, each with mass ~{final_mass/2:.3f} Msun"

    # Print results
    print("\n" + "="*60)
    print("STELLAR COLLISION PREDICTION RESULTS")
    print("="*60)
    print(f"\n{'Primary mass (m1):':<25} {m1:.3f} Msun")
    print(f"{'Secondary mass (m2):':<25} {m2:.3f} Msun")
    print(f"{'Relative velocity:':<25} {velocity:.1f} {'km/s' if vel_units=='kms' else '(V_escape_sun)'}")
    print(f"{'Impact parameter (b):':<25} {b:.3f}")
    print(f"{'Threshold method:':<25} {threshold_method} ({threshold:.4f})")
    
    print("\nOUTCOME:")
    print(f"{'Remnants:':<25} {remnant_desc}")
    print(f"{'Mass lost:':<25} {mass_loss*total_mass:.3f} Msun ({mass_loss:.2%} of total)")
    print(f"{'Probability (1 remnant):':<25} {proba[0]:.2%}")
    print(f"{'Probability (2 remnants):':<25} {proba[1]:.2%}")
    print("="*60)

def main():
    parser = argparse.ArgumentParser(
        description='Predict stellar collision outcomes',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Mode selection
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--train', action='store_true', help='Train and save model')
    mode.add_argument('--predict', action='store_true', help='Make prediction using saved model')
    mode.add_argument('--fine-tune', action='store_true', help='Find optimal hyperparameters')

    # Data file
    parser.add_argument('--datafile', default='./SPH_results/summary.txt', help='Input data file (for training)')

    # Prediction parameters
    parser.add_argument('--m1', type=float, help='Primary mass (Msun)')
    parser.add_argument('--m2', type=float, help='Secondary mass (Msun)')
    parser.add_argument('--b', type=float, help='Impact parameter')

    # Velocity options
    velocity = parser.add_mutually_exclusive_group()
    velocity.add_argument('--vrel_kms', type=float, help='Velocity in km/s')
    velocity.add_argument('--vrel_vsun', type=float, help='Velocity in solar escape units')

    # Regressor type
    parser.add_argument('--regressor_type', choices=['random_forest', 'gradient_boosting'],
                      default='random_forest',
                      help='Type of regressor to use for mass prediction')
                      
    # Feature engineering
    parser.add_argument('--feature_engineering', choices=['polynomial', 'physics', 'combined', 'none'],
                      default=None,
                      help='Type of feature engineering to apply to input features')

    parser.add_argument('--prediction_thres', choices=['0p5', 'youden', 'optimal'],
                      default='optimal',
                      help='Classification threshold method: 0p5=default 0.5, youden=TPR-FPR, optimal=distance to (0,1)')

    # Display
    parser.add_argument('--font', type=int, default=11, help='Base font size')

    args = parser.parse_args()

    if args.fine_tune:
        print("Fine-tuning hyperparameters...")
        data = load_data(args.datafile)
        
        # Check for missing or invalid values
        if data.isnull().any().any():
            print("Warning: Dataset contains missing values. Cleaning data...")
            data = data.dropna()
            
        # Check for outliers in dM (mass loss should be between 0 and 1)
        invalid_mass_loss = (data['dM'] < 0) | (data['dM'] > 1)
        if invalid_mass_loss.any():
            print(f"Warning: Found {invalid_mass_loss.sum()} records with invalid mass loss values. Filtering...")
            data = data[~invalid_mass_loss]
            
        X = data[['Mini1', 'Mini2', 'Vrel_inf', 'ImpParam']]
        y = data['Nstar'].apply(lambda x: 0 if x < 2 else 1)
        X_mass = data[['Mini1', 'Mini2', 'Vrel_inf', 'ImpParam', 'dM']]

        fine_tune_hyperparameters(X, y, X_mass)
        
    elif args.train:
        print("Training model...")
        data = load_data(args.datafile)
        
        # Check for missing or invalid values
        if data.isnull().any().any():
            print("Warning: Dataset contains missing values. Cleaning data...")
            data = data.dropna()
            
        # Check for outliers in dM (mass loss should be between 0 and 1)
        invalid_mass_loss = (data['dM'] < 0) | (data['dM'] > 1)
        if invalid_mass_loss.any():
            print(f"Warning: Found {invalid_mass_loss.sum()} records with invalid mass loss values. Filtering...")
            data = data[~invalid_mass_loss]
            
        X = data[['Mini1', 'Mini2', 'Vrel_inf', 'ImpParam']]
        y = data['Nstar'].apply(lambda x: 0 if x < 2 else 1)
        X_mass = data[['Mini1', 'Mini2', 'Vrel_inf', 'ImpParam', 'dM']]

        # Use feature engineering if specified
        feature_engineering = args.feature_engineering
        if feature_engineering == 'none':
            feature_engineering = None
            
        model_dict = train_and_evaluate(X, y, X_mass, args.font, args.regressor_type, 
                                      feature_engineering=feature_engineering)
        save_model(model_dict)
        print(f"\nModel saved to {MODEL_FILE}")
    elif args.predict:
        if None in [args.m1, args.m2, args.b] or (args.vrel_kms is None and args.vrel_vsun is None):
            parser.error("Prediction requires --m1, --m2, --b and velocity")
            
        # Validate input parameters
        if args.m1 <= 0 or args.m2 <= 0:
            parser.error("Masses must be positive")
            
        if args.b < 0:
            parser.error("Impact parameter must be non-negative")
            
        velocity = args.vrel_kms if args.vrel_kms is not None else args.vrel_vsun
        if velocity <= 0:
            parser.error("Velocity must be positive")
            
        units = 'kms' if args.vrel_kms is not None else 'vsun'

        print("Making prediction...")
        model_dict = load_model()
        predict_collision(model_dict, args.m1, args.m2, velocity, args.b, units, args.prediction_thres)

if __name__ == '__main__':
    warnings.filterwarnings("ignore")
    main()
