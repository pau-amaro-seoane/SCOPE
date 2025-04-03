#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
SCOPE: Stellar Collision Outcome Predictor and Estimator
=========================================================

A machine learning tool for predicting the outcomes of stellar collisions using
Random Forest classification. The model predicts whether a collision will result
in one or two remnants based on initial conditions.

If you use this software for your research, I ask you to please cite the
papers:

    1-
    2-
    3-

Author: Pau Amaro Seoane
Email: amaro@riseup.net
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

Installation
-------------

$ git clone https://github.com/pau-amaro-seoane/SCOPE.git           # Clone
$ cd scope                                                          # Enter the repo
$ python -m venv .venv                                              # Creates hidden .venv folder
$ source .venv/bin/activate                                         # You will have to activate it every time
$ pip install -r requirements.txt                                   # Installs requirements locally
$ python scope_core.py --train --datafile ./SPH_results/summary.txt # For instance
$ deactivate                                                        # When done working with scope

Usage examples
-------------

1. Training the model and evaluating performance:
   $ python scope.py --train --datafile ./SPH_results/summary.txt [--regressor_type random_forest|gradient_boosting]

2. Making a prediction with custom parameters:
   $ python scope.py --predict --m1 1.5 --m2 2.0 --vrel_kms 500 (or --vrel_vsun 1.145) --b 0.3
 
   You can use units of either km/s for the relative velocity (velocity at infinity) or escape
   velocity from the Sun (i.e. in 436.5 km/s)

3. Getting help:
   $ python scope.py --help

Input Parameters
---------------
- m1, m2: Masses of the colliding stars in solar masses (M☉)
- vrel: Relative velocity at infinity (km/s or solar escape velocity units)
- b: Impact parameter (dimensionless, 0 = head-on collision)
- datafile: Path to training data file (default: ./SPH_results/summary.txt)
- regressor_type: Type of regressor to use for mass prediction (random_forest or gradient_boosting)

Output
------
For predictions:
- Predicted number of remnants (1 or 2)
- Probability estimates for each outcome
- Predicted mass lost (if mass loss predictor is enabled)

For training:
- Model accuracy metrics
- Feature importance plot
- Confusion matrix

Data Requirements
----------------
The training data file should contain the following columns:
Coll_id, Mini1, Mini2, Vrel_inf, ImpParam, Mfin1, Mfin2, Nstar, dM, dE, dL, dTheta

Note: Vrel_inf in the data file should be in units of 436.5 km/s

Implementation Details
---------------------
- Uses Random Forest classifier with 300 trees
- For mass prediction, can use either:
  - Random Forest regressor (default, faster parallel training)
  - Gradient Boosted regressor (500 trees, Huber loss, slightly more accurate)
- Implements Gini impurity for node splitting
- Converts velocity units automatically (km/s ↔ 436.5 km/s units)
- Produces publication-quality plots with LaTeX formatting
- Handles both training and prediction modes

Dependencies
------------
- Python 3.6+
- numpy, pandas, scikit-learn, matplotlib, seaborn
- LaTeX (for text rendering in plots)
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import argparse
import sys
import warnings
import pickle
from pathlib import Path

# Constants
VELOCITY_CONVERSION = 436.5  # km/s per unit (solar escape velocity)
MODEL_FILE = 'stellar_collision_model.pkl'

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

def train_and_evaluate(X, y, X_mass, font_size, regressor_type='random_forest'):
    """Train models and evaluate performance"""
    # Split data consistently
    X_train, X_test, y_train, y_test, mass_train, mass_test = train_test_split(
        X, y, X_mass['dM'], 
        test_size=0.1875, 
        random_state=42
    )

    # Classification model (always Random Forest)
    clf_model = RandomForestClassifier(
        n_estimators=300,
        criterion='gini',
        max_features='sqrt',
        random_state=42,
        n_jobs=-1
    )
    clf_model.fit(X_train, y_train)

    # Regression model (configurable)
    if regressor_type == 'gradient_boosting':
        reg_model = GradientBoostingRegressor(
            n_estimators=500,
            loss='huber', # ← Uses *fixed* Huber δ=1.0 internally
            max_depth=5,
            random_state=42
        )
    else:  # random_forest
        reg_model = RandomForestRegressor(
            n_estimators=300,
            random_state=42,
            n_jobs=-1
        )
    reg_model.fit(X_train, mass_train)

    # Evaluate classification
    y_pred = clf_model.predict(X_test)
    print(f"\nClassification accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nClassification report:")
    print(classification_report(y_test, y_pred))

    # Evaluate regression
    mass_pred = reg_model.predict(X_test)
    print(f"\nMass loss prediction R^2: {reg_model.score(X_test, mass_test):.4f}")
    print(f"Using regressor type: {regressor_type}")

    return {'classifier': clf_model, 'regressor': reg_model}

def save_model(model_dict):
    """Save trained models to file"""
    with open(MODEL_FILE, 'wb') as f:
        pickle.dump(model_dict, f)

def load_model():
    """Load trained models from file"""
    try:
        with open(MODEL_FILE, 'rb') as f:
            return pickle.load(f)
    except Exception as e:
        print(f"Error loading model: {e}", file=sys.stderr)
        sys.exit(1)

def predict_collision(model_dict, m1, m2, velocity, b, vel_units='kms'):
    """Make and display prediction with mass loss"""
    # Convert velocity
    vrel = velocity/VELOCITY_CONVERSION if vel_units == 'kms' else velocity
    input_data = np.array([[m1, m2, vrel, b]])

    # Make predictions
    remnant_pred = model_dict['classifier'].predict(input_data)[0]
    proba = model_dict['classifier'].predict_proba(input_data)[0]
    mass_loss = model_dict['regressor'].predict(input_data)[0]
    total_mass = m1 + m2
    final_mass = total_mass * (1 - mass_loss)

    # Determine output based on remnant count
    if remnant_pred == 0:  # 1 remnant
        remnant_desc = f"1 remnant with mass {final_mass:.3f} M☉"
    else:  # 2 remnants
        remnant_desc = f"2 remnants, each with mass ~{final_mass/2:.3f} M☉"

    # Print results
    print("\n" + "="*60)
    print("STELLAR COLLISION PREDICTION RESULTS")
    print("="*60)
    print(f"\n{'Primary mass (m1):':<25} {m1:.3f} M☉")
    print(f"{'Secondary mass (m2):':<25} {m2:.3f} M☉")
    print(f"{'Relative velocity:':<25} {velocity:.1f} {'km/s' if vel_units=='kms' else '(V_escape_sun)'}")
    print(f"{'Impact parameter (b):':<25} {b:.3f}")
    
    print("\nOUTCOME:")
    print(f"{'Remnants:':<25} {remnant_desc}")
    print(f"{'Mass lost:':<25} {mass_loss*total_mass:.3f} M☉ ({mass_loss:.2%} of total)")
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

    # Data file
    parser.add_argument('--datafile', default='./SPH_results/summary.txt', help='Input data file (for training)')

    # Prediction parameters
    parser.add_argument('--m1', type=float, help='Primary mass (M☉)')
    parser.add_argument('--m2', type=float, help='Secondary mass (M☉)')
    parser.add_argument('--b', type=float, help='Impact parameter')

    # Velocity options
    velocity = parser.add_mutually_exclusive_group()
    velocity.add_argument('--vrel_kms', type=float, help='Velocity in km/s')
    velocity.add_argument('--vrel_vsun', type=float, help='Velocity in solar escape units')

    # Regressor type
    parser.add_argument('--regressor_type', choices=['random_forest', 'gradient_boosting'],
                      default='random_forest',
                      help='Type of regressor to use for mass prediction')

    # Display
    parser.add_argument('--font', type=int, default=11, help='Base font size')

    args = parser.parse_args()

    # Configure style
    #configure_style(args.font)

    if args.train:
        print("Training model...")
        data = load_data(args.datafile)
        X = data[['Mini1', 'Mini2', 'Vrel_inf', 'ImpParam']]
        y = data['Nstar'].apply(lambda x: 0 if x < 2 else 1)
        X_mass = data[['Mini1', 'Mini2', 'Vrel_inf', 'ImpParam', 'dM']]

        model_dict = train_and_evaluate(X, y, X_mass, args.font, args.regressor_type)
        save_model(model_dict)
        print(f"\nModel saved to {MODEL_FILE}")
    elif args.predict:
        if None in [args.m1, args.m2, args.b] or (args.vrel_kms is None and args.vrel_vsun is None):
            parser.error("Prediction requires --m1, --m2, --b and velocity")

        velocity = args.vrel_kms if args.vrel_kms is not None else args.vrel_vsun
        units = 'kms' if args.vrel_kms is not None else 'vsun'

        print("Making prediction...")
        model_dict = load_model()
        predict_collision(model_dict, args.m1, args.m2, velocity, args.b, units)

if __name__ == '__main__':
    warnings.filterwarnings("ignore")
    main()
