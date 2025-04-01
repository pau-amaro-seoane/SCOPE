#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""

*************************************************
*  _____     ____     ____     _____     _____  *
* / ____\   / ___)   / __ \   (  __ \   / ___/  *
*( (___    / /      / /  \ \   ) )_) ) ( (__    *
* \___ \  ( (      ( ()  () ) (  ___/   ) __)   *
*     ) ) ( (      ( ()  () )  ) )     ( (      *
* ___/ /   \ \___   \ \__/ /  ( (       \ \___  *
*/____/     \____)   \____/   /__\       \____\ *
*                                               *
*************************************************

Stellar Collision Outcome Predictor and Estimator
=================================================

A machine learning tool for predicting the outcomes of stellar collisions using
Random Forest classification. The model predicts whether a collision will result
in one or two remnants based on initial conditions.

If you use this software for your research and it is published, I ask you to please
cite the papers:

    1- https://ui.adsabs.harvard.edu/abs/2005MNRAS.358.1133F/abstract

Author: Pau Amaro Seoane
Email: amaro@riseup.net
License: BSD 3-Clause
Note: While scikit is also BSD-licensed, some other software I am using here 
      might not be

Copyright (c) 2025, Pau Amaro Seoane, amaro@riseup.net
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:
1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.
3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software without
   specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

Usage Examples
-------------

1. Training the model and evaluating performance:
   $ python stellar_collision.py --train --datafile summary.txt [--regressor_type random_forest|gradient_boosting]

2. Making a prediction with custom parameters:
   $ python stellar_collision.py --predict --m1 1.5 --m2 2.0 --vrel_kms 500 (or --vrel_vsun 1.145) --b 0.3
 
   You can use units of either km/s for the relative velocity (velocity at infinity) or escape
   velocity from the Sun (i.e. in 436.5 km/s)

3. Getting help:
   $ python stellar_collision.py --help

Input Parameters
---------------
- m1, m2: Masses of the colliding stars in solar masses (M☉)
- vrel: Relative velocity at infinity (km/s or solar escape velocity units)
- b: Impact parameter (dimensionless, 0 = head-on collision)
- datafile: Path to training data file (default: summary.txt)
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
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
import sys
import warnings
import pickle
from pathlib import Path
from matplotlib import rcParams

# Constants
VELOCITY_CONVERSION = 436.5  # km/s per unit (solar escape velocity)
MODEL_FILE = 'stellar_collision_model.pkl'

def configure_style(font_size=11):
    """Configure LaTeX style with Times New Roman"""
    plt.style.use('default')
    sns.set_style("white")
    rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman'],
        'font.size': font_size,
        'axes.titlesize': font_size + 2,
        'axes.labelsize': font_size + 1,
        'xtick.labelsize': font_size - 1,
        'ytick.labelsize': font_size - 1,
        'legend.fontsize': font_size - 1,
        'text.usetex': True,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'figure.autolayout': True,
        'axes.facecolor': 'white',
        'axes.edgecolor': 'black'
    })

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
            loss='huber',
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
    print(f"\nClassification Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Evaluate regression
    mass_pred = reg_model.predict(X_test)
    print(f"\nMass Loss Prediction R^2: {reg_model.score(X_test, mass_test):.4f}")
    print(f"Using regressor type: {regressor_type}")

    # Visualizations
    plot_feature_importance(clf_model, X.columns, font_size)
    plot_confusion_matrix(y_test, y_pred, font_size)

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

def plot_feature_importance(model, features, font_size):
    """Plot feature importance without title"""
    importance = model.feature_importances_
    indices = np.argsort(importance)

    fig, ax = plt.subplots(figsize=(7, 3.5))
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(indices)))

    bars = ax.barh(
        range(len(indices)),
        importance[indices],
        color=colors,
        edgecolor='black',
        linewidth=0.5
    )

    # Labels without units
    labels = [r'$m_1$', r'$m_2$', r'$v_\infty$', r'$b$']

    for i, (v, color) in enumerate(zip(importance[indices], colors)):
        ax.text(v + 0.01, i, f'{v:.3f}',
                va='center', color='black', fontsize=font_size-1)

    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([labels[i] for i in indices])
    ax.set_xlabel(r'\textbf{Relative importance}')
    ax.grid(axis='x', alpha=0.3)

    plt.tight_layout()
    plt.savefig('feature_importance.pdf', bbox_inches='tight')
    plt.show()

def plot_confusion_matrix(y_true, y_pred, font_size):
    """Plot confusion matrix with consistent font colors"""
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))

    # Create heatmap without annotations first
    heatmap = sns.heatmap(
        cm,
        annot=False,
        fmt='d',
        cmap='Blues',
        cbar=False,
        xticklabels=['Predicted 2', 'Predicted 1'],
        yticklabels=['True 2', 'True 1']
    )

    def get_font_color(value, max_val):
        """Return white for dark cells, black for light cells"""
        normalized = value / max_val
        return 'white' if normalized > 0.5 else 'black'

    max_val = cm.max()

    # Add counts and percentages with consistent colors
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            font_color = get_font_color(cm[i, j], max_val)

            # Count number
            ax.text(j + 0.5, i + 0.5, f"{cm[i, j]}",
                    ha='center', va='center',
                    color=font_color,
                    fontsize=font_size,
                    weight='bold')

            # Percentage
            percent = cm[i,j]/cm[i].sum()*100
            ax.text(j + 0.5, i + 0.8, fr'{percent:.1f}\%',
                    ha='center', va='center',
                    color=font_color,
                    fontsize=font_size-1,
                    weight='bold')

    ax.set_xlabel(r'\textbf{Model Prediction}')
    ax.set_ylabel(r'\textbf{True Outcome}')

    plt.tight_layout()
    plt.savefig('confusion_matrix.pdf', bbox_inches='tight')
    plt.show()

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
    parser.add_argument('--datafile', default='summary.txt', help='Input data file (for training)')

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
    configure_style(args.font)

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
