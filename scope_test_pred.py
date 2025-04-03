#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stellar Collision Predictor and Estimator - (Extreme or not) Case Analyzer
==========================================================================

A specialized extension of the SCOPE outcome that identifies and analyzes
(extreme or not) cases from the *test* (not training) dataset. The tool
compares model predictions against actual simulation results for physically
extreme scenarios, providing insights into model behavior at parameter space
boundaries.

The idea is to check how well scope (core) is doing on extreme, outlayer
cases (flag "--extreme", and you choose the parameter you want to analyse). 
This is the main point but you can use it on regular cases. 

With the flag "-n" you can choose the number of cases you want to check.
In combination with the "--extreme" flag, it will look for the "n" extreme
cases of whatever parameter (relative velocity, impact parameter or mass)
you have chosen.

Key features:
------------
1. Extreme case identification:
   - Automatically detects highest velocity collisions (--extreme v)
   - Finds largest impact parameters (--extreme b)
   - Identifies most massive primary stars (--extreme mass)

2. Analysis:
   - Maintains original unit conversions (km/s ↔ solar escape velocity)
   - Preserves mass conservation constraints
   - Tracks both classification (remnant count) and regression (mass loss) performance

3. Interface:
   - Selectable analysis modes via command line flags
   - Configurable number of cases to display (-n)
   - Defaults to random sampling if no extreme mode specified

Usage examples:
--------------

1. Standard random sampling (not extreme cases, default):
   $ python scope_test_pred.py

2. Analyze highest velocity cases:
   $ python scope_test_pred.py --extreme v -n 5

3. Study large impact parameter collisions:
   $ python scope_test_pred.py --extreme b

4. Examine massive primary stars:
   $ python scope_test_pred.py --extreme mass -n 3

Data requirements:
-----------------
- Requires the original './SPH_results/summary.txt' data file
- Depends on pre-trained 'stellar_collision_model.pkl'
- Maintains same test/train split as original model (random_state=42)

Output format:
-------------
For each case displays:
- Input parameters (m1, m2, vrel, b)
- Model predictions (remnant count, probabilities, mass loss)
- Actual results from simulations
- Physical units in solar masses (M☉) and normalized velocities

Implementation notes:
--------------------
- Builds upon original stellar_collision.py infrastructure
- Adds specialized extreme case detection algorithms
- Preserves all original physics constraints
- Maintains consistent random state for reproducibility

Dependencies:
------------
- Python 3.6+
- numpy, pandas, scikit-learn
- SCOPE's (core) original model dependencies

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
"""

import numpy as np
import pandas as pd
import sys
import random
import pickle
import argparse
from sklearn.model_selection import train_test_split

def load_data(filename):
    """Data loading function with proper numeric conversion"""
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
        numeric_cols = data.columns.difference(['Coll_id'])
        data[numeric_cols] = data[numeric_cols].apply(pd.to_numeric)
        return data
    except Exception as e:
        print(f"Error loading data: {e}", file=sys.stderr)
        sys.exit(1)

def find_extreme_cases(X_test, feature, n_cases=5):
    """Select cases with extreme values of specified feature"""
    if feature == 'v':
        col = 'Vrel_inf'
        extreme_indices = X_test[col].nlargest(n_cases).index
    elif feature == 'b':
        col = 'ImpParam'
        extreme_indices = X_test[col].nlargest(n_cases).index
    elif feature == 'mass':
        col = 'Mini1'
        extreme_indices = X_test[col].nlargest(n_cases).index
    else:
        raise ValueError("Invalid feature for extreme cases")
    return extreme_indices

def predict_and_compare(case, actual_nstar, actual_dM, model_dict):
    """Make predictions and format comparison output"""
    input_data = pd.DataFrame(
        [[case['Mini1'], case['Mini2'], case['Vrel_inf'], case['ImpParam']]],
        columns=['Mini1', 'Mini2', 'Vrel_inf', 'ImpParam']
    )
    
    remnant_pred = model_dict['classifier'].predict(input_data)[0]
    proba = model_dict['classifier'].predict_proba(input_data)[0]
    mass_loss = model_dict['regressor'].predict(input_data)[0]
    total_mass = case['Mini1'] + case['Mini2']
    final_mass = total_mass * (1 - mass_loss)
    
    print(f"Case ID: {case.name}")
    print(f"Input: m1={case['Mini1']:.3f} M☉, m2={case['Mini2']:.3f} M☉, "
          f"vrel={case['Vrel_inf']:.3f} (×436.5 km/s), b={case['ImpParam']:.3f}")
    
    print("\nPredicted:")
    print(f"  Remnants: {1 if remnant_pred == 0 else 2} ({'merger' if remnant_pred == 0 else 'fly-by'})")
    print(f"  Probabilities: [1 remnant: {proba[0]:.2%}, 2 remnants: {proba[1]:.2%}]")
    print(f"  Mass lost: {mass_loss*total_mass:.3f} M☉ ({mass_loss:.2%} of total)")
    print(f"  Final mass: {final_mass:.3f} M☉")
    
    print("\nActual:")
    print(f"  Nstar: {1 if actual_nstar == 0 else 2}")
    print(f"  Mass lost: {actual_dM*total_mass:.3f} M☉ ({actual_dM:.2%} of total)")
    print(f"{'-'*60}\n")

def main():
    parser = argparse.ArgumentParser(description='Analyze stellar collision predictions')
    parser.add_argument('--extreme', choices=['v', 'b', 'mass'], 
                       help='Find extreme cases by: v=velocity, b=impact parameter, mass=primary mass')
    parser.add_argument('-n', type=int, default=5, help='Number of cases to analyze')
    args = parser.parse_args()

    # Load model and data
    with open('stellar_collision_model.pkl', 'rb') as f:
        model_dict = pickle.load(f)
    
    data = load_data('./SPH_results/summary.txt')
    X = data[['Mini1', 'Mini2', 'Vrel_inf', 'ImpParam']]
    y = data['Nstar'].apply(lambda x: 0 if x < 2 else 1)
    X_mass = data[['Mini1', 'Mini2', 'Vrel_inf', 'ImpParam', 'dM']]
    
    # Split data (same as training)
    _, X_test, _, y_test, _, mass_test = train_test_split(
        X, y, X_mass['dM'], 
        test_size=0.1875, 
        random_state=42
    )
    
    print(f"\n{'='*60}")
    if args.extreme:
        print(f"Extreme case analysis (by {'velocity' if args.extreme == 'v' else 'impact parameter' if args.extreme == 'b' else 'primary mass'})")
        case_indices = find_extreme_cases(X_test, args.extreme, args.n)
    else:
        print("Random test case predictions")
        case_indices = random.sample(list(X_test.index), args.n)
    print(f"{'='*60}\n")
    
    for idx in case_indices:
        case = X_test.loc[idx]
        actual_nstar = y_test.loc[idx]
        actual_dM = mass_test.loc[idx]
        predict_and_compare(case, actual_nstar, actual_dM, model_dict)

if __name__ == '__main__':
    main()
