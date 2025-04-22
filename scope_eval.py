#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stellar Collision Outcome Predictor and Estimator - Evaluation Toolkit (SCOPE-EVAL)
===================================================================================

A comprehensive evaluation system for machine learning models predicting
stellar collision outcomes. This tool generates diagnostic plots and metrics to
assess model performance on multiple aspects:

1. Remnant Classification (1 vs 2 remnants):
   - Confusion matrices (standard, optimal threshold, Youden's J statistic)
   - ROC curve with AUC score and threshold analysis
   - Classification metrics visualization

2. Mass Loss Regression:
   - Predicted vs true mass loss scatter plot
   - Residual analysis plot
   - RMSE and R² metrics visualization

3. Feature Importance Analysis:
   - Relative importance of physical parameters
   - Automatic LaTeX formatting for mathematical notation
   - Support for original and engineered features
   - Special handling for polynomial/interaction terms

4. Advanced Feature Engineering Support:
   - Physics-based features (total mass, mass ratio, energies)
   - Polynomial feature expansion
   - Combined physics+polynomial features
   - Automatic feature scaling

Key Features:
- Seaborn "white" style with subtle grid
- LaTeX typesetting for all mathematical expressions
- Automatic directory creation for results
- Comprehensive error handling
- Configurable font sizing for all plot elements
- Support for multiple threshold analysis methods

Usage:
  $ python scope_eval.py --data ./SPH_results/summary.txt --model model.pkl --output plots_dir

Required Arguments:
  --data    Path to test data file (space-separated format)
  --model   Path to trained model pickle file
  --output  Directory to save output plots (will be created if doesn't exist)

Output Files:
  - mass_loss_comparison.pdf
  - confusion_matrix.pdf
  - optimal_confusion_matrix.pdf
  - youden_confusion_matrix.pdf
  - roc_curve.pdf
  - residuals_plot.pdf
  - feature_importance.pdf

If you use this software for your research, please cite these papers
as well as the software itself and the author:

  1. https://ui.adsabs.harvard.edu/abs/2005MNRAS.358.1133F/abstract
  2. [Additional paper reference]
  3. [Additional paper reference]

Author: Pau Amaro Seoane
Email: amaro@riseup.net
License: ISC license
Version: 1.1
Last Updated: 2025-04-20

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
# Set non-interactive backend first
import matplotlib
matplotlib.use('Agg')  # Must be before other matplotlib imports
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, r2_score, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
import pickle
import argparse
from matplotlib import rcParams
from pathlib import Path  

# ======================
# STYLE CONFIGURATION
# ======================
# Font sizes - control all text elements
BASE_FONT_SIZE = 17
TITLE_FONT_SIZE = BASE_FONT_SIZE + 2
LABEL_FONT_SIZE = BASE_FONT_SIZE + 1
TICK_FONT_SIZE = BASE_FONT_SIZE - 1
LEGEND_FONT_SIZE = BASE_FONT_SIZE - 1

# Configure LaTeX and seaborn style
plt.style.use('default')
sns.set_style("white")
rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman'],
    'text.usetex': True,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'font.size': BASE_FONT_SIZE,
    'axes.titlesize': TITLE_FONT_SIZE,
    'axes.labelsize': LABEL_FONT_SIZE,
    'xtick.labelsize': TICK_FONT_SIZE,
    'ytick.labelsize': TICK_FONT_SIZE,
    'legend.fontsize': LEGEND_FONT_SIZE,
    'figure.autolayout': True,
    'axes.facecolor': 'white',
    'axes.edgecolor': 'black',
    'axes.grid': True,
    'grid.alpha': 0.3
})

#def load_data_and_model(data_path, model_path):
#    """Load test data and trained model with error handling"""
#    try:
#        columns = [
#            'Coll_id', 'Mini1', 'Mini2', 'Vrel_inf', 'ImpParam',
#            'Mfin1', 'Mfin2', 'Nstar', 'dM', 'dE', 'dL', 'dTheta'
#        ]
#        data = pd.read_csv(
#            data_path,
#            sep=r'\s+',
#            comment='#',
#            header=None,
#            names=columns,
#            skiprows=18
#        )
#        
#        with open(model_path, 'rb') as f:
#            model = pickle.load(f)
#            
#        return data, model
#    
#    except Exception as e:
#        print(f"Error loading data or model: {e}")
#        raise

def load_data_and_model(data_path, model_path):
    """Load test data and trained model with error handling"""
    try:
        columns = [
            'Coll_id', 'Mini1', 'Mini2', 'Vrel_inf', 'ImpParam',
            'Mfin1', 'Mfin2', 'Nstar', 'dM', 'dE', 'dL', 'dTheta'
        ]
        data = pd.read_csv(
            data_path,
            sep=r'\s+',
            comment='#',
            header=None,
            names=columns,
            skiprows=18
        )

        with open(model_path, 'rb') as f:
            model = pickle.load(f)

        # Ensure the scaler has feature names if they exist in the model
        if 'feature_names' in model and hasattr(model['scaler'], 'feature_names_in_'):
            try:
                model['scaler'].feature_names_in_ = model['feature_names']
            except AttributeError:
                pass

        return data, model

    except Exception as e:
        print(f"Error loading data or model: {e}")
        raise

def apply_feature_engineering(X, feature_type='none'):
    """Apply feature engineering based on the specified type"""
    if feature_type is None:
        return X
    
    elif feature_type == 'polynomial':
        # Apply polynomial features
        poly = PolynomialFeatures(degree=2, include_bias=False)
        X_poly = poly.fit_transform(X)
        # Create feature names for polynomial terms
        feature_names = poly.get_feature_names_out(X.columns)
        return pd.DataFrame(X_poly, columns=feature_names)
    
    elif feature_type == 'physics':
        # Create physics-based features
        X_physics = X.copy()
        
        # Add total mass
        X_physics['total_mass'] = X['Mini1'] + X['Mini2']
        
        # Add mass ratio
        X_physics['mass_ratio'] = X.apply(lambda row: min(row['Mini1'], row['Mini2']) / max(row['Mini1'], row['Mini2']), axis=1)
        
        # Add kinetic energy proxy (m1*m2*v^2)
        X_physics['kinetic_energy'] = X['Mini1'] * X['Mini2'] * X['Vrel_inf']**2
        
        # Add angular momentum proxy (b*m1*m2*v)
        X_physics['angular_momentum'] = X['ImpParam'] * X['Mini1'] * X['Mini2'] * X['Vrel_inf']
        
        # Add gravitational binding energy proxy (m1*m2/(m1+m2))
        X_physics['binding_energy'] = (X['Mini1'] * X['Mini2']) / X_physics['total_mass']
        
        return X_physics
    
    elif feature_type == 'combined':
        # First apply physics-based features
        X_physics = apply_feature_engineering(X, 'physics')
        # Then apply polynomial features to the physics-based features
        return apply_feature_engineering(X_physics, 'polynomial')
    
    else:
        raise ValueError(f"Unknown feature engineering type: {feature_type}")

#def make_predictions(model, X_test):
#    """Generate predictions from the model"""
#    # Apply the same feature engineering as used in training
#    feature_type = model.get('feature_engineering', 'none')
#    X_test_engineered = apply_feature_engineering(X_test, feature_type)
#    
#    # Scale input data using the scaler from the model
#    X_test_scaled = model['scaler'].transform(X_test_engineered)
#    
#    # Classification predictions
#    y_pred = model['classifier'].predict(X_test_scaled)
#    y_proba = model['classifier'].predict_proba(X_test_scaled)
#    
#    # Regression predictions
#    mass_pred = model['regressor'].predict(X_test_scaled)
#    
#    return y_pred, y_proba, mass_pred, X_test_engineered.columns.tolist()

def make_predictions(model, X_test):
    """Generate predictions from the model"""
    # Apply the same feature engineering as used in training
    feature_type = model.get('feature_engineering', 'none')
    X_test_engineered = apply_feature_engineering(X_test, feature_type)

    # Ensure we have a DataFrame with proper column names
    if not isinstance(X_test_engineered, pd.DataFrame):
        X_test_engineered = pd.DataFrame(X_test_engineered, columns=X_test.columns)

    # Scale input data - handle both with and without feature names
    if hasattr(model['scaler'], 'feature_names_in_'):
        # Scaler was fitted with feature names - ensure matching order
        X_test_scaled = model['scaler'].transform(X_test_engineered[model['scaler'].feature_names_in_])
    else:
        # Scaler was fitted without feature names - convert to numpy array first
        X_test_scaled = model['scaler'].transform(X_test_engineered.values)

    # Classification predictions
    y_pred = model['classifier'].predict(X_test_scaled)
    y_proba = model['classifier'].predict_proba(X_test_scaled)

    # Regression predictions
    mass_pred = model['regressor'].predict(X_test_scaled)

    return y_pred, y_proba, mass_pred, X_test_engineered.columns.tolist()

def plot_mass_loss(true_mass_loss, pred_mass_loss, output_dir='plots'):
    """Create mass loss comparison plot with perfect prediction line on top"""
    fig, ax = plt.subplots(figsize=(6, 5))

    # Scatter plot (zorder=1 - below the line)
    sc = ax.scatter(true_mass_loss, pred_mass_loss,
                   alpha=0.7, edgecolor='k', linewidth=0.3,
                   c=true_mass_loss, cmap='viridis',
                   zorder=1)  # Explicit z-order

    # Perfect prediction line (zorder=2 - above the points)
    lims = [min(true_mass_loss.min(), pred_mass_loss.min()) * 0.9,
            max(true_mass_loss.max(), pred_mass_loss.max()) * 1.1]
    ax.plot(lims, lims, 'r--', alpha=1.0, linewidth=2.0,
            zorder=2)  # Higher z-order than scatter

    # Labels and colorbar (kept as before)
    ax.set_xlabel(r'True mass loss fraction')
    ax.set_ylabel(r'Predicted mass loss fraction')
    ax.set_title(r'Mass loss prediction accuracy')

    cbar = plt.colorbar(sc)
    cbar.set_label(r'$\Delta M/M_{\rm total}$', rotation=270, labelpad=25)

    # Metrics box (zorder=3 - above everything)
    rmse = np.sqrt(mean_squared_error(true_mass_loss, pred_mass_loss))
    r2 = r2_score(true_mass_loss, pred_mass_loss)
    ax.text(0.05, 0.95,
            r'$\rm{RMSE} = %.4f$' '\n' r'$R^2 = %.4f$' % (rmse, r2),
            transform=ax.transAxes,
            va='top', ha='left',
            bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'),
            zorder=3)

    plt.tight_layout()
    plt.savefig(f'{output_dir}/mass_loss_comparison.pdf', bbox_inches='tight')
    plt.close()

def plot_confusion_matrix(y_true, y_pred, output_dir='plots'):
    """Create confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    labels = ['1 Remnant', '2 Remnants']
    
    fig, ax = plt.subplots(figsize=(5, 4.5))
    
    # Create heatmap with proper styling
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels,
                cbar=False, ax=ax,
                annot_kws={'size': BASE_FONT_SIZE})
    
    # Labels with LaTeX
    ax.set_xlabel(r'$\textbf{Predicted outcome}$')
    ax.set_ylabel(r'$\textbf{True outcome}$')
    ax.set_title(r'{Remnant count classification}')
    
    # Adjust tick labels
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position('top')
    ax.tick_params(axis='both', which='both', length=0)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/confusion_matrix.pdf', bbox_inches='tight')
    plt.close()

def plot_feature_importance(model, feature_names, output_dir='plots'):
    """Plot feature importance with LaTeX math symbols"""
    importance = model.feature_importances_
    indices = np.argsort(importance)
    
    # Map feature names to LaTeX symbols
    latex_labels = {
        'Mini1': r'm_1',
        'Mini2': r'm_2',
        'Vrel_inf': r'v_\infty',
        'ImpParam': r'b',
        'total_mass': r'M_{\rm tot}',
        'mass_ratio': r'q',
        'kinetic_energy': r'E_{\rm kin}',
        'angular_momentum': r'L',
        'binding_energy': r'E_{\rm bind}'
    }
    
    # Original features to highlight
    original_features = ['Mini1', 'Mini2', 'Vrel_inf', 'ImpParam']
    
    formatted_labels = []
    is_original = []
    
    for i in indices:
        if i < len(feature_names):
            feature = feature_names[i]
            original = feature in original_features
            is_original.append(original)
            
            if feature in latex_labels:
                formatted_labels.append(f"${latex_labels[feature]}$")
            
            # Handle polynomial terms like "b^2" or "b 2"
            elif ' ' in feature:  
                parts = feature.split()
                if len(parts) == 2:
                    # Handle squared terms
                    if parts[1] == '^2' or parts[1] == '2':
                        base = latex_labels.get(parts[0], f"\\mathrm{{{parts[0]}}}")
                        formatted_labels.append(f"${base}^{{2}}$")
                    
                    # Handle interaction terms
                    else:
                        part1 = latex_labels.get(parts[0], f"\\mathrm{{{parts[0]}}}")
                        part2 = latex_labels.get(parts[1], f"\\mathrm{{{parts[1]}}}")
                        formatted_labels.append(f"${part1} \\cdot {part2}$")
                
                else:
                    formatted_labels.append(f"\\texttt{{{feature}}}")
            
            # Handle caret-style exponents
            elif '^' in feature:
                base, exp = feature.split('^')
                base_label = latex_labels.get(base, f"\\mathrm{{{base}}}")
                formatted_labels.append(f"${base_label}^{{{exp}}}$")
            
            else:
                formatted_labels.append(f"\\texttt{{{feature}}}")
    indices = np.argsort(importance)
    
    # Map feature names to LaTeX symbols
    latex_labels = {
        'Mini1': r'm_1',
        'Mini2': r'm_2',
        'Vrel_inf': r'v_\infty',
        'ImpParam': r'b',
        'total_mass': r'M_{\rm tot}',
        'mass_ratio': r'q',
        'kinetic_energy': r'E_{\rm kin}',
        'angular_momentum': r'L',
        'binding_energy': r'E_{\rm bind}'
    }
    
    # Original features to highlight
    original_features = ['Mini1', 'Mini2', 'Vrel_inf', 'ImpParam']
    
    formatted_labels = []
    is_original = []
    
    for i in indices:
        if i < len(feature_names):
            feature = feature_names[i]
            original = feature in original_features
            is_original.append(original)
            
            if feature in latex_labels:
                formatted_labels.append(f"${latex_labels[feature]}$")
            
            # Handle polynomial terms like "b^2" or "b 2"
            elif ' ' in feature:  
                parts = feature.split()
                if len(parts) == 2:
                    # Handle squared terms
                    if parts[1] == '^2' or parts[1] == '2':
                        base = latex_labels.get(parts[0], f"\\mathrm{{{parts[0]}}}")
                        formatted_labels.append(f"${base}^{{2}}$")
                    
                    # Handle interaction terms
                    else:
                        part1 = latex_labels.get(parts[0], f"\\mathrm{{{parts[0]}}}")
                        part2 = latex_labels.get(parts[1], f"\\mathrm{{{parts[1]}}}")
                        formatted_labels.append(f"${part1} \\cdot {part2}$")
                
                else:
                    formatted_labels.append(f"\\texttt{{{feature}}}")
            
            # Handle caret-style exponents
            elif '^' in feature:
                base, exp = feature.split('^')
                base_label = latex_labels.get(base, f"\\mathrm{{{base}}}")
                formatted_labels.append(f"${base_label}^{{{exp}}}$")
            
            else:
                formatted_labels.append(f"\\texttt{{{feature}}}")

#def plot_roc_curve(y_true, y_proba, model, output_dir='plots'):
#    """Create ROC curve plot with threshold markers using stored model thresholds"""
#    fpr, tpr, thresholds = roc_curve(y_true, y_proba[:, 1])
#    roc_auc = auc(fpr, tpr)
#    
#    fig, ax = plt.subplots(figsize=(6, 5))
#    
#    # Get stored threshold values from the model
#    if 'thresholds' in model:
#        threshold_data = model['thresholds']
#    else:
#        # Fallback to calculating thresholds if not stored in model
#        threshold_data = {
#            '0p5': 0.5,
#            'optimal': thresholds[np.argmin(np.sqrt((0 - fpr)**2 + (1 - tpr)**2))],
#            'youden': thresholds[np.argmax(tpr - fpr)]
#        }
#    
#    # Find indices for each threshold method
#    threshold_05_idx = np.argmin(np.abs(thresholds - threshold_data['0p5']))
#    optimal_idx = np.argmin(np.abs(thresholds - threshold_data['optimal']))
#    youden_idx = np.argmin(np.abs(thresholds - threshold_data['youden']))
#    
#    # Get the actual FPR/TPR values at these thresholds
#    threshold_05_fpr = fpr[threshold_05_idx]
#    threshold_05_tpr = tpr[threshold_05_idx]
#    optimal_fpr = fpr[optimal_idx]
#    optimal_tpr = tpr[optimal_idx]
#    youden_fpr = fpr[youden_idx]
#    youden_tpr = tpr[youden_idx]
#    
#    # Plot ROC curve
#    ax.plot(fpr, tpr, color='steelblue', linewidth=2.5, 
#            label=f'ROC curve (AUC = {roc_auc:.3f})')
#    
#    # Plot diagonal reference line
#    ax.plot([0, 1], [0, 1], 'k--', linewidth=1.2, alpha=0.7,
#            label='Random classifier')
#    
#    # Plot threshold points using the exact values from the model
#    ax.scatter(threshold_05_fpr, threshold_05_tpr, s=100, 
#              color='crimson', edgecolor='black', linewidth=0.8, zorder=5,
#              label=f'Threshold = 0.5 ({threshold_05_fpr:.2f}, {threshold_05_tpr:.2f})')
#    
#    ax.scatter(optimal_fpr, optimal_tpr, s=100, 
#              color='forestgreen', edgecolor='black', linewidth=0.8, zorder=5,
#              label=f'Optimal threshold = {threshold_data["optimal"]:.2f} (FPR = {optimal_fpr:.2f}, TPR = {optimal_tpr:.2f})')
#    
#    ax.scatter(youden_fpr, youden_tpr, s=100, 
#              color='darkorange', edgecolor='black', linewidth=0.8, zorder=5,
#              label=f'Max TPR-FPR threshold = {threshold_data["youden"]:.2f} (FPR = {youden_fpr:.2f}, TPR = {youden_tpr:.2f})')
#    
#    # Style improvements
#    ax.set_xlabel('False positive rate')
#    ax.set_ylabel('True positive rate')
#    ax.set_title('Receiver Operating Characteristic (ROC)')
#    ax.set_xlim(-0.02, 1.02)
#    ax.set_ylim(-0.02, 1.02)
#    ax.legend(loc='lower right', frameon=True, framealpha=0.9)
#    
#    # Add grid for better readability
#    ax.grid(True, linestyle='--', alpha=0.3)
#    
#    plt.tight_layout()
#    plt.savefig(f'{output_dir}/roc_curve.pdf', bbox_inches='tight')
#    plt.close()
#
#    # Generate confusion matrices using the exact thresholds from the model
#    plot_optimal_confusion_matrix(y_true, y_proba, threshold_data, output_dir)

def plot_roc_curve(y_true, y_proba, model, output_dir='plots'):
    """Create ROC curve plot with threshold markers using stored model thresholds"""
    # Calculate ROC curve
    fpr, tpr, thresholds = roc_curve(y_true, y_proba[:, 1])
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(6, 5))

    # Get stored threshold values from the model and convert numpy floats to native Python floats
    if 'thresholds' in model:
        threshold_data = {
            '0p5': float(model['thresholds']['0p5']),
            'youden': float(model['thresholds']['youden']),
            'optimal': float(model['thresholds']['optimal'])
        }
        print(f"Using stored thresholds from model: {threshold_data}")
    else:
        # Fallback if thresholds not in model
        threshold_data = {
            '0p5': 0.5,
            'optimal': float(thresholds[np.argmin(np.sqrt((0 - fpr)**2 + (1 - tpr)**2))]),
            'youden': float(thresholds[np.argmax(tpr - fpr)])
        }

    # Find the closest points on ROC curve for each threshold
    threshold_points = {}
    for name, thresh in threshold_data.items():
        idx = np.argmin(np.abs(thresholds - thresh))
        threshold_points[name] = (fpr[idx], tpr[idx], thresh)

    # Plot ROC curve
    ax.plot(fpr, tpr, color='steelblue', linewidth=2.5,
            label=f'ROC curve (AUC = {roc_auc:.3f})')

    # Plot diagonal reference line
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1.2, alpha=0.7,
            label='Random classifier')

    # Plot threshold points with more compact labels
    colors = {'0p5': 'crimson', 'optimal': 'forestgreen', 'youden': 'darkorange'}
    markers = []

    for name, (fp, tp, thresh) in threshold_points.items():
        marker = ax.scatter(fp, tp, s=100, color=colors[name],
                           edgecolor='black', linewidth=0.8, zorder=5)
        markers.append((marker, f'{name} = {thresh:.3f}'))

    # Create custom legend that fits better
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color='steelblue', lw=2.5, label=f'ROC (AUC = {roc_auc:.3f})'),
        Line2D([0], [0], color='k', linestyle='--', lw=1.2, label='Random'),
        Line2D([0], [0], marker='o', color='w', label='Thresholds:',
              markerfacecolor='black', markersize=10)
    ]

    # Add threshold markers to legend
    for name in ['0p5', 'optimal', 'youden']:
        fp, tp, thresh = threshold_points[name]
        legend_elements.append(
            Line2D([0], [0], marker='o', color='w',
                  label=f'{name}: {thresh:.3f}',
                  markerfacecolor=colors[name], markersize=10)
        )

    # Create legend with two columns to save space
    leg = ax.legend(handles=legend_elements, loc='lower right',
                   frameon=True, framealpha=0.9, ncol=2)

    # Adjust layout to prevent legend cutoff
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    # Style improvements
    ax.set_xlabel('False positive rate')
    ax.set_ylabel('True positive rate')
    ax.set_title('Receiver Operating Characteristic (ROC)')
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, linestyle='--', alpha=0.3)

    plt.savefig(f'{output_dir}/roc_curve.pdf', bbox_inches='tight')
    plt.close()

    # Generate confusion matrices
    plot_optimal_confusion_matrix(y_true, y_proba, threshold_data, output_dir)

def plot_optimal_confusion_matrix(y_true, y_proba, threshold_data, output_dir='plots'):
    """Create confusion matrices using the stored optimal and Youden thresholds"""
    # Generate predictions using the exact thresholds from the model
    y_pred_optimal = (y_proba[:, 1] >= threshold_data['optimal']).astype(int)
    y_pred_youden = (y_proba[:, 1] >= threshold_data['youden']).astype(int)
    
    # Compute confusion matrices
    cm_optimal = confusion_matrix(y_true, y_pred_optimal)
    cm_youden = confusion_matrix(y_true, y_pred_youden)
    
    # Create color map
    cmap = sns.color_palette("Blues", as_cmap=True)
    
    # Plot optimal threshold confusion matrix
    fig1, ax1 = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm_optimal, annot=True, fmt='d', cmap=cmap, 
                square=True, cbar=False, ax=ax1,
                annot_kws={"size": TITLE_FONT_SIZE})
    
    ax1.set_title(f'Confusion matrix (Optimal threshold = {threshold_data["optimal"]:.3f})')
    ax1.set_xlabel('Predicted outcome')
    ax1.set_ylabel('True outcome')
    ax1.xaxis.tick_top()
    ax1.xaxis.set_label_position('top')
    ax1.tick_params(axis='both', which='both', length=0)
    ax1.set_xticklabels(['Single remnant', 'Two remnants'])
    ax1.set_yticklabels(['Single remnant', 'Two remnants'])
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/optimal_confusion_matrix.pdf', bbox_inches='tight')
    plt.close()
    
    # Plot Youden threshold confusion matrix
    fig2, ax2 = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm_youden, annot=True, fmt='d', cmap=cmap, 
                square=True, cbar=False, ax=ax2,
                annot_kws={"size": TITLE_FONT_SIZE})
    
    ax2.set_title(f'Confusion matrix (Youden threshold = {threshold_data["youden"]:.3f})')
    ax2.set_xlabel('Predicted outcome')
    ax2.set_ylabel('True outcome')
    ax2.xaxis.tick_top()
    ax2.xaxis.set_label_position('top')
    ax2.tick_params(axis='both', which='both', length=0)
    ax2.set_xticklabels(['Single remnant', 'Two remnants'])
    ax2.set_yticklabels(['Single remnant', 'Two remnants'])
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/youden_confusion_matrix.pdf', bbox_inches='tight')
    plt.close()

def plot_residuals(true_values, pred_values, output_dir='plots'):
    """Plot residuals against true values to check for systematic errors"""
    residuals = pred_values - true_values
    
    # Calculate Mean Absolute Error
    mae = np.mean(np.abs(residuals))
    
    fig, ax = plt.subplots(figsize=(6, 5))
    
    # Scatter plot with color mapping like in plot_mass_loss
    sc = ax.scatter(true_values, residuals, 
                   alpha=0.7, edgecolor='k', linewidth=0.3,
                   c=true_values, cmap='viridis',
                   zorder=1)
    
    # Zero line (perfect prediction reference)
    ax.axhline(y=0, color='r', linestyle='--', alpha=1.0, linewidth=2.0, zorder=2)
    
    # Add MAE text to the plot with higher z-order
    ax.text(0.05, 0.95, f'MAE = {mae:.4f}', transform=ax.transAxes,
            va='top', ha='left',
            bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'),
            zorder=3)
    
    # Labels and colorbar
    ax.set_xlabel('True mass loss fraction')
    ax.set_ylabel('Residuals (predicted - true)')
    ax.set_title('Residual analysis')
    
    # Add colorbar like in plot_mass_loss
    cbar = plt.colorbar(sc)
    cbar.set_label(r'$\Delta M/M_{\rm total}$', rotation=270, labelpad=25)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/residuals_plot.pdf', bbox_inches='tight')
    plt.close()

def main():
    parser = argparse.ArgumentParser(description='Evaluate stellar collision model')
    parser.add_argument('--data', required=True, help='Path to test data file')
    parser.add_argument('--model', required=True, help='Path to trained model file')
    parser.add_argument('--output', default='plots', help='Output directory for plots')
    args = parser.parse_args()
    
    # Create output directory
    Path(args.output).mkdir(exist_ok=True)
    
    # Load data and model
    data, model = load_data_and_model(args.data, args.model)
    
    # Prepare test data
    X_test = data[['Mini1', 'Mini2', 'Vrel_inf', 'ImpParam']]
    y_true = data['Nstar'].apply(lambda x: 0 if x < 2 else 1)
    true_mass_loss = data['dM']
    
    # Make predictions with feature engineering
    y_pred, y_proba, pred_mass_loss, feature_names = make_predictions(model, X_test)
    
    # Generate plots
    plot_mass_loss(true_mass_loss, pred_mass_loss, args.output)
    plot_confusion_matrix(y_true, y_pred, args.output)
    
    # Use the feature names from the engineered features
    if 'classifier' in model:
        plot_feature_importance(model['classifier'], feature_names, args.output)
    
    # Pass the model to plot_roc_curve to access stored thresholds
    plot_roc_curve(y_true, y_proba, model, args.output)
    plot_residuals(true_mass_loss, pred_mass_loss, args.output)
    
    # Print information about the feature engineering used
    feature_type = model.get('feature_engineering', 'none')
    print(f"Model uses feature engineering type: {feature_type}")
    print(f"Number of features after engineering: {len(feature_names)}")
    print(f"Plots saved to {args.output} directory")

if __name__ == '__main__':
    main()
