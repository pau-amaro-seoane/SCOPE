#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stellar Collision Outcome Evaluation Toolkit (SCOPE-EVAL)
========================================================

A comprehensive evaluation system for machine learning models predicting stellar
collision outcomes. This tool generates publication-ready diagnostic plots and
metrics to assess model performance on:

1. Remnant Count Classification (1 vs 2 remnants)
   - Confusion matrices
   - Classification metrics
   
2. Mass Loss Regression
   - Predicted vs true mass loss
   - RMSE and R² scores
   
3. Feature Importance Analysis
   - Relative importance of physical parameters
   - LaTeX-formatted mathematical notation

Key Features:
- LaTeX-quality typography with Times New Roman
- Configurable font sizing hierarchy
- Seaborn "white" style with subtle grid
- Vector PDF output for publications
- Automatic directory creation for results
- Thread-safe non-interactive backend (Agg)

Usage:
  $ python evaluate_model.py --data summary.txt --model stellar_collision_model.pkl --output plots_evaluate_model

Required Inputs:
  --data    : Path to test data file (space-separated format)
  --model   : Path to trained model pickle file
  --output  : Directory to save plots (default: plots/)

Outputs:
  - mass_loss_comparison.pdf
  - confusion_matrix.pdf  
  - feature_importance.pdf

Author: Pau Amaro Seoane
Email: amaro@riseup.net

Copyright (c) 2025, Pau Amaro Seoane
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice,
   this list of conditions and the following disclaimer.
   
2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.
   
3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software
   without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
"""

import numpy as np
import pandas as pd
# Set non-interactive backend first
import matplotlib
matplotlib.use('Agg')  # Must be before other matplotlib imports
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, r2_score, confusion_matrix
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
            
        return data, model
    
    except Exception as e:
        print(f"Error loading data or model: {e}")
        raise

def make_predictions(model, X_test):
    """Generate predictions from the model"""
    # Classification predictions
    y_pred = model['classifier'].predict(X_test)
    y_proba = model['classifier'].predict_proba(X_test)
    
    # Regression predictions
    mass_pred = model['regressor'].predict(X_test)
    
    return y_pred, y_proba, mass_pred

#def plot_mass_loss(true_mass_loss, pred_mass_loss, output_dir='plots'):
#    """Create mass loss comparison plot with LaTeX formatting"""
#    fig, ax = plt.subplots(figsize=(6, 5))
#    
#    # Scatter plot with proper LaTeX labels
#    sc = ax.scatter(true_mass_loss, pred_mass_loss, 
#                   alpha=0.7, edgecolor='k', linewidth=0.3,
#                   c=true_mass_loss, cmap='Paired')
#    
#    # Perfect prediction line
#    lims = [min(true_mass_loss.min(), pred_mass_loss.min()) * 0.9,
#            max(true_mass_loss.max(), pred_mass_loss.max()) * 1.1]
#    ax.plot(lims, lims, 'r--', alpha=0.7, zorder=0, linewidth=1.5)
#    
#    # Labels with LaTeX
#    ax.set_xlabel(r'True mass loss fraction $\Delta M/M_{\rm total}$')
#    ax.set_ylabel(r'Predicted mass loss fraction $\Delta M/M_{\rm total}$')
#    ax.set_title(r'Mass loss prediction accuracy')
#    
#    # Add colorbar
#    cbar = plt.colorbar(sc)
#    cbar.set_label(r'$\Delta M/M_{\rm total}$', rotation=270, labelpad=25)
#    
#    # Add metrics with proper formatting
#    rmse = np.sqrt(mean_squared_error(true_mass_loss, pred_mass_loss))
#    r2 = r2_score(true_mass_loss, pred_mass_loss)
#    ax.text(0.05, 0.95, 
#            r'$\rm{RMSE} = %.4f$' '\n' r'$R^2 = %.4f$' % (rmse, r2),
#            transform=ax.transAxes, 
#            va='top', ha='left',
#            bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
#    
#    plt.tight_layout()
#    plt.savefig(f'{output_dir}/mass_loss_comparison.pdf', bbox_inches='tight')
#    plt.close()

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
    ax.plot(lims, lims, 'r--', alpha=0.7, linewidth=1.5,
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
    ax.set_xlabel(r'\textbf{Predicted outcome}')
    ax.set_ylabel(r'\textbf{True outcome}')
    ax.set_title(r'Remnant count classification')
    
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
        'Mini1': r'$m_1\,(M_\odot)$',
        'Mini2': r'$m_2\,(M_\odot)$',
        'Vrel_inf': r'$v_\infty/v_{\rm esc}$',
        'ImpParam': r'$b$'
    }
    
    labels = [latex_labels.get(f, f) for f in feature_names[indices]]
    
    fig, ax = plt.subplots(figsize=(6, 3))
    
    # Horizontal bar plot
    bars = ax.barh(range(len(indices)), importance[indices],
                  color='steelblue', edgecolor='black', linewidth=0.7)
    
    # Annotate values
    for i, (v, bar) in enumerate(zip(importance[indices], bars)):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                f'{v:.3f}', va='center', ha='left')
    
    # Labels and ticks
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels(labels)
    ax.set_xlabel(r'\textbf{Relative importance}')
    ax.set_xlim(0, importance.max() * 1.2)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/feature_importance.pdf', bbox_inches='tight')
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
    
    # Make predictions
    y_pred, y_proba, pred_mass_loss = make_predictions(model, X_test)
    
    # Generate plots
    plot_mass_loss(true_mass_loss, pred_mass_loss, args.output)
    plot_confusion_matrix(y_true, y_pred, args.output)
    plot_feature_importance(model['classifier'], X_test.columns.values, args.output)
    
    print(f"Plots saved to {args.output} directory")

if __name__ == '__main__':
    main()
