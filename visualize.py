"""Regenerate aggregate figures from the saved evaluation and optional catalog."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from src.model import ROOT, DATA_PATH, FEATURES, load_catalog, fit_demo_model


def save(fig, name, output):
    fig.tight_layout()
    fig.savefig(output / name, dpi=180, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def visualize(results, output, data):
    output.mkdir(parents=True, exist_ok=True)
    records = json.loads(results.read_text())
    winner = next(r for r in records if 'test' in r)
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    ranked = sorted(records, key=lambda r: r['cv'])
    fig, ax = plt.subplots(figsize=(8.1, 4.4))
    y = np.arange(len(ranked))
    values = [r['cv']*100 for r in ranked]
    ax.barh(y, values, xerr=[r['cv_sd']*100 for r in ranked], capsize=3,
            color=['#237d80' if r['name']==winner['name'] else '#9ab1c6' if r['name']!='Baseline' else '#b8bec5' for r in ranked])
    ax.set_yticks(y, [r['name'] for r in ranked]); ax.set_xlim(0, 100)
    ax.set_xlabel('Mean CV accuracy (%)'); ax.set_title('Classifier comparison | 5-fold stratified CV', loc='left', fontweight='bold')
    for i, v in enumerate(values): ax.text(v+ranked[i]['cv_sd']*100+1, i, f'{v:.1f}%', va='center', fontsize=9)
    ax.grid(axis='x', alpha=.2); ax.set_axisbelow(True)
    fig.text(.5, .01, 'Error bars: standard deviation across the five folds (not confidence intervals).', ha='center', fontsize=9)
    fig.subplots_adjust(bottom=.17); save(fig,'model_comparison.png',output)
    matrix = np.asarray(winner['test']['confusion']); labels = winner['test']['labels']
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(matrix, cmap='Blues', vmin=0, vmax=matrix.max())
    ax.set_xticks(range(len(labels)), labels); ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel('Predicted mood'); ax.set_ylabel('Catalog mood label')
    ax.set_title(f"{winner['name']} | historical test split (n={matrix.sum()})", loc='left', fontweight='bold')
    for i,j in np.ndindex(matrix.shape): ax.text(j,i,str(matrix[i,j]),ha='center',va='center',color='white' if matrix[i,j]>matrix.max()/2 else '#152d45',fontsize=14)
    fig.colorbar(im, ax=ax, shrink=.8, label='Tracks'); save(fig,'confusion_matrix.png',output)
    if data.exists():
        df=load_catalog(data)
        model=fit_demo_model(df)
        importance=model.named_steps['model'].feature_importances_
        order=np.argsort(importance)
        fig,ax=plt.subplots(figsize=(7,4))
        ax.barh(np.array(FEATURES)[order],importance[order],color='#237d80')
        ax.set(xlabel='Mean decrease in impurity',title='Random Forest | feature importance')
        ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True);save(fig,'feature_importance.png',output)

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=ROOT/'results/model_evaluation.json')
    parser.add_argument('--output',type=Path,default=ROOT/'figures')
    parser.add_argument('--data',type=Path,default=DATA_PATH)
    args=parser.parse_args();visualize(args.results,args.output,args.data)
