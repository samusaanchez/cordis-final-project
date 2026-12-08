"""Revisar solo la presentación de figuras desde CSV existentes. No evalúa modelos."""
from pathlib import Path
import ast
import pandas as pd
import matplotlib.pyplot as plt

def figuras(resultados, figuras):
    resultados, figuras = Path(resultados), Path(figuras)
    t = pd.read_csv(resultados / '07v5_resultados_test_nivel2.csv')
    fig, ax = plt.subplots(figsize=(11, 7), layout='constrained')
    for i, r in t.iterrows():
        color = {'básico': '#1976b6', 'extensión': '#ed7d14', 'baseline': '#777777'}[r['grupo']]
        lo, hi = ast.literal_eval(r['f1_IC95'])
        ax.hlines(i, lo, hi, color=color, lw=2)
        ax.plot(r['f1_macro_test'], i, 'o', color=color)
    ax.set_yticks(range(len(t)), t['modelo']); ax.invert_yaxis()
    ax.set_xlabel('Macro F1 on test (point: observed; line: 95% bootstrap interval)', fontsize=10)
    ax.set_title('Level 2: basic models, metadata extension and baseline')
    ax.grid(axis='x', alpha=.15)
    fig.savefig(figuras / '07v5_model_comparison_test_revisada.png', dpi=150, bbox_inches='tight'); plt.close(fig)
    t = pd.read_csv(resultados / '07v5_por_clase_mejor_basico.csv', index_col=0).sort_values('f1-score')
    fig, ax = plt.subplots(figsize=(13, 12), layout='constrained')
    ax.barh(t.index, t['f1-score'], color='#1976b6')
    ax.tick_params(axis='y', labelsize=9)
    ax.set_xlabel('F1 on test'); ax.set_title('Per-class F1: TF-IDF + logistic regression')
    ax.set_xlim(0, .7); ax.grid(axis='x', alpha=.15)
    fig.savefig(figuras / '07v5_per_class_f1_best_basic_revisada.png', dpi=150, bbox_inches='tight'); plt.close(fig)

if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('resultados'); p.add_argument('figuras'); a = p.parse_args()
    figuras(a.resultados, a.figuras)
