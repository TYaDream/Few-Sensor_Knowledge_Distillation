"""Draw the public FSKD results from the packaged result tables."""

import argparse
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parent
COLORS = {'GRU': '#216984', 'LSTM': '#b75c43'}


def read_table(name):
    with (ROOT / 'results' / name).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def means(rows, score):
    grouped = {}
    for row in rows:
        grouped.setdefault(row['task'], []).append(float(row[score]))
    return {task: mean(values) for task, values in grouped.items()}


def public_tasks():
    rows = read_table('single_sensor.csv')
    fig, axes = plt.subplots(2, 1, figsize=(9.4, 6), layout='constrained')
    for ax, dataset, title, unit in zip(axes, ('classification', 'regression'),
                                       ('Gas classification', 'Dynamic mixture regression'), ('Accuracy', 'nRMSE')):
        for offset, encoder in ((-.18, 'GRU'), (.18, 'LSTM')):
            tasks = means((r for r in rows if r['dataset'] == dataset and r['backbone'] == encoder), 'score')
            ordered = sorted(tasks, key=lambda task: int(task.lstrip('CLRSTM')))
            ax.bar([i + offset for i in range(8)], [tasks[task] for task in ordered],
                   width=.33, color=COLORS[encoder], label=encoder)
        ax.set(title=title, ylabel=unit)
        labels = ([f'S{i}' for i in range(1, 9)] if dataset == 'classification'
                  else [f'S{i}' for i in range(1, 5)] * 2)
        ax.set_xticks(range(8), labels)
        if dataset == 'classification':
            ax.yaxis.set_major_formatter(PercentFormatter(1.))
            ax.set_ylim(0, 1)
        else:
            ax.axvline(3.5, color='.65', linewidth=.8)
            for center, gas in ((1.5, 'Ethylene–CO'), (5.5, 'Ethylene–methane')):
                ax.text(center, -.14, gas, transform=ax.get_xaxis_transform(), ha='center', va='top')
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
    axes[0].legend(frameon=False, ncol=2, loc='upper left', bbox_to_anchor=(0, 1.14))
    return fig


def public_representation():
    curve = read_table('classification_learning_curve.csv')
    agreement = read_table('neighborhood_agreement.csv')
    fig, (loss, geometry) = plt.subplots(1, 2, figsize=(9.4, 3.7), layout='constrained')
    epochs = [int(r['epoch']) for r in curve]
    for name, label, color in (('train_ce', 'Training', '#216984'), ('validation_ce', 'Validation', '#b75c43')):
        loss.plot(epochs, [float(r[name]) for r in curve], label=label, color=color)
    loss.set(title='CLSTM1 learning curve', xlabel='Epoch', ylabel='Cross-entropy')
    loss.legend(frameon=False)
    k = [int(r['K']) for r in agreement]
    geometry.plot(k, [float(r['agreement']) for r in agreement], marker='o', color='#216984')
    geometry.set(title='Local class agreement in 32 dimensions', xlabel='Number of neighbors',
                 ylabel='Class agreement', xscale='log', xticks=k, xticklabels=k)
    geometry.yaxis.set_major_formatter(PercentFormatter(1.))
    return fig


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'figures' / 'results')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, figure in (('public_tasks', public_tasks()), ('representation', public_representation())):
        for extension in ('png', 'svg'):
            figure.savefig(args.output / f'{name}.{extension}', dpi=220)
        plt.close(figure)
