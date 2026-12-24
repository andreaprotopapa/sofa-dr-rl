import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
import os
import argparse
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--savedir', default='./', type=str, help='Directory to save the plots')
    parser.add_argument('--save_plot', default=False, type=bool, help='Save the plot')
    return parser.parse_args()

args = parse_args()

fontsize_label = 35
fontsize_ticks = 25
fontsize_legend = 30
linewidth_lines = 8
linewidth_lines_h = 4

markersize=0

sns_kwargs = {
    'estimator': 'mean',
    'errorbar': ('ci', 95),
    'linewidth': 4,
    'alpha': 0.8
}

palette = {
    'inference': '#1976D2',
    'groundtruth': '#D32F2F',
    'trunkcube': '#388E3C',
    'trunkfloor': '#FFA000'
}

dynamic_viz = {
    'trunkPoissonRatio': {'dynamic': 'Poisson\'s ratio', 'groundtruth': 0.45, 'search space': [0.4, 0.5]},
    'frictionCoeff': {'dynamic': 'Friction coeff.', 'groundtruth': 0.3, 'search space': [0.01, 1]},
    'cubeMass': {'dynamic': 'Cube mass', 'groundtruth': 0.05, 'search space': [0.005, 1]},
    'trunkYoungModulus': {'dynamic': 'Young\'s modulus', 'groundtruth': 4500, 'search space': [2000, 7000]},
    'trunkMass': {'dynamic': 'Trunk mass', 'groundtruth': 0.42, 'search space': [0.005, 1]},
}

# Load data from CSV files
df_large = pd.read_csv("./dataEfficiency/dataEfficiency_large.csv")
df_small = pd.read_csv("./dataEfficiency/dataEfficiency_small.csv")

fig, axs = plt.subplots(2, len(dynamic_viz), figsize=(25, 10), constrained_layout=True)

for i, (param, info) in enumerate(dynamic_viz.items()):
    ax_large = axs[0, i]
    ax_small = axs[1, i]

    trunkcube_interaction = 8
    trunkfloor_interaction = 5

    # Plot for large setting
    sns.lineplot(data=df_large, x="Number_of_state_transitions", y=param, color=palette['inference'], ax=ax_large, zorder=4, marker='o', markersize=markersize, markeredgewidth=0, **sns_kwargs)
    ax_large.axhline(y=info['groundtruth'], color=palette['groundtruth'], linestyle='--', linewidth=linewidth_lines_h, zorder=3)
    ax_large.axvline(x=trunkcube_interaction, color=palette['trunkcube'], linestyle=':', linewidth=linewidth_lines, zorder=2)
    ax_large.axvline(x=trunkfloor_interaction, color=palette['trunkfloor'], linestyle=':', linewidth=linewidth_lines, zorder=1)
    ax_large.set_ylim(info['search space'])
    ax_large.set_ylabel(info['dynamic'], fontsize=fontsize_label)
    ax_large.set_xlabel("")    
    ax_large.set_xticks([1, 25, 50, 75, 100])
    ax_large.tick_params(labelsize=fontsize_ticks) 
    ax_large.grid()

    # Plot for small setting
    sns.lineplot(data=df_small, x="Number_of_state_transitions", y=param, color=palette['inference'], ax=ax_small, zorder=4, marker='o', markersize=markersize, markeredgewidth=0, **sns_kwargs)
    ax_small.axhline(y=info['groundtruth'], color=palette['groundtruth'], linestyle='--', linewidth=linewidth_lines_h, zorder=3)
    ax_small.axvline(x=trunkcube_interaction, color=palette['trunkcube'], linestyle=':', linewidth=linewidth_lines, zorder=2)
    ax_small.axvline(x=trunkfloor_interaction, color=palette['trunkfloor'], linestyle=':', linewidth=linewidth_lines, zorder=1)
    ax_small.set_ylim(info['search space'])
    ax_small.set_ylabel(info['dynamic'], fontsize=fontsize_label)
    ax_small.set_xlabel("N. transitions", fontsize=fontsize_label)
    ax_small.set_xticks([4, 5, 6, 7, 8, 9, 10])
    ax_small.tick_params(labelsize=fontsize_ticks)
    ax_small.grid()

# Creating a custom legend for the whole figure
custom_lines = [
    Line2D([0], [0], color=palette['inference'], lw=3, label='Inference'),
    Line2D([0], [0], color=palette['groundtruth'], lw=4, linestyle='--', label='Groundtruth'),
    Line2D([0], [0], color=palette['trunkfloor'], lw=5, linestyle=':', label='Trunk-Floor interaction'),
    Line2D([0], [0], color=palette['trunkcube'], lw=5, linestyle=':', label='Trunk-Cube interaction')
]
fig.legend(prop = { "size": fontsize_legend }, handles=custom_lines, loc='lower center', ncol=4, fontsize=fontsize_ticks, bbox_to_anchor=(0.5, -0.1))

if args.save_plot:
    plt.savefig(os.path.join(args.savedir, 'dataEfficiency_comparison_large_small_transposed.pdf'), bbox_inches="tight")
plt.show()
