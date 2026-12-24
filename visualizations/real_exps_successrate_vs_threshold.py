import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
import os
import argparse

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--savedir', default='./', type=str, help='Directory to save the plots')
    parser.add_argument('--save_plot', default=False, type=bool, help='Save the plot')
    return parser.parse_args()

args = parse_args()

# Font sizes (same as boxplot script)
fontsize_title = 40
fontsize_label = 55
fontsize_ticks = 45
fontsize_legend = 30

thresholds = [10.0, 15.25, 20.0, 21.57, 25.0, 30.0]
methods = ['No-DR', 'UDR', 'BayesSim', 'NPDR', 'RF-DROPO']
data = {
    'No-DR':     [0.0, 0.0, 4.0, 4.0, 4.0, 4.0],
    'UDR':       [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    'BayesSim':  [4.0, 12.0, 16.0, 16.0, 20.0, 20.0],
    'NPDR':      [0, 0, 4.0, 4.0, 8.0, 36.0],
    'RF-DROPO':  [8.0, 32.0, 52.0, 56, 60.0, 60.0],
}

# Color palette (same as boxplot script)
colors = {
    'RF-DROPO': '#1976D2',
    'Target': '#D32F2F',
    'UDR': '#F57C00',
    'NPDR': '#FBC02D',
    'BayesSim': '#388E3C',
    'No-DR': '#9C27B0'
}

# Set up plot with same configuration as boxplot
plt.style.use('default')  # Use default white background
linewidth = 5
figsize = (19, 7.5)
plt.gcf().set_size_inches(*figsize)

for method in methods:
    plt.plot(thresholds, data[method], label=method, marker='o', color=colors[method], linewidth=8, markersize=12)

# Add dashed vertical lines for specific thresholds
plt.axvline(x=15.25, color='#E64A19', linestyle='--', linewidth=5, alpha=0.7)
plt.axvline(x=21.57, color='#0288D1', linestyle='--', linewidth=5, alpha=0.7)

plt.xlabel('Success Threshold (mm)', fontsize=fontsize_label-10)
plt.ylabel('Success Rate (%)', fontsize=fontsize_label-10)

plt.tick_params(axis='both', labelsize=fontsize_ticks)
plt.legend(fontsize=fontsize_legend, loc='best')

plt.grid(True, alpha=0.3)
plt.tight_layout()

if args.save_plot:
    plt.savefig(os.path.join(args.savedir, 'successrate_vs_thresholds.pdf'), bbox_inches="tight")
plt.show()
