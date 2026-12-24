import sys
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
import pandas as pd
import matplotlib.ticker as ticker
import pdb
import argparse


fontsize_title = 40
fontsize_label = 55
fontsize_ticks = 45
fontsize_legend = 30

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--savedir', default='.', type=str, help='')
    parser.add_argument('--csvfile', default='results_25_rollouts.csv', type=str, help='CSV file in real_data directory to plot')
    parser.add_argument('--save_plot', default=False, type=bool, help='Save the plot')
    return parser.parse_args()

args = parse_args()


def main():
    violin_plot_from_df()


def violin_plot_from_df():
    """
    Reads a CSV file with columns 'method' and 'distance', and generates a violin plot grouped by method.
    """
    sns.set(font_scale=1.0)
    linewidth = 5
    figsize = (19, 7.5)
    plt.gcf().set_size_inches(*figsize)

    # Load data from the specified CSV file in real_data directory
    csv_path = os.path.join('real_data', args.csvfile)
    if not os.path.exists(csv_path):
        print(f"CSV file {csv_path} does not exist.")
        sys.exit(1)
    df_wide = pd.read_csv(csv_path)

    # Expect first column to be 'Method', rest are run values
    if df_wide.columns[0].lower() != 'method':
        print("First column must be 'Method' (case-insensitive).")
        sys.exit(1)

    # Melt to long format: columns 'method' and 'distance'
    df_results = df_wide.melt(id_vars=[df_wide.columns[0]], var_name='run', value_name='distance')
    df_results = df_results.rename(columns={df_wide.columns[0]: 'method'})

    # Remove NaN or missing values if any
    df_results = df_results.dropna(subset=['distance'])

    df_metric_to_plot = 'distance'
    df_group_by = 'method'

    # Optional: set a color palette if you want to keep the same colors for known methods
    my_palette = {
        'RF-DROPO': '#1976D2',
        'Target': '#D32F2F',
        'UDR': '#F57C00',
        'NPDR': '#FBC02D',
        'BayesSim': '#388E3C',
        'No-DR': '#9C27B0'  # Fixed capitalization to match CSV
    }

    # Use palette only for known methods, otherwise default
    palette = my_palette if set(df_results['method']).issubset(my_palette.keys()) else None

    # Create violin plot without inner elements first
    ax = sns.violinplot(x=df_group_by, y=df_metric_to_plot, data=df_results, palette=palette, inner=None)
    
    # Add custom box plots on top with larger elements
    for i, method in enumerate(df_results['method'].unique()):
        method_data = df_results[df_results['method'] == method]['distance']
        if len(method_data) > 0:
            # Calculate statistics
            median = method_data.median()
            mean = method_data.mean()
            q1 = method_data.quantile(0.25)
            q3 = method_data.quantile(0.75)

            # Plot mean as a large black diamond
            ax.plot(i, mean, 'D', color='black', markersize=18, zorder=10)
            
            # Plot median as a large white circle
            ax.plot(i, median, 'o', color='white', markersize=20, markeredgecolor='black', 
                   markeredgewidth=3, zorder=10)
            
            # Plot box plot elements
            ax.plot([i, i], [q1, q3], color='black', linewidth=4, zorder=9)
            ax.plot([i-0.1, i+0.1], [q1, q1], color='black', linewidth=4, zorder=9)
            ax.plot([i-0.1, i+0.1], [q3, q3], color='black', linewidth=4, zorder=9)

    plt.xlabel('')
    plt.tick_params(axis='y', labelsize=fontsize_ticks)
    plt.tick_params(axis='x', labelsize=fontsize_label)
    plt.ylabel('Goal Distance (mm)', fontsize=fontsize_label-10)
    plt.yscale('log')
    
    # Set y-axis limits to start from a small positive value since distances are always positive
    y_min = df_results['distance'].min()
    y_max = df_results['distance'].max()
    plt.ylim(bottom=max(0.1, y_min * 0.8), top=y_max * 1.2)
    
    plt.tight_layout()
    if args.save_plot:
        plt.savefig(os.path.join(args.savedir, f'violin_trunkpush_distance_real_{args.csvfile.split(".")[0]}.pdf'), bbox_inches="tight")
    plt.show()


if __name__ == '__main__':
    main() 