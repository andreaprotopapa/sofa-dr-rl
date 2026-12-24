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
import argparse
from matplotlib.patches import Circle


fontsize_title = 40
fontsize_label = 55
fontsize_ticks = 45
fontsize_legend = 30

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--savedir', default='./', type=str, help='')
    parser.add_argument('--threshold', default=21.57, type=float, help='Success threshold radius (default: 21.57)')
    parser.add_argument('--save_plot', default=False, type=bool, help='Save the plot')

    return parser.parse_args()

args = parse_args()


def main():
    scatter_plot_rollouts()


def scatter_plot_rollouts():
    """
    Creates a scatter plot showing rollout coordinates for each method,
    with goal point and success threshold circle.
    """
    sns.set(font_scale=1.0)
    linewidth = 5
    figsize = (19, 7.5)
    plt.gcf().set_size_inches(*figsize)

    # Goal point coordinates
    goal_x, goal_y = 80, 65
    
    # Initial position coordinates
    initial_x, initial_y = 0, 100
    
    # Rollout data for each method (25 rollouts each)
    rollout_data = {
        'No-DR': [
            [4.27, 95.19], [4.27, 95.19], [4.27, 95.19], [4.27, 95.19], [4.27, 95.19],
            [2.82, 96.29], [2.82, 96.29], [2.82, 96.29], [2.82, 96.29], [2.82, 96.29],
            [32.21, 82.39], [43.46, 79.99], [38.45, 79.13], [21.13, 82.51], [60.86, 70.11],
            [0, 100], [0, 100], [0, 100], [0, 100], [0, 100],
            [16.61, 92.06], [19.11, 91.93], [15.05, 91.04], [18.72, 90.36], [17.27, 89.84]
        ],
        'UDR': [
            [-0.51, 94.26], [0.14, 95.31], [34.8, 75.04], [37.4, 74.74], [-2.74, 57.24],
            [9.08, 97.82], [15.26, 95.51], [17.07, 97.84], [20.08, 92.28], [15.36, 95.36],
            [3.4, 96.89], [27.59, 72.58], [28.84, 78.47], [28.09, 76.63], [29.82, 78.09],
            [13.63, 94.26], [12.94, 95.2], [12.45, 93.86], [15.56, 94.03], [13.61, 94.37],
            [23.36, 83.31], [3.18, 98.86], [16.55, 84.82], [3.18, 98.86], [12.85, 90.32]
        ],
        'BayesSim': [
            [89.34, 75.83], [77.43, 82.73], [87.89, 75.78], [58.06, 70.05], [87.28, 71.36],
            [2.31, 97.79], [2.31, 97.79], [2.31, 97.79], [2.31, 97.79], [2.31, 97.79],
            [12.97, 97.17], [15.03, 99.04], [9.67, 97.23], [8.22, 98.3], [8.99, 97.74],
            [1.7, 98.42], [1.7, 98.42], [1.7, 98.42], [1.7, 98.42], [1.7, 98.42],
            [17.07, 95.1], [16.11, 93.09], [18.99, 92.99], [18.43, 93.65], [17.87, 93.23]
        ],
        'NPDR': [
            [58.03, 78.06], [54.88, 71.09], [57.39, 79.79], [63.81, 68.82], [54.63, 68.17],
            [34.81, 75.18], [43.92, 77.62], [48.52, 82.3], [29.21, 92.62], [28.05, 90.27],
            [33.33, 77.72], [16.1, 90.41], [21.45, 84.61], [21.34, 89.48], [31.49, 84.55],
            [41.99, 84.41], [44.92, 82.13], [40.7, 75.22], [40.16, 84.67], [48.73, 78.16],
            [55.94, 67.24], [40.29, 68.94], [61.21, 81.78], [58.85, 80], [57.14, 79.65]
        ],
        'RF-DROPO': [
            [33.41, 90.08], [30.54, 95.86], [30.46, 93.05], [22.5, 90.44], [33.75, 90.06],
            [67.07, 70.84], [69.97, 72.48], [89.89, 76.78], [60.06, 68.05], [67.45, 67.29],
            [75.71, 70.12], [66.45, 74.06], [68.07, 73.84], [68.97, 73.48], [64.45, 69.29],
            [29.57, 94.96], [30.87, 94.66], [28.12, 94.16], [30.22, 94.86], [25.28, 89.48],
            [64.16, 66.56], [72.26, 66.17], [72.94, 56.65], [58.55, 68.81], [65.32, 75.85]
        ]
    }

    # Color palette for methods (same as boxplot visualization)
    colors = {
        'RF-DROPO': '#1976D2',
        'Target': '#D32F2F',
        'UDR': '#F57C00',
        'NPDR': '#FBC02D',
        'BayesSim': '#388E3C',
        'No-DR': '#9C27B0'  # Fixed capitalization to match CSV
    }

    # Create scatter plot
    for method, rollouts in rollout_data.items():
        x_coords = [rollout[0] for rollout in rollouts]
        y_coords = [rollout[1] for rollout in rollouts]
        
        plt.scatter(x_coords, y_coords, 
                   c=colors[method], 
                   label=method, 
                   alpha=0.75, 
                   s=300,
                   edgecolors='black',
                   linewidth=1.5)

    # Plot goal point
    plt.scatter(goal_x, goal_y, 
               c='green', 
               s=500, 
               marker='*', 
               label='Goal Point',
               edgecolors='black',
               linewidth=1,
               zorder=5)
    
    # Plot initial position
    plt.scatter(initial_x, initial_y, 
               c='lightgray', 
               s=300, 
               marker='s', 
               label='Initial Position',
               edgecolors='black',
               linewidth=1,
               zorder=5)
    
    # Calculate success rates
    success_rates = {}
    for method, rollouts in rollout_data.items():
        successes = 0
        for rollout in rollouts:
            distance = np.sqrt((rollout[0] - goal_x)**2 + (rollout[1] - goal_y)**2)
            if distance <= args.threshold:
                successes += 1
        success_rate = (successes / len(rollouts)) * 100
        success_rates[method] = success_rate
        print(f"{method}: {success_rate:.1f}% success rate ({successes}/{len(rollouts)})")

    # Customize plot
    plt.xlabel('X Coordinate', fontsize=fontsize_label-10)
    plt.ylabel('Z Coordinate', fontsize=fontsize_label-10)
    
    plt.tick_params(axis='both', labelsize=fontsize_ticks)
    plt.legend(fontsize=fontsize_legend, loc='center left', bbox_to_anchor=(1.02, 0.5), 
               frameon=True, fancybox=True, shadow=True, 
               facecolor='white', edgecolor='black')
    
    # Set axis limits with some padding
    all_x = [coord[0] for rollouts in rollout_data.values() for coord in rollouts] + [goal_x]
    all_y = [coord[1] for rollouts in rollout_data.values() for coord in rollouts] + [goal_y]
    
    plt.xlim(min(all_x) - 5, max(all_x) + 5)
    plt.ylim(min(all_y) - 5, max(all_y) + 5)
    
    # Invert y-axis
    plt.gca().invert_yaxis()
    
    # Add scale bar in bottom right corner using axis coordinates
    ax = plt.gca()
    
    # Get the current axis limits
    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()
    
    # Calculate scale bar position in axis coordinates (0-1)
    scale_x_axis = 0.65  # 85% from left edge
    scale_y_axis = 0.15  # 15% from bottom edge
    scale_length_data = 30.5  # Cube side length (30.5 mm)
    
    # Convert axis coordinates to data coordinates
    scale_x_data = x_min + scale_x_axis * (x_max - x_min)
    scale_y_data = y_min + scale_y_axis * (y_max - y_min)
    
    # Draw scale bar line
    plt.plot([scale_x_data, scale_x_data + scale_length_data], [scale_y_data, scale_y_data], 
             color='black', linewidth=3, zorder=6)
    
    # Add vertical caps at the ends of the scale bar
    cap_height = 2  # Height of the caps in coordinate units
    plt.plot([scale_x_data, scale_x_data], [scale_y_data - cap_height, scale_y_data + cap_height], 
             color='black', linewidth=3, zorder=6)
    plt.plot([scale_x_data + scale_length_data, scale_x_data + scale_length_data], 
             [scale_y_data - cap_height, scale_y_data + cap_height], 
             color='black', linewidth=3, zorder=6)
    
    # Add scale bar text
    plt.text(scale_x_data + scale_length_data/2, scale_y_data - (y_max - y_min) * 0.02, 
             f'{scale_length_data} mm', 
             ha='center', va='top', 
             fontsize=fontsize_ticks-10)
    
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Save plot
    if args.save_plot:
        plt.savefig(os.path.join(args.savedir, f'scatter_rollouts_real_threshold_{args.threshold}.pdf'), 
                bbox_inches="tight")
    plt.show()


if __name__ == '__main__':
    main() 