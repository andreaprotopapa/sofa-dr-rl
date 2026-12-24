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
    parser.add_argument('--savedir', default='./', type=str, help='')
    parser.add_argument('--save_plot', default=False, type=bool, help='')

    return parser.parse_args()

args = parse_args()

def main():
    box_plot_from_df()



def box_plot_from_df():
    sns.set(font_scale=1.0)
    linewidth = 5
    figsize = (19, 7.5)
    plt.gcf().set_size_inches(*figsize)

    x_label = 'x axis'
    y_label = 'y axis'

    df_results_target =  pd.DataFrame({
                    'method': ['Target']*5,
                    'distance': [3.040000, 1.567990, 1.137626, 1.101722, 1.647132]
                    })
    
    df_results_udr =  pd.DataFrame({
                    'method': ['UDR']*10,
                    'distance': [31.141101, 7.230000, 45.839000, 10.230000, 40.630000, 78.497400, 19.660000, 38.668000, 8.389000, 11.057270]
                    })
    
    df_results_rfdropo =  pd.DataFrame({
                    'method': ['RF-DROPO']*5,
                    'distance': [2.20265, 1.52459696382563, 1.86549689304659, 2.0678983909029, 2.74759969194294]
                    })

    df_results_bayessim =  pd.DataFrame({
                    'method': ['BayesSim']*5,
                    'distance': [29.534026, 3.972547, 25.722773, 45.039026, 37.631404]
                    })
    
    df_results_npdr =  pd.DataFrame({
                    'method': ['NPDR']*5,
                    'distance': [4.326662029, 1.63912631, 6.1420275, 6.104059164, 3.266460841]
                    })
    
    
    
    
    
    df_results = pd.concat([df_results_target, df_results_udr, df_results_bayessim, df_results_npdr, df_results_rfdropo], ignore_index=True, sort=False)

    df_metric_to_plot = 'distance'
    df_group_by = 'method'


    my_palette = {"RF-DROPO": "#1976D2",
                "Target": "#D32F2F",
                "UDR":"#F57C00",
                "NPDR":"#FBC02D",
                "BayesSim": "#388E3C"}

    sns.boxplot(x=df_group_by, y=df_metric_to_plot, data=df_results, palette=my_palette, fliersize=0)

    plt.xlabel('')
    plt.tick_params(axis='y', labelsize=fontsize_ticks)
    plt.tick_params(axis='x', labelsize=fontsize_label)
    plt.ylabel('Goal Distance (mm)', fontsize=fontsize_label-10)
    plt.yscale('log')
    plt.tight_layout()
    if args.save_plot:
        plt.savefig(os.path.join(args.savedir, 'boxplot_trunkpush_distance.pdf'), bbox_inches="tight")
    plt.show()

45
if __name__ == '__main__':
    main()