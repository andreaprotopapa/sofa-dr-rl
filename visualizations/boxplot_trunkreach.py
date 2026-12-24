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

target_path = 'trunkreach_data/concatenated_results_target.npy'
UDR_path = 'trunkreach_data/concatenated_results_UDR.npy'
RFDROPO_path = 'trunkreach_data/concatenated_results_RFDROPO.npy'
BayesSim_path = 'trunkreach_data/concatenated_results_BayesSim.npy'
NPDR_path = 'trunkreach_data/concatenated_results_NPDR.npy'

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
                    'method': ['Target']*5*27,
                    'distance': list(np.load(target_path))
                    })
    
    df_results_udr =  pd.DataFrame({
                    'method': ['UDR']*10*27,
                    'distance': list(np.load(UDR_path))
                    })
    
    df_results_rfdropo =  pd.DataFrame({
                    'method': ['RF-DROPO']*5*27,
                    'distance': list(np.load(RFDROPO_path))
                    })

    df_results_bayessim =  pd.DataFrame({
                    'method': ['BayesSim']*5*27,
                    'distance': list(np.load(BayesSim_path))
                    })
    
    df_results_npdr =  pd.DataFrame({
                    'method': ['NPDR']*5*27,
                    'distance': list(np.load(NPDR_path))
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

    plt.ylim(-5, 45)
    plt.tick_params(axis='y', labelsize=fontsize_ticks)
    plt.tick_params(axis='x', labelsize=fontsize_label)
    plt.xlabel('')
    plt.ylabel('Goal Distance (mm)', fontsize=fontsize_label-10)
    plt.tight_layout()
    if args.save_plot:
        plt.savefig(os.path.join(args.savedir, 'boxplot_trunkreach_distance.pdf'), bbox_inches="tight")
    plt.show()

if __name__ == '__main__':
    main()