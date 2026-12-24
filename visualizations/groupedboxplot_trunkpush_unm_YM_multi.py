import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import argparse
import os

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--savedir', default='./', type=str, help='')
    parser.add_argument('--save_plot', default=False, type=bool, help='')

    return parser.parse_args()

args = parse_args()

def main():
    box_plot_from_df()

fontsize_title = 40
fontsize_label = 35
fontsize_ticks = 25
fontsize_legend = 30
fontsize_text = 30

linewidth_lines_h = 7

my_palette = {"RF-DROPO": "#1976D2",
                "Target": "#D32F2F",
                "UDR":"#F57C00",
                "NPDR":"#FBC02D",
                "BayesSim": "#388E3C"}

# Define the dictionaries
df_results_target = {'3150': pd.DataFrame({'method': ['Target']*5, 'distance': [3.040000, 1.567990, 1.137626, 1.101722, 1.647132]}),
                    '3600': pd.DataFrame({'method': ['Target']*5, 'distance': [3.040000, 1.567990, 1.137626, 1.101722, 1.647132]}),
                    '4050': pd.DataFrame({'method': ['Target']*5, 'distance': [3.040000, 1.567990, 1.137626, 1.101722, 1.647132]}),
                    '4500': pd.DataFrame({'method': ['Target']*5, 'distance': [3.040000, 1.567990, 1.137626, 1.101722, 1.647132]}),
                    '4950': pd.DataFrame({'method': ['Target']*5, 'distance': [3.040000, 1.567990, 1.137626, 1.101722, 1.647132]}),
                    '5400': pd.DataFrame({'method': ['Target']*5, 'distance': [3.040000, 1.567990, 1.137626, 1.101722, 1.647132]}),
                    '5850': pd.DataFrame({'method': ['Target']*5, 'distance': [3.040000, 1.567990, 1.137626, 1.101722, 1.647132]})}

df_results_rfdropo = {'3150': pd.DataFrame({'method': ['  RF-DROPO']*5, 'distance': [1.932172304, 3.431369071, 4.627034734, 1.931163038, 6.5546467461]}),
                    '3600': pd.DataFrame({'method': ['  RF-DROPO']*5, 'distance': [5.478298833, 2.747626009, 1.35193431, 2.532595901, 0.9575210258]}),
                    '4050': pd.DataFrame({'method': ['  RF-DROPO']*5, 'distance': [1.819953069, 1.932185091, 2.726999942, 4.997755521, 2.290840545]}),
                    '4500': pd.DataFrame({'method': ['  RF-DROPO']*5, 'distance': [2.20265, 1.524596964, 1.865496893, 2.0678983909029, 2.747599692]}),
                    '4950': pd.DataFrame({'method': ['  RF-DROPO']*5, 'distance': [1.647132144, 0.9885067771, 1.225565064, 8.826325536, 3.991321699]}),
                    '5400': pd.DataFrame({'method': ['  RF-DROPO']*5, 'distance': [1.647132144, 1.439136515, 1.647132144, 3.452371297, 3.09811372]}),
                    '5850': pd.DataFrame({'method': ['  RF-DROPO']*5, 'distance': [29.0348396, 2.764402724, 1.744922493, 2.887993178, 1.526799382]})}

df_results_bayessim = {'3150': pd.DataFrame({'method': ['BayesSim']*5, 'distance': [98.99455951, 8.762594526, 19.47468119, 118.7195632, 34.75195196]}),
                    '3600': pd.DataFrame({'method': ['BayesSim']*5, 'distance': [29.56573264, 33.46139908, 38.66439263, 28.39313873, 12.42462963]}),
                    '4050': pd.DataFrame({'method': ['BayesSim']*5, 'distance': [29.21554413, 21.25256015, 39.81782343, 89.9878761, 39.81782343]}),
                    '4500': pd.DataFrame({'method': ['BayesSim']*5, 'distance': [29.534026, 3.972547, 25.722773, 45.039026, 37.631404]}),
                    '4950': pd.DataFrame({'method': ['BayesSim']*5, 'distance': [40.66026272, 37.94185326, 31.47759248, 10.38036413, 39.81782343]}),
                    '5400': pd.DataFrame({'method': ['BayesSim']*5, 'distance': [32.25643457, 17.83922842, 38.81144146, 28.91439364, 27.90784736]}),
                    '5850': pd.DataFrame({'method': ['BayesSim']*5, 'distance': [7.696698503, 16.19823098, 44.54490046, 42.33570741, 7.640938125]})}

df_results_udr = {'3150': pd.DataFrame({'method': ['UDR']*10, 'distance': [26.62347208, 16.64272946, 13.19942608, 132.9242695, 81.65340105, 23.59777695, 9.50117382, 41.22652376, 39.81782343, 9.796458228]}),
                '3600': pd.DataFrame({'method': ['UDR']*10, 'distance': [22.31728254, 14.615132, 15.57573981, 130.1008493, 85.90413364, 32.18584759, 97.39961113, 24.43516626, 33.37249214, 1.884997845]}),
                '4050': pd.DataFrame({'method': ['UDR']*10, 'distance': [36.42951126, 10.60364344, 21.29834163, 117.898764, 137.227991290, 23.250512430, 10.827934713, 43.987160540, 39.817823426, 8.515051041]}),
                '4500': pd.DataFrame({'method': ['UDR']*10, 'distance': [31.141101, 7.23, 45.839, 10.23, 40.63, 78.4974, 19.66, 38.668, 8.389, 11.05727]}),
                '4950': pd.DataFrame({'method': ['UDR']*10, 'distance': [22.948938909, 9.948697925, 11.344591844, 111.796875553, 26.753116345, 20.120919639, 38.65484679, 39.817823426, 35.03117891, 3.422645215]}),
                '5400': pd.DataFrame({'method': ['UDR']*10, 'distance': [20.734163402, 25.034873717, 14.484718925, 118.902789801, 58.759033441, 51.329409705, 36.46235551, 56.438961351, 39.817823426, 8.767130112]}),
                '5850': pd.DataFrame({'method': ['UDR']*10, 'distance': [15.57495657, 15.45971961, 21.30458087, 66.33480568, 22.4130836, 24.98208172, 14.18721778, 24.10877773, 16.67235187, 4.497309529]})}

df_results_npdr = {'3150': pd.DataFrame({'method': ['NPDR']*5, 'distance': [6.870247293, 4.621142172, 16.4501459, 8.113424558, 9.01234567]}),
                    '3600': pd.DataFrame({'method': ['NPDR']*5, 'distance': [3.431369071, 5.886780401, 5.901887879, 32.60123281, 4.010947813]}),
                    '4050': pd.DataFrame({'method': ['NPDR']*5, 'distance': [3.225313556, 4.989143515, 11.007236776, 5.251573803, 8.690816124]}),
                    '4500': pd.DataFrame({'method': ['NPDR']*5, 'distance':  [4.326662029, 1.63912631, 6.1420275, 6.104059164, 3.266460841]}),
                    '4950': pd.DataFrame({'method': ['NPDR']*5, 'distance': [5.524486015, 6.632321656, 5.581184518, 6.907710069, 4.797404020]}),
                    '5400': pd.DataFrame({'method': ['NPDR']*5, 'distance': [35.160467092, 2.486127984, 1.335491724, 3.067026188, 7.877047456]}),
                    '5850': pd.DataFrame({'method': ['NPDR']*5, 'distance': [2.151383901, 1.287822428, 3.666019685, 8.37978762, 43.48226406]})}

def box_plot_from_df():
    # Create the 'data' dictionary
    data = {'Key': [], 'Method': [], 'Distance': []}

    data_target = df_results_target['4500']['distance']
    
    for key, value in df_results_udr.items():
        for i in range(len(value)):
            data['Key'].append(int(key))
            data['Method'].append('UDR')
            data['Distance'].append(value['distance'][i])

    for key, value in df_results_bayessim.items():
        for i in range(len(value)):
            data['Key'].append(int(key))
            data['Method'].append('BayesSim')
            data['Distance'].append(value['distance'][i])

    for key, value in df_results_npdr.items():
        for i in range(len(value)):
            data['Key'].append(int(key))
            data['Method'].append('NPDR')
            data['Distance'].append(value['distance'][i])

    for key, value in df_results_rfdropo.items():
        for i in range(len(value)):
            data['Key'].append(int(key))
            data['Method'].append('RF-DROPO')
            data['Distance'].append(value['distance'][i])

    # Create the DataFrame
    df_all = pd.DataFrame(data)

    # Draw the grouped boxplot
    sns.set_theme(style="ticks")
    plt.figure(figsize=(19, 10))

    # Add grey background to specific regions
    ax = plt.gca()
    ax.axvspan(2.5, 3.5, alpha=0.3, color='#616161', zorder=0, lw=0)  # Add a grey background from x=2.5 to x=4.5
    ax.axvspan(0.5, 1.5, alpha=0.3, color='#616161', zorder=0, lw=0)
    ax.axvspan(4.5, 5.5, alpha=0.3, color='#616161', zorder=0, lw=0)

    ax.axvspan(1.5, 2.5, alpha=0.1, color='#616161', zorder=0, lw=0)  # Add a grey background from x=2.5 to x=4.5
    ax.axvspan(-0.5, 0.5, alpha=0.1, color='#616161', zorder=0, lw=0)
    ax.axvspan(3.5, 4.5, alpha=0.1, color='#616161', zorder=0, lw=0)
    ax.axvspan(5.5, 6.5, alpha=0.1, color='#616161', zorder=0, lw=0)

    ax.axhline(data_target.mean(), color=my_palette['Target'], linestyle='--', linewidth=linewidth_lines_h, label='Target', zorder=0)

    # BOXPLOT
    sns.boxplot(x="Key", y="Distance", hue="Method", data=df_all, showfliers=False,  palette=my_palette) # showfliers=False
    sns.despine(offset=10, trim=True)

    # Horizontal grid (style="ticks" disables grids by default).
    ax.yaxis.grid(True, which="major", linestyle="-", linewidth=1.4, alpha=0.55, zorder=0)
    ax.set_axisbelow(True)

    # Add text in the center of the grey background
    center_x = 3
    center_y = 130
    ax.text(center_x, center_y, 'Ground truth', ha='center', va='top', fontsize=fontsize_text-5)

    ax.spines['left'].set_bounds(0.70, 170)

    plt.xlabel('Young\'s modulus (kg/(mm·s²))', fontsize=fontsize_label, labelpad=20)
    plt.ylabel('Goal Distance (mm)', fontsize=fontsize_label)
    plt.yscale('log')

    plt.legend(prop = { "size": fontsize_legend }, loc='lower center', ncol=5,bbox_to_anchor=(0.5,-0.42))

    plt.xticks(fontsize=fontsize_ticks)
    plt.yticks(fontsize=fontsize_ticks)
    

    plt.tight_layout()
    plt.subplots_adjust(top=0.95, bottom=0.271, left=0.093, right=0.976)
    
    if args.save_plot:
        plt.savefig(os.path.join(args.savedir, 'grouped_boxplot_trunkcube_unm_ym_distance.pdf'), bbox_inches="tight")

    plt.show()

if __name__ == '__main__':
    main()