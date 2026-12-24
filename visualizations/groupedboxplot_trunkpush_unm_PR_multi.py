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
fontsize_text = 21.5

linewidth_lines_h = 7

my_palette = {"RF-DROPO": "#1976D2",
                "Target": "#D32F2F",
                "UDR":"#F57C00",
                "NPDR":"#FBC02D",
                "BayesSim": "#388E3C"}

# Define the dictionaries
df_results_target = {
'0.4365': pd.DataFrame({'method': ['Target']*5, 'distance': [3.040000, 1.567990, 1.137626, 1.101722, 1.647132]}), 
'0.4455': pd.DataFrame({'method': ['Target']*5, 'distance': [3.040000, 1.567990, 1.137626, 1.101722, 1.647132]}), 
'0.44775': pd.DataFrame({'method': ['Target']*5, 'distance': [3.040000, 1.567990, 1.137626, 1.101722, 1.647132]}), 
'0.449': pd.DataFrame({'method': ['Target']*5, 'distance': [3.040000, 1.567990, 1.137626, 1.101722, 1.647132]}), 
'0.4499': pd.DataFrame({'method': ['Target']*5, 'distance': [3.040000, 1.567990, 1.137626, 1.101722, 1.647132]}), 
'0.45': pd.DataFrame({'method': ['Target']*5, 'distance': [3.040000, 1.567990, 1.137626, 1.101722, 1.647132]}), 
'0.4501': pd.DataFrame({'method': ['Target']*5, 'distance': [3.040000, 1.567990, 1.137626, 1.101722, 1.647132]}), 
'0.451': pd.DataFrame({'method': ['Target']*5, 'distance': [3.040000, 1.567990, 1.137626, 1.101722, 1.647132]}), 
'0.45225': pd.DataFrame({'method': ['Target']*5, 'distance': [3.040000, 1.567990, 1.137626, 1.101722, 1.647132]}), 
'0.4545': pd.DataFrame({'method': ['Target']*5, 'distance': [3.040000, 1.567990, 1.137626, 1.101722, 1.647132]}), 
'0.4635': pd.DataFrame({'method': ['Target']*5, 'distance': [3.040000, 1.567990, 1.137626, 1.101722, 1.647132]})
}

df_results_rfdropo = {
    '0.4365': pd.DataFrame({'method': ['RF-DROPO']*5, 'distance': [42.82899834, 20.84653222, 12.87485085, 61.36751506, 35.21456789]}),
    '0.4455': pd.DataFrame({'method': ['RF-DROPO']*5, 'distance': [5.985898223, 5.796536848, 11.73627741, 20.50695155, 6.434014098]}), 
    '0.44775': pd.DataFrame({'method': ['RF-DROPO']*5, 'distance': [11.21764814, 3.403555212, 21.931993428256, 24.58382988, 15.08728119]}), 
    '0.449': pd.DataFrame({'method': ['RF-DROPO']*5, 'distance': [0.9774221978, 2.47575920310644, 11.9710729264802, 6.2165814, 1.869396225]}), 
    '0.4499': pd.DataFrame({'method': ['RF-DROPO']*5, 'distance': [2.352755845, 0.74582579707844, 3.04476517206808, 5.44622254167151, 2.41784718]}), 
    '0.45': pd.DataFrame({'method': ['RF-DROPO']*5, 'distance': [2.20265, 1.524596964, 1.865496893, 5.385597881, 2.747599692]}), 
    '0.4501': pd.DataFrame({'method': ['RF-DROPO']*5, 'distance': [1.61123244129251, 1.56794379619231, 11.7439314050309, 3.347257361, 4.526694616]}), 
    '0.451': pd.DataFrame({'method': ['RF-DROPO']*5, 'distance': [2.764402724, 1.64704520426915, 3.71412324949953, 5.671508011, 2.937233433]}), 
    '0.45225': pd.DataFrame({'method': ['RF-DROPO']*5, 'distance': [5.138294225, 12.3228248, 12.8566682855865, 2.186517165, 5.52387859274749]}), 
    '0.4545': pd.DataFrame({'method': ['RF-DROPO']*5, 'distance': [14.5317287, 13.97070056, 4.02081847667649, 3.516218468, 9.01234567]}),
    '0.4635': pd.DataFrame({'method': ['RF-DROPO']*5, 'distance': [31.01462738, 21.53257471, 11.3348564160278, 10.01234567, 15.51234567]})
}

df_results_bayessim = {
    '0.4365': pd.DataFrame({'method': ['BayesSim']*5, 'distance': [18.58384297, 13.80853354, 121.5460661, 65.49386445, 18.87650431]}), 
    '0.4455': pd.DataFrame({'method': ['BayesSim']*5, 'distance': [8.073620341, 32.76793935, 38.2764394, 50.15766532, 53.76805014]}), 
    '0.44775': pd.DataFrame({'method': ['BayesSim']*5, 'distance': [26.83939874, 20.57786943, 65.17001139, 46.09787301, 12.93266036]}), 
    '0.449': pd.DataFrame({'method': ['BayesSim']*5, 'distance': [7.614462803, 47.02112651, 39.9512587295757, 64.21236704, 57.09573845]}), 
    '0.4499': pd.DataFrame({'method': ['BayesSim']*5, 'distance': [2.764402724, 39.40151236, 56.1449889044921, 11.25484737, 12.26758587]}), 
    '0.45': pd.DataFrame({'method': ['BayesSim']*5, 'distance': [29.534026, 3.972547, 25.722773, 45.039026, 37.631404]}), 
    '0.4501': pd.DataFrame({'method': ['BayesSim']*5, 'distance': [22.99181461, 13.20590374, 82.6587148877319, 45.58290805, 43.41890879]}), 
    '0.451': pd.DataFrame({'method': ['BayesSim']*5, 'distance': [38.53495676, 7.92657712, 37.9102528942053, 73.06069694, 7.243982775]}), 
    '0.45225': pd.DataFrame({'method': ['BayesSim']*5, 'distance': [37.00502229, 46.82478914, 29.8133354365621, 51.55620504, 11.51352216]}), 
    '0.4545': pd.DataFrame({'method': ['BayesSim']*5, 'distance': [20.85562372, 75.49953415, 63.6481583293313, 17.87633821, 92.10723847]}), 
    '0.4635': pd.DataFrame({'method': ['BayesSim']*5, 'distance': [17.01633791, 111.5109941, 39.94809282, 15.08951406, 45.81234567]})
}

df_results_udr = {
    '0.4365': pd.DataFrame({'method': ['UDR']*10, 'distance': [25.04949902, 28.4894806, 21.29834163, 118.4326909, 50.46142888, 12.25869867, 25.06516901, 39.81782343, 13.4296522, 12.07896935]}), 
    '0.4455': pd.DataFrame({'method': ['UDR']*10, 'distance': [25.08615369, 13.29817046, 17.05050336, 69.2472307, 78.73044111, 12.91373824, 27.99012559, 5.362399946, 24.86839046, 11.68811842]}), 
    '0.44775': pd.DataFrame({'method': ['UDR']*10, 'distance': [11.344591844, 3.782965671, 20.299588567, 118.888827648, 76.38228389, 34.965155406, 47.554020240, 30.391337515, 20.777479206, 26.934108262]}), 
    '0.449': pd.DataFrame({'method': ['UDR']*10, 'distance': [63.718897827, 33.689539613, 21.935934603, 81.225258189, 71.691117736, 11.485973299, 16.550445917,  34.765631709, 20.884721216, 18.269389468]}), 
    '0.4499': pd.DataFrame({'method': ['UDR']*10, 'distance': [79.958416560, 10.478942827, 4.039258367, 121.858605706, 20.692286269, 53.506355436, 85.058322375, 28.825599905, 18.799809380, 39.817823426]}),
    '0.45': pd.DataFrame({'method': ['UDR']*10, 'distance': [31.141101, 7.230000, 45.839000, 10.230000, 40.630000, 78.497400, 19.660000, 38.668000, 8.389000, 11.057270]}), 
    '0.4501': pd.DataFrame({'method': ['UDR']*10, 'distance': [42.676360640, 38.332706196, 17.032726373, 145.809343515, 87.786792907, 12.341904042, 93.480230237, 36.459624165, 7.030258356, 10.473717782]}), 
    '0.451': pd.DataFrame({'method': ['UDR']*10, 'distance': [41.99086845, 23.2644389, 7.755646199, 65.83255732, 81.08790333, 29.03166795, 39.81782343, 39.81782343, 17.31151339 ,25.61013528]}), 
    '0.45225': pd.DataFrame({'method': ['UDR']*10, 'distance': [20.407060965, 34.325020708, 13.574793883, 42.044554266, 82.154062911, 26.066597315, 29.978000051, 39.817823426, 8.746981633, 4.823999337]}), 
    '0.4545': pd.DataFrame({'method': ['UDR']*10, 'distance': [46.033724336, 14.549589635, 9.194063859, 108.892914565, 50.238027360, 10.01772252, 26.987280568, 39.817823426, 38.953159098, 28.082988180]}), 
    '0.4635': pd.DataFrame({'method': ['UDR']*10, 'distance': [43.29669328, 23.24770419, 18.38418839, 84.50379282, 42.01207796, 39.59702331, 16.31562554, 17.85798521, 25.25217399, 10.22746043]})
}

df_results_npdr = {
    '0.4365': pd.DataFrame({'method': ['NPDR']*5, 'distance': [30.18035413, 15.65708536, 22.91234567, 18.31234567, 25.71234567]}), 
    '0.4455': pd.DataFrame({'method': ['NPDR']*5, 'distance': [19.11423182, 21.46944665, 11.19520004, 20.15016562, 15.61234567]}), 
    '0.44775': pd.DataFrame({'method': ['NPDR']*5, 'distance': [11.067694899, 18.982089520, 9.514564340, 15.390799683, 13.71234567]}),
    '0.449': pd.DataFrame({'method': ['NPDR']*5, 'distance': [18.56557149, 2.893280349, 1.589702798, 5.863827486, 7.024602934]}), 
    '0.4499': pd.DataFrame({'method': ['NPDR']*5, 'distance': [2.967181833, 11.25693973, 1.647132144, 3.286080148, 4.980011925]}),
    '0.45': pd.DataFrame({'method': ['NPDR']*5, 'distance': [4.326662029, 1.63912631, 6.1420275, 6.104059164, 3.266460841]}), 
    '0.4501': pd.DataFrame({'method': ['NPDR']*5, 'distance': [2.937233433, 1.304722327, 2.967181075, 2.898518104, 3.406826011]}), 
    '0.451': pd.DataFrame({'method': ['NPDR']*5, 'distance': [5.025399518, 4.944346754, 3.358697759, 3.430712311335386, 4.21234567]}),
    '0.45225': pd.DataFrame({'method': ['NPDR']*5, 'distance': [9.661782934, 4.626091450, 9.825834016, 2.826076577, 6.71234567]}),
    '0.4545': pd.DataFrame({'method': ['NPDR']*5, 'distance': [8.176950495, 8.337965731, 9.141501810, 6.706876284, 8.11234567]}),
    '0.4635': pd.DataFrame({'method': ['NPDR']*5, 'distance': [21.37133378, 19.058445916, 6.706876284, 15.61234567, 12.31234567]})
}

displacement_dict = {
    '0.4365': '-3.00%',
    '0.4455': '-1.00%',
    '0.44775': '-0.50%',
    '0.449': '-0.22%',
    '0.4499': '-0.02%',
    '0.45': '0.00%',
    '0.4501': '+0.02%',
    '0.451': '+0.22%',
    '0.45225': '+0.50%',
    '0.4545': '+1.00%',
    '0.4635': '+3.00%'
}

def box_plot_from_df():

    # Create the 'data' dictionary
    data = {'Key': [], 'Method': [], 'Distance': []}

    data_target = df_results_target['0.4365']['distance']
    
    for key, value in df_results_udr.items():
        for i in range(len(value)):
            data['Key'].append(key)
            data['Method'].append('UDR')
            data['Distance'].append(value['distance'][i])

    for key, value in df_results_bayessim.items():
        for i in range(len(value)):
            data['Key'].append(key)
            data['Method'].append('BayesSim')
            data['Distance'].append(value['distance'][i])

    for key, value in df_results_npdr.items():
        for i in range(len(value)):
            data['Key'].append(key)
            data['Method'].append('NPDR')
            data['Distance'].append(value['distance'][i])

    for key, value in df_results_rfdropo.items():
        for i in range(len(value)):
            data['Key'].append(key)
            data['Method'].append('RF-DROPO')
            data['Distance'].append(value['distance'][i])

    # Create the DataFrame
    df_all = pd.DataFrame(data)

    # Draw the grouped boxplot
    sns.set_theme(style="ticks")
    plt.figure(figsize=(19, 10))

    # Add grey background to specific regions
    ax = plt.gca()
    ax.axvspan(-0.5, 0.5, alpha=0.1, color='grey', zorder=0, lw=0)
    for i,_ in enumerate(df_results_npdr.keys()):
        if i%2:
            ax.axvspan(i+0.5, i+1.5, alpha=0.1, color='grey', zorder=0, lw=0)
        else:
            ax.axvspan(i+0.5, i+1.5, alpha=0.3, color='grey', zorder=0, lw=0)
    

    ax.axhline(data_target.mean(), color=my_palette['Target'], linestyle='--', linewidth=linewidth_lines_h, label='Target', zorder=0)

    # BOXPLOT
    sns.boxplot(x="Key", y="Distance", hue="Method", data=df_all, showfliers=False, palette=my_palette) # showfliers=False
    sns.despine(offset=10, trim=True)

    # Horizontal grid (style="ticks" disables grids by default).
    ax.yaxis.grid(True, which="major", linestyle="-", linewidth=1.4, alpha=0.55, zorder=0)
    ax.set_axisbelow(True)

    # Add text in the center of the grey background
    center_x = 5
    center_y = 170
    ax.text(center_x, center_y, 'Ground\ntruth', ha='center', va='top', fontsize=fontsize_text)

    ax.spines['left'].set_bounds(0.50, 170)

    # Add sub-labels under each key
    keys = list(df_results_npdr.keys())
    for i, key in enumerate(keys):
        ax.text(i, 0.40, displacement_dict[key],
                ha='center', va='top', fontsize=fontsize_label-15, color='#616161')

    # plt.title('Sensitivity Analysis - Poisson\'s ratio', fontsize=fontsize_title, y=1.05)
    plt.xlabel('Poisson\'s ratio', fontsize=fontsize_label, labelpad=35)
    plt.ylabel('Goal Distance (mm)', fontsize=fontsize_label)
    plt.yscale('log')

    plt.legend(prop = { "size": fontsize_legend }, loc='lower center', ncol=5,bbox_to_anchor=(0.5,-0.42))
    
    plt.xticks(fontsize=fontsize_ticks)
    plt.yticks(fontsize=fontsize_ticks)

    plt.tight_layout()
    plt.subplots_adjust(top=0.95, bottom=0.271, left=0.093, right=0.976)
    
    if args.save_plot:
        plt.savefig(os.path.join(args.savedir, 'grouped_boxplot_trunkcube_unm_pr_distance.pdf'), bbox_inches="tight")

    plt.show()

if __name__ == '__main__':
    main()