# Optimize module

# Imports
import joblib

from modules.tools.error import display_traceback

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
#from adjustText import adjust_text

import sys
from os.path import join as ospj
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
#from adjustText import adjust_text

import sys
from os.path import join as ospj
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def GetResults(output_folder, algorithm, conj):

    def ChemParser(paths_df, res_df):
        molecules = []
        clusters = []
        clusters_sizes = []

        for path_str in paths_df['system']:
            splitted_path = path_str.split('/')
            tag = splitted_path[-1]
            splitted_tag = tag.split('_')
            clus_str, mol_str = splitted_tag[:2]
            
            molecules.append(mol_str)   

            if len(clus_str) <= 4:
                element = clus_str[:2]
                size = clus_str[2:]
                clusters.append(element)   
                clusters_sizes.append(size)
            elif clus_str == 'Ni5Ga3':
                clusters.append(clus_str)   
                clusters_sizes.append('08')
            elif clus_str == 'Cu42Zn13':
                clusters.append(clus_str)   
                clusters_sizes.append('55')
            else:
                clusters.append(clus_str)   
                clusters_sizes.append('Oxide')
        
        res_df['molecule'] = molecules
        res_df['cluster'] = clusters
        res_df['size'] = clusters_sizes
        
        return

    paths = pd.read_csv(ospj(output_folder, f'{conj}_paths.csv'), index_col=0)
    eads = pd.read_csv(ospj(output_folder, f'{conj}_property.csv'))
    
    predictions = pd.read_csv(ospj(output_folder, f'{algorithm}_predictions.csv'))
    df = pd.concat([eads, predictions], axis=1)
    ChemParser(paths, df)
    df['error'] = df['d_etot_pred'] - df['d_etot'] 
    df.to_csv(ospj(output_folder, f'{algorithm}_results_{conj}.csv'))  
        
    return

def PlotComp(output_folder1, output_folder2, algorithm, plot_out):

    plt.rcParams["font.family"] = "Times New Roman"
    plt.rc('font', size=18+4)          # controls default text sizes
    plt.rc('axes', titlesize=20+4)     # fontsize of the axes title
    plt.rc('axes', labelsize=20+4)    # fontsize of the x and y labels
    plt.rc('xtick', labelsize=18+4)    # fontsize of the tick labels
    plt.rc('ytick', labelsize=18+4)    # fontsize of the tick labels
    plt.rc('legend', fontsize=12+4)    # legend fontsize
    plt.rc('figure', titlesize=10+4)  # fontsize of the figure title

    df1 = pd.read_csv(ospj(output_folder1, f'{algorithm}_results_test.csv'), index_col=0)
    df2 = pd.read_csv(ospj(output_folder2, f'{algorithm}_results_test.csv'), index_col=0)
    

    def HideAxes(axes_obj):
        # Erase axes elements other than plot
        for spine in axes_obj.spines.values():
            spine.set_visible(False)
        axes_obj.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        axes_obj.patch.set_alpha(0)
        axes_obj.set_xlabel('')
        axes_obj.set_ylabel('')

    def GetErrors(df):
        # Get errors between d_etot data (train, test, pred)
        mae = mean_absolute_error(df['d_etot'], df['d_etot_pred'])
        mse = mean_squared_error(df['d_etot'], df['d_etot_pred'])
        r2 = r2_score(df['d_etot'], df['d_etot_pred'])
        # Define legend handles
        mae_line = mlines.Line2D([], [], alpha=0,label=f'MAE: {mae:.3f}')
        mse_line = mlines.Line2D([], [], alpha=0,label=f'MSE: {mse:.3f}')
        r2_line = mlines.Line2D([], [], alpha=0,label='$\mathdefault{R^2}$: ' f'{r2:.3f}')

        return {'errors': [mae, mse, r2], 'handles': [mae_line, mse_line, r2_line]}

    # Errors (Overall MAE, MSE, R2)
    errors1 = GetErrors(df1)
    errors2 = GetErrors(df2)

    ### Predictions Plot
    fig, axs = plt.subplots(2,1, figsize=(6,13), sharex=True, sharey=True,)
    axs = axs.flatten()
    
    x_min1, x_max1 = min(df1['d_etot']), max(df1['d_etot'])
    y_min1, y_max1 = min(df1['d_etot_pred']), max(df1['d_etot_pred'])
    line_min1 = min(x_min1, y_min1)
    line_max1 = max(x_max1, y_max1)

    x_min2, x_max2 = min(df2['d_etot']), max(df2['d_etot'])
    y_min2, y_max2 = min(df2['d_etot_pred']), max(df2['d_etot_pred'])
    line_min2 = min(x_min2, y_min2)
    line_max2 = max(x_max2, y_max2)
    
    axs[0].scatter(df1['d_etot'], df1['d_etot_pred'], s=1, color='#dc602e', alpha=1)
    axs[0].plot([line_min1, line_max1], [line_min1, line_max1], c='black', alpha=1, ls='--') 
    #axs[0].set_xlabel('Calculated $\mathdefault{\Delta E_{tot}}$ [eV]')
    axs[0].set_ylabel('Predicted $\mathdefault{\Delta E_{tot}}$ [eV]')

    #axs[0].set_title('RFR with CM $\mathdefault{s=9}$')
    lim = axs[0].get_xlim()
    axs[0].set_xlim(lim[0], 1)

    # KDE Plot TRAIN
    pos_bbox = axs[0].get_position()
    pos = [pos_bbox.x0, pos_bbox.y0, pos_bbox.width, pos_bbox.height*0.3]

    ax_dist = fig.add_axes(pos, sharex=axs[0])
    kde_real_test= sns.kdeplot(df1, ax=ax_dist, x='d_etot', fill=True, label='Calculated', color='black', alpha=0.1)  
    kde_pred_test= sns.kdeplot(df1, ax=ax_dist, x='d_etot_pred', fill=True, label='Predicted', color='#dc602e')  
    HideAxes(ax_dist)

    # Legend
    kde_handles_test, kde_labels_test = ax_dist.get_legend_handles_labels()
    axs[0].legend(loc='upper left', handles = kde_handles_test + errors1['handles'], 
                                    labels = kde_labels_test + [l.get_label() for l in errors1['handles']])

    ### PLOT 2!! -------------------------------------------------------------------------------------------------------
    axs[1].scatter(df2['d_etot'], df2['d_etot_pred'], s=1, color='#08B2E3', alpha=1)
    axs[1].plot([line_min2, line_max2], [line_min2, line_max2], c='black', alpha=1, ls='--') 
    axs[1].set_xlabel('Calculated $\mathdefault{\Delta E_{tot}}$ [eV]')
    axs[1].set_ylabel('Predicted $\mathdefault{\Delta E_{tot}}$ [eV]')

    #axs[1].set_title('RFR with LMBTR $^{k=2}_{k=3}$ $\mathdefault{s=4}$')
    lim = axs[1].get_xlim()
    axs[1].set_xlim(lim[0], 1)
    

    # KDE Plot TRAIN
    pos_bbox = axs[1].get_position()
    pos = [pos_bbox.x0, pos_bbox.y0, pos_bbox.width, pos_bbox.height*0.3]

    ax_dist1 = fig.add_axes(pos, sharex=axs[1], sharey=ax_dist)
    kde_real_test= sns.kdeplot(df2, ax=ax_dist1, x='d_etot', fill=True, label='Calculated', color='black', alpha=0.1)  
    kde_pred_test= sns.kdeplot(df2, ax=ax_dist1, x='d_etot_pred', fill=True, label='Predicted', color='#08B2E3')  
    HideAxes(ax_dist1)

    # Legend
    kde_handles_test, kde_labels_test = ax_dist1.get_legend_handles_labels()
    axs[1].legend(loc='upper left', handles = kde_handles_test + errors2['handles'], 
                                    labels = kde_labels_test + [l.get_label() for l in errors2['handles']])

    # Set shared axes visible
    axs[0].tick_params(axis='x', which='both', labelbottom=True)
    axs[0].xaxis.label.set_visible(True)
    #plt.subplots_adjust(hspace=0.5)
    #axs[1].tick_params(axis='y', which='both', labelleft=True)  # Show labels
    #axs[1].yaxis.label.set_visible(True)
    axs[1].xaxis.label.set_visible(True)
    #axs[0].tick_params(axis='x', which='both')  # Show labels
    
    axs[0].set_rasterized(True)
    axs[1].set_rasterized(True)
    ax_dist.set_rasterized(True)
    ax_dist1.set_rasterized(True)
    plt.savefig(f'{plot_out}.eps', bbox_inches='tight', dpi=300)

    return


def PlotSingle(output_folder, algorithm, plot_type, plot_out, color, title):

    plt.rcParams["font.family"] = "Times New Roman"
    plt.rc('font', size=18+4)          # controls default text sizes
    plt.rc('axes', titlesize=20+4)     # fontsize of the axes title
    plt.rc('axes', labelsize=20+4)    # fontsize of the x and y labels
    plt.rc('xtick', labelsize=18+4)    # fontsize of the tick labels
    plt.rc('ytick', labelsize=18+4)    # fontsize of the tick labels
    plt.rc('legend', fontsize=12+4)    # legend fontsize
    plt.rc('figure', titlesize=10+4)  # fontsize of the figure title

    df = pd.read_csv(ospj(output_folder, f'{algorithm}_results_{plot_type}.csv'), index_col=0)
    print(df.columns)

    def HideAxes(axes_obj):
        # Erase axes elements other than plot
        for spine in axes_obj.spines.values():
            spine.set_visible(False)
        axes_obj.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        axes_obj.patch.set_alpha(0)
        axes_obj.set_xlabel('')
        axes_obj.set_ylabel('')

    def GetErrors(df):
        # Get errors between d_etot data (train, test, pred)
        mae = mean_absolute_error(df['d_etot'], df['d_etot_pred'])
        mse = mean_squared_error(df['d_etot'], df['d_etot_pred'])
        r2 = r2_score(df['d_etot'], df['d_etot_pred'])
        # Define legend handles
        mae_line = mlines.Line2D([], [], alpha=0,label=f'MAE: {mae:.3f}')
        mse_line = mlines.Line2D([], [], alpha=0,label=f'MSE: {mse:.3f}')
        r2_line = mlines.Line2D([], [], alpha=0,label='$\mathdefault{R^2}$: ' f'{r2:.3f}')

        return {'errors': [mae, mse, r2], 'handles': [mae_line, mse_line, r2_line]}

    # Errors (Overall MAE, MSE, R2)
    errors = GetErrors(df)

    ### Predictions Plot
    fig, ax = plt.subplots(1,1, figsize=(6,6))
    
    x_min, x_max = min(df['d_etot']), max(df['d_etot'])
    y_min, y_max = min(df['d_etot_pred']), max(df['d_etot_pred'])
    line_min = min(x_min, y_min)
    line_max = max(x_max, y_max)
    
    ax.scatter(df['d_etot'], df['d_etot_pred'], s=1, color=color, alpha=1)
    ax.plot([line_min, line_max], [line_min, line_max], c='black', alpha=1, ls='--') 
    ax.set_xlabel('Calculated $\mathdefault{\Delta E_{tot}}$ [eV]')
    ax.set_ylabel('Predicted $\mathdefault{\Delta E_{tot}}$ [eV]')

    ax.set_title(title)

    # KDE Plot TRAIN
    pos_bbox = ax.get_position()
    pos = [pos_bbox.x0, pos_bbox.y0, pos_bbox.width, pos_bbox.height*0.3]

    ax_dist = fig.add_axes(pos, sharex=ax)
    kde_real_test= sns.kdeplot(df, ax=ax_dist, x='d_etot', fill=True, label='Calculated', color='black', alpha=0.1)  
    kde_pred_test= sns.kdeplot(df, ax=ax_dist, x='d_etot_pred', fill=True, label='Predicted', color=color)  
    HideAxes(ax_dist)

    # Legend
    kde_handles_test, kde_labels_test = ax_dist.get_legend_handles_labels()
    ax.legend(loc='upper left', handles = kde_handles_test + errors['handles'], 
                                    labels = kde_labels_test + [l.get_label() for l in errors['handles']])

    ax.set_rasterized(True)
    ax_dist.set_rasterized(True)

    plt.savefig(f'{plot_out}.eps', bbox_inches='tight', dpi=400)

    return


def PlotDual(output_folder, algorithm, plot_out):

    plt.rcParams["font.family"] = "Times New Roman"
    plt.rc('font', size=18)          # controls default text sizes
    plt.rc('axes', titlesize=20)     # fontsize of the axes title
    plt.rc('axes', labelsize=20)    # fontsize of the x and y labels
    plt.rc('xtick', labelsize=18)    # fontsize of the tick labels
    plt.rc('ytick', labelsize=18)    # fontsize of the tick labels
    plt.rc('legend', fontsize=12)    # legend fontsize
    plt.rc('figure', titlesize=10)  # fontsize of the figure title

    color_dict = {'train': 'orange', 'test': 'dodgerblue'}
    #color = color_dict[plot_set]

    df_train = pd.read_csv(ospj(output_folder, f'{algorithm}_results_train.csv'), index_col=0)
    df_test = pd.read_csv(ospj(output_folder, f'{algorithm}_results_test.csv'), index_col=0)

    def HideAxes(axes_obj):
        # Erase axes elements other than plot
        for spine in axes_obj.spines.values():
            spine.set_visible(False)
        axes_obj.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        axes_obj.patch.set_alpha(0)
        axes_obj.set_xlabel('')
        axes_obj.set_ylabel('')

    def GetErrors(df):
        # Get errors between d_etot data (train, test, pred)
        mae = mean_absolute_error(df['d_etot'], df['d_etot_pred'])
        mse = mean_squared_error(df['d_etot'], df['d_etot_pred'])
        r2 = r2_score(df['d_etot'], df['d_etot_pred'])
        # Define legend handles
        mae_line = mlines.Line2D([], [], alpha=0,label=f'MAE: {mae:.3f}')
        mse_line = mlines.Line2D([], [], alpha=0,label=f'MSE: {mse:.3f}')
        r2_line = mlines.Line2D([], [], alpha=0,label='$\mathdefault{R^2}$: ' f'{r2:.3f}')

        return {'errors': [mae, mse, r2], 'handles': [mae_line, mse_line, r2_line]}

    # Errors (Overall MAE, MSE, R2)
    errors_train = GetErrors(df_train)
    errors_test = GetErrors(df_test)

    x_min, x_max = min(df_train['d_etot']), max(df_train['d_etot'])
    y_min, y_max = min(df_train['d_etot_pred']), max(df_train['d_etot_pred'])
    train_line_min = min(x_min, y_min)
    train_line_max = max(x_max, y_max)

    x_min, x_max = min(df_test['d_etot']), max(df_test['d_etot'])
    y_min, y_max = min(df_test['d_etot_pred']), max(df_test['d_etot_pred'])
    test_line_min = min(x_min, y_min)
    test_line_max = max(x_max, y_max)

    ### Predictions Plot
    fig, axs = plt.subplots(1,2, figsize=(12,6), sharey=True, sharex=True)
    axs = axs.flatten()

    ## -------- Train Plot -------- 

    axs[0].scatter(df_train['d_etot'], df_train['d_etot_pred'], s=1, color=color_dict['train'], alpha=1)
    axs[0].plot([train_line_min, train_line_max], [train_line_min, train_line_max], c='black', alpha=1, ls='--') 
    axs[0].set_xlabel('Calculated $\mathdefault{\Delta E_{tot}}$ [eV]')
    axs[0].set_ylabel('Predicted $\mathdefault{\Delta E_{tot}}$ [eV]')

    axs[0].set_title('Train set')

    # KDE Plot TRAIN
    pos_bbox = axs[0].get_position()
    pos = [pos_bbox.x0, pos_bbox.y0, pos_bbox.width, pos_bbox.height*0.3]

    ax_dist = fig.add_axes(pos, sharex=axs[0])
    kde_real_train= sns.kdeplot(df_train, ax=ax_dist, x='d_etot', fill=True, label='Calculated', color='black', alpha=0.1)  
    kde_pred_train= sns.kdeplot(df_train, ax=ax_dist, x='d_etot_pred', fill=True, label='Predicted', color=color_dict['train'])  
    HideAxes(ax_dist)

    # Legend
    kde_handles_test, kde_labels_test = ax_dist.get_legend_handles_labels()
    axs[0].legend(loc='upper left', handles = kde_handles_test + errors_train['handles'], 
                                    labels = kde_labels_test + [l.get_label() for l in errors_train['handles']])

    ## --------  Test Plot -------- 

    axs[1].scatter(df_test['d_etot'], df_test['d_etot_pred'], s=1, color=color_dict['test'], alpha=1)
    axs[1].plot([test_line_min, test_line_max], [test_line_min, test_line_max], c='black', alpha=1, ls='--') 
    axs[1].set_xlabel('Calculated $\mathdefault{\Delta E_{tot}}$ [eV]')
    axs[1].set_ylabel('Predicted $\mathdefault{\Delta E_{tot}}$ [eV]')

    axs[1].set_title('Test set')

    # KDE Plot TEST
    pos_bbox = axs[1].get_position()
    pos = [pos_bbox.x0, pos_bbox.y0, pos_bbox.width, pos_bbox.height*0.3]

    ax_dist = fig.add_axes(pos, sharex=axs[1])
    kde_real_train= sns.kdeplot(df_test, ax=ax_dist, x='d_etot', fill=True, label='Calculated', color='black', alpha=0.1)  
    kde_pred_train= sns.kdeplot(df_test, ax=ax_dist, x='d_etot_pred', fill=True, label='Predicted', color=color_dict['test'])  
    HideAxes(ax_dist)

    # Legend
    kde_handles_test, kde_labels_test = ax_dist.get_legend_handles_labels()
    axs[1].legend(loc='upper left', handles = kde_handles_test + errors_test['handles'], 
                                    labels = kde_labels_test + [l.get_label() for l in errors_test['handles']])

    # Set shared axes visible
    axs[1].tick_params(axis='y', which='both', labelleft=True)  # Show labels
    axs[1].yaxis.label.set_visible(True)

    plt.savefig(f'{plot_out}.png', bbox_inches='tight', dpi=300)

    return



def run_all(
    output_folder: str,
    algorithm: str,
    plot_type: str,
    plot_out: str,
    output_folder2: str,
    color: str,
    title: str,
):
    """Get algorithm results and plot from output folder

    Params:
    -------
    output_folder: output folder with results and data
    algoruithm: use results from specified algorithm
    plot_type: type of plot (train, test set, or both) 
    plot_out: output file for plot
    """
    print("\nCreating results Dataframe and plotting predictions") 
    # Print arguments
    print("\nInput arguments:")
    print(f"\t- Output Folder: {output_folder}")
    print(f"\t- Algorithm: {algorithm}")
    print(f"\t- Plot type: {plot_type}")
    print(f"\t- Plot out: {plot_out}")
    print(f"\t- Color: {color}")
    print(f"\t- Title: {title}")
    
    if plot_type == 'train' or plot_type == 'test':
        GetResults(output_folder, algorithm, plot_type)
        PlotSingle(output_folder, algorithm, plot_type, plot_out, color, title)

    elif plot_type == 'dual':
        GetResults(output_folder2, algorithm, 'train')
        GetResults(output_folder2, algorithm, 'test')
        PlotDual(output_folder, algorithm, plot_out)
        
    elif plot_type == 'comp':
        #GetResults(output_folder2, algorithm, 'test')
        #GetResults(output_folder2, algorithm, 'test')
        PlotComp(output_folder, output_folder2, algorithm, plot_out)

    # Success
    print("\t- [OK] Saved successfully")

    # Finish
    print("\n Plot completed successfully")
    print("-------------------------------------")
