# Obtain dataset insights

# Imports
import itertools
import collections

import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


def dataset_insights(dataset_folder: str, prefix: str):
    """Obtain statistical insights from the dataset

    Params
    ------
    dataset_folder: folder where the dataset csv file is in
    prefix: dataset prefixes to analyze and output

    """

    print(f"Save statistical insighs for prefix '{prefix}' in the folder")

    # Configure matplotlib
    plt.style.use("default")
    plt.rcParams["figure.figsize"] = (10, 10)

    # Save describe
    df_feat = pd.read_csv(f"{dataset_folder}/{prefix}_dataset_features.csv")
    df_prop = pd.read_csv(f"{dataset_folder}/{prefix}_dataset_property.csv")
    df_both = df_feat.join(df_prop)
    df_both.describe().to_csv(f"{dataset_folder}/{prefix}_out_describe.csv")

    # Save ΔEtot histogram
    hist = df_prop.hist(column="d_etot")
    hist[0][0].plot()
    plt.title("ΔEtot Histogram")
    plt.grid(False)
    plt.tight_layout()
    plt.savefig(f"{dataset_folder}/{prefix}_out_etot_hist.pdf")

    # Open chemical symbols file
    with open(f"{dataset_folder}/{prefix}_dataset_chem_sym.csv") as f:
        syms = f.readlines()[1:]

    # Pie chart of system types
    sym_count = collections.Counter(syms)
    plt.clf()
    plt.title("System Types Ratio")
    plt.pie(sym_count.values(), labels=sym_count.keys(), autopct="%1.1f%%")
    plt.savefig(f"{dataset_folder}/{prefix}_out_sys_type_ratio.pdf")

    # Separate property value per type of system
    lens = [0]
    labels = []
    for gro in itertools.groupby(syms):
        lens.append(lens[-1] + len(list(gro[1])))
        labels.append(gro[0])

    plt.clf()
    plt.title("ΔEtot values per type of system")
    colors = itertools.cycle(mcolors.TABLEAU_COLORS)
    plt.plot(df_prop, c="m")
    for l, s in zip(lens, labels):
        plt.axvline(x = l, c=next(colors), label = s, linewidth=4)
    plt.legend()
    plt.savefig(f"{dataset_folder}/{prefix}_out_etot_per_system.pdf")

    # Plot PCA colored by system
    pca = PCA(n_components=2).fit_transform(df_feat)
    df_pca = pd.DataFrame(dict(x=pca[:,0], y=pca[:,1], lbl=syms))
    groups = df_pca.groupby("lbl")

    plt.clf()
    plt.title("PCA labeled by system")
    for name, group in groups:
        plt.plot(group.x, group.y, marker='o', linestyle="", label=name)
    plt.legend()
    plt.xticks(())
    plt.yticks(())
    plt.savefig(f"{dataset_folder}/{prefix}_out_pca.pdf")

    # Plot t-SNE colored by system
    pca = TSNE(n_components=2).fit_transform(df_feat)
    df_pca = pd.DataFrame(dict(x=pca[:,0], y=pca[:,1], lbl=syms))
    groups = df_pca.groupby("lbl")

    plt.clf()
    plt.title("t-SNE labeled by system")
    for name, group in groups:
        plt.plot(group.x, group.y, marker='o', linestyle="", label=name)
    plt.legend()
    plt.xticks(())
    plt.yticks(())
    plt.savefig(f"{dataset_folder}/{prefix}_out_tsne.pdf")
