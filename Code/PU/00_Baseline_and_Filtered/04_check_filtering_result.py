import pandas as pd
import os
import numpy as np
import matplotlib.pyplot as plt


# 0. Prepare save directory
output_dir = '04_Output'
os.makedirs(output_dir, exist_ok=True)


# 1. Load dataframes

# --- p_train, u_total_train, u_filtered ---
p_props_df = pd.read_csv(os.path.join('./03_Output', 'p_props_df.gz'), compression='gzip')
u_props_df = pd.read_csv(os.path.join('./03_Output', 'u_props_df.gz'), compression='gzip')
u_filtered = pd.read_csv(os.path.join('./03_Output', 'u_filtered.gz'), compression='gzip')


# 2. Plot histgram of MolWt / P train vs U total train vs U filtered train

MolWt_lim = 600
bins = np.arange(0, 601, 25)

for data, label, color in [
    (u_props_df, 'U_total_train', 'grey'),
    (u_filtered, 'U_filtered_train', 'green'),
]:
    fig, ax = plt.subplots(figsize=(6,4))

    ax.hist(
        data['MolWt'],
        bins=bins,
        density=True,
        alpha=0.5,
        color=color,
        label=label
    )
    ax.hist(
        p_props_df['MolWt'],
        bins=bins,
        density=True,
        alpha=0.5,
        color='red',
        label='P_train'
    )

    ax.set(
        xlim=(0, MolWt_lim),
        ylim=(0, 0.010),
        xticks=np.arange(0, MolWt_lim + 1, 100),
        yticks=np.arange(0, 0.012, 0.002),
        xlabel='MolWt',
        ylabel='Density',
        title=f'MolWt Histogram of P_train & {label}'
    )

    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'MolWt_hist_P_train_{label}.png'))
    plt.close()


# 3. Plot histgram of MolLogP / P train vs U total train vs U filtered train

for data, label, color in [
    (u_props_df, 'U_total_train', 'grey'),
    (u_filtered, 'U_filtered_train', 'green'),
]:
    fig, ax = plt.subplots(figsize=(6,4))

    ax.hist(
        data['MolLogP'],
        bins=np.arange(-5, 13, 1),
        density=True,
        alpha=0.5,
        color=color,
        label=label
    )
    ax.hist(
        p_props_df['MolLogP'],
        bins=np.arange(-5, 13, 1),
        density=True,
        alpha=0.5,
        color='red',
        label='P_train'
    )

    ax.set(
        xlim=(-5, 12),
        ylim=(0, 0.3),
        xticks=np.arange(-5, 13, 1),
        yticks=np.arange(0, 0.45, 0.05),
        xlabel='MolLogP',
        ylabel='Density',
        title=f'MolLogP Histogram of P_train & {label}'
    )
    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'LogP_hist_P_train_{label}.png'))
    plt.close()


# 4. Plot histgram of TPSA / P train vs U total train vs U filtered train

for data, label, color in [
    (u_props_df, 'U_total_train', 'grey'),
    (u_filtered, 'U_filtered_train', 'green'),
]:
    fig, ax = plt.subplots(figsize=(8,5))

    ax.hist(
        data['TPSA'],
        bins=np.arange(0, 210, 10),
        density=True,
        alpha=0.5,
        color=color,
        label=label
    )
    ax.hist(
        p_props_df['TPSA'],
        bins=np.arange(0, 210, 10),
        density=True,
        alpha=0.5,
        color='red',
        label='P_train'
    )

    ax.set(
        xlim=(0, 200),
        ylim=(0, 0.02),
        xticks=np.arange(0, 210, 10),
        yticks=np.arange(0, 0.0225,0.0025),
        xlabel='TPSA',
        ylabel='Density',
        title=f'TPSA Histogram of P_train & {label}'
    )
    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'TPSA_hist_P_train_{label}.png'))
    plt.close()


# 5. Plot histgram of HBA / P train vs U total train vs U filtered train

for data, label, color in [
    (u_props_df, 'U_total_train', 'grey'),
    (u_filtered, 'U_filtered_train', 'green'),
]:
    fig, ax = plt.subplots(figsize=(6,4))

    ax.hist(
        data['HBA'],
        bins=np.arange(-0.5, 21.5, 1),
        rwidth=0.9,
        density=True,
        alpha=0.5,
        color=color,
        label=label
    )
    ax.hist(
        p_props_df['HBA'],
        bins=np.arange(-0.5, 21.5, 1),
        rwidth=0.9,
        density=True,
        alpha=0.5,
        color='red',
        label='P_train'
    )

    ax.set(
        xlim=(-0.5, 20.5),
        ylim=(0, 0.35),
        xticks=np.arange(0, 21, 1),
        yticks=np.arange(0, 0.40, 0.05),
        xlabel='HBA',
        ylabel='Density',
        title=f'HBA Histogram of P_train & {label}'
    )
    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'HBA_hist_P_train_{label}.png'))
    plt.close()


# 6. Plot histgram of HBD / P train vs U total train vs U filtered train

for data, label, color in [
    (u_props_df, 'U_total_train', 'grey'),
    (u_filtered, 'U_filtered_train', 'green'),
]:
    fig, ax = plt.subplots(figsize=(6,4))

    ax.hist(
        data['HBD'],
        bins=np.arange(-0.5, 11.5, 1),
        rwidth=0.9,
        density=True,
        alpha=0.5,
        color=color,
        label=label
    )
    ax.hist(
        p_props_df['HBD'],
        bins=np.arange(-0.5, 11.5, 1),
        rwidth=0.9,
        density=True,
        alpha=0.5,
        color='red',
        label='P_train'
    )

    ax.set(
        xlim=(-0.5, 10.5),
        ylim=(0, 0.50),
        xticks=np.arange(0, 11, 1),
        yticks=np.arange(0, 0.65, 0.05),
        xlabel='HBD',
        ylabel='Density',
        title=f'HBD Histogram of P_train & {label}'
    )
    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'HBD_hist_P_train_{label}.png'))
    plt.close()


# 7. Plot histgram of RotableBonds / P train vs U total train vs U filtered train

for data, label, color in [
    (u_props_df, 'U_total_train', 'grey'),
    (u_filtered, 'U_filtered_train', 'green'),
]:
    fig, ax = plt.subplots(figsize=(6,4))

    ax.hist(
        data['RotatableBonds'],
        bins=np.arange(-0.5, 21.5, 1),
        rwidth=0.9,
        density=True,
        alpha=0.5,
        color=color,
        label=label
    )
    ax.hist(
        p_props_df['RotatableBonds'],
        bins=np.arange(-0.5, 21.5, 1),
        rwidth=0.9,
        density=True,
        alpha=0.5,
        color='red',
        label='P_train'
    )

    ax.set(
        xlim=(-0.5, 20.5),
        ylim=(0, 0.30),
        xticks=np.arange(0, 21, 1),
        yticks=np.arange(0, 0.35, 0.05),
        xlabel='RotatableBonds',
        ylabel='Density',
        title=f'RotatableBonds Histogram of P_train & {label}'
    )
    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'RotatableBonds_hist_P_train_{label}.png'))
    plt.close()


# 8, Plot histgram of Fraction Csp3 / P train vs U total train vs U filtered train

for data, label, color in [
    (u_props_df, 'U_total_train', 'grey'),
    (u_filtered, 'U_filtered_train', 'green'),
]:
    fig, ax = plt.subplots(figsize=(6,4))

    ax.hist(
        data['Fsp3'],
        bins=np.arange(0, 1.1, 0.1),
        density=True,
        alpha=0.5,
        color=color,
        label=label
    )
    ax.hist(
        p_props_df['Fsp3'],
        bins=np.arange(0, 1.1, 0.1),
        density=True,
        alpha=0.5,
        color='red',
        label='P_train'
    )

    ax.set(
        xlim=(0, 1),
        ylim=(0, 3),
        xticks=np.arange(0, 1.1, 0.1),
        yticks=np.arange(0, 3.5, 0.5),
        xlabel='Fsp3',
        ylabel='Density',
        title=f'Fsp3 Histogram of P_train & {label}'
    )
    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'Fsp3_hist_P_train_{label}.png'))
    plt.close()