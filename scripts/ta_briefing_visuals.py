"""Seaborn figures for the TA briefing; no model fitting or rescoring."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import seaborn as sns

PALETTE = {'nn_shared': '#245B91', 'nn_embedding': '#087F7A', 'nn_individual': '#A94B22'}
LABELS = {'nn_shared': 'Shared', 'nn_embedding': 'Embedding', 'nn_individual': 'Individual'}


def save(fig, assets, prefix, name):
    path = assets / f'{prefix}_{name}.png'
    fig.savefig(path, dpi=240, facecolor='white')
    plt.close(fig)
    return path


def generate(scores, credit, currency, assets, prefix, ratio):
    sns.set_theme(style='whitegrid', context='paper', font='DejaVu Sans',
                  rc={'axes.spines.top': False, 'axes.spines.right': False,
                      'axes.labelsize': 11, 'xtick.labelsize': 10, 'ytick.labelsize': 10})
    rows = [dict(model=m, horizon=f'{h}m', credit='On' if c else 'Off',
                 error=100*(scores.loc[('all', h, c, m), ratio]-1))
            for h in (1, 3, 12) for c in (False, True) for m in PALETTE]
    data = pd.DataFrame(rows)
    best = data.loc[data.groupby(['horizon', 'credit'], sort=False).error.idxmin()]
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 3.55), sharey=True)
    for ax, mode in zip(axes, ('Off', 'On')):
        sns.barplot(data=best.loc[best.credit.eq(mode)], x='horizon', y='error', hue='model',
                    hue_order=list(PALETTE), order=['1m', '3m', '12m'], palette=PALETTE,
                    dodge=False, errorbar=None, saturation=1, width=.57, legend=False, ax=ax)
        for container in ax.containers:
            ax.bar_label(container, fmt=lambda v: f'+{v:.1f}%', padding=4, fontsize=11, weight='bold')
        ax.set(title=f'Credit {mode.lower()}', xlabel='Forecast horizon', ylim=(0, 7.1))
        ax.set_ylabel('Extra error vs random walk (%)' if ax is axes[0] else '')
        ax.grid(axis='x', visible=False)
        ax.axhline(0, color='#4C616F', linewidth=1)
    fig.legend(handles=[Patch(color=PALETTE[m], label=LABELS[m]) for m in list(PALETTE)[:2]],
               loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(.52, -.005))
    fig.subplots_adjust(left=.10, right=.99, bottom=.23, top=.89, wspace=.14)
    lead = save(fig, assets, prefix, 'best_network_bars')

    fig, axes = plt.subplots(1, 3, figsize=(7.3, 4.1), sharey=True)
    for ax, model in zip(axes, PALETTE):
        color = PALETTE[model]
        sns.barplot(data=data.loc[data.model.eq(model)], x='horizon', y='error', hue='credit',
                    order=['1m','3m','12m'], hue_order=['Off','On'],
                    palette={'Off':color, 'On':color}, saturation=1, errorbar=None, legend=False, ax=ax)
        for index, container in enumerate(ax.containers):
            if index == 0:
                for bar in container:
                    bar.set_facecolor(matplotlib.colors.to_rgba(color, .22))
                    bar.set_edgecolor(color)
                    bar.set_hatch('//')
            ax.bar_label(container, fmt=lambda v: f'{v:.1f}', padding=3, fontsize=8.8)
        ax.set(title=LABELS[model], xlabel='Horizon', ylim=(0, 18.3))
        ax.title.set_color(color)
        ax.title.set_weight('bold')
        ax.set_ylabel('Extra error vs random walk (%)' if ax is axes[0] else '')
        ax.grid(axis='x', visible=False)
        ax.axhline(0, color='#4C616F', linewidth=1)
    fig.legend(handles=[Patch(facecolor='#EEF2F4', edgecolor='#4C616F', hatch='//', label='Credit off'),
                        Patch(facecolor='#4C616F', label='Credit on')],
               loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(.52, -.005))
    fig.subplots_adjust(left=.10, right=.99, bottom=.20, top=.90, wspace=.16)
    arch = save(fig, assets, prefix, 'architecture_bars')

    fig, axes = plt.subplots(1, 3, figsize=(7.3, 3.9), sharey=True, sharex=True)
    models = ['elastic_net', *PALETTE]
    labels = ['Elastic net', 'Shared', 'Embedding', 'Individual']
    for ax, horizon in zip(axes, (1, 3, 12)):
        sub = credit.loc[credit.group.eq('all') & credit.horizon.eq(horizon)].set_index('model').loc[models].reset_index()
        sub['change'] = 100*sub.point_difference
        sub['row'] = range(4)
        for row in sub.itertuples():
            color = PALETTE.get(row.model, '#4C616F')
            ax.hlines(row.row, 100*row.low, 100*row.high, color=color, lw=2)
            sns.scatterplot(x=[row.change], y=[row.row], color=color, s=45, ax=ax, legend=False, zorder=3)
        ax.set(title=f'{horizon} month' + ('s' if horizon>1 else ''), xlabel='', ylabel='', xlim=(-13.5,20))
        ax.set_yticks(range(4), labels)
        ax.set_xticks([-10,0,10], ['-10','0','+10'])
        ax.axvline(0, color='#4C616F', linewidth=1)
        ax.grid(axis='y', visible=False)
    axes[0].set_ylim(3.6, -.6)
    fig.supxlabel('Credit on minus off (percentage points of extra error)', fontsize=11, y=.03)
    fig.subplots_adjust(left=.18, right=.99, bottom=.16, top=.88, wspace=.15)
    credit_path = save(fig, assets, prefix, 'credit_intervals_sns')

    shared = currency.loc[currency.seed.eq(-1) & currency.credit & currency.horizon.eq(3)
                          & currency.model.eq('nn_shared')].sort_values('currency')
    assert len(shared)==39
    fig, ax = plt.subplots(figsize=(7.3, 1.6))
    values = (shared.rmse_ratio_vs_rw.to_numpy()<1).astype(int).reshape(3,13)
    sns.heatmap(values, annot=shared.currency.to_numpy().reshape(3,13), fmt='',
                cmap=['#F7E5DB','#D8EEEB'], vmin=0, vmax=1, cbar=False,
                linewidths=3, linecolor='white', xticklabels=False, yticklabels=False,
                annot_kws={'fontsize':10.3,'weight':'bold'}, ax=ax)
    for txt, val in zip(ax.texts, values.flat): txt.set_color('#0B615C' if val else '#90401D')
    fig.subplots_adjust(left=.002,right=.998,bottom=.01,top=.99)
    tiles = save(fig, assets, prefix, 'currencies_sns')
    return {'results_best_networks':lead, 'results_architectures':arch,
            'results_credit_intervals':credit_path, 'currencies':tiles}


def weekly_screen(review, assets, prefix):
    rows=[]
    for row in review['screen_comparison'][1:]:
        for sample,value in [('All 39 currencies',row['difference_vs_mean']),
                             ('Argentina score omitted',row['difference_without_ars'])]:
            rows.append({'Procedure':row['label'],'Scoring':sample,'Difference':value})
    fig,ax=plt.subplots(figsize=(7.3,3.0))
    sns.barplot(data=pd.DataFrame(rows),x='Procedure',y='Difference',hue='Scoring',
                palette={'All 39 currencies':'#4C616F','Argentina score omitted':'#8A6D46'},
                errorbar=None,saturation=1,ax=ax)
    for container in ax.containers:
        ax.bar_label(container,fmt=lambda v:f'{v:+.3f}',padding=3,fontsize=9)
    ax.axhline(0,color='#193747',lw=1)
    ax.set(xlabel='',ylabel='RMSE change vs historical mean',ylim=(-.027,.103))
    ax.grid(axis='x',visible=False)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.19),ncol=2,frameon=False)
    fig.subplots_adjust(left=.12,right=.99,bottom=.14,top=.83)
    return save(fig,assets,prefix,'weekly_concentration')
