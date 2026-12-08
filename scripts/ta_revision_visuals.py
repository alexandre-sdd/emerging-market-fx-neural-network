"""Additional Seaborn figures for the separate TA-reviewed report."""
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import pandas as pd
import seaborn as sns

COLORS={'nn_shared':'#245B91','nn_embedding':'#087F7A','nn_individual':'#A94B22','elastic_net':'#4C616F'}


def save(fig,path):
    fig.savefig(path,dpi=240,facecolor='white')
    plt.close(fig)
    return path


def benchmark(scores,assets,prefix,ratio):
    sns.set_theme(style='whitegrid',context='paper',font='DejaVu Sans',
                  rc={'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':11})
    rows=[];best_models={}
    for credit in (False,True):
        for h in (1,3,12):
            candidates=['nn_shared','nn_embedding','nn_individual']
            best=min(candidates,key=lambda m:scores.loc[('all',h,credit,m),ratio])
            best_models[credit,h]=best
            for model,label in [('elastic_net','Elastic net'),(best,'Best neural')]:
                rows.append({'credit':credit,'horizon':f'{h}m','comparison':label,
                             'error':100*(scores.loc[('all',h,credit,model),ratio]-1)})
    data=pd.DataFrame(rows)
    fig,axes=plt.subplots(1,2,figsize=(7.3,3.1),sharey=True)
    for ax,credit in zip(axes,(False,True)):
        sns.barplot(data=data.loc[data.credit.eq(credit)],x='horizon',y='error',hue='comparison',
                    order=['1m','3m','12m'],hue_order=['Elastic net','Best neural'],
                    palette={'Elastic net':COLORS['elastic_net'],'Best neural':COLORS['nn_shared']},
                    errorbar=None,saturation=1,legend=False,ax=ax)
        for bar,h in zip(ax.containers[1],(1,3,12)):bar.set_facecolor(COLORS[best_models[credit,h]])
        for container in ax.containers:
            ax.bar_label(container,fmt=lambda v:f'+{v:.1f}%',padding=3,fontsize=10,weight='bold')
        ax.set(title='Credit '+('on' if credit else 'off'),xlabel='Forecast horizon',ylim=(0,7.1))
        ax.set_ylabel('Extra RMSE vs random walk (%)' if ax is axes[0] else '')
        ax.axhline(0,color='#193747',lw=1)
        ax.grid(axis='x',visible=False)
    fig.legend(handles=[Patch(color=COLORS[m],label=l) for m,l in
                        [('elastic_net','Elastic net'),('nn_shared','Shared'),('nn_embedding','Embedding')]],
               loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.52,-.01))
    fig.subplots_adjust(left=.10,right=.99,bottom=.23,top=.90,wspace=.12)
    return save(fig,assets/f'{prefix}_benchmark.png')


def learning_curves(calibration,assets,prefix):
    records=[r for r in calibration[12,False]['records'] if r['model']=='nn_individual']
    assert sorted(r['seed'] for r in records)==[0,1,2]
    fig,axes=plt.subplots(1,2,figsize=(7.3,2.9))
    styles=['-','--',':']
    for record,style in zip(sorted(records,key=lambda r:r['seed']),styles):
        history=pd.DataFrame(record['history'])
        for ax,column in zip(axes,['train_loss','validation_mse']):
            sns.lineplot(data=history,x='epoch',y=column,estimator=None,errorbar=None,
                         color=COLORS['nn_individual'],linestyle=style,lw=1.9,ax=ax)
        selected=history.loc[history.epoch.eq(record['best_epoch'])].iloc[0]
        axes[1].scatter([record['best_epoch']],[selected.validation_mse],color=COLORS['nn_individual'],s=30,zorder=3)
    axes[0].set(title='Training objective',ylabel='Penalized loss',xlabel='Calibration epoch')
    axes[1].set(title='Validation error',ylabel='Unpenalized MSE',xlabel='Calibration epoch')
    for ax in axes:
        ax.set_xticks([1,3,5,7,9,11,13]);ax.grid(axis='x',visible=False)
    fig.legend(handles=[Line2D([0],[0],color=COLORS['nn_individual'],linestyle=s,label=f'Seed {i}')
                        for i,s in enumerate(styles)],loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.52,-.01))
    fig.subplots_adjust(left=.10,right=.99,bottom=.24,top=.88,wspace=.29)
    return save(fig,assets/f'{prefix}_training.png')
