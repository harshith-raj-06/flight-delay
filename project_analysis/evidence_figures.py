"""Render EDA and the three selected analyses using saved development outputs."""
import json
import textwrap
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.metrics import precision_recall_curve, roc_curve

P=Path(__file__).resolve().parent
R=P.parent
names={'logistic_regression':'Logistic','pca_logistic_regression':'PCA + logistic','gradient_boosting':'Gradient boosting','histgb':'Histogram GB','majority':'Majority','decision_tree':'Decision tree','random_forest':'Random forest','adaboost':'AdaBoost','catboost':'CatBoost','lightgbm':'LightGBM','xgboost':'XGBoost'}
colors={m:plt.cm.tab20(i/19) for i,m in enumerate(names)}
def page(title,sub):
    f=plt.figure(figsize=(11,8.5),facecolor='white')
    f.text(.07,.93,title,fontsize=21,weight='bold',color='#174d54')
    f.text(.07,.875,sub,fontsize=11)
    return f
def end(pdf,f,note):
    f.text(.07,.04,textwrap.fill(note,128),fontsize=10,va='bottom')
    pdf.savefig(f);plt.close(f)

bins=pd.read_csv(P/'score_bins.csv')
cost=pd.read_csv(P/'efficiency.csv').sort_values('ap',ascending=False)
eda=json.loads((R/'site/data/eda.json').read_text())
with PdfPages(P/'Development_evidence.pdf') as pdf:
    f=page('B   Where and when do delays concentrate?','Development exports only • 726,979 flights • colours and bars show the observed late fraction')
    grid=f.add_gridspec(2,2,left=.09,right=.95,top=.77,bottom=.20,hspace=.65,wspace=.35)
    d=pd.read_csv(R/'final_csv/train_T2h.csv',usecols=['Origin','dep_hour','LATE'])
    v=pd.read_csv(R/'final_csv/validation_T2h.csv',usecols=list(d))
    heat=pd.concat([d,v]).pivot_table(index='Origin',columns='dep_hour',values='LATE',aggfunc='mean')
    ax=f.add_subplot(grid[0,0]);im=ax.imshow(heat,aspect='auto',cmap='YlGnBu');ax.set(yticks=range(3),yticklabels=heat.index,xlabel='Scheduled local hour',title='Late rate by origin and hour');f.colorbar(im,ax=ax)
    ax.set_xticks(range(len(heat.columns)), [str(int(hour)) for hour in heat.columns], fontsize=7)
    for pos,k,title in [(grid[0,1],'month','Local flight month'),(grid[1,0],'Thunderstorm','Thunderstorm reporting'),(grid[1,1],'Prior-hour late fraction','Previous departures delayed')]:
        g=pd.DataFrame(eda[k]);ax=f.add_subplot(pos);labels=g.iloc[:,0].astype(str).str.replace('Absent in known codes','Absent').str.replace('Reported','Present')
        ax.bar(labels,g.late_rate,color='#24737a');ax.set(ylabel='Late fraction',title=title);ax.tick_params(axis='x',labelsize=8)
    end(pdf,f,'Delays cluster at different hours and airports. Compare weather-code groups with care: an unknown code is common and has its own denominator. Prior-hour activity describes earlier flights observed by the checkpoint. The plotted associations are descriptive.')
    f=page('B   Do the scores separate late and on-time flights?','Each panel shows both class-conditional score distributions • all eleven models • folds 3–4 and three seeds')
    axes=f.subplots(3,4);f.subplots_adjust(left=.07,right=.97,top=.78,bottom=.20,hspace=.75,wspace=.34)
    for ax,name in zip(axes.flat,names):
        g=bins[bins.model==name].groupby('bin')[['flights','late']].sum().reindex(range(10),fill_value=0)
        for arr,color in [(g.late,'#ae5d16'),(g.flights-g.late,'#17656e')]:
            ax.step(np.arange(11)/10,np.r_[arr/arr.sum(),0],where='post',color=color)
        ax.set_title(names[name],fontsize=10);ax.set_xlim(0,1);ax.tick_params(labelsize=7)
    axes.flat[-1].axis('off');axes.flat[-1].text(0,.7,'Ochre   Late\nTeal      On time\n\nx   Predicted risk\ny   Share of class',fontsize=10)
    end(pdf,f,'Each curve sums to one across ten bins. Seeds repeat flights with equal weight. The majority model puts both classes into the same bin. Boosted models put more late flights in higher bins, but substantial overlap remains.')
    f=page('B   Ranking and alert precision on later flights','All models • curves averaged over seeds within each fold on a 101-point grid • benchmark AP uses the exact scores')
    axes=f.subplots(2,2);f.subplots_adjust(left=.09,right=.73,top=.79,bottom=.19,hspace=.48,wspace=.35)
    for name in names:
        pred=pd.read_parquet(R/'results'/name/'predictions.parquet');x=np.linspace(0,1,101)
        for i,(fold,g) in enumerate(pred.groupby('fold')):
            rocs=[];prs=[]
            for _,group in g.groupby('seed'):
                a,b,_=roc_curve(group.LATE,group.p_late);rocs.append(np.interp(x,a,b))
                pr,rec,_=precision_recall_curve(group.LATE,group.p_late);prs.append(np.interp(x,rec[::-1],pr[::-1]))
            for ax,curves,label in [(axes[0,i],rocs,'True positive rate'),(axes[1,i],prs,'Precision')]:
                ax.plot(x,np.mean(curves,axis=0),color=colors[name],label=names[name],lw=1)
                ax.set(xlim=(0,1),ylim=(0,1),ylabel=label)
            axes[0,i].set(title=f'Fold {fold}',xlabel='False positive rate');axes[1,i].set_xlabel('Recall')
    axes[0,-1].legend(loc='upper left',bbox_to_anchor=(1.02,1),fontsize=8,frameon=False)
    end(pdf,f,'Better ROC curves approach the upper-left corner. PR curves show the precision cost of pursuing more delayed flights. Interpolation between attainable points is for display; the majority predictor provides one common score per fold.')
    f=page('C   What did each model cost to run?','Training-run measurements, saved artifact sizes and newly measured warm prediction times')
    ax=f.add_axes([.06,.31,.88,.49]);ax.axis('off')
    rows=[[names[r.model],f'{r.fold3_s:.2f}',f'{r.fold4_s:.2f}','—' if pd.isna(r.refit_s) else f'{r.refit_s:.1f}',f'{r.size_mib:.3f}',f'{r.median_ms:.2f}',f'{r.ap:.4f}'] for r in cost.itertuples()]
    ax.table(cellText=rows,colLabels=['Model','Fold 3 s','Fold 4 s','Refit s','Size MiB','Batch ms','Dev AP'],cellLoc='center',bbox=[0,0,1,1])
    f.text(.07,.22,'Inference: 2,048 identical development inputs; one warm-up and median of seven calls to predict_proba.\nIncludes preprocessing; excludes file I/O and model loading. Native model thread settings retained.',fontsize=10)
    end(pdf,f,'Fold times are medians across seeds. Archived timers cover different scopes and original machines: some reused encoded matrices, others included preprocessing and scoring. A dash indicates unlogged refit time. Serialized size measures disk storage. Random forest had the largest artifact, while LightGBM nearly matched XGBoost AP with a smaller artifact.')
    f=page('C   Predictive return on inference time','Same local machine and batch across all eleven models • bars show the middle 50% of seven warm measurements')
    ax=f.add_axes([.11,.24,.79,.52])
    frontier=cost.sort_values('median_ms');frontier=frontier[frontier.ap.gt(frontier.ap.cummax().shift(fill_value=-1))]
    ax.step(frontier.median_ms,frontier.ap,where='post',color='#aaa',lw=1)
    for i,r in enumerate(cost.itertuples(),1):
        ax.errorbar(r.median_ms,r.ap,xerr=[[r.median_ms-r.p25_ms],[r.p75_ms-r.median_ms]],fmt='o',color=colors[r.model]);ax.annotate(str(i),(r.median_ms,r.ap),xytext=(2,i%3*5+4),textcoords='offset points',fontsize=8)
    ax.set(xlabel='Warm batch inference (ms)',ylabel='Development average precision')
    f.text(.08,.16,textwrap.fill('    '.join(f'{i}  {names[k]}' for i,k in enumerate(cost.model,1)),112),fontsize=9)
    end(pdf,f,'The frontier consists of models for which no observed alternative was both faster and at least as accurate. This batch-size-specific comparison depends on hardware, parallelism and installed library versions.')
    f=page('E   Where do false alarms and missed delays occur?','Top 10% alert capacity separately per fold and seed • rates averaged across three seeds')
    g=pd.read_csv(P/'error_profiles.csv');g=g[g.feature.eq('Origin')].assign(fpr=lambda x:x.fp/(x.flights-x.late),fnr=lambda x:x.fn/x.late)
    axes=f.subplots(1,2);f.subplots_adjust(left=.17,right=.94,top=.76,bottom=.25,wspace=.44)
    for ax,metric in zip(axes,['fpr','fnr']):
        z=g.pivot_table(index='model',columns=['fold','value'],values=metric).reindex(cost.model)
        im=ax.imshow(z,aspect='auto',cmap='YlGnBu',vmin=0,vmax=1)
        ax.set_xticks(range(6),[f'{a}\n{b}' for a,b in z.columns],fontsize=8);ax.set_yticks(range(11),[names[m] for m in z.index],fontsize=8);ax.set_title('False positive rate' if metric=='fpr' else 'False negative rate')
        for i in range(11):
            for j in range(6):ax.text(j,i,f'{z.iloc[i,j]:.2f}',ha='center',va='center',fontsize=7,color='white' if z.iloc[i,j]>.6 else 'black')
    over=pd.read_csv(P/'error_overlap.csv').groupby('fold').mean()
    end(pdf,f,'At fixed review capacity, many late flights are missed even by all eleven models together (fold 3: %.0f; fold 4: %.0f, seed means). At least one of XGBoost, LightGBM or CatBoost caught %.0f and %.0f delays respectively that both logistic regression and the decision tree missed. Overlap uses a common label-blind random tie order. The earlier hour chart gives proportional credit at ties.'%(over.missed_all[3],over.missed_all[4],over.boosters_only[3],over.boosters_only[4]))
    f=page('B   Probability calibration across seeds','Validation reliability and Brier loss • predictions from three seeds receive equal weight within each fold')
    axes=f.subplots(1,3);f.subplots_adjust(left=.08,right=.97,top=.77,bottom=.35,wspace=.55)
    br=pd.read_csv(P/'brier.csv')
    for i,fold in enumerate([3,4]):
        ax=axes[i];ax.plot([0,1],[0,1],'--',color='grey',lw=1)
        for model in names:
            z=bins[(bins.fold==fold)&(bins.model==model)].groupby('bin')[['flights','late','sum_probability']].sum()
            z=z[z.flights>=300]
            ax.plot(z.sum_probability/z.flights,z.late/z.flights,'.-',color=colors[model],lw=1,label=names[model])
        ax.set(title=f'Fold {fold}',xlim=(0,1),ylim=(0,1),xlabel='Mean predicted risk',ylabel='Observed late rate')
    handles, labels = axes[0].get_legend_handles_labels()
    f.legend(handles, labels, loc='upper center', bbox_to_anchor=(.50,.27),
             ncol=4, frameon=False, fontsize=9, title='Calibration curves by model')
    order=br.groupby('model').brier.mean().sort_values().index
    for i,fold in enumerate([3,4]):
        v=br[br.fold==fold].groupby('model').brier.mean().reindex(order)
        axes[2].scatter(v,range(len(order)),s=18,label=f'Fold {fold}')
    axes[2].set_yticks(range(len(order)),[names[m] for m in order],fontsize=8);axes[2].set_xlabel('Mean Brier loss');axes[2].legend(fontsize=8)
    end(pdf,f,'Calibration bins pool the three predictions per flight and display bins with at least 300 prediction records. Counts repeat across seeds. Brier loss is the average squared probability error; smaller is better. A model may rank flights well and still systematically overstate risk.')
    f=page('Further evidence   Which information helps at T?','XGBoost development-only ablation • fixed settings and seed 11 • all airports • same reporting flights')
    studies=json.loads((R/'site/data/studies.json').read_text())
    frame=pd.DataFrame(studies['scores']).query("airport=='All'")
    ax=f.add_axes([.11,.26,.78,.48])
    for fold,g in frame.groupby('fold'):
        two=g[g.hours==2];ax.plot(two.group,two.ap,'o-',label=f'Fold {fold} · T−2h')
        ax.scatter(['ABCD'],g[g.hours==6].ap,marker='x',s=110,label=f'Fold {fold} · T−6h')
    ax.set(ylabel='Average precision',xlabel='Cumulative feature groups');ax.legend()
    end(pdf,f,'A = timetable/calendar, B = route/carrier, C = weather, D = airport activity. Recent activity gave the largest fold-4 increment (0.341 to 0.428). With all groups, moving from six hours to two improved AP in both folds. Gains depend on the order of addition. This supplemental experiment used separately fitted development pipelines.')
    f=page('E   Weather alerts and missing airport history','XGBoost diagnostic • fixed review capacity • mean counts across seeds for each reporting period')
    profiles=pd.read_csv(P/'error_profiles.csv')
    z=profiles[(profiles.model=='xgboost') & (
        ((profiles.feature=='wx_ts_T2h')&(profiles.value=='1.0')) |
        ((profiles.feature=='has_history_T2h')&(profiles.value=='0.0')) |
        ((profiles.feature=='visibility')&(profiles.value=='Below 3 mi')))]
    groups=z.groupby(['feature','fold'])[['flights','late','fp','fn','tp']].mean()
    labels={'wx_ts_T2h':'Thunderstorm reported','has_history_T2h':'No previous departures','visibility':'Visibility below 3 miles'}
    rows=[[labels[k],fold,int(r.flights),int(r.late),f'{r.fp:.1f}',f'{r.fn:.1f}',f'{r.tp/r.late:.1%}'] for (k,fold),r in groups.iterrows()]
    ax=f.add_axes([.06,.49,.88,.27]);ax.axis('off')
    ax.table(cellText=rows,colLabels=['Condition','Fold','Flights','Late','False alerts','Missed','Recall'],bbox=[0,0,1,1],cellLoc='center')
    f.text(.07,.39,'The slices can overlap. Recorded storm codes are sparse and have small denominators.',fontsize=10)
    f.text(.07,.27,textwrap.fill('No-history flights rarely entered the highest-risk tenth. Their lower delay prevalence and the absence of a recent activity signal are plausible explanations. Below-three-mile visibility by itself was insufficient to identify most delayed flights. These comparisons do not establish causality.',119),fontsize=11)
    end(pdf,f,'The companion error_profiles.csv contains all eleven models, both folds and all three seeds by carrier, airport, code availability, history availability, thunderstorm, rain, fog, snow, visibility and predicted-risk decile-width band. Unknown weather codes are a separate group.')
