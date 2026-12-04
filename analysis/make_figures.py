"""Recreate report figures from the repository's original evaluation and update CSVs.
Run: python analysis/make_figures.py --root .
The --root input can also point to the flat archive of original uploaded CSVs.
"""
import argparse, csv, math, re, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path('.')); p.add_argument('--out',type=Path,default=None); a=p.parse_args()
root=a.root.resolve(); out=(a.out or root/'figures').resolve(); out.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':15,'axes.labelsize':11,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.19,'figure.dpi':130,'savefig.dpi':240,'svg.fonttype':'none','axes.axisbelow':True})
navy='#304B65'; teal='#168477'; blue='#517FB2'; amber='#B87A32'; red='#B55050'; gray='#8895A2'
manifest=[]; stats=[]
def get(name,run=None,kind='evaluation'):
    if run:
        candidate=root/'Python'/'results'/run/'updates.csv'
        if candidate.is_file(): path=candidate
        elif (root/name).is_file(): path=root/name
        else: raise FileNotFoundError(candidate)
    else:
        paths=list(root.rglob(name))
        if not paths: raise FileNotFoundError(name)
        path=paths[0]
    manifest.append({'kind':kind,'source':str(path.relative_to(root)),'run':run or ''})
    return pd.read_csv(path)
def evalfile(ts): return get('deterministic_'+ts+'.csv')
def wilson(k,n):
    z=1.959963984540054; v=k/n; den=1+z*z/n; center=(v+z*z/(2*n))/den; half=z*math.sqrt(v*(1-v)/n+z*z/(4*n*n))/den
    return max(0,center-half),min(1,center+half)
def save(fig,name):
    fig.savefig(out/(name+'.png'),bbox_inches='tight',facecolor='white'); fig.savefig(out/(name+'.svg'),bbox_inches='tight',facecolor='white'); plt.close(fig)
def pct(ax): ax.set_ylim(0,105); ax.yaxis.set_major_formatter(PercentFormatter(100)); ax.set_ylabel('Success rate')
def figure(title,subtitle,figsize=(9,5)):
    fig,ax=plt.subplots(figsize=figsize); fig.subplots_adjust(top=.80,bottom=.19,left=.12,right=.97); fig.text(.12,.95,title,fontsize=16,weight='bold',color=navy); fig.text(.12,.90,subtitle,fontsize=10,color='#536477'); return fig,ax
# Training logs: only observed segments. Recent training success (up to 100 episodes).
fig,ax=figure('Ankle-only PPO: learning progress','1 s standing target | 10 Hz | training seed 42')
for name,run,label,c in [('updates(7).csv','ppo_ankle_std0.15_seed42_20261202_231658_169032','Initial 30k',blue),('updates(8).csv','ppo_ankle_resume30000_seed42_20261202_233048_279559','Resume +100k',teal)]:
    d=get(name,run,'training'); ax.plot(d.total_steps/1000,d.success_rate*100,label=label,color=c,lw=2.2); ax.scatter(d.total_steps.iloc[-1]/1000,d.success_rate.iloc[-1]*100,color=c,zorder=3)
ax.axvline(30,color=gray,ls='--',lw=1); ax.set_xlabel('Ankle PPO environment steps (thousands)'); pct(ax); ax.legend(loc='upper left',frameon=False); save(fig,'01_ankle_learning')
fig,ax=figure('Symmetric PPO: learning progress','1 s standing target | training seed 42 | recent training success')
for name,run,label,c in [('updates(9).csv','ppo_symmetric_transfer_seed42_20261203_131028_968159','10 Hz, ±10°',blue),('updates(20261203-061656).csv','ppo_symmetric_resume100000_seed42_20261203_145940_515830','10 Hz, ±15°',navy),('updates(20261203-112333).csv','ppo_symmetric_resume322880_seed42_20261203_200517_764547','50 Hz, ±15°',teal)]:
    d=get(name,run,'training'); ax.plot(d.total_steps/1000,d.success_rate*100,label=label,color=c,lw=2.1)
midrun='ppo_symmetric_resume200000_seed42_20261203_161301_613406'
if (root/'Python'/'results'/midrun/'updates.csv').is_file():
    mid=get('missing_midrun.csv',midrun,'training'); ax.plot(mid.total_steps/1000,mid.success_rate*100,color=teal,lw=2.1,ls='--',label='50 Hz, pre-resume')
else:
    ax.axvspan(200,322.88,color=gray,alpha=.13); ax.text(261,8,'Log gap',ha='center',color='#536477',fontsize=10)
ax.set_xlabel('Symmetric PPO environment steps (thousands)'); pct(ax); ax.legend(loc='lower right',frameon=False); save(fig,'02_symmetric_learning')
# Action comparison (two policies with matched extra 100k training steps, settings from experiment history).
fig,ax=figure('Action-space comparison','5 s evaluation | 100 episodes per point | head 20%, 0.3 m')
for label,ids,c in [('Ankle only (+100k, 1 s target)',['20261203_144027_345967','20261203_144123_083531','20261203_144227_261052'],blue),('Symmetric (+100k, 1 s target)',['20261203_132637_961956','20261203_132323_319453','20261203_132735_328861'],teal)]:
    vals=[evalfile(ts).success.mean()*100 for ts in ids]; ax.plot([5,10,15],vals,'o-',color=c,lw=2.2,label=label); 
    for x,y in zip([5,10,15],vals): ax.annotate(f'{y:.0f}%',(x,y),xytext=(0,8 if c==teal else -16),textcoords='offset points',ha='center',color=c,fontsize=10)
ax.set_xticks([5,10,15],['±5°','±10°','±15°']); ax.set_xlabel('Initial tilt range'); pct(ax); ax.legend(loc='lower left',frameon=False); save(fig,'03_action_space')
# Development timeline: descriptive, not isolated algorithm comparisons.
labels=['Ankle PPO','3-joint PPO','Extra training','50 Hz control','PD gains ×1.5*','Linear knee map','Final retraining']
ids=['20261203_010505_809622','20261203_132735_328861','20261203_152703_482951','20261203_153019_829558','20261203_154627_524665','20261203_160154_392723','20261203_202647_696444']
vals=[evalfile(ts).success.mean()*100 for ts in ids]
fig,ax=figure('Development milestones','±15° | 0.3 m | 5 s standing | 100 evaluations per stage',(10,5.5)); fig.subplots_adjust(left=.25,bottom=.16); bars=ax.barh(labels,vals,color=[gray,blue,blue,blue,blue,blue,teal]); ax.invert_yaxis(); ax.set_xlim(0,105); ax.xaxis.set_major_formatter(PercentFormatter(100)); ax.set_xlabel('Success rate'); ax.grid(axis='y',visible=False); ax.bar_label(bars,labels=[f'{v:.0f}%' for v in vals],padding=5,color=navy); fig.text(.25,.035,'*Spring gain ×1.5; damping ×√1.5. Sequential settings changed; not a controlled ablation.',fontsize=9,color='#536477'); save(fig,'04_development_milestones')
# Additional policy comparisons.
labels=['Final symmetric','Independent: 1 s, 100k','Independent: 5 s, 100k','Independent: 5 s, 300k','Hard-angle sampling, 500k','0.5 m training, 700k']
ids=['20261203_202647_696444','20261203_205712_668975','20261203_211716_781610','20261203_214406_752688','20261203_221435_179653','20261203_233142_845879']
vals=[evalfile(ts).success.mean()*100 for ts in ids]
fig,ax=figure('Additional training did not outperform the final policy','All evaluations: ±15°, 0.3 m, 5 s standing, n=100',(10,5.3)); fig.subplots_adjust(left=.32,bottom=.15); bars=ax.barh(labels,vals,color=[teal]+[gray]*5); ax.invert_yaxis(); ax.set_xlim(0,105); ax.xaxis.set_major_formatter(PercentFormatter(100)); ax.set_xlabel('Success rate'); ax.grid(axis='y',visible=False); ax.bar_label(bars,labels=[f'{v:.0f}%' for v in vals],padding=5,color=navy); save(fig,'05_additional_training')
# Robustness: use one copy of each condition, ZIP fallback for flat upload archive.
rows=[]
for m in (10,20,30):
    for h in (.3,.5,.8):
        ds=[]
        for seed in (123,456,789):
            name=f'head{m}_{h:.1f}m_seed{seed}.csv'; paths=list(root.rglob(name))
            # Prefer explicit experiments directory; avoid accidental duplicated inputs.
            if (root/'head10~30.zip').is_file():
                with zipfile.ZipFile(root/'head10~30.zip') as z: d=pd.read_csv(z.open(name))
                manifest.append({'kind':'robustness','source':'head10~30.zip::'+name,'run':''})
            else:
                preferred=[x for x in paths if 'experiments' in x.parts]; path=(preferred or paths)[0]; d=pd.read_csv(path); manifest.append({'kind':'robustness','source':str(path.relative_to(root)),'run':''})
            assert len(d)==100 and d.seed.eq(seed).all() and d.success.isin([0,1]).all()
            d=d.assign(head=m,height=h); ds.append(d)
        d=pd.concat(ds,ignore_index=True); k=int(d.success.sum()); n=len(d); lo,hi=wilson(k,n)
        stats.append(dict(head_mass_percent=m,drop_height=h,episodes=n,successes=k,success_rate=k/n,wilson95_low=lo,wilson95_high=hi,mean_reward=d.reward.mean(),mean_max_standing_time=d.max_standing_time.mean()))
        rows.append(d)
d=pd.concat(rows,ignore_index=True); summary=pd.DataFrame(stats); summary.to_csv(out/'robustness_summary.csv',index=False)
fig,ax=figure('Robustness to physical parameter changes','Fixed final PPO | ±10° | 300 episodes per condition | Wilson 95% CI',(9,5.3))
for m,c,offset in [(10,blue,-.007),(20,teal,0),(30,amber,.007)]:
    s=summary[summary.head_mass_percent==m]; y=s.success_rate.to_numpy()*100; err=np.vstack([y-s.wilson95_low.to_numpy()*100,s.wilson95_high.to_numpy()*100-y]); ax.errorbar(s.drop_height+offset,y,yerr=np.maximum(err,0),marker='o',lw=2,capsize=4,color=c,label=f'Head mass {m}%')
ax.set_xticks([.3,.5,.8]); ax.set_xlabel('Drop height (m)'); ax.set_ylabel('Success rate'); ax.set_ylim(78,103); ax.yaxis.set_major_formatter(PercentFormatter(100)); ax.legend(loc='lower left',frameon=False); save(fig,'06_robustness_ci')
fig,ax=figure('Success rate across all physical conditions','Fixed policy | 3 evaluation seeds | n=300 per cell',(8,5.3)); fig.subplots_adjust(top=.78,bottom=.15,left=.18,right=.88); grid=summary.pivot(index='head_mass_percent',columns='drop_height',values='success_rate')*100; im=ax.imshow(grid,vmin=80,vmax=100,cmap='YlGn',aspect='auto'); ax.grid(False); ax.set_xticks(range(3),['0.3 m','0.5 m','0.8 m']); ax.set_yticks(range(3),['10%','20%','30%']); ax.set_ylabel('Head mass ratio'); ax.set_xlabel('Drop height');
for i,m in enumerate((10,20,30)):
    for j,h in enumerate((.3,.5,.8)):
        s=summary[(summary.head_mass_percent==m)&(summary.drop_height==h)].iloc[0]; v=s.success_rate*100; ax.text(j,i,f'{v:.1f}%\n{int(s.successes)}/300',ha='center',va='center',fontsize=13,weight='bold',color='white' if v>=96 else '#19332b')
fig.colorbar(im,ax=ax,format=PercentFormatter(100),fraction=.045,pad=.035); save(fig,'07_robustness_heatmap')
# Failure direction: use rates by initial tilt bin, not raw failure counts.
fig,ax=figure('Failure rate rises at large backward tilts','0.8 m | fixed policy | 3 evaluation seeds per mass ratio')
sub=d[d.height==.8].copy(); edges=[-10,-8,-6,-4,-2,0,2,4,6,8,10]; sub['bin']=pd.cut(sub.initial_observed_tilt,edges,include_lowest=True); centers=np.array(edges[:-1])+1
for m,c in [(10,blue),(20,teal),(30,amber)]:
    s=sub[sub['head']==m].groupby('bin',observed=False).success.agg(['count','sum']); rates=(1-s['sum']/s['count'])*100; ax.plot(centers,rates,'o-',lw=2,color=c,label=f'Head mass {m}%')
ax.set_xticks(edges); ax.set_xlabel('Initial tilt (degrees; negative = backward)'); ax.set_ylabel('Failure rate'); ax.yaxis.set_major_formatter(PercentFormatter(100)); ax.set_ylim(0,105); ax.legend(frameon=False,loc='upper center'); save(fig,'08_failure_by_tilt')
pd.DataFrame(manifest).drop_duplicates().to_csv(out/'source_manifest.csv',index=False)
print(summary.to_string(index=False)); print('Total:',int(d.success.sum()),'/',len(d)); print('Figures saved to',out)
