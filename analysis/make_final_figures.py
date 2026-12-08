"""Recompute final report statistics and figures from the two experiment directories.
Usage: python analysis/make_final_figures.py --root .
Original ZIPs may be supplied in place of extracted directories.
"""
import argparse, hashlib, io, json, math, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

class Data:
    def __init__(self, root, name):
        self.name=name; self.root=root/name; self.zip=None
        if not self.root.is_dir():
            self.zip=zipfile.ZipFile(root/(name+'.zip'))
            self.names=[n[len(name)+1:] for n in self.zip.namelist() if n.startswith(name+'/') and not n.endswith('/')]
        else: self.names=[p.relative_to(self.root).as_posix() for p in self.root.rglob('*') if p.is_file()]
    def read(self,p): return self.zip.read(self.name+'/'+p) if self.zip else (self.root/p).read_bytes()
    def js(self,p): return json.loads(self.read(p))
    def csv(self,p): return pd.read_csv(io.BytesIO(self.read(p)))
    def audit(self):
        n=0
        for p in self.names:
            if not p.endswith('/complete.json'): continue
            rec=self.js(p); folder=p.rsplit('/',1)[0]
            for key, f in [('csv_sha256','episodes.csv'),('sha256',rec.get('checkpoint'))]:
                if key in rec and f:
                    assert hashlib.sha256(self.read(folder+'/'+f)).hexdigest()==rec[key],p
                    n+=1
        return n
    def group(self,p):
        paths=sorted(n for n in self.names if n.startswith(p+'/') and n.endswith('/episodes.csv'))
        assert paths,p
        return pd.concat([self.csv(n) for n in paths],ignore_index=True).sort_values(['seed','episode']).reset_index(drop=True)

def wilson(k,n):
    p=k/n; z=1.95996398454; d=1+z*z/n; c=(p+z*z/(2*n))/d; r=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return max(0,c-r),min(1,c+r)

def metrics(d):
    k=int(d.success.sum()); n=len(d); lo,hi=wilson(k,n)
    return dict(episodes=n,successes=k,success_rate=k/n,ci_low=lo,ci_high=hi,mean_reward=d.reward.mean(),mean_max_standing_time=d.max_standing_time.mean(),falls=int((d.reason=='Fall').sum()),timeouts=int((d.reason=='Timeout').sum()))

def paired(a,b):
    assert np.array_equal(a[['seed','episode']].values,b[['seed','episode']].values)
    np.testing.assert_allclose(a.initial_observed_tilt,b.initial_observed_tilt,atol=1e-5,rtol=0)
    return int(((a.success==0)&(b.success==1)).sum()),int(((a.success==1)&(b.success==0)).sum())

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path('.'));ap.add_argument('--output',type=Path);a=ap.parse_args();out=a.output or a.root/'figures';out.mkdir(parents=True,exist_ok=True)
    t=Data(a.root,'experiments_transfer_v1');e=Data(a.root,'experiments_extension_v1');print('Audited completion records (CSV/checkpoint hashes):',t.audit(),e.audit())
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white','svg.fonttype':'none'})
    def save(fig,name):
        fig.savefig(out/(name+'.png'),dpi=220,bbox_inches='tight');fig.savefig(out/(name+'.svg'),bbox_inches='tight');plt.close(fig)
    def bar_ci(labels,rows,name):
        vals=np.array([r['success_rate']*100 for r in rows]); lo=np.array([r['ci_low']*100 for r in rows]);hi=np.array([r['ci_high']*100 for r in rows]);fig,ax=plt.subplots(figsize=(8.0,4.2));x=np.arange(len(labels));ax.bar(x,vals,color=['#b0b0b0']*(len(labels)-1)+['#4e7395'],width=.58);ax.errorbar(x,vals,yerr=[np.maximum(0,vals-lo),np.maximum(0,hi-vals)],fmt='none',ecolor='#222222',capsize=4);ax.set_xticks(x,labels);ax.set_ylim(0,108);ax.set_ylabel('Success rate (%)');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
        for i,v in enumerate(vals): ax.text(i,hi[i]+2,f'{v:.1f}%',ha='center',fontsize=11)
        save(fig,name)
    base={k:t.group('baselines/'+k) for k in ['random','zero','feedback']};base['ppo']=t.group('test/Legacy');bs=[dict(model=k,**metrics(d)) for k,d in base.items()];pd.DataFrame(bs).to_csv(out/'final_baseline_summary.csv',index=False);bar_ci(['Random','Zero','PD feedback','PPO'],bs,'09_final_baselines')
    gain,loss=paired(base['feedback'],base['ppo']);print('PD -> PPO paired',gain,loss)
    # Exact McNemar for the discordant pairs.
    n=gain+loss; p=min(1,2*sum(math.comb(n,k) for k in range(min(gain,loss)+1))/2**n) if n else 1
    print('McNemar exact',p)
    rb=[]; matrix=[]; failures=[]
    for mass in [10,20,30]:
        row=[]
        for h in [.3,.5,.8]:
            d=t.group(f'robustness/head{mass}_{h}m');r=metrics(d);rb.append(dict(head_percent=mass,height=h,**r));row.append(r['success_rate']*100);failures.append(d[d.success==0])
        matrix.append(row)
    pd.DataFrame(rb).to_csv(out/'final_robustness_summary.csv',index=False);print('Robustness',sum(r['successes'] for r in rb),sum(r['episodes'] for r in rb))
    fail=pd.concat(failures);print('Failures',len(fail),int((fail.initial_observed_tilt<0).sum()),fail.reason.value_counts().to_dict())
    fig,ax=plt.subplots(figsize=(7.0,4.1));im=ax.imshow(matrix,cmap='Blues',vmin=80,vmax=100,aspect='auto');ax.set_xticks(range(3),['0.3','0.5','0.8']);ax.set_yticks(range(3),['10','20','30']);ax.set_xlabel('Drop height (m)');ax.set_ylabel('Head mass (%)');
    for i in range(3):
        for j in range(3): ax.text(j,i,f'{matrix[i][j]:.1f}%\n{rb[i*3+j]["successes"]}/300',ha='center',va='center',color='white' if matrix[i][j]>94 else '#222222',fontsize=12)
    fig.colorbar(im,ax=ax,label='Success rate (%)');save(fig,'10_final_robustness_heatmap')
    fig,ax=plt.subplots(figsize=(8.0,4.3));
    for i,m in enumerate([10,20,30]):
        rr=rb[3*i:3*i+3];v=np.array([r['success_rate']*100 for r in rr]);lo=np.array([r['ci_low']*100 for r in rr]);hi=np.array([r['ci_high']*100 for r in rr]);ax.errorbar(np.arange(3)+(i-1)*.08,v,yerr=[np.maximum(0,v-lo),np.maximum(0,hi-v)],marker=['o','s','^'][i],capsize=4,label=f'Head {m}%')
    ax.set_xticks(range(3),['0.3','0.5','0.8']);ax.set_ylim(80,102);ax.set_ylabel('Success rate (%)');ax.set_xlabel('Drop height (m)');ax.grid(axis='y',alpha=.2);ax.legend();save(fig,'11_final_robustness_ci')
    seeds=[42,43,44];before=[];after=[];pairs=[];extrows=[]
    for s in seeds:
        d=e.group(f'test/PPO-{s}-500k');f=e.group(f'test/PPO-{s}-1000k');b=metrics(d);c=metrics(f);before.append(b['success_rate']*100);after.append(c['success_rate']*100);g,l=paired(d,f);pairs.append(dict(seed=s,before_successes=b['successes'],after_successes=c['successes'],before_rate=b['success_rate'],after_rate=c['success_rate'],delta_pp=(c['success_rate']-b['success_rate'])*100,improved=g,regressed=l));extrows.extend([dict(model=f'PPO-{s}-500k',**b),dict(model=f'PPO-{s}-1000k',**c)])
    ref=metrics(e.group('test/Legacy'));extrows.append(dict(model='Legacy',**ref));pd.DataFrame(extrows).to_csv(out/'final_extension_summary.csv',index=False);pd.DataFrame(pairs).to_csv(out/'final_seed_pairs.csv',index=False);print('Extension:',pairs,'mean/std',np.mean(before),np.std(before,ddof=1),np.mean(after),np.std(after,ddof=1))
    fig,ax=plt.subplots(figsize=(7.5,4.4));
    for i,s in enumerate(seeds): ax.plot([0,1],[before[i],after[i]],marker=['o','s','^'][i],lw=1.6,label=f'Seed {s}')
    ax.plot([0,1],[np.mean(before),np.mean(after)],color='black',ls='--',marker='D',label='Mean');ax.axhline(ref['success_rate']*100,color='gray',ls=':',label='Legacy reference');ax.set_xticks([0,1],['500k','1M']);ax.set_xlim(-.12,1.18);ax.set_ylim(0,100);ax.set_ylabel('Success rate (%)');ax.set_xlabel('Total training steps');ax.legend(loc='lower right',ncol=2,fontsize=9);ax.grid(axis='y',alpha=.2);save(fig,'12_multiseed_extension')
    fig,ax=plt.subplots(figsize=(6.8,4.2));v=[np.mean(before),np.mean(after)];sd=[np.std(before,ddof=1),np.std(after,ddof=1)];ax.bar([0,1],v,yerr=sd,color=['#aaaaaa','#4e7395'],capsize=6,width=.55);ax.set_xticks([0,1],['500k','1M']);ax.set_ylim(0,105);ax.set_ylabel('Success rate (%)');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    for i in range(2): ax.text(i,v[i]+sd[i]+2,f'{v[i]:.1f} ± {sd[i]:.2f}',ha='center')
    save(fig,'13_multiseed_mean_sd')
    for key,label,name in [('success_rate','Training success rate (%)','14_multiseed_learning'),('mean_reward','Mean episode reward','15_multiseed_reward')]:
        fig,ax=plt.subplots(figsize=(9.0,4.2));
        for s in seeds:
            color={42:'#416c9a',43:'#c67d36',44:'#4e9275'}[s];first=True
            for phase in ['ankle30k','ankle130k','symmetric100k','symmetric370k','symmetric870k']:
                src=e if phase=='symmetric870k' else t; paths=[n for n in src.names if n.startswith(f'training/seed{s}/{phase}/') and n.endswith('/updates.csv')];assert len(paths)==1;d=src.csv(paths[0]);x=(d.total_steps+(130000 if phase.startswith('symmetric') else 0))/1000;y=d[key]*(100 if key=='success_rate' else 1);ax.plot(x,y,color=color,lw=1.2,label=f'Seed {s}' if first else None);first=False
        for x in [30,130,230,500]: ax.axvline(x,color='gray',ls=':',lw=.8)
        ax.set_xlabel('Cumulative training steps (k)');ax.set_ylabel(label);ax.grid(axis='y',alpha=.2);ax.legend(ncol=3,loc='lower right');
        if key=='success_rate': ax.set_ylim(0,105)
        save(fig,name)
    # validation and first independent test: stored selection is never recomputed from test.
    models=['Legacy','PPO-42','PPO-43','PPO-44'];vr=[]
    for m in models: vr.append(dict(model=m,validation_successes=metrics(t.group('validation/'+m))['successes'],**metrics(t.group('test/'+m))))
    pd.DataFrame(vr).to_csv(out/'final_model_selection_summary.csv',index=False)
    report=dict(baselines=bs,robustness=rb,extension=extrows,seed_pairs=pairs,model_selection=vr,mean_before=float(np.mean(before)),sd_before=float(np.std(before,ddof=1)),mean_after=float(np.mean(after)),sd_after=float(np.std(after,ddof=1)),feedback_pair_gain=gain,feedback_pair_loss=loss,mcnemar_exact=p,robustness_failures=dict(total=len(fail),backward=int((fail.initial_observed_tilt<0).sum()),forward=int((fail.initial_observed_tilt>0).sum()),falls=int((fail.reason=='Fall').sum()),timeouts=int((fail.reason=='Timeout').sum())))
    (out/'final_statistics.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print('Done:',out)
if __name__=='__main__': main()
