# Step 11. GAM/bin figures, deviance dot plots, learning curves.
# Outputs: *.png
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.edgecolor':'#999999','axes.labelcolor':'#191919',
 'xtick.color':'#666666','ytick.color':'#666666','axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,
 'grid.color':'#e6e6e6','grid.linewidth':0.6,'axes.axisbelow':True})
RAW,BIN,GRAY,TXT,TXT2='#257de0','#f47230','#8c8c8c','#191919','#666666'
FF,CA='#6a4ce2','#00b894'
from common import SEEDS
NS=len(SEEDS)
S=json.load(open('summary.json')); B=json.load(open('bins.json')); T=pd.read_csv('gam_terms.csv')
R=pd.DataFrame([json.loads(l) for l in open('runs.jsonl')])
nice={'VehPower':'VehPower','VehAge':'VehAge (years)','DrivAge':'DrivAge (years)','BonusMalus':'BonusMalus','LogDensity':'log(Density)'}
# 1. GAM smooth + bins (frequency and severity)
for part in ['freq','sev']:
    fig,axs=plt.subplots(2,3,figsize=(7.2,4.6))
    for ax,v in zip(axs.flat,['VehPower','VehAge','DrivAge','BonusMalus','LogDensity']):
        d=T[(T.part==part)&(T['var']==v)].sort_values('x')
        cw=np.cumsum(d.w)/d.w.sum(); keep=(cw>=0.0025)&(cw<=0.9975)|(d.w>0)&False
        lo,hi=d.x[cw>=0.0025].iloc[0],d.x[cw<=0.9975].iloc[-1]; d=d[(d.x>=lo)&(d.x<=hi)]
        ax.fill_between(d.x,d.f-2*d.se,d.f+2*d.se,color=RAW,alpha=0.12,lw=0)
        ax.plot(d.x,d.f,color=RAW,lw=1.6,label='GAM smooth $\\hat f_j$')
        b=B[part][v]; xs=[];ys=[]
        for l,u,m in zip(b['lowers'],b['uppers'],b['means']):
            isint=v!='LogDensity'
            l2,u2=max(l-0.5*isint,lo-0.5*isint),min(u+0.5*isint,hi+0.5*isint)
            if u2<l2: continue
            xs+= [l2,u2]; ys+=[m,m]
            ax.plot([l2,u2],[m,m],color=BIN,lw=2.0,solid_capstyle='butt')
        for u in b['uppers'][:-1]:
            u=u+0.5*(v!='LogDensity')
            if lo<u<hi: ax.axvline(u,color=BIN,lw=0.6,ls=':',alpha=0.8)
        ax.set_title(nice[v],fontsize=9,color=TXT,loc='left')
    ax=axs.flat[5]; ax.axis('off')
    ax.plot([],[],color=RAW,lw=1.6,label='GAM smooth (±2 SE)'); ax.plot([],[],color=BIN,lw=2,label='Bin mean (8 bins)'); ax.plot([],[],color=BIN,lw=0.6,ls=':',label='Cut point')
    ax.legend(loc='center',frameon=False,fontsize=8.5,labelcolor=TXT)
    ax.text(0.5,0.12,'x-axis: central 99.5% of\ntraining policies',ha='center',fontsize=7.5,color=TXT2,transform=ax.transAxes)
    fig.supylabel('Effect on log scale',fontsize=9,color=TXT)
    fig.tight_layout(); fig.savefig(f'gam_smooth{"_sev" if part=="sev" else ""}.png',dpi=220); plt.close(fig)
# 2. deviance dot plots
for part,fn,xl in [('freq','raw_vs_binned.png','Mean Poisson test deviance (lower is better)'),('sev','sev_raw_vs_binned.png','Mean Gamma test deviance (lower is better)')]:
    fig,ax=plt.subplots(figsize=(5.4,3.3))
    rows=[('GLM','GLM-Raw','GLM-Binned'),('FFNN','FFNN-Raw','FFNN-Binned'),('CANN','CANN-Raw','CANN-Binned')]
    for i,(lab,r,b) in enumerate(rows):
        y=2-i
        for name,col,mk,off in [(r,RAW,'o',0.13),(b,BIN,'s',-0.13)]:
            v=S[part][name]
            if 'devs' in v:
                ax.scatter(v['devs'],[y+off]*len(v['devs']),s=10,color=col,alpha=0.45,marker=mk,lw=0)
            ax.scatter([v['test_dev']],[y+off],s=46,color=col,marker=mk,edgecolor='white',lw=1.2,zorder=3)
    gx=S[part]['GAM']['test_dev']; ax.axvline(gx,color=GRAY,lw=1,ls='--'); ax.text(gx,2.55,' GAM',color=TXT2,fontsize=8,va='center')
    if part=='sev':
        hx=S[part]['Homogeneous']['test_dev']; ax.axvline(hx,color='#191919',lw=1,ls=':'); ax.text(hx,2.55,' Intercept-only',color=TXT2,fontsize=8,va='center')
    ax.set_yticks([2,1,0]); ax.set_yticklabels(['GLM','FFNN','CANN']); ax.set_ylim(-0.5,2.75); ax.grid(axis='y',visible=False)
    ax.set_xlabel(xl,fontsize=8.5)
    ax.scatter([],[],color=RAW,marker='o',s=40,label='Raw'); ax.scatter([],[],color=BIN,marker='s',s=40,label='Binned')
    ax.legend(loc='lower right',frameon=False,fontsize=8,labelcolor=TXT,handletextpad=0.2)
    ax.text(0,-0.27,f'Large marker: mean over {NS} seeds (NN); small: individual seeds',transform=ax.transAxes,fontsize=7,color=TXT2)
    fig.tight_layout(); fig.savefig(fn,dpi=220); plt.close(fig)
# 3. learning curves (frequency validation deviance)
C=json.load(open('classical_metrics.json'))
ymin=min(min(c) for c in R[R.part=='freq'].curve); 
for feat,fn,ref in [('raw','raw_learning.png','mu_glm_raw'),('bin','binned_learning.png','mu_glm_bin')]:
    fig,ax=plt.subplots(figsize=(4.2,3.0))
    for model,col,lab in [('ffnn',FF,'FFNN'),('cann',CA,'CANN')]:
        rr=R[(R.part=='freq')&(R.model==model)&(R.feat==feat)]
        for _,r in rr.iterrows(): ax.plot(range(len(r.curve)),r.curve,color=col,lw=0.9,alpha=0.55)
        ax.plot([],[],color=col,lw=1.6,label=lab)
    ax.set_ylim(ymin-0.0003,0.2425); ax.set_xlim(0,42)
    ax.set_xlabel('Epoch',fontsize=8.5); ax.set_ylabel('Validation Poisson deviance',fontsize=8.5)
    ax.legend(frameon=False,fontsize=8,labelcolor=TXT,loc='upper right')
    ax.text(0.99,0.03,f'{NS} seeds per model',transform=ax.transAxes,ha='right',fontsize=7,color=TXT2)
    fig.tight_layout(); fig.savefig(fn,dpi=220); plt.close(fig)
print('ok')
