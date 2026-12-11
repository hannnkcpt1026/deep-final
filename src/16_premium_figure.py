# Step 16. Gini dot plot. Outputs: premium_gini.png
import json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.edgecolor':'#999999','xtick.color':'#666666','ytick.color':'#666666',
 'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':'#e6e6e6','grid.linewidth':0.6,'axes.axisbelow':True})
RAW,BIN,GRAY,TXT2='#257de0','#f47230','#8c8c8c','#666666'
R=json.load(open('premium.json'))['res']
fig,ax=plt.subplots(figsize=(5.4,3.2))
for i,(lab,r,b) in enumerate([('GLM','GLM-Raw','GLM-Binned'),('FFNN','FFNN-Raw','FFNN-Binned'),('CANN','CANN-Raw','CANN-Binned')]):
    y=2-i
    for name,col,mk,off in [(r,RAW,'o',0.13),(b,BIN,'s',-0.13)]:
        v=R[name]; ax.plot(v['gini_ci'],[y+off]*2,color=col,lw=1.6,alpha=0.55,solid_capstyle='round')
        ax.scatter([v['gini']],[y+off],s=46,color=col,marker=mk,edgecolor='white',lw=1.2,zorder=3)
g=R['GAM']['gini']; ax.axvline(g,color=GRAY,lw=1,ls='--'); ax.text(g,2.55,' GAM',color=TXT2,fontsize=8,va='center')
ax.set_yticks([2,1,0]); ax.set_yticklabels(['GLM','FFNN','CANN']); ax.set_ylim(-0.5,2.75); ax.grid(axis='y',visible=False)
ax.set_xlabel('Gini index of pure premium on test policies (higher = better ranking)',fontsize=8.5)
ax.scatter([],[],color=RAW,marker='o',s=40,label='Raw'); ax.scatter([],[],color=BIN,marker='s',s=40,label='Binned')
ax.legend(loc='lower right',bbox_to_anchor=(1.0,1.0),ncol=2,frameon=False,fontsize=8,handletextpad=0.2)
ax.text(0,-0.27,'Marker: point estimate (NN: mean over %d seeds); bar: 95%% bootstrap interval (500 resamples)'%len(__import__('common').SEEDS),transform=ax.transAxes,fontsize=7,color=TXT2)
fig.tight_layout(); fig.savefig('premium_gini.png',dpi=220)