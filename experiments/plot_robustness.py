import csv, statistics as st, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
rows = list(csv.DictReader(open(sys.argv[1])))
def k(r): s=r['system']; return s if s.startswith('slo') else s.split('-')[0]
fams=[]; [fams.append(r['family']) for r in rows if r['family'] not in fams]
systems=[('orca','Orca','#257de0',''),('sarathi','Sarathi (tuned B)','#f47230','//'),
         ('slo-noreject','SLO-aware, no rejection','#00b894','..'),('slo','SLO-aware','#f2a600','xx')]
plt.rcParams.update({"font.family":"serif","font.size":8})
fig,axes=plt.subplots(1,2,figsize=(7.0,2.4),sharey=True)
for ax,metric,title in [(axes[0],'goodput_norm','Mean-TPOT SLO'),(axes[1],'goodput_p99_norm','Per-request P99-TPOT SLO')]:
    x=np.arange(len(fams)); w=0.2
    for i,(key,label,c,h) in enumerate(systems):
        m=[];e=[]
        for f in fams:
            v=[float(r[metric]) for r in rows if r['family']==f and r['load']=='1.0' and k(r)==key]
            m.append(st.mean(v)); e.append(1.96*st.stdev(v)/len(v)**.5)
        ax.bar(x+(i-1.5)*w,m,w*0.9,yerr=e,color=c,hatch=h,edgecolor='white',linewidth=0.4,
               error_kw=dict(lw=0.6,capsize=1.5,ecolor='#444'),label=label)
    ax.set_xticks(x); short={'sharegpt-like':'Base','short-prompt':'Short','long-prompt':'Long','heavy-tail':'Heavy\ntail','long-short-short':'L-S-S','phase-shift':'Phase\nshift','bursty':'Bursty'}; ax.set_xticklabels([short[f] for f in fams],fontsize=7)
    ax.set_title(title,fontsize=8); ax.grid(axis='y',alpha=0.25); ax.set_axisbelow(True)
    for s in ('top','right'): ax.spines[s].set_visible(False)
axes[0].set_ylabel('Goodput / capacity')
fig.tight_layout(rect=(0,0,1,0.88)); h,l=axes[0].get_legend_handles_labels(); fig.legend(h,l,fontsize=7,ncol=4,loc='upper center',frameon=False); fig.savefig(sys.argv[2],dpi=250,bbox_inches='tight')
