import numpy as np, pickle, matplotlib; matplotlib.use('Agg')
import config
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'axes.linewidth': 1.1, 'axes.spines.top': False, 'axes.spines.right': False})
R=config.R; O=config.FIG
st=[s for s in pickle.load(open(R+'stage1_lead.pkl','rb')) if s['radar_sensor']==24]
rows=[]; off_by=[]; 
for s in st:
    m=np.isfinite(s['d_rob'])&np.isfinite(s['radar_d'])&np.isfinite(s['d_med'])
    if m.sum()<30: continue
    e1=(s['radar_d']-s['d_rob'])[m]; e2=(s['radar_d']-s['d_med'])[m]; o1,o2=np.median(e1),np.median(e2)
    rows.append(np.c_[s['d_rob'][m],e1-o1,e2-o2]); c=int(np.bincount(s['cls'][m].astype(int)).argmax()); off_by.append((c,o1))
F=np.concatenate(rows); edges=[0,10,20,30,50,80]; lab=[f'{a}-{b}' for a,b in zip(edges[:-1],edges[1:])]
w1=[[(abs(F[(F[:,0]>=a)&(F[:,0]<b),k])<1).mean() for a,b in zip(edges[:-1],edges[1:])] for k in (1,2)]
fig,axs=plt.subplots(1,2,figsize=(7.0,2.4)); x=np.arange(5)
axs[0].bar(x-0.19,w1[0],0.38,color='royalblue',edgecolor='black',lw=0.6,label='Robust (ours)'); axs[0].bar(x+0.19,w1[1],0.38,color='lightgray',edgecolor='black',lw=0.6,label='Full-box median')
axs[0].set_xticks(x); axs[0].set_xticklabels(lab); axs[0].set_xlabel('LiDAR range (m)'); axs[0].set_ylabel('Frames within 1 m of radar'); axs[0].set_ylim(0,1); axs[0].legend(frameon=False,fontsize=7.5,loc='lower left'); axs[0].set_title('(a)',loc='left')
names={2:'car',5:'bus',7:'truck'}; data=[[o for c,o in off_by if c==k] for k in (2,5,7)]
bp=axs[1].boxplot(data,labels=[f'{names[k]}\n(n={len(d)})' for k,d in zip((2,5,7),data)],showfliers=False,whis=(5,95),patch_artist=True)
for b in bp['boxes']: b.set(facecolor='lightsteelblue')
for md in bp['medians']: md.set(color='black')
axs[1].set_ylabel('Per-recording radar $-$ LiDAR offset (m)'); axs[1].set_xlabel('Dominant lead class of recording'); axs[1].set_title('(b)',loc='left')
plt.savefig(O+'fig_range_dependence.png',dpi=300,bbox_inches='tight'); plt.close()
print('within1 by range robust',np.round(w1[0],3),'fullbox',np.round(w1[1],3)); print({names[k]:(len(d),round(float(np.median(d)),2)) for k,d in zip((2,5,7),data)})
# graphical abstract (3 in wide)
fig,ax=plt.subplots(figsize=(3.0,2.2)); ax.set_xlim(0,100); ax.set_ylim(0,72); ax.axis('off')
def bx(x,y,w,h,t,fc): ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.3,rounding_size=1.5',fc=fc,ec='#333',lw=0.9)); ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=6.3)
bx(2,46,28,20,'Camera\n24 Hz\nYOLO+track','#eef3fb'); bx(36,46,28,20,'LiDAR\n10 Hz\nrobust range','#eef3fb'); bx(70,46,28,20,'Radar\nfront ARS\nreference','#fdf1e3')
bx(14,18,72,18,'10 Hz car-following scenes\n371 scenes, 197 min, 221 km','#eaf6ec')
for xx in (16,50): ax.add_patch(FancyArrowPatch((xx,45),(xx+10 if xx==16 else 50,37.5),arrowstyle='-|>',mutation_scale=7,lw=0.9,color='#333'))
ax.add_patch(FancyArrowPatch((84,45),(76,37.5),arrowstyle='<|-|>',mutation_scale=7,lw=0.9,color='#333',ls='--'))
ax.text(50,8,'86.6% of frames within 1 m of radar\n(constant offset removed)',ha='center',va='center',fontsize=6.6,fontweight='bold')
plt.savefig(O+'jsenga.png',dpi=300,bbox_inches='tight'); plt.close()
