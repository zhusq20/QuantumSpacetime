"""English figures with paired Markdown and LaTeX captions."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D

out=Path('figures');out.mkdir(exist_ok=True)
C=['#00776E','#BF501E','#414F98','#718693']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
  'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#1B374B',
  'text.color':'#1B374B','axes.edgecolor':'#9DB2BE','axes.axisbelow':True,
  'xtick.color':'#264457','ytick.color':'#264457','xtick.labelsize':9.3,
  'ytick.labelsize':9.3,'axes.linewidth':.8,'grid.color':'#DFE7EB','grid.linewidth':.65,
  'legend.fontsize':9,'legend.frameon':False,'pdf.fonttype':42})
def finish(fig,name,title,cap,body):
    for ext in ['png','pdf']:
        fig.savefig(out/f'{name}.{ext}',bbox_inches='tight',dpi=250,pad_inches=.065)
    plt.close(fig)
    (out/f'{name}.md').write_text(f'# {title}\n\n{cap}\n\n{body}\n')
    code=r'''\begin{figure*}[t]
  \centering
  \includegraphics[width=0.95\textwidth]{figures/NAME.pdf}
  \caption{CAP}
  \label{fig:NAME}
\end{figure*}
'''.replace('NAME',name).replace('CAP',cap.replace('%',r'\%'))
    (out/f'{name}.tex').write_text(code)
from csv import DictReader

def rows(name):
    with open('results/'+name+'.csv') as f:return list(DictReader(f))
def series(rr,key):
    return np.array([float(x[key]) for x in rr])
def probs():
    return [v for v in rows('memory') if v['cohort']=='all']
def mem(z,cond,kind):
    return [a for a in z if a['mode']==kind and a['group']==cond]
def scale(ax,y):
    ax.grid(axis='y')
    ax.set(ylim=(0,101),yticks=[0,25,50,75,100],ylabel=y)
def logaxis(ax):
    ax.set_xscale('log',base=2)
    ax.set(xticks=[1,7,31,127,511,2047],xticklabels=[1,7,31,127,511,'2,047'],
           xlim=(.77,2680),xlabel='Records per observer')
    ax.tick_params(axis='x',labelsize=8.6)
    ax.minorticks_off()

def exchange():
    z=probs()
    fig,axes=plt.subplots(1,2,figsize=(6.85,2.35),gridspec_kw={'wspace':.37})
    for ax,key,y in zip(axes,['match','agree'],['Individual accuracy (%)','Unanimity (%)']):
        for cond,mode,label,c,marker,ls in [('shared','ring','Shared, one message',C[0],'o','-'),
                                  ('shared','solo','Shared, isolated',C[0],'s','--'),
                                  ('independent','ring','Independent, one message',C[1],'^','-'),
                                  ('independent','solo','Independent, isolated',C[1],'D',':')]:
            if key=='match' and cond=='independent' and mode=='solo':continue
            a=mem(z,cond,mode)
            ax.plot(series(a,'n'),100*series(a,key),lw=2 if ls==':' else 1.7,
                    marker=marker,ms=4,c=c,ls=ls,label=label,markeredgewidth=.4,markeredgecolor='white')
        scale(ax,y);logaxis(ax)
    fig.legend(*axes[1].get_legend_handles_labels(),loc='lower center',ncol=2,
               bbox_to_anchor=(.51,.89),columnspacing=2.1,fontsize=8.8)
    finish(fig,'choice_exchange','Agreement and evidence can move in opposite directions',
       'Probability of matching the local interface and probability that three observers give the same answer. A shared switch selects one frame for all observers. Independent switches select frames separately. One message is sent around each directed link. The two isolated accuracy curves coincide and are drawn once.',
       'Exact probabilities are averaged over 1,184 systems. The horizontal axis is logarithmic. At 127 records, a message improves accuracy by 5.66 percentage points for a shared interface and reduces it by 9.70 points for independent interfaces. The corresponding unanimity changes are +15.81 and +20.27 points.')

def recognition():
    a=rows('recognition');b=series(a,'n')
    fig,ax=plt.subplots(figsize=(6.55,2.42))
    for key,c,ln,mark,label in [('recognize_shared',C[0],'-','o','Shared correctly identified'),
            ('recognize_split',C[1],'--','s','Split correctly identified')]:
        ax.plot(b,100*series(a,key),c=c,lw=1.95,ls=ln,marker=mark,label=label,ms=5)
    ax.axhline(50,c=C[3],lw=1.4,ls=':',label='Chance')
    ax.set_xscale('log',base=2);ax.set_xticks(b,b.astype(int))
    ax.set(xlabel='Records per observer',ylabel='Correct diagnoses (%)',ylim=(30,100),yticks=[30,50,70,90,100])
    ax.grid(axis='y');ax.legend(loc='lower center',bbox_to_anchor=(.5,1.00),ncol=3,columnspacing=1.45,fontsize=8.7)
    finish(fig,'choice_diagnosis','Detecting incompatible local interfaces',
         'Three observers exchange their counts and test whether their local interfaces coincide. The two hypotheses receive equal prior probabilities. The split condition samples the six nonunanimous switch settings uniformly. The dotted reference shows fair guessing.',
         'The calculation sums the three binomial counts over all possible values. The balanced accuracy is 51.52% for one record, 85.90% for 127 records and 91.26% for 255 records. This protocol transmits more information than a single vote.')

def network():
    a=rows('network_summary');b=series(a,'n')
    fig,ax=plt.subplots(figsize=(6.4,2.4))
    for key,c,ln,mark,label in [('near',C[0],'-','o','Neighbors'),('far',C[2],'--','s','Most distant pair'),
                   ('mean',C[1],'-','D','All observers')]:
        ax.plot(b,100*series(a,key),c=c,lw=1.95,ls=ln,marker=mark,label=label,ms=5,markeredgewidth=.6,markeredgecolor='white')
    ax.set_xticks(b,b.astype(int))
    ax.set(xlabel='Observers on the ring',ylabel='Agreement (%)',ylim=(-2,85),yticks=[0,20,40,60,80])
    ax.grid(axis='y')
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.00),ncol=3)
    finish(fig,'choice_ring','Local order without universal agreement',
         'Agreement for neighboring pairs, maximally separated pairs and the full ring of unbiased two-state registers. Each point averages internal readings 1 through 64 and independent disordered rings at that size. Pairs are averaged over all starting sites.',
         'The ten sizes use a total of 1,120 independent networks. The first two curves overlap at size three. At size 24 the probabilities are 73.12%, 50.02% and 0.609% respectively. The model includes a symmetric interaction favoring alignment. There is no preferred label.')

def persistence():
    fig,axes=plt.subplots(1,2,figsize=(6.8,2.18),gridspec_kw={'wspace':.36})
    for ax,n in zip(axes,[3,24]):
        rr=[v for v in rows('retention') if int(v['n'])==n]
        for key,c,ls,label in [('uninterrupted',C[0],'-','Record every step'),('all_return',C[1],'--','Read again after delay')]:
            ax.plot(series(rr,'lag'),100*series(rr,key),lw=1.8,ls=ls,color=c,label=label)
        scale(ax,'Same choice (%)')
        ax.set(xlim=(-1,65),xticks=[0,16,32,48,64],xlabel='Delay (internal steps)')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.88),ncol=2)
    finish(fig,'choice_retention','Memory changes the persistence of agreement',
        'After an initial unanimous reading, the left panel follows three registers and the right panel follows 24. The solid line requires the same choice at every intermediate recording. The dashed line tests only the final reading after coherent evolution without intermediate records.',
        'A fresh orthogonal record at every step removes interference between distinct histories. This changes the process, so the two curves are probabilities under different protocols. For an initial unanimous reading and delay 16, the three-register probabilities are 89.07% and 52.61%. Networks are weighted equally, each initialized in the same recorded state.')
if __name__=='__main__':
    exchange();recognition();network();persistence()
