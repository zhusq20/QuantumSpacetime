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

def clock():
    n=27;k=0
    with np.load(f'observations/n{n}.npz') as z:
        obs=z['plus_counts'][k]/5000.-1
    with np.load(f'results/replay/{n}_{k}.npz') as z: route=z['route']
    fig,axs=plt.subplots(1,2,figsize=(6.65,2.42),sharey=True)
    fig.subplots_adjust(wspace=.09)
    for ax,r,xlab in zip(axs,[np.arange(32),route],['Anonymous clock outcome','Recovered clock position']):
        for j,(axis,color) in enumerate([('Y',C[1]),('Z',C[0])]):
            ax.plot(np.arange(32),obs[r,0,0,j+1],lw=1.45,color=color,
                    marker=['^','o'][j],ms=3.6,mec='white',mew=.35,label=f'{axis} component')
        ax.set(ylim=(-1,1),xlim=(-.7,31.7),xticks=[0,8,16,24,31],xlabel=xlab)
        ax.grid(axis='y')
    axs[0].set_ylabel('Mean spin (Pauli units)')
    fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,1.11),ncol=2)
    finish(fig,'clock_order','Order from conditional spin measurements',
      'Two spin components for the same site and preparation, plotted first by anonymous pointer ID and then by the reconstructed order. Each conditional mean uses 10,000 shots.',
      'The example is site 0 of preparation 0 in the first 27-spin system. Both panels use exactly the same points. Lines guide the eye. The ordering was fitted jointly from 64 preparations, with a final assignment based on eight of them. No true clock ranks were passed to the fit.')

def noise():
    d=json.load(open('results/history.json'))['all']
    fig,ax=plt.subplots(figsize=(6.55,2.55))
    x=np.arange(3)
    for j,(key,name) in enumerate([('exact_graph','All connections'),('exact_order','All 32 positions'),('joint','Both correct')]):
        v=[d[a][key]/8 for a in ['shots100','shots1000','full']]
        ax.bar(x+.235*(j-1),v,.218,color=C[j],label=name)
    ax.set(xticks=x,xticklabels=['100','1,000','10,000'],xlabel='Shots per conditional spin component',ylabel='Share of 800 systems',ylim=(0,103))
    ax.yaxis.set_major_formatter(PercentFormatter())
    ax.grid(axis='y');ax.legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,1.0))
    finish(fig,'noise','A graph can be right while the clock order is wrong',
      'Exact graph, exact pointer order and their intersection for 800 systems. All conditions use 64 preparations and direct ordering before the simulation-based reassignment.',
      'A single wrong edge or a single swapped pair counts as failure. The full shot count is per preparation, clock outcome, site and measurement axis. At 1,000 shots all graphs are correct but only 464 orders are exact.')

def future():
    z=np.load('results/history_summary.npz')
    q=np.quantile(z['fid'][:,1], [.05,.5,.95],axis=0)
    fig,(a,b)=plt.subplots(1,2,figsize=(6.84,2.45),gridspec_kw={'width_ratios':[1,1.15]})
    fig.subplots_adjust(wspace=.40)
    x=np.arange(32)
    a.fill_between(x,q[0],q[2],facecolor='#BDE5DA',label='5th to 95th percentiles')
    a.plot(x,q[1],lw=2.1,c=C[0],label='Median')
    a.set(xlim=(0,31),xticks=[0,8,16,24,31],ylim=(.98,1.0008),xlabel='Recovered clock position',ylabel='Held-out state fidelity')
    a.legend(loc='lower left',fontsize=8.3)
    m=[]
    for k in ('F','swapped'):
        y=np.concatenate([np.load(f)[k].ravel() for f in sorted(Path('results/haar').glob('*.npz'))])
        m.append(y)
    for j,name in enumerate(['Matched phase','Shuffled phase']):
        val=np.sort(1-m[j]); pct=100*np.arange(1,len(val)+1)/len(val)
        b.plot(val,pct,lw=2.0,ls=['-','--'][j],color=C[j],label=name)
    b.set(xscale='log',xlabel='Infidelity at new clock outcomes',ylabel='Cumulative share',ylim=(-2,103),xlim=(1e-12,3))
    b.set_xticks([1e-12,1e-9,1e-6,1e-3,1])
    b.yaxis.set_major_formatter(PercentFormatter())
    b.legend(loc='upper left',fontsize=8.7)
    for ax in [a,b]:ax.grid(axis='y')
    finish(fig,'predictions','Two independent checks on unseen quantum states',
      'Left, fidelity after pointer reassignment for an independent pure state in each of 800 spin systems. Right, error on 4,096 new pointer outcomes in 512 periodic systems with correct or cyclically mismatched phases.',
      'Fidelity is squared wave function overlap. The left axis is zoomed to show the central 90% of the sample. One exceptional system reaches 0.238 at the last position. On the right, infidelity equals one minus fidelity. The matched median infidelity is about 0.00000832.')

def alias():
    fig,(a,b)=plt.subplots(1,2,figsize=(6.75,2.23),sharey=True)
    fig.subplots_adjust(wspace=.08)
    w=np.load('results/winding/0_0.npz')
    k=np.where(w['mult']==2)[0][0]
    z=np.load('results/rotor/0_0.npz')
    x=z['labels'][k]/2048
    # Exact physical phase in the uncalibrated even-frequency model.
    a.scatter(x,(2*x)%1,color=C[1],s=21,edgecolors='white',lw=.4)
    b.scatter(x,(x+w['diff10'][k]/(2*np.pi))%1,color=C[0],s=21,edgecolors='white',lw=.4)
    for ax,lab in zip([a,b],['Reference phase (turns)','Reference phase (turns)']):
        ax.set(xlabel=lab,ylim=(-.04,1.04),xlim=(-.04,1.04),xticks=[0,.25,.5,.75,1],yticks=[0,.25,.5,.75,1])
        ax.grid(axis='both')
    a.set_ylabel('Phase (turns)')
    a.legend(['Matter phase, doubled rates'],loc='lower center',bbox_to_anchor=(.5,1.01),handletextpad=.2)
    b.legend(['Estimate with a unit-gap spin'],loc='lower center',bbox_to_anchor=(.5,1.01),handletextpad=.2)
    finish(fig,'period','An extra internal hand separates two identical half-cycles',
      'Left, exact matter phase for doubled integer couplings. Right, recovered clock phase with one additional spin of known unit gap, measured ten times per quadrature and clock outcome.',
      'The two panels use the first doubled case in shard 0 of the blind winding trial. Reference phase is used only for evaluation. In the left panel the two halves of the clock cycle give the same physical responses. The right panel uses the independently fitted winding and branch at 32 positions, eight of which were withheld from calibration.')
if __name__=='__main__':clock();noise();future();alias()
