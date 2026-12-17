"""Publication plots in English. Run at the experiment root."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, ScalarFormatter, NullLocator
from matplotlib.lines import Line2D

out=Path('figures'); out.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':9.6,'font.family':'DejaVu Sans','axes.labelsize':10.1,
    'axes.labelcolor':'#152D40','text.color':'#152D40','axes.edgecolor':'#99AAB6',
    'xtick.color':'#314757','ytick.color':'#314757','axes.spines.top':False,
    'axes.spines.right':False,'axes.linewidth':.8,'legend.frameon':False,
    'legend.fontsize':9,'xtick.labelsize':9,'ytick.labelsize':9,
    'lines.linewidth':1.8,'pdf.fonttype':42,'axes.axisbelow':True,
    'grid.color':'#DFE7EC','grid.linewidth':.65})
colors=['#007970','#BB4D14','#4155A5']
markers=['o','s','^']
styles=['-','--','-.']
def line(ax,x,y,i,label):
    ax.plot(x,y,marker=markers[i],ls=styles[i],color=colors[i],markersize=5.2,
            label=label,markeredgecolor='white',markeredgewidth=.6)
def save(fig,name,title,caption,body):
    for ext in ['pdf','png']:
        fig.savefig(out/f'{name}.{ext}',dpi=250,bbox_inches='tight',pad_inches=.04)
    plt.close(fig)
    (out/f'{name}.md').write_text(f'# {title}\n\n{caption}\n\n{body}\n')
    tex=(r'''\begin{figure*}[t]
  \centering
  \includegraphics[width=0.96\textwidth]{figures/NAME.pdf}
  \caption{CAPTION}
  \label{fig:NAME}
\end{figure*}
''').replace('NAME',name).replace('CAPTION',caption.replace('%',r'\%'))
    (out/f'{name}.tex').write_text(tex)

def holes():
    def get(d,keys):
        vals=[]
        for f in sorted(Path('results',d).glob('[0-9]*.npz')):
            with np.load(f) as z:
                vals.append(z[keys[1]][:,2]/z[keys[0]][:,2])
        return np.concatenate(vals)
    fig,ax=plt.subplots(figsize=(6.55,2.57))
    for i,(d,keys,label) in enumerate([('pockets',('W8','WL'),'Shared ground state per pair'),
                        ('common_pair',('A','B'),'One fixed pair of generators')]):
        y=np.linspace(0,1,1501)
        x=np.quantile(get(d,keys),y)
        ax.plot(x,100*y,color=colors[i],ls=styles[i],label=label,lw=2.2)
    ax.set(xlim=(0,43),ylim=(-1,101),xlabel='90% coverage ratio at time 64 (long / short)',ylabel='Cumulative share of states')
    ax.set_xticks(np.arange(0,41,5)); ax.yaxis.set_major_formatter(PercentFormatter())
    ax.legend(loc='upper left',bbox_to_anchor=(0,1.26),ncol=2,borderaxespad=0,handlelength=2.4)
    ax.grid(axis='y')
    save(fig,'hole_spread','A stationary state can hide a large difference in propagation',
         'Each curve covers the same 1,048,576 occupation patterns on 1,048,576 modes. The horizontal axis divides the number of sites needed for 90% of a hole at time 64 in the long-range system by that in the short-range system.',
         'The teal curve uses a matched pair of generators for each ground state. The orange curve fixes both generators across all states, which are then common eigenstates. The medians of the paired ratios are 16.92 and 31.03. The regular grid is a designed family, not a random sample of quantum states. Curves use 1,501 empirical quantiles.')

def weak():
    fig,ax=plt.subplots(figsize=(6.55,2.63))
    w=json.loads(Path('results/weak.json').read_text())['8240']
    x=[8,16,32,64,128]
    for i,level in enumerate((50,75,90)):
        y=np.array(w['first'])[1:6,i][::-1]
        line(ax,x,y,i,f'{level}% coverage')
    ax.set(xlim=(3,133),ylim=(0,300),xticks=x,xlabel=r'Inverse mixing fraction $1/\eta$',ylabel='Doubling time (model units)')
    ax.grid(axis='y');ax.legend(loc='upper left')
    save(fig,'weak_links','How long until a weak channel is visible?',
         'First integer time when the mixed generator requires twice as many sites as the short-range generator for the same missing mass. All three largest systems gave identical crossing times.',
         'The plot shows 67,897,602 modes, a common half-filled ground state, and times 1 through 512. The fraction of generator B runs from 1/8 to 1/128. The crossing time depends on the chosen mass. A log-log regression over these five strengths gives slopes of 0.932, 0.964 and 1.000.')

def spin():
    d=json.loads(Path('results/spin.json').read_text())
    fig,(a,b)=plt.subplots(1,2,figsize=(6.85,2.6))
    fig.subplots_adjust(wspace=.42)
    for i,n in enumerate((16,25,30)):
        z=d[str(n)];s=z['shots']['10000']; x=[8,12,16,24,32,48,64]
        line(a,x,[100*s[str(m)]['exact']/z['count'] for m in x],i,f'{n} spins')
        x=[8,16,32,64]
        line(b,x,[1-z['cases'][str(m)]['haar']['quantiles'][2] for m in x],i,f'{n} spins')
    for ax in (a,b):
        ax.set_xscale('log',base=2); ax.set_xticks([8,16,32,64]);ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.set_xlabel('Input patterns');ax.grid(axis='y')
    a.set(ylabel='Exact graph recovery',ylim=(-4,104))
    a.yaxis.set_major_formatter(PercentFormatter())
    b.set_yscale('log');b.set(ylabel='Median infidelity at step 16',ylim=(.001,1.4))
    fig.legend(*a.get_legend_handles_labels(),loc='upper center',ncol=3,bbox_to_anchor=(.5,1.08))
    save(fig,'spin_recovery','Reconstructing an interaction graph and predicting a fresh state',
         'Graph recovery and held-out state error for 8,192, 1,024 and 128 random systems with 16, 25 and 30 spins, respectively. Each input uses 10,000 independent shots per site and quadrature.',
         'An exact graph requires every undirected edge and non-edge to be correct. The right panel gives one minus the median squared overlap with the true wave function after 16 periods, starting from an independent Haar-random pure state. The fit uses only one-period local probe measurements and a known kicked Ising model class. Overlapping curves indicate equal or nearly equal values. The total shot budget grows with the number of patterns in this figure.')

def pulse():
    z=json.loads(Path('results/pulse.json').read_text())['AB_continuous']
    fig,ax=plt.subplots(figsize=(6.55,2.45))
    for i,window in enumerate(('0.005, 0.01, 0.02','0.25, 0.5, 1','1, 2, 4')):
        line(ax,[4,5,6],[100*a['within'][1]/2048 for a in z[i]],i,'Times '+window)
    ax.set(xlim=(3.91,6.09),ylim=(-3,104),xticks=[4,5,6],xticklabels=['10,000','100,000','1,000,000'],
           xlabel='Shots per site and time',ylabel='Predictions within 10%')
    ax.yaxis.set_major_formatter(PercentFormatter());ax.grid(axis='y')
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=3,fontsize=8.5,columnspacing=1.3)
    save(fig,'pulse_forecast','Which early measurements predict later spreading?',
         'Fraction of 2,048 unseen mixtures of A and B for which predicted 90% coverage at time 64 is within 10% of the simulated value.',
         'A quarter-turn phase pulse is measured at sites 1, 3 and 5 at the three listed times. Each sensor and time uses independent preparations. Maximum likelihood selects one of 1,025 calibration mixtures on 250,002 modes. The tests draw continuous uniform weights outside this grid. This is a restricted one-parameter inverse problem.')

if __name__=='__main__':
    for fn in (holes,weak,spin,pulse): fn()
