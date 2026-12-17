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

def recovery():
    z=json.load(open('results/eval.json'))
    x=np.arange(4)
    fig,ax=plt.subplots(figsize=(6.65,2.72))
    for i,(k,c,l) in enumerate([('10000',C[1],'10,000 shots'),('100000',C[2],'100,000 shots'),('exact',C[0],'Exact moments')]):
        y=np.array([z['k'+str(n)]['pair_'+k+'_all'] for n in range(2,6)])
        ax.bar(x+.245*(i-1),100*y/106,.222,color=c,label=l)
    ax.set_xticks(x,[4,8,16,32]);ax.set_yticks([0,25,50,75,100])
    ax.set_xlim(-.53,3.53);ax.set_ylim(0,103)
    ax.grid(axis='y');ax.set_ylabel('Complete recovery (%)')
    ax.set_xlabel('Number of clock readings')
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=3,borderaxespad=0)
    finish(fig,'hidden_recovery','Reconstructing time and connectivity from anonymous qubits',
      'Exact recovery of the clock membership, every ordered reading and the entire interaction graph after pair calibration. Each group contains 106 independent systems. Shots are per component and per preparation, with conditional measurements sampled separately for each outcome.',
      'For 4, 8, 16 and 32 readings the counts are 97, 72, 47 and 0 at 10,000 shots, 104, 83, 81 and 50 at 100,000 shots, and 106, 105, 106 and 106 with exact moments. At 32 readings, the empty first bar is a measured zero. The separate full tomography experiment is omitted.')

def roles():
    from matplotlib.patches import FancyArrowPatch
    with np.load('results/double/16_0.npz') as a:d=dict(a)
    fig,axes=plt.subplots(1,2,figsize=(6.65,2.72),gridspec_kw={'wspace':.04})
    n=16;at=int(d['attach']);v=np.arange(n)
    for g,ax in enumerate(axes):
        i=next(k for k in '01' if d[k+'_which']==g)
        ids=np.delete(d['perm'],d[i+'_ids'])
        j=d[i+'_J']
        phi=(v-at)*np.pi/8+np.pi/4
        core=np.c_[1.73*np.cos(phi),1.73*np.sin(phi)]
        if g:core=np.c_[(v%4-at%4+3)%4,(v//4-at//4+3)%4]-1.5
        p=core[at]
        more=p+np.array([[.08,1.02],[.8,.8],[1.02,.08]])
        xy=np.array([core[q] if q<16 else more[(q-16)%3] for q in ids])
        for x,y in zip(*np.nonzero(np.triu(j,1))):
            a,b=xy[[x,y]]
            ext=ids[x]>=16 or ids[y]>=16
            wrap=np.linalg.norm(b-a)>2
            if wrap:
                if a[0]==b[0]:rad=.20*np.sign((b[1]-a[1])*a[0])
                else:rad=-.20*np.sign((b[0]-a[0])*a[1])
                ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-',connectionstyle='arc3,rad='+str(rad),
                    shrinkA=0,shrinkB=0,color='#748C9D',lw=1.15,ls=(0,(3,1.4))))
            else:ax.plot(*np.stack([a,b]).T,color=(C[1+g] if ext else '#506C7C'),lw=1.45,zorder=1)
        for mask,c,mark in [(ids<16,C[0],'o'),(ids>=16,C[1+g],'D')]:
            ax.scatter(*xy[mask].T,s=59,c=c,marker=mark,lw=.8,edgecolor='white',zorder=4)
        ax.set_aspect('equal')
        ax.set(xlim=(-2.05,2.75),ylim=(-2.05,2.8))
        ax.axis('off')
    fig.legend(handles=[Line2D([],[],color=c,marker=m,ls=ls,label=l,ms=6.7) for c,m,ls,l in
          [(C[0],'o','','Core spin'),(C[1],'D','','B spin'),(C[2],'D','','A spin'),('#748C9D','','--','Periodic link')]],
          ncol=4,loc='lower center',bbox_to_anchor=(.5,-.06),columnspacing=1.4,handletextpad=.45)
    finish(fig,'hidden_roles','One state with two connected interaction graphs',
     'Two reconstructions of the same 22-qubit state. With A as the clock (left), the remaining spins form a cycle with three B spins attached. With B as the clock (right), a periodic square lattice has three A spins attached. The two fitted graphs have 19 and 35 edges.',
     'Edges are the fitted nonzero two-body terms for case 16_0. Coordinates use the planted layout for display after inference. Dashed lines close the rows and columns of the lattice. Each graph has 19 vertices and is connected. The drawings represent adjacency only.')

def intervention():
    d=json.load(open('results/summary.json'))['curves']
    fig,ax=plt.subplots(figsize=(6.6,2.26))
    x=np.arange(1,8)
    ax.plot(x,d['curve_A'],color=C[0],lw=2.2,marker='o',ms=5.8,label='Clock A')
    ax.plot(x,d['curve_B'],color=C[1],lw=2.2,marker='s',ms=5.3,label='Clock B')
    ax.set(xlabel='Steps from the supplied initial state',ylabel='Prediction fidelity',
           xticks=x,yticks=[0,.25,.5,.75,1],xlim=(.87,7.13),ylim=(-.045,1.06))
    ax.grid(axis='y')
    ax.legend(loc='lower left',ncol=2)
    finish(fig,'hidden_kick','When the two clocks stop agreeing',
       'Mean held-out fidelity after a controlled phase on B and one core spin, with the two learned evolution laws fixed. Each point averages 272 systems. The initial conditional state is supplied separately for each clock and is excluded from the scores.',
       'Both laws predict all seven steps of an unmodified test preparation to numerical precision. The phase is pi times b times the core occupation divided by seven. It preserves A evolution while the frozen B prediction follows a squared cosine and reaches zero at the final reading. This is a constructed intervention, not a generic noise model.')

if __name__=='__main__':
    recovery()
    roles()
    intervention()
