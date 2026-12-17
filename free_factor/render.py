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

def ambiguity():
    from matplotlib.patches import Circle
    fig,axs=plt.subplots(1,3,figsize=(6.7,2.02),gridspec_kw={'wspace':.06})
    for i,ax in enumerate(axs):
        ax.set_aspect('equal');ax.axis('off')
        ax.set(xlim=(-.13,2.17),ylim=(-.2,1.83))
        ticks=6 if i<2 else 3
        center=np.array([1.02,1.23])
        ax.add_patch(Circle(center,.40,fill=False,lw=1.4,edgecolor='#96ACB8'))
        p=np.pi/2+np.arange(ticks)*2*np.pi/ticks
        ax.scatter(1.02+.4*np.cos(p),1.23+.4*np.sin(p),s=26,c=C[1],lw=.45,edgecolor='white',zorder=4)
        if i==0:
            nodes=np.c_[np.linspace(.05,1.99,6),np.full(6,.25)]
            k=6
            edges=list(zip(range(5),range(1,6)))
        else:
            nodes=np.array([[.45,-.04],[1.59,-.04],[1.02,.57]])
            edges=[(0,1),(1,2),(2,0)]
            k=0
            if i==2:
                nodes=np.vstack([[1.02,.16],nodes]);edges=[(0,1),(0,2),(0,3)];k=1
        for a,b in edges:ax.plot(*nodes[[a,b]].T,c='#527083',lw=1.7,zorder=1)
        for a,b,m,c in [(0,k,'o',C[0]),(k,len(nodes),'s',C[2])]:
            if a<b:ax.scatter(*nodes[a:b].T,marker=m,s=64,color=c,edgecolor='white',lw=.65,zorder=2)
    fig.legend(handles=[Line2D([],[],marker=m,ls='',label=l,ms=6.2,c=c) for c,m,l in
       [(C[1],'o','Clock reading'),(C[0],'o','Two-level site'),(C[2],'s','Four-level site')]],
       ncol=3,loc='lower center',bbox_to_anchor=(.5,-.13),columnspacing=1.8,handletextpad=.3)
    finish(fig,'factor_models','Three interpretations of one 384-dimensional history family',
       'The left interpretation uses a six-reading clock and a chain of six two-level sites. The middle one uses a six-reading clock and a cycle of three four-level sites. The right one uses a three-reading clock and a star with a two-level hub and three four-level leaves. Orange dots enumerate readings. Lines encode direct interactions.',
       'These are the exact model topologies for the 64 cases of dimension 384 in dimensions.py. All three maps agree on a 64-dimensional preparation space after the hidden change of basis. In the three-reading interpretation only half of the available 128-dimensional matter space is sampled. The 64 larger cases have dimension 1536.')

def heat():
    from matplotlib.colors import LinearSegmentedColormap
    a=np.load('results/anonymous/0_000.npz')['second']
    f=np.load('results/predicted/0_000.npz')['frame']
    lam,v=np.linalg.eigh(a)
    h=(v*(-np.log(lam)))@v.conj().T
    cmap=LinearSegmentedColormap.from_list('sea',['#FBFCFC','#B9DFDE','#57AFA3','#006E69','#112A4B'])
    fig,axes=plt.subplots(1,2,figsize=(6.55,2.59),gridspec_kw={'wspace':.16})
    for ax,x in zip(axes,[h,f.conj().T@h@f]):
        np.fill_diagonal(x,0.)
        im=ax.imshow(abs(x),cmap=cmap,vmin=0,vmax=.22,interpolation='nearest',extent=(.5,72.5,72.5,.5))
        ax.set_xticks([1,24,48,72]);ax.set_yticks([1,24,48,72])
        ax.set_xlabel('Basis index')
        ax.tick_params(length=2)
    axes[0].set_ylabel('Basis index')
    cb=fig.colorbar(im,ax=list(axes),fraction=.04,pad=.042,ticks=[0,.05,.10,.15,.20])
    cb.set_label('Off-diagonal magnitude')
    finish(fig,'factor_map','An auxiliary state seen in two coordinate systems',
       'The magnitude of the off-diagonal entries of the negative matrix logarithm of the second mixed preparation. The unpartitioned laboratory basis is on the left. The right panel uses the inferred tensor basis. Both use the same color scale.',
       'In case 0_000, the decoder identifies five coordinates of sizes 3, 3, 2, 2 and 2. Each product-basis vector is connected to seven others. This is the imposed preparation structure. The interaction graph of the matter system is learned separately from the history states.')

def sensitivity():
    s=json.load(open('results/summary.json'))
    fig,ax=plt.subplots(figsize=(6.32,2.48))
    x=[r['eps'] for r in s['mixed']][1:]
    for k,l,m,c in [('member','Clock identified','o',C[0]),('forced','All criteria, forced choice','s',C[2]),('strict','All criteria, with rejection','^',C[1])]:
        y=[r[k] for r in s['mixed']][1:]
        ax.plot(x,y,marker=m,c=c,lw=2,ms=5.7,ls='--' if k=='strict' else '-',
                label=l,markeredgecolor='white',markeredgewidth=.45)
    ax.grid(axis='y');ax.set_xscale('log')
    ax.set_ylim(-5,168);ax.set_xlim(7e-7,.07)
    ax.set_yticks([0,40,80,120,160])
    ax.set_xticks(x,[r'$10^{-6}$',r'$10^{-5}$',r'$10^{-4}$',r'$10^{-3}$',r'$10^{-2}$','0.05'])
    ax.minorticks_off()
    ax.set_xlabel('Mixture weight in each auxiliary state')
    ax.set_ylabel('Systems passing (of 160)')
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=3,fontsize=8.1,columnspacing=1.05,handletextpad=.4,borderaxespad=0.)
    finish(fig,'factor_noise','Identifying a clock versus reading it under imperfect preparation',
       'Each auxiliary mixed state includes a small fraction of an independently rotated copy. The ensemble contains 160 systems. The forced-choice decoder selects the smallest relative rank residual. The original decoder may reject the clock.',
       'All 160 systems pass with zero contamination. At a mixture weight of 0.001, all clocks are identified by forced choice. Only 41 systems pass all criteria with forced choice and 32 with the original rule. At weights 0.01 and 0.05 the complete-recovery curves both equal zero. The abscissa denotes a mixing fraction. The study does not simulate shot noise.')
if __name__=='__main__':
    ambiguity()
    heat()
    sensitivity()
