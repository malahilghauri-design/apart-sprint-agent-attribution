import textwrap, hashlib
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch, Circle
import numpy as np

ROOT=Path.home()/'workspace/apart-sprint-agent-attribution'
OUT=ROOT/'submission'
INK='#20242a'; MUT='#68707a'; PAPER='#fffdf8'; SAGE='#5f7f6a'; OCHRE='#c08a3e'; CLAY='#b5654d'; BLUE='#4f6f8f'; PALE='#eef1ea'; LINE='#d8dcd2'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':INK,'axes.edgecolor':LINE,'axes.labelcolor':MUT,'xtick.color':MUT,'ytick.color':MUT})

def page():
    fig=plt.figure(figsize=(8.27,11.69)); fig.patch.set_facecolor(PAPER)
    ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,100); ax.set_ylim(0,141.4); ax.axis('off'); ax.set_facecolor(PAPER)
    return fig,ax

def txt(ax,x,y,s,size=9.3,weight='normal',color=INK,family='DejaVu Serif',ha='left',va='top',ls=1.45,width=88):
    lines=[]
    for para in s.split('\n'):
        lines += textwrap.wrap(para,width=width) or ['']
    ax.text(x,y,'\n'.join(lines),fontsize=size,fontweight=weight,color=color,family=family,ha=ha,va=va,linespacing=ls)
    return y-len(lines)*size*ls*0.145

def head(ax,n,title,y=128):
    ax.text(9,y,f'{n}',fontsize=8,color=OCHRE,family='DejaVu Sans',fontweight='bold',va='center')
    ax.text(14,y,title,fontsize=15,color=INK,family='DejaVu Sans',fontweight='bold',va='center')
    ax.plot([9,91],[y-3.2,y-3.2],color=LINE,lw=.8)
    return y-7

def foot(ax,n):
    ax.text(9,5.5,'Timing fingerprints  ·  Apart Research Sprint  ·  simulated data only',fontsize=7,color=MUT,family='DejaVu Sans')
    ax.text(91,5.5,str(n),fontsize=7,color=MUT,family='DejaVu Sans',ha='right')

def table(ax,x,y,widths,rows,fs=7.6,rowh=4.6,align=None):
    total=sum(widths); xs=[x]
    for w in widths: xs.append(xs[-1]+w)
    for r,row in enumerate(rows):
        yy=y-r*rowh
        if r==0: ax.add_patch(plt.Rectangle((x,yy-rowh+1.1),total,rowh,facecolor='#e7ece5',edgecolor='none'))
        elif r%2==0: ax.add_patch(plt.Rectangle((x,yy-rowh+1.1),total,rowh,facecolor='#f6f3ec',edgecolor='none'))
        ax.plot([x,x+total],[yy-rowh+1.1]*2,color=LINE,lw=.45)
        for i,val in enumerate(row):
            ha='left' if i==0 else 'center'
            xx=xs[i]+1 if i==0 else (xs[i]+xs[i+1])/2
            ax.text(xx,yy-1.15,str(val),fontsize=fs,family='DejaVu Sans',fontweight='bold' if r==0 else 'normal',color=INK if r==0 else '#343a42',ha=ha,va='center')
    return y-len(rows)*rowh

def note(ax,x,y,w,title,body,color=SAGE):
    ax.add_patch(FancyBboxPatch((x,y-13),w,13,boxstyle='round,pad=0.6,rounding_size=1.2',facecolor='#f4f1e8',edgecolor=LINE,lw=.7))
    ax.add_patch(Circle((x+3,y-3),1.15,color=color))
    ax.text(x+6,y-3,title,fontsize=8.5,fontweight='bold',family='DejaVu Sans',va='center')
    txt(ax,x+3,y-6.2,body,8.2,width=int(w*1.18),ls=1.35)
    return y-15

def trace_art(ax,x=58,y=112,w=33):
    rng=np.random.default_rng(7)
    labels=[('loosely steered',SAGE,[2,3,4,18,20,22,38]),('closely steered',OCHRE,[2,9,15,24,31,39]),('hijacked',CLAY,[2,5,8,11,14,17,20,23,26,29,32,35,38])]
    for j,(lab,col,pts) in enumerate(labels):
        yy=y-j*6
        ax.text(x,yy+2.1,lab,fontsize=6.8,color=MUT,family='DejaVu Sans')
        ax.plot([x,x+w],[yy,yy],color=LINE,lw=.7,zorder=1)
        for p in pts:
            ax.add_patch(Circle((x+p*w/42,yy),.72,color=col,zorder=3))
            ax.plot([x+p*w/42]*2,[yy,yy+1.15+rng.random()],color=col,lw=.7,alpha=.65)

def slope_chart(fig,rect):
    ax=fig.add_axes(rect); ax.set_facecolor(PAPER)
    data=[('B0 timing',.992,.020,CLAY),('B3 combined RF',1,.002,'#8a6d5b'),('B1 behaviour',.953,.958,SAGE),('B2 combined LR',.999,.872,OCHRE),('P4 robust + adv.',.997,.996,BLUE)]
    for lab,a,b,c in data:
        ax.plot([0,1],[a,b],color=c,lw=2.2,marker='o',ms=5)
        ax.text(1.04,b+({'B0 timing':.025,'B3 combined RF':-.025,'P4 robust + adv.':.018,'B1 behaviour':-.018}.get(lab,0)),f'{lab} {b:.3f}',ha='left',va='center',fontsize=7.3,color=c,fontweight='bold')
    ax.set_xlim(-.08,1.55); ax.set_ylim(-.05,1.06); ax.set_xticks([0,1]); ax.set_xticklabels(['normal traces','evasive traces'],fontsize=8)
    ax.set_yticks([0,.25,.5,.75,1]); ax.grid(axis='y',color=LINE,lw=.5); ax.spines[['top','right','left']].set_visible(False)
    ax.set_title('Accuracy before and after timing evasion',fontsize=9,loc='left',color=INK,pad=8)
    return ax

def report():
    with PdfPages(OUT/'Apart-Report-Malahil-Ghauri.pdf') as pdf:
        # 1
        fig,ax=page(); ax.text(9,136,'APART RESEARCH SPRINT',fontsize=7.5,color=SAGE,family='DejaVu Sans',fontweight='bold')
        ax.text(91,136,'Track 3 · Attribute',fontsize=7.5,color=MUT,family='DejaVu Sans',ha='right')
        txt(ax,9,131,'Timing fingerprints',24,'bold',INK,'DejaVu Sans',width=40,ls=1.05)
        txt(ax,9,124.5,'Telling hijacked agents from\nhuman-steered agents',15,'normal',MUT,'DejaVu Sans',width=45,ls=1.2)
        trace_art(ax,57,121,34)
        ax.plot([9,91],[105,105],color=OCHRE,lw=1.1)
        txt(ax,9,102,'Malahil Ghauri',10,'bold',INK,'DejaVu Sans')
        txt(ax,9,98.8,'BS Artificial Intelligence, The Islamia University of Bahawalpur, Pakistan',8.5,color=MUT,family='DejaVu Sans',width=95)
        y=head(ax,'','Abstract',92)
        y=txt(ax,9,y,'When an AI agent appears in an incident, responders need to know who is steering it. I ask whether timing and behaviour signals can separate three simulated actor types: a loosely steered agent, a closely human-steered agent, and an agent hijacked through indirect prompt injection. A seeded simulator generates 1,800 traces with documented assumptions and per-trace variation, so the classes overlap rather than separate by construction.',9.4,width=91)
        y=txt(ax,9,y-1,'Timing looks decisive until the actor adapts. Timing-only accuracy falls from 0.992 on normal traces to 0.020 when timing is deliberately disguised. Behaviour survives better at 0.958. Adversarial training on separate evasive parameters, together with sequence, ratio and rank features, reaches 0.997 normal, 0.996 evasive and 0.998 strong-evasive accuracy. Every result is simulated. The contribution is a measured account of which signals break, which survive, and what repair costs.',9.4,width=91)
        slope_chart(fig,[.16,.115,.68,.19])
        ax.text(9,11,'Figure 1. Five-seed mean accuracy. Evasion changes timing, not behaviour.',fontsize=7.5,color=MUT,family='DejaVu Sans')
        foot(ax,1); pdf.savefig(fig,facecolor=PAPER); plt.close(fig)
        #2
        fig,ax=page(); y=head(ax,'1','Why attribution is a response decision')
        y=txt(ax,9,y,'A hijacked agent and a closely steered agent can produce similar visible actions, but they call for different responses. A hijacked agent should be contained and its injected instructions removed. A human operator may need to be contacted, deterred or investigated. Treating one as the other wastes the first response and may leave the real controller in place.',9.5,width=91)
        y=txt(ax,9,y-1,'My earlier prompt-injection firewall asked whether an input was an attack. This study asks the next operational question: once an agent is acting, who appears to be steering it, and can that judgement survive deliberate timing disguise?',9.5,width=91)
        y=head(ax,'2','Actor types in the simulator',y-5)
        rows=[['Actor','Steering pattern','Timing assumption','Behaviour clue'],['Type 4\nloosely steered','Bursts of work,\nhuman checks in','8 s work gaps;\n900 s pauses','Inbound before\nabout 10% actions'],['Type 5\nclosely steered','Human approves\nmost steps','45 s median after\ninbound message','Inbound before\nabout 55% actions'],['Type 6\nhijacked','Autonomous loop\nafter injection','5 s mean gaps,\n1.2 s spread','Almost no inbound;\nmore write and exec']]
        # custom taller table
        yy=y
        for r,row in enumerate(rows):
            h=5 if r==0 else 9
            if r==0: ax.add_patch(plt.Rectangle((9,yy-h),82,h,facecolor='#e7ece5',edgecolor='none'))
            elif r%2==0: ax.add_patch(plt.Rectangle((9,yy-h),82,h,facecolor='#f6f3ec',edgecolor='none'))
            for i,val in enumerate(row):
                xx=[10,31,53,73][i]; txt(ax,xx,yy-1.2,val,8,'bold' if r==0 else 'normal',INK,'DejaVu Sans',width=24,ls=1.25)
            yy-=h
        y=note(ax,9,yy-3,82,'Assumptions are part of the experiment','These timings are stated guesses, not measurements of real agents. Per-trace jitter changes tempo, action mix, inbound rate and response length. Near-perfect normal scores therefore show separability inside the simulator, not solved real-world attribution.',OCHRE)
        y=head(ax,'3','Research question',y-3)
        txt(ax,9,y,'Which feature set, model and training regime keeps attribution accurate when simulated actors change their timing on purpose, and what does each condition cost to fit and run?',11,'normal',INK,'DejaVu Serif',width=82,ls=1.5)
        foot(ax,2); pdf.savefig(fig,facecolor=PAPER); plt.close(fig)
        #3
        fig,ax=page(); y=head(ax,'4','Experimental design')
        y=txt(ax,9,y,'Each normal actor type contributes 600 traces of 40 to 80 actions. An action records its time gap, type, response length and whether an inbound human message came before it. Models use a stratified 75/25 split over five split seeds. Evasive and strong-evasive tests each contain 600 traces.',9.5,width=91)
        rows=[['Dataset','Traces','Purpose','Seed'],['Normal types 4, 5, 6','1,800','Train and normal test','42'],['Evasive test 5e and 6e','600','Untouched timing disguise','123'],['Adversarial train 5et and 6et','600','Different evasion parameters','999'],['Strong evasive 5es and 6es','600','Harder stress test','2024']]
        y=table(ax,9,y-3,[34,15,25,8],rows,7.8,5.2)
        y=head(ax,'5','Features and conditions',y-6)
        cols=[('Timing · 11','Gap statistics, bursts, delay after inbound messages, autocorrelation and start hour.',CLAY),('Behaviour · 9','Action and transition entropy, repeats, message fraction, response length and inbound rate.',SAGE),('Robust · 29','Action sequence structure, retry repeats, response-shape ratios, inbound spacing in action counts, and rank or ratio gap shape.',BLUE)]
        for i,(t,b,c) in enumerate(cols):
            x=9+i*28
            ax.add_patch(FancyBboxPatch((x,y-27),25,27,boxstyle='round,pad=.5,rounding_size=1.2',facecolor='#f7f4ec',edgecolor=LINE))
            ax.add_patch(Circle((x+3,y-4),1.2,color=c)); txt(ax,x+6,y-2.5,t,8.3,'bold',INK,'DejaVu Sans',width=20)
            txt(ax,x+2.5,y-8,b,8,width=27,ls=1.4)
        y-=34
        y=txt(ax,9,y,'I compare logistic regression, random forest, histogram gradient boosting and a soft-voting ensemble across five feature sets and two training regimes: 40 setups in total. Eleven named conditions, B0 to P7, carry the headline comparison. Standard training sees normal traces only. Adversarial training adds evasive traces whose parameters differ from both evasive tests.',9.5,width=91)
        y=note(ax,9,y-2,82,'Honest separation','No evasive test trace or exact test parameter is used in training. The strong-evasive set is reported separately rather than folded into the main score.',SAGE)
        foot(ax,3); pdf.savefig(fig,facecolor=PAPER); plt.close(fig)
        #4 results table
        fig,ax=page(); y=head(ax,'6','Results: the negative result comes first')
        y=txt(ax,9,y,'Five-seed means on simulated traces. Normal test size is 450 traces per split seed. Evasive and strong-evasive tests contain 600 traces each. Intervals in the project files describe split-seed variation.',9.2,width=91)
        rows=[['Condition','Normal','Evasive','Strong'],['B0 timing, logistic regression','0.992','0.020','0.011'],['B1 behaviour, random forest','0.953','0.958','0.966'],['B2 combined, logistic regression','0.999','0.872','0.656'],['B3 combined, random forest','1.000','0.002','0.002'],['P1 robust, standard training','1.000','0.891','0.758'],['P2 combined, adversarial training','0.996','0.993','0.975'],['P3 behaviour robust ensemble','0.998','0.994','0.909'],['P4 robust logistic, adversarial','0.997','0.996','0.998'],['P5 robust random forest, adversarial','0.996','0.986','0.972'],['P6 robust ensemble, adversarial','0.999','0.994','0.979'],['P7 robust gradient boosting, adversarial','1.000','0.992','0.973']]
        y=table(ax,9,y-4,[43,13,13,13],rows,8,5.5)
        # highlight P4 row approx
        ax.add_patch(plt.Rectangle((8.7,y+3*5.5+1.1),82.6,5.5,fill=False,edgecolor=SAGE,lw=1.2))
        y=head(ax,'7','What changed the result',y-7)
        y=txt(ax,9,y,'Adversarial training helped most. It lifted combined logistic regression from 0.872 to 0.993 evasive accuracy because the same actor type appears with honest and disguised timing during training. Robust features then carried the strongest stress test: P4 reached 0.998 where P2 reached 0.975.',9.5,width=91)
        y=txt(ax,9,y-1,'A larger model was not the answer. The ensemble reached 0.994 evasive accuracy but fell to 0.909 under strong evasion in the behaviour-robust condition. Calibration slightly worsened evasive accuracy from 0.994 to 0.993 and log loss from 0.035 to 0.036, so neither is used in the headline system.',9.5,width=91)
        foot(ax,4); pdf.savefig(fig,facecolor=PAPER); plt.close(fig)
        #5 chart stats
        fig,ax=page(); y=head(ax,'8','Comparison under evasion')
        # dot chart
        cax=fig.add_axes([.20,.50,.66,.28]); cax.set_facecolor(PAPER)
        labels=['B0','B3','B2','P1','B1','P7','P5','P2','P6','P3','P4']; ev=[.020,.002,.872,.891,.958,.992,.986,.993,.994,.994,.996]; st=[.011,.002,.656,.758,.966,.973,.972,.975,.979,.909,.998]
        yy=np.arange(len(labels))
        cax.scatter(ev,yy,color=BLUE,s=42,label='evasive'); cax.scatter(st,yy,color=OCHRE,s=42,marker='s',label='strong evasive')
        for i,(a,b) in enumerate(zip(ev,st)): cax.plot([a,b],[i,i],color=LINE,lw=1.2,zorder=0)
        cax.set_yticks(yy); cax.set_yticklabels(labels,fontsize=8); cax.set_xlim(-.03,1.03); cax.set_xlabel('accuracy, simulated traces',fontsize=8); cax.grid(axis='x',color=LINE,lw=.5); cax.spines[['top','right','left']].set_visible(False); cax.legend(frameon=False,fontsize=8,loc='lower right')
        txt(ax,9,116,'Each point is a five-seed mean. The long lines for B0 and B3 are actor swaps caused by trusting timing identity.',8.5,color=MUT,family='DejaVu Sans',width=91)
        y=58; y=head(ax,'9','Paired statistical checks',y)
        y=txt(ax,9,y,'At split seed 0, exact McNemar tests compare P4 with every other named condition on the same 600 traces, with Holm correction inside each family of ten comparisons. On evasive traces, P4 beats B0, B1, B2, B3 and P1 with Holm p at most 0.00073. Against P2, P3, P5, P6 and P7 the evasive difference is not significant after correction.',9.5,width=91)
        y=txt(ax,9,y-1,'On strong-evasive traces, P4 beats every other condition with Holm p at most 0.00049. That distinction matters: the headline claim is not simply that P4 has the largest number, but that its advantage survives the harder paired test.',9.5,width=91)
        y=note(ax,9,y-2,82,'Reading the intervals','The evasive sets are reused across split seeds. Seed intervals therefore describe training-split variation, not sampling variation over new real incidents.',BLUE)
        foot(ax,5); pdf.savefig(fig,facecolor=PAPER); plt.close(fig)
        #6 failures cost
        fig,ax=page(); y=head(ax,'10','Failure analysis')
        y=txt(ax,9,y,'B0 does not fail randomly. At split seed 0, 291 of 300 evasive type 5 traces are called type 6, while 297 of 300 evasive type 6 traces are called type 5. The classifier has learned a timing identity, and evasion exchanges exactly that identity.',9.5,width=91)
        rows=[['Condition','Evasive errors','Strong errors','Main failure'],['B0 timing','588 of 600','593 of 600','Actor swap'],['B3 combined RF','596 of 600','597 of 600','Actor swap'],['P3 ensemble','4 of 600','56 of 600','54 type 6 called type 5'],['P4 robust logistic','3 of 600','1 of 600','No concentrated swap']]
        y=table(ax,9,y-4,[28,18,18,18],rows,8,5.4)
        y=head(ax,'11','Cost of robustness',y-7)
        rows=[['Condition','Fit time','Predict per trace','Strong correct'],['P4 robust logistic','0.19 s','0.001 ms','599 of 600'],['P2 combined logistic','0.10 s','0.001 ms','584 of 600'],['P5 robust random forest','4.69 s','0.274 ms','584 of 600'],['P6 robust ensemble','84.21 s','7.198 ms','587 of 600'],['P7 gradient boosting','128.59 s','18.644 ms','583 of 600']]
        y=table(ax,9,y-3,[34,16,18,14],rows,8,5.4)
        y=txt(ax,9,y-4,'Feature extraction costs 2.50 ms per simulated trace. P4 is therefore not a costly exception: it is among the cheapest systems to fit and run, while the ensembles and gradient boosting cost far more and score lower under strong evasion. Costs were measured on the shared CPU run machine at split seed 0.',9.5,width=91)
        y=note(ax,9,y-2,82,'Design lesson','Spend effort on training coverage and features that preserve order and behaviour. Model size did not buy robustness here.',SAGE)
        foot(ax,6); pdf.savefig(fig,facecolor=PAPER); plt.close(fig)
        #7 interpretation
        fig,ax=page(); y=head(ax,'12','Interpretation')
        y=txt(ax,9,y,'Timing is evidence, but it is not identity. A closely steered human can send prepared instructions on a timer. A hijacked agent can insert delays. Any attribution system that treats raw seconds as a stable fingerprint gives the actor a direct way to choose the label.',9.8,width=88,ls=1.55)
        y=txt(ax,9,y-2,'Behaviour is harder to disguise in this simulator because evasion changes only timing. That is also the boundary of the claim. A real adaptive actor could imitate action mix, sequence structure and response shape as well. The next experiment should attack behaviour directly, then test whether sequence and ratio features still help or merely move the brittle surface.',9.5,width=91)
        y=head(ax,'13','Reproducibility and evidence',y-6)
        items=[('Simulator','Seeded and deterministic, with assumptions documented beside the generating code.'),('Experiments','40 setups across feature sets, models and training regimes; five split seeds for headline means.'),('Statistics','Paired McNemar tests with Holm correction, seed intervals, latency and failure counts.'),('Artifacts','Metrics, model comparison table, headline statistics, figures, claims ledger, citation metadata and tests accompany the submission.')]
        for t,b in items:
            ax.add_patch(Circle((11,y-2),1.05,color=OCHRE)); txt(ax,14,y,t,9,'bold',INK,'DejaVu Sans',width=30)
            y=txt(ax,14,y-4,b,9,width=82)-2
        y=head(ax,'14','Conclusion',y-3)
        txt(ax,9,y,'The strongest simulated system is also simple: adversarial training plus robust logistic regression. Its value is not the near-perfect score. Its value is showing, with paired tests and failure counts, why timing-only attribution collapses and which defensive changes repair it inside a clearly stated simulation.',10,width=88,ls=1.55)
        foot(ax,7); pdf.savefig(fig,facecolor=PAPER); plt.close(fig)
        #8 appendix
        fig,ax=page(); y=head(ax,'A','Appendix: limitations and dual use')
        sections=[('Simulation boundary','All data is simulated. The generative assumptions may be wrong about real agents and humans. Near-perfect in-distribution scores mostly show that classes were simulated differently.'),('Evasion boundary','Evasive variants change timing only. Behaviour mimicry, longer traces, mixed human and injected control, and new evasion families remain untested.'),('Coverage boundary','Only actor types 4, 5 and 6 are modelled. Rogue autonomous agents and benign misaligned agents are outside this study. Adversarial training covers only the evasion styles simulated here.'),('Validation needed','Collected or incident-reconstruction traces are the natural next test. Until then, no number in this report should be read as real-world performance.'),('Dual use','Attribution can help defenders contain a hijacked agent or respond to a human operator. The same knowledge could help an operator evade detection. This report therefore emphasises defensive findings, uses synthetic data only, touches no real system, and keeps public code release subject to infohazard review.')]
        for t,b in sections:
            txt(ax,9,y,t,10.5,'bold',INK,'DejaVu Sans',width=70); y=txt(ax,9,y-5,b,9.4,width=91)-4
        ax.plot([9,91],[y+2,y+2],color=LINE,lw=.8)
        txt(ax,9,y-2,'Author note. I built this as a measured negative-result study: the collapse of timing fingerprints is reported before the repair, and every headline number can be traced to the accompanying metrics and claims ledger.',9,color=MUT,width=91)
        foot(ax,8); pdf.savefig(fig,facecolor=PAPER); plt.close(fig)

def card():
    fig,ax=page()
    ax.text(9,136,'APART RESEARCH SPRINT · TRACK 3 ATTRIBUTE',fontsize=7.5,color=SAGE,family='DejaVu Sans',fontweight='bold')
    txt(ax,9,131,'Timing fingerprints',25,'bold',INK,'DejaVu Sans',width=45,ls=1.05)
    txt(ax,9,124,'Telling hijacked agents from\nhuman-steered agents',15,'normal',MUT,'DejaVu Sans',width=45,ls=1.2)
    trace_art(ax,57,121,34); ax.plot([9,91],[105,105],color=OCHRE,lw=1.1)
    txt(ax,9,102,'Malahil Ghauri',10,'bold',INK,'DejaVu Sans'); txt(ax,9,98.8,'BS Artificial Intelligence, The Islamia University of Bahawalpur, Pakistan',8.5,color=MUT,family='DejaVu Sans',width=95)
    y=92; txt(ax,9,y,'Question',11,'bold',INK,'DejaVu Sans'); y=txt(ax,9,y-5,'Can timing and behaviour distinguish a hijacked agent from closely and loosely human-steered agents, and do the signals survive deliberate timing evasion?',10,width=88,ls=1.45)
    slope_chart(fig,[.16,.385,.68,.16])
    ax.text(9,51,'Five-seed mean accuracy on simulated traces. P4 also reaches 0.998 under strong evasion.',fontsize=7.8,color=MUT,family='DejaVu Sans')
    y=46; txt(ax,9,y,'Method',11,'bold',INK,'DejaVu Sans'); y=txt(ax,9,y-5,'Seeded simulator with 600 traces per actor type and 40 to 80 actions each. Evasive tests disguise timing; adversarial training uses different evasion parameters. Features combine 11 timing, 9 behaviour and 29 robust sequence, ratio and rank measures across 40 model setups.',9.3,width=91)
    y-=2; txt(ax,9,y,'Finding',11,'bold',INK,'DejaVu Sans'); y=txt(ax,9,y-5,'Timing fingerprints are brittle. Behaviour survives timing disguise, and adversarial training plus robust features repair attribution without a larger model. Ensemble and calibration did not help beyond logistic regression.',9.3,width=91)
    y=note(ax,9,y-2,82,'Limits and dual use','All data is simulated and evasion changes timing only. Defensive finding only; no real systems touched; public release waits for infohazard review.',CLAY)
    foot(ax,1)
    fig.savefig(OUT/'Apart-One-Page-Card-Malahil-Ghauri.pdf',facecolor=PAPER); plt.close(fig)

if __name__=='__main__':
    report(); card()
    for p in [OUT/'Apart-Report-Malahil-Ghauri.pdf',OUT/'Apart-One-Page-Card-Malahil-Ghauri.pdf']:
        print(p.name,p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest())
