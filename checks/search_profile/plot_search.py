"""Figure B.1. Usage: python plot_search.py <extension.zip|search_specifications.csv> <output.png>."""
import argparse
import csv
import io
from pathlib import Path
from zipfile import ZipFile

def read_specs(path):
    if path.suffix.lower()=='.zip':
        with ZipFile(path) as z:
            names=[n for n in z.namelist() if n.endswith('/results/search_specifications.csv') and not n.startswith('__MACOSX')]
            if len(names)!=1: raise ValueError('Expected one results/search_specifications.csv')
            txt=z.read(names[0]).decode('utf-8-sig')
    else:
        txt=path.read_text(encoding='utf-8-sig')
    rows=[(float(r['band_lo']),float(r['band_hi']),float(r['z'])) for r in csv.DictReader(io.StringIO(txt)) if int(r['start'])==2000 and r['treatment']=='mar_jun']
    if len(rows)!=87 or len({r[:2] for r in rows})!=87:raise ValueError('Expected 87 distinct bands')
    z = {r[:2]:r[2] for r in rows}
    if max(z,key=z.get)!=(2.75,3.75) or round(z[2.75,3.75],3)!=3.733 or round(z[3.,4.5],3)!=2.512:
        raise ValueError('Archived statistics differ from reported settings; check input')
    return rows, z

def plot(src,dst):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator
    rows,z=read_specs(src)
    palette=['#243B6B','#B8560A','#267569']
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':10,
                         'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42}):
        fig,ax=plt.subplots(figsize=(6.45,3.65),dpi=320)
        fig.subplots_adjust(left=.12,right=.985,bottom=.16,top=.95)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#DFE3E7',linewidth=.55)
        ax.axhline(0,color='#7D858C',linewidth=.75)
        for width, style, c in zip([1.,1.5,2.],['-','--',':'],palette):
            subset=sorted(((lo+hi)/2,v) for lo,hi,v in rows if hi-lo==width)
            x,y=zip(*subset)
            ax.plot(x,y,linestyle=style,color=c,lw=1.65,marker='.',markersize=2.7,label=f'{width:g} year' if width==1 else f'{width:g} years')
        for sel, c, marker, label, anno in [
            ((2.75,3.75),palette[0],'D','Highest: 2.75–3.75 years\n$z$ = 3.733',(3.92,4.1)),
            ((3.,4.5),palette[1],'o','Focal: 3–4.5 years\n$z$ = 2.512',(4.74,2.2))]:
            mid=sum(sel)/2; obs=z[sel]
            ax.plot([mid],[obs],ms=5.6,marker=marker,mfc='white',mec=c,mew=1.35,linestyle='none',zorder=5)
            ax.annotate(label,xy=(mid,obs),xytext=anno,color=c,fontsize=8.8,ha='left',va='center',
                        linespacing=1.10,arrowprops=dict(arrowstyle='-',color=c,lw=.7,shrinkA=3,shrinkB=4))
        ax.set_xlim(1.83,9.68);ax.set_ylim(-1.69,4.62)
        ax.xaxis.set_major_locator(MultipleLocator(1));ax.yaxis.set_major_locator(MultipleLocator(1))
        ax.set_xlabel('Midpoint of period band (years)');ax.set_ylabel('Standardized band share, $z$')
        for side in ['bottom','left']:ax.spines[side].set_color('#70767D');ax.spines[side].set_linewidth(.7)
        ax.tick_params(width=.65,length=3,color='#70767D')
        ax.legend(loc='upper right',title='Band width',frameon=False,fontsize=8.6,title_fontsize=9,handlelength=2.4)
        fig.savefig(dst,dpi=320,facecolor='white')
        plt.close(fig)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('input',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    plot(a.input,a.output)
