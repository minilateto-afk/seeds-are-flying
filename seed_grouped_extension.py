"""Reproduce grouped least-squares identities; descriptive analysis only."""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent

def fit(x, y, weights=None):
    x, y = np.asarray(x, float), np.asarray(y, float)
    w = np.ones(len(x)) if weights is None else np.asarray(weights, float)
    X = np.column_stack((np.ones(len(x)), x))
    if len(np.unique(x)) < 2 or np.any(w <= 0):
        raise ValueError('Need two distinct settings and positive weights')
    return np.linalg.lstsq(X * np.sqrt(w[:, None]), y * np.sqrt(w), rcond=None)[0]

def grouped(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    levels, counts = np.unique(x, return_counts=True)
    means = np.array([y[x == g].mean() for g in levels])
    theta = fit(x, y)
    weighted = fit(levels, means, counts)
    unweighted = fit(levels, means)
    xbar, ybar = np.average(levels, weights=counts), np.average(means, weights=counts)
    slope = np.sum(counts * (levels-xbar) * (means-ybar)) / np.sum(counts*(levels-xbar)**2)
    formula = np.array([ybar - slope*xbar, slope])
    W = float(sum(np.sum((y[x == g]-m)**2) for g,m in zip(levels,means)))
    B = float(np.sum(counts*(means-ybar)**2))
    E = float(np.sum(counts*(means-weighted[0]-weighted[1]*levels)**2))
    SSE = float(np.sum((y-theta[0]-theta[1]*x)**2))
    SST = float(np.sum((y-y.mean())**2))
    np.testing.assert_allclose(theta, weighted, atol=1e-12)
    np.testing.assert_allclose(theta, formula, atol=1e-12)
    if len(set(counts)) == 1:
        np.testing.assert_allclose(theta, unweighted, atol=1e-12)
    np.testing.assert_allclose([SSE,SST], [W+E,W+B], atol=1e-12)
    # Check the objective identity at several non-optimal parameter choices as well.
    for a,b in [(0,0),(1,-2),(-3,4),tuple(theta)]:
        np.testing.assert_allclose(np.sum((y-a-b*x)**2), W+np.sum(counts*(means-a-b*levels)**2), atol=1e-10)
    r2 = 1-SSE/SST if SST > 0 else None
    r2g = 1-E/B if B > 0 else None
    if r2g is not None:
        np.testing.assert_allclose(r2, r2g*B/(W+B), atol=1e-12)
        assert -1e-12 <= r2 <= r2g+1e-12 <= 1+2e-12
    return dict(n=len(x), levels=levels.tolist(), counts=counts.tolist(), means=means.tolist(),
                raw_coefficients=theta.tolist(), weighted_coefficients=weighted.tolist(),
                unweighted_coefficients=unweighted.tolist(), W=W,B=B,E=E,SSE=SSE,SST=SST,
                R2_raw=r2,R2_weighted_means=r2g,
                within_fraction_total=W/SST if SST>0 else None,
                within_fraction_residual=W/SSE if SSE>0 else None,
                mean_deviation_fraction_residual=E/SSE if SSE>0 else None)

if __name__ == '__main__':
    with (ROOT/'seed_measurements.csv').open(encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
    results={}
    for key in ['wing_length','weight']:
        r=[row for row in rows if row['experiment']==key]
        assert len(r)==15
        results[key]=grouped([float(row['predictor_value']) for row in r], [float(row['time_s']) for row in r])
    # Constructed example, explicitly NOT experimental records.
    counts=[2,2,10]; levels=[1,2,3]; means=[2,5,6]
    example=grouped(np.repeat(levels,counts), np.repeat(means,counts))
    np.testing.assert_allclose(example['weighted_coefficients'], [7/13,24/13])
    np.testing.assert_allclose(example['unweighted_coefficients'], [1/3,2])
    assert not np.allclose(example['weighted_coefficients'],example['unweighted_coefficients'])
    # Degenerate B=0 case: group R2 is undefined even when raw SST is positive.
    flat=grouped([1,1,2,2],[0,2,0,2])
    assert flat['R2_weighted_means'] is None and abs(flat['R2_raw'])<1e-12
    payload={'experiments':results,'synthetic_counterexample':example,'note':'No inferential tests; model identity and release order were not recorded.'}
    (ROOT/'seed_grouped_summary.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    fields=['W','B','E','SSE','SST','R2_raw','R2_weighted_means','within_fraction_total','within_fraction_residual','mean_deviation_fraction_residual']
    with (ROOT/'seed_grouped_results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['experiment']+fields);writer.writeheader()
        for name,r in results.items(): writer.writerow({'experiment':name,**{k:r[k] for k in fields}})
    available={f.name for f in font_manager.fontManager.ttflist}
    font=next((f for f in ['Noto Sans CJK TC','Noto Sans TC','Microsoft JhengHei'] if f in available),None)
    plt.rcParams.update({'font.family':font or 'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False})
    names=['翅長實驗','重量實驗'] if font else ['Wing length','Model mass']
    fig,ax=plt.subplots(figsize=(7.8,2.65),layout='constrained')
    vals=np.array([r['within_fraction_residual']*100 for r in results.values()]); ys=np.arange(2)
    ax.barh(ys,vals,color='#4B8290',height=.46,label='組內散布 W' if font else 'Within-group W')
    ax.barh(ys,100-vals,left=vals,color='#D5AC74',height=.46,label='組平均偏離 E' if font else 'Group-mean lack of fit E')
    for i,v in enumerate(vals):
        ax.text(v/2,i,f'{v:.2f}%',ha='center',va='center',color='white',weight='bold')
        if 100-v>10: ax.text((100+v)/2,i,f'{100-v:.2f}%',ha='center',va='center',color='#382C1E')
        else: ax.annotate(f'{100-v:.2f}%',xy=(100-(100-v)/2,i),xytext=(90,i-.38),ha='center',fontsize=9,arrowprops={'arrowstyle':'-','color':'#8C6B3E'})
    ax.set(yticks=ys,yticklabels=names,xlim=(0,100),xticks=[0,25,50,75,100],xticklabels=['0%','25%','50%','75%','100%'],title='原始資料殘差平方和的組成（SSE = W + E）' if font else 'Composition of residual sum of squares (SSE = W + E)')
    ax.set_ylim(1.65,-.65);ax.legend(loc='lower center',bbox_to_anchor=(.5,-.39),ncol=2,frameon=False,fontsize=9)
    fig.savefig(ROOT/'seed_sse_decomposition.png',dpi=300,facecolor='white');plt.close(fig)
    print(json.dumps(payload,ensure_ascii=False,indent=2))
    print('All identity and counterexample checks passed.')
