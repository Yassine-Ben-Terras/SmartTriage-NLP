from pathlib import Path
import json
d=Path(__file__).resolve().parents[1]/'notebooks/04_application_validation'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
a=json.loads((d/'deployment_audit.json').read_text())
fig,ax=plt.subplots(figsize=(8,3.4))
ax.bar(range(1,91),sorted(a['ms']),color='#007A78',width=.85)
ax.set(xlabel='Request rank',ylabel='Response time (ms)',xlim=(0,91))
ax.spines[:].set_visible(False)
ax.set_axisbelow(True)
ax.grid(axis='y',color='#DDE6ED')
for k,c in [('median','#173046'),('p95','#A04510')]:
 ax.axhline(a[k],color=c,ls='--')
 ax.text(1,a[k]+8,f"{k.upper()}   {a[k]:.2f} ms",color=c)
fig.tight_layout()
fig.savefig(d/'latency.png',dpi=180)
