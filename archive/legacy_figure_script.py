from pathlib import Path
import csv,re,shutil,hashlib,zipfile
import pandas as pd
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent; r=p/'results'; f=p/'figures'; f.mkdir(exist_ok=True)
for name in ['latency_readable.csv','03_combined_retention.csv']: shutil.copy2(p/'source'/name,r/name)
# Extract contiguous CSV tables from terminal transcripts, preserving each block separately.
e=r/'recovered_terminal_tables';e.mkdir(exist_ok=True)
for src in sorted((p/'source').glob('*.txt')):
 lines=src.read_text(errors='replace').splitlines(); i=0; n=0
 while i<len(lines):
  h=lines[i].strip(); cols=h.split(',')
  if len(cols)>=4 and all(re.fullmatch(r'[A-Za-z_][A-Za-z_0-9.]*',x) for x in cols):
   j=i+1
   while j<len(lines) and len(next(csv.reader([lines[j]])))==len(cols) and not lines[j].startswith('C:\\') and lines[j].strip(): j+=1
   if j-i>=3:
    n+=1; (e/f'{src.stem.replace("Pasted text", "log")}_{n:02d}.csv').write_text('\n'.join(lines[i:j])+'\n');i=j;continue
  i+=1
for name in ['trial05_full','trial05_smoke']:
 d=pd.read_csv(r/(name+'.csv'))
 for metric in ['F1','HR','Bytes','Latency_ms']:
  fig,ax=plt.subplots(figsize=(10,6))
  for method,g in d.groupby('method'): ax.plot(g.budget,g[metric],marker='o',label=method)
  ax.set(xlabel='Serialized budget (bytes)',ylabel=metric,title=f'{name.replace("_"," ")} — {metric}');ax.set_xscale('log',base=2);ax.set_xticks(sorted(d.budget.unique()),labels=sorted(d.budget.unique()));ax.grid(alpha=.2);ax.legend(ncol=2,fontsize=8);fig.tight_layout()
  for ext in ['png','svg']:fig.savefig(f/f'{name}_{metric}.{ext}',dpi=180)
  plt.close(fig)
d=pd.read_csv(r/'latency_readable.csv')
for env,g in d.groupby('environment'):
 for metric in ['F1','HR','Bytes','ms']:
  fig,ax=plt.subplots(figsize=(10,6))
  for method,t in g.groupby('method'):ax.plot(t.budget,t[metric],marker='o',label=method)
  ax.set(xlabel='Budget (bytes)',ylabel=metric,title=f'{env} — archived combined benchmark: {metric}');ax.legend(ncol=2,fontsize=8);ax.grid(alpha=.2);fig.tight_layout()
  for ext in ['png','svg']:fig.savefig(f/f'{env}_{metric}.{ext}',dpi=180)
  plt.close(fig)
d=pd.read_csv(r/'03_combined_retention.csv')
for (env,axis,budget),g in d.groupby(['environment','axis','budget']):
 fig,ax=plt.subplots(figsize=(10,6))
 for method,t in g.groupby('method'):ax.plot(t.bin,t.recall,marker='o',label=method)
 ax.set(xlabel=axis,ylabel='Recall (reported scale)',title=f'{env} retention — {budget} bytes');ax.legend(fontsize=7,ncol=2);ax.grid(alpha=.2);fig.tight_layout()
 for ext in ['png','svg']:fig.savefig(f/f'retention_{env}_{axis}_{budget}.{ext}',dpi=180)
 plt.close(fig)
