from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,TwoSlopeNorm
from matplotlib.backends.backend_pdf import PdfPages
root=Path("simulations/LAPLACE_QUOTA")
df=pd.read_csv(root/"results_summary.csv")
order=['Bootstrap']+sorted(set(df.Method)-{'Bootstrap'})
labels=['Bootstrap']+[f'{int(t[1]):,}  /  {int(t[3]):,}' for t in [s.split('_') for s in order[1:]]]
na=[('ln_na_true','Sodium'),('ln_na_true:c_age','Na × age')]
sur=[('HbA1c','HbA1c'),('eGFR','eGFR'),('Insulin','Insulin'),('BMI','BMI'),('Age:Insulin','Age × ins.')]
cd=[('CD4_COUNT_BSL_sqrt_v','CD4'),('AGE_AT_MED_START_v','Age')]
groups=[('Nutrition · SBP','NUTRITION','SBP',na),('Nutrition · HTN','NUTRITION','HTN',na),
        ('Survival · SampleE','SampleE','COX',sur),('Survival · SampleOE','SampleOE','COX',sur),
        ('VCCC · Gaussian','VCCC','LM',[('VL_COUNT_BSL_LOG_v','Viral load')]+cd),
        ('VCCC · Logistic','VCCC','LOGISTIC',cd),('VCCC · Cox','VCCC','COX',cd)]
core=[]
for title,study,model,cols in groups:
 for cov,lab in cols:
  x=df[(df.Setting==study)&(df.Model==model)&(df.Covariate==cov)].set_index('Method').loc[order].reset_index()
  core.append(x.assign(Group=title,Term=lab))
core=pd.concat(core,ignore_index=True)
core.to_csv(root/'results_core.csv',index=False)
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42})
cmap=LinearSegmentedColormap.from_list('se',['#3574a0','#f7faf9','#d17635'])
def plot(metrics,filename,title):
 fig,axes=plt.subplots(3,1,figsize=(15,12),gridspec_kw={'hspace':.52})
 fig.subplots_adjust(left=.137,right=.99,top=.885,bottom=.065)
 fig.text(.025,.965,title,weight='bold',fontsize=18,color='#18324a')
 fig.text(.025,.934,'SRS   /   20 replicates per row   /   20 imputations per replicate     ·     Rows show total K  /  reserved condition quota',fontsize=11)
 for ax,idx in zip(axes,[[0,1],[2,3],[4,5,6]]):
  sub=core[core.Group.isin([groups[i][0] for i in idx])]
  n=len(sub)//10
  ratio=sub.SE_ratio.to_numpy().reshape(n,10).T
  ax.set(xlim=(-.5,n-.5),ylim=(9.5,-.5))
  if metrics:
   arr=sub.MeanAbsBias.to_numpy().reshape(n,10).T
   se=sub.Mean_SE.to_numpy().reshape(n,10).T
   ax.imshow(np.array([[0 if i%2 else 1]*n for i in range(10)]),aspect='auto',cmap=LinearSegmentedColormap.from_list('bg',['white','#edf3f6']))
  else:
   ax.imshow(np.log2(ratio),aspect='auto',cmap=cmap,vmin=-1,vmax=1)
  for i in range(10):
   for j in range(n):
    label=f'{ratio[i,j]:.2f}'
    if metrics:
     val=se[i,j]
     label=f'{arr[i,j]:.1f}  ({val:.3g})'
    ax.text(j,i,label,ha='center',va='center',fontsize=9 if metrics else 10,color='white' if not metrics and ratio[i,j]<.59 else '#102737')
  ax.set_yticks(range(10),labels,fontsize=10)
  ax.set_xticks(range(n),sub.Term.iloc[::10],fontsize=10)
  ax.xaxis.tick_top()
  ax.tick_params(length=0,pad=5)
  for y in [.5,3.5,6.5]:ax.axhline(y,color='#8699a8',lw=.9)
  start=0
  for g in idx:
   name,_,_,cols=groups[g]
   if start:ax.axvline(start-.5,color='#8699a8',lw=1)
   ax.text((start+len(cols)/2)/n,1.118,name,ha='center',transform=ax.transAxes,weight='bold',fontsize=12,color='#18324a')
   start+=len(cols)
  for spine in ax.spines.values():spine.set_visible(False)
 fig.text(.025,.019,'Absolute percentage bias of the mean estimate. Parentheses show mean Rubin SE. Cox estimates use the log hazard ratio scale.' if metrics else 'Mean Rubin SE / empirical SD of pooled estimates within each row.    Blue < 1    ·    White = 1    ·    Orange > 1    |    Colour limits 0.5 and 2.',fontsize=10)
 fig.savefig(root/(filename+'.png'),dpi=155)
 pdf.savefig(fig)
 plt.close(fig)
with PdfPages(root/'quota_comparison.pdf') as pdf:
 plot(False,'quota_ratio','SE ratio by coefficient')
 plot(True,'quota_bias_se','Absolute bias, %  (mean Rubin SE)')


