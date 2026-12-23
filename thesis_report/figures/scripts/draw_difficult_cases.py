"""Plot saved predictions for the difficult-case analysis; no model inference."""
from pathlib import Path
import csv, hashlib, json
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[3]
report=ROOT/'thesis_report'
evidence=json.loads((report/'data/qualitative_evidence.json').read_text())
examples=[evidence['examples'][2]]
rows=[r for r in csv.DictReader((report/'data/present_frame_comparison.csv').open()) if r['sequence']=='seq20']
rows.sort(key=lambda r:(float(r['lean_dice']),int(r['source_frame_index'])))
r=rows[len(rows)//2]
e={'sequence':'seq20','ordinal':int(r['source_frame_index']),'source_filename':r['source_filename'],
 'selection':'Median Lean-SAM2 Dice among the 31 primary present post-initialization frames.', 'sources':{}}
for key,v in examples[0]['sources'].items():
 p=v['path'].replace('seq11','seq20')
 if 'prediction' in key:p=p.replace('000069',f"{e['ordinal']:06d}")
 else:p=str(Path(p).parent/(r['source_filename'] if key=='image' else Path(r['source_filename']).stem+'_mask.jpg'))
 e['sources'][key]={'path':p,'sha256':hashlib.sha256(Path(p).read_bytes()).hexdigest()}
examples.extend([e,evidence['examples'][3]])
fig,axes=plt.subplots(3,3,figsize=(10,8.2));fig.subplots_adjust(left=.08,right=.995,top=.955,bottom=.075,wspace=.035,hspace=.28)
for i,e in enumerate(examples):
 for v in e['sources'].values():assert hashlib.sha256(Path(v['path']).read_bytes()).hexdigest()==v['sha256']
 src=np.array(Image.open(e['sources']['image']['path']).convert('RGB'))
 def mask(key):
  im=Image.open(e['sources'][key]['path']).convert('L')
  assert im.size==(src.shape[1],src.shape[0]),(key,im.size,src.shape)
  return np.array(im)>127
 gt=mask('reference');preds=[None,mask('sam21_prediction'),mask('lean_prediction')]
 scores=[]
 for j,(ax,pred) in enumerate(zip(axes[i],preds)):
  ax.imshow(src);ax.contour(gt,levels=[.5],colors=['#00E676'],linewidths=1.3)
  label='Ground truth'
  if pred is not None:
   dice=2*np.logical_and(gt,pred).sum()/(gt.sum()+pred.sum());scores.append(float(dice))
   ax.contour(pred,levels=[.5],colors=['#FF35BE'],linewidths=1.3)
   label=('MedSAM2' if j==1 else 'Lean-SAM2')+f' | Dice {dice*100:.2f}%'
  ax.set_title(label,fontsize=10,pad=5);ax.axis('off')
 e['sam21_dice'],e['lean_dice']=scores
 if i==1:
  assert abs(scores[0]-float(r['sam21_dice']))<1e-10
  assert abs(scores[1]-float(r['lean_dice']))<1e-10
 axes[i,0].text(-.055,.5,f"{e['sequence']} / frame {e['ordinal']}",rotation=90,ha='right',va='center',transform=axes[i,0].transAxes,fontsize=10)
fig.text(.5,.027,'Green: ground-truth boundary     Magenta: predicted boundary',ha='center',fontsize=11)
for ext in ['png','pdf']:fig.savefig(report/f'figures/difficult_case_analysis.{ext}',dpi=240,bbox_inches='tight',pad_inches=.05)
plt.close(fig)
(report/'data/difficult_case_evidence.json').write_text(json.dumps({'scope':'Retrospective examples of difficult tracking; frame Dice is not sequence Dice. A later frame alone does not prove an initialization failure.','examples':examples},indent=2)+'\n')
print([(e['sequence'],e['ordinal'],e['sam21_dice'],e['lean_dice']) for e in examples])
