"""Overview and four module figures using figures4papers style conventions.

Style reference: https://github.com/ChenLiu-1996/figures4papers/tree/main/scientific-figure-making
Run from AdeSEG with Python and Matplotlib installed:
    python thesis_report/figures/scripts/draw_architecture.py
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

OUT=Path(__file__).resolve().parents[1]
BLUE='#0F4D92'; GRAY='#59636E'; INK='#202833'; GREEN='#DDF3DE'

def apply_publication_style():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,
        'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,
        'svg.fonttype':'none','pdf.fonttype':42})

def finalize_figure(fig,name):
    for ext in ('pdf','svg','png'):
        fig.savefig(OUT/(name+'.'+ext),dpi=300,bbox_inches='tight',pad_inches=.08,facecolor='white')
    plt.close(fig)

def canvas(height=38,inches=3.2):
    fig,ax=plt.subplots(figsize=(8.4,inches))
    fig.subplots_adjust(left=.01,right=.99,bottom=.02,top=.98)
    ax.set(xlim=(0,100),ylim=(0,height));ax.axis('off')
    return fig,ax

def text(ax,x,y,s,size=11,color=INK,weight='normal',ha='center'):
    return ax.text(x,y,s,fontsize=size,color=color,weight=weight,ha=ha,va='center',linespacing=1.3)

def box(ax,x,y,w,h,title,sub='',own=False,title_size=11,sub_size=9.5):
    color=BLUE if own else GRAY
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.12,rounding_size=.65',
        edgecolor=color,facecolor='#EAF2FB' if own else '#F5F6F7',lw=1.5 if own else 1.1,zorder=3))
    text(ax,x+w/2,y+h*(.68 if sub else .5),title,title_size,color,'bold')
    if sub:text(ax,x+w/2,y+h*.29,sub,sub_size)

def arrow(ax,points,color=GRAY,dashed=False):
    x,y=zip(*points)
    ax.plot(x,y,color=color,lw=1.25,ls=(0,(4,2)) if dashed else '-',zorder=1)
    ax.add_patch(FancyArrowPatch(points[-2],points[-1],arrowstyle='-|>',
        mutation_scale=10,color=color,lw=1.25,zorder=2))

def title(ax,s,height):text(ax,2,height-2,s,13,BLUE,'bold',ha='left')

apply_publication_style()
# Figure 3.1 follows archived PolypGen run he5vvpuo. The image strip contains
# cropped seq12 frames 1 and 5 and overlays of their saved masks, in that order.
fig, ax = plt.subplots(figsize=(6.4, 6.65))
fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
ax.set(xlim=(0, 100), ylim=(0, 104))
ax.axis('off')

NATIVE = '#4C5D6D'
MEMORY = '#30675E'
FEATURE = '#647E95'
examples = plt.imread(OUT / 'architecture_examples.png')


def overview_box(x, y, w, h, label, detail='', *, kind='native'):
    edge, fill = {
        'native': (NATIVE, '#FFFFFF'),
        'proposed': (BLUE, '#E1EEFA'),
        'memory': (MEMORY, '#EDF6F2'),
        'panel': ('#C2CCD5', '#F6F8FA'),
    }[kind]
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle='round,pad=0,rounding_size=.7',
        facecolor=fill, edgecolor=edge, lw=1.05, zorder=3 if label else 0,
    ))
    if label:
        text(ax, x+w/2, y+h*(.69 if detail else .5), label, 8, edge, 'bold')
    if detail:
        text(ax, x+w/2, y+h*.29, detail, 7.3)


def overview_arrow(*points, color=NATIVE, dashed=False):
    x, y = zip(*points)
    ax.plot(x, y, color=color, lw=.9, ls='--' if dashed else '-', zorder=1)
    ax.add_patch(FancyArrowPatch(
        points[-2], points[-1], arrowstyle='-|>', mutation_scale=8,
        shrinkA=0, shrinkB=0, lw=.9, color=color, zorder=2,
    ))


def thumbnail(x, y, tile, label):
    width = examples.shape[1] // 4
    ax.imshow(examples[:, tile*width:(tile+1)*width], extent=(x, x+12, y, y+9),
              aspect='auto', zorder=3)
    ax.add_patch(Rectangle((x, y), 12, 9, fill=False, edgecolor=NATIVE, lw=.65, zorder=4))
    text(ax, x+6, y-1.6, label, 7.2)


overview_box(1, 77, 98, 26, '', kind='panel')
text(ax, 3, 100.6, 'A   Automatic target acquisition', 10, INK, 'bold', ha='left')
thumbnail(4, 85.5, 0, 'Source frame')
overview_box(20, 89, 16, 8, 'Hiera + FPN', '32 / 64 / 256 ch')
overview_box(20, 79.5, 16, 6, 'YOLO box')
overview_box(40, 89, 18, 8, 'CAPG', '+ / − point prompts', kind='proposed')
overview_box(40, 79.5, 18, 6, 'Staged candidates', 'YOLO-only; CAPG-only')
overview_box(62, 79.5, 20, 17.5, 'Prompt encoder\n+ mask decoder',
             'Decode each candidate\nRank and confirm')
thumbnail(84, 85.5, 1, 'Frozen mask')
overview_arrow((16, 91), (18, 91), (18, 93), (20, 93))
overview_arrow((18, 91), (18, 82.5), (20, 82.5))
overview_arrow((36, 93), (40, 93))
overview_arrow((49, 89), (49, 85.5), color=BLUE)
overview_arrow((36, 82.5), (40, 82.5))
overview_arrow((58, 82.5), (62, 82.5))
overview_arrow((28, 97), (28, 98.4), (72, 98.4), (72, 97), color=FEATURE)
overview_arrow((82, 90), (84, 90))

overview_box(1, 1, 98, 74, '', kind='panel')
text(ax, 3, 72.3, 'B   Causal propagation and feature enrichment', 10, INK, 'bold', ha='left')
thumbnail(4, 56, 2, 'Frame $t$')
overview_box(19, 56, 17, 9, 'Hiera', 'SAM 2.1 Hiera-B+\nFull-frame encoding')
overview_box(44, 56, 19, 9, 'Memory attention', 'Condition features')
overview_box(70, 56, 26, 9, 'Native mask decoder', 'Mask · presence · pointer')
overview_arrow((16, 60.5), (19, 60.5))
overview_arrow((36, 60.5), (44, 60.5))
overview_arrow((63, 60.5), (70, 60.5))

for i, (channels, width) in enumerate([(32, 10), (64, 8.6), (256, 7.2)]):
    y = 51.8 - i*2.5
    ax.add_patch(Rectangle((20, y), width, 1.9, facecolor='#DCE7F0',
                           edgecolor=FEATURE, lw=.7, zorder=3))
    text(ax, 20+width/2, y+.97, f'{channels} ch', 6.8, NATIVE)
overview_arrow((25, 56), (25, 53.7), color=FEATURE)
overview_arrow((33, 50), (38, 50), color=FEATURE)
ax.plot([33, 33], [47, 53], color=FEATURE, lw=.8)
ax.plot([30, 33], [52.7, 52.7], color=FEATURE, lw=.8)
ax.plot([28.6, 33], [50.2, 50.2], color=FEATURE, lw=.8)
ax.plot([27.2, 33], [47.7, 47.7], color=FEATURE, lw=.8)
overview_box(38, 44.3, 16, 10, 'CAPG', 'Current-frame\npoint prompts', kind='proposed')
overview_box(58, 43, 22, 11, 'Guarded recovery', 'Memory decode first\nImage-only fallback')
overview_box(84, 43, 12, 11, 'Select', 'Native or\naccepted')
overview_arrow((54, 49), (58, 49), color=BLUE)
overview_arrow((74, 56), (74, 54))
overview_arrow((91, 56), (91, 54))
overview_arrow((80, 48.5), (84, 48.5))

thumbnail(84, 27, 3, 'Exported mask')
overview_arrow((90, 43), (90, 36))
overview_box(57, 26, 22, 11, 'Memory encoder', 'Deep FPN + selected\nmask logits and presence')
overview_arrow((84, 45), (82, 45), (82, 31.5), (79, 31.5))
overview_arrow((33, 47.7), (33, 37), color=FEATURE)
overview_arrow((27.2, 47.2), (27.2, 39), (66, 39), (66, 37), color=FEATURE)
text(ax, 55, 40.3, 'Deep FPN only', 7.1, NATIVE)
overview_box(28, 26, 23, 11, 'CAFE', 'Align 3 FPN levels\nAdd CMSA update to x2', kind='proposed')
overview_arrow((57, 31.5), (51, 31.5))
overview_arrow((82, 31.5), (82, 23), (48, 23), (48, 26))
text(ax, 68, 24.4, 'Selected mask logits + presence', 7, NATIVE)
overview_arrow((39.5, 26), (39.5, 21.5), (19, 21.5), (19, 14), color=BLUE)
text(ax, 44.5, 21.5, '64-ch memory + positions', 7.1, BLUE, ha='left')

overview_box(6, 2.8, 90, 16.7, '', kind='memory')
text(ax, 29, 17.3, 'Lean-SAM2 temporal memory', 8.6, MEMORY, 'bold', ha='left')
overview_box(8, 5.5, 17, 8.5, 'Latest entry', 'Full spatial grid', kind='memory')
overview_box(29, 5.5, 19, 8.5, 'TAMP', 'Attention +\nanchor similarity', kind='memory')
overview_box(52, 5.5, 21, 8.5, 'TCIM', 'Working queue\n+ insurance bank', kind='memory')
overview_box(77, 5.5, 17, 8.5, 'Native state', 'Conditioning\n+ object pointers', kind='memory')
overview_arrow((25, 9.7), (29, 9.7), color=MEMORY)
overview_arrow((48, 9.7), (52, 9.7), color=MEMORY)
ax.plot([85.5, 85.5, 3.2], [5.5, 4.2, 4.2], color=MEMORY, lw=.9, ls='--', zorder=1)
for x in (16.5, 62.5):
    ax.plot([x, x], [5.5, 4.2], color=MEMORY, lw=.9, ls='--', zorder=1)
overview_arrow((3.2, 4.2), (3.2, 68.5), (53.5, 68.5), (53.5, 65), color=MEMORY, dashed=True)
text(ax, 38, 70, 'Read from earlier frames', 7.4, MEMORY)
overview_arrow((96, 49), (96.9, 49), (96.9, 15.4), (85.5, 15.4), (85.5, 14), color=MEMORY)
text(ax, 95.5, 21.2, 'Selected pointer', 7.1, MEMORY, ha='right')
overview_arrow((96, 90), (98.25, 90), (98.25, 9.7), (94, 9.7), color=MEMORY)
text(ax, 96.55, 75.9, 'Mask replay', 7.2, MEMORY, ha='right')
finalize_figure(fig, 'architecture_overview')

# C1: one local left-to-right operation chain.
fig,ax=canvas();title(ax,'C1  Feature-guided automatic prompt construction',38)
box(ax,2,13,20,14,'Automatic inputs','Box + provisional mask\nEarly FPN map',sub_size=9)
box(ax,27,13,22,14,'Build prototypes','Mask-weighted foreground\nSeparated background',True)
box(ax,54,13,21,14,'Rank cells in box','+ point: highest contrast\n− point: lowest contrast',True)
box(ax,80,13,18,14,'Refine mask','Box + points\n→ initial mask',title_size=10.5)
for a,b in [(22,27),(49,54),(75,80)]:arrow(ax,[(a,20),(b,20)])
text(ax,50,7,'Contrast = cosine to foreground prototype − cosine to background prototype',10.5,BLUE)
text(ax,50,2.5,'If no valid point pair exists, retain the box-only mask. The final mask initializes the target state.',10)
finalize_figure(fig,'module_feature_prompts')

# C2: three scales are visible, with a shared operation at each scale.
fig,ax=canvas();title(ax,'C2  Multiscale anchor-score aggregation',38)
box(ax,2,12,18,15,'Memory inputs','Feature grid F\nTarget anchors A',title_size=10.5)
for y,label in [(25,'1×: original grid'),(15,'2×: average pool'),(5,'4×: average pool')]:
    box(ax,27,y,22,7,label,own=True,title_size=10.5)
    arrow(ax,[(20,19.5),(23,19.5),(23,y+3.5),(27,y+3.5)])
    arrow(ax,[(49,y+3.5),(55,y+3.5)])
box(ax,55,5,23,27,'Score each scale','Maximum anchor cosine\nResize each score map\nto the original grid',True,title_size=11,sub_size=9)
box(ax,84,12,14,15,'Fuse scores','0.50 / 0.25 / 0.25\n→ score rMS',True,title_size=10,sub_size=9)
arrow(ax,[(78,19.5),(84,19.5)])
text(ax,50,1,'Similarity scores from one memory grid are fused; the retained-token budget stays fixed.',10)
finalize_figure(fig,'module_multiscale_anchors')

# C3: distinguish fixed prompt prototypes from the current-frame feature map.
fig,ax=canvas(42,3.6);title(ax,'C3  Early-feature contrast for memory-token ranking',42)
box(ax,2,26,25,10,'Initial automatic mask','+ initial early FPN')
box(ax,33,26,23,10,'Fixed prototypes','Foreground p+\nBackground p−',True,sub_size=9)
arrow(ax,[(27,31),(33,31)])
box(ax,2,9,25,11,'Current features','Early FPN map fₜ')
box(ax,33,9,23,11,'Cosine contrast','½ [cos(fₜ,p+) − cos(fₜ,p−)]',True,sub_size=9)
arrow(ax,[(27,14.5),(33,14.5)])
arrow(ax,[(44.5,26),(44.5,20)],BLUE)
box(ax,62,9,15,11,'Area resize','To memory grid',True,title_size=10.5,sub_size=9)
arrow(ax,[(56,14.5),(62,14.5)],BLUE)
box(ax,82,9,16,11,'50/50 blend','cFPN + rMS',True,title_size=10.5)
arrow(ax,[(77,14.5),(82,14.5)],BLUE)
box(ax,80,26,18,10,'Anchor score rMS','From module C2',True,title_size=10.5)
arrow(ax,[(89,26),(89,20)],BLUE)
arrow(ax,[(90,9),(90,6)],BLUE)
text(ax,90,3.3,'Cache for TAMP',9.5,BLUE,'bold')
text(ax,2,3.3,'The memory selection policy is unchanged in this diagnostic.',10,ha='left')
finalize_figure(fig,'module_early_contrast')

# C4: separate capacity accounting from chronological retention.
fig,ax=canvas(40,3.4);title(ax,'C4  Budgeted temporal token window',40)
box(ax,2,17,19,14,'Memory entry','Paired features\nand positions',title_size=10.5)
box(ax,27,17,26,14,'Capacity accounting','B = 16,384; R = 3,072\nProtect conditioning + newest',True,sub_size=9.5)
arrow(ax,[(21,24),(27,24)])
ax.add_patch(FancyBboxPatch((56,15),42,17,boxstyle='round,pad=.15,rounding_size=.6',
    facecolor='white',edgecolor=BLUE,lw=1.4))
text(ax,77,29,'Retained chronological history',10.5,BLUE,'bold')
for i,label in enumerate(['C','t−4','t−3','t−2','t−1','t']):
    x=58+i*6.5
    ax.add_patch(Rectangle((x,20),5.2,6,edgecolor=BLUE,
        facecolor=GREEN if i<5 else '#EAF2FB',lw=1,hatch='//' if i==0 else None))
    text(ax,x+2.6,23,label,9)
arrow(ax,[(53,24),(56,24)],BLUE)
text(ax,77,17.2,'C = protected conditioning; t = newest entry',9)
text(ax,50,9,'Evict older whole entries until spatial memory + insurance reserve fits B.',10.5,BLUE)
text(ax,50,3.3,'Feature/position pairs remain aligned. Object pointers are outside this spatial-token budget.',10)
finalize_figure(fig,'module_token_window')
