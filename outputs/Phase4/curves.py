from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import json
font=font_manager.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
fig,ax=plt.subplots(figsize=(9,3.6),dpi=150)
for m,color in [('PPO','#087c77'),('SAC','#cc571c')]:
 data=[json.loads(l) for l in Path(m+'.jsonl').read_text().splitlines()]
 ax.plot([q['n'] for q in data],[q['err'] for q in data],label=m,color=color,marker='o',markersize=2.7,lw=2)
ax.set_xticks([0,6144,12288,18432,24576]);ax.set_xlim(0,24576)
ax.set_title('학습 기록에서 측정한 3회 보정 후 평균 목표 오차 (mm)',fontproperties=font,fontsize=14,loc='left',pad=16)
ax.set_xlabel('누적 보정 횟수',fontproperties=font);ax.legend(frameon=False)
ax.grid(axis='y',alpha=.24);ax.spines[['top','right','left']].set_visible(False)
fig.tight_layout();fig.savefig('learning.png')
