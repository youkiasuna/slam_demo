import numpy as np, json, sys
from scipy import ndimage as ndi
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fm.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams['font.family']='Noto Sans CJK JP'
m=sys.argv[1]; out=sys.argv[2]
z=np.load(f'outputs/maps/{m}/map.npz'); L=z['logodds']; res=float(z['resolution']); ox,oy=z['origin_xy']
occ=L>=0.6; free=L<=-0.6; known=occ|free
ys,xs=np.where(known); x0,x1,y0,y1=xs.min(),xs.max(),ys.min(),ys.max()
sub=lambda a:a[y0:y1+1,x0:x1+1]
o,f,k=sub(occ),sub(free),sub(known)
cell=res*res
W=(x1-x0+1)*res; H=(y1-y0+1)*res
stats=dict(map=m,width_m=round(W,2),height_m=round(H,2),bbox_m2=round(W*H,1),
  free_m2=round(f.sum()*cell,1),occ_m2=round(o.sum()*cell,1),unknown_m2=round((~k).sum()*cell,1))
for key in ['free','occ','unknown']: stats[key+'_pct']=round(100*stats[key+'_m2']/stats['bbox_m2'],1)
MAN=[(-0.8,1.75,0.3,2.85),(2.5,3.75,0.4,3.0),(4.5,6.1,1.0,3.4),(4.4,5.8,-1.7,-0.4)]
boxes=[]
for (X0,X1,Y0,Y1) in MAN:
    c0=int((X0-ox)/res)-x0; c1=int((X1-ox)/res)-x0; r0=int((Y0-oy)/res)-y0; r1=int((Y1-oy)/res)-y0
    a=o[r0:r1,c0:c1].sum()*cell
    boxes.append(dict(r0=r0,r1=r1,c0=c0,c1=c1,w=round(X1-X0,2),h=round(Y1-Y0,2),occ_m2=round(a,2)))
img=np.full(o.shape+(3,),0.78); img[f]=1; img[o]=0
fig,ax=plt.subplots(figsize=(10,8),dpi=150)
ext=[ox+x0*res,ox+(x1+1)*res,oy+y0*res,oy+(y1+1)*res]
ax.imshow(img,origin='lower',extent=ext,interpolation='nearest')
for j,b in enumerate(boxes,1):
    X=ox+(x0+b['c0'])*res; Y=oy+(y0+b['r0'])*res
    ax.add_patch(plt.Rectangle((X,Y),b['c1']*res-b['c0']*res,b['r1']*res-b['r0']*res,fill=False,ec='#D9661F',lw=2))
    ax.text(X+0.05,Y+(b['r1']-b['r0'])*res+0.05,f'O{j}',color='#D9661F',fontsize=12,fontweight='bold')
    b['id']=f'O{j}'
ax.plot(0,0,marker='*',ms=16,color='red'); ax.text(0.15,-0.25,'出發點',color='red',fontsize=11)
ax.set_xlabel('x（m）'); ax.set_ylabel('y（m）'); ax.grid(alpha=.3)
ax.set_title(f'實驗室地圖（系統估計）：已知範圍 {W:.1f} × {H:.1f} m；黑＝障礙、白＝空地、灰＝沒看過')
fig.tight_layout(); fig.savefig(out); 
stats['boxes']=[{k:v for k,v in b.items() if k in('id','w','h','occ_m2')} for b in boxes]
print(json.dumps(stats,ensure_ascii=False))
