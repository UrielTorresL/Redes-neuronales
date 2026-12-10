"""Demostraciones reproducibles y generación de evidencias."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from hopfield import Hopfield, patron, distorsionar
from kohonen import SOM, datos

OUT = Path(__file__).resolve().parent / 'resultados'
OUT.mkdir(exist_ok=True)

def hopfield_demo(letra='A', ruido=4, seed=42, mostrar=False, entrada=None):
    red = Hopfield([patron('A'),patron('B')]); p = patron(letra)
    s = distorsionar(p,ruido,np.random.default_rng(seed)) if entrada is None else entrada
    hist, fijo = red.recuperar(s)
    fig, axes = plt.subplots(1,len(hist)+1,figsize=(2.2*(len(hist)+1),2.8),squeeze=False)
    for ax, estado, titulo in zip(axes[0],[p]+hist,['Objetivo','Entrada']+[f'Barrido {i}' for i in range(1,len(hist))]):
        ax.imshow(estado.reshape(5,5),cmap='gray_r',vmin=-1,vmax=1); ax.set_title(titulo); ax.axis('off')
    fig.tight_layout(); fig.savefig(OUT/f'hopfield_{letra}.png',dpi=160)
    for i,v in enumerate(hist):
        print(f'Barrido {i} | Energía {red.energia(v):.2f}')
        for fila in v.reshape(5,5): print(' '.join('#' if c==1 else '.' for c in fila))
    if mostrar: plt.show()
    plt.close(fig)
    return dict(letra=letra,ruido=int(np.sum(s!=p)),barridos=len(hist)-1,fijo=fijo,exacto=bool(np.array_equal(hist[-1],p)),energia=[round(red.energia(v),4) for v in hist])

def prueba_ruido():
    red=Hopfield([patron('A'),patron('B')]); rng=np.random.default_rng(2026); filas=[]
    for letra in 'AB':
        p=patron(letra)
        for n in [0,2,4,6,8]:
            resultados=[red.recuperar(distorsionar(p,n,rng)) for _ in range(100)]
            filas.append(dict(letra=letra,ruido=n,exactos=sum(np.array_equal(h[-1],p) for h,f in resultados),estables=sum(f for h,f in resultados),ensayos=100))
    with (OUT/'ruido.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=filas[0]); w.writeheader(); w.writerows(filas)
    return filas

def som_demo(mostrar=False):
    x,y=datos(); som=SOM(); inicial=som.w.copy(); e0=som.error(x); errores=som.entrenar(x); b=som.asignar(x)
    fig,axes=plt.subplots(1,2,figsize=(8,3.6),sharex=True,sharey=True)
    for ax,w,titulo in zip(axes,[inicial,som.w],['Mapa inicial','Mapa entrenado']):
        ax.scatter(x[:,0],x[:,1],c=y,cmap='viridis',s=10,alpha=.55)
        for r,c in som.pos:
            i=r*3+c
            for j in ([i+1] if c<2 else [])+([i+3] if r<2 else []): ax.plot(w[[i,j],0],w[[i,j],1],color='black',lw=1)
        ax.scatter(w[:,0],w[:,1],marker='X',c='red',edgecolors='black',s=60)
        ax.set(title=titulo,xlim=(0,1),ylim=(0,1),xlabel='Variable 1',ylabel='Variable 2')
    fig.tight_layout(); fig.savefig(OUT/'som_mapa.png',dpi=160)
    if mostrar: plt.show()
    plt.close(fig)
    ocupacion=np.bincount(b,minlength=9).reshape(3,3)
    fig,ax=plt.subplots(figsize=(4,3)); im=ax.imshow(ocupacion,cmap='Blues')
    for (r,c),n in np.ndenumerate(ocupacion): ax.text(c,r,str(n),ha='center',va='center',color='black' if n<ocupacion.max()*.65 else 'white')
    ax.set(title='Ocupación de neuronas',xlabel='Columna',ylabel='Fila'); fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(OUT/'som_ocupacion.png',dpi=160)
    if mostrar: plt.show()
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,2.6)); ax.plot(range(1,81),errores); ax.set(xlabel='Época',ylabel='Error medio',title='Error de cuantización'); fig.tight_layout(); fig.savefig(OUT/'som_error.png',dpi=160)
    if mostrar: plt.show()
    plt.close(fig)
    np.savetxt(OUT/'som_pesos.csv',som.w,delimiter=',',header='x,y',comments='')
    return dict(inicial=e0,final=errores[-1],ocupacion=ocupacion.tolist(),total=len(x),activas=int(np.count_nonzero(ocupacion)),pureza=float(sum(np.bincount(y[b==i],minlength=3).max() for i in range(9))/len(x)))

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--modo',choices=['todo','hopfield','som'],default='todo'); p.add_argument('--letra',choices=['A','B'],default='A'); p.add_argument('--ruido',type=int,choices=range(26),default=4); p.add_argument('--patron',help='25 caracteres 0/1 para entrada manual'); p.add_argument('--mostrar',action='store_true'); a=p.parse_args()
    entrada=None
    if a.patron is not None:
        if len(a.patron)!=25 or set(a.patron)-set('01'): p.error('El patrón debe contener 25 caracteres 0/1')
        entrada=np.array([int(c)*2-1 for c in a.patron])
    res={}
    if a.modo=='todo': res['hopfield']=[hopfield_demo(l,4,42,a.mostrar) for l in 'AB']; res['ruido']=prueba_ruido()
    elif a.modo=='hopfield': res['hopfield']=[hopfield_demo(a.letra,a.ruido,42,a.mostrar,entrada)]
    if a.modo in ('todo','som'): res['som']=som_demo(a.mostrar)
    print(json.dumps(res,indent=2,ensure_ascii=False)); (OUT/('resumen.json' if a.modo=='todo' else f'demo_{a.modo}.json')).write_text(json.dumps(res,indent=2),encoding='utf-8')

if __name__=='__main__': main()
