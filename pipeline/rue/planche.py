"""Planche de rendus rapides depuis des points donnés.

    PYTHONPATH=pipeline python pipeline/rue/planche.py sortie.jpg build/rue/f1.glb,build/rue/sol.glb "(960,540)" 8 "x,y,z,az,el,fov" ...

Repère local, z = hauteur : la vue web (x, y, z) s'écrit ici (x, -z, y).
"""
import sys
import numpy as np,cv2,rue_vue,inspect
out,glbs,size,sp=sys.argv[1:5]
if __name__=='__main__':
    s=tuple(map(int,size.strip('()').split(',')))
    I=[]
    for v in sys.argv[5:]:
        x,y,z,az,el,fov=map(float,v.split(','))
        r=rue_vue.render(glbs.split(','),(x,y,z),az,el,fov,s,samples=int(sp),threads=2)
        r=np.asarray(r)
        if r.dtype!=np.uint8: r=(np.clip(r,0,1)*255).astype('u1')
        r=r[...,:3].copy();cv2.putText(r,v,(8,20),0,.5,(255,0,0),1);I.append(r)
    n=1 if len(I)==1 else 2
    while len(I)%n: I.append(I[0]*0)
    cv2.imwrite(out,np.vstack([np.hstack(I[k:k+n]) for k in range(0,len(I),n)]))
