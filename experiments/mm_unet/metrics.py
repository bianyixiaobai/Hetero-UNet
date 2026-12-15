import numpy as np, scipy.ndimage as nd, SurfaceDice as sd
from scipy.spatial import cKDTree
from functools import lru_cache
organs='Liver RK Spleen Pancreas Aorta IVC RAG LAG Gallbladder Esophagus Stomach Duodenum LK'.split()
tol=[5,3,3,5,2,2,2,2,2,3,5,7,3]

@lru_cache(None)
def lut(s):
 return np.array([np.linalg.norm(np.asarray(v)*np.prod(s)/np.array(s),axis=1).sum() for v in sd.neighbour_code_to_normals])
def surf(mask,s):
 a=np.pad(mask.astype(np.uint8),[(0,1)]*3)
 codes=nd.correlate(a,np.array([128,64,32,16,8,4,2,1]).reshape(2,2,2),mode='constant')
 b=(codes>0)&(codes<255)
 return np.argwhere(b)*s,lut(s)[codes[b]]
def distances(x,y,s):
 a,u=surf(x,s);b,v=surf(y,s)
 def direction(a,b,u):
  d=cKDTree(b).query(a)[0];i=d.argsort();return d[i],u[i]
 d,u=direction(a,b,u);e,v=direction(b,a,v)
 return dict(distances_gt_to_pred=d,distances_pred_to_gt=e,surfel_areas_gt=u,surfel_areas_pred=v)
def measure(z,t):
 m,n=sd.compute_average_surface_distance(z)
 out=dict(ASD_gt=m,ASD_pred=n,ASSD=(m+n)/2,HD95=sd.compute_robust_hausdorff(z,95),NSD=sd.compute_surface_dice_at_tolerance(z,t))
 for i in [1,2,3]:
  r,p=sd.compute_surface_overlap_at_tolerance(z,i+1e-9)
  out['BF'+str(i)]=2*r*p/(r+p) if r+p else 0.
  if i==2:out.update(boundary_recall2=r,boundary_precision2=p)
 return out
def validate():
 rng=np.random.default_rng(437)
 for i in range(12):
  x=rng.random((17,18,20))<.03;y=rng.random(x.shape)<.01
  if i==0:y=x
  if i==1:
   x[:]=False;x[1:4,2:5,7:9]=True;y=np.roll(x,8,axis=0)
  s=(.75,.75,2.5) if i%2 else (1.,1.,1.)
  ref=measure(sd.compute_surface_distances(x,y,s),2)
  got=measure(distances(x,y,s),2)
  for k in ref:assert np.isclose(ref[k],got[k],atol=1e-9),(k,ref,got)
 print('PASS 12 reference comparisons',flush=True)
