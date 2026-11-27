import numpy as np
from scipy.optimize import brentq
from itertools import product
# Different implementation: exploit rank-3 ring kernel; fixed-step PG, test independent stationarity.
def alpha(p): return np.cos(p)*(p-np.sin(p)*np.cos(p))/(2*(np.sin(p)-p*np.cos(p)))
def make(T):
 t=np.arange(T)*2*np.pi/T
 return t,np.stack([np.cos(t),np.sin(t)],axis=1)
def force(Y,X,a,k):
 M=Y.T@Y/len(Y); Mk=k*M+(1-k)*np.diag(np.diag(M)); return X@(X.T@Y/len(Y))-a*Y.mean(axis=0)-Y@Mk
def obj(Y,X,a,k):
 M=Y.T@Y/len(Y); w=X.T@Y/len(Y); return -2*(np.sum(w*w)-a*sum(Y.mean(axis=0)**2))+k*np.sum(M*M)+(1-k)*sum(M.diagonal()**2)
def run(T,N,a,k,seed,init):
 t,X=make(T);rng=np.random.default_rng(seed); phi=rng.uniform(-np.pi,np.pi,N)
 if init=='white': Y=rng.uniform(.05,.5,(T,N))
 elif init=='identical': Y=np.tile(.4*np.maximum(np.cos(t-.2)-.3,0)[:,None],(1,N))
 else: Y=.4*np.maximum(np.cos(t[:,None]-phi)-.3,0)
 for i in range(30000):
  F=force(Y,X,a,k); Yn=np.maximum(Y+.8*F,0); d=np.max(abs(Yn-Y));Y=Yn
  if d<1e-8:break
 z=np.angle(np.exp(1j*t)@Y)%(2*np.pi); gaps=np.diff(np.r_[np.sort(z),np.min(z)+2*np.pi]); pow=(Y**2).sum(1); return i+1,round(d/.8,9),np.round(np.rad2deg(gaps),1),np.round([np.mean(pow<=1e-10), np.std(pow)/np.mean(pow),obj(Y,X,a,k)],6)
print('analytic isolated width:',[(a,np.rad2deg(brentq(lambda p: alpha(p)-a,1e-4,np.pi/2))) for a in (.5,.8,.9)])
T=180; t,X=make(T); a=.8;p=brentq(lambda q:alpha(q)-a,.001,np.pi/2); S=np.abs(np.angle(np.exp(1j*(t-np.pi/T)))) < p; A=(X@X.T-a)/T; w,v=np.linalg.eigh(A[np.ix_(S,S)]); y=np.zeros(T); v=v[:,-1]*np.sign(sum(v[:,-1])); y[S]=v*np.sqrt(T*w[-1]); print('discrete symmetric field on grid',S.sum(), 'power',np.mean(y*y),'gap of top eigenvalue',w[-1]-w[-2], 'off support max',max((A@y)[~S]), 'min active',min(y[S]));
for k in [.3,1.]:
 Y=np.stack([np.roll(y,j) for j in [0,40,95]],axis=1);print('gap counterexample:',k,np.max(abs(np.maximum(0,Y+force(Y,X,a,k))-Y)),np.mean(np.all(Y==0,axis=1)),obj(Y,X,a,k),np.max(np.triu(Y.T@Y,1)))
for a,N,k,init in [(.5,6,0,'white'),(.5,6,1.,'identical'),(.5,6,1,'white'),(.8,6,.3,'white'),(.8,6,1,'field'),(.8,12,1,'field'),(.8,6,-.1,'field')]:
 res=run(120,N,a,k,2,init);print('run',a,N,k,init,res,flush=True)
