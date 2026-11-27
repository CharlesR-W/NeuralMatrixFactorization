# Independent checks: objective from pairwise definition with a dense T x T A; numerical gradient by
# complex-step-free central differences on all entries of a small Y; identity; kappa<0 bound.
import numpy as np, itertools
from hebb.beyond import model as m
rng=np.random.default_rng(42)
def f_def(Y,A,kappa):
    T,N=Y.shape; ip=lambda y,z: y@z/T
    s=0
    for a in range(N):
        s+= -2*ip(Y[:,a],A@Y[:,a]) + ip(Y[:,a],Y[:,a])**2
    for a in range(N):
        for c in range(N):
            if a!=c: s+=kappa*ip(Y[:,a],Y[:,c])**2
    return s
for kappa in (0,0.1,0.3,1,-0.2):
    T,N,al=15,3,0.37
    th,G=m.ring(T); A=(G@G.T-al)/T
    Y=rng.random((T,N))
    assert abs(f_def(Y,A,kappa)-m.objective(G,al,kappa,Y))<1e-13
    g=np.zeros_like(Y); h=1e-5
    for t,a in itertools.product(range(T),range(N)):
        E=np.zeros_like(Y);E[t,a]=h
        g[t,a]=(f_def(Y+E,A,kappa)-f_def(Y-E,A,kappa))/(2*h)
    print(kappa,'fd grad max rel err',np.abs(g-m.grad(G,al,kappa,Y)).max()/np.abs(g).max())
# isolated field: discrete best vs continuum, objective -lambda^2 vs continuum
for al in (0.3,0.5,0.8):
    iso=m.isolated_field(al)
    for T in (120,240,960):
        y,d=m.best_discrete_field(T,al)
        print(al,T,'psi',np.degrees(iso['psi']).round(3),'disc hw',d['n']*180/T,'lam',d['lam'],'iso power',iso['power'])
