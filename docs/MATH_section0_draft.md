## 0. Matrix factorization, before any neurons

This section uses no circuit. It fixes the template that Part I of the page shows and the facts that the
hero's comparison and the closing paragraph rely on; it ties into 1 (notation), 2.1 (the saddle), 2.2
(inference), 4.1 (principal subspace) and 4.7.1 (predictive features).

**Notation added to section 1.** $A\in\mathbb R^{d\times k}$: the **patterns** (columns $a_j$); $Y\in\mathbb R^{k\times T}$: the
**codes** (from section 2 on, the circuit's responses play this role); $\bar x=\langle x\rangle$; $e_j$: the $j$-th unit
vector of $\mathbb R^k$; $A^+$: Moore-Penrose pseudo-inverse; $\nu_1\ge\nu_2\ge\dots$: singular values of $X$ (so
$\sigma_i=\nu_i^2/T$). $D$ is no longer used for the patterns ($D$ in 7.2 is the KKT gap). On merge, rename the
encoder written $A$ in the proof of 4.2.1 ($Y=AX$), e.g. to $E$. Moments are uncentred, as in section 1, unless a
statement says "centred". A gap condition such as $\nu_k>\nu_{k+1}$ or $\varrho_k>\varrho_{k+1}$ reads the value past the end of the list as 0.

**Numerical checks.** Items marked "(checked: …)" were also checked numerically, once, by the script
`/var/tmp/nmf-reorg/check_section0.py` (from the repository root, `OPENBLAS_NUM_THREADS=1 uv run python
/var/tmp/nmf-reorg/check_section0.py`, 2026-11-27; it uses `nmf/`; it prints numbers and has no assertions).
These are not [verified] tags: the tags below are [proved], [cited] or [measured] only.

### 0.1 The template

**[cited: Udell, Horn, Zadeh & Boyd 2016, "Generalized low rank models", Found. Trends Mach. Learn.
9(1):1-118: §2.1 Eqs. 2.1-2.2 (PCA as low-rank approximation), §2.6 (offsets), §3.2 (NMF, sparse PCA,
quadratic clustering = k-means, dictionary learning = sparse coding), §7.1 Algorithm 1 (alternating
minimization); journal numbering, the arXiv 1410.0342 draft differs. Their data matrix is $T\times d$ with rows as
examples, so their $(A,X,Y)$ is our $(X^\top,Y^\top,A^\top)$]**
$$
X\approx AY,\qquad x_t\approx Ay_t=\sum_{j=1}^k y_{jt}\,a_j,\qquad AY=\sum_{j=1}^k a_j\,Y_{j\cdot}\quad(k\text{ layers, each of rank}\le1),
$$
fitted as $\min_{A,Y}\langle\ell(x,Ay)\rangle+\langle\psi(y)\rangle+r(A)$; here $\ell=\tfrac12\|x-Ay\|^2$, $\psi$ a cost or constraint on the
codes (as in section 1) and $r$ one on the patterns.
- **Uncentred**: fit $X$ itself (second moments about zero; what the circuit fits, section 1). **Centred**: fit
  $X-\bar x\mathbf 1^\top$. With a free offset, $X\approx b\mathbf 1^\top+AY$, the optimal offset at fixed $A,Y$ is $b=\bar x-A\bar y$
  [proved], leaving the residual $(X-\bar x\mathbf 1^\top)-A(Y-\bar y\mathbf 1^\top)$. For unrestricted, unpenalised codes this is
  guaranteed to be the centred problem; for constrained or penalised codes it need not be (the constraint stays
  on $Y$, not on $Y-\bar y\mathbf 1^\top$), so a constrained method's centring convention must be stated separately. The two second moments differ by
  $\bar x\bar x^\top$; their leading subspaces may or may not differ (on the ring the uncentred top mode is the
  constant one, section 1).
- **Similarity form [proved].** $K=X^\top X$. If $X=AY$ then $K=Y^\top(A^\top A)Y$, which is $Y^\top Y$ when $A$ has
  orthonormal columns. The similarity problem $\min_Y\|K-Y^\top Y\|_F^2$ (with the constraints of $\psi$) fits codes and
  has no patterns. *Signed case* (from Eckart & Young 1936, Psychometrika 1(3):211-218, applied to the PSD $K$):
  for $k\le\operatorname{rank}X$ and $\nu_k>\nu_{k+1}$, the best rank-$k$ approximation of $K$ is the unique eigen-truncation
  $V_k\operatorname{diag}(\nu_{1..k}^2)V_k^\top$, and $Y^\top Y$ equals it iff $Y=Q\operatorname{diag}(\nu_{1..k})V_k^\top=Q\,U_k^\top X$, $Q\in O(k)$ ($U_k,V_k$ the top
  singular vectors of $X$): the uncentred PCA codes up to rotation; $A=U_kQ^\top$ then minimises $\|X-AY\|_F$.
  (Checked: ring, $k=7$, $\nu_7/\nu_8=2.36$: $\|QY_{\rm PCA}-Y_{\rm sim}\|/\|Y_{\rm sim}\|=1.6\times10^{-15}$, $\|Q^\top Q-I\|=6\times10^{-15}$.) **With $Y\ge0$
  the two problems differ**: the similarity form is symmetric NMF of $K$ (0.4), not NMF of $X$; no equivalence is
  claimed.
- **Sparse coding** [cited: Olshausen & Field 1996, Nature 381:607-609, Eq. 4, where $|y|$ is one of several
  sparseness costs; Udell et al. §3.2 "dictionary learning"]: $\psi(y)=\lambda\|y\|_1$. With a fixed dictionary, or with
  bounded dictionary columns when it is learned (otherwise $(cA,Y/c)$ drives the cost to 0), the cost
  encourages few active coefficients per sample. The circuit's l1 setting adds the same cost $\lambda\langle\|y\|_1\rangle$ to a
  *similarity* fit (4.4), not to $\|X-AY\|^2$: the same kind of cost, a different problem.
- **The wider family** (for the intro's one sentence) [cited]: recommender systems (Koren, Bell & Volinsky
  2009, IEEE Computer 42(8):30-37); latent semantic analysis of text (Deerwester et al. 1990, JASIS
  41(6):391-407) and NMF of text (Lee & Seung 1999, Nature 401:788-791); spectral clustering, related to
  symmetric NMF (Ding, He & Simon 2005, SDM:606-610; Kuang, Ding & Park 2012 §§2.2-2.3, who treat the two as
  different restrictions of one residual); randomized numerical linear algebra (Halko, Martinsson & Tropp
  2011, "Finding structure with randomness", SIAM Rev. 53(2):217-288). "Topic models" in the page copy means
  these text factorizations; no identity with probabilistic topic models is claimed.

### 0.2 Alternating minimization

Let $\Phi(A,Y)=\langle\tfrac12\|x-Ay\|^2\rangle+\langle\psi(y)\rangle+r(A)$, with $\psi,r\ge0$ proper and closed, possibly indicators
(constraints). **Alternating minimization** repeats: *inference* $Y\leftarrow\arg\min_Y\Phi(A,Y)$ (it separates over
samples), then *learning* $A\leftarrow\arg\min_A\Phi(A,Y)$.

**0.2.1 [proved]** If each block minimiser exists and the start has finite $\Phi$, each step is an exact
minimisation in one block, so $\Phi$ never increases and its values converge ($\Phi\ge0$). Nothing more is claimed
in general: neither a global minimum nor convergence of the iterates [cited: Udell et al. 2016, §7.1].

**0.2.2 Least-squares learning [proved].** $\langle\tfrac12\|x-Ay\|^2\rangle=\tfrac12\langle\|x\|^2\rangle-\operatorname{tr}(A^\top\langle xy^\top\rangle)+\tfrac12\operatorname{tr}(A\langle yy^\top\rangle A^\top)$:
for **any** constraint or cost on $A$, the learning step sees the data only through the two averages
$\langle xy^\top\rangle$ (samples times codes) and $\langle yy^\top\rangle$ (codes times codes). Unconstrained and unregularised ($r=0$),
the minimisers solve $A\langle yy^\top\rangle=\langle xy^\top\rangle$ (always solvable: the rows of $\langle xy^\top\rangle$ lie in the range of
$\langle yy^\top\rangle$):
$$
A=\langle xy^\top\rangle\langle yy^\top\rangle^{-1}\ \text{ if }\langle yy^\top\rangle\text{ is invertible};\quad\text{otherwise } A=\langle xy^\top\rangle\langle yy^\top\rangle^{+}+Z,\ Z\langle yy^\top\rangle=0,
$$
the pseudo-inverse solution ($Z=0$) having the least Frobenius norm.

**0.2.3 The three cases.**
- **PCA** ($\psi=0$, $r=0$) [cited: Roweis 1998, "EM algorithms for PCA and SPCA" (SPCA = sensible PCA), NIPS
  10:626-632, §2.2 (zero-noise limit) and §3 (the E-step is least squares for the codes, the M-step least
  squares for the patterns), §3.1 (the principal subspace is the only stable optimum)]. Inference
  $y=(A^\top A)^{-1}A^\top x$ (full column rank), learning 0.2.2. [proved] Where the steps have full rank,
  $A_{n+1}=CA_n\,(A_n^\top CA_n)^{-1}(A_n^\top A_n)$, so $\operatorname{col}A_{n+1}=\operatorname{col}(CA_n)$: the column space follows subspace iteration
  [cited: Golub & Van Loan, Matrix Computations, 4th ed. 2013, ch. 8]. It converges to the top-$k$ eigenspace of
  $C$ when $\sigma_k>\sigma_{k+1}$, $\sigma_k>0$ and $\operatorname{rank}(U_k^\top A_0)=k$ ($U_k$ the top-$k$ eigenvectors of $C$), not from every start:
  any other invariant subspace on which $C$ is nonsingular is a fixed point. The columns of $A$ span the subspace but need not be
  orthonormal axes. (Checked on the Gaussian set, $k=3$: $\operatorname{col}A_1=\operatorname{col}(CA_0)$ to $3\times10^{-15}$; from a random start the
  projector after 200 rounds is that of $U_3$ to $2\times10^{-15}$; a start on eigenvectors 1, 2, 5 does not move.)
- **NMF** ($\psi=\iota_{y\ge0}$, $r=\iota_{A\ge0}$) [cited: Lee & Seung 1999; alternating nonnegative least squares, Kim &
  Park 2008, SIAM J. Matrix Anal. Appl. 30(2):713-730; Udell et al. §3.2]. Both steps are **nonnegative least
  squares**: learning separates over the rows of $A$, $\min_{a\ge0}\tfrac12a\langle yy^\top\rangle a^\top-a\,\langle x_iy\rangle$. **It is not the
  unconstrained answer clipped at zero** [proved]: with $\langle yy^\top\rangle=\begin{psmallmatrix}1&0.9\\0.9&1\end{psmallmatrix}$, $\langle x_iy\rangle=(1,0.5)$, the
  unconstrained row is $(2.89,-2.11)$, clipped $(2.89,0)$ with objective $+1.30$; the NNLS row is $(1,0)$ with
  objective $-0.50$ (KKT: gradient $0.4\ge0$ on the zero coordinate). (The script prints twice these objectives.)
  Clipping is exact when $\langle yy^\top\rangle$ is diagonal (the problem then separates by coordinate).
- **k-means** [cited: Lloyd 1982, "Least squares quantization in PCM", IEEE Trans. Inf. Theory 28(2):129-137:
  centroid condition §IV Eq. 14, nearest-neighbour condition §V Eqs. 15-17, the iteration ("Method I") §VI;
  Udell et al. §3.2 "quadratic clustering", whose alternating updates (3.2)-(3.3) are Lloyd's]. $\psi$ =
  indicator that every column of $Y$ is some $e_j$ (one-hot), $r=0$; then $\Phi=\langle\tfrac12\|x-a_{j(t)}\|^2\rangle$. Inference:
  $y_t=e_j$ for a nearest centre $a_j$. Learning [proved]: $\langle yy^\top\rangle=\operatorname{diag}(n_j/T)$ and column $j$ of
  $\langle xy^\top\rangle$ is $\tfrac1T\sum_{t:\,j(t)=j}x_t$, so 0.2.2 gives **each centre = the mean of its points** when every group is
  non-empty. An empty group's column does not enter $\Phi$: **every** value is optimal.
  **The page's conventions** (`alternate`): ties go to the lower index (any deterministic rule is an exact
  inference step; Lloyd's scalar quantiser also sends a shared midpoint to the lower representative, §V); an
  empty group keeps its centre (one of the optimal values; Lloyd §VI only asks for "appropriate
  modifications"; the pseudo-inverse formula would set it to $0$ (checked), so do not call the page's step the
  pseudo-inverse); stop when no point changes group.
  **Termination [proved].** With these conventions the loop stops after finitely many rounds. Let $a_n$ be round
  $n$'s assignment, $C_n$ the centres after its learning step, and $V(a)=\min_C\Phi(C,a)$ (it depends on $a$ only;
  empty groups contribute 0), so $\Phi(C_n,a_n)=V(a_n)$. If $a_{n+1}\ne a_n$: either some point moved strictly
  closer, so $V(a_{n+1})\le\Phi(C_n,a_{n+1})<V(a_n)$; or every move was a tie, and then either $C_{n+1}\ne C_n$, so some
  non-empty group's centre moved to its mean and $V(a_{n+1})<\Phi(C_n,a_{n+1})=V(a_n)$, or $C_{n+1}=C_n$, so $a_{n+2}=a_{n+1}$
  (inference depends on the centres only) and the loop stops. $V$ takes finitely many values. The end point
  is a partial optimum (assignments optimal for the centres and vice versa), not necessarily a global minimum
  (and not necessarily a local minimum of the centre objective $\min_a\Phi(C,a)$: points $-2,0,1$ with centres $-1,1$
  are stable under the lower-index rule, yet moving the right centre slightly left lowers it) [cited for the
  general statement: Selim & Ismail 1984, IEEE TPAMI 6(1):81-87, §V].

### 0.3 The inference step, and the circuit's inference problem

**0.3.1 [proved]** For every $A$, $x$, $y$,
$$
\tfrac12\|x-Ay\|^2=\tfrac12y^\top(A^\top A)\,y-y^\top A^\top x+\tfrac12\|x\|^2 ,
$$
so the inference step is $\arg\min_y\tfrac12y^\top(A^\top A)y-y^\top(A^\top x)+\psi(y)$ (checked for 100 random $y$: relative error
$4\times10^{-16}$). If $A$ has full column rank and $\psi$ is proper, closed and convex, the minimiser exists and is
unique; otherwise it is unique if attained and strictly convex, and may fail to exist for a general $\psi$. For
k-means ($\psi$ non-convex) the identity still holds and gives "nearest centre" as $\arg\min_j\tfrac12\|a_j\|^2-a_j^\top x$.

**0.3.2 Same form, not the same problem [proved].** The circuit's inference problem (2.2),
$\arg\min_y\tfrac12y^\top My-y^\top(Wx-\theta)+\psi(y)$, has this form with $W$ in the place of $A^\top$, $M$ in that of $A^\top A$
and $\theta=0$. A learned pair $(W,M)$ **need not** be $(A^\top,A^\top A)$ for one $A$: it is so for some $A$ iff $M=WW^\top$
(then $A=W^\top$). At the principal fixed point of the signed, unshifted circuit with $p=2$, $WW^\top=(\gamma/\beta)M^2$
(4.2.2), so $M=WW^\top$ iff $M=(\beta/\gamma)I$, i.e. iff every retained $\sigma_i=\beta^2/\gamma$. (The KKT gap of 7.2,
$\beta WW^\top-\gamma M^2$ at $p=2$, is a different quantity and does not measure $M-WW^\top$.) [measured, one-off reruns
by the check script, seed 0, stopping threshold $10^{-11}$ on the learning residual or the 20000-step cap: $\|M-WW^\top\|_F/\|M\|_F=0.76$,
$0.76$, $0.78$ at the batch ends of `ring.geometric.signed.decay`, `ring.geometric.nonneg.decay`,
`ring.shifted.nonneg.decay`]

**0.3.3 What the synapses hold, and the decoder fitted afterwards [proved].** With lateral decay ($p=2$), $W$
and $M$ track gain-scaled running averages of $\langle yx^\top\rangle$ and $\langle yy^\top\rangle$ during learning (2.3; for $\eta_W\beta,\eta_M\gamma<1$ each
update is a convex combination of the old weight and the new moment over the gain); at $p=1$ $M$ instead
integrates $C_{yy}-\gamma I$. At a fixed point of the $W$ and $M$ rules with
$p=2$ (2.1.1; batch, exact inference; any $\psi$, any $\alpha$) they equal them up to the gains:
$$
W=\langle yx^\top\rangle/\beta,\qquad M=\langle yy^\top\rangle/\gamma ,
$$
the two averages of 0.2.2. If $\langle yy^\top\rangle$ is invertible (equivalently $M\succ0$ at the fixed point: no unit is
silent on every sample and the rows of $Y$ are linearly independent), the least-squares decoder of $X$ from the
circuit's own codes, $\arg\min_A\langle\|x-Ay\|^2\rangle$, is
$$
\langle xy^\top\rangle\langle yy^\top\rangle^{-1}=\tfrac\beta\gamma\,W^\top M^{-1}\quad(=W^\top M^{-1}\text{ with unit gains}).
$$
It equals $W^\top$ iff $W^\top(M-(\beta/\gamma)I)=0$, which for $W$ of full row rank means $M=(\beta/\gamma)I$: **generally it
is not $W^\top$**. The circuit never forms it; with a threshold it is still the decoder without offset. (Checked at
the three ring ends of 0.3.2, learning residual $\le2.2\times10^{-9}$: relative difference between the decoder fitted
to $Y$ and $W^\top M^{-1}$ $\le4.6\times10^{-9}$, while $\|W^\top-W^\top M^{-1}\|/\|W^\top M^{-1}\|=0.86$-$0.87$; Gaussian set with $\beta=2$, $\gamma=0.5$,
signed, $k=4$, residual $<10^{-11}$: $2.4\times10^{-11}$ against $(\beta/\gamma)W^\top M^{-1}$.) Online at a constant rate the
fixed-point equalities hold only approximately (3.3).

### 0.4 Names of the similarity problems

- **[cited: Kuang, Ding & Park 2012, "Symmetric nonnegative matrix factorization for graph clustering", Proc.
  SIAM SDM:106-117, §2.1 Eq. 2.4, which allows a similarity matrix with signed entries; see also the earlier
  kernel/clustering formulation of Ding, He & Simon 2005, Eq. 2, §2]** $\min_{H\ge0}\|K-HH^\top\|_F^2$, $H\in\mathbb R^{T\times k}$, is
  **symmetric NMF** of $K$; with $H=Y^\top$, $\min_{Y\ge0}\|K-Y^\top Y\|_F^2$. By 2.1.2, at $p=2$, $\psi=\iota_{y\ge0}$, $\alpha=\lambda=0$ the
  circuit's reduced objective is $\tfrac1{4\gamma T^2}\|\tfrac\gamma\beta K-Y^\top Y\|_F^2$ + const: the symmetric NMF objective of
  $(\gamma/\beta)K$ (of $K$ with unit gains). This names the objective; it does not say that a run attains its
  global minimum (section 8). It is **not NMF of the data** (0.1). Unlike ordinary NMF, an exact $HH^\top$ has no
  free column-rescaling: its symmetries are the orthogonal $Q$ with $HQ\ge0$ (4.3).
- **Variants, named as variants** (no separate citation): $+\lambda\langle\mathbf 1^\top y\rangle$ (nonneg_l1, 4.5): symmetric NMF
  with an activity cost; $K\to(\gamma/\beta)K_\alpha$ (4.3): symmetric NMF of the shifted similarity. $K_\alpha$ has a negative
  entry iff $\alpha>\min_{t,s}K_{ts}$ (ring: $\min K\approx0.0023$, so the shipped $\alpha=0.2$ qualifies), while $Y^\top Y\ge0$
  entrywise, so the fit cannot then be exact: a nonnegative fit (Gram error 0.37 at $\alpha=0.2$ in the shipped runs
  [measured, 4.3]). $cGG^\top$ (4.7): symmetric NMF of the predictive similarity. Signed l1 (4.4) is not NMF: a
  similarity fit with an activity cost.
- **Linear** ($\psi=0$): the minimisers of $\|K-Y^\top Y\|_F^2$ are the uncentred PCA codes up to rotation (0.1), the
  principal subspace of 4.1.

### 0.5 Least squares by settling

**0.5.1 [proved]** Fix $W=A^\top$, $M=A^\top A+\delta I$ with $M\succ0$ ($\delta>0$, or $\delta=0$ and $A$ of full
column rank), $\theta=0$, $\psi=0$. Then
$$
\dot y=A^\top x-My\quad\Longrightarrow\quad y(t)=y_*+e^{-Mt}\big(y(0)-y_*\big),\qquad y_*=(A^\top A+\delta I)^{-1}A^\top x ,
$$
since $e=y-y_*$ obeys $\dot e=-Me$. So $\|y(t)-y_*\|\le e^{-\mu t}\|y(0)-y_*\|$ with $\mu=\lambda_{\min}(A^\top A)+\delta$, with equality when
$y(0)-y_*$ is a bottom eigenvector of $M$. $y_*=\arg\min_y\tfrac12\|x-Ay\|^2+\tfrac\delta2\|y\|^2$ (ridge, or **damped least
squares**); for $\delta=0$ and full column rank, $y_*=(A^\top A)^{-1}A^\top x=A^+x$. The dynamics uses only products with $A^\top$
and $M$, no inverse. For $\psi=0$ this is exactly the LCA-type dynamics of 2.2 ($\operatorname{prox}_\psi$ is the identity), and $\delta I$
enters like the leak $\varepsilon$ of 2.4. The Euler iteration $y\leftarrow y+s(A^\top x-My)$ converges to $y_*$ from every start
iff $0<s<2/\lambda_{\max}(M)$. (Checked: `scipy.integrate.solve_ivp`, rtol $10^{-12}$, $d=16$, $k=7$, random $A$, $x$, $y(0)$,
compared at $t=0.5,2,10$ with $y_*+e^{-Mt}(y(0)-y_*)$: $6\times10^{-14}$ for $\delta=0.1$, $4\times10^{-13}$ for $\delta=0$, where $y_*=A^+x$ to
$10^{-15}$; $\|e^{-Mt}e_0\|/(e^{-\mu t}\|e_0\|)\le0.94$ over 400 random cases.)

**0.5.2 Rank-deficient, $\delta=0$ [proved].** $M=A^\top A$ is singular; the null-space component of $y$ does not
move and the rest converges as above, at rate the smallest **nonzero** eigenvalue of $A^\top A$ (if $A=0$, $y(t)=y(0)$):
$y(t)\to A^+x+(I-A^+A)\,y(0)$, the least-squares solution nearest $y(0)$ ($A^+x$ from rest). (Checked with
$\operatorname{rank}A=4$, $k=7$: $3\times10^{-13}$ at $t=40$.)

**0.5.3 [cited]** Damped least squares is the singularity-robust inverse-kinematics solve of resolved-rate
manipulator control: $(J^\top J+\alpha^2I)^{-1}J^\top v$ (Wampler 1986, IEEE Trans. Syst. Man Cybern. SMC-16(1):93-101, p. 98
Eqs. 34-37); the SR-inverse of Nakamura & Hanafusa 1986 (J. Dyn. Syst. Meas. Control 108(3):163-171) is a
weighted form, equal to it in the isotropic case ($J^\top(JJ^\top+\lambda^2I)^{-1}=(J^\top J+\lambda^2I)^{-1}J^\top$). That is the only application
claimed here. No preset sets and freezes its weights this way: the page's weights are learned (0.3.2).

### 0.6 Vocabulary (definitions; no claim)

- **Inference**: the step that holds the patterns fixed and finds the codes. In the circuit, solving 2.2 with
  $W$, $M$, $\theta$ fixed: the **fast** step ("the activity settles"; the page solves it exactly, 2.2).
- **Learning**: the step that holds the codes fixed and updates the patterns. In the circuit, one update of 2.3
  with $Y$ fixed: the **slow** step ("the synapses change"). It is a gradient step on the saddle 2.1 and updates
  $W$, $M$ (and $\theta$), not patterns $A$; it is not an exact minimisation.
- In alternating minimization "fast" and "slow" mean nothing: the steps are only ordered. "Inference" here is
  not posterior inference or test-time prediction.

### 0.7 The gallery's reference methods and their ambiguities

State the method's ambiguity and, separately, what a run recovered (measured against a stated criterion); a
theorem about the population model never stands in for the second.

- **PCA** [cited: Hotelling 1933, J. Educ. Psychol. 24; Eckart & Young 1936; the ambiguities proved]. Centred:
  eigenvectors of the covariance $\langle(x-\bar x)(x-\bar x)^\top\rangle$; uncentred: of $C$ (the circuit's, 4.1); state which, and
  read the conditions below on the eigenvalues of the matrix actually analysed. (i) A principal axis with a
  simple eigenvalue is fixed up to sign. (ii) Within a repeated eigenvalue any orthonormal basis of its
  eigenspace is valid (the ring's harmonics come in equal pairs, section 1). (iii) For $0<k<d$ the top-$k$
  subspace is unique iff $\sigma_k>\sigma_{k+1}$; an orthonormal basis of it, $A$ with $A^\top A=I$ and $Y=A^\top X_{\rm fit}$
  ($X_{\rm fit}=X$ uncentred, $X-\bar x\mathbf 1^\top$ centred), is fixed up to
  $(AQ,Q^\top Y)$, $Q\in O(k)$. (iv) An unrestricted product is invariant under $(AG,G^{-1}Y)$, $G$ invertible, and when
  $\operatorname{rank}(AY)=k$ these are all its factorizations with inner dimension $k$. The circuit's principal fixed point
  has (iii) (4.1).
- **NMF** [cited]. $(A,Y)\to(AP\Lambda,\Lambda^{-1}P^\top Y)$, $P$ a permutation and $\Lambda$ positive diagonal, always preserves $AY$ and
  nonnegativity; any invertible $G$ with $AG\ge0$ and $G^{-1}Y\ge0$ does too, so the factorization is **not unique in
  general** [proved]. Uniqueness up to permutation and scale needs conditions on the data (Donoho & Stodden
  2004, "When does non-negative matrix factorization give a correct decomposition into parts?", NIPS 16:1141-1148;
  for symmetric NMF, Huang, Sidiropoulos & Swami 2014, IEEE Trans. Signal Process. 62(1):211-224). Exact NMF
  is NP-hard (Vavasis 2009, SIAM J. Optim. 20(3):1364-1377, §§2-3); textbook algorithms return
  initialization-dependent candidates, generally without a global guarantee (stationary points can be
  saddles). "Parts" is an empirical outcome on suitable data (Lee & Seung 1999), not a property of NMF.
- **ICA** [cited: Comon 1994, "Independent component analysis, a new concept?", Signal Process. 36(3):287-314,
  p. 294: Theorem 11, Corollaries 12-13, proof of 13 in Appendix A.9]. Noiseless model $x=A_{\rm mix}s$, $A_{\rm mix}$ of full
  column rank, $s$ with mutually independent, non-degenerate components of nonsingular covariance, **at most
  one Gaussian**. Theorem 11: for standardised independent sources $s_0$ and a square orthogonal $Q$, the components of
  $Qs_0$ are independent iff $Q$ is a signed permutation; for whitened mixtures $z=Os_0$ ($O$ orthogonal) the
  condition is that $QO$ be a signed permutation. Corollary 13: a demixer $L$ with $LA_{\rm mix}$ square and
  nonsingular gives independent outputs iff $LA_{\rm mix}=\Lambda P$, $\Lambda$ invertible diagonal: the sources (and $L$'s action on
  the signal subspace) are recovered up to **order and scale (sign included)**; $L$ itself is not identified off
  that subspace ($L+N$ with $NA_{\rm mix}=0$ acts identically). Relation to the family [proved]: centred whitening $z=\Sigma^{-1/2}(x-\bar x)$ of a square model
  with uncorrelated unit-variance sources gives $z=O(s-\bar s)$, $O=\Sigma^{-1/2}A_{\rm mix}$ orthogonal, and every rotation of
  $z$ reconstructs $z$ equally well; ICA picks the rotation by an independence contrast, not by squared error.
  So ICA is a relative of the low-rank family, not a squared loss with one more constraint. The theorem is
  about the population model; a finite-sample run is an estimate whose match to planted sources is measured.
- **Nonnegative sources.** [cited: Plumbley 2002, "Conditions for nonnegative independent component
  analysis", IEEE Signal Process. Lett. 9(6):177-180, Theorem 1; Plumbley 2003, "Algorithms for nonnegative
  independent component analysis", IEEE Trans. Neural Netw. 14(3):534-543 (whitening convention)] If $s$ has
  independent, nonnegative, **well-grounded** ($\Pr(s_i<\epsilon)>0$ for every $\epsilon>0$), unit-variance components and $Q$ is
  square orthogonal, then $Qs\ge0$ almost surely iff $Q$ is a permutation. Convention: $V_w$ whitens the
  **covariance** of $x$ (mean removed to compute it) and is applied to **uncentred** $x$, with the whitened dimension
  equal to the number of sources (reduce to the signal subspace first if there are more sensors); then
  $h=V_wx=Os$, $O$ orthogonal, and nonnegativity fixes the rotation up to order.
  [cited: Pehlevan, Mohan & Chklovskii 2017, "Blind nonnegative source separation using biological neural
  networks", Neural Comput. 29(11):2925-2954: §2.1 (Plumbley's result and convention), §2.2 (assumptions:
  noiseless $X=A_{\rm mix}S$, full column rank, nonnegative sources with identity centred sample covariance;
  Theorem 2, Eqs. 3-4; Eqs. 7-8), §3.1.1 (whitening network with centred quantities, passing uncentred $h$),
  §3.2.1 (a source-recovering stationary configuration, not a convergence guarantee)] Under those assumptions
  [proved]: $H=V_wX=OS$ with $O$ orthogonal, so $H^\top H=S^\top S$ and $Y=PS$ ($P$ a permutation) gives zero misfit in
  $\|H^\top H-Y^\top Y\|_F^2$ with $Y\ge0$: a global minimiser of the rectified circuit's reduced objective on $H$ (0.4, unit gains,
  $\alpha=\lambda=0$). Uniqueness is not established (for two or more sources Pehlevan et al., citing Huang et al. 2014,
  note a necessary condition, an exact zero in each source row, not a sufficient one), and nothing says a run reaches it. (Checked: 3 sources with exactly unit
  sample covariance, $\|H^\top H-S^\top S\|/\|S^\top S\|=10^{-15}$.)
  **Centring convention [proved]:** whitening the **uncentred** second moment instead, $V'=\langle xx^\top\rangle^{-1/2}$,
  gives $V'A_{\rm mix}\langle ss^\top\rangle^{1/2}$ orthogonal, so $V'A_{\rm mix}$ is orthogonal only if $\bar s=0$, which non-degenerate
  nonnegative sources never have: the hypothesis above fails. (Checked: 3 exponential sources,
  $\|OO^\top-I\|=0.75$ uncentred vs $0.006$ covariance-whitened, the latter from finite-sample source correlations.)
  The plain circuit's whitening (2.1.3; equality $C_{yy}=\gamma I$ at a stationary point of the $M$ rule) is of the
  uncentred kind. **The lab's construction** (`nmf/cookbook.py::whitening_block`, `lab/cookbook.py::ica_pipeline`)
  modifies the first stage: its $p=1$ signed circuit uses centred moments (the covariance rule, equivalent to
  training on centred inputs), and its filter $F=M^{-1}W$ is applied to the uncentred mixtures (Plumbley's
  convention); stage 2 is the rectified circuit with lateral decay on $H=FX$; uncentred-moment training is a
  control. What it recovered is [measured: `lab/results/cookbook_ica.json`: 21 of 25 runs (5 data seeds × 5
  circuit seeds) had every matched output-source correlation $\ge0.95$ (`n_pass`/`n_runs`, read 2026-11-27)], not implied by the above; copy must say so with that qualifier.

### 0.8 CCA, and the page's predictive features

**0.8.1 [cited: Hotelling 1936, "Relations between two sets of variates", Biometrika 28(3/4):321-377, §3
(from p. 326; canonical correlations and variates named on p. 328 after Eq. 3-6; normalisation Eqs. 3-2,
3-4, 3-5)]** With $C_{pp},C_{ff}$ invertible, let $R=C_{pp}^{-1/2}C_{pf}C_{ff}^{-1/2}=U\,\mathrm{diag}(\varrho_{1..r})\,V^\top$ (thin SVD, $r=\operatorname{rank}R$).
$U$, $V$ are directions in **whitened** coordinates; the paired directions applied to the original past and future
are $u_i=C_{pp}^{-1/2}U_{\cdot i}$, $v_i=C_{ff}^{-1/2}V_{\cdot i}$. Past scores $\xi=U^\top C_{pp}^{-1/2}p$, future scores $\zeta=V^\top C_{ff}^{-1/2}f$; multiplying out
the whiteners gives $\langle\xi\xi^\top\rangle=\langle\zeta\zeta^\top\rangle=I_r$, $\langle\xi\zeta^\top\rangle=\mathrm{diag}(\varrho)$ [proved; checked: $1.0\times10^{-14}$, $1.1\times10^{-14}$, $1.6\times10^{-15}$ on the
toy]. The **canonical correlations** $\varrho_1\ge\varrho_2\ge\dots\in[0,1]$: $\varrho_1$ is the largest correlation of $u^\top p$ with $v^\top f$, and each
next pair maximises it among scores uncorrelated with the earlier ones. Hotelling uses centred moments.
With the uncentred moments of 4.7.1 the $\varrho_i$ are normalised uncentred inner products, which need not equal
the Pearson correlations of the realized sample; they coincide when the sample means vanish (the toy's
increments have zero mean in expectation only). The gallery's CCA states its own convention. They are
unchanged by invertible linear maps of $p$ and of $f$ separately: a scale-free measure of linear dependence.

**0.8.2 Correlation, not plain prediction error [proved; cited: Izenman 1975, "Reduced-rank regression for the
multivariate linear model", J. Multivariate Anal. 5(2):248-264; locator in Izenman 2008, Modern Multivariate
Statistical Techniques, §6.3.2 Eqs. 6.80-6.87, p. 180; Reinsel & Velu 1998, §2.4.2].** For
reduced-rank regression with output metric $\Omega=C_{ff}^{-1}$, put $H=C_{ff}^{-1/2}\Gamma C_{pp}^{1/2}$; then
$\langle(f-\Gamma p)^\top C_{ff}^{-1}(f-\Gamma p)\rangle=n_f-\|R\|_F^2+\|H-R^\top\|_F^2$, so for $k\le r$ the rank-$k$ optimum is $H=V_k\mathrm{diag}(\varrho_{1..k})U_k^\top$, with
minimum $n_f-\sum_{i\le k}\varrho_i^2$ and the row space of $\Gamma$ spanned by $u_1,\dots,u_k$ (unique if $\varrho_k>\varrho_{k+1}$; for $k>r$ the
optimum has rank $r$). So CCA gives the reduced-rank prediction optimum for the whitened-future squared error
(and for any positive multiple of that metric); for the ordinary squared error ($\Omega=I$) the optimal directions
differ in general. (Checked on the rotation toy, $k=2$: weighted optimum $1\times10^{-6}$° from the CCA directions,
minimum $6.1468$ as stated; unweighted 38.8° away, an example, not a bound.)

**0.8.3 Relation to 4.7.1 [proved].** $B=C_{ff}^{-1/2}C_{fp}C_{pp}^{-1}=R^\top C_{pp}^{-1/2}$, so
$$
\tilde x=Bp=V\,\mathrm{diag}(\varrho)\,\xi,\qquad \tilde x_t^\top\tilde x_s=\xi_t^\top\mathrm{diag}(\varrho^2)\,\xi_s,\qquad GG^\top=T\,\Xi^\top\mathrm{diag}(\varrho^2)\,\Xi,\qquad \langle\tilde x\tilde x^\top\rangle=V\mathrm{diag}(\varrho^2)V^\top
$$
($\Xi$ the $r\times T$ past scores): the predictive features are the past canonical scores weighted by their
correlations and mapped by $V$ (orthonormal columns); the nonzero eigenvalues of $\langle\tilde x\tilde x^\top\rangle$ are the $\varrho_i^2$ (the
rest zero if $r<n_f$; 4.7.1). Hence, by 4.1 applied to $\tilde x$: at the principal fixed point (equivalently a global
Gram minimiser) of the signed, unshifted $p=2$ circuit on $\tilde x$ with $\varrho_k>\varrho_{k+1}$, the codes are
$\sqrt{\gamma/\beta}\;Q\,\mathrm{diag}(\varrho_{1..k})\,\xi_{1..k}$, $Q\in O(k)$: the top-$k$ past canonical scores, weighted and rotated (the site's
rescaling to unit input power multiplies by a further constant). This is the subspace of past scores, not
both sets of canonical directions; label `rotation.predictive.signed.decay` ($k=2$, $\varrho_2=0.959>\varrho_3=0.290$)
accordingly. Other fixed points exist (4.2.2) and no convergence theorem is claimed (section 8). The rectified
circuit's objective is symmetric NMF of this weighted score similarity (0.4); no CCA equivalence is claimed for
it. (Checked on the shipped toy, `data.rotation_toy(n_nuisance=6)` with `data.predictive_features`:
$\|Bp-V\mathrm{diag}(\varrho)\xi\|$ relative $4\times10^{-15}$; $GG^\top/T$ against $\Xi^\top\mathrm{diag}(\varrho^2)\Xi$, $6\times10^{-15}$; eigenvalues against $\varrho^2$,
$2\times10^{-15}$; $\varrho$ = 0.966, 0.959, 0.290, 0.256, 0.164, 0.074, 0.061, 0.026, as in 4.7.2.)

**0.8.4 Relatives [cited, named only].** Dynamic mode decomposition (Schmid 2010, J. Fluid Mech. 656:5-28);
extended DMD for the Koopman operator (Williams, Kevrekidis & Rowley 2015, J. Nonlinear Sci. 25:1307-1346);
the variational approach for Markov processes (Wu & Noé 2020, J. Nonlinear Sci. 30(1):23-66, §3.1 "feature
TCCA"), whose optimum in a fixed linear feature space is CCA of time-lagged features with uncentred moments.

---

**Notes for the lead (not part of section 0; delete on merge).**

Where the draft corrects or qualifies the blueprint (`BLUEPRINT3.md` §8 list and the copy that cites it):
- 0.1: the centred/offset equivalence is guaranteed for unrestricted, unpenalised codes, not in general for
  constrained ones; signed similarity fit = uncentred
  PCA codes up to rotation (proved); with $Y\ge0$ the two problems differ.
- 0.2: "two averages suffice" holds for any constraint on $A$; the k-means empty-group rule (keep the centre) is
  one optimal choice and is **not** the pseudo-inverse (which gives 0); PCA alternation converges to the
  subspace only from a generic start.
- 0.3: decoder $=\tfrac\beta\gamma W^\top M^{-1}$ at a batch $p=2$ fixed point with $\langle yy^\top\rangle$ invertible; say "generally not
  $W^\top$" (hero dropdown, blueprint line 717). Hero lede "the synapses keep the two averages themselves" →
  with lateral decay they **track** the averages during learning and **equal** them (unit gains) at an exact batch
  decay fixed point (a stopped run is not necessarily one). The
  equation box's `compare` line $A=\langle xy^\top\rangle\langle yy^\top\rangle^{-1}$ needs "when invertible"; `rest`'s $W=\langle yx^\top\rangle$, $M=\langle yy^\top\rangle$ holds
  only at a batch decay fixed point.
- 0.4: names the objective, not an attained optimum; $K_\alpha$ has negative entries iff $\alpha>\min K$.
- 0.5: rate $\mu=\lambda_{\min}(A^\top A)+\delta$; `close`'s "and of some control methods" is supported only as
  "inverse kinematics in robot (resolved-rate) control"; suggested: "…such solves are a primitive of inverse
  kinematics in robot control."
- 0.7: ICA needs full column rank, non-degenerate sources and a demixer acting nonsingularly on the signal
  subspace, besides "independent, at most one Gaussian"; the demixer itself is fixed only on that subspace.
  Unmixing copy (`close`, gallery) must carry the measured qualifier (21/25 runs passed). The nonnegative variant: covariance whitening applied to uncentred data gives a
  zero-misfit global optimum $Y=PS$ (not uniqueness); the lab's first stage uses centred moments, a
  modification of the plain circuit, whose whitening is uncentred.
- 0.8: the SVD's singular vectors are directions in whitened coordinates (original: $C_{pp}^{-1/2}U$, $C_{ff}^{-1/2}V$);
  "not a prediction-error optimum" → "not in general the optimum of plain squared prediction error; it is the
  reduced-rank optimum for the whitened-future error"; with uncentred moments the $\varrho_i$ need not equal sample
  Pearson correlations; the principal solution of the linear predictive state spans the **past** canonical-score
  subspace (resolver
  header "Canonical-correlation (CCA) subspace" may want "past scores").

On merge: §1 notation, §6 page map (`intro`, `alternate`, `hero`, `close` → 0.x), §10 (no test file yet; the
script could become `tests/test_nmf_section0.py` with assertions), §11 provenance: independent review by GPT-6.2 Astra (high effort, 2026-11-27, two rounds): found the
centring overstatement, existence conditions, PCA-alternation start condition, Lloyd normalisation, the KKT-gap
confusion, the $W^\top$ equality condition, the wide-dictionary rate, ICA theorem scope and demixer
non-identifiability, RRR "only", the principal-solution qualifier, notation clashes and check-label
overclaims; all corrected here. Citation locators checked separately (GPT-6.2 Sol, web, 2026-11-27); not
confirmed from the originals: Plumbley 2003's theorem number, Izenman 1975's internal locator (Izenman 2008
used), Nakamura & Hanafusa's equation number, Eckart & Young's internal locator, Selim & Ismail's theorem
number.
