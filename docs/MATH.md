# MATH.md: maths and numerics reference for "Neurons as Matrix Factorization Machines"

This file is the single source of truth for the site's section authors. Every claim the site makes
should be traceable to a numbered item here. Code: `nmf/` (reference implementation, numpy/scipy).
Checks: `tests/test_nmf_*.py` (`OPENBLAS_NUM_THREADS=1 uv run pytest -q tests/test_nmf_*.py`, about
2 minutes). Validation runs: `lab/` (jobs, run on Modal CPU containers) with compact summaries in
`lab/results/`. Preset manifest for the JS engine: `site/data/presets.json`, `site/data/fixtures/`,
schema and parity protocol in `site/data/README.md`.

**Tags.**
- **[proved]**: the derivation is given here (and was re-derived independently, section 11).
- **[verified: `file::test`]**: checked numerically by that pytest; `file` is `tests/test_nmf_<file>.py`.
  The test may check the claim on the shipped data only; the scope is stated where it is narrower.
- **[measured]**: a number from a validation run, with its source; it describes the shipped datasets
  and parameters, nothing more general.
- **[heuristic]**: a reading that is plausible and consistent with the runs but not proved.
- **[cited]**: a published result used as stated, not re-derived here.

Rule for authors: a **[measured]** or **[heuristic]** item may appear on the site only with its
qualifier ("in these runs", "on this dataset", "we expect").

Standing assumptions unless stated: $\beta,\gamma>0$; $p\ge1$; $\lambda\ge0$; $M\succ0$; exact inference.

---

## 0. Matrix factorization, before any neurons

This section uses no circuit. It fixes the template that Part I of the page shows and the facts that the
hero's comparison and the closing paragraph rely on; it ties into 1 (notation), 2.1 (the saddle), 2.2
(inference), 4.1 (principal subspace) and 4.7.1 (predictive features).

**Notation** is in section 1: the patterns $A$ (columns $a_j$), the codes $Y$, $\bar x$, $e_j$, $A^+$ and the singular
values $\nu_i$ of $X$, with the conventions on centring and gap conditions. $D$ is not used for the patterns ($D$ in
7.2 is the KKT gap), and the encoder in the proof of 4.2.1 is written $E$.

**Checks.** `tests/test_nmf_section0.py` checks the items tagged [verified: `section0::…`], on the data and
sizes its tests state (a few seconds). Numbers in parentheses after a tag are from the one-off check of 2026-11-27
that the tests replace (section 11); the tests assert the statements, to tolerances in their code, not these numbers.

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
  [proved; verified: `section0::test_free_offset_is_mean_residual`], leaving the residual $(X-\bar x\mathbf 1^\top)-A(Y-\bar y\mathbf 1^\top)$. For unrestricted, unpenalised codes this is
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
  [verified on the ring, $k=7$: `section0::test_signed_similarity_fit_is_pca_codes_up_to_rotation` ($\nu_7/\nu_8=2.36$:
  $\|QY_{\rm PCA}-Y_{\rm sim}\|/\|Y_{\rm sim}\|=1.6\times10^{-15}$, $\|Q^\top Q-I\|=6\times10^{-15}$)] **With $Y\ge0$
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

**0.2.1 [proved; verified for PCA alternation on the Gaussian set and Lloyd's algorithm on random points:
`section0::test_alternating_minimization_never_increases_the_objective`]** If each block minimiser exists and the start has finite $\Phi$, each step is an exact
minimisation in one block, so $\Phi$ never increases and its values converge ($\Phi\ge0$). Nothing more is claimed
in general: neither a global minimum nor convergence of the iterates [cited: Udell et al. 2016, §7.1].

**0.2.2 Least-squares learning [proved; verified: `section0::test_least_squares_learning_needs_two_averages`].** $\langle\tfrac12\|x-Ay\|^2\rangle=\tfrac12\langle\|x\|^2\rangle-\operatorname{tr}(A^\top\langle xy^\top\rangle)+\tfrac12\operatorname{tr}(A\langle yy^\top\rangle A^\top)$:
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
  orthonormal axes. [verified on the Gaussian set, $k=3$: `section0::test_pca_alternation_is_subspace_iteration`
  ($\operatorname{col}A_1=\operatorname{col}(CA_0)$ to $3\times10^{-15}$; from a random start the projector after 200 rounds is that of $U_3$ to
  $2\times10^{-15}$; a start on eigenvectors 1, 2, 5 does not move)]
- **NMF** ($\psi=\iota_{y\ge0}$, $r=\iota_{A\ge0}$) [cited: Lee & Seung 1999; alternating nonnegative least squares, Kim &
  Park 2008, SIAM J. Matrix Anal. Appl. 30(2):713-730; Udell et al. §3.2]. Both steps are **nonnegative least
  squares**: learning separates over the rows of $A$, $\min_{a\ge0}\tfrac12a\langle yy^\top\rangle a^\top-a\,\langle x_iy\rangle$. **It is not the
  unconstrained answer clipped at zero** [proved; verified: `section0::test_nonnegative_least_squares_is_not_clipping`]: with $\langle yy^\top\rangle=\begin{psmallmatrix}1&0.9\\0.9&1\end{psmallmatrix}$, $\langle x_iy\rangle=(1,0.5)$, the
  unconstrained row is $(2.89,-2.11)$, clipped $(2.89,0)$ with objective $+1.30$; the NNLS row is $(1,0)$ with
  objective $-0.50$ (KKT: gradient $0.4\ge0$ on the zero coordinate).
  Clipping is exact when $\langle yy^\top\rangle$ is diagonal (the problem then separates by coordinate).
- **k-means** [cited: Lloyd 1982, "Least squares quantization in PCM", IEEE Trans. Inf. Theory 28(2):129-137:
  centroid condition §IV Eq. 14, nearest-neighbour condition §V Eqs. 15-17, the iteration ("Method I") §VI;
  Udell et al. §3.2 "quadratic clustering", whose alternating updates (3.2)-(3.3) are Lloyd's]. $\psi$ =
  indicator that every column of $Y$ is some $e_j$ (one-hot), $r=0$; then $\Phi=\langle\tfrac12\|x-a_{j(t)}\|^2\rangle$. Inference:
  $y_t=e_j$ for a nearest centre $a_j$. Learning [proved; verified: `section0::test_least_squares_learning_needs_two_averages`]: $\langle yy^\top\rangle=\operatorname{diag}(n_j/T)$ and column $j$ of
  $\langle xy^\top\rangle$ is $\tfrac1T\sum_{t:\,j(t)=j}x_t$, so 0.2.2 gives **each centre = the mean of its points** when every group is
  non-empty. An empty group's column does not enter $\Phi$: **every** value is optimal.
  **The page's conventions** (`alternate`): ties go to the lower index (any deterministic rule is an exact
  inference step; Lloyd's scalar quantiser also sends a shared midpoint to the lower representative, §V); an
  empty group keeps its centre (one of the optimal values; Lloyd §VI only asks for "appropriate
  modifications"; the pseudo-inverse formula would set it to $0$ (verified, same test), so do not call the page's step the
  pseudo-inverse); stop when no point changes group.
  **Termination [proved; verified on random points and on the example below:
  `section0::test_lloyd_stops_at_a_partial_optimum`].** With these conventions the loop stops after finitely many rounds. Let $a_n$ be round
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

**0.3.1 [proved; verified: `section0::test_inference_step_is_a_quadratic_problem`]** For every $A$, $x$, $y$,
$$
\tfrac12\|x-Ay\|^2=\tfrac12y^\top(A^\top A)\,y-y^\top A^\top x+\tfrac12\|x\|^2 ,
$$
so the inference step is $\arg\min_y\tfrac12y^\top(A^\top A)y-y^\top(A^\top x)+\psi(y)$ (100 random $y$: relative error
$4\times10^{-16}$). If $A$ has full column rank and $\psi$ is proper, closed and convex, the minimiser exists and is
unique; otherwise it is unique if attained and strictly convex, and may fail to exist for a general $\psi$. For
k-means ($\psi$ non-convex) the identity still holds and gives "nearest centre" as $\arg\min_j\tfrac12\|a_j\|^2-a_j^\top x$.

**0.3.2 Same form, not the same problem [proved].** The circuit's inference problem (2.2),
$\arg\min_y\tfrac12y^\top My-y^\top(Wx-\theta)+\psi(y)$, has this form with $W$ in the place of $A^\top$, $M$ in that of $A^\top A$
and $\theta=0$. A learned pair $(W,M)$ **need not** be $(A^\top,A^\top A)$ for one $A$: it is so for some $A$ iff $M=WW^\top$
(then $A=W^\top$). At the principal fixed point of the signed, unshifted circuit with $p=2$, $WW^\top=(\gamma/\beta)M^2$
(4.2.2), so $M=WW^\top$ iff $M=(\beta/\gamma)I$, i.e. iff every retained $\sigma_i=\beta^2/\gamma$. (The KKT gap of 7.2,
$\beta WW^\top-\gamma M^2$ at $p=2$, is a different quantity and does not measure $M-WW^\top$.) [measured, one-off reruns
of 2026-11-27, seed 0, stopping threshold $10^{-11}$ on the learning residual or the 20000-step cap: $\|M-WW^\top\|_F/\|M\|_F=0.76$,
$0.76$, $0.78$ at the batch ends of `ring.geometric.signed.decay`, `ring.geometric.nonneg.decay`,
`ring.shifted.nonneg.decay`; `section0::test_decoder_fitted_to_the_codes_is_held_by_the_synapses` checks that it
exceeds 0.5 at the first and third]

**0.3.3 What the synapses hold, and the decoder fitted afterwards [proved; verified at the batch ends of
`ring.geometric.signed.decay` and `ring.shifted.nonneg.decay`, unit gains:
`section0::test_decoder_fitted_to_the_codes_is_held_by_the_synapses`; Gaussian set with $\beta=2$, $\gamma=0.5$:
`section0::test_decoder_carries_the_gain_ratio`].** With lateral decay ($p=2$), $W$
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
is not $W^\top$**. The circuit never forms it; with a threshold it is still the decoder without offset. (One-off
check at the three ring ends of 0.3.2, learning residual $\le2.2\times10^{-9}$: relative difference between the decoder fitted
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

**0.5.1 [proved; verified: `section0::test_settling_solves_damped_least_squares`]** Fix $W=A^\top$, $M=A^\top A+\delta I$ with $M\succ0$ ($\delta>0$, or $\delta=0$ and $A$ of full
column rank), $\theta=0$, $\psi=0$. Then
$$
\dot y=A^\top x-My\quad\Longrightarrow\quad y(t)=y_*+e^{-Mt}\big(y(0)-y_*\big),\qquad y_*=(A^\top A+\delta I)^{-1}A^\top x ,
$$
since $e=y-y_*$ obeys $\dot e=-Me$. So $\|y(t)-y_*\|\le e^{-\mu t}\|y(0)-y_*\|$ with $\mu=\lambda_{\min}(A^\top A)+\delta$, with equality when
$y(0)-y_*$ is a bottom eigenvector of $M$. $y_*=\arg\min_y\tfrac12\|x-Ay\|^2+\tfrac\delta2\|y\|^2$ (ridge, or **damped least
squares**); for $\delta=0$ and full column rank, $y_*=(A^\top A)^{-1}A^\top x=A^+x$. The dynamics uses only products with $A^\top$
and $M$, no inverse. For $\psi=0$ this is exactly the LCA-type dynamics of 2.2 ($\operatorname{prox}_\psi$ is the identity), and $\delta I$
enters like the leak $\varepsilon$ of 2.4. The Euler iteration $y\leftarrow y+s(A^\top x-My)$ converges to $y_*$ from every start
iff $0<s<2/\lambda_{\max}(M)$. (`scipy.integrate.solve_ivp`, rtol $10^{-12}$, $d=16$, $k=7$, random $A$, $x$, $y(0)$,
compared at $t=0.5,2,10$ with $y_*+e^{-Mt}(y(0)-y_*)$: $6\times10^{-14}$ for $\delta=0.1$, $4\times10^{-13}$ for $\delta=0$, where $y_*=A^+x$ to
$10^{-15}$; $\|e^{-Mt}e_0\|/(e^{-\mu t}\|e_0\|)\le0.94$ over 400 random cases; the test also runs the Euler iteration at
$s=1.9/\lambda_{\max}$, which converges, and $2.05/\lambda_{\max}$, which does not.)

**0.5.2 Rank-deficient, $\delta=0$ [proved; verified: `section0::test_settling_with_rank_deficient_patterns`].** $M=A^\top A$ is singular; the null-space component of $y$ does not
move and the rest converges as above, at rate the smallest **nonzero** eigenvalue of $A^\top A$ (if $A=0$, $y(t)=y(0)$):
$y(t)\to A^+x+(I-A^+A)\,y(0)$, the least-squares solution nearest $y(0)$ ($A^+x$ from rest). ($\operatorname{rank}A=4$, $k=7$:
$3\times10^{-13}$ at $t=40$.)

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
  general** [proved; verified: `section0::test_nmf_is_not_unique`]. Uniqueness up to permutation and scale needs conditions on the data (Donoho & Stodden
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
  [proved; verified with exactly unit sample source covariance:
  `section0::test_whitening_conventions_for_nonnegative_sources`]: $H=V_wX=OS$ with $O$ orthogonal, so $H^\top H=S^\top S$ and $Y=PS$ ($P$ a permutation) gives zero misfit in
  $\|H^\top H-Y^\top Y\|_F^2$ with $Y\ge0$: a global minimiser of the rectified circuit's reduced objective on $H$ (0.4, unit gains,
  $\alpha=\lambda=0$). Uniqueness is not established (for two or more sources Pehlevan et al., citing Huang et al. 2014,
  note a necessary condition, an exact zero in each source row, not a sufficient one), and nothing says a run reaches it. (3 sources with exactly unit
  sample covariance, $\|H^\top H-S^\top S\|/\|S^\top S\|=10^{-15}$.)
  **Centring convention [proved; verified, same test]:** whitening the **uncentred** second moment instead, $V'=\langle xx^\top\rangle^{-1/2}$,
  gives $V'A_{\rm mix}\langle ss^\top\rangle^{1/2}$ orthogonal, so $V'A_{\rm mix}$ is orthogonal only if $\bar s=0$, which non-degenerate
  nonnegative sources never have: the hypothesis above fails. (One-off check, 3 exponential sources, $T=200000$:
  $\|OO^\top-I\|=0.75$ uncentred vs $0.006$ covariance-whitened, the latter from finite-sample source correlations; the
  test uses exactly unit sample covariance, where the covariance-whitened $O$ is orthogonal to rounding.)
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
the whiteners gives $\langle\xi\xi^\top\rangle=\langle\zeta\zeta^\top\rangle=I_r$, $\langle\xi\zeta^\top\rangle=\mathrm{diag}(\varrho)$ [proved; verified on the rotation toy:
`section0::test_canonical_scores_are_white_and_paired` ($1.0\times10^{-14}$, $1.1\times10^{-14}$, $1.6\times10^{-15}$)]. The **canonical correlations** $\varrho_1\ge\varrho_2\ge\dots\in[0,1]$: $\varrho_1$ is the largest correlation of $u^\top p$ with $v^\top f$, and each
next pair maximises it among scores uncorrelated with the earlier ones. Hotelling uses centred moments.
With the uncentred moments of 4.7.1 the $\varrho_i$ are normalised uncentred inner products, which need not equal
the Pearson correlations of the realized sample; they coincide when the sample means vanish (the toy's
increments have zero mean in expectation only). The gallery's CCA states its own convention. They are
unchanged by invertible linear maps of $p$ and of $f$ separately: a scale-free measure of linear dependence.

**0.8.2 Correlation, not plain prediction error [proved; cited: Izenman 1975, "Reduced-rank regression for the
multivariate linear model", J. Multivariate Anal. 5(2):248-264; locator in Izenman 2008, Modern Multivariate
Statistical Techniques, §6.3.2 Eqs. 6.80-6.87, p. 180; Reinsel & Velu 1998, §2.4.2; verified on the rotation toy:
`section0::test_reduced_rank_regression_with_whitened_future_error_is_cca`].** For
reduced-rank regression with output metric $\Omega=C_{ff}^{-1}$, put $H=C_{ff}^{-1/2}\Gamma C_{pp}^{1/2}$; then
$\langle(f-\Gamma p)^\top C_{ff}^{-1}(f-\Gamma p)\rangle=n_f-\|R\|_F^2+\|H-R^\top\|_F^2$, so for $k\le r$ the rank-$k$ optimum is $H=V_k\mathrm{diag}(\varrho_{1..k})U_k^\top$, with
minimum $n_f-\sum_{i\le k}\varrho_i^2$ and the row space of $\Gamma$ spanned by $u_1,\dots,u_k$ (unique if $\varrho_k>\varrho_{k+1}$; for $k>r$ the
optimum has rank $r$). So CCA gives the reduced-rank prediction optimum for the whitened-future squared error
(and for any positive multiple of that metric); for the ordinary squared error ($\Omega=I$) the optimal directions
differ in general. (Rotation toy, $k=2$: weighted optimum $1\times10^{-6}$° from the CCA directions,
minimum $6.1468$ as stated; unweighted 38.8° away, an example, not a bound.)

**0.8.3 Relation to 4.7.1 [proved; the displayed identities verified on the shipped toy:
`section0::test_predictive_features_are_weighted_past_scores`].** $B=C_{ff}^{-1/2}C_{fp}C_{pp}^{-1}=R^\top C_{pp}^{-1/2}$, so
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
it. (`data.rotation_toy(n_nuisance=6)` with `data.predictive_features`:
$\|Bp-V\mathrm{diag}(\varrho)\xi\|$ relative $4\times10^{-15}$; $GG^\top/T$ against $\Xi^\top\mathrm{diag}(\varrho^2)\Xi$, $6\times10^{-15}$; eigenvalues against $\varrho^2$,
$2\times10^{-15}$; $\varrho$ = 0.966, 0.959, 0.290, 0.256, 0.164, 0.074, 0.061, 0.026, as in 4.7.2.)

**0.8.4 Relatives [cited, named only].** Dynamic mode decomposition (Schmid 2010, J. Fluid Mech. 656:5-28);
extended DMD for the Koopman operator (Williams, Kevrekidis & Rowley 2015, J. Nonlinear Sci. 25:1307-1346);
the variational approach for Markov processes (Wu & Noé 2020, J. Nonlinear Sci. 30(1):23-66, §3.1 "feature
TCCA"), whose optimum in a fixed linear feature space is CCA of time-lagged features with uncentred moments.

### 0.9 Wording the page must follow

The review of this section corrected the rebuild plan's locked copy. Page authors follow these wordings (and
section 8) wherever the page states the point:
- **Centring (0.1).** A free offset is guaranteed to make the fit the centred problem for unrestricted, unpenalised
  codes; for constrained or penalised codes it need not, so a constrained method states its own convention. The signed similarity fit gives the uncentred PCA codes up to
  rotation; with $Y\ge0$ the similarity form and NMF of the data are different problems.
- **Learning (0.2).** "Two averages suffice" holds for any constraint on $A$. In k-means an empty group keeps its
  centre: one of the optimal choices, **not** the pseudo-inverse (which sets it to 0). PCA alternation reaches the
  principal subspace only from a generic start.
- **The decoder (0.3).** It is $\tfrac\beta\gamma W^\top M^{-1}$ at a batch $p=2$ fixed point with $\langle yy^\top\rangle$ invertible; say "generally
  not $W^\top$". With lateral decay the synapses **track** the two averages during learning and **equal** them (unit
  gains) at an exact batch decay fixed point; a stopped run is not necessarily one. The equation box's line
  $A=\langle xy^\top\rangle\langle yy^\top\rangle^{-1}$ carries "when invertible"; its $W=\langle yx^\top\rangle$, $M=\langle yy^\top\rangle$ holds only at a batch decay fixed point.
- **Similarity names (0.4).** They name the objective, not an attained optimum; $K_\alpha$ has negative entries iff
  $\alpha>\min K$.
- **Settling (0.5).** The rate is $\mu=\lambda_{\min}(A^\top A)+\delta$. The only application claimed is inverse kinematics in
  robot (resolved-rate) control: "…such solves are a primitive of inverse kinematics in robot control", not "and of
  some control methods".
- **ICA (0.7).** Besides "independent, at most one Gaussian", it needs full column rank, non-degenerate sources and a
  demixer acting nonsingularly on the signal subspace; the demixer itself is fixed only on that subspace. Copy saying
  that the circuit unmixes (`close`, the cookbook, and the gallery wherever it says so) carries the measured
  qualifier (21 of 25 runs); the gallery's FastICA result is a separate measurement (25 of 25, 12.4). For nonnegative sources,
  covariance whitening applied to the uncentred data gives a zero-misfit global optimum $Y=PS$, not uniqueness; the
  lab's first stage uses centred moments, a modification of the plain circuit, whose whitening is uncentred.
- **CCA (0.8).** The singular vectors of $R$ are directions in whitened coordinates (in the original ones,
  $C_{pp}^{-1/2}U$ and $C_{ff}^{-1/2}V$). Not "not a prediction-error optimum" but "not in general the optimum of plain squared
  prediction error; it is the reduced-rank optimum for the whitened-future error". With uncentred moments the
  $\varrho_i$ need not equal sample Pearson correlations. The principal solution of the linear predictive state spans
  the subspace of **past** canonical scores, and a label for it says "past scores".

---

## 1. Notation (fixed for every section)

| symbol | meaning |
|---|---|
| $X\in\mathbb R^{d\times T}$ | data, columns $x_t$ are samples (stimuli) |
| $Y\in\mathbb R^{k\times T}$ | responses, columns $y_t$; row $a$ is neuron $a$'s response function $f_a$ over the dataset. In section 0, before any circuit, the **codes** of the template $X\approx AY$; from section 2 on the responses play this role |
| $A\in\mathbb R^{d\times k}$ | the **patterns** of the template (section 0), columns $a_j$; the circuit stores no $A$. Not used for anything else ($D$ in 7.2 is the KKT gap; the encoder in 4.2.1 is $E$; a mixing matrix is $A_{\rm mix}$, which 12.4 writes $A$) |
| $A^+$ | Moore-Penrose pseudo-inverse |
| $\nu_1\ge\nu_2\ge\dots$ | singular values of $X$, so $\sigma_i=\nu_i^2/T$ |
| $\bar x=\langle x\rangle$; $e_j$ | mean input; the $j$-th unit vector of $\mathbb R^k$ (a one-hot code) |
| $\langle\cdot\rangle$ | mean over the $T$ samples, $\tfrac1T\sum_t$ |
| $C=\langle xx^\top\rangle$ | input second moment (**uncentred**), eigenvalues $\sigma_1\ge\sigma_2\ge\dots$ (the ring has equal pairs) |
| $C_{yx}=\langle yx^\top\rangle,\ C_{yy}=\langle yy^\top\rangle,\ \bar y=\langle y\rangle$ | output moments |
| $K=X^\top X$ | input similarity (Gram) matrix, $T\times T$ |
| $\mathbf 1$ | all-ones $T$-vector; $K_\alpha=K-\alpha\mathbf 1\mathbf 1^\top$ is the shifted similarity |
| $W\in\mathbb R^{k\times d}$ | feedforward weights (Hebbian) |
| $M\in\mathbb R^{k\times k}$, symmetric | lateral weights; the recurrent connection is $-M$ (anti-Hebbian) |
| $\theta\in\mathbb R^k$ | adaptive threshold (bias); learned when $\alpha>0$ |
| $\psi$ | activity penalty: signed ($0$), nonneg ($\iota_{y\ge0}$), l1 ($\lambda\|y\|_1$), nonneg_l1 ($\iota_{y\ge0}+\lambda\mathbf 1^\top y$) |
| $\beta$ / $\gamma$ / $p$ | feedforward decay / lateral gain or covariance target / lateral exponent |
| $g(M)=\gamma M^{p-1}$ | subtractive term of the lateral rule ($\gamma I$ at $p=1$, $\gamma M$ at $p=2$) |
| $\eta_W,\eta_M,\eta_\theta$ | learning rates; $\rho=\eta_M/\eta_W$ |
| $u=Wx-\theta$; $h=u-My$ | drive; at the activity optimum $h\in\partial\psi(y)$ (the selected subgradient; $h=0$ for signed) |
| $q_a=u_a-\sum_{b\ne a}M_{ab}y_b$ | net drive of unit $a$ excluding its self-term ($q_a=h_a+M_{aa}y_a$); the f-I curve's argument |
| $k$, $d$, $T$ | neurons, inputs, samples |

Moments are uncentred unless a statement says "centred". A gap condition such as $\nu_k>\nu_{k+1}$ or
$\varrho_k>\varrho_{k+1}$ reads the value past the end of the list as 0.

Datasets shipped (deterministic; `nmf/data.py`; fixtures `site/data/fixtures/dataset_*.json`):

- **ring** [measured: computed from the fixture]: population code, $d=16$ inputs with preferred angles
  $\phi_i=2\pi i/16$, $T=120$ stimuli $\theta_t=2\pi t/120$, $x_i(\theta)\propto\exp(4(\cos(\theta-\phi_i)-1))$.
  Each column is rescaled to the same total activity $\sum_ix_i=2.186$ (a *constant-sum code*:
  $v^\top x_t=1$ for $v=\mathbf 1/2.186$) and so that $\langle\|x\|^2\rangle=1$. Spectrum of $C$: 0.2988
  (constant mode), 0.2228 (×2), 0.0965 (×2), 0.0260 (×2), 0.0047 (×2), … Similarity
  $K(\Delta\theta)$ = 1, 0.775, 0.369, 0.115, 0.026, 0.002 at 0°, 30°, 60°, 90°, 120°, 180°. The dataset is
  symmetric under rotations by multiples of 45° (the common period of the 3° and 22.5° grids).
- **gauss**: $d=8$, $T=400$, Gaussian samples whitened exactly and rotated, so the *sample* second
  moment is exactly $V\,\mathrm{diag}(3,2,1.3,0.8,0.4,0.2,0.1,0.05)\,V^\top$ [verified:
  `spectrum::test_sample_spectrum_is_exact`]; every spectral prediction is exact for the sample.
- **rotation** (predictive demo): state $z_t\in\mathbb R^8$; dims 1-2 rotate with unit amplitude, phase
  step $\omega=2\pi/25$ plus phase noise 0.05 rad; dims 3-8 are i.i.d. $N(0,0.5^2)$ each step. Past and
  future increments $p_t=z_{t+1}-z_t$, $f_t=z_{t+3}-z_{t+2}$ (no shared noise term), $T=400$.

---

## 2. One circuit, three dials

### 2.1 The saddle function and what it optimises

$$
\mathcal L(W,M,\theta;Y)=\frac\beta2\|W\|_F^2-S(M)-\frac{\beta}{2\alpha}\|\theta\|^2
+\Big\langle \tfrac12 y^\top My-y^\top Wx+\theta^\top y+\psi(y)\Big\rangle ,
$$
$$
S(M)=\frac{\gamma}{2p}\operatorname{tr}M^p\ (p>1),\qquad S(M)=\frac\gamma2\operatorname{tr}M\ (p=1),
$$
minimised over $Y$ and $W$, maximised over $M\succeq0$ and $\theta$ (the $\theta$ terms only when $\alpha>0$).

**2.1.1 [proved; verified: `objective::test_reduced_objective_is_saddle_value`]** At fixed $Y$ the inner
optima are $W_*=C_{yx}/\beta$, $\theta_*=\alpha\bar y/\beta$, $\gamma M_*^{p-1}=C_{yy}$; substituting gives
$$
J(Y)=-\frac1{2\beta}\big(\|C_{yx}\|_F^2-\alpha\|\bar y\|^2\big)+\frac{\gamma(p-1)}{2p}\operatorname{tr}\big[(C_{yy}/\gamma)^{p/(p-1)}\big]+\langle\psi(y)\rangle\qquad(p>1).
$$
Derivation: complete the square in $W$ and in $\theta$; the $M$-terms $\tfrac12\operatorname{tr}(MC_{yy})-S(M)$ are
maximised where $\nabla S(M)=C_{yy}/2$, i.e. $\gamma M^{p-1}=C_{yy}$, giving the convex conjugate. On the
open cone $M\succ0$ the supremum is not attained when $C_{yy}$ is singular (e.g. $Y=0$); the value is
unchanged. The test checks the identity and the min/max character for random $Y$.

**2.1.2 [proved; verified: `objective::test_quadratic_objective_is_gram_mismatch`]** At $p=2$,
$$
J(Y)=\frac1{4\gamma T^2}\Big\|\tfrac\gamma\beta K_\alpha-Y^\top Y\Big\|_F^2+\langle\psi\rangle+\text{const}(X),
$$
so the circuit fits the Gram matrix of its responses to the shifted input similarity, and
$Y^\top Y=\sum_af_af_a^\top$: **each neuron contributes one rank-one tile** $f_af_a^\top$. With $\beta=\gamma=1$
the target is $K_\alpha$. This is the similarity-matching objective of Pehlevan, Sengupta & Chklovskii
(2018, arXiv 1703.07914) with the similarity shift of Sengupta et al. (2018); their NSM-0 also has a
global power budget, so ours is "a quartic shifted similarity-matching objective", not NSM-0 itself.

**2.1.3 [proved]** At $p=1$ the $M$-terms are $\tfrac12\operatorname{tr}[M(C_{yy}-\gamma I)]$. Over $M\succeq0$ their
supremum is $0$ if $C_{yy}\preceq\gamma I$ (every term $\operatorname{tr}[MA]\le0$ for $A\preceq0$, $M\succeq0$) and
$+\infty$ otherwise (take $M=tvv^\top$ along an eigenvector with positive eigenvalue); over all symmetric
$M$ it is finite only at $C_{yy}=\gamma I$. So $\Delta M\propto C_{yy}-\gamma I$ is the multiplier of a
covariance constraint (whitening). [verified, the violating case only:
`objective::test_whitening_multiplier_gives_constraint`]

**2.1.4 Where the shift lives [proved].** $\tfrac{\alpha}{2\beta}\|\bar y\|^2=\max_\theta[\theta^\top\bar y-\tfrac\beta{2\alpha}\|\theta\|^2]$,
maximised at $\theta=(\alpha/\beta)\bar y$: the adaptive threshold implements the shift without changing
the input encoding. A real constant input coordinate cannot implement it (it would *add*
$c^2\mathbf 1\mathbf 1^\top$). On a constant-sum code, however, $X^\top v=\mathbf 1$, so
$K_\alpha=X^\top(I-\alpha vv^\top)X$, which is the Gram matrix of the real features $(I-\alpha vv^\top)^{1/2}X$
whenever $\alpha\le1/\|v\|^2$ (= 0.2987 on the ring; the shipped $\alpha=0.2$ qualifies). The bias also works
when $K_\alpha$ is indefinite.

### 2.2 Fast activity: the neuron's f-I curve

For fixed synapses each sample's response solves the strictly convex problem
$$
y=\arg\min_y\ \tfrac12y^\top My-y^\top u+\psi(y),\qquad u=Wx-\theta .
$$
A neural dynamics with the same fixed points is $\dot y=-y+\operatorname{prox}_\psi\big(y-(My-u)\big)$ (an LCA-type
circuit [cited: Rozell et al. 2008]); the reference code does not simulate an ODE. Coordinate descent's
coordinate map is the **f-I curve**, a function of the net drive $q_a=u_a-\sum_{b\ne a}M_{ab}y_b$:

**2.2.1 [proved; verified: `objective::test_coordinate_response_is_argmin`]**

| $\psi$ | response $y_a$ | |
|---|---|---|
| signed | $q_a/M_{aa}$ | linear |
| nonneg | $[q_a]_+/M_{aa}$ | rectified |
| l1 | $\operatorname{sign}(q_a)[\,|q_a|-\lambda]_+/M_{aa}$ | soft threshold |
| nonneg_l1 | $[q_a-\lambda]_+/M_{aa}$ | threshold-linear |

The threshold acts on the drive ($\lambda$, not $M_{aa}\lambda$). The slope on the active branch (the
gain) is $1/M_{aa}$: **the self-weight sets the gain**. At a $p=2$ fixed point $M_{aa}=\langle y_a^2\rangle/\gamma$,
so gain $=\gamma/\langle y_a^2\rangle$: a neuron with more power has lower gain.

Implementation (the engine's contract, `site/data/presets.json` `conventions`): signed inference is a
Cholesky solve; constrained inference is cyclic coordinate descent (reference: with an exact
active-pattern polish) to the residual $r=\max_{a,t}|y-\operatorname{prox}_\psi(y-(My-u))|<10^{-12}$, which is zero
exactly at the optimum [verified: `objective::test_activity_solver_meets_kkt`]; there is a sweep cap, and
dormant units (2.5) are removed before solving, so the residual is then that of the live block.

### 2.3 Slow plasticity: the rules are gradients of the saddle

$$
\Delta W=\eta_W\big(\langle yx^\top\rangle-\beta W\big),\quad
\Delta M=\eta_M\big(\langle yy^\top\rangle-g(M)\big),\quad
\Delta\theta=\eta_\theta\big(\alpha\langle y\rangle-\beta\theta\big),
$$
i.e. descent in $W$ and ascent in $M,\theta$ on $\mathcal L$ (rates absorb positive constants) **[proved]**. $W$
is Hebbian; because the connection is $-M$, the correlation term in $\Delta M$ is anti-Hebbian. "Batch"
uses the moments over all $T$ samples; "online" uses one sample's $yx^\top$, $yy^\top$, $y$ per update (2.5).

**Locality.** $\beta W$, $\gamma M$ and $\gamma I$ are synapse-local. For $p\notin\{1,2\}$, $M^{p-1}$ is a
**matrix power** (it needs the eigendecomposition of $M$): the p-family is not a local rule. An entrywise
power would be local but is a different rule (not studied).

### 2.4 Parameter ↔ objective term (lookup table for the site)

| circuit parameter | where it acts | objective term it is the gradient or multiplier of | effect (tag) |
|---|---|---|---|
| feedforward decay $\beta$ | $\Delta W\propto C_{yx}-\beta W$ | $R(W)=\tfrac\beta2\|W\|^2$; conjugate $-\tfrac1{2\beta}\|C_{yx}\|^2$ | target $(\gamma/\beta)K_\alpha$ at $p=2$ [proved] |
| lateral decay gain $\gamma$ ($p=2$) | $\Delta M\propto C_{yy}-\gamma M$ | $S=\tfrac\gamma4\|M\|^2$; conjugate $\tfrac1{4\gamma}\|C_{yy}\|^2$ | output scale; target $(\gamma/\beta)K_\alpha$ [proved] |
| covariance target $\gamma I$ ($p=1$) | $\Delta M\propto C_{yy}-\gamma I$ | multiplier of $C_{yy}\preceq\gamma I$ (or $=$) | whitening [proved] |
| exponent $p$ | $\Delta M\propto C_{yy}-\gamma M^{p-1}$ | $S_p=\tfrac{\gamma}{2p}\operatorname{tr}M^p$; conjugate $\propto\operatorname{tr}(C_{yy}/\gamma)^{p/(p-1)}$ | signed, unshifted: output variances $\gamma(\sigma/\beta)^{p-1}$ [proved, 4.2.1] |
| similarity shift $\alpha$ | $\Delta\theta\propto\alpha\bar y-\beta\theta$ | $\tfrac{\alpha}{2\beta}\|\bar y\|^2$, i.e. $K\to K_\alpha$ | narrower fields on the ring [measured, 4.3] |
| adaptive threshold $\theta$ | drive $u=Wx-\theta$ | dual variable of the shift term | tracks $(\alpha/\beta)\bar y$ [proved] |
| fixed threshold $\lambda$ | f-I curve offset | $\lambda\langle\|y\|_1\rangle$ or $\lambda\langle\mathbf 1^\top y\rangle$ | sparser, narrower fields; units can fall silent [measured, 4.4-4.5] |
| rectification | $y=[\cdot]_+$ | indicator $\iota_{y\ge0}$ | Grams are completely positive with cp-rank $\le k$ [proved] |
| gain $1/M_{aa}$ | f-I slope (active branch) | self-term of $\tfrac12y^\top My$ | $=\gamma/\langle y_a^2\rangle$ at a $p=2$ fixed point [proved] |
| leak $\varepsilon$ (not shipped) | signed: $y_a=q_a/(M_{aa}+\varepsilon)$ | $\tfrac\varepsilon2\langle\|y\|^2\rangle$; at $p=2$ equivalent to $K_\alpha\to K_\alpha-\beta\varepsilon T I$ | removes self-similarity [proved] |
| activity budget $\|y_t\|^2\le b$ (not shipped) | per-sample multiplier (fast divisive inhibition) | NSM-1 constraint of Sengupta et al. (2018) | not implemented |
| learning rates $\eta_W,\eta_M,\eta_\theta$ | step sizes | none: they set speed and stability, not the fixed point | [proved; 4.2.3-4.2.4] |

### 2.5 Conventions shared with the JS engine

- **Batch step**: $Y=$ infer(current $W,M,\theta$; all $T$ samples), warm-started from the previous step's
  $Y$; then $W,M,\theta$ are updated simultaneously from the moments of $Y$; $M$ is re-symmetrised.
- **Online step**: one sample at a time in a fresh Fisher-Yates order per epoch (mulberry32, stream 3),
  activity solved from rest $y=0$, then the single-sample update; one epoch = $T$ updates.
- **Positive definiteness.** $p=2$: $M_{n+1}=(1-\eta_M\gamma)M_n+\eta_MC_{yy}\succ0$ if $\eta_M\gamma<1$ and
  $M_0\succ0$ [proved]. $p<2$ (incl. whitening): not automatic; a large step can make $M$ indefinite. The
  code stops with `M_not_pd`; the shipped rates avoid it [measured].
- **Dormant units.** At $p=2$, a unit silent on every sample has $\Delta W_a=-\eta_W\beta W_a$,
  $\Delta M_{a\cdot}=-\eta_M\gamma M_{a\cdot}$, $\Delta\theta_a=-\eta_\theta\beta\theta_a$: its weights shrink geometrically
  with their shape intact, so in exact arithmetic it could revive [proved; at $p=1$ the diagonal instead
  loses $\eta_M\gamma$ per step, and for other $p$ the matrix power couples entries]. The code freezes units
  with $M_{aa}\le10^{-12}\max_bM_{bb}$ at $y=0$ (constrained $\psi$; a deliberate convention).
- With $\alpha=0$ the threshold rule makes any stale $\theta$ decay to 0 (after a warm start from a shifted
  state), and the learning residual then counts $\|\beta\theta\|/\|\beta W\|$.

---

## 3. Neuron versus algorithm (plan section 3)

### 3.1 The factor-space gradient is the circuit's drive with ideal synapses

**[proved for $p>1$; verified: `objective::test_factor_gradient_is_drive_at_optimal_synapses`]**
$$
G_t:=T\,\frac{\partial J_{\rm smooth}}{\partial y_t}=M_*(Y)\,y_t-W_*(Y)\,x_t+\theta_*(Y),\qquad M_*=(C_{yy}/\gamma)^{1/(p-1)} .
$$
Proximal gradient on $J$ in factor space, $y_t\leftarrow\operatorname{prox}_{s\psi}(y_t-s\,G_t)$, is "the circuit with
infinitely fast synapses and one activity step per sweep"; the circuit is the opposite limit (fast
activity, slow synapses). One iterate step uses all $T$ samples. For $p=1$ the iterate is a gradient step
on $-\tfrac1{2\beta}(\|C_{yx}\|^2-\alpha\|\bar y\|^2)$ followed by the polar projection onto $C_{yy}=\gamma I$ (needs
full row rank): it solves the signed **equality**-constrained whitening problem. Taking the
supremum over $M\succeq0$ in the saddle yields the inequality version $C_{yy}\preceq\gamma I$ (the circuit's own
multiplier update is unprojected and stops if $M$ loses positive definiteness, so it need not attain that
optimum); the two problems coincide on the unshifted positive modes (which saturate), but can differ with a
shift (scalar $x=1$, $\alpha=2$: the inequality optimum is
$y=0$, equality forces $|y|=\sqrt\gamma$). The iterate reaches the p-family spectrum of 4.2.1 on the Gaussian set [verified:
`objective::test_factor_space_iterate_reaches_p_family_spectrum`,
`objective::test_whitening_iterate_with_shift_decreases_objective`]. It also has fixed points with no
circuit counterpart, e.g. $Y=0$ (singular $M_*$).

### 3.2 Exact identity: the batch circuit is a preconditioned factorization algorithm

Conditions: batch mode, exact inference, **matched effective decays** $a:=\eta_W\beta=\eta_M\gamma$ with
$\eta_\theta=\eta_W$, $p=2$, $0\le a<1$. Let $G(Y)=T\,\partial J_{\rm smooth}/\partial Y=\tfrac1\gamma C_{yy}Y-\tfrac1\beta(C_{yx}X-\alpha\bar y\mathbf 1^\top)$
and $H_n=W_nX-\theta_n\mathbf 1^\top-M_nY_n$ (column $t$ is the subgradient selected at $y_{nt}$).

**3.2.1 [proved; verified: `identity::test_constrained_identity_with_memory` (unit gains),
`identity::test_identity_with_matched_effective_decays` ($\beta=2$, $\gamma=1$)]** For every $\psi$,
$$
M_{n+1}(Y_{n+1}-Y_n)+a\,G(Y_n)+H_{n+1}-(1-a)H_n=0,\qquad M_{n+1}=(1-a)M_n+\eta_M\,C_{yy}(Y_n).
$$
Derivation: the simultaneous updates give $u_{n+1}=(1-a)u_n+\eta_W(C_{yx}x-\alpha\bar y)$ column by column;
substitute the KKT condition $u_n=M_ny_n+h_n$ and $M_{n+1}y_n=(1-a)M_ny_n+\eta_MC_{yy}y_n$ to get
$u_{n+1}=M_{n+1}y_n-aG_n+(1-a)h_n$, then use $u_{n+1}=M_{n+1}y_{n+1}+h_{n+1}$. With mismatched decays the
same formula fails (second case of the second test); the extra term involves $M_nY_n$.

**3.2.2 Signed outputs [proved; verified: `identity::test_signed_circuit_is_ema_preconditioned_gradient_descent`,
`identity::test_signed_shifted_identity`].** $H\equiv0$, so with unit gains ($a=\eta$)
$$
\boxed{Y_{n+1}=Y_n-\eta\,M_{n+1}^{-1}\,G(Y_n),\qquad M_{n+1}=(1-\eta)M_n+\eta\,C_{yy}(Y_n)}
$$
exactly, for $\eta\in[0,1)$ (machine precision over 120-150 steps, $\eta$ up to 0.4). **The lateral weights
are a running average of the output covariance used as a preconditioner; the feedforward weights are not
needed on the training set.** (The resemblance to EMA-second-moment optimisers such as Adam or Shampoo is
[heuristic].)

**3.2.3 Constrained outputs [proved].** The circuit's step is
$y_{n+1}=\arg\min\tfrac12y^\top M_{n+1}y-y^\top(M_{n+1}y_n-aG_n)+a\psi(y)+(1-a)\big(\psi(y)-h_n^\top y\big)$. The last
term is nonnegative (subgradient inequality, with $\psi(y_n)=h_n^\top y_n$ for these positively homogeneous
$\psi$) and zero on the face of $\psi$ containing $y_n$: a **hysteresis** that makes silent units switch on
from a slowly moving drive rather than the instantaneous gradient. Dropping it gives the "EMA" proximal
iterate (`nmf/iterate.py`, precond `ema`; the code implements the unit-gain case, $\beta=\gamma=1$, $a=\eta$,
and `ema_memory` reproduces the circuit exactly in that case). Measured effect on the ring (seed 3, 300 steps, $\eta=0.2$):
max code difference 15-34%, final objective within $1.1\times10^{-3}$ relative
[measured: `lab/results/identity_memory.json`]; mean Gram misfit below 2.23% over the correspondence runs
[measured: `lab/results/correspondence.json`].

### 3.3 Online epoch ↔ batch step

**[heuristic]** With activities frozen over an epoch and $\beta=1$ (shipped), $T$ online updates give
$W_T=(1-\eta_o)^TW_0+\eta_o\sum_j(1-\eta_o)^{T-j}A_{\pi_j}$ (with $A_t$ the sample statistics in visiting order
$\pi$): in expectation over the order, one batch step with $\eta_b=1-(1-\eta_o)^T$ (for general $\beta$,
$\eta_b=[1-(1-\eta_o\beta)^T]/\beta$).
**[measured: `lab/results/correspondence.json`, `ovb-*`; verified at one rate:
`dynamics::test_online_epoch_matches_batch_step_small_rate`]** Protocol: one fit of $\eta_b=c(1-(1-\eta_o)^T)$
per rate on seed 0, scored on seeds 1-2, 31 checkpoints (epochs = batch steps), misfit = mean of
$\|Y_o^\top Y_o-Y_b^\top Y_b\|_F$ divided by the online run's final Gram norm. Results: $\eta_o=0.002$ (ring
shifted nonneg): $c=1.02$, held-out mean misfit 0.7-0.9% (max 3-4%). $\eta_o=0.005$-$0.01$: $c=0.86$-$1.07$
(fitted $\eta_b=0.67$-$0.75$), held-out mean misfit 1.1-7.9%, max up to 87% on one seed (a large transient
difference; its cause was not tested).

**Online endpoint [measured: presets.json `expected.online`; verified:
`dynamics::test_online_reaches_batch_optimum` (objective and live count only)].** At the shipped constant
rates ($\eta_o=0.01$ ring, 0.005 predictive; 300 / 200 epochs; seeds 0-2) the online circuit ends within
$5\times10^{-4}$ (relative) of the batch reference objective of the same seed; on the tiling states the live
count, median width (±2° grid) and spacing (CV ≤ 0.006) agree. Gaussian set ($\eta_o=0.002$, 100 epochs,
seeds 0-2; componentwise max relative error of the output spectrum / relative objective error;
at $p=1$ the objective is the smooth part only): $p=1$ 4.0-6.2% / 0.2-1.7%; $p=2$ 4.7-7.1% / 0.1-0.4%;
$p=3$ 5.5-23.7% / 0.5-3.2%. With a constant rate the weights fluctuate around the fixed point. **Say
"online" on the site only with these qualifiers.**

### 3.4 The plain factorization iterate: fitted step size

Plain proximal gradient on $J$ (no preconditioner), step $s=c\eta$, $c$ fitted on seed 0 at the given $\eta$,
scored on seeds 1-4 and on $\eta/2$, $2\eta$; 41 checkpoints; misfit = mean Gram distance divided by the
circuit's final Gram norm [measured: `lab/results/correspondence.json`; verified for two configurations
with shorter horizons: `dynamics::test_plain_iterate_fit_gauss`, `dynamics::test_plain_iterate_fit_ring_tiling`].
Seven comparison configurations, all at $\rho=1$ (the Gaussian one is not the shipped $\rho=2$ preset):

| configuration (circuit $\eta$) | fitted $c$ | $1/\mu$ range, $M$ at the fixed point | designated misfit (mean / max) | held-out seeds (mean) | $\eta/2$, $2\eta$ (mean) |
|---|---|---|---|---|---|
| gauss signed $p=2$ (0.05) | 2.19 | 0.33-1.25 | 2.4% / 42% | 0.9-1.8% | 4.8%, 0.9% |
| ring signed (0.05) | 4.18 | 3.3-38 | 9.0% / 30% | 9.2-10.6% | 11.5%, 6.7% |
| ring shifted signed (0.05) | 4.79 | 4.5-38 | 10% / 30% | 9.9-12% | 12.6%, 7.4% |
| ring nonneg (0.3) | 12.5 | 3.3-43 | 0.6% / 3.5% | 0.6-4.5% | 1.3%, **93%: the iterate collapses to $Y=0$ at step 102** |
| ring shifted nonneg (0.3) | 14.0 | 5.1-26 | 0.6% / 6.1% | 0.8-1.3% | 2.2%, **39%** |
| ring signed sparse l1 (0.2) | 9.5 | 3.4-43 | 4.3% / 5.3% | 2.1-6.7% | 4.6%, 4.7% |
| predictive nonneg (0.3) | 8.2 | 3.5-28 | 0.2% / 4.2% | 0.1-0.6% | 0.4%, **34%** |

Reading: $s=c\eta$ is not a universal identity. The fitted $c$ stands in for the preconditioner $M^{-1}$
that the circuit applies and plain gradient descent does not (compare with the $1/\mu$ range); it differs
by a factor ~6 between configurations, fits worst where the retained spectrum is spread (ring signed,
~10%), and breaks down at $2\eta$ for three configurations. The EMA iterate of 3.2 needs no fit: exact for
signed, mean misfit < 2.23% for constrained. No fit exists for the sparse nonneg states, the p-family or
whitening.

### 3.5 Protocol per preset (for the side-by-side figure)

| item | specification |
|---|---|
| iterate initialisation | $Y_0$ = the circuit's initial code infer$(W_0,M_0,\theta_0;X)$. EMA iterate also takes $P_0=M_0$; the exact (memory) iterate also takes $H_0=W_0X-\theta_0\mathbf 1^\top-M_0Y_0$ |
| what each side sees per step | circuit batch: all $T$ samples' moments; circuit online: one sample (one epoch = $T$ samples); iterate: all $T$ samples |
| x-axis | batch steps = online epochs = iterate steps |
| shared readouts | $J(Y)$ (smooth part plus $\langle\psi\rangle$; at $p=1$ show $\|C_{yy}-\gamma I\|_F$ separately); Gram error $\|(\gamma/\beta)K_\alpha-Y^\top Y\|_F/\|(\gamma/\beta)K_\alpha\|_F$. Residuals differ by side and must be labelled: circuit = learning residual (`learn_residual`); iterate = $\max|Y_{n+1}-Y_n|/s$ |
| analytic column | 3.2 (exact, matched decays, $p=2$); 3.1 (gradient = drive at $W_*,M_*,\theta_*$); table 2.4 |
| fitted column | plain step $s=c\eta$ (3.4); online $\eta_b=c(1-(1-\eta_o)^T)$ (3.3); protocols as stated there |
| supported states | the seven configurations of 3.4 (and the online ones of 3.3); others have no measured correspondence |

---

## 4. The zoo

Shipped parameters are in `site/data/presets.json`; numbers below quote its `expected` blocks (seeds 0-4
batch, 0-2 online, run `20261126-202700-presets5`) unless another file is named. Each entry is the saddle
of 2.1 with one choice per dial ($\beta=\gamma=1$; rules per sample, batch uses the means):

| entry | reduced objective $J(Y)$ | activity | $\Delta W\propto$ | $\Delta M\propto$ | $\Delta\theta\propto$ | stability / timescale |
|---|---|---|---|---|---|---|
| PCA subspace | $\frac1{4T^2}\|K-Y^\top Y\|^2$ | $y=M^{-1}Wx$ | $yx^\top-W$ | $yy^\top-M$ | – | $\rho>\rho^*(2)$, always $<1$ (4.2.3) |
| whitening | $-\frac12\|C_{yx}\|^2$ s.t. $C_{yy}=\gamma I$ | $y=M^{-1}Wx$ | $yx^\top-W$ | $yy^\top-\gamma I$ | – | $\rho>\rho^*(1)$, can exceed 1; $\eta$ limited by $\sigma_{\min}$ |
| p-family | 2.1.1 with $\psi=0$ | $y=M^{-1}Wx$ | $yx^\top-\beta W$ | $yy^\top-\gamma M^{p-1}$ (nonlocal) | – | $\rho>\rho^*(p)$ |
| tiling | $\frac1{4T^2}\|K_\alpha-Y^\top Y\|^2$, $Y\ge0$ | $[q_a]_+/M_{aa}$ | $yx^\top-W$ | $yy^\top-M$ | $\alpha y-\theta$ | no theorem; measured (4.3) |
| signed sparse | $+\lambda\langle\|y\|_1\rangle$ | soft threshold | $yx^\top-W$ | $yy^\top-M$ | – (shipped $\alpha=0$) | measured; units can fall silent (4.4) |
| nonneg sparse | $+\lambda\langle\mathbf 1^\top y\rangle$, $Y\ge0$ | $[q_a-\lambda]_+/M_{aa}$ | $yx^\top-W$ | $yy^\top-M$ | $\alpha y-\theta$ | warm start chosen (4.5) |
| predictive | $\frac1{4T^2}\|cGG^\top-Y^\top Y\|^2$, $Y\ge0$; inputs $\tilde x=Bp$ rescaled to $\langle\|\tilde x\|^2\rangle=1$ (fixes $c$) | $[q_a]_+/M_{aa}$ | $y\tilde x^\top-W$ | $yy^\top-M$ | – | measured (4.7) |

### 4.1 PCA subspace (signed, $p=2$, $\alpha=0$)

- **[proved; verified: `spectrum::test_learned_spectrum_matches_prediction`]** The principal fixed points
  have $F=M^{-1}W$ with orthonormal rows spanning the top-$k$ eigenspace of $C$, $\operatorname{eig}(M)=\sigma_{1..k}$,
  output variances $\sigma_{1..k}$, $WW^\top=M^2$. Individual neurons are an **arbitrary rotation** $Q\in O(k)$
  of the principal coordinates: the objective is invariant under $Y\to QY$.
- Ring [measured: `ring.geometric.signed.decay`]: $k=7$ spans the constant mode and harmonics 1-3; each
  neuron is a seed-dependent mixture with several sign lobes over the whole ring; the output spectrum
  equals the input's top 7 eigenvalues for all seeds. $\rho^*=0.83<\rho=1$; residual $10^{-4}$ after 227-230
  steps at $\eta=0.05$.

### 4.2 Whitening and the p-family (signed)

**4.2.1 Spectrum [proved; verified on the Gaussian set: `spectrum::test_learned_spectrum_matches_prediction`;
local check of the principal block: `spectrum::test_p_family_minimises_reduced_objective`].** With $\psi=0$,
$\alpha=0$, $k\le d$ and $\sigma_k>\sigma_{k+1}>0$, every global minimiser of $J$ has filter row space equal to the
top-$k$ eigenspace of $C$ and output variances
$$
\boxed{s_i=\gamma\,(\sigma_i/\beta)^{p-1},\qquad i=1..k}
$$
(up to an output rotation $Q$). Derivation ($p>1$): write $Y=EX$ (components outside the row space of $X$
only raise $C_{yy}$; if $C$ is singular, $E$ is not unique, and "filters" means the canonical $YX^+$); for fixed output variances the trace inequality aligns the filters with the leading
eigenvectors; the objective separates into $-\tfrac{s\sigma}{2\beta}+\tfrac{\gamma(p-1)}{2p}(s/\gamma)^{p/(p-1)}$ per mode,
strictly convex in $s$, minimised at $(s/\gamma)^{1/(p-1)}=\sigma/\beta$. At $p=1$: maximise the captured variance
$\tfrac1{2\beta}\sum_is_i\sigma_i$ subject to $s_i\le\gamma$, which saturates $s_i=\gamma$ on every retained mode
with $\sigma_i>0$. With unit gains this is the outline's $s=\lambda^{p-1}$ (**the GPT claim holds**, $\lambda$ the
uncentred input variance): $p=2$ projection, $p\to1^+$ whitening, $p>2$ sharpening
($s_i/s_j=(\sigma_i/\sigma_j)^{p-1}$).

**4.2.2 Fixed points of the circuit [proved; verified: same test].** With $y=M^{-1}Wx$, the stationarity
conditions $FC=\beta MF$, $FCF^\top=\gamma M^{p-1}$ imply: $F$ has full row rank, its rows span an invariant
subspace of $C$ ($k$ eigendirections with positive eigenvalues); $\operatorname{eig}(M)=\sigma_i/\beta$ **for every $p$**;
$WW^\top=(\gamma/\beta)M^p$. Every choice of $k$ positive eigendirections gives a fixed point; only the
principal one can be stable. $p=1$ is handled exactly with $g=\gamma I$; $M^{p-1}\to I$ as $p\to1^+$ for $M\succ0$,
and the validated grid $p\in\{1,1.25,\dots,3\}$ shows the spectrum moving continuously.

**4.2.3 Stability [proved; verified on the Gaussian set: `spectrum::test_stability_threshold`,
`spectrum::test_non_principal_fixed_point_unstable`, `spectrum::test_psc_translation`; on the ring at
$p=3$: `dynamics::test_ring_p3_needs_rho_above_threshold`].** For the continuous-time flow
$\dot W=C_{yx}-\beta W$, $\dot M=\rho(C_{yy}-\gamma M^{p-1})$ with exact inference, $M\succ0$, positive retained
eigenvalues and $\sigma_k>\sigma_{k+1}$:
1. a fixed point on a non-principal eigenspace has a growing mode $\beta(\sigma_\ell/\sigma_i-1)>0$;
2. at the principal fixed point, apart from the $k(k-1)/2$ neutral rotation modes, linear stability holds iff
$$
\boxed{\rho=\frac{\eta_M}{\eta_W}>\rho^*=\max_{i<j\le k}\frac{\beta^{p-1}(\sigma_i-\sigma_j)^2}{\gamma(\sigma_i^p+\sigma_j^p)}}
$$
(the empty maximum, $k=1$, is 0; equal eigenvalues contribute 0 and are handled by the divided-difference
limit in appendix A). At $p=2$ and $p=1$ this is Pehlevan-Sengupta-Chklovskii Theorems 1-2 with
$\rho=1/(2\tau)$ (their $\dot W=2(C_{yx}-W)$, $\tau\dot M=\dots$). Consequences: at $p=2$ with unit gains $\rho^*<1$
always; otherwise $\rho^*$ can exceed 1. Gaussian set: $\rho^*$ = 1.27 ($p=1$), 0.82 (1.5), 0.50 (2), 0.18 (3);
equal rates at $p=1$ fail [verified: `spectrum::test_whitening_equal_rates_fails_on_spread_spectrum`; replay
`gauss.signed.whiten_rho1`]. Ring ($k=7$): 0.23 ($p=1$), 0.44 (1.5), 0.83 (2), **5.42 ($p=3$)**: the 40 ring
$p=3$ runs at $\rho\in\{1,2\}$ that failed (`lab/results/ring_k7_scan.json`, S-p3.0) were below the threshold,
and at $\rho=8$ the ring converges (shipped `ring.geometric.signed.p3`, 802-872 steps to $10^{-4}$). This is a
local result, not a global convergence theorem.

**4.2.4 Discrete step size [measured: `lab/results/discrete_stability.json`; verified for five states:
`dynamics::test_shipped_rates_inside_discrete_stability`, `dynamics::test_ring_whitening_large_rate_fails`].**
The batch update is an Euler step of the flow; at the fixed point its linearisation has transverse
spectral radius below one (asymptotic linear stability, not one-step contraction in every norm) iff
$\eta_W<\min_\lambda-2\operatorname{Re}\lambda/|\lambda|^2$ over the non-neutral Jacobian eigenvalues.
Whitening is stiff when the retained spectrum is spread (the fast rate scales like $1/\sigma_{\min}$). Ring:
bound 0.026 at $p=1$ (shipped 0.005; from random starts 0.01 converged in 4/5 seeds, 0.02 in 0/5,
`lab/results/ring_k7_scan.json` S-p1.0), 0.14 at $p=1.5$ (shipped 0.05), 1.0 at $p=2$, 0.10 at $p=3$, $\rho=8$
(shipped 0.02). Gaussian set ($\rho=2$): 0.55 ($p=1$) down to 0.072 ($p=3$); shipped 0.05.

**4.2.5 What the site may say.** "Changing only the lateral rule from decay ($yy^\top-M$) to a target
($yy^\top-I$) keeps the subspace and flattens the output spectrum; the p-family interpolates with
$s=\sigma^{p-1}$, and the ratio of the two learning rates must exceed $\rho^*$." Do not call the p-family local.

### 4.3 Nonnegative similarity matching and tiling on the ring

- Objective $\min_{Y\ge0}\|K_\alpha-Y^\top Y\|_F^2$ ($p=2$, $\beta=\gamma=1$), rectifying f-I curve, threshold $\theta$.
- **[proved]** The Gram is completely positive with cp-rank $\le k$. Arbitrary output rotations are no
  longer a symmetry of the feasible set (the only orthogonal maps preserving the whole nonnegative orthant
  are permutations); particular factorizations can still be non-unique (a strictly positive $Y$ survives
  small rotations). Orthogonal nonnegative rows have disjoint supports.
- **[cited: Sengupta et al. 2018, Prop. 1]** For NSM-1 (per-sample budget) optimal fields satisfy
  $[K_\alpha f_a]_+=\Lambda f_a$ with $\Lambda$ a nonnegative diagonal matrix of per-sample multipliers. No closed form
  is claimed here for our quartic objective.
- Fields [measured: presets.json; seeds 0-4; $k=7$; support = number of stimuli with $|y|>10^{-6}\max|y_a|$,
  times 3°, not a contiguous arc or FWHM]:

| state | $\alpha$, $\lambda$ | live | spacing CV | support (median) | major lobes |
|---|---|---|---|---|---|
| `ring.geometric.nonneg.decay` | 0, 0 | 7/7 | ≤ 2.3e-4 | 255-258° | 1 (plus ripples below 5% of peak) |
| `ring.shifted.nonneg.decay` | 0.2, 0 | 7/7 | ≤ 3.0e-4 | 120° | 1 |
| α sweep (`lab/results/ring_k7_scan.json`, N-*) | 0.1 / 0.2 / 0.3 | 7/7 | ≤ 1e-3 | 135° / 120° / 108° | 1 |

  The five seeds' objectives agree to about $10^{-8}$ relative (one shifted reference seed stopped at the
  step cap with residual $1.1\times10^{-6}$); the tiling is evenly spaced and its position on the ring is
  seed-dependent [measured]. The shift narrows the fields: distant pairs get negative target similarity,
  and nonnegative tiles come closest to it by not overlapping (zero is the nearest feasible value)
  [heuristic].
- **Caveat [measured: `lab/results/ring_k9_scan.json`]**: with $k=9$ at $\alpha=0$ four seeds reach the
  same objective to 6 digits with spacing CV 0.10-0.17 and support ≈ 260°, still drifting after 20000
  steps. "Positivity alone tiles evenly" is not general; we ship $k=7$.
- Gram error 0.37 at $\alpha=0.2$: a nonnegative rank-7 Gram cannot match the negative entries of $K_\alpha$.
- Convergence [measured]: $\eta=0.3$, $\rho=1$: residual $10^{-4}$ after 370-608 steps ($\alpha=0$), 171-200
  ($\alpha=0.2$). With $\rho=0.5$ units fell silent in every run (`lab/results/ring_k9_scan.json`, `*-r0.5`). The
  earlier pilot's $\kappa$-objective is a different model and is not inherited.

### 4.4 Signed sparse (l1)

- Objective $\tfrac1{4T^2}\|K-Y^\top Y\|_F^2+\lambda\langle\|y\|_1\rangle$; soft-threshold f-I curve.
- Shipped $\lambda=0.002$, $\alpha=0$, random start $w_{\rm scale}=0.5$, $\eta=0.2$ [measured,
  `ring.geometric.l1.decay`]: **single bumps of either sign** (flipping $y_a$, $W_{a\cdot}$ and the off-diagonal
  $M_{a\cdot}$ is a symmetry); fraction of negative responses 0-0.72 across seeds. 7 live units in 4/5 seeds,
  **6 in one** (objective $-0.049206$ vs $-0.049213$). Support 213° (258° in the 6-unit seed), spacing CV
  ≤ 1e-4, residual $10^{-4}$ after 936-2099 steps. Larger $\lambda$: 5-6 live at 0.005, 5-6 at 0.01
  (`lab/results/ring_k7_scan.json`, L-*).
- Heuristic reading: the l1 penalty selects localized combinations of the harmonics among the rotations
  of 4.1, and can make it cheaper to drop a unit than to share power.
- With the shift ($\alpha=0.2$) l1 gives seed-dependent solutions: not shipped (section 8).

### 4.5 Nonnegative sparse (nonneg_l1)

- Objective $\tfrac1{4T^2}\|K_\alpha-Y^\top Y\|^2+\lambda\langle\mathbf 1^\top y\rangle$, $Y\ge0$; effective threshold $\lambda+\theta_a$.
- **Warm start is a choice of solution [measured: `lab/results/ring_k7_scan.json`, NL-warm-* vs NL-rand-*].**
  From the converged dense tiling all 5 seeds keep 7 units. From random starts ($w_{\rm scale}=0.5$) most seeds
  end with 5-6 units, and **some** of these reach a lower objective: at $\alpha=0$, $\lambda=0.005$, warm
  $J=-0.044972$ (7 units) vs random $-0.045238$ (6 units, 4/5 seeds; the fifth, 5 units, $-0.044910$, is
  worse); at the shipped shifted setting ($\alpha=0.2$, $\lambda=0.01$) warm $-0.016592$ (7) vs random
  $-0.016592$ (7, one seed), $-0.016678$ (6, one seed, lower) and $-0.016165$ (5 units, three seeds, higher).
  We warm-start (from the dense state at its browser criterion) to retain all seven units reproducibly;
  this is a choice of solution, not evidence for a global optimum.
- Widths [measured]: $\alpha=0$: 255° → 156° ($\lambda=0.005$, shipped), 147° (0.01), 132° (0.02);
  $\alpha=0.2$: 120° → 117° (0.005), 111° (0.01, shipped), 102° (0.02). Spacing CV ≤ 1e-3 at the shipped
  settings (≤ 1.5e-3 at $\lambda=0.02$). Residual $10^{-4}$ after 19-26 steps from the warm start at the shipped
  settings (20-60 over the sweep).

### 4.6 The 2×2 on the ring ($k=7$, $\alpha=0$, decay)

| | dense | sparse |
|---|---|---|
| signed | harmonics 0-3 in an arbitrary rotation; whole-ring support | single bumps of arbitrary sign, 213°; may lose a unit |
| nonneg | 7 even bumps, 255° | 7 even bumps, 156° (warm start; fewer, lower-objective units from random starts) |

Limits: positivity gives localized fields here because the code's similarity is already local ($K=0.115$
at 90°); the cos/sin ring (Sengupta's $d=2$ case), whose unshifted similarity is negative beyond 90°, is not
shipped. Positivity alone did not give an even tiling at $k=9$ (4.3).

### 4.7 Predictive similarity (plan section 6): fixed predictive features

**4.7.1 Construction (Zenari et al. 2026, Eqs. 5-8) [proved; verified:
`objective::test_predictive_features_factorise_GG`].** With $P,F\in\mathbb R^{n\times T}$ the past and future
increments and same-batch, uncentred, invertible moments $C_{pp}=PP^\top/T$ etc. (no ridge),
$G=P^\top C_{pp}^{-1}C_{pf}C_{ff}^{-1}F$ is generally nonsymmetric, and since $FF^\top=TC_{ff}$,
$$
GG^\top=T\,(BP)^\top(BP),\qquad B=C_{ff}^{-1/2}C_{fp}C_{pp}^{-1}.
$$
So the ordinary nonnegative circuit fed the **fixed** features $\tilde x_t=Bp_t$ fits $GG^\top$ up to scale (the
site rescales inputs to $\langle\|\tilde x\|^2\rangle=1$). Before rescaling, the eigenvalues of $\langle\tilde x\tilde x^\top\rangle$ are
the squared canonical correlations. $B$ needs $C_{pp}^{-1}$ and $C_{ff}^{-1/2}$: **this is where the nonlocal
statistics live; it is computed offline.** The site's version is a demonstration with fixed predictive
features, not the paper's learning rule. A nonnegative factorization of $GG^\top$ need not be exact.

**4.7.2 The toy [measured: presets.json; `lab/results/predictive_controls.json`].** Canonical
correlations 0.966, 0.959 (the rotation) and 0.29, 0.26, 0.16, 0.07, 0.06, 0.03 (spurious, finite $T$). In the
raw increments the nuisance dims carry 97.9% of the variance. Nonnegative circuit, $k=6$, $\alpha=0$, $\eta=0.3$.
Phase lock = each unit's mean resultant over the rotation phase. Decode error = an **in-sample** population
vector (unit centres fitted on the same phase labels, scored on samples with some activity); 90° is the
benchmark for independent uniform angles.

| input similarity | phase lock | decode error |
|---|---|---|
| predictive $GG^\top$ (`rotation.predictive.nonneg.decay`, seeds 0-4) | 0.876-0.877 (0.88 on a second data seed) | 2.9° |
| control: pairing shuffled (`rotation.shuffled.nonneg.decay`, shuffle 0) | 0.57 | 48-50° |
| control: same, 8 shuffles × 2 data seeds | 0.27-0.59 (median 0.44-0.48) | 39-73° |
| control: raw increments $P^\top P$ (`rotation.increments.nonneg.decay`) | 0.04-0.06 | 84-86° |

Reading [heuristic]: each predictive unit covers an arc of the rotation phase, i.e. increments with a shared
predictive direction; geometry alone tiles the high-variance nuisance directions instead. The shuffled
control loses most but not all of the effect [verified for the phase-lock interval, two shuffles:
`dynamics::test_shuffled_control_is_weaker_but_not_chance`]; our untested explanation is that whitening
equalises signal and nuisance and a random coherence matrix still passes some ring structure. Show the
control's spread, not only shuffle 0.
- Signed factors of $GG^\top$, $k=2$ (`rotation.predictive.signed.decay`): $R^2$ of a cos/sin fit to the phase
  0.96 [measured].
- Online ($\eta_o=0.005$, 200 epochs): phase lock 0.875-0.876 [measured].

---

## 5. Stability and timescales: shipped states

Steps = exact first step with learning residual below $10^{-4}$, seeds 0-4 (presets.json
`expected.steps_to_1e-04`); bounds from `lab/results/discrete_stability.json`.

| state | $k$ | $\eta_W$ | $\rho$ | $\rho^*$ | local $\eta$ bound | steps to $10^{-4}$ |
|---|---|---|---|---|---|---|
| ring geometric signed decay | 7 | 0.05 | 1 | 0.83 | 1.0 | 227-230 |
| ring geometric signed whiten | 7 | 0.005 | 1 | 0.23 | 0.026 | 1927-1963 |
| ring geometric signed p=1.5 | 7 | 0.05 | 1 | 0.44 | 0.14 | 212-215 |
| ring geometric signed p=3 | 7 | 0.02 | 8 | 5.42 | 0.10 | 802-872 |
| ring shifted signed decay | 7 | 0.05 | 1 | – | – | 231-234 |
| ring geometric nonneg | 7 | 0.3 | 1 | – | – | 370-608 |
| ring shifted nonneg | 7 | 0.3 | 1 | – | – | 171-200 |
| ring geometric l1 | 7 | 0.2 | 1 | – | – | 936-2099 |
| ring nonneg_l1, geometric / shifted (after the warm start) | 7 | 0.2 | 1 | – | – | 26 / 19-24 |
| predictive nonneg | 6 | 0.3 | 1 | – | – | 441-1823 |
| predictive shuffled / raw increments (controls) | 6 | 0.3 | 1 | – | – | 446-1182 / 614-865 |
| predictive signed | 2 | 0.05 | 1 | ≈0 | 1.0 | 213-226 |
| gauss p ∈ {1, 1.25, …, 3} | 4 | 0.05 | 2 | 1.27 … 0.18 | 0.55 … 0.072 | 211-346 |

Fast timescale: exact inference per batch step (warm-started), not a simulated ODE.

---

## 6. Map to the page's sections

Since the rebuild of 2026-11-27 (after tag `v2-short`) the page puts matrix factorization first: three parts and a
reference shelf, no section numbers. "Plan section N" in the headings of this file is the numbering of the long
page (tag `v1-long`). What each round removed, and where its claim lives here, is listed in `docs/DEPRECATED.md`.

- Part I, the template (no neurons). `why` (static field guide; added 2026-11-28): no claim of the page rests on
  it; its uses are cited in its figure's Details (`why-sources`), its pictures are schematic (`lab/why_figures.py`),
  and "factorization is a very general ability" is stated as the authors' reading (heuristic). `intro`: 0.1 (the template figure, a bars toy factorized exactly), 0.7 and
  0.8 (the gallery of five reference methods: PCA, k-means, NMF, nonnegative ICA, CCA; the unmixing row also
  12.4), dropdown `intro-deriv-glrm` 0.1, 0.7, 0.8. `alternate`: 0.2 (Lloyd's algorithm with the conventions of
  0.2.3; dropdown `alternate-deriv-als`), 0.6 (where inference and learning are named).
- Part II, the circuit. `hero` (the stepped interactive; it absorbed `rankone`): 0.3 (the inference problem and
  what the synapses hold; the decoder of 0.3.3 in `hero-deriv-ls`), 2.1-2.3, 0.4 and 2.1.2 (step "What it fits",
  `hero-deriv-tiles`), 4 and 9 (the "All" step, which holds every preset). `dials` (it replaced `homeo`, `nonlin`
  and `similarity`; three static comparisons and one dropdown): dial 1 2.1.1-2.1.3, 2.3, 4.2.1-4.2.4; dial 2 2.2,
  4.1, 4.3-4.6; dial 3 2.1.4, 4.3, 0.4. The predictive features of 4.7 are no longer argued on the page; their
  presets load in the hero's "All" step.
- Part III, recipes and readings. `cookbook` (it replaced `zoo`): 12.1-12.5, one card each, with 8.12-8.17 for
  what failed; its dropdown also cites 0.1, 4.1 and, for the dynamics card (`cookbook-deriv-dynamics`), 4.7.1 and
  0.8.3. `versus`: 2.4 and 3.1-3.2 (the correspondence table, now eight rows, and the exact identity); of 3.4 the
  linear ring fit is a step of the pair figure and the rectified one a number in its Details; 3.3 is not on the
  page. `readout`: 7.2 (the tiling figure, stepped), 7.1 and 7.3-7.5 in the dropdown (`readout-fig-signed` was
  removed). `close` (static): 12.4 (21 of 25 runs), 0.5 (settling and 0.5.3), 12.6 (one clause).
- Reference. `more`: 11 and the citations of section 0; its trust note points to 8.
- Not to claim: 8, and the wording of 0.9.

---

## 7. Reading the weights from $W$ and $M$ (plan section 7)

Every readout lists its inputs. "The code" means the stimulus encoding (the ring's preferred angles $\phi_i$
and constant-sum vector $v$), not the data distribution. Gains $\beta,\gamma$ and the exponent $p$ are rule
parameters: a readout that uses them assumes them known.

### 7.1 Exact readouts, signed linear circuit ($\alpha=0$)

At any fixed point of the $W$ rule with exact inference, whatever the lateral rule [proved; verified:
`readout_signed::test_exact_readouts`]. Algebra: $C_{yx}=FC=\beta W$ with $F=M^{-1}W$, so $WC=\beta MW$ and
$C_{yy}=C_{yx}F^\top=\beta WW^\top M^{-1}$.
- filters $F=M^{-1}W$ ($y=Fx$; any state);
- output covariance $C_{yy}=\beta\,WW^\top M^{-1}$ (needs $\beta$);
- $WW^\top$ and $M$ commute (symmetry of $C_{yy}$): a nonzero commutator certifies "not a fixed point";
- the input covariance on the learned row space: $P_WCP_W=\beta\,W^\top(WW^\top)^{-1}MW$ (full row rank; needs
  $\beta$); at the principal fixed point this is the top-$k$ block of $C$, and $\operatorname{eig}(M)=\sigma_i/\beta$:
  **$M$'s spectrum reads out the retained input variances, for every $p$**.

### 7.2 Exact readouts, constrained activities

**What a $W$ row is [proved].** $W_{a\cdot}=\langle y_ax^\top\rangle/\beta$: the response-weighted sum of input vectors
$=(\bar y_a/\beta)\times$ the response-weighted mean input. On the ring code, $W_{ai}$ as a function of $\phi_i$ is
the field smoothed by the input tuning curve. For a **nonnegative** field with nonzero first circular
moment, the circular mean $\arg\sum_iW_{ai}e^{i\phi_i}$ equals the field's response-weighted circular mean over
stimulus angle up to the code's aliasing (measured < $10^{-5}$°): a mean, **not the peak** [verified:
`readout_nonneg::test_w_row_centre_is_field_circular_mean`; a skewed field 15°+ apart:
`readout_nonneg::test_w_row_centre_differs_from_peak_for_skewed_field`]. For single-sign signed (l1) units
flip the row and the field together by the sign of $\bar y_a$ ($S=\mathrm{diag}(\operatorname{sign}\bar y)$): use $SW$, $SY$
and $SMS$, so the readouts do not depend on the arbitrary sign of each unit.

**What an $M$ entry is [proved].** At $p=2$, $M_{ab}=\langle y_ay_b\rangle/\gamma$: **uncentred** co-activation
(overlap, not a correlation coefficient); $M_{aa}=$ (field power)$/\gamma=1/$gain. The unnormalised $M_{ab}$
mixes overlap with amplitude; $M_{ab}/\sqrt{M_{aa}M_{bb}}$ (cosine similarity of the fields) removes amplitudes.
It orders neighbours when the fields' cross-correlation decreases with centre separation at the sampled
separations (e.g. equally shaped unimodal translates) [heuristic in general; verified on the shipped
tilings: the two largest normalised off-diagonal entries of each row are the two nearest centres, 7/7 units,
`readout_nonneg::test_coactivation_orders_neighbours` (one seed), and at the seed-0 fixtures of all ring
constrained states, batch and online, `lab/results/readout_errors.json`].

**The KKT gap [proved; verified: `readout_nonneg::test_kkt_gap_diagonal`,
`readout_nonneg::test_kkt_gap_full_matrix_and_suppression_sign`].** Multiply $Wx=My+\theta+h$ by $y^\top$ and
average; at a fixed point of all three rules ($C_{yx}=\beta W$, $C_{yy}=g(M)$):
$$
D:=\beta\,WW^\top-g(M)\,M=\langle y\,(\theta+h)^\top\rangle .
$$
Diagonal: $D_{aa}=\theta_a\bar y_a$ (nonneg), $(\theta_a+\lambda)\bar y_a$ (nonneg_l1), $\theta_a\bar y_a+\lambda\langle|y_a|\rangle$ (l1),
$0$ (signed, $\alpha=0$). So at $\alpha=\lambda=0$, $\beta\,\mathrm{diag}(WW^\top)=\mathrm{diag}(g(M)M)$ (needs $\beta,\gamma,p$).
Off-diagonal, **nonnegative $\psi$ only** (uses $y_a\ge0$): $D_{ab}-\theta_b\bar y_a=\langle y_ah_b\rangle\le\lambda\bar y_a$ ($\le0$ for
nonneg): how far below threshold $b$ is held, on average, while $a$ fires.

**Mean rates and the bias [proved; verified: `readout_nonneg::test_mean_rate_alpha_and_lambda_readouts`,
`readout_nonneg::test_lifetime_sparseness_readout`].** With $\alpha>0$: $\bar y=\beta\theta/\alpha$ (needs $\theta,\alpha,\beta$).
With a constant-sum code: $\bar y=\beta Wv$ and so $\theta=\alpha Wv$. At $p=2$, for a unit with nonzero power,
lifetime sparseness $\bar y_a^2/\langle y_a^2\rangle=(\beta\theta_a/\alpha)^2/(\gamma M_{aa})$.

**Frozen fields need the bias.** Fields over probe stimuli are $\arg\min\tfrac12y^\top My-y^\top(Wx-\theta)+\psi$: inputs
$W$, $M$, **$\theta$**, $\psi$ (including $\lambda$) and the probe encoding. Dropping $\theta$ widened every field of
the shifted tiling [verified for that fixture: `readout_nonneg::test_frozen_inference_needs_the_bias`].

### 7.3 Conditional estimates (assumed family, identifiability condition)

| estimate | assumed family | formula (inputs) | identifiable iff | tag |
|---|---|---|---|---|
| $p$, gains known | signed, $\alpha=0$, $\Delta W\propto C_{yx}-\beta W$, $\Delta M\propto C_{yy}-\gamma M^{p-1}$ | $p=\log(\beta\omega_i/\gamma)/\log\mu_i$; $\mu_i=\operatorname{eig}M$, $\omega_i$ = $WW^\top$ in $M$'s eigenbasis | some $\mu_i\ne1$ | proved; verified `readout_signed::test_estimate_p` |
| $p$ and $\gamma/\beta$ | same, gain ratio unknown | slope and intercept of $\log\omega_i=\log(\gamma/\beta)+p\log\mu_i$ | $M$ has ≥ 2 distinct eigenvalues | proved; verified `readout_signed::test_estimate_p` |
| $\alpha$ | adaptive threshold, constant-sum code, fixed point | $\alpha=\theta_a/(Wv)_a$ ($W$, $\theta$, $v$) | some $(Wv)_a\ne0$ | proved; verified `readout_nonneg::test_mean_rate_alpha_and_lambda_readouts` |
| $\lambda$ | nonneg_l1, $p$ known | $\lambda=D_{aa}/\bar y_a-\theta_a$, $\bar y_a=\beta(Wv)_a$ ($W$, $M$, $\theta$, $v$, $\beta,\gamma,p$) | a unit with $\bar y_a>0$ | proved; verified same |

**The $\alpha$ readout along trajectories [proved; verified: `dynamics::test_alpha_readout_holds_along_any_trajectory`].**
With $\eta_\theta=\eta_W=\eta$ and $v^\top x=1$, $e_n=\theta_n-\alpha W_nv$ satisfies $e_{n+1}=(1-\eta\beta)e_n$ at every update,
whatever the activity, batch or online. The identity is invariant if initialised consistently; otherwise
the discrepancy decays geometrically when $0<\eta\beta<2$, and the ratio estimate is accurate only for
units with $(Wv)_a$ away from 0 (online at the shipped rates: $\hat\alpha=0.2$ to 3 digits,
`lab/results/readout_errors.json`).

### 7.4 Worked non-identifiable cases

1. **One linear neuron on an eigenvector** [proved; verified:
   `readout_signed::test_single_neuron_not_identifiable_with_free_gain`]. Exact conditions: $m=\sigma/\beta$,
   $\|w\|^2=(\gamma/\beta)m^p$. *If the gains may be refit*, the same weights are stationary for every $p$ and for
   the whitening target ($\gamma_p=\beta\|w\|^2/m^p$): the weights do not identify the rule. *With the gains fixed*
   they identify $p=\log(\beta\|w\|^2/\gamma)/\log m$ unless $m=1$; e.g. $\sigma=m=\|w\|=2$, $\beta=\gamma=1$ is
   stationary for $p=2$, not for whitening. **Correction to the plan's wording**: "stationary for every $p$
   and for the whitening target" holds only with refit gains, or with $m=1$ and $\|w\|^2=\gamma/\beta$.
2. **An isotropic retained spectrum** [proved; verified: `readout_signed::test_isotropic_spectrum_not_identifiable`
   (free gain)]: $M=\mu I$ identifies only $\log(\gamma/\beta)+p\log\mu$ when the gain ratio is free (with the
   gains known, $p$ is identified unless $\mu=1$).
3. **No shift, no bias readout**: at $\alpha=0$, $\theta=0$ carries no information; mean rates need the
   constant-sum code.

### 7.5 Measured readout errors

Source `lab/results/readout_errors.json`: seed-0 fixture final states of the live states only. "Batch" =
reference end (residual ≤ 1.02e-8; l1 2.4e-8, nonneg_l1 1.6e-7); "online" = final state at the constant
certified rate. Relative error = max entry difference / max entry of the reference quantity, except the
two covariance-block rows, which divide by $\max|C|$. Bounds are rounded outward. The l1 neighbour and
centre measurements use the sign convention $S$ of 7.2.

| readout | batch | online |
|---|---|---|
| $C_{yy}=\beta WW^\top M^{-1}$ | ≤ 1.2e-8 | 3.8-6.1% |
| $\beta W^\top(WW^\top)^{-1}MW$ vs $P_WCP_W$ (identity) | ≤ 2.4e-8 | 2.3-9.0% |
| same vs the true principal block $P_kCP_k$ (recovery) | ≤ 6.2e-8 | 2.4-8.9% |
| commutator $\|[WW^\top,M]\|/(\|WW^\top\|\|M\|)$ | ≤ 4.5e-10 | 6e-6 (ring) to 0.031 (gauss $p=3$) |
| $\hat p$, gains known / gain ratio free | equal to $p$ to 6 digits | error ≤ 0.063 / ≤ 0.034 |
| fitted gain ratio $\widehat{\gamma/\beta}$ | 1.000 | 0.979-0.999 |
| KKT gap diagonal, relative to $\max_a\|W_{a\cdot}\|^2$ | ≤ 1.5e-9 | 3.6e-4 to 2.1e-2 |
| mean rate from $\theta$ or from $Wv$ | ≤ 1.4e-8 | 4.7-6.2% |
| $\hat\alpha$ (true 0.2) | 0.2 to 6 digits | 0.2 to 3 digits |
| $\hat\lambda$ (true 0.005 / 0.01) | to 6 digits | 0.0047-0.0055 / 0.0094-0.0112 |
| W-row centre vs field circular mean | ≤ 1e-5° | ≤ 1.9° |
| field peak vs circular mean (these symmetric fields) | ≤ 1.5° (grid 3°) | ≤ 1.5° |
| two nearest neighbours from normalised $M$ | 7/7 units | 7/7 units |

Not measured here: the off-diagonal KKT readout and lifetime sparseness at the fixtures (they are tested at
one converged state, 7.2).

---

## 8. Things that failed, and things the site must not claim

1. **Whitening with equal rates on a spread spectrum fails** (Gaussian set, $\rho^*=1.27>1$): shipped only as
   a replay of the failure.
2. **Whitening the ring is stiff**: $\eta=0.005$ shipped (local bound 0.026; 0.01 converged in 4/5 random
   starts, 0.02 in 0/5). Whitening a $k=9$ ring code failed at both rates tried (0.02, 0.05)
   (`lab/results/ring_k9_penalty_sparse_scan.json`, A-p1.0).
3. **$p=3$ on the ring at $\rho\in\{1,2\}$ failed** (40/40 runs, residual 0.3-0.7 after 30000 steps): both ratios
   are below $\rho^*=5.42$, so the principal fixed point is linearly unstable there; at $\rho=8$ it converges
   and is shipped. An earlier draft blamed slow convergence; that was wrong.
4. **Nonnegative whitening** (which would force disjoint supports) diverged in all runs ($k=9$: 16/16,
   `lab/results/ring_k9_penalty_sparse_scan.json` D-*; $k=7$: 2/2 [verified:
   `dynamics::test_nonneg_whitening_diverges_k7`]).
5. **Shifted signed sparse (l1, $\alpha=0.2$)** gives seed-dependent solutions (3-4 distinct objective values in
   5 seeds, spacing CV 0.14-0.30, `lab/results/ring_k7_scan.json` L-a0.2-*): not offered.
6. **$k=9$ unshifted nonnegative tiling is not evenly spaced** (4.3).
7. **Sparse states from random starts often lose units**, and some fewer-unit solutions have a lower
   objective than the warm-started seven-unit one (4.5): the shipped sparse nonneg states are a chosen
   solution.
8. **The plain-gradient step-size correspondence is not universal** (3.4): fitted $c$ 2.2-14; it breaks down
   at $2\eta$ in three configurations (one by collapsing to $Y=0$). Say "fitted", show the misfit.
9. **The shuffled-pairing control is not at chance** (4.7.2).
10. **Do not claim**: that the p-family is local; a closed-form field for our quartic nonnegative objective
    (Sengupta's truncated cosine is for NSM-1 on the cos/sin ring); global convergence of any circuit; that
    the predictive demo reproduces Zenari et al.'s learning rule; that "online" reaches the batch fixed point
    exactly with a constant rate; that the outline's "one neuron on an eigenvector is stationary for every
    $p$" holds without refitting gains (7.4); that nonnegativity makes the factorization unique.
11. **Pilot not inherited**: the earlier pilot's $\kappa$-family objective and its 4/10 convergence at $\kappa=1$
    refer to a different model; nothing from `reference/beyond-linear/` is used.
12. **Clustering raw coordinates fails** (12.2): the rectified circuit groups points by direction from the
    centre of the data (ARI 0.70-0.71, 0/7); it clusters only with a place code narrower than the gaps between
    groups (a 1.5-spacing code fails 4/5).
13. **Whitening blocks are fragile at the rates used** (12.4-12.6): stage 1 of the ICA composition lost
    positive definiteness from 4 of 25 initial states (one initial seed), the least-squares block at $\eta=0.02$
    from 2 of 5; one of the 10 movie whitening blocks failed late (step 26646) and again at half the rate.
    Halving the rate fixed the four ICA cases. The movie failure's cause was not established.
14. **Nonnegative ICA by composition needs nonnegative, well-grounded sources and mean-subtracted
    plasticity in stage 1** (12.4): with signed sources it fails (0/5); whitening the uncentred second moment
    degrades it (1/5 pass). Each stage alone does not unmix.
15. **The bars' weights are not the parts** (12.3): responses track bars ($r\ge0.93$), but a weight row is the
    mean image when the neuron fires (34-39% of its weight on its bar). The sparse variant lost a unit in 1/7.
16. **Linear CCA on pixel windows of a ball on a spring does not recover the velocity** (12.5;
    $R^2(\sin\phi)\le0.002$ from the top two variates): no spring, pendulum or bouncing-ball movie is shown; the movie
    is a circling ball.
17. **Do not claim (cookbook)**: that the circuit performs k-means on raw data; that it computes NMF's parts;
    that the ICA composition works for signed sources, or that Lipshutz et al. (2022) treat signed sources;
    that the movie pipeline is local throughout (delay lines and the future-past pairing at the associator are
    wiring); that a whitening block converges from any initial weights; "pseudo-inverse" beyond full-rank $C$
    or the stated truncation to the top-$k$ eigenspace.
18. **Wording fixed by section 0**: the corrections listed in 0.9 (centring, the empty k-means group, the decoder
    and "track, then equal" for the synapses, "when invertible", inverse kinematics, ICA's conditions and the
    unmixing qualifier, CCA's wording) bind the page as the items above do.

---

## 9. The preset manifest

`site/data/presets.json` (run `20261126-202700-presets5`) lists 24 states (23 live, 1 replay), the 48-cell
hero grid (3 matrix × 4 constraint × 4 penalty settings; each cell maps to a state or a greyed-out reason),
21 validated warm transitions with parity fixtures (certified only when the source has met its browser
criterion, the point validation starts from; all other dial changes reset), expected values with
their 5-seed ranges and the readouts at the exact first crossing of the browser criterion, and a
fixture per state. Schema, tolerances and the parity protocol: `site/data/README.md`. Checks:
`presets::test_every_state_is_validated_with_fixture`, `presets::test_live_states_meet_their_budget`,
`presets::test_hero_grid_covers_every_combination`, `presets::test_fixture_reproduces` (four states, early
checkpoints), `presets::test_dataset_fixtures_regenerate`, `presets::test_prng_fixture`,
`presets::test_inference_fixture`, `presets::test_validation_facts`, `presets::test_criterion_rule_accepts_reference`
(the README's acceptance rule passes for the Python engine on every live state).

---

## 10. Claim → test index

| claims | tests |
|---|---|
| 2.1.1-2.1.3, 2.2.1, 3.1, 4.7.1 | `tests/test_nmf_objective.py` |
| 4.1, 4.2.1-4.2.3, 8.1 | `tests/test_nmf_spectrum.py` |
| 3.2.1-3.2.2 | `tests/test_nmf_identity.py` |
| 7.1, 7.3 ($p$), 7.4 | `tests/test_nmf_readout_signed.py` |
| 7.2, 7.3 ($\alpha$, $\lambda$) | `tests/test_nmf_readout_nonneg.py` |
| 3.3, 3.4, 4.2.3 (ring $p=3$), 4.2.4, 4.7.2, 7.3 (trajectory), 8.3-8.4 | `tests/test_nmf_dynamics.py` |
| 4.3-4.7 headline values, 9 | `tests/test_nmf_presets.py` |
| 12.1-12.6, 8.12, 8.14 (stage alone, uncentred whitening), 8.15 (bars), 8.16 | `tests/test_nmf_cookbook.py` (one seed each; the 5-seed counts are [measured] in `lab/results/cookbook_*.json`) |
| 0.1 (offset, signed similarity form), 0.2.1-0.2.3, 0.3.1, 0.3.2 ($M\ne WW^\top$), 0.3.3, 0.5.1-0.5.2, 0.7 (NMF non-uniqueness, whitening conventions for nonnegative sources), 0.8.1-0.8.3 | `tests/test_nmf_section0.py` (the [proved] items with a numerical check; a few seconds) |

Counts quoted from scans (40 runs, 16 runs, sweeps) are [measured] in their `lab/results` files, not tests.

---

## 11. Provenance

- Independent derivation check (GPT-6.2 Astra, high effort, 2026-11-26): re-derived 2.1, 2.2.1, 4.2.1-4.2.3,
  3.2, 7.1-7.2 and 4.7.1 from the statements alone and confirmed them, adding the supremum caveat (2.1.1),
  the input-row-space wording (4.2.1), $0\le a<1$ (3.2), the rank condition (7.1), the refit-gain qualifier
  (7.4) and the scale of $GG^\top$ (4.7.1).
- Independent audit of this file against the code, tests and results (GPT-6.2 Astra, high effort): found the
  ring $p=3$ instability (8.3), the overstated Gaussian online error (3.3), that 3.2 needs only matched
  effective decays, the constant-sum absorption of the shift (2.1.4), that random starts give lower sparse
  objectives (4.5), several factor and hypothesis slips in section 7, and number drift; all corrected here.
  An adversarial code review found the stale-threshold residual issue, the parity window and the shifted
  whitening iterate; all fixed.
- Section 0: independent review by GPT-6.2 Astra (high effort, 2026-11-27, two rounds). It found the centring
  overstatement, existence conditions, the PCA-alternation start condition, Lloyd's normalisation, the KKT-gap
  confusion, the condition for the decoder to equal $W^\top$, the wide-dictionary rate, the scope of the ICA theorem and
  the demixer's non-identifiability, an "only" in the reduced-rank regression, the principal-solution qualifier,
  notation clashes and overclaiming check labels; all corrected. Citation locators were checked separately
  (GPT-6.2 Sol, web, 2026-11-27); not confirmed from the originals: Plumbley 2003's theorem number, Izenman 1975's
  internal locator (Izenman 2008 is used), Nakamura & Hanafusa's equation number, Eckart & Young's internal
  locator and Selim & Ismail's theorem number. Its numbers were first computed by a one-off script (2026-11-27),
  now `tests/test_nmf_section0.py`.
- Sources: Pehlevan, Sengupta & Chklovskii 2018 (arXiv 1703.07914; Theorems 1-2, Algorithms 1-4); Sengupta
  et al. 2018 (NeurIPS; NSM-0/NSM-1, Prop. 1, Theorem 1); Zenari et al. 2026 (arXiv 2611.07809v1; Eqs. 2-8,
  Algorithm 1); Udell et al. (GLRM, arXiv 1410.0342) for the loss + regulariser language; Lipshutz et al.
  2023 (generalized eigenproblems; not implemented); Rozell et al. 2008 (LCA).
- Runs: Modal app `crw-nmf-lab`; run ids in `lab/results/*.json` and presets.json `generated`. Locally
  computed: `lab/results/readout_errors.json` (from the fixtures), `discrete_stability.json`,
  `identity_memory.json`. Raw Modal parts are kept outside the repository (`/data/scratch_nmf/out`).

---

## 12. The cookbook: known factorizations, by textbook algorithm and by circuit

Each entry is one small synthetic dataset (it is also the page's picture of the application), the textbook
algorithm as the reference (scikit-learn or numpy), and the circuit of section 2, or a composition of its
blocks, with local rules. Code: datasets and blocks `nmf/cookbook.py`; jobs `lab/cookbook.py` (locally,
`OPENBLAS_NUM_THREADS=1 uv run python lab/cookbook.py <name>`, about 20 minutes for all six, the movie 9 of
them); per-seed results `lab/results/cookbook_<name>.json`; fixtures `site/data/cookbook/` (schema in its
`README.md`); checks `tests/test_nmf_cookbook.py`.

**Protocol.** Each criterion (listed in `lab/cookbook.py::CRITERIA`, repeated below) was fixed before the
final runs. Batch learning throughout, exact inference, $\beta=\gamma=1$, rates $(\eta,\rho\eta,\rho\eta)$, stopping at
learning residual $10^{-8}$ (least squares $10^{-10}$) or a step cap. Seeds: initial weights 0-4 on data
seed 0, plus data seeds 1-2 at initial seed 0 (7 runs), unless stated. A run whose block stopped with
`M_not_pd` counts as a failure even if its score passes.

**Status vocabulary.** *Reproduced*: a circuit of section 2 computes it. *One extra block*: it needs one
ingredient the page's circuit does not have, named. *Partly*: the circuit reproduces one factor or one
aspect; what differs is stated. *Not reproduced*: tried and failed.

**Two blocks added here.** (i) The **covariance rule**: the whitening circuit with its Hebbian and
anti-Hebbian terms computed from centred rates, $\langle(y-\bar y)(x-\bar x)^\top\rangle$ and
$\langle(y-\bar y)(y-\bar y)^\top\rangle$ (a running mean per neuron). Because the signed response $y=M^{-1}Wx$ is
linear, this is exactly the circuit trained on centred inputs, and the block then responds to the
uncentred input with $F=M^{-1}W$ [proved]. (ii) The **associator**: $\Delta V=\eta(\langle z\,y^\top\rangle-V)$, the
feedforward rule of 2.3 with the post-synaptic activity clamped to a second signal $z$; from $V=0$,
$V_n=(1-(1-\eta)^n)\langle zy^\top\rangle$ [proved]. Both are local; neither is part of the page's circuit.

**Tuning (disclosed).** The datasets and rates were chosen in exploratory runs (not kept) on numpy-generated
data before the final generators: the mixing matrix of 12.4 was replaced after a first choice was nearly
singular (covariance eigenvalue ratio about 400; whitening diverged); the stage-2 initialisation of 12.4 was changed from signed
($w_{\rm scale}=0.3$; 2/6 runs lost a unit) to $|N(0,0.1^2)|$; whitening rates were lowered (two to four values
tried per dataset, 12.4-12.6) until the blocks converged on seed 0; the place-code width of 12.2 was
tried at 1 and 1.5 lattice spacings (both reported); the movie of 12.5 was chosen among a 1-d spring, a
1-d triangle-wave "bounce", a parabolic bounce, linear position sensors and a circling ball (the first four
fail, below); the sparse penalty of 12.3 at $\lambda=0.01$ and $0.03$ silenced 3 and 9 of 10 units, so
$\lambda=0.002$ is reported.

### 12.1 Compression: PCA

- **Data** `pca_cloud`: $d=3$, $T=300$, exact zero mean, sample covariance exactly $V\,\mathrm{diag}(2,0.8,0.05)V^\top$.
- **Textbook** (`sklearn.decomposition.PCA(2)`): $X\approx UZ$, $U^\top U=I_2$, $\min\|X-UU^\top X\|_F^2$; $U$ = top-2 eigenvectors of $C$.
- **Circuit**: 4.1 (signed, $p=2$), $k=2$, $\eta=0.05$, $\rho=1$, $w_{\rm scale}=0.1$.
- **Criterion**: largest principal-angle sine between the rows of $F=M^{-1}W$ and the PCA components $<10^{-4}$.
- **Result [measured: `cookbook_pca.json`; verified: `cookbook::test_pca_circuit_finds_principal_plane_up_to_rotation`]**:
  7/7 runs, sine $\le2.1\times10^{-8}$, output variances $= 2, 0.8$, 375-380 steps. **Status: reproduced** (4.1 is the proof).
- **Caveat**: outputs are the PCA scores mixed by an orthogonal $Q$ (a rotation, or a rotation with a
  reflection; $\det Q=\pm1$ depends on the sign convention of the PCA components) that depends on the initial
  weights; a neuron is not a principal component.

### 12.2 Grouping: clustering

- **Data** `blobs`: 5 groups of 50 points in the plane, sd 0.12, fixed centres, centred.
- **Textbook** (`sklearn.cluster.KMeans(5, n_init=10)`): $\min_{\mu,z}\sum_t\|x_t-\mu_{z_t}\|^2$, i.e. $X\approx MZ$ with $Z$ one-hot
  columns. Equivalent to $\max\operatorname{tr}(H^\top KH)$ over normalised indicators $H$ ($H^\top H=I$), which on that set equals
  $\min\|K-HH^\top\|_F^2$; relaxing the indicator set to $H\ge0$ in this reconstruction form gives symmetric NMF
  $K\approx HH^\top$ [cited: Ding, He & Simon 2005].
- **Circuit**: 4.3 at $\alpha=0$ (nonneg, $p=2$), $k=5$, $\eta=0.3$, $\rho=1$, cap 10000 steps: a symmetric NMF of the
  Gram $K$ without the orthogonality. Hard assignment = the neuron with the largest response. Two inputs: the
  raw coordinates, and a **place code** `place_code` (36 Gaussian bumps on a $6\times6$ grid over $[-1.4,1.4]^2$,
  sd = lattice spacing 0.56), which makes $K$ approximately a Gaussian kernel of the distance.
- **Criterion**: adjusted Rand index (ARI) $\ge0.95$ against the truth and against k-means (k-means itself: ARI 1.000, 7/7).
- **Result [measured: `cookbook_clustering.json`; verified: `cookbook::test_clustering_needs_a_local_code`]**:

| input | ARI vs truth | pass | convergence |
|---|---|---|---|
| raw coordinates | 0.698-0.711 | 0/7 | 441-3077 steps |
| place code, width 1 spacing | 1.000 | 7/7 | 6/7 at the cap, residual $3\times10^{-8}$-$2.3\times10^{-6}$ (assignments settled) |
| place code, width 1.5 spacings | 0.781-0.980 (5 runs) | 1/5 | all at the cap |

  **Status: one extra block (a fixed place code of the input).**
- **Reading.** With $\alpha=0$ there is no threshold, so the response is positively homogeneous,
  $y(cx)=c\,y(x)$ for $c>0$ [proved]: at fixed weights the largest-response assignment depends only on a point's
  direction from the origin (here the centre of the data), never on its distance. Groups at similar
  directions are merged, a group straddling directions is split. A local code makes the similarity depend on
  distance [heuristic]. Width: 7/7 at one lattice spacing, 1/5 at 1.5 (two widths tried; no width condition
  is established). Pehlevan & Chklovskii (2014) report clustering by this circuit [cited]; we did not
  reproduce it on raw coordinates.

### 12.3 Parts: NMF (the bars)

- **Data** `bars`: $5\times5$ images, 10 parts (5 horizontal, 5 vertical bars), each on independently with
  probability 0.2, image = sum of its bars, so $X=AH$ exactly; $T=300$.
- **Textbook** (`sklearn.decomposition.NMF(10)`, Frobenius loss): $\min_{A,H\ge0}\|X-AH\|_F^2$.
- **Circuit**: 4.3 at $\alpha=0$, $k=10$, $\eta=0.3$, $\rho=1$, $W_0=|N(0,0.1^2)|$, cap 10000; variant nonneg_l1 $\lambda=0.002$.
- **Criterion**: each bar matched (Hungarian) to one neuron whose response correlates with the bar's presence at $r\ge0.9$.
- **Result [measured: `cookbook_nmf.json`; verified: `cookbook::test_bars_one_neuron_per_bar`]**: dense 7/7 (smallest
  matched $r$ 0.932-0.951; 6376-10000 steps, two runs at the cap with residual $\le5.1\times10^{-7}$; 26-39 s each).
  NMF: smallest $r$ 0.9966-1.000 (7 runs, nndsvda and random inits). Sparse ($\lambda=0.002$): 6/7; one data seed
  ended with 9 live units and one bar unmatched. **Status: partly.**
- **What differs** [proved for the weights; measured for the numbers]: the circuit fits the similarity
  $X^\top X\approx Y^\top Y$, not $X$. Since $A^\top A=5I+$ (one shared pixel per horizontal-vertical pair) $\ne cI$, $Y=cH$ is
  not an exact fit, so responses are close to, not equal to, presences. The other factor is not produced:
  a weight row is $W_a=\langle y_ax^\top\rangle$, the response-weighted mean image, i.e. the neuron's bar plus the bars that
  co-occur with it. Only 34-39% of each matched row's weight lies on its bar; mean weight on the bar is
  2.1-2.5 times the mean off it. NMF's parts are the bars.

### 12.4 Unmixing: nonnegative ICA by composing two blocks

- **Data** `nica_mixtures`: three independent nonnegative sources (0/1 telegraph, sparse exponential spikes,
  half-wave rectified oscillation), unit variance, $T=1500$, all well-grounded (each within 0.05 of zero
  about half the time); sample correlations between sources up to 0.070. Mixed by a fixed $3\times3$ positive $A$
  (condition 4.5).
- **Textbook**: FastICA (`sklearn.decomposition.FastICA(3)`): whiten, then rotate to maximise non-Gaussianity.
  Model $X=AS$; the factorization is $X\approx A\hat S$ with independent rows of $\hat S$.
- **Composition** (Pehlevan, Mohan & Chklovskii 2017, after Plumbley's nonnegative ICA): **stage 1** the
  whitening block with the covariance rule (signed, $p=1$, $k=3$, $\eta=0.01$, $\rho=6$, $w_{\rm scale}=0.3$), applied to the
  uncentred mixtures, $h=Fx$; **stage 2** the rectified circuit with lateral decay (4.3, $\alpha=0$, $k=3$, $\eta=0.3$,
  $\rho=1$, $W_0=|N(0,0.1^2)|$) on $h$.
- **Why it works [proved, given the cited theorem].** Stage 1 gives $F\,\mathrm{Cov}(x)F^\top=I$; if $\mathrm{Cov}(s)=I$ then
  $FA=:Q$ is orthogonal and, because the mean is not removed from $h$, $H^\top H=S^\top Q^\top QS=S^\top S$: the uncentred
  Gram of the whitened mixtures is that of the sources, and stage 2 seeks $Y\ge0$ with $Y^\top Y\approx H^\top H$. For
  nonnegative well-grounded sources the only orthogonal $Q$ with $Qs\ge0$ for all samples are permutations
  [cited: Plumbley 2003, Theorem 1], so $Y=S$ up to order is the exact nonnegative factor (finite-sample source
  correlations make it approximate). PMC 2017 apply the centred whitening to the uncentred mixtures for this
  reason ("otherwise one would not be able to use the constraint that the sources are nonnegative").
- **Criterion**: after matching, smallest correlation of an output with its source $\ge0.95$.
- **Result [measured: `cookbook_ica.json`, data seeds 0-4 x initial seeds 0-4; verified (one seed):
  `cookbook::test_nonnegative_ica_by_composition`]**:

| | smallest matched $r$ | pass |
|---|---|---|
| **composition** (stage 1 then stage 2) | 0.9984-0.9995 where stage 1 converged | 21/25; all 4 failures are stage 1 losing positive definiteness (`M_not_pd`, initial seed 4, 4 of 5 data seeds); at $\eta=0.005$ those 4 converge and pass (0.9989-0.9994) |
| FastICA | 0.9986-0.9996 (25 runs) | 25/25 |
| stage 1 alone (whitened, still mixed; $|r|$) | 0.535-0.817 | 0/25 |
| stage 2 alone on the raw mixtures | 0.720-0.749 (initial seed 0) | 0/5 |
| uncentred whitening (the page's $p=1$ circuit as is, at $\rho=2\rho^*=16$-$18$, $\eta=0.005$, so that it converges) then stage 2 | 0.928-0.962 | 1/5 |
| same pipeline, signed (centred) sources | negative ($-0.76$ to $-0.69$): some source is not matched | 0/5 (FastICA 0.9986-0.9996) |

  Steps: stage 1 1824-1939 (3768-3776 at the halved rate), stage 2 147-5000 (two runs and one retry at the 5000
  cap, all with $r\ge0.999$).
  **Status: one extra block (mean-subtracted plasticity in stage 1)**; the two stages are the page's blocks.
- **The uncentred control [proved].** Whitening the second moment $\langle xx^\top\rangle$ instead gives
  $H^\top H=S^\top R^{-1}S$ with $R=\langle ss^\top\rangle=\mathrm{Cov}(s)+\bar s\bar s^\top$ (square invertible $A$): with $\mathrm{Cov}(s)=I$, the source
  Gram minus the rank-one term $(S^\top\bar s)(\bar s^\top S)/(1+\|\bar s\|^2)$. Here it degrades the result (0.93-0.96)
  rather than destroying it.
- **Signed sources** [cited, not run]. The composition needs nonnegative, well-grounded sources. For general
  (signed) sources, Bahroun, Chklovskii & Sengupta (2021, NeurIPS) derive a normative ICA network whose
  plasticity is modulated by the total output activity (we read the abstract only). Lipshutz, Pehlevan &
  Chklovskii (2022, Biol. Cybern. 116:557, "Biologically plausible single-layer networks for nonnegative
  independent component analysis") is again **nonnegative** ICA, in one layer with interneurons instead of
  two stages: it is not a signed-source result.

### 12.5 Dynamics from a movie: CCA of past and future windows

- **Data** `orbit_movie`: a ball (Gaussian blob, sd 1 px) circling at radius 2.1 px in a $7\times7$ movie, phase step
  $2\pi/25+N(0,0.05^2)$ (the rotation of section 1 drawn as a picture: the ball's $x,y$ are $\cos\phi,\sin\phi$), i.i.d.
  pixel noise sd 0.3 in every frame (the unpredictable nuisance; 67% of the pixel variance).
  Delay lines give past $p_t=(f_t,f_{t-1})$ and future $q_t=(f_{t+1},f_{t+2})$, 98 dimensions each, $T=800$.
- **Textbook** (`sklearn.cross_decomposition.CCA(2)`): the top canonical pairs, i.e. the rank-2 truncated SVD of the
  whitened time-delay cross-covariance $R=C_{qq}^{-1/2}C_{qp}C_{pp}^{-1/2}$ (centred), the factorization behind
  subspace identification, DMD-type and data-driven Koopman methods. Canonical correlations 0.95-0.96 (×2,
  the orbit), then 0.89-0.91 (×2, its second harmonic), 0.75-0.80. Closed-form SVD and sklearn agree (smallest
  canonical correlation between their variates $>0.99999$).
- **Composition**: (1) a whitening block on each centred window ($k=d=98$, $\eta=0.004$, $\rho=2$, $w_{\rm scale}=0.3$);
  (2) an associator from the whitened past to the whitened future, $V=\langle z_qz_p^\top\rangle$; (3) a PCA circuit
  (signed, $p=2$, $k=2$, $\eta=0.05$) on $u=Vz_p$.
- **Why it works [proved; verified with exact whitening matrices: `cookbook::test_predictive_map_is_whitening_then_association`].**
  A whitening block gives $z=Q\,C^{-1/2}x_c$ for some orthogonal $Q$ (4.1-4.2). Then $V=Q_qRQ_p^\top$ and
  $u=Vz_p=Q_q\,(R\,C_{pp}^{-1/2})\,p_c=Q_q\,B\,p_c$ with $B$ the predictive map of 4.7.1 (centred): so 4.7.1's offline step is a
  composition of two whitening blocks and an associator, and $u^\top u$ is its Gram. $\mathrm{Cov}(u)=Q_qRR^\top Q_q^\top$, so the
  PCA block's outputs span the top-2 past canonical variates scaled by the canonical correlations.
- **Criteria**: (a) smallest canonical correlation between the circuit's 2 outputs and the reference's 2 past
  variates $\ge0.99$; (b) in-sample $R^2$ of $\cos\phi$ and $\sin\phi$ from the outputs $\ge0.9$ each.
- **Result [measured: `cookbook_dynamics.json`, 5 movie seeds]**: 4/5 pass. Seeds 0-3: agreement $\ge1-2.2\times10^{-9}$; $R^2$ 0.912-0.937 for $\cos\phi$ and $\sin\phi$,
  equal to the reference CCA's to 4 digits; each whitening block 4977-4985 steps (about 75 s per seed), the
  associator 40 steps, the PCA block 2944-3472 steps; $u^\top u$ equals the offline predictive Gram ($B^\top B$ relative
  error $1.4\times10^{-9}$). Seed 4: the future window's whitening block lost positive definiteness at step 26646
  (covariance error 0.07 there) and again at half the rate (step 6631); its scores met both criteria (agreement
  0.99995, $R^2\ge0.92$) but the run counts as a failure; the cause was not established.
  **Status: one extra block (the associator), given delay lines and centred windows.** The circuit recovers
  the phase *despite* the pixel noise; its linear outputs still carry some (6-8% of each top past variate's energy comes from
  the pixel noise, 5 seeds, computed for the reference CCA variates, which the circuit's span), so "discards the noise" would overstate it.
- **What is not a circuit with local rules**: the delay lines that stack frames into windows (wiring); the
  associator needs the future and the delayed past at the same synapse, which the delay line supplies; and
  the centring: the runs subtract each window's exact mean before training and inference. A covariance rule
  (section 12, introduction) would make that local, but it was not what was run here. Everything else is
  learned by local rules.
- **The movies that failed [measured: `cookbook_dynamics.json` `spring_negative`; verified:
  `cookbook::test_movie_cca_recovers_orbit_phase_and_spring_misses_velocity`].** A ball on a spring (1-d strip of 12
  pixels, the same phase process, noise and windows): the top two canonical variates are the position
  ($|r|$ with $\cos\phi$ 0.94-0.96) and its second harmonic ($|r|$ with $\cos2\phi$ 0.83-0.86); $R^2$ of $\sin\phi$ (the
  velocity) $\le0.002$ from the top 2 and $\le0.16$ from the top 6 (5 seeds). In exploration a triangle-wave
  bounce, a parabolic bounce and four linear position sensors behaved alike ($R^2(\sin\phi)\le0.24$). Reading
  [heuristic]: at this frame rate the displacement per frame is small against the noise, and pixel
  rendering makes the position's harmonics more predictable than the velocity; linear CCA of two-frame
  windows recovers a phase only when a single frame shows it (the circling ball). A bouncing ball under
  gravity is therefore **not** shown.

### 12.6 Least squares and the pseudo-inverse

- **Data** `rbf_regression`: $z=\sin2\pi u+u/2+N(0,0.15^2)$ at 200 points; features $x$ = 5 Gaussian bumps (sd 0.6
  spacing), scaled so $\sigma_{\min}(C)=0.1$ (condition 15.6-17.3).
- **Textbook** (`numpy.linalg.lstsq`): $\min_\beta\|z-\beta X\|^2$, $\beta=C_{zx}C^{-1}=zX^+$: a factorization $z\approx\beta X$ with one
  factor ($X$) fixed.
- **Composition**: whitening block ($k=d=5$, uncentred, $\eta=0.005$, $\rho=3$) then the associator from its outputs
  $y=Fx$ to the target, $V=\langle zy^\top\rangle$; read out $\hat\beta=VF$.
- **Why it works [proved].** At the whitening fixed point $FCF^\top=I$ with $F$ square, so $F$ is invertible and
  $F^\top F=C^{-1}$; then $VF=C_{zx}F^\top F=C_{zx}C^{-1}$. With $k<d$, $F$'s rows span the top-$k$ eigenspace (4.2.2) and
  $F^\top F=V_k\Lambda_k^{-1}V_k^\top$, the pseudo-inverse of $C$ truncated to that subspace: principal-components regression.
  This needs the principal fixed point; 4.2.2 also allows fixed points on any $k$ positive eigendirections, which
  are unstable (4.2.3) but would give the pseudo-inverse on the wrong subspace. All 7 truncated runs reached the
  principal one [measured].
- **Criterion**: relative error of $\hat\beta$ and of $F^\top F$ against $C^{-1}$ $\le10^{-6}$.
- **Result [measured: `cookbook_lstsq.json`; verified: `cookbook::test_least_squares_from_whitening_and_associator`]**: 7/7,
  $\hat\beta$ error $7\times10^{-12}$-$2.8\times10^{-11}$, $F^\top F$ error $\le2\times10^{-11}$, 4136-4233 steps; truncated $k=3$: $F^\top F$ equals the
  truncated pseudo-inverse to $5.5\times10^{-10}$. At $\eta=0.02$ the whitening block lost positive definiteness from
  2 of 5 initial states. **Status: one extra block (the associator).**
- **Solving without inverting [proved; verified, same test].** The signed activity dynamics $\dot y=u-My$ converge
  to $M^{-1}u$ for $M\succ0$ at rate $\lambda_{\min}(M)$; Euler steps of size $1/\lambda_{\max}$ reach relative error $10^{-10}$ in
  335-373 iterations at the learned $M$ (condition 15.6-17.3). This is 2.2's statement, not new: the fast loop
  solves a linear system with the lateral matrix; the slow rules then make that matrix $C^{1/2}$-like (here
  $\mathrm{eig}(M)=\sigma_i$, 4.2.2).

### 12.7 Summary

| application | textbook | wiring | status | key number (smallest over runs) |
|---|---|---|---|---|
| compression | PCA | linear neurons, lateral decay | reproduced | subspace sine $\le2.1\times10^{-8}$ (7/7) |
| grouping | k-means | place code → rectified neurons, decay | one extra block (place code) | ARI 1.000 (7/7); raw input 0.70 (0/7) |
| parts | NMF | rectified neurons, decay | partly (responses yes, parts no) | bar $r\ge0.932$ (7/7); NMF 0.997 |
| unmixing | nonnegative ICA | whitening (covariance rule) → rectified, decay | one extra block (mean-subtracted plasticity) | $r\ge0.9984$ when stage 1 converged (21/25 first try, 25/25 with retry) |
| dynamics | CCA past/future | delay lines, centring → 2 whitening → associator → PCA | one extra block (associator) | agreement $\ge0.999999998$, $R^2\ge0.91$ (4/5; one whitening block failed) |
| least squares | lstsq | whitening → associator | one extra block (associator) | $\hat\beta$ error $\le2.8\times10^{-11}$ (7/7) |


---

## Appendix A. The pair block of 4.2.3

Work at $Q=I$ in the eigenbasis: $M=\mathrm{diag}(\mu_i)$, $\mu_i=\sigma_i/\beta>0$, $F=\mathrm{diag}(f_i)V_k^\top$ with
$f_i^2=\gamma\mu_i^{p-1}/\sigma_i$, $W=MF$. Perturb $\delta F=EV_k^\top+\delta B\,V_\perp^\top$. Out of the subspace:
$\mathrm d\delta B_{i\ell}/\mathrm dt=\beta(\sigma_\ell/\sigma_i-1)\delta B_{i\ell}$. In it, with $\delta W=M\delta F+\delta MF$ and the
Daleckii-Krein derivative $\delta(M^{p-1})_{ij}=D_{ij}\delta M_{ij}$, $D_{ij}=(\mu_i^{p-1}-\mu_j^{p-1})/(\mu_i-\mu_j)$
($D_{ii}=(p-1)\mu_i^{p-2}$, also the limit for equal eigenvalues):
$$
\dot{\delta M}_{ij}=\rho\big(\sigma_jf_jE_{ij}+\sigma_if_iE_{ji}-\gamma D_{ij}\delta M_{ij}\big),\quad
\mu_i\dot E_{ij}=\sigma_jE_{ij}-\beta(\mu_iE_{ij}+f_j\delta M_{ij})-f_j\dot{\delta M}_{ij},
$$
and the same with $i\leftrightarrow j$. The characteristic polynomial is $-\lambda(\lambda^2+b\lambda+c)$ with
$$
c=\beta^{2-p}\frac{\beta\gamma\rho(\sigma_i^p+\sigma_j^p)-\beta^p(\sigma_i-\sigma_j)^2}{\sigma_i\sigma_j},\qquad
b=\beta^{1-p}\frac{\beta\gamma\rho(\sigma_i^{p+1}-\sigma_j^{p+1})-\beta^p(\sigma_i-\sigma_j)^3}{\sigma_i\sigma_j(\sigma_i-\sigma_j)}
$$
(symbolic computation; `nmf/theory.py::pair_eigs`; for $\sigma_i=\sigma_j$ take the limit of $b$). $c>0\Rightarrow b>0$
because $(\sigma_i^{p+1}-\sigma_j^{p+1})/(\sigma_i-\sigma_j)\ge\sigma_i^p+\sigma_j^p$ for $p\ge1$. The diagonal blocks
$(\delta W_{ii},\delta M_{ii})$ have trace $-\rho\gamma(p+1)\mu_i^{p-2}<0$ and determinant $2\rho\beta^2f_i^2>0$. Stability (modulo
rotations) iff $c>0$ for every pair, i.e. $\rho>\rho^*$; at $c=0$ an extra zero root appears.
