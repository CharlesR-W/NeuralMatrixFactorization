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

## 1. Notation (fixed for every section)

| symbol | meaning |
|---|---|
| $X\in\mathbb R^{d\times T}$ | data, columns $x_t$ are samples (stimuli) |
| $Y\in\mathbb R^{k\times T}$ | responses, columns $y_t$; row $a$ is neuron $a$'s response function $f_a$ over the dataset |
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
(up to an output rotation $Q$). Derivation ($p>1$): write $Y=AX$ (components outside the row space of $X$
only raise $C_{yy}$; if $C$ is singular, $A$ is not unique, and "filters" means the canonical $YX^+$); for fixed output variances the trace inequality aligns the filters with the leading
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

Since 2026-11-27 the page has three parts and a reference shelf and no section numbers. "Plan section N" in the
headings of this file is the numbering of the long page (tag `v1-long`), given in brackets below. What was removed
from each section, and where its claim lives here, is listed in `docs/DEPRECATED.md`.

- Part I, the idea. `intro`: 2. `rankone` [1]: 2.1.2. `hero` [2]: 2, 4, 9.
- Part II, the three dials. `homeo`, dial 1, normalization [4]: 2.1.1-2.1.3, 2.3, 4.2 (the parameter
  lookup of 2.4 moved to the correspondence table in `versus`, without the leak and the activity budget; the
  stability figure was removed, and 4.2.3 is a dropdown paragraph). `nonlin`, dial 2, factor shape [5]: 2.2, 4.1,
  4.3-4.6 (the f-I and tiling figures were removed). `similarity`, dial 3, the matrix [6]: 2.1.4, 4.3, 4.7 (the
  shift figure was removed).
- Part III, reading it back. `versus` [3, now after the dials]: 2.4 and 3.1-3.2 (the correspondence table and the
  exact identity); of 3.4 only the two ring fits remain, run in the pair figure; the online trajectory comparison
  of 3.3 is no longer on the page. `readout` [7]: 7 (the ledger, estimate and twins figures were removed).
- Reference. `zoo` [8]: 4, 9 (the failure cards were removed). `more` [9]: 11; its trust note points to 8.
- Not to claim: 8.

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
- Sources: Pehlevan, Sengupta & Chklovskii 2018 (arXiv 1703.07914; Theorems 1-2, Algorithms 1-4); Sengupta
  et al. 2018 (NeurIPS; NSM-0/NSM-1, Prop. 1, Theorem 1); Zenari et al. 2026 (arXiv 2611.07809v1; Eqs. 2-8,
  Algorithm 1); Udell et al. (GLRM, arXiv 1410.0342) for the loss + regulariser language; Lipshutz et al.
  2023 (generalized eigenproblems; not implemented); Rozell et al. 2008 (LCA).
- Runs: Modal app `crw-nmf-lab`; run ids in `lab/results/*.json` and presets.json `generated`. Locally
  computed: `lab/results/readout_errors.json` (from the fixtures), `discrete_stability.json`,
  `identity_memory.json`. Raw Modal parts are kept outside the repository (`/data/scratch_nmf/out`).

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
