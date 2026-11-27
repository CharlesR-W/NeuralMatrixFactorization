# MATH.md: maths and numerics reference for "Neurons as Matrix Factorization Machines"

This file is the single source of truth for the site's section authors. Every claim the site makes
should be traceable to a numbered item here. Code: `nmf/` (reference implementation, numpy/scipy).
Checks: `tests/test_nmf_*.py` (`uv run pytest -q tests/test_nmf_*.py`, about 4 minutes).
Validation runs: `lab/` (jobs, run on Modal CPU containers) with compact summaries in `lab/results/`.
Preset manifest for the JS engine: `site/data/presets.json`, `site/data/fixtures/`, schema in
`site/data/README.md`.

**Tags.**
- **[proved]**: the derivation is given here; it was also re-derived independently (section 11).
- **[verified: `file::test`]**: checked numerically by that pytest (file names drop the `tests/test_nmf_` prefix).
- **[measured]**: a number from a validation run, with its seeds and source file; it describes the
  shipped datasets and parameters, nothing more general.
- **[heuristic]**: a reading that is plausible and consistent with the runs but not proved.
- **[cited]**: a published result used as stated, not re-derived here.

Plain-language rule for authors: a **[measured]** or **[heuristic]** item may be stated on the site only
with its qualifier ("in these runs", "on this dataset", "we expect").

---

## 1. Notation (fixed for every section)

| symbol | meaning |
|---|---|
| $X\in\mathbb R^{d\times T}$ | data, columns $x_t$ are samples (stimuli) |
| $Y\in\mathbb R^{k\times T}$ | responses, columns $y_t$; row $a$ is neuron $a$'s response function $f_a$ over the dataset |
| $\langle\cdot\rangle$ | mean over the $T$ samples, $\tfrac1T\sum_t$ |
| $C=\langle xx^\top\rangle$ | input second moment (**uncentred**), eigenvalues $\sigma_1>\sigma_2>\dots$ |
| $C_{yx}=\langle yx^\top\rangle,\ C_{yy}=\langle yy^\top\rangle,\ \bar y=\langle y\rangle$ | output moments |
| $K=X^\top X$ | input similarity (Gram) matrix, $T\times T$ |
| $\mathbf 1$ | all-ones $T$-vector; $K_\alpha=K-\alpha\mathbf 1\mathbf 1^\top$ is the shifted similarity |
| $W\in\mathbb R^{k\times d}$ | feedforward weights (Hebbian) |
| $M\in\mathbb R^{k\times k}$, symmetric | lateral weights; the recurrent connection is $-M$ (anti-Hebbian) |
| $\theta\in\mathbb R^k$ | adaptive threshold (bias); present when $\alpha>0$ |
| $\psi$ | activity penalty: signed ($0$), nonneg ($\iota_{y\ge0}$), l1 ($\lambda\|y\|_1$), nonneg_l1 ($\iota_{y\ge0}+\lambda\mathbf 1^\top y$) |
| $\beta$ | feedforward decay; $\gamma$ lateral gain / covariance target; $p\ge1$ lateral exponent |
| $g(M)=\gamma M^{p-1}$ | subtractive term of the lateral rule ($\gamma I$ at $p=1$, $\gamma M$ at $p=2$) |
| $\eta_W,\eta_M,\eta_\theta$ | learning rates; $\rho=\eta_M/\eta_W$ |
| $u=Wx-\theta$ | feedforward drive minus threshold |
| $k$ | number of neurons; $d$ inputs; $T$ samples |

Datasets shipped (all deterministic; `nmf/data.py`, fixtures in `site/data/fixtures/dataset_*.json`):

- **ring**: population code, $d=16$ inputs with preferred angles $\phi_i=2\pi i/16$, $T=120$ stimuli
  $\theta_t=2\pi t/120$, $x_i(\theta)\propto\exp(4(\cos(\theta-\phi_i)-1))$. Each column is rescaled to the
  same total activity $\sum_i x_i=2.186$ (a *constant-sum code*: $v^\top x_t=1$ for $v=\mathbf 1/2.186$)
  and so that $\langle\|x\|^2\rangle=1$. Spectrum of $C$: $0.2988$ (constant mode), $0.2228$ (×2),
  $0.0965$ (×2), $0.0260$ (×2), $0.0047$ (×2), … Similarity $K(\Delta\theta)$: 1, 0.775, 0.369, 0.115,
  0.026, 0.002 at 0°, 30°, 60°, 90°, 120°, 180°.
- **gauss**: $d=8$, $T=400$, Gaussian samples whitened exactly and rotated, so the *sample* second
  moment is exactly $V\,\mathrm{diag}(3,2,1.3,0.8,0.4,0.2,0.1,0.05)\,V^\top$ [verified:
  `spectrum::test_sample_spectrum_is_exact`]. Every spectral prediction is then exact for the sample.
- **rotation** (section 6): state $z_t\in\mathbb R^8$; dims 1-2 rotate with unit amplitude,
  phase step $\omega=2\pi/25$ plus phase noise 0.05 rad; dims 3-8 are i.i.d. $N(0,0.5^2)$ each step.
  Past/future increments $p_t=z_{t+1}-z_t$, $f_t=z_{t+3}-z_{t+2}$ ($\tau=1,\zeta=2$, no shared noise),
  $T=400$.

---

## 2. One circuit, three dials

### 2.1 The saddle function and what it optimises

$$
\mathcal L(W,M,\theta;Y)=\frac\beta2\|W\|_F^2-S(M)-\frac{\beta}{2\alpha}\|\theta\|^2
+\Big\langle \tfrac12 y^\top My-y^\top Wx+\theta^\top y+\psi(y)\Big\rangle ,
$$
$$
S(M)=\frac{\gamma}{2p}\operatorname{tr}M^p\ (p>1,\ M\succ0),\qquad S(M)=\frac\gamma2\operatorname{tr}M\ (p=1),
$$
minimised over $Y$ and $W$, maximised over $M$ and $\theta$ (the $\theta$ terms only when $\alpha>0$).

**2.1.1 [proved; verified: `objective::test_reduced_objective_is_saddle_value`]** At fixed $Y$ the inner
optima are $W_*=C_{yx}/\beta$, $\theta_*=\alpha\bar y/\beta$, $\gamma M_*^{p-1}=C_{yy}$, and substituting
gives the reduced objective
$$
J(Y)=-\frac1{2\beta}\big(\|C_{yx}\|_F^2-\alpha\|\bar y\|^2\big)+\frac{\gamma(p-1)}{2p}\operatorname{tr}\big[(C_{yy}/\gamma)^{p/(p-1)}\big]+\langle\psi(y)\rangle\qquad(p>1).
$$
Derivation: complete the square in $W$ and in $\theta$; the $M$-term is the convex conjugate
$S^*(C_{yy}/2)$, maximised where $\nabla S(M)=C_{yy}/2$. (Caveat from the independent check: on the
open cone $M\succ0$ the supremum is not attained when $C_{yy}$ is singular, e.g. $Y=0$; the value is
unchanged.)

**2.1.2 [proved; verified: `objective::test_quadratic_objective_is_gram_mismatch`]** At $p=2$,
$$
J(Y)=\frac1{4\gamma T^2}\Big\|\tfrac\gamma\beta K_\alpha-Y^\top Y\Big\|_F^2+\langle\psi\rangle+\text{const}(X),
$$
so the circuit fits the Gram matrix of its responses to the shifted input similarity, and
$Y^\top Y=\sum_a f_af_a^\top$: **each neuron contributes one rank-one tile** $f_af_a^\top$. With
$\beta=\gamma=1$ the target is $K_\alpha$ itself. This is the similarity-matching objective of
Pehlevan, Sengupta & Chklovskii (2018, arXiv 1703.07914) plus the shift of Sengupta et al. (2018).

**2.1.3 [proved; verified: `objective::test_whitening_multiplier_gives_constraint`]** At $p=1$,
$\sup_{M\succeq0}\tfrac12\operatorname{tr}[M(C_{yy}-\gamma I)]$ is $0$ if $C_{yy}\preceq\gamma I$ and $+\infty$
otherwise; over all symmetric $M$ it is finite only at $C_{yy}=\gamma I$. So the rule
$\Delta M\propto C_{yy}-\gamma I$ is a Lagrange multiplier for a covariance constraint (whitening).

**2.1.4 The shift is a negative-variance constant input [proved].** $\tfrac{\alpha}{2\beta}\|\bar y\|^2=\max_\theta[\theta^\top\bar y-\tfrac\beta{2\alpha}\|\theta\|^2]$:
the threshold $\theta$ behaves exactly like an extra column of $W$ fed by a constant input of
"magnitude" $i\sqrt\alpha$; it cannot be absorbed into $X$ for $\alpha>0$, which is why the shifted
circuit needs its own bias $\theta$.

### 2.2 Fast activity: the neuron's f-I curve

For fixed synapses each sample's response solves the strictly convex problem (for $M\succ0$)
$$
y=\arg\min_y\ \tfrac12y^\top My-y^\top u+\psi(y),\qquad u=Wx-\theta .
$$
A neural dynamics with this fixed point is $\dot y=-y+\operatorname{prox}_\psi\big(y-(My-u)\big)$ (its fixed
points are exactly the optima; an LCA-type circuit [cited: Rozell et al. 2008]). The reference code
does not simulate an ODE: any convergent solver gives the same unique optimum. The reference solver is cyclic coordinate descent; the coordinate map is the
**f-I curve**, a function of the net drive $h_a=u_a-\sum_{b\ne a}M_{ab}y_b$:

**2.2.1 [proved; verified: `objective::test_coordinate_response_is_argmin`]**

| $\psi$ | response $y_a$ | |
|---|---|---|
| signed | $h_a/M_{aa}$ | linear |
| nonneg | $[h_a]_+/M_{aa}$ | rectified |
| l1 | $\operatorname{sign}(h_a)[\,|h_a|-\lambda]_+/M_{aa}$ | soft threshold |
| nonneg_l1 | $[h_a-\lambda]_+/M_{aa}$ | threshold-linear |

The threshold acts on the *drive* ($\lambda$), not on $M_{aa}\lambda$. The gain (f-I slope) is
$1/M_{aa}$: **the self-weight sets the gain**, and $M_{aa}=\langle y_a^2\rangle/\gamma$ at a $p=2$ fixed
point, so a neuron with more power has lower gain (homeostasis).

Inference residual (stopping rule, all engines): $r=\max_{a,t}|y-\operatorname{prox}_\psi(y-(My-u))|$,
zero exactly at the optimum [verified: `objective::test_activity_solver_meets_kkt`].

### 2.3 Slow plasticity: the rules are gradients of the saddle

$$
\Delta W=\eta_W\big(\langle yx^\top\rangle-\beta W\big),\quad
\Delta M=\eta_M\big(\langle yy^\top\rangle-g(M)\big),\quad
\Delta\theta=\eta_\theta\big(\alpha\langle y\rangle-\beta\theta\big),
$$
i.e. descent in $W$ and ascent in $M,\theta$ on $\mathcal L$ (rates absorb positive constants)
**[proved]**. $W$ is Hebbian; because the connection is $-M$, the correlation term in $\Delta M$ is
anti-Hebbian. "Batch" uses the moments over all $T$ samples; "online" uses one sample's $yx^\top$,
$yy^\top$, $y$ per update (section 2.5).

**Locality.** $\beta W$ and $\gamma M$ are synapse-local. $\gamma I$ (whitening) is local. For
$p\notin\{1,2\}$, $M^{p-1}$ is a **matrix power** (needs the eigendecomposition of $M$), so the
p-family is not a local rule; an entrywise power would be local but is a different rule (not studied).

### 2.4 Parameter ↔ objective term (lookup table for the site)

| circuit parameter | where it acts | objective term it is the gradient or multiplier of | effect (tag) |
|---|---|---|---|
| feedforward decay $\beta$ | $\Delta W\propto C_{yx}-\beta W$ | $R(W)=\tfrac\beta2\|W\|^2$; conjugate $-\tfrac1{2\beta}\|C_{yx}\|^2$ | scales the target to $(\gamma/\beta)K_\alpha$ [proved] |
| lateral decay gain $\gamma$ ($p=2$) | $\Delta M\propto C_{yy}-\gamma M$ | $S(M)=\tfrac\gamma4\|M\|^2$; conjugate $\tfrac1{4\gamma}\|C_{yy}\|^2$ | output scale; target $(\gamma/\beta)K_\alpha$ [proved] |
| covariance target $\gamma I$ ($p=1$) | $\Delta M\propto C_{yy}-\gamma I$ | multiplier of $C_{yy}\preceq\gamma I$ (or $=$) | whitening [proved] |
| exponent $p$ | $\Delta M\propto C_{yy}-\gamma M^{p-1}$ | $S_p=\tfrac{\gamma}{2p}\operatorname{tr}M^p$; conjugate $\propto\operatorname{tr}C_{yy}^{p/(p-1)}$ | output variance $\gamma(\sigma/\beta)^{p-1}$ [proved] |
| similarity shift $\alpha$ | $\Delta\theta\propto\alpha\bar y-\beta\theta$ | $\tfrac{\alpha}{2\beta}\|\bar y\|^2$, i.e. $K\to K-\alpha\mathbf 1\mathbf 1^\top$ | narrower, more separated fields [measured, 4.3] |
| adaptive threshold $\theta$ | drive $u=Wx-\theta$ | dual variable of the shift term; $\theta_*=(\alpha/\beta)\bar y$ | threshold tracks $\alpha\times$ mean rate [proved] |
| fixed threshold $\lambda$ | f-I curve offset | $\lambda\langle\|y\|_1\rangle$ or $\lambda\langle\mathbf 1^\top y\rangle$ | sparser, narrower fields; units can fall silent [measured, 4.4-4.5] |
| rectification | $y=[\cdot]_+$ | indicator $\iota_{y\ge0}$ | admissible Grams are completely positive [proved] |
| gain $1/M_{aa}$ | f-I slope | $M_{aa}$ is the self-term of $\tfrac12y^\top My$ | $=\gamma/\langle y_a^2\rangle$ at $p=2$ [proved] |
| leak / ridge $\varepsilon$ (not shipped) | $y=h/(M_{aa}+\varepsilon)$ | $\tfrac\varepsilon2\langle\|y\|^2\rangle$, equivalent to $K\to K-\varepsilon TI$ | removes self-similarity [proved] |
| activity budget $\|y_t\|^2\le b$ (not shipped) | per-sample multiplier (fast divisive inhibition) | NSM-1 constraint of Sengupta et al. (2018) | not implemented here |
| learning rates $\eta_W,\eta_M,\eta_\theta$ | step sizes | none: they set speed and stability, not the fixed point | [proved; 4.2.4] |

### 2.5 Conventions shared with the JS engine

- **Batch step**: $Y=$ infer(current $W,M,\theta$; all $T$ samples), warm-started from the previous
  step's $Y$; then $W,M,\theta$ are updated simultaneously from the moments of $Y$; $M$ is
  re-symmetrised.
- **Online step**: one sample at a time, in a fresh Fisher-Yates order per epoch (mulberry32 PRNG,
  stream 3), activity solved from rest $y=0$, then the single-sample update. One epoch = $T$ updates.
- **Positive definiteness.** $p=2$: $M_{n+1}=(1-\eta_M\gamma)M_n+\eta_MC_{yy}\succ0$ whenever
  $\eta_M\gamma<1$ and $M_0\succ0$ [proved]. $p<2$ (incl. whitening): not automatic; a large step can
  make $M$ indefinite. The code stops with `M_not_pd` and the manifest's rates avoid it [measured].
- **Dormant units.** A unit that falls silent on every sample has $\Delta W_a=-\eta\beta W_a$,
  $\Delta M_{a\cdot}=-\eta\gamma M_{a\cdot}$, $\Delta\theta_a=-\eta\beta\theta_a$: its weights shrink
  geometrically **with their shape intact**, so in exact arithmetic it could revive if the others
  change. Numerically its self-weight underflows; units with $M_{aa}\le10^{-12}\max_bM_{bb}$ are held at
  $y=0$ (constrained $\psi$ only) [proved for the shrinkage; the cut-off is a convention].
- With $\alpha=0$ the same threshold rule makes any stale $\theta$ decay to 0 (relevant after a warm
  start from a shifted state).

---

## 3. Neuron versus algorithm (plan section 3)

### 3.1 The factor-space gradient is the circuit's drive with ideal synapses

**[proved; verified: `objective::test_factor_gradient_is_drive_at_optimal_synapses`]**
$$
T\,\frac{\partial J_{\rm smooth}}{\partial y_t}=M_*(Y)\,y_t-W_*(Y)\,x_t+\theta_*(Y),\qquad M_*=(C_{yy}/\gamma)^{1/(p-1)} .
$$
So proximal gradient on $J$ in factor space, $y_t\leftarrow\operatorname{prox}_{s\psi}(y_t-s\,G_t)$, is "the
circuit with infinitely fast synapses and one activity step per sweep". The circuit is the opposite
limit: fast activity, slow synapses. One iterate step uses all $T$ samples (the $T\times T$ similarity
enters through the moments).

### 3.2 Exact identity: the batch circuit is a preconditioned factorization algorithm

Conditions: batch mode, exact inference, $\eta_W=\eta_M=\eta_\theta=\eta$, $\beta=\gamma=1$, $p=2$,
$0\le\eta<1$. Let $G(Y)=C_{yy}Y-C_{yx}X+\alpha\bar y\mathbf 1^\top$ $(=T\,\partial J_{\rm smooth}/\partial Y)$ and
$H_n=W_nX-\theta_n\mathbf 1^\top-M_nY_n$ (column $t$ is the subgradient of $\psi$ selected at $y_{nt}$).

**3.2.1 [proved; verified: `identity::test_constrained_identity_with_memory`]** For every $\psi$,
$$
M_{n+1}(Y_{n+1}-Y_n)+\eta\,G(Y_n)+H_{n+1}-(1-\eta)H_n=0,\qquad M_{n+1}=(1-\eta)M_n+\eta\,C_{yy}(Y_n).
$$
Derivation: the three simultaneous updates give, column by column,
$u_{n+1}=(1-\eta)u_n+\eta(C_{yx}x-\alpha\bar y)$; substitute $u_n=M_ny_n+h_n$ (the KKT condition at step
$n$) and $M_{n+1}y_n=(1-\eta)M_ny_n+\eta C_{yy}y_n$ to get $u_{n+1}=M_{n+1}y_n-\eta G_n+(1-\eta)h_n$, then
use the KKT condition at step $n+1$, $u_{n+1}=M_{n+1}y_{n+1}+h_{n+1}$.

**3.2.2 Signed outputs [proved; verified: `identity::test_signed_circuit_is_ema_preconditioned_gradient_descent`,
`identity::test_signed_shifted_identity`].** $H\equiv0$, so
$$
\boxed{Y_{n+1}=Y_n-\eta\,M_{n+1}^{-1}\,G(Y_n),\qquad M_{n+1}=(1-\eta)M_n+\eta\,C_{yy}(Y_n)}
$$
exactly, for any $\eta\in[0,1)$ (machine precision over 120-200 steps, $\eta$ up to 0.4). **The lateral
weights are a running average of the output covariance used as a preconditioner, and the feedforward
weights are not needed at all on the training set.** (This is gradient descent on $J$ with an
exponential-moving-average second-moment preconditioner, the same family as Adam/Shampoo-style
methods; the analogy is [heuristic].)

**3.2.3 Constrained outputs.** The circuit equals the preconditioned proximal step
$y_{n+1}=\arg\min\tfrac12y^\top M_{n+1}y-y^\top(M_{n+1}y_n-\eta G_n+(1-\eta)h_n)+\psi(y)$ [proved]. The extra
**memory term** $(1-\eta)h_n$ vanishes on coordinates that were active (for nonneg) and carries the
previous sub-threshold drive of silent units: silent neurons decide to switch on from a slowly moving
drive, not from the instantaneous gradient. Dropping it (the plain "EMA" proximal iterate) changes
trajectories by 15-34% (max code difference over 300 steps, seed 3; `lab/results/identity_memory.json`)
on the ring states but reaches nearly the same objective (relative difference ≤ 1.1e-3) [verified:
`identity::test_constrained_identity_with_memory`; measured: mean Gram misfit ≤ 2.2% over the
correspondence runs, `lab/results/correspondence.json`].

**3.2.4 The identity needs $\beta=\gamma$ and $\rho=1$ [proved; verified:
`identity::test_first_order_identity_unequal_gains_fails`].** With unequal rates or gains the update of
$F=M^{-1}W$ picks up a term $(\eta_M\gamma-\eta_W\beta)F$ that is not a function of $Y$.

### 3.3 Online epoch ↔ batch step

**[heuristic, first order]** If the activities were frozen over an epoch, $T$ online updates with rate
$\eta_o$ would equal one batch update with $\eta_b=1-(1-\eta_o)^T$ (the weight exponential averaging
gives to that epoch). **[measured: `lab/results/correspondence.json`, `ovb-*`; verified:
`dynamics::test_online_epoch_matches_batch_step_small_rate`]** Fitting $\eta_b=c\,(1-(1-\eta_o)^T)$ on
seed 0: $c=1.02$ at $\eta_o=0.002$ (ring shifted nonneg; held-out seeds misfit 0.7-0.9% mean, 3-4%
max), $c=0.86$-$1.07$ at $\eta_o=0.005$-$0.01$ ($\eta_b\approx0.70$-$0.87$; held-out mean misfit 1.1-7.9%, max up
to 87% on one seed, where the two runs break the ring symmetry differently early on). Misfit = mean over
checkpoints of $\|Y_c^\top Y_c-Y_i^\top Y_i\|_F/\|Y_c^\top Y_c\|_F$ (final).

**Online convergence [measured: presets.json `expected.online`; verified:
`dynamics::test_online_reaches_batch_optimum`]**: at the shipped constant rates
($\eta_o=0.01$ ring, 0.005 predictive, 300/200 epochs, 3 seeds) the online circuit ends within
$5\times10^{-4}$ (relative) of the batch objective of the same seed, with the same tiling (same number of
live units, spacing CV ≤ 0.006, same widths). On the Gaussian set ($\eta_o=0.002$, 100 epochs) the output spectrum is within ~5% and
the objective within ~1%: with a constant rate the weights fluctuate around the fixed point by an
amount that shrinks with the rate. **Say "online" on the site only with these qualifiers.**

### 3.4 The plain factorization iterate: fitted step size

Plain proximal gradient on $J$ (no preconditioner), step $s=c\,\eta$, $c$ fitted on seed 0 at the
shipped $\eta$, scored on seeds 1-4 and on $\eta/2$, $2\eta$ [measured: `lab/results/correspondence.json`;
verified: `dynamics::test_plain_iterate_fit_gauss`, `dynamics::test_plain_iterate_fit_ring_tiling`]:

| preset (circuit $\eta$, $\rho=1$) | fitted $c$ | $1/\mu$ range of $M$ at the fixed point | designated misfit (mean / max) | held-out seeds (mean) | held-out rates (mean) |
|---|---|---|---|---|---|
| gauss signed $p=2$ (0.05) | 2.19 | 0.33-1.25 | 2.4% / 42% | 0.9-1.8% | 4.8% ($\eta/2$), 0.9% ($2\eta$) |
| ring signed (0.05) | 4.18 | 3.3-38 | 9.0% / 30% | 9.2-10.6% | 11.5%, 6.7% |
| ring shifted signed (0.05) | 4.79 | 4.5-38 | 10% / 30% | 9.9-12% | 12.6%, 7.4% |
| ring nonneg (0.3) | 12.5 | 3.3-43 | 0.6% / 3.5% | 0.6-4.5% | 1.3%, **93% (diverges)** |
| ring shifted nonneg (0.3) | 14.0 | 5.1-26 | 0.6% / 6.1% | 0.8-1.3% | 2.2%, **39%** |
| ring signed sparse l1 (0.2) | 9.5 | 3.4-43 | 4.3% / 5.3% | 2.1-6.7% | 4.6%, 4.7% |
| predictive nonneg (0.3) | 8.2 | 3.5-28 | 0.2% / 4.2% | 0.1-0.6% | 0.4%, **34%** |

Reading: $s=c\eta$ is not a universal identity. The fitted $c$ absorbs the preconditioner $M^{-1}$ that
the circuit applies and plain gradient descent does not (compare its range with $1/\mu$), so it differs
by a factor ~6 between presets, fits badly where the retained spectrum is spread (ring signed, ~10%),
and fails at $2\eta$ where plain gradient descent with $s=2c\eta$ is unstable. The EMA-preconditioned
iterate of 3.2 needs no fit: exact for signed, mean misfit ≤ 2.2% for constrained.

### 3.5 Protocol per preset (for the side-by-side figure)

| item | specification |
|---|---|
| iterate initialisation | $Y_0$ = the circuit's initial code infer$(W_0,M_0,\theta_0;X)$. EMA iterate also takes $P_0=M_0$; the exact (memory) iterate also takes $H_0=W_0X-\theta_0-M_0Y_0$ |
| what each side sees per step | circuit batch: all $T$ samples' moments; circuit online: one sample (one epoch = $T$ samples); iterate: all $T$ samples (always batch) |
| x-axis | batch steps = online epochs = iterate steps |
| shared readouts | $J(Y)$; Gram error $\|(\gamma/\beta)K_\alpha-Y^\top Y\|_F/\|(\gamma/\beta)K_\alpha\|_F$; inference residual; learning residual |
| analytic column | 3.2 (exact, $\rho=1$, $\beta=\gamma=1$, $p=2$); 3.1 (gradient = drive at $W_*,M_*,\theta_*$); table 2.4 (decay ↔ penalty gradient, threshold ↔ l1 weight, shift ↔ adaptive bias) |
| fitted column | plain step $s=c\eta$ (table 3.4); online $\eta_b=c(1-(1-\eta_o)^T)$ (3.3); fit on seed 0 at the shipped rate, score on seeds 1-4 and rates $\eta/2$, $2\eta$; misfit = mean Gram distance over 41 checkpoints |
| presets with $\rho\ne1$ | gauss p-family ships $\rho=2$ (needed at $p=1$): no exact identity; only the fitted column applies (not fitted here) |

---

## 4. The zoo

Shipped parameters are in `site/data/presets.json`; numbers below quote its `expected` blocks
(5 seeds batch, 3 seeds online) unless another file is named.

### 4.1 PCA subspace (signed, $p=2$, $\alpha=0$)

- Objective: $\min_Y\|K-Y^\top Y\|_F^2$ (2.1.2). Saddle, dynamics and rules: section 2 with $\psi=0$:
  $y=M^{-1}Wx$, $\Delta W\propto yx^\top-W$, $\Delta M\propto yy^\top-M$.
- **[proved; verified: `spectrum::test_learned_spectrum_matches_prediction`]** The fixed points with
  principal filters have $F=M^{-1}W$ with orthonormal rows spanning the top-$k$ eigenspace of $C$,
  $\operatorname{eig}(M)=\sigma_{1..k}$, $C_{yy}$ with eigenvalues $\sigma_{1..k}$, $WW^\top=M^2$.
  Individual neurons are an **arbitrary rotation** $Q\in O(k)$ of the principal coordinates: the
  objective is invariant under $Y\to QY$.
- What the fields look like on the ring [measured: `ring.geometric.signed.decay`]: $k=7$ spans the
  constant mode and harmonics 1-3; each neuron is a seed-dependent mixture (2-6 sign lobes, support
  the whole ring). The output spectrum equals the input's top 7 eigenvalues for all seeds.
- Stability: see 4.2.3 ($p=2$, ring $\rho^*=0.83<\rho=1$). Converges in 230 steps to residual
  $10^{-4}$ at $\eta=0.05$.

### 4.2 Whitening and the p-family (signed)

**4.2.1 Spectrum [proved; verified: `spectrum::test_learned_spectrum_matches_prediction`,
`spectrum::test_p_family_minimises_reduced_objective`].** With $\psi=0$, $\alpha=0$, $\sigma_k>\sigma_{k+1}$,
every global minimiser of $J$ has filter row space equal to the top-$k$ eigenspace of $C$ and output
variances
$$
\boxed{s_i=\gamma\,(\sigma_i/\beta)^{p-1},\qquad i=1..k}
$$
(up to an output rotation $Q$). Derivation: write $Y=AX$ (components outside the row space of $X$
only raise $C_{yy}$); for fixed output variances the trace inequality aligns the filters with the
eigenvectors; the objective separates into $-\tfrac{s\sigma}{2\beta}+\tfrac{\gamma(p-1)}{2p}(s/\gamma)^{p/(p-1)}$
per mode, strictly convex in $s$, minimised at $(s/\gamma)^{1/(p-1)}=\sigma/\beta$. With unit gains this
is the outline's $s=\lambda^{p-1}$ (**the GPT claim holds**, with $\lambda$ the uncentred input
variance): $p=2$ projection ($s=\sigma$), $p\to1^+$ whitening ($s\to\gamma$), $p>2$ sharpening
($s_i/s_j=(\sigma_i/\sigma_j)^{p-1}$). The global value is $-\sum_{i\le k}\sigma_i^p/(2p)$ (unit gains).

**4.2.2 Fixed points of the circuit [proved; verified: same test].** With $y=M^{-1}Wx$, the stationarity
conditions $FC=\beta MF$, $FCF^\top=\gamma M^{p-1}$ imply: $F$ has full row rank; its rows span an
invariant subspace of $C$ (so $k$ eigenvectors); $\operatorname{eig}(M)=\sigma_i/\beta$ **for every $p$**;
$WW^\top=(\gamma/\beta)M^p$. Every choice of $k$ eigenvectors gives a fixed point; only the principal
one is stable (4.2.3). The whitening endpoint $p=1$ is handled exactly with $g=\gamma I$; as
$p\to1^+$, $M^{p-1}\to I$ for $M\succ0$, and the validated grid $p\in\{1,1.25,\dots,3\}$ shows the
spectrum moving continuously.

**4.2.3 Stability [proved; verified: `spectrum::test_stability_threshold`,
`spectrum::test_non_principal_fixed_point_unstable`, `spectrum::test_psc_translation`].** For the
continuous-time flow $\dot W=C_{yx}-\beta W$, $\dot M=\rho(C_{yy}-\gamma M^{p-1})$ with exact inference:
1. a fixed point on a non-principal eigenspace has a growing mode $\beta(\sigma_\ell/\sigma_i-1)>0$
   (an omitted direction $\ell$ with larger variance than a retained $i$);
2. at the principal fixed point, apart from the $k(k-1)/2$ neutral rotation modes, it is linearly
   stable iff
$$
\boxed{\rho=\frac{\eta_M}{\eta_W}>\rho^*=\max_{i<j\le k}\frac{\beta^{p-1}(\sigma_i-\sigma_j)^2}{\gamma(\sigma_i^p+\sigma_j^p)}} .
$$
Derivation sketch (appendix A): in the eigenbasis each retained pair $(i,j)$ gives a closed 3-variable
block $(\delta W_{ij},\delta W_{ji},\delta M_{ij})$ with one zero root (rotation); the other two roots
have product $\propto\rho\beta\gamma(\mu_i^p+\mu_j^p)-\beta^2(\mu_i-\mu_j)^2$ and negative sum whenever
the product is positive; diagonal blocks always decay. At $p=2$ and $p=1$ this reproduces PSC
Theorems 1 and 2 after translating their convention ($\dot W=2(C_{yx}-W)$, $\tau\dot M=\dots$, so
$\rho=1/(2\tau)$). Consequences: at $p=2$ with unit gains $\rho^*<1$ always, so equal rates are safe; at
$p=1$ $\rho^*$ can exceed 1: on the Gaussian set $\rho^*=1.27$, and equal rates do not converge
[verified: `spectrum::test_whitening_equal_rates_fails_on_spread_spectrum`; shipped as the replay
`gauss.signed.whiten_rho1`]. $\rho^*$ for the Gaussian set: 1.27 ($p=1$), 0.82 (1.5), 0.50 (2), 0.18 (3);
ring ($k=7$): 0.23 ($p=1$), 0.44 (1.5), 0.83 (2). This is local, not a global convergence theorem.

**4.2.4 Discrete step size [measured: `lab/results/discrete_stability.json`; verified:
`dynamics::test_shipped_rates_inside_discrete_stability`, `dynamics::test_ring_whitening_large_rate_fails`].**
The batch update is an Euler step of the flow, stable at the fixed point iff
$\eta_W<\min_\lambda -2\operatorname{Re}\lambda/|\lambda|^2$ over the non-neutral Jacobian eigenvalues.
Whitening is stiff when the retained spectrum is spread: the fast rate scales like $1/\sigma_{\min}$.
Ring $k=7$: bound 0.026 at $p=1$ (shipped 0.005; from random starts $\eta=0.01$ converged in 4/5 seeds,
0.02 in 0/5, [measured: `lab/results/ring_k7_scan.json`, `S-p1.0-*`]), 0.14 at $p=1.5$ (shipped 0.05),
1.0 at $p=2$. Gaussian set ($\rho=2$): 0.55 ($p=1$) down to 0.072 ($p=3$); shipped 0.05.

**4.2.5 What the site may say.** "Changing only the lateral rule from decay ($yy^\top-M$) to a target
($yy^\top-I$) keeps the subspace and flattens the output spectrum; the p-family interpolates with
$s=\sigma^{p-1}$." Do not say the p-family is a local rule (2.3). Do not use the ring for $p>2$ (section 8).

### 4.3 Nonnegative similarity matching and tiling on the ring

- Objective: $\min_{Y\ge0}\|K_\alpha-Y^\top Y\|_F^2$ ($p=2$, $\beta=\gamma=1$). Saddle and rules as in
  section 2 with $\psi=\iota_{y\ge0}$ and the threshold $\theta$; the f-I curve is the rectifier.
- **[proved]** Nonnegative factors make $Y^\top Y$ completely positive; rotations $Y\to QY$ no longer
  preserve admissibility except permutations, so the rotation freedom of 4.1 is gone. Orthogonal
  nonnegative responses have disjoint supports.
- **[cited: Sengupta et al. 2018 Prop. 1]** For the NSM-1 variant (per-sample budget, not our
  quartic objective) optimal fields satisfy $[K_\alpha f_a]_+=\Lambda f_a$. **Our objective is the quartic
  NSM-0-type**: no closed form is claimed here for its fields.
- What the fields look like [measured: presets.json, 5 seeds, $k=7$]:

| state | $\alpha$, $\lambda$ | live | spacing CV | support width (median) | major lobes |
|---|---|---|---|---|---|
| `ring.geometric.nonneg.decay` | 0, 0 | 7/7 | ≤ 2.3e-4 | 255° (255-258) | 1 (plus ripples below 5% of peak) |
| `ring.shifted.nonneg.decay` | 0.2, 0 | 7/7 | ≤ 3e-4 | 120° | 1 |
| α sweep (`lab/results/ring_k7_scan.json`, N-*) | 0.1 / 0.2 / 0.3 | 7/7 | ≤ 1e-3 | 135° / 120° / 108° | 1 |

  All seeds reach the same objective (to $10^{-8}$ relative) and an evenly spaced tiling whose position on the
  ring is set by the seed (the code has rotational symmetry of period 22.5°, so a global rotation is
  only approximately free) [measured]. Fields are single bumps whose support shrinks as $\alpha$
  grows: the shift makes distant pairs' target similarity negative, which nonnegative tiles can only
  meet by not overlapping [heuristic explanation].
- **Caveat [measured: `lab/results/ring_k9_scan.json`]**: with $k=9$ at $\alpha=0$ the spacing is not
  pinned down: four seeds reach the same objective to 6 digits with spacing CV 0.10-0.17 and support
  ≈ 260°, still drifting after 20000 steps. "Positivity alone tiles evenly" is therefore not general;
  for $k=9$ the shift ($\alpha\ge0.1$) was needed for an even tiling. We ship $k=7$.
- Gram error stays large (0.37 at $\alpha=0.2$): a nonnegative rank-7 Gram cannot match the negative
  entries of $K_\alpha$ [measured].
- Convergence [measured]: $\eta=0.3$ ($\rho=1$): residual $10^{-4}$ in 370-610 steps ($\alpha=0$),
  180-200 ($\alpha=0.2$). The pilot's slow, $\kappa=1$ problem (4/10 seeds in its cap) was a different
  objective and is not inherited; with $\rho=0.5$ units die (scan2/3, `*-r0.5`), so $\rho\ge1$ is used.

### 4.4 Signed sparse (l1)

- Objective: $\tfrac1{4T^2}\|K-Y^\top Y\|_F^2+\lambda\langle\|y\|_1\rangle$; f-I curve = soft threshold; rules as
  in section 2.
- Shipped: $\lambda=0.002$, $\alpha=0$, $k=7$, random start with $w_{\rm scale}=0.5$, $\eta=0.2$
  [measured, `ring.geometric.l1.decay`]: fields are **single bumps of either sign** (the sign of a unit
  is arbitrary: $y_a\to-y_a$, $W_a\to-W_a$, $M_{a\cdot}\to-M_{a\cdot}$ off the diagonal is a symmetry);
  fraction of negative responses 0-0.72 across seeds. 7 live units in 4/5 seeds, **6 in one** (a unit
  fell silent and stayed silent; objective $-0.049206$ vs $-0.049213$). Support 213° (258° in the 6-unit
  seed), spacing CV ≤ 1e-4. Larger $\lambda$ silences more units: 6 live at 0.005, 5-6 at 0.01
  (`lab/results/ring_k7_scan.json`, L-*). Steps to residual $10^{-4}$: 940-2100.
- Heuristic reading: the l1 penalty breaks the rotation freedom of 4.1 in favour of localized
  combinations of the harmonics, and makes it cheaper to drop a unit than to share power across many.
- With the shift ($\alpha=0.2$) l1 gives seed-dependent solutions: not shipped (section 8).

### 4.5 Nonnegative sparse (nonneg_l1)

- Objective: $\tfrac1{4T^2}\|K_\alpha-Y^\top Y\|^2+\lambda\langle\mathbf 1^\top y\rangle$, $Y\ge0$; f-I curve
  $[h-\lambda]_+/M_{aa}$; the effective threshold is $\lambda+\theta_a$.
- **Warm start is essential [measured]**: from the converged dense tiling, 5/5 seeds keep all 7 units;
  from random starts ($w_{\rm scale}=0.5$) 1-3 units fall silent in most seeds
  (`lab/results/ring_k7_scan.json`, NL-rand-*). The manifest therefore defines these states as
  "learn the dense state, then switch $\lambda$ on".
- Widths [measured]: $\alpha=0$: 255° → 156° ($\lambda=0.005$, shipped), 147° (0.01), 132° (0.02);
  $\alpha=0.2$: 120° → 117° (0.005), 111° (0.01, shipped), 102° (0.02); 7 live, CV ≤ 1e-3, residual
  $10^{-4}$ within 20-40 steps after the switch.

### 4.6 The 2×2 on the ring ($k=7$, $\alpha=0$, decay)

| | dense | sparse |
|---|---|---|
| signed | harmonics 0-3 in an arbitrary rotation; whole-ring support | single bumps of arbitrary sign, 213°; may lose a unit |
| nonneg | 7 even bumps, 255° | 7 even bumps, 156° (warm start) |

Honest limits: positivity gives localized fields here because the code's similarity is already local
($K=0.115$ at 90°); on the cos/sin ring (Sengupta's $d=2$ case) the unshifted similarity is negative
beyond 90°, a different situation not shipped. Positivity alone did not give an even tiling at $k=9$
(4.3).

### 4.7 Predictive similarity (plan section 6): fixed predictive features

**4.7.1 Construction (Zenari et al. 2026, Eqs. 5-8) [proved; verified:
`objective::test_predictive_features_factorise_GG`].** With $P,F\in\mathbb R^{n\times T}$ the past and
future increments, $C_{pp}=PP^\top/T$ etc. (same-batch, uncentred), $G=P^\top C_{pp}^{-1}C_{pf}C_{ff}^{-1}F$ is
generally nonsymmetric, and
$$
GG^\top=T\,(BP)^\top(BP),\qquad B=C_{ff}^{-1/2}C_{fp}C_{pp}^{-1}.
$$
So the ordinary nonnegative circuit fed the **fixed** features $\tilde x_t=Bp_t$ fits $GG^\top/T$ (the
paper fits $GG^\top$; the factor $T$ is a scale, and the site rescales inputs to $\langle\|x\|^2\rangle=1$
anyway). The eigenvalues of $\langle\tilde x\tilde x^\top\rangle$ are the squared canonical correlations.
$B$ needs $C_{pp}^{-1}$ and $C_{ff}^{-1/2}$: **this is where the nonlocal statistics live; it is computed
offline**. The site's version is a demonstration with fixed predictive features, not the paper's
learning rule. A nonnegative factorization of $GG^\top$ need not be exact (it can have negative entries).

**4.7.2 The toy [measured: presets.json; `lab/results/predictive_controls.json`].** Canonical
correlations: 0.966, 0.959 (the rotation) and 0.29, 0.26, 0.16, 0.07, 0.06, 0.03 (spurious, finite
$T$). In the raw increments the nuisance dims carry 98% of the variance. Nonnegative circuit, $k=6$,
$\alpha=0$, $\eta=0.3$:

| input similarity | phase lock (mean resultant of each unit over the rotation phase) | population decode error (chance 90°) |
|---|---|---|
| predictive $GG^\top$ (`rotation.predictive.nonneg.decay`) | 0.876-0.877 (5 seeds; 0.88 on a second data seed) | 2.9° |
| control: pairing shuffled (`rotation.shuffled.nonneg.decay`, shuffle 0) | 0.57 | 48-50° |
| control: same, 8 shuffles × 2 data seeds | 0.27-0.59 (median 0.44-0.48) | 39-73° |
| control: raw increments $P^\top P$ (`rotation.increments.nonneg.decay`) | 0.04-0.06 | 84-86° |

Reading: each predictive unit covers an arc of the rotation phase, i.e. a set of increments with a
shared predictive direction. Geometry alone (raw increments) tiles the high-variance nuisance
directions instead. The shuffled control loses most but not all of the effect [verified:
`dynamics::test_shuffled_control_is_weaker_but_not_chance`]: whitening the past equalises signal and
nuisance, and a random coherence matrix still passes some of the ring structure. The site must show the
control's spread, not only shuffle 0.
- Signed factors of $GG^\top$ with $k=2$ (`rotation.predictive.signed.decay`) span the canonical
  subspace: $R^2$ of a cos/sin fit to the phase 0.96 [measured].
- Online ($\eta_o=0.005$, 200 epochs): phase lock 0.875-0.876 [measured].

---

## 5. Stability and timescales: shipped states

| state | $k$ | $\eta_W$ | $\rho$ | $\rho^*$ (signed, 4.2.3) | local $\eta$ bound | steps to residual $10^{-4}$ (5 seeds) |
|---|---|---|---|---|---|---|
| ring geometric signed decay | 7 | 0.05 | 1 | 0.83 | 1.0 | 230 |
| ring geometric signed whiten | 7 | 0.005 | 1 | 0.23 | 0.026 | 1930-1970 |
| ring geometric signed p=1.5 | 7 | 0.05 | 1 | 0.44 | 0.14 | 220 |
| ring shifted signed decay | 7 | 0.05 | 1 | – | – | 240 |
| ring geometric nonneg | 7 | 0.3 | 1 | – | – | 370-610 |
| ring shifted nonneg | 7 | 0.3 | 1 | – | – | 180-200 |
| ring geometric l1 | 7 | 0.2 | 1 | – | – | 940-2100 |
| ring nonneg_l1 (geometric / shifted, after warm start) | 7 | 0.2 | 1 | – | – | 30 / 20 |
| predictive nonneg | 6 | 0.3 | 1 | – | – | 450-1830 |
| predictive signed | 2 | 0.05 | 1 | ≈0 | 1.0 | 220-230 |
| gauss p ∈ [1, 3] | 4 | 0.05 | 2 | 1.27 … 0.18 | 0.55 … 0.072 | 220-350 |

Fast timescale: inference to $10^{-12}$ per batch step (warm-started coordinate descent). The site's
"fast activity, slow synapses" is implemented as exact inference per step, not as a simulated ODE.

---

## 7. Reading the weights from $W$ and $M$ (plan section 7)

Inputs are listed for every readout; "the code" means the stimulus encoding (here the ring code's
preferred angles $\phi_i$ and its constant-sum vector $v$), not the data distribution.

### 7.1 Exact readouts, signed linear circuit ($\alpha=0$)

At any fixed point of the $W$ rule with exact inference, whatever the lateral rule
**[proved; verified: `readout_signed::test_exact_readouts`]**:
- filters $F=M^{-1}W$ ($y=Fx$; any state);
- output covariance $C_{yy}=\beta\,WW^\top M^{-1}$ (needs $\beta$);
- $WW^\top$ and $M$ commute (since $C_{yy}$ is symmetric); a nonzero commutator certifies "not a fixed point";
- the retained part of the input covariance: $P_WCP_W=\beta\,W^\top(WW^\top)^{-1}MW$ (full row rank; needs
  $\beta$), and $\operatorname{eig}(M)=\sigma_i/\beta$: **$M$'s spectrum reads out the input variances of
  the retained subspace, for every $p$**.

### 7.2 Exact readouts, constrained activities

**What a $W$ row is [proved].** $W_{a\cdot}=\langle y_ax^\top\rangle/\beta$: the response-weighted sum of input
vectors, $=(\bar y_a/\beta)\times$ the response-weighted *mean* input. On the ring code, $W_{ai}$ as a
function of input preference $\phi_i$ is the field smoothed by the input tuning curve. Its circular
mean $\arg\sum_iW_{ai}e^{i\phi_i}$ equals the field's response-weighted circular mean over stimulus
angle, up to the code's aliasing (measured < $10^{-5}$°), **not the peak**: they agree only for
symmetric fields [verified: `readout_nonneg::test_w_row_centre_is_field_circular_mean`,
`readout_nonneg::test_w_row_centre_differs_from_peak_for_skewed_field` (a skewed field: 15°+ apart)].

**What an $M$ entry is [proved].** At $p=2$, $M_{ab}=\langle y_ay_b\rangle/\gamma$: **uncentred**
co-activation (overlap of fields $a$ and $b$, not a correlation coefficient). $M_{aa}=$ field power
$=\gamma/$gain. $M_{ab}/\sqrt{M_{aa}M_{bb}}$ is the cosine similarity of the fields. It orders
neighbours when fields are equally shaped translates [heuristic in general; verified for the shipped
tilings: the two largest normalised entries of each row are the two nearest centres, 7/7 units,
`readout_nonneg::test_coactivation_orders_neighbours`]. With unequal shapes it mixes overlap with
amplitude.

**The KKT gap [proved; verified: `readout_nonneg::test_kkt_gap_diagonal`,
`readout_nonneg::test_kkt_gap_full_matrix_and_suppression_sign`].** At a fixed point of all three rules
with exact inference,
$$
D:=\beta\,WW^\top-g(M)\,M=\langle y\,(\theta+h)^\top\rangle,\qquad h_t=u_t-My_t\in\partial\psi(y_t).
$$
Diagonal: $D_{aa}=\theta_a\bar y_a$ (nonneg), $(\theta_a+\lambda)\bar y_a$ (nonneg_l1),
$\theta_a\bar y_a+\lambda\langle|y_a|\rangle$ (l1), $0$ (signed, $\alpha=0$). So at $\alpha=\lambda=0$,
$\beta\,\mathrm{diag}(WW^\top)=\mathrm{diag}(M^2)$ is a parameter-free check of a nonnegative fixed point.
Off-diagonal: $D_{ab}-\theta_b\bar y_a=\langle y_ah_b\rangle\le\lambda\bar y_a$ ($\le0$ for nonneg): how far
below threshold unit $b$ is held, on average, while $a$ fires.

**Mean rates and the bias [proved].** $\bar y=\beta\theta/\alpha$ (needs $\theta$ and $\alpha$). With a
constant-sum code ($v^\top x_t=1$), also $\bar y=\beta Wv$, and so $\theta=\alpha Wv$. Lifetime
sparseness $\bar y_a^2/\langle y_a^2\rangle=(\beta\theta_a/\alpha)^2/(\gamma M_{aa})$
[verified: `readout_nonneg::test_mean_rate_alpha_and_lambda_readouts`,
`readout_nonneg::test_lifetime_sparseness_readout`].

**Frozen fields need the bias.** Fields over probe stimuli are $\arg\min\tfrac12y^\top My-y^\top(Wx-\theta)+\psi$:
inputs $W$, $M$, **$\theta$** and the probe encoding. Dropping $\theta$ widens every field
[verified: `readout_nonneg::test_frozen_inference_needs_the_bias`].

### 7.3 Conditional estimates (assumed family, identifiability condition)

| estimate | assumed family | formula (inputs) | identifiable iff | tag |
|---|---|---|---|---|
| $p$, gains known | signed, $\Delta W\propto C_{yx}-\beta W$, $\Delta M\propto C_{yy}-\gamma M^{p-1}$ | $p=\log(\beta\omega_i/\gamma)/\log\mu_i$, $\mu_i=\operatorname{eig}M$, $\omega_i$ = $WW^\top$ in $M$'s eigenbasis | some $\mu_i\ne1$ | proved; verified `readout_signed::test_estimate_p` |
| $p$ and $\gamma/\beta$ | same, gain unknown | slope and intercept of $\log\omega_i=\log(\gamma/\beta)+p\log\mu_i$ | $M$ has ≥ 2 distinct eigenvalues | proved; verified same |
| $\alpha$ | adaptive threshold, $\eta_\theta=\eta_W$, constant-sum code | $\alpha=\theta_a/(Wv)_a$ ($W$, $\theta$, $v$) | some $(Wv)_a\ne0$ (a live unit) | proved; verified `readout_nonneg::test_mean_rate_alpha_and_lambda_readouts` |
| $\lambda$ | nonneg_l1 | $\lambda=D_{aa}/\bar y_a-\theta_a$ with $\bar y_a=\beta(Wv)_a$ ($W$, $M$, $\theta$, $v$, $\beta,\gamma$) | a live unit | proved; verified same |

**The $\alpha$ readout holds along any trajectory [proved; verified:
`dynamics::test_alpha_readout_holds_along_any_trajectory`]**: with $\eta_\theta=\eta_W=\eta$ and $v^\top x=1$,
$\theta-\alpha Wv$ is multiplied by $1-\eta\beta$ at every update, whatever the activity, batch or online.
So it is exact after a transient even before convergence (online error at the shipped rates: 0.2 to
3 digits, `lab/results/readout_errors.json`).

### 7.4 Worked non-identifiable cases

1. **One linear neuron on an eigenvector** [proved; verified:
   `readout_signed::test_single_neuron_not_identifiable_with_free_gain`]. Exact conditions:
   $m=\sigma/\beta$, $\|w\|^2=(\gamma/\beta)m^p$. *If the gains may be refit*, the same weights are stationary
   for every $p$ and for the whitening target ($\gamma_p=\beta\|w\|^2/m^p$): the weights do not identify the
   rule. *With the gains fixed*, they identify $p=\log\|w\|^2/\log m$ unless $m=1$; e.g. $\sigma=2$,
   $m=2$, $\|w\|=2$, $\beta=\gamma=1$ is stationary for $p=2$ and not for whitening. **Correction to the
   plan's wording**: "stationary for every $p$ and for the whitening target" is true only with refit
   gains, or with $m=1$, $\|w\|^2=\gamma/\beta$.
2. **An isotropic retained spectrum** [proved; verified:
   `readout_signed::test_isotropic_spectrum_not_identifiable`]: $M=\mu I$ identifies only
   $\log(\gamma/\beta)+p\log\mu$.
3. **No shift, no bias readout**: at $\alpha=0$, $\theta=0$ carries no information; mean rates need the
   constant-sum code ($\bar y=\beta Wv$).

### 7.5 Measured readout errors (`lab/results/readout_errors.json`)

| readout | batch reference (residual ≤ 1e-8; l1/nonneg_l1 ≤ 1.5e-7) | online final state (constant rate) |
|---|---|---|
| $C_{yy}=\beta WW^\top M^{-1}$ (rel.) | ≤ 1.2e-8 | 3.8-6.0% |
| retained covariance (rel.) | ≤ 6.2e-8 | 2.5-8.9% |
| commutator | ≤ 1.5e-10 | 6e-6 (ring) to 0.03 (gauss $p=3$) |
| $\hat p$ (gain known / free) | exact to 6 digits | within 0.06 (gauss), exact to 3 digits (ring) |
| KKT gap diagonal (rel. to $\max\|W_a\|^2$) | ≤ 1.4e-9 | 3.7e-4 to 2.0e-2 |
| mean rate from $\theta$ or from $Wv$ (rel.) | ≤ 1.4e-8 | 4.7-6.2% |
| $\hat\alpha$ | 0.2 (exact) | 0.2 to 3 digits |
| $\hat\lambda$ | exact to 6 digits | 0.0048-0.0055 (true 0.005); 0.0095-0.011 (true 0.01) |
| W-row centre vs field circular mean | ≤ 1e-5° | ≤ 1.9° |
| peak vs circular mean (shipped symmetric fields) | ≤ 1.5° (grid 3°) | ≤ 1.5° |
| neighbour order from $M$ | 7/7 units | 7/7 units |

---

## 8. Things that failed, and things the site must not claim

1. **Whitening with equal rates on a spread spectrum fails** (Gaussian set, $\rho^*=1.27>1$): shipped
   only as a replay of the failure.
2. **Whitening on the ring is stiff**: $\eta\le0.005$ needed (bound 0.026; 0.02 fails 5/5). Whitening a
   $k=9$ ring code failed at every rate tried ($\eta\ge0.02$) (`lab/results/ring_k9_penalty_sparse_scan.json`, A-p1.0).
3. **$p=3$ on the ring did not converge** in 30000 steps (40 runs; residual stays 0.3-0.7): the
   low-variance modes' variance $\sigma^{p-1}$ and their convergence rate both shrink
   [verified: `dynamics::test_ring_p3_is_slow`]. The p-family is shown on the Gaussian set.
4. **Nonnegative whitening** (which would force disjoint supports, a hard partition) diverged in all runs
   ($k=9$: 16/16; $k=7$: 2/2 [verified: `dynamics::test_nonneg_whitening_diverges_k7`]).
5. **Shifted signed sparse (l1, $\alpha=0.2$)** gives seed-dependent solutions (3-4 distinct objective values
   in 5 seeds, CV 0.14-0.30): not offered.
6. **$k=9$ unshifted nonnegative tiling is not evenly spaced** (4.3): do not say positivity alone always
   tiles evenly.
7. **Sparse states from random starts lose units**; sparse nonneg states are certified only by warm start.
8. **The plain-gradient step-size correspondence is not universal** (3.4): fitted $c$ ranges 2.2-14 and
   fails at $2\eta$ in three presets. Say "fitted", show the misfit.
9. **The shuffled-pairing control is not at chance** (4.7.2).
10. **Do not claim**: that the p-family is local; a closed-form field shape for our (quartic) nonnegative
    objective (Sengupta's truncated cosine is for NSM-1 on the cos/sin ring); global convergence of any
    nonnegative circuit; that the predictive demo reproduces Zenari et al.'s learning rule; that "online"
    reaches the batch fixed point exactly with a constant rate; that the GPT outline's "one neuron on an
    eigenvector is stationary for every $p$" holds without refitting gains (7.4).
11. **Pilot items not inherited**: the earlier pilot's $\kappa$-family objective and its 4/10 convergence
    at $\kappa=1$ refer to a different model; nothing from `reference/beyond-linear/` is used.

---

## 9. The preset manifest

`site/data/presets.json` lists 23 states (22 live, 1 replay), the 36-cell hero grid (each dial
combination maps to a state or a greyed-out reason), validated warm transitions (19; all others reset),
expected values with their 5-seed ranges, and for each state a fixture (seed-0 checkpoints of $W,M,\theta$
at steps 0, 1, 2, 5, …, the final state and $Y$, and online checkpoints where certified). Schema,
tolerances and the parity protocol: `site/data/README.md` [verified: `presets::*`].

---

## 10. Claim → test index

| claim | test |
|---|---|
| 2.1.1-2.1.3, 2.2.1, 3.1, 4.7.1 | `objective.py` |
| 4.1, 4.2.1-4.2.3, 8.1 | `spectrum.py` |
| 3.2.1-3.2.4 | `identity.py` |
| 7.1, 7.3 (p), 7.4 | `readout_signed.py` |
| 7.2, 7.3 (α, λ) | `readout_nonneg.py` |
| 3.3, 3.4, 4.2.4, 4.7.2, 7.3 (trajectory), 8.2-8.4 | `dynamics.py` |
| 4.3-4.7 measured values, 9 | `presets.py` (reads the manifest; reproduces fixtures) |

---

## 11. Provenance

- An independent derivation check (GPT-6.2 Astra, high effort, 2026-11-26) re-derived 2.1, 2.2.1,
  4.2.1-4.2.3, 3.2, 7.1-7.2 and 4.7.1 from the statements alone and confirmed them, adding: the
  supremum caveat (2.1.1), the input-row-space wording (4.2.1), $0\le\eta<1$ for 3.2, the rank
  condition (7.1), the refit-gain qualifier (7.4) and the $T$ scale of $GG^\top$ (4.7.1).
- Sources: Pehlevan, Sengupta & Chklovskii 2018 (arXiv 1703.07914; Theorems 1-2, Algorithms 1-4);
  Sengupta et al. 2018 (NeurIPS; NSM-0/NSM-1, Prop. 1, Theorem 1); Zenari et al. 2026 (arXiv
  2611.07809v1; Eqs. 2-8, Algorithm 1); Udell et al. (GLRM, arXiv 1410.0342) for the loss + regulariser
  language; Lipshutz et al. 2023 for the generalized-eigenproblem family (not implemented).
- Runs: Modal app `crw-nmf-lab`; run ids in `lab/results/*.json` (`run_id`) and
  `site/data/presets.json` (`generated`). Raw parts are kept outside the repository.

---

## Appendix A. The pair block of 4.2.3

Work at $Q=I$ in the eigenbasis: $M=\mathrm{diag}(\mu_i)$, $\mu_i=\sigma_i/\beta$, $F=\mathrm{diag}(f_i)V_k^\top$ with
$f_i^2=\gamma\mu_i^{p-1}/\sigma_i$, $W=MF$. Perturb $\delta F=EV_k^\top+\delta B\,V_\perp^\top$. Out-of-subspace:
$\mathrm{d}\delta B_{i\ell}/\mathrm dt=\beta(\sigma_\ell/\sigma_i-1)\delta B_{i\ell}$. In-subspace, with
$\delta W=M\delta F+\delta M F$ and the Daleckii-Krein derivative $\delta(M^{p-1})_{ij}=D_{ij}\delta M_{ij}$,
$D_{ij}=(\mu_i^{p-1}-\mu_j^{p-1})/(\mu_i-\mu_j)$:
$$
\dot{\delta M}_{ij}=\rho\big(\sigma_jf_jE_{ij}+\sigma_if_iE_{ji}-\gamma D_{ij}\delta M_{ij}\big),\quad
\mu_i\dot E_{ij}=\sigma_jE_{ij}-\beta(\mu_iE_{ij}+f_j\delta M_{ij})-f_j\dot{\delta M}_{ij},
$$
and the same with $i\leftrightarrow j$. The characteristic polynomial is $-\lambda(\lambda^2+b\lambda+c)$ with
$$
c=\beta^{2-p}\frac{\beta\gamma\rho(\sigma_i^p+\sigma_j^p)-\beta^p(\sigma_i-\sigma_j)^2}{\sigma_i\sigma_j},\qquad
b=\beta^{1-p}\frac{\beta\gamma\rho(\sigma_i^{p+1}-\sigma_j^{p+1})-\beta^p(\sigma_i-\sigma_j)^3}{\sigma_i\sigma_j(\sigma_i-\sigma_j)},
$$
(symbolic computation; `nmf/theory.py::pair_eigs`), and $c>0\Rightarrow b>0$ because
$(\sigma_i^{p+1}-\sigma_j^{p+1})/(\sigma_i-\sigma_j)\ge\sigma_i^p+\sigma_j^p$ for $p\ge1$. The diagonal blocks
$(\delta W_{ii},\delta M_{ii})$ have trace $-\rho\gamma(p+1)\mu_i^{p-2}<0$ and determinant $2\rho\beta^2f_i^2>0$.
Stability iff $c>0$ for every pair, i.e. $\rho>\rho^*$; at $c=0$ an extra zero root appears.
