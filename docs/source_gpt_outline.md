# GPT outline pasted by the author (verbatim; a starting point, not verified)

**Yes. I think there is a precise and useful version of this idea: neural populations learn constrained factorizations of data-derived matrices, with the activity nonlinearity selecting the admissible factors and the plasticity rule selecting the objective and normalization.**

I would develop it around three questions:

1. **What matrix is being factorized?** Raw data, a similarity matrix, or a matrix of predictive relationships?
2. **What kinds of factors are permitted?** Signed, nonnegative, sparse, bounded, normalized?
3. **How is the factorization implemented?** Which variables become activities, synapses, inhibitory populations, or error signals?

Your proposed connection combines two existing pieces: **GLRM supplies a language for the optimization problems; similarity matching and duality supply a route from those problems to neural algorithms.** The interesting work is making that correspondence systematic enough to predict the learned representations.

There is also a particularly relevant extension to add to your reading: **[Lipshutz et al. (2023)](https://lipshutzlab.com/papers/lipshutz2023normative.pdf)**, which unifies generalized eigenvalue problems and nonnegative factorization in a neural framework. I discuss it below, along with a very recent predictive-tiling example.

## 1. What precisely is the neural factor?

Let the columns of \(X\in\mathbb R^{d\times T}\) be input samples \(x_t\), and the columns of \(Y\in\mathbb R^{k\times T}\) be population responses \(y_t\).

A reconstruction GLRM has the schematic form

\[
\min_{D,Y}
\sum_{i,t}\ell_{it}\!\left(X_{it},(DY)_{it}\right)
+R_D(D)+R_Y(Y).
\]

Here \(D\) is a dictionary and \(Y\) contains its coefficients. Changing the loss and regularizers produces different factorization problems, as in [Udell et al.](https://arxiv.org/abs/1410.0342). [stanford.edu](https://stanford.edu/~boyd/papers/pdf/glrm.pdf?utm_source=chatgpt.com)

Similarity matching instead factorizes a **relation between samples**:

\[
K=X^\top X
\quad\approx\quad
Y^\top Y.
\]

This is a **symmetric factorization with tied factors**—a natural structured extension of the GLRM template. The distinction matters: nonnegative reconstruction of \(X\) and nonnegative factorization of \(X^\top X\) generally solve different problems.

For your interpretation, the revealing identity is the following. Define neuron \(a\)’s response across the dataset by

\[
f_a=(Y_{a1},\ldots,Y_{aT})^\top.
\]

Then

\[
\boxed{
Y^\top Y=\sum_{a=1}^k f_af_a^\top.
}
\]

**Each neuron contributes a rank-one component to the represented similarity matrix. Its factor is its response function over the dataset.**

This is a substantive interpretation of neurons as factorization machinery: it tells us what their receptive fields jointly accomplish. An early [Pehlevan–Chklovskii paper](https://arxiv.org/abs/1503.00680) explicitly proposes online symmetric nonnegative matrix factorization as an algorithmic account of neuronal populations. [OnlineNMF_Asilomar_final](https://arxiv.org/pdf/1503.00680?utm_source=chatgpt.com)

I would keep **generalized factorization** as the umbrella, because receptive-field representations can be overcomplete. Small intrinsic dimension does not imply that a useful localized representation uses few neurons.

## 2. The core correspondence: factorization → saddle problem → plasticity

Here is a convenient normalization of the basic construction.

Write \(\langle\cdot\rangle=T^{-1}\sum_t(\cdot)\), and let \(\psi(y)\) be an activity penalty, potentially including constraints. Consider

\[
J(Y)=
\frac{1}{4T^2}\left\|X^\top X-Y^\top Y\right\|_F^2
+\langle\psi(y)\rangle.
\]

Introduce a feedforward matrix \(W\in\mathbb R^{k\times d}\) and a symmetric recurrent matrix \(M\in\mathbb R^{k\times k}\):

\[
\mathcal L(W,M,Y)
=
\frac12\|W\|_F^2-\frac14\|M\|_F^2
+
\left\langle
\frac12y^\top My-y^\top Wx+\psi(y)
\right\rangle.
\]

For fixed \(Y\),

\[
W_*=\langle yx^\top\rangle,
\qquad
M_*=\langle yy^\top\rangle.
\]

Substituting these into \(\mathcal L\) gives \(J(Y)\), up to an input-only constant. Thus

\[
\min_Y J(Y)
=
\min_Y\min_W\max_M\mathcal L
+\text{constant}.
\]

The corresponding activity and synaptic updates are

\[
\boxed{
\begin{aligned}
\text{Fast activity:}\qquad
&\dot y\in Wx-My-\partial\psi(y),\\[2mm]
\text{Slow feedforward learning:}\qquad
&\Delta W=\eta_W(yx^\top-W),\\
\text{Slow recurrent learning:}\qquad
&\Delta M=\eta_M(yy^\top-M).
\end{aligned}}
\]

The feedforward correlation term is Hebbian. Because the effective recurrent connection is **\(-M\)**, its correlation-dependent update is anti-Hebbian.

This is the central construction in [Pehlevan, Sengupta and Chklovskii](https://arxiv.org/abs/1703.07914): auxiliary synaptic variables turn a dataset-wide objective into interactions available to a neural circuit. In the unconstrained case, the learned representation preserves the principal subspace, with freedom to rotate its coordinates. [arxiv.org](https://arxiv.org/pdf/1703.07914?utm_source=chatgpt.com)

Two technical distinctions are worth retaining throughout the project:

- **An objective identity and a convergent algorithm are separate results.** Putting fast inference inside the minimax problem requires the appropriate saddle argument; arbitrary descent–ascent dynamics need not converge.
- **A saddle objective is not automatically a Lyapunov function.** Stability and timescale assumptions should accompany each claimed implementation.

These are manageable requirements, especially if you begin with the linear cases and then analyze perturbations.

## 3. A useful general family: plasticity determines penalties, nonlinearities determine constraints

I would use the following as your main organizing equation. Replace the quadratic synaptic penalties above by functions \(R(W)\) and \(S(M)\):

\[
\boxed{
\mathcal L
=
R(W)-S(M)
+
\left\langle
\frac12y^\top My-y^\top Wx+\psi(y)
\right\rangle.
}
\]

This produces

\[
\dot W\propto
\langle yx^\top\rangle-\nabla R(W),
\qquad
\dot M\propto
\frac12\langle yy^\top\rangle-\nabla S(M).
\]

So **the homeostatic terms in the learning rules are derivatives of synaptic penalties**.

If those penalties separate over synapses, their gradients are synapse-local. For example,

\[
R(W)=\sum_{a,i}r(W_{ai})
\quad\Longrightarrow\quad
\dot W_{ai}\propto
\langle y_ax_i\rangle-r'(W_{ai}).
\]

That is already a precise way to translate “change the particulars of the Hebbian rule” into “change the optimization problem.”

For completeness, define the convex conjugate by
\(R^*(C)=\sup_W\{\operatorname{tr}(W^\top C)-R(W)\}\).
Eliminating the synapses gives

\[
\boxed{
J(Y)=
-R^*\!\left(\langle yx^\top\rangle\right)
+
S^*\!\left(\tfrac12\langle yy^\top\rangle\right)
+
\langle\psi(y)\rangle.
}
\]

This is a useful generalized **correlation-objective family**. It includes ordinary similarity matching, while making the division of labor explicit:

| Mathematical choice | Neural counterpart | Representational effect |
|---|---|---|
| \(R(W)\) | Feedforward normalization or decay | What input–output relationships are rewarded |
| \(S(M)\) | Lateral plasticity and homeostasis | How output correlations are penalized or constrained |
| \(\psi(y)\) | Activation constraint or activity cost | Which factor shapes are permitted |
| Input descriptors and metric | What signals reach the circuit | Which notion of similarity or predictivity is represented |

This also clarifies why **plasticity alone does not specify the algorithm**.

### Activity constraints give nonlinearities directly

Suppose \(\psi(y)=\sum_a\psi_a(y_a)\). Holding the other neurons fixed, define the net drive excluding neuron \(a\)’s self-term:

\[
h_a=(Wx)_a-\sum_{b\ne a}M_{ab}y_b.
\]

Its coordinate update minimizes

\[
\frac12M_{aa}v^2-h_av+\psi_a(v).
\]

For \(M_{aa}>0\), this gives:

| Activity penalty or constraint | Coordinate response |
|---|---|
| None | \(h_a/M_{aa}\) |
| \(v\ge0\) | \([h_a]_+/M_{aa}\) |
| \(\lambda|v|\) | \(\operatorname{sign}(h_a)[|h_a|-\lambda]_+/M_{aa}\) |
| \(v\ge0\), plus \(\lambda v\) | \([h_a-\lambda]_+/M_{aa}\) |

Thus linear responses, rectification and soft thresholding are different local optimization operations within the same recurrent architecture.

**The same synaptic correlation rules can therefore implement different factorizations when the activity geometry changes.** Conversely, changing the decay or normalization terms can change the factorization while retaining the same activity nonlinearity.

## 4. The cleanest first example: projection versus whitening

For demonstrating your specific claim about learning rules, I would start here.

Compare

\[
\Delta M\propto yy^\top-M
\]

with

\[
\boxed{\Delta M\propto yy^\top-I.}
\]

The first tracks output covariance. The second enforces a covariance target. At a stationary solution, it requires

\[
\langle yy^\top\rangle=I.
\]

In the appropriate principal-subspace objective, this changes variance-preserving projection into **principal-subspace whitening**. The neural inference equation and feedforward update retain their form. The [Pehlevan–Sengupta–Chklovskii paper](https://arxiv.org/pdf/1703.07914) derives this case and analyzes its local stability. [arxiv.org](https://arxiv.org/pdf/1703.07914?utm_source=chatgpt.com)

This is an unusually clean demonstration:

**Weight-dependent lateral decay and a fixed covariance target encode different matrix computations.**

The whitening update does require stability conditions; it does not preserve positive definiteness of \(M\) automatically under arbitrary steps.

### A useful continuous interpolation

Here is a mathematical extension I would examine, without assuming it is a new result.

Keep \(R(W)=\|W\|_F^2/2\), take \(M\succeq0\), and choose

\[
S_p(M)=\frac{1}{2p}\operatorname{tr}(M^p),
\qquad p>1.
\]

Then lateral learning becomes

\[
\dot M\propto
\langle yy^\top\rangle-M^{p-1}.
\]

For signed, unconstrained activities, eliminating \(W,M\) and optimizing over \(Y\) gives a simple spectral prediction. If an input principal mode has variance \(\lambda\), the corresponding retained output mode has variance

\[
\boxed{s=\lambda^{p-1}.}
\]

Hence:

- \(p=2\): principal-subspace projection.
- \(1<p<2\): partial whitening.
- \(p\to1^+\): whitening of retained nonzero modes.
- \(p>2\): stronger emphasis on high-variance modes.

The important boundary is **locality**: \(M^{p-1}\) is a matrix power, not an entrywise power. Generic members of this family need additional computation. Entrywise nonlinear decay remains local but generally changes the geometry in a coordinate-dependent way.

That distinction could itself be productive: **which spectral transformations can a strictly local plasticity rule implement, and what additional populations are needed for the others?**

## 5. How manifold tiling fits—and what positivity actually does

For signed factors, the represented Gram matrix satisfies \(Y^\top Y\succeq0\). Nonnegative factors impose the stronger requirement

\[
Y^\top Y=\sum_a f_af_a^\top,
\qquad f_a\ge0.
\]

The admissible matrices belong to the **completely positive cone**. Nonnegativity also removes most of the arbitrary rotational freedom of a spectral representation: rotating the factors usually violates the constraint.

For the [manifold-tiling paper](https://proceedings.neurips.cc/paper_files/paper/2018/file/ee14c41e92ec5c97b54cf9b74e25bd99-Paper.pdf), retain the similarity shift and activity budget. Its analytically tractable NSM-1 problem can be written

\[
\max_{\substack{Y\ge0\\ \|y_t\|^2\le b}}
\operatorname{tr}(K_\alpha Y^\top Y),
\qquad
K_\alpha=X^\top X-\alpha\mathbf1\mathbf1^\top.
\]

Nearby samples reward overlapping responses; sufficiently dissimilar samples penalize overlap. Nonnegative responses accommodate the latter through different active supports. The response profiles satisfy

\[
[K_\alpha f_a]_+=\Lambda f_a,
\]

where \(\Lambda\) contains per-sample budget multipliers; symmetric settings permit a scalar multiplier. The paper’s analytic localization results exploit such symmetry. [proceedings.neurips.cc](https://proceedings.neurips.cc/paper_files/paper/2018/file/ee14c41e92ec5c97b54cf9b74e25bd99-Paper.pdf?utm_source=chatgpt.com)

This suggests the geometric interpretation you are looking for:

**Eigenmodes, localized receptive fields and sparse factors are different solutions to a shared decomposition problem, distinguished by the admissible factor geometry and the competition between factors.**

However, **positivity alone does not guarantee a useful tiling**. The similarity structure, normalization and population competition determine whether you obtain overlapping patches, hard clusters, broad responses or duplicated factors.

For a first geometric comparison, I would hold the dataset and similarity matrix fixed and compare:

1. Signed unconstrained factors.
2. Nonnegative factors.
3. Signed sparse factors.
4. Nonnegative sparse factors.

A circle is a good starting point because factor support, width, overlap and symmetry breaking are easy to see and quantify.

## 6. What do the two populations represent?

I would make this a **primal–dual interpretation**.

The two factors in a reconstruction GLRM are both minimizing variables. A maximizing variable appears when you dualize a loss, penalty or constraint.

In the basic similarity circuit:

- \(Y\) contains the response factors.
- \(W\) stores input–output statistics.
- \(M\) stores or constrains output–output statistics.

Thus the \(W\)-versus-\(M\) game initially describes **two classes of synaptic variables**. A literal inhibitory population requires another realization.

For example, if \(M=V^\top V\), then

\[
\frac12y^\top My
=
\max_z\left(z^\top Vy-\frac12\|z\|^2\right).
\]

The auxiliary activities \(z\) give the dynamics

\[
\dot y=Wx-V^\top z-\partial\psi(y),
\qquad
\dot z=Vy-z.
\]

At equilibrium, \(z=Vy\), recovering the recurrent penalty. Sign constraints and the learning rule for \(V\) are additional requirements. [Seung’s correlation-game work](https://arxiv.org/abs/1812.11937) is especially relevant when you want the opposing players to be actual excitatory and inhibitory populations. [arxiv.org](https://arxiv.org/abs/1812.11937?utm_source=chatgpt.com)

### The broader GLRM bridge uses error populations

For a convex reconstruction loss \(\rho\),

\[
\rho(x-Dy)
=
\max_e\left[e^\top(x-Dy)-\rho^*(e)\right].
\]

This yields a code–error circuit:

\[
\dot y=D^\top e-\partial\psi(y),
\qquad
\dot e=x-Dy-\nabla\rho^*(e),
\qquad
\dot D\propto ey^\top-\nabla R_D(D).
\]

For squared error, the equilibrium error is \(e=x-Dy\). For Huber loss, it is a clipped residual.

So a broad GLRM unification is possible, but **different objectives may require different computational roles for the second population**: covariance competition, constraint enforcement, or reconstruction error. Simple Hebbian/anti-Hebbian point-neuron circuits cover a particularly attractive subclass.

## 7. The best additional cases to examine

### A. Generalized eigenproblems: the closest existing unification

[Lipshutz et al. (2023)](https://lipshutzlab.com/papers/lipshutz2023normative.pdf) study

\[
Av=\lambda Bv,
\qquad
A=\langle\xi_t\xi_t^\top\rangle,
\qquad
B=\langle B_t\rangle,
\]

where \(\xi_t\) and \(B_t\) are chosen from the inputs. Their updates have the form

\[
\boxed{
\begin{aligned}
\dot y_t&=W\xi_t-My_t,\\
\Delta W&\propto y_t\xi_t^\top-WB_t,\\
\Delta M&\propto y_ty_t^\top-M.
\end{aligned}}
\]

Choices of the input statistics produce PCA, CCA, slow-feature analysis and other tasks. Adding nonnegative outputs changes inference while preserving these synaptic update formulas. Some cases require compartment-specific signals and therefore local **non-Hebbian** plasticity. [lipshutzlab.com](https://lipshutzlab.com/papers/lipshutz2023normative.pdf?utm_source=chatgpt.com)

This is almost exactly your proposed “generalized PCA” program. The conceptual move is that changing \(B\) changes the **metric in which the input is factorized**.

For your interests, I would prioritize **CCA or slow features plus nonnegative factors**: these let the selected receptive fields depend on relationships across observations, extending the static geometric picture.

### B. Predictive tiling: a very close recent example, with a useful limitation

[Zenari et al., *Self-Supervised Learning of Local Predictive Directions as a Neural Computation*](https://arxiv.org/html/2611.07809v1), posted November 5, 2026, combines past–future CCA of temporal increments with nonnegative similarity matching.

Its objective is

\[
\min_{Z\ge0}\|GG^\top-Z^\top Z\|_F^2,
\]

where \(G\) describes past–future predictive similarity. Activities provide soft assignments to predictive regimes.

**Its learning updates are explicitly nonlocal**: the circuit interpretation applies to inference, while weight updates use covariance inverses and products. It therefore supplies a concrete representational case, with a remaining distinction between the factorization objective and a fully local implementation. [arxiv.org](https://arxiv.org/html/2611.07809v1?utm_source=chatgpt.com)

For your program, this raises two strong questions: when do the factors identify distinct predictive regimes, and can auxiliary populations implement the required statistics locally?

### C. Robust reconstruction: a useful test of the framework’s breadth

Once the similarity cases are clear, compare squared-error and Huber reconstruction with the same sparse activity penalty.

This isolates a different lever: **changing the data-fit loss changes the error signal driving plasticity**. It tests whether your framework can explain both similarity circuits and reconstruction circuits without conflating their computational variables.

## 8. What I would make the project claim—and test

I would aim for a **predictive classification of neural factorization algorithms**:

\[
\boxed{
\text{data relationship}
+
\text{factor constraints}
+
\text{normalization}
\quad\longrightarrow\quad
\text{inference, plasticity, and receptive-field geometry}.
}
\]

The broad factorization thesis has substantial precedent. Your strongest contribution would be making this correspondence explicit enough to predict what changes when a rule changes.

I would begin with three controlled comparisons:

| Comparison | Change one ingredient | Main prediction to test |
|---|---|---|
| Projection → whitening | Lateral decay versus covariance target | Output spectrum and subspace |
| Global modes → constrained fields | Signed, positive and sparse activities | Support, overlap and factor diversity |
| Geometric → predictive fields | Input metric or temporal statistics | Which regions or relationships share a factor |

For each comparison, distinguish three levels of success:

1. **Objective correspondence:** the proposed rule follows from the specified factorization.
2. **Dynamical correspondence:** relevant solutions are stable under the actual coupled dynamics.
3. **Representational correspondence:** the factorization predicts the observed receptive fields.

The third is where I think your particular interests become most valuable. Deriving another optimizer is useful; explaining **why the optimizer produces modes, patches, source coordinates or predictive domains** gives the framework explanatory force.

**The main question I would ask you is whether your eventual target is constructive or diagnostic:** do you primarily want to derive neural learning rules that implement specified factorizations, or use this framework to identify what existing, conventionally trained neural layers are approximately doing? The construction above gives a strong foundation for both, but the diagnostic version additionally needs criteria that rule out arbitrary post-hoc objectives.
