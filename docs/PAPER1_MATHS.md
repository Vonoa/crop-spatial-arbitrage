# Paper 1 — Mathematical Appendix

Every equation in Paper 1, in order, with the three derivations the outline flags as
"derive this, don't just state it". Renders on GitHub; `$$...$$` blocks are compilable as-is
if you move to LaTeX later.

Section numbers match `PAPER1_OUTLINE.md`.

---

## 0. Notation

| Symbol | Meaning |
|---|---|
| $r$ | region index, $r=1,\dots,R$ ($R=25$: 12 FR, 13 DE) |
| $y$ | year index (scored range 1995–2021, $N_y=27$) |
| $d$ | calendar day, $m(d)$ its calendar month |
| $v$ | weather variable, $v\in\{T,R,\dots\}$ (5 daily variables) |
| $n_y$ | number of regions scored in year $y$ (gated at $\ge 20$) |
| $Y_{r,y}$ | raw reported yield, t/ha |
| $\tilde y_{r,y}$ | relative yield deviation from trailing trend |
| $y_{r,y}$ | cross-sectionally standardised target |
| $X^v_{r,y,d}$ | raw daily weather |
| $Z^v_{r,y,d}$ | climatological anomaly (z-score) |
| $\hat y_{r,y}$ | model prediction |
| $\theta$ | structural parameter vector |
| $\mathcal{S}_y$ | training set for test year $y$ |
| $D_s$ | day window for growth stage $s$, $s=1,\dots,5$ |

Windows: trend $W=15$ (min 8), climatology $L=20$ (min 8), hard temporal floor 1974.

---

## §3 — Target construction

### 3.1 Trailing-trend baseline

For region $r$ and target year $y$, let the eligible history be

$$\mathcal{T}_{r,y}=\bigl\{k \;:\; y-W\le k\le y-1,\; Y_{r,k}\ \text{observed}\bigr\},\qquad |\mathcal{T}_{r,y}|\ge 8 .$$

Fit OLS on that region's own history only:

$$(\hat a_{r,y},\hat b_{r,y})=\arg\min_{a,b}\sum_{k\in\mathcal{T}_{r,y}}\bigl(Y_{r,k}-a-bk\bigr)^2 .$$

$$B_{r,y}=\hat a_{r,y}+\hat b_{r,y}\,y ,\qquad
\tilde y_{r,y}=\frac{Y_{r,y}-B_{r,y}}{B_{r,y}} .$$

$B_{r,y}$ is an out-of-sample extrapolation: year $y$ is never in $\mathcal{T}_{r,y}$.

---

### 3.2 Derivation — why a trailing *mean* fails

**Setup.** Assume the yield process carries a region-specific linear drift,

$$Y_{r,k}=\alpha_r+\beta_r k+\varepsilon_{r,k},\qquad \mathbb{E}[\varepsilon_{r,k}]=0 .$$

**Step 1 — the trailing mean is biased low by half a window of drift.**
Let $M_{r,y}=\frac1W\sum_{k=y-W}^{y-1}Y_{r,k}$. Then

$$\mathbb{E}[M_{r,y}]=\alpha_r+\beta_r\cdot\frac1W\sum_{k=y-W}^{y-1}k .$$

The inner sum is an arithmetic series:

$$\frac1W\sum_{k=y-W}^{y-1}k=\frac1W\Bigl[Wy-\sum_{j=1}^{W}j\Bigr]=y-\frac{W+1}{2}$$

so

$$\boxed{\;\mathbb{E}[Y_{r,y}-M_{r,y}]=\beta_r\cdot\frac{W+1}{2}\;}$$

With $W=15$ the baseline sits a full **eight years of drift** below the current level.

**Step 2 — the bias becomes a per-region constant in the target.**
Writing $\mu_{r,y}=\mathbb{E}[Y_{r,y}]$ and $g_r=\beta_r/\mu_{r,y}$ (the region's *relative*
growth rate), the trailing-mean target has expectation

$$\mathbb{E}\bigl[\tilde y^{M}_{r,y}\bigr]
=\mathbb{E}\!\left[\frac{Y_{r,y}-M_{r,y}}{M_{r,y}}\right]
\;\approx\; \frac{W+1}{2}\,g_r \;=:\; c_r .$$

$c_r$ depends on $r$ but **not on $y$** — it is a static regional fingerprint, and it is
exactly the quantity a model can learn without ever looking at weather.

**Step 3 — variance decomposition.**
Write $\tilde y^{M}_{r,y}=c_r+u_{r,y}$ with $\mathbb{E}[u]=0$ and $u\perp c$. Then

$$\operatorname{Var}\bigl(\tilde y^{M}\bigr)=\operatorname{Var}_r(c_r)+\operatorname{Var}(u),
\qquad
\frac{\operatorname{Var}_r(c_r)}{\operatorname{Var}(\tilde y^{M})}=0.756 .$$

**75.6% of target variance was the detrending method, not the crop.** A model fitted to
$\tilde y^M$ is rewarded for identifying which regions are improving fastest.

**Step 4 — why the trend baseline fixes it.** Under the same process, OLS on
$\mathcal{T}_{r,y}$ gives $\mathbb{E}[\hat a_{r,y}]=\alpha_r$, $\mathbb{E}[\hat b_{r,y}]=\beta_r$,
hence $\mathbb{E}[B_{r,y}]=\alpha_r+\beta_r y=\mu_{r,y}$ and

$$\mathbb{E}\bigl[\tilde y_{r,y}\bigr]=0\quad\text{for every }r .$$

The fingerprint is removed *by construction*, not by regularisation. $\square$

---

### 3.3 Cross-sectional standardisation

$$\bar{\tilde y}_{\cdot,y}=\frac1{n_y}\sum_{r}\tilde y_{r,y},\qquad
s_y=\Bigl[\tfrac{1}{n_y-1}\textstyle\sum_r\bigl(\tilde y_{r,y}-\bar{\tilde y}_{\cdot,y}\bigr)^2\Bigr]^{1/2}$$

$$y_{r,y}=\frac{\tilde y_{r,y}-\bar{\tilde y}_{\cdot,y}}{s_y},
\qquad \sum_r y_{r,y}=0 \ \ \forall y .$$

**Why this is required, not cosmetic.** Suppose the un-standardised target decomposes as
$\tilde y_{r,y}=\gamma_y+e_{r,y}$, where $\gamma_y$ is a Europe-wide shock (a continental
drought). A dollar-neutral book satisfies $\sum_i\tilde w_i=0$, so its return is

$$\Pi_y=\sum_i\tilde w_i\bigl(\gamma_y+e_{i,y}\bigr)
=\gamma_y\underbrace{\sum_i\tilde w_i}_{=0}+\sum_i\tilde w_i e_{i,y}
=\sum_i\tilde w_i e_{i,y}.$$

The common shock contributes **exactly zero** to the trade. Predicting it is therefore not
skill for this purpose, and leaving it in the target would credit the model for a component
it cannot monetise. Standardising makes the target match the trade.

### 3.4 Ordering constraint

Standardisation is not invariant to row deletion: $\bar{\tilde y}_{\cdot,y}$ and $s_y$ are
computed over whichever regions survive. Formally, for a retained set $\mathcal{R}_y$,

$$y_{r,y}=y_{r,y}\bigl(\mathcal{R}_y\bigr),$$

so the climatology-validity drop **must** precede standardisation. Reversing the order
produces targets standardised against a cross-section that is not the one being scored — a
silent bug with no error message.

---

## §4 — Feature construction

### 4.1 Expanding climatology

Monthly aggregate for a historical year $k$:

$$\bar X^{v}_{r,k,m}=\frac{1}{|D_{k,m}|}\sum_{d\in D_{k,m}}X^{v}_{r,k,d}.$$

Eligible prior years for target year $y$:

$$\mathcal{P}_{r,m,y}=\bigl\{k\;:\;y-L\le k\le y-1,\ \bar X^v_{r,k,m}\ \text{available}\bigr\},
\qquad |\mathcal{P}_{r,m,y}|\ge 8 .$$

$$\mu^{v}_{r,m,y}=\frac{1}{|\mathcal{P}|}\sum_{k\in\mathcal{P}}\bar X^{v}_{r,k,m},
\qquad
\bigl(\sigma^{v}_{r,m,y}\bigr)^2=\frac{1}{|\mathcal{P}|-1}\sum_{k\in\mathcal{P}}
\bigl(\bar X^{v}_{r,k,m}-\mu^{v}_{r,m,y}\bigr)^2$$

$$Z^{v}_{r,y,d}=\frac{X^{v}_{r,y,d}-\mu^{v}_{r,m(d),y}}{\sigma^{v}_{r,m(d),y}} .$$

**Leak-safety, stated formally.** $\mathcal{P}_{r,m,y}\subseteq\{k<y\}$, therefore

$$\frac{\partial\mu^{v}_{r,m,y}}{\partial X^{v}_{r,y,d}}=0
\quad\text{and}\quad
\frac{\partial\sigma^{v}_{r,m,y}}{\partial X^{v}_{r,y,d}}=0
\qquad\forall d .$$

Year $y$'s own weather contributes nothing to the location and scale used to score it. This
is the property the climatology-recompute test verifies numerically (§7, test 2).

**Country-fingerprint removal.** Decompose the raw level as

$$X^{v}_{r,y,d}=\underbrace{c^{v}_{\mathrm{country}(r)}}_{\text{country level}}
+\underbrace{\delta^{v}_{r}}_{\text{region offset}}
+\underbrace{\eta^{v}_{r,y,d}}_{\text{anomaly}} .$$

The first two terms are constant in $y$, so they enter $\mu^v_{r,m,y}$ and cancel:

$$Z^{v}_{r,y,d}=\frac{\eta^{v}_{r,y,d}-\bar\eta^{v}_{r,m,y}}{\sigma^{v}_{r,m,y}},
\qquad \mathbb{E}\bigl[Z^{v}_{r,y,d}\bigr]\approx 0\ \ \text{for every }r .$$

A model on raw levels can separate France from Germany using $c^v$ alone and will learn a
static country dummy dressed as weather. A model on $Z$ **cannot** — identity has been
differenced out, leaving only anomaly. This is the argument for z-scoring, and it is
structural rather than statistical.

### 4.2 Growth-stage aggregation

For stage $s$ with day window $D_s$ (calendar-month proxy), features are the stage-mean
anomalies

$$F^{v}_{r,y,s}=\frac{1}{|D_s|}\sum_{d\in D_s}Z^{v}_{r,y,d},$$

giving $5\ \text{variables}\times 5\ \text{stages}=25$ features at the full-season arm.

---

## §5 — The structural model

### 5.1 Functional form

$$S^{T}_{r,y}(\lambda_T,\kappa)=\frac{\lambda_T}{|D|}\sum_{d\in D}
\bigl[\max\bigl(Z^{T}_{r,y,d},\,0\bigr)\bigr]^{\kappa}$$

$$S^{R}_{r,y}(\lambda_R,c)=\frac{\lambda_R}{|D|}\sum_{d\in D}
\bigl|Z^{R}_{r,y,d}-c\bigr|$$

$$\hat y_{r,y}(\theta)=\beta_0-S^{T}_{r,y}-S^{R}_{r,y},
\qquad \theta=(\lambda_T,\kappa,\lambda_R,c,\beta_0) .$$

Box constraints:

$$\lambda_T\ge 0,\quad \kappa\in[1,3],\quad \lambda_R\ge 0,\quad c\in[-2,2],\quad \beta_0\in\mathbb{R}.$$

Three structural claims, each encoded rather than learned:

$$\text{(i) asymmetry: } \frac{\partial\hat y}{\partial Z^{T}_d}=0 \ \text{ for } Z^{T}_d<0
\qquad\text{(cool anomalies are not mirror-image hot anomalies)}$$

$$\text{(ii) convexity: } \frac{\partial^2 S^{T}}{\partial (Z^{T}_d)^2}
=\frac{\lambda_T\kappa(\kappa-1)}{|D|}\bigl(Z^{T}_d\bigr)^{\kappa-2}\ge 0
\ \text{ for } \kappa\ge 1,\ Z^{T}_d>0$$

$$\text{(iii) two-sided rainfall: } \frac{\partial S^{R}}{\partial Z^{R}_d}
=\frac{\lambda_R}{|D|}\operatorname{sgn}\bigl(Z^{R}_d-c\bigr)
\quad\text{— penalty rises on both sides of } c .$$

### 5.2 Huber loss and the bounded-influence argument

$$\mathcal{L}_\delta(u)=\begin{cases}
\tfrac12u^2, & |u|\le\delta\\[2pt]
\delta\bigl(|u|-\tfrac12\delta\bigr), & |u|>\delta
\end{cases}
\qquad \delta=1.0 \ \text{(cross-sectional }\sigma\text{ units)}$$

$$\hat\theta_y=\arg\min_{\theta\in\Theta}\ \sum_{(r,k)\in\mathcal{S}_y}
\mathcal{L}_\delta\bigl(y_{r,k}-\hat y_{r,k}(\theta)\bigr).$$

**Derivation — the influence function.** The score is

$$\psi_\delta(u)=\mathcal{L}'_\delta(u)=\begin{cases}
u, & |u|\le\delta\\
\delta\operatorname{sgn}(u), & |u|>\delta
\end{cases}
\qquad\Longrightarrow\qquad
\bigl|\psi_\delta(u)\bigr|\le\delta\ \ \forall u .$$

$\hat\theta$ solves $\sum \psi_\delta(u_i)\nabla_\theta\hat y_i=0$. Standard M-estimation
theory gives, for a contaminating observation with residual $u_0$,

$$\mathrm{IF}(u_0)=M^{-1}\,\psi_\delta(u_0)\,\nabla_\theta\hat y_0,
\qquad
M=\mathbb{E}\bigl[\psi'_\delta(u)\,\nabla_\theta\hat y\,\nabla_\theta\hat y^{\top}\bigr].$$

Since $|\psi_\delta|\le\delta$, $\|\mathrm{IF}\|$ is **bounded in $u_0$**. Under squared
loss $\psi(u)=u$ is unbounded, so a single year can move $\hat\theta$ without limit. That
is the entire argument for Huber here.

**Quantifying the leverage.** The influence ratio of one observation is

$$\frac{\bigl\|\mathrm{IF}_{\text{Huber}}(u)\bigr\|}{\bigl\|\mathrm{IF}_{L_2}(u)\bigr\|}
=\frac{\min\bigl(|u|,\delta\bigr)}{|u|}
=\min\!\left(1,\frac{\delta}{|u|}\right).$$

At $\delta=1$, a $3\sigma$ year (a 1976-style drought) carries $\tfrac13$ the influence it
would under $L_2$; a $5\sigma$ year carries $\tfrac15$. With 27 years, one such observation
under $L_2$ contributes on the order of $u_{\max}/\bar u$ times a typical year's pull —
enough to set $\hat\kappa$ on its own. $\square$

**On $\delta=1.0$.** Because the target is standardised to unit cross-sectional dispersion
(§3.3), $\delta$ is measured in σ: it says *treat deviations beyond one cross-sectional
standard deviation as outliers*. It is an interpretable modelling statement, not a tuned
hyperparameter.

### 5.3 Optimisation and non-convexity

L-BFGS-B with box constraints, single start at

$$\theta^{(0)}=\bigl(1.0,\ 1.5,\ 1.0,\ 0.0,\ \operatorname{median}(Y)\bigr).$$

**The objective is not convex in $\theta$.** The residual is linear in $(\lambda_T,\lambda_R,\beta_0)$
but nonlinear in $(\kappa,c)$, and $\mathcal{L}_\delta$ composed with a nonlinear-in-parameters
residual is generally non-convex. The relevant derivative,

$$\frac{\partial S^{T}}{\partial\kappa}
=\frac{\lambda_T}{|D|}\sum_{d\in D}a_d^{\kappa}\ln a_d,
\qquad a_d:=\max\bigl(Z^{T}_{r,y,d},0\bigr),\ \ 0^\kappa\ln 0:=0,$$

shows the further problem: $\lambda_T$ and $\kappa$ enter through the product
$\lambda_T\sum_d a_d^\kappa$, so a change in $\kappa$ can be partly offset by a change in
$\lambda_T$. The objective has a **ridge**, not an isolated well, and $\kappa$ may be weakly
identified. Two checks close this and neither is expensive:

$$\text{profile objective: } \ \mathcal{L}^{\ast}(\kappa)=\min_{\lambda_T,\lambda_R,c,\beta_0}
\mathcal{L}\bigl(\lambda_T,\kappa,\lambda_R,c,\beta_0\bigr)$$

plotted over $\kappa\in[1,3]$ — a flat profile is itself a finding — plus multi-start from a
grid of $\kappa^{(0)}$. Report whether the bound $\kappa\le 3$ binds.

---

## §6 — Validation and metrics

### 6.1 Walk-forward folds

$$\mathcal{S}_y=\bigl\{(r,k)\ :\ 1974\le k<y,\ \text{row valid}\bigr\},
\qquad \bigl|\{k\}\bigr|\ge 8 .$$

$\hat\theta_y$ is refit on $\mathcal{S}_y$ for every $y$; predictions for year $y$ use
$\hat\theta_y$ only. Both stages refit inside every fold.

### 6.2 Rank weights

Within year $y$ with $n=n_y$ regions:

$$w_i=\frac{\operatorname{rank}(\hat y_i)-\frac{n+1}{2}}{\frac{n-1}{2}}\ \in[-1,1],
\qquad \sum_{i=1}^{n} w_i=0 .$$

$$\tilde w_i=\frac{2w_i}{\sum_{j}|w_j|}
\qquad\Longrightarrow\qquad
\sum_i\tilde w_i=0 \ \ \text{(dollar-neutral)},\quad
\sum_i|\tilde w_i|=2 \ \ \text{(gross exposure 2)} .$$

The normaliser has a closed form:

$$\sum_j |w_j|=\frac{2}{n-1}\sum_j\Bigl|\operatorname{rank}_j-\tfrac{n+1}{2}\Bigr|
=\begin{cases}
\dfrac{n^2}{2(n-1)}, & n \text{ even}\\[8pt]
\dfrac{n+1}{2}, & n \text{ odd}
\end{cases}$$

**Monotone invariance (proof).** Let $g$ be strictly increasing and $\hat y'_i=g(\hat y_i)$.
Then $\operatorname{rank}(\hat y'_i)=\operatorname{rank}(\hat y_i)$ for all $i$, hence
$w'_i=w_i$ and $\tilde w'_i=\tilde w_i$, hence $\Pi'_y=\Pi_y$. $\square$

Consequence: the book is immune to any per-year level or scale bias in the model output,
including a miscalibrated $\beta_0$. This is a deliberate robustness choice — it means the
trade depends only on the ordering the model produces, which is the only thing being
claimed.

### 6.3 Scoring

$$\Pi_y=\sum_i \tilde w_i\, y_{i,y},
\qquad
\mathrm{IC}_y=\rho_{\text{Spearman}}\bigl(\hat y_{\cdot,y},\ y_{\cdot,y}\bigr)$$

$$\overline{\mathrm{IC}}=\frac{1}{N_y}\sum_y \mathrm{IC}_y,
\qquad
\operatorname{se}\bigl(\overline{\mathrm{IC}}\bigr)=\frac{\operatorname{sd}(\mathrm{IC}_y)}{\sqrt{N_y}} .$$

Reported: $\overline{\mathrm{IC}}=+0.158$, $\operatorname{se}=0.053$, $N_y=27$.

### 6.4 Derivation — the standard error on the Sharpe-like ratio

$$\mathrm{SR}=\frac{\bar\Pi}{\operatorname{sd}(\Pi)} .$$

Treating $\{\Pi_y\}$ as $N$ iid draws with mean $\mu$ and variance $\sigma^2$:

$$\operatorname{Var}(\hat\mu)=\frac{\sigma^2}{N},
\qquad
\operatorname{Var}(\hat\sigma)\approx\frac{\sigma^2}{2N},
\qquad
\operatorname{Cov}(\hat\mu,\hat\sigma)\approx 0 \ \text{under normality.}$$

Delta method on $\mathrm{SR}=\mu/\sigma$, with
$\partial\mathrm{SR}/\partial\mu=1/\sigma$ and
$\partial\mathrm{SR}/\partial\sigma=-\mu/\sigma^2$:

$$\operatorname{Var}\bigl(\widehat{\mathrm{SR}}\bigr)
\approx\frac{1}{\sigma^{2}}\cdot\frac{\sigma^{2}}{N}
+\frac{\mu^{2}}{\sigma^{4}}\cdot\frac{\sigma^{2}}{2N}
=\frac{1}{N}\Bigl(1+\tfrac12\mathrm{SR}^{2}\Bigr)$$

$$\boxed{\;\operatorname{se}\bigl(\widehat{\mathrm{SR}}\bigr)\approx
\frac{1}{\sqrt{N}}\sqrt{1+\tfrac12\mathrm{SR}^{2}}\;}$$

Check against the reported figure, $\mathrm{SR}=0.632$, $N=27$:

$$\operatorname{se}=\frac{1}{\sqrt{27}}\sqrt{1+\tfrac12(0.632)^2}
=\frac{1}{5.196}\sqrt{1.1997}=\frac{1.0953}{5.196}=0.2108\approx 0.211 . \quad\checkmark$$

Note the assumption being made: iid and normal. Neither holds well for 27 fat-tailed annual
outcomes, which is why §9 flags a stationary bootstrap as the honest replacement.

### 6.5 Effective sample size

Let the un-standardised target carry a common year component,

$$\tilde y_{r,y}=\gamma_y+e_{r,y},
\qquad \operatorname{Var}(\gamma)=\tau^2,\quad \operatorname{Var}(e)=\sigma_e^2,$$

so the intra-year correlation is $\rho=\tau^2/(\tau^2+\sigma_e^2)$. For a mean over
$N=R\cdot N_y$ pooled rows, the design effect is

$$\mathrm{deff}=1+(R-1)\rho,
\qquad
n_{\mathrm{eff}}=\frac{N}{\mathrm{deff}} .$$

With $R=25$, $N_y=27$, $N=675$ and $\rho\to 1$:

$$n_{\mathrm{eff}}\longrightarrow\frac{675}{25}=27 .$$

**675 rows buy the statistical power of 27 observations, not 675.** Every standard error in
this paper is computed per-year for exactly this reason, and any pooled test that treats
region-years as independent is overstating its precision by a factor of up to $\sqrt{25}=5$.

---

## §7 — The validation ladder

### 7.1 Test 1 — feature perturbation

Let $\tilde X$ agree with $X$ on $d\le d^{\ast}$ and be arbitrary noise for $d>d^{\ast}$.
Requirement:

$$F^{v}_{r,y,s}\bigl(\tilde X\bigr)=F^{v}_{r,y,s}\bigl(X\bigr)
\qquad\text{bit-identical, }\forall r,y,s,v .$$

Rules out features mechanically reading post-cutoff days. Does not rule out a non-weather
scoring channel.

### 7.2 Test 2 — climatology recompute

Perturb the raw panel, rebuild $\mu,\sigma$ from scratch, compare pre-cutoff anomalies:

$$\Delta=\max_{r,y,d\le d^{\ast}}\Bigl|Z^{v}_{r,y,d}\bigl(\tilde X\bigr)-Z^{v}_{r,y,d}\bigl(X\bigr)\Bigr|
=0.00\mathrm{e}{+}00 .$$

This is the numerical verification of the analytic leak-safety result in §4.1.

**The false FAIL.** Run on the *post-drop* panel, the test fails spuriously — because
dropping rows changes $\mathcal{P}_{r,m,y}$, so $\mu$ and $\sigma$ legitimately differ
between the two runs and $\Delta\neq 0$ for reasons that have nothing to do with leakage.
The test must be run on the pre-drop panel. Worth reporting: it demonstrates that the tests
themselves needed debugging.

### 7.3 Test 3 — within-year permutation null

**The null.** For each year $y$ let $\pi_y$ be a uniform random permutation of
$\{1,\dots,n_y\}$, and define the permuted panel

$$X^{\pi}_{r,y,d}:=X_{\pi_y(r),\,y,\,d} .$$

$$H_0:\quad \bigl\{X_{r,y,\cdot}\bigr\}_r \ \perp\!\!\!\perp\ \bigl\{y_{r,y}\bigr\}_r
\ \bigm|\ \text{year } y$$

i.e. the joint law is invariant to within-year relabelling of which region receives which
weather. **Exchangeability holds under $H_0$ by construction**, which is what licenses the
test.

Held fixed by the permutation: the target $y_{r,y}$, the fold structure, all year effects,
every feature's marginal distribution, and the cross-section size $n_y$. Destroyed: the
region↔weather correspondence, and nothing else. The permutation is applied *before* the
pipeline, so the full fit-and-score chain runs on each draw.

**The statistic.** With $T=\overline{\mathrm{IC}}$ and $N_p$ draws $T^{(1)},\dots,T^{(N_p)}$:

$$z=\frac{T_{\mathrm{obs}}-\overline{T^{\text{null}}}}{\operatorname{sd}\bigl(T^{\text{null}}\bigr)},
\qquad
\hat p=\frac{1+\#\bigl\{b: T^{(b)}\ge T_{\mathrm{obs}}\bigr\}}{N_p+1} .$$

Structural stage: $T_{\mathrm{obs}}=+0.158$ against a null of $+0.013\pm0.040$, giving

$$z=\frac{0.158-0.013}{0.040}=3.63\ \ (\text{reported }+3.66\ \text{on unrounded inputs}),
\qquad \#\{\cdot\}=0 .$$

**The $p$-value floor.** With $N_p=23$ draws the smallest attainable $p$ is

$$\hat p_{\min}=\frac{1}{N_p+1}=\frac{1}{24}=0.042 ,$$

so zero exceedances cannot express anything stronger than $p\le0.042$ no matter how extreme
the observation. **The $z$-score, not the exceedance count, carries the inference here** —
and the honest way to strengthen the claim is more draws, not a smaller reported $p$.

### 7.4 The XGBoost verdict

Same test, same protocol, opposite outcome:

$$z_{\mathrm{XGB}}\in[+1.05,\ +1.37],
\qquad \#\bigl\{b: T^{(b)}\ge T_{\mathrm{obs}}\bigr\}=3\ \text{of }23 .$$

It sits inside its own null. Note that it **passed** the conventional test:

$$t=\frac{\overline{\mathrm{IC}}}{\operatorname{se}(\overline{\mathrm{IC}})}
\quad\text{against}\quad H_0':\ \mathbb{E}[\mathrm{IC}]=0 .$$

The two nulls are not the same object. $H_0'$ asks whether the model beats *nothing*. $H_0$
asks whether it beats *a version of itself with the region–weather link severed but all
selection machinery intact*. A pipeline with inner-split hyperparameter search, feature
selection and per-fold refitting generates apparent skill under $H_0'$ purely from that
machinery — which is exactly what the null distribution centred at $+0.013$ with dispersion
$0.040$ is measuring. **A $t$-test against zero is not a test of a machine-learning
pipeline.** The residual stage is excluded from all downstream results.

---

## §8 — Full-season book

> ⚠ Not yet run — see the warning in `PAPER1_OUTLINE.md` §8.

$$\Pi_y=\sum_i\tilde w_i\,y_{i,y},
\qquad
\mathrm{SR}=\frac{\bar\Pi}{\operatorname{sd}(\Pi)},
\qquad
\operatorname{TO}_y=\sum_i\bigl|\tilde w_{i,y}-\tilde w_{i,y-1}\bigr| .$$

Units are cross-sectional σ of yield anomaly throughout. **No conversion to currency
appears anywhere in this paper**; that would require the yield-to-price elasticity, which
is assumed rather than measured.

*(The threshold sweep and the Sharpe-vs-position-count algebra belong to Paper 2 §6.1 and
are derived there.)*

---

## Notes for when the statistics deepen

Three places where the current maths is weakest, in order of how much a fix would change a
conclusion:

1. **No interval on $\hat\theta$.** The Huber M-estimator has a sandwich covariance
   $\widehat{\operatorname{Var}}(\hat\theta)=M^{-1}\Omega M^{-1}$ with
   $\Omega=\mathbb{E}[\psi_\delta^2\,\nabla\hat y\nabla\hat y^{\top}]$. Computing it would
   answer whether $\kappa$ is identified at all — cheap, and it materially strengthens §5.
2. **$n_{\mathrm{eff}}=27$ is the binding constraint on everything.** A hierarchical model
   with region-level parameters shrunk toward a shared prior recovers power the pooled fit
   discards. ~40 lines of NumPyro.
3. **The iid-normal assumption in §6.4** is doing real work and is visibly false. Stationary
   bootstrap over years is the direct replacement.
