# When does a network model survive sampling?

This project grew out of my 2025 reading course (MAT495, University of Toronto), where I worked through chapters 1–4 of Harry Crane's *Probabilistic Foundations of Statistical Network Analysis* [1]. My notes from the course are in [`docs/reading-course-2025/`](docs/reading-course-2025/). The project picks up an example I left unfinished on page 4 of those notes.

## The question

We usually observe a network on $n$ nodes that is part of a larger population network on $N$ nodes. Suppose a model is fitted to the observed part. Does it describe the same thing it would describe on the full network?

Following Crane [1, Ch. 3], a family of distributions ($Y_n$) is **consistent under selection** if the induced subgraph on the first $n$ vertices of $Y_N$ has the same distribution as $Y_n$:

$$S_{n,N}\,Y_N \overset{d}{=} Y_n \quad \text{for all } n \le N.$$

If this fails, a parameter fitted to a sample means something different from the same parameter on the population.

## What's here so far

For small $N$, I compute both sides **exactly**. I list every graph on $N$ vertices (up to $N = 7$ for undirected models, $2^{21}$ graphs, and $N = 5$ for directed ones, $2^{20}$ graphs), get the distribution of the induced subgraph, and measure the total variation distance from the $n$-vertex model.

| Model | Consistent under selection? |
|---|---|
| Erdős–Rényi–Gilbert, $P(\text{edge}) = p$ | Yes (tested exactly, $N = 5 \to n = 3$) |
| ERGM with edge term only | Yes (same model as above) |
| $p_1$ model (directed; reciprocity $\rho$, sender $\alpha_i$, receiver $\beta_j$) [3] | Yes (tested exactly, $N = 5 \to n = 2, 3, 4$; gap $< 10^{-14}$) |
| $p_1$ plus $\tau \cdot$ (number of transitive triads $i \to j \to k,\ i \to k$) | **No** (gap $\approx 0.30$ at $\tau = 0.5$, $N = 4 \to n = 3$) |
| ERGM with triangle term, $P(y) \propto \exp(\theta \, T(y))$, $T(y)$ = number of triangles | **No** for every $\theta \neq 0$ |

![Consistency gap of the triangle ERGM](figures/triangle_ergm_gap.png)

**Figure 1.** Total variation distance between $S_{3,N}Y_N$ and $Y_3$ for the triangle ERGM, $P(y) \propto \exp(\theta \, T(y))$ with $T(y)$ the number of triangles in $y$, for $N = 4, 5, 6, 7$ and $\theta \in [0, 3]$. Both distributions are computed exactly by enumerating all graphs on $N$ vertices; see [`scripts/plot_gap.py`](scripts/plot_gap.py). The selection map and the definition of consistency follow Crane [1, Ch. 3]. That this model is not consistent under sampling is a special case of Shalizi and Rinaldo [2]; the figure shows the size of the gap for small $N$. Dotted lines: the mean-field prediction (see below). Circles mark the exact peaks, crosses the mean-field peaks.

The gap is zero at $\theta = 0$, grows with $N$, and peaks at a moderate $\theta$. At large $\theta$ the sample from $Y_N$ is almost always a triangle, so the gap follows the falling curve $7/(7 + e^\theta)$, the probability that $Y_3$ is *not* a triangle. Why the peak sits where it does is explained in the mean-field section below.

For example, with $\theta = 1$, the 3-node model gives the triangle probability $e/(7 + e) \approx 0.280$. That matches the hand calculation in my notes. But if you take 3 nodes from the 4-node model with the same $\theta$, the probability is $\approx 0.478$.

## Larger networks: MCMC

Enumeration stops at $N = 7$. For larger $N$, [`src/netconsist/mcmc.py`](src/netconsist/mcmc.py) samples from the triangle ERGM with a Metropolis chain. Each step proposes flipping one vertex pair $(i, j)$. The flip changes the triangle count by $\pm c_{ij}$, the number of common neighbours of $i$ and $j$, so it is accepted with probability $\min(1, e^{\pm\theta c_{ij}})$ and the normalising constant is never needed.

Because the model is exchangeable, the distribution of a 3-vertex sample depends only on its number of edges $k \in \{0, 1, 2, 3\}$, and the gap reduces to $\tfrac12 \sum_k |P_N(k) - P_3(k)|$ with $P_3 = (1, 3, 3, e^\theta)/(7 + e^\theta)$. Each sample contributes the fraction of all $\binom{N}{3}$ vertex triples with $k$ edges, computed from the edge, triangle and wedge counts.

Checks (in [`tests/test_mcmc.py`](tests/test_mcmc.py)):

- the triple counts match brute force, and the running edge and triangle counts stay exact;
- for $N = 5, 6, 7$ the MCMC gap matches the exact value to within $0.002$;
- at $\theta = 0$ (Erdős–Rényi with $p = 1/2$) the estimated gap is $\approx 0$;
- every estimate uses four chains, two started from the empty graph and two from the complete graph. In every run so far they agree.

![Selection gap as N grows](figures/triangle_ergm_gap_vs_N.png)

**Figure 2.** Total variation distance between $S_{3,N}Y_N$ and $Y_3$ for the triangle ERGM at fixed $\theta$, as the population size $N$ grows. Filled markers: exact enumeration ($N \le 7$). Open markers: MCMC, 4 chains × 2,000 samples, error bars $\pm 2$ standard errors (mostly smaller than the markers). Dashed lines: the limit $7/(7 + e^\theta)$, reached when $S_{3,N}Y_N$ is almost surely a triangle. Data: [`results/gap_vs_N.csv`](results/gap_vs_N.csv); code: [`scripts/plot_gap_vs_N.py`](scripts/plot_gap_vs_N.py).

For every $\theta > 0$ in the figure, the gap rises to $7/(7 + e^\theta)$, and smaller $\theta$ needs a larger $N$ to get there. Derivation of the sampler and the limit: [`docs/project-notes/2026-12-22_mcmc_triangle_ergm.pdf`](docs/project-notes/2026-12-22_mcmc_triangle_ergm.pdf).

## Why the curve has this shape: mean-field

Given every other edge, edge $(i, j)$ is present with probability $\sigma(\theta c_{ij})$, where $\sigma$ is the logistic function. Replacing $c_{ij}$ by its mean $(N-2)p^2$, as if the other edges were independent with density $p$, gives

$$p = \sigma\big(a\,p^2\big), \qquad a = \theta\,(N - 2).$$

For every $a \ge 0$ this has exactly one solution $p^*(a)$. It rises from $\tfrac12$ at $a = 0$, with $1 - p^*(a) \approx e^{-a}$ for large $a$. Treating the three sampled edges as independent gives $P_N(k) \approx \text{Binomial}(3, p^*)$, and once the switch is under way

$$\text{gap} \approx (p^*)^3 - \frac{e^\theta}{7 + e^\theta}.$$

Code: [`src/netconsist/meanfield.py`](src/netconsist/meanfield.py); checks: [`tests/test_meanfield.py`](tests/test_meanfield.py). Derivation: [`docs/project-notes/2026-12-25_meanfield_gap_shape.pdf`](docs/project-notes/2026-12-25_meanfield_gap_shape.pdf).

What this explains:

1. **One combination of $\theta$ and $N$.** The density depends only on $a = \theta(N-2)$, so the probability that a sample is a triangle falls on a single curve for every $\theta$ and $N$ (Figure 3a).
2. **A smooth switch, not a jump.** Because the solution is unique, the density rises smoothly with $a$. This is consistent with chains started from the empty and the complete graph always agreeing. $P_N(3)$ passes $\tfrac12$ at $a \approx 2.1$, and the gap reaches half its limit at $a \approx 2.3$–$2.5$, so the switch happens at $\theta \sim 1/N$.
3. **The size of the gap.** Over all 56 exact and MCMC points the mean-field gap is off by $0.0075$ on average, and by at most $0.01$ for $N \ge 15$ (Figure 3b). It is worst at $N = 4$ (error up to $0.07$), where $c_{ij}$ has only two terms.
4. **Where the peak is.** At fixed $N$, $(p^*)^3$ rises at rate $\approx 3(N-2)e^{-\theta(N-2)}$ and $e^\theta/(7+e^\theta)$ at rate $7e^\theta/(7+e^\theta)^2$. Setting them equal gives
   $$\theta_{\text{peak}}\,(N - 2) \approx \ln(N - 2) + \ln\tfrac{192}{7},$$
   so the peak sits at $\theta \sim \log N / N$, later than the switch. Its height tends to $7/8$ as $N \to \infty$.

| $N$ | 4 | 5 | 6 | 7 |
|---|---|---|---|---|
| exact peak $\theta$ | 1.87 | 1.36 | 1.09 | 0.92 |
| mean-field peak $\theta$ | 1.75 | 1.30 | 1.06 | 0.90 |

![Mean-field collapse and fit](figures/meanfield_collapse.png)

**Figure 3.** (a) Probability that the 3-vertex sample is a triangle, $P_N(3)$, against $a = \theta(N-2)$, for the four values of $\theta$ in Figure 2. Filled markers: exact ($N \le 7$); open markers: MCMC. Black line: the mean-field prediction $(p^*(a))^3$. (b) The gap against $N$ (markers, as in Figure 2) with the mean-field prediction for each $\theta$ (lines). The kinks in the lines are real: TV is a sum of absolute values, so its slope changes when one of the differences $P_N(k) - P_3(k)$ changes sign. Code: [`scripts/plot_meanfield.py`](scripts/plot_meanfield.py).

The approximation ignores correlations between edges, which is why it improves as $N$ grows and $c_{ij}$ concentrates around its mean. For dense graphs in the large-$N$ limit, Chatterjee and Diaconis [4] make this rigorous: with a nonnegative triangle parameter the model is close to an Erdős–Rényi graph whose density solves a variational problem of the same form.

+## Other Sampling Schemes
+
+Consistency under selection assumes the observed vertices are chosen without looking at the network. Many real samples are not: they are reached through edges. Following Crane [1, Ch. 3], a sampling scheme chooses which vertices are observed, and the choice may depend on $Y_N$. [`src/netconsist/sampling.py`](src/netconsist/sampling.py) compares four schemes, each observing the induced subgraph on 3 vertices:
+
+| Scheme | How the 3 vertices are chosen | P(sample is a triangle), given the population graph |
+|---|---|---|
+| vertex | uniformly at random | $T / \binom{N}{3}$ |
+| edge | a uniformly random edge, then a uniformly random third vertex | $3T / \big(E(N-2)\big)$ |
+| path | a uniformly random 2-path $i - j - k$ | $3T / W$ (global clustering coefficient) |
+| snowball | a uniformly random seed of degree $\ge 2$, then 2 of its neighbours | mean local clustering coefficient |
+
+Here $E$ is the number of edges, $T$ is the number of triangles and $W$ is the numbr of 2-paths. Two conventions: each scheme is conditioned on producing a sample, and the sample is compared with $Y_3$ up to relabelling. For exchangeable models, vertex sampling is the same as selection.
+
+Exact values come from enumeration ($N \le 7$); for larger $N$ the MCMC sampler records all four schemes at once, keeping a running count of triangles at each vertex. Checks in [`tests/test_sampling.py`](tests/test_sampling.py): the formulas match a literal enumeration of every possible sample, vertex sampling reproduces the selection results, MCMC matches the exact distributions to within $0.001$, and Erdős–Rényi reaches the large-$N$ limits below. Derivations: [`docs/project-notes/2026-12-26_sampling_schemes.pdf`](docs/project-notes/2026-12-26_sampling_schemes.pdf).
+
+![Sampling schemes](figures/sampling_schemes.png)
+
+**Figure 4.** The 3-vertex sample under four schemes, compared with $Y_3$, for Erdős–Rényi with $p = 1/2$ (top) and the triangle ERGM with $\theta = 0.1$ (bottom). Left: TV distance from $Y_3$. Right: probability that the sample is a triangle; dashed line: the value for $Y_3$. Filled markers: exact; open markers: MCMC (4 chains × 2,000 samples). In the top-left panel the path line lies under the snowball line. Dotted line, bottom left: $7/(7 + e^{0.1})$. Data: [`results/sampling_schemes.csv`](results/sampling_schemes.csv); code: [`scripts/plot_sampling_schemes.py`](scripts/plot_sampling_schemes.py).
+
+What the figure shows:
+
+1. **Erdős–Rényi is consistent only under vertex sampling.** Edge sampling guarantees one edge, and the other two are present independently with probability $p$, so the gap tends to $0.25$ and the triangle frequency to $p^2 = 1/4$. Path and snowball sampling guarantee two edges, and the third closes the triangle with probability $\approx p$, so the triangle frequency tends to $1/2$, four times the true $1/8$. Consistency is a property of a model and a sampling scheme together.
+2. **TV can hide the size of the bias.** Path and snowball samples always have at least two edges, while $Y_3$ puts probability $4/(7 + e^\theta)$ on fewer. As long as the sample's triangle frequency is between $P_3(3)$ and $1 - P_3(2)$, the TV distance equals exactly that mass, $1/2$ for Erdős–Rényi with $p = 1/2$, whatever the triangle frequency is. The right-hand panels show what TV misses.
+3. **Path and snowball sampling differ for small networks.** Path sampling weights each vertex by its number of 2-paths, so it measures global clustering; snowball sampling weights every eligible vertex equally, so it measures average local clustering. They agree as $N$ grows.
+4. **For the triangle ERGM, the sampling bias comes first and the model's bias takes over.** Well below the switch, which at $\theta = 0.1$ is around $N \approx 25$ ($a = \theta(N-2) \approx 2.3$), the network looks like Erdős–Rényi and the gaps are ordered vertex < edge < path ≈ snowball. Once the network is nearly complete, every scheme sees a triangle and all four gaps approach $7/(7 + e^\theta)$.
+

## Roadmap

- [x] $p_1$ model (directed, with reciprocity $\rho$ and attractiveness $\alpha_i, \beta_j$). Check numerically the consistency I proved in Exercise 3.1. Derivation: [`docs/project-notes/2026-12-18_p1_consistency.pdf`](docs/project-notes/2026-12-18_p1_consistency.pdf).
- [x] Extend the exact computation to $N = 7$.
- [x] Use MCMC for larger $N$ and track how the gap grows.
- [x] Explain the shape of the gap curve (where it peaks, and how that depends on $N$).
- [x] Other sampling schemes from Ch. 3: edge and snowball sampling instead of vertex selection.
- [ ] Ch. 4 extension: simulate preferential attachment and check that the degree exponent is $3 + \delta/m$. Answer the question in my notes about what $\delta$ means as $\delta \to -m$.
- [ ] Two-page write-up (PDF).

## Running it

```bash
pip install -e ".[dev]"
pytest
python scripts/plot_gap.py
python scripts/plot_gap_vs_N.py   # about 15 seconds; writes results/gap_vs_N.csv
python scripts/plot_meanfield.py  # reads results/gap_vs_N.csv
```

## References

[1] H. Crane. *Probabilistic Foundations of Statistical Network Analysis*. Monographs on Statistics and Applied Probability 157. Chapman & Hall/CRC, Boca Raton, FL, 2018. ISBN 978-1-138-63015-4. Chapters 1–4.

[2] C. R. Shalizi and A. Rinaldo. Consistency under sampling of exponential random graph models. *Annals of Statistics*, 41(2):508–535, 2013. [doi:10.1214/12-AOS1044](https://doi.org/10.1214/12-AOS1044)

[3] P. W. Holland and S. Leinhardt. An exponential family of probability distributions for directed graphs. *Journal of the American Statistical Association*, 76(373):33–50, 1981.

[4] S. Chatterjee and P. Diaconis. Estimating and understanding exponential random graph models. *Annals of Statistics*, 41(5):2428–2461, 2013. [doi:10.1214/13-AOS1155](https://doi.org/10.1214/13-AOS1155)
