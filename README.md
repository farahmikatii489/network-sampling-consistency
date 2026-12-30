# When does a network model survive sampling?

## Abstract

**Question.** Under the same parameters, does a part of a network follow the same model as the full network?

**Method.** I compare the distribution of a small sample from a large network with the distribution the model gives for a network the size of the sample. I use exact enumeration for networks of up to 7 vertices, MCMC for up to 60, and a mean-field approximation to explain the results.

**Main Findings.**

- A model that rewards triangles (an ERGM) is not consistent under sampling [2]. In this project I measure how large the gap is. For any positive triangle parameter $\theta$, it approaches $7/(7 + e^\theta)$ as the network grows.
- A mean-field approximation explains the shape of the gap. It depends mainly on $\theta(N - 2)$, and the prediction is within $0.01$ of the computed values for $N \ge 15$.
- Sampling methods matter as much as the model. In an Erdős–Rényi network with $p = 1/2$, following paths makes triangles look about four times as common as they are.

**Scope.** I compare distributions at fixed parameter values. I don't estimate parameters from sampled data.

**More details.** [Full analysis](#the-question) · [My contributions and use of AI](#contributions-and-use-of-ai) · [Handwritten derivations](docs/project-notes/)

## Background

This project grew out of my 2025 reading course (MAT495, University of Toronto), where I worked through chapters 1–4 of Harry Crane's *Probabilistic Foundations of Statistical Network Analysis* [1]. My notes from the course are in [`docs/reading-course-2025/`](docs/reading-course-2025/). The project picks up an example I left unfinished on pages 4 and 5 of those notes.

## The Question

We usually observe a network on $n$ vertices that is part of a larger population network on $N$ vertices. If the full network follows a model with given parameters, does the observed part follow the same model with the same parameters?

Following Crane [1, Ch. 3], a family of distributions ($Y_n$) is **consistent under selection** if the induced subgraph on the first $n$ vertices of $Y_N$ has the same distribution as $Y_n$:

$$S_{n,N}\,Y_N \overset{d}{=} Y_n \quad \text{for all } n \le N.$$

If this fails, a parameter fitted to a sample means something different from the same parameter on the population.

## Small Networks: Exact Enumeration

For small $N$, I compute both sides **exactly**. I list every graph on $N$ vertices (up to $N = 7$ for undirected models, $2^{21}$ graphs, and $N = 5$ for directed ones, $2^{20}$ graphs), get the distribution of the induced subgraph, and measure the total variation distance from the $n$-vertex model.

| Model | Consistent under selection? |
|---|---|
| Erdős–Rényi–Gilbert, $P(\text{edge}) = p$ | Yes (tested exactly, $N = 5 \to n = 3$) |
| ERGM with edge term only | Yes (same model as above) |
| $p_1$ model (directed; reciprocity $\rho$, sender $\alpha_i$, receiver $\beta_j$) [3] | Yes (tested exactly, $N = 5 \to n = 2, 3, 4$; gap $< 10^{-14}$) |
| $p_1$ plus $\tau \cdot$ (number of transitive triads $i \to j \to k,\ i \to k$) | **No** (gap $\approx 0.49$ at $\tau = 0.5$ with $\rho = \theta = \alpha_i = \beta_j = 0$, $N = 4 \to n = 3$; it depends on the other parameters, from $0.04$ to $0.67$ over 12 random draws) |
| ERGM with triangle term, $P(y) \propto \exp(\theta \, T(y))$, $T(y)$ = number of triangles | **No** for every $\theta \neq 0$ (proof below) |
| Preferential attachment, vertices in order of arrival | Yes, but not under random vertex sampling ([see below](#answering-the-question)) |

![Consistency gap of the triangle ERGM](figures/triangle_ergm_gap.png)

**Figure 1.** Total variation distance between $S_{3,N}Y_N$ and $Y_3$ for the triangle ERGM, $P(y) \propto \exp(\theta \, T(y))$ with $T(y)$ the number of triangles in $y$, for $N = 4, 5, 6, 7$ and $\theta \in [-3, 3]$. Both distributions are computed exactly by enumerating all graphs on $N$ vertices. The selection map and the definition of consistency follow Crane [1, Ch. 3]. That this model is not consistent under sampling is a special case of Shalizi and Rinaldo [2]; the figure shows the size of the gap for small $N$. Dotted lines: the mean-field prediction for $\theta \ge 0$ (see below). Circles mark the exact peaks, crosses the mean-field peaks. Code: [`scripts/plot_gap.py`](scripts/plot_gap.py).

**Why every $\theta \neq 0$ fails.** Compare two outcomes for the first three vertices when $N \ge 4$: no edges, and only the edge $(1, 2)$. Under $Y_3$ they are equally likely, since neither has a triangle. Under $S_{3,N}Y_N$, adding the edge $(1, 2)$ to a graph multiplies its weight by $e^{\theta c_{12}}$, where $c_{12}$ is the number of common neighbours of vertices 1 and 2, so the ratio of the two probabilities is

$$\frac{P(S_{3,N}Y_N = \{12\})}{P(S_{3,N}Y_N = \emptyset)} = E\big[e^{\theta c_{12}} \mid S_{3,N}Y_N = \emptyset\big].$$

Since $c_{12} \ge 1$ with positive probability, this is above $1$ for $\theta > 0$ and below $1$ for $\theta < 0$, so the two distributions differ.

For $\theta > 0$ the gap grows with $N$ and peaks at a moderate $\theta$. At large $\theta$ the sample from $Y_N$ is almost always a triangle, so the gap follows the falling curve $7/(7 + e^\theta)$, the probability that $Y_3$ is *not* a triangle. Why the peak sits where it does is explained in the mean-field section below.

For $\theta < 0$ triangles are penalised. The gap still grows with $N$ but is much smaller, and it levels off instead of peaking: as $\theta \to -\infty$ both models become uniform over triangle-free graphs, and the gap tends to $0.063$, $0.104$, $0.134$, $0.157$ for $N = 4, 5, 6, 7$. I only have exact values here. The MCMC and mean-field results below are for $\theta \ge 0$.

For example, with $\theta = 1$, the 3-vertex model gives the triangle probability $e/(7 + e) \approx 0.280$. That matches the hand calculation in my notes. But if you take 3 vertices from the 4-vertex model with the same $\theta$, the probability is $\approx 0.478$.

## Larger Networks: MCMC

Enumeration stops at $N = 7$. For larger $N$, [`src/netconsist/mcmc.py`](src/netconsist/mcmc.py) samples from the triangle ERGM with a Metropolis chain. Each step proposes flipping one vertex pair $(i, j)$. The flip changes the triangle count by $\pm c_{ij}$, the number of common neighbours of $i$ and $j$, so it is accepted with probability $\min(1, e^{\pm\theta c_{ij}})$ and the normalising constant is never needed.

Because the model is exchangeable, the distribution of a 3-vertex sample depends only on its number of edges $k \in \{0, 1, 2, 3\}$, and the gap reduces to $\tfrac12 \sum_k |P_N(k) - P_3(k)|$ with $P_3 = (1, 3, 3, e^\theta)/(7 + e^\theta)$. Each sample contributes the fraction of all $\binom{N}{3}$ vertex triples with $k$ edges, computed from the edge, triangle and wedge counts.

Checks (in [`tests/test_mcmc.py`](tests/test_mcmc.py)):

- the triple counts match brute force, and the running edge and triangle counts stay exact;
- for $N = 5, 6, 7$ the MCMC gap matches the exact value to within $0.02$, the tolerance used in the tests;
- at $\theta = 0$ (Erdős–Rényi with $p = 1/2$) the estimated gap is $\approx 0$;
- every estimate uses four chains, two started from the empty graph and two from the complete graph. If two chains differ by $0.05$ or more in TV distance, the estimate comes with a warning, and the plotting scripts stop. In every run behind the figures they agree.

![Selection gap as N grows](figures/triangle_ergm_gap_vs_N.png)

**Figure 2.** Total variation distance between $S_{3,N}Y_N$ and $Y_3$ for the triangle ERGM at fixed $\theta$, as the population size $N$ grows. Filled markers: exact enumeration ($N \le 7$). Open markers: MCMC, 4 chains × 2,000 samples, error bars 95% confidence intervals (mostly smaller than the markers). With only four chains these are $\pm 3.18$ standard errors, from the $t$ distribution with 3 degrees of freedom. Dashed lines: the limit $7/(7 + e^\theta)$, reached when $S_{3,N}Y_N$ is almost surely a triangle. Data: [`results/gap_vs_N.csv`](results/gap_vs_N.csv); code: [`scripts/plot_gap_vs_N.py`](scripts/plot_gap_vs_N.py).

For every $\theta > 0$ in the figure, the gap rises to $7/(7 + e^\theta)$, and smaller $\theta$ needs a larger $N$ to get there. Derivation of the sampler, and of the limit once $S_{3,N}Y_N$ is almost surely a triangle: [`docs/project-notes/2026-12-22_mcmc_triangle_ergm.pdf`](docs/project-notes/2026-12-22_mcmc_triangle_ergm.pdf).

**Why the sample is almost surely a triangle.** Fix $\theta > 0$ and take $m$ edges out of the complete graph $K_N$. Each missing edge was in $N - 2$ triangles, and each destroyed triangle is counted at most three times, so at least $m(N-2)/3$ triangles are lost. A graph with $m$ missing edges therefore has weight at most $e^{-\theta m (N-2)/3}$ relative to $K_N$. Summing over all graphs,

$$P(Y_N = K_N) \ge \Big(1 + e^{-\theta (N-2)/3}\Big)^{-\binom{N}{2}} \to 1,$$

because $\binom{N}{2} e^{-\theta(N-2)/3} \to 0$. When $Y_N = K_N$ every 3-vertex sample is a triangle, so $P_N(3) \to 1$ and the gap tends to $1 - P_3(3) = 7/(7 + e^\theta)$. The bound is loose: the mean-field section shows that the switch happens much earlier.

## Why the Curve Has This Shape: Mean-Field

Given every other edge, edge $(i, j)$ is present with probability $\sigma(\theta c_{ij})$, where $\sigma$ is the logistic function. Replacing $c_{ij}$ by its mean $(N-2)p^2$, as if the other edges were independent with density $p$, gives

$$p = \sigma\big(a\,p^2\big), \qquad a = \theta\,(N - 2).$$

For every $a \ge 0$ this has exactly one solution $p^{\ast}(a)$. It rises from $\tfrac12$ at $a = 0$, with $1 - p^{\ast}(a) \approx e^{-a}$ for large $a$. Treating the three sampled edges as independent gives $P_N(k) \approx \text{Binomial}(3, p^{\ast})$, and once the switch is under way

$$\text{gap} \approx (p^{\ast})^3 - \frac{e^\theta}{7 + e^\theta}.$$

Code: [`src/netconsist/meanfield.py`](src/netconsist/meanfield.py); checks: [`tests/test_meanfield.py`](tests/test_meanfield.py). Derivation: [`docs/project-notes/2026-12-25_meanfield_gap_shape.pdf`](docs/project-notes/2026-12-25_meanfield_gap_shape.pdf).

What this explains:

1. **One combination of $\theta$ and $N$.** In the approximation the density depends only on $a = \theta(N-2)$, so the probability that a sample is a triangle is one curve for every $\theta$ and $N$. The real values follow it closely but not exactly (Figure 3a): at $a = 2$ they run from $0.478$ at $N = 4$ down to about $0.442$ at $N = 22$, against a predicted $0.441$.
2. **A smooth switch, not a jump.** Because the solution is unique, the density rises smoothly with $a$. This is consistent with chains started from the empty and the complete graph always agreeing. $P_N(3)$ passes $\tfrac12$ at $a \approx 2.1$, and the gap reaches half its limit at $a$ between $2.3$ and $2.5$, so the switch happens at $\theta \sim 1/N$.
3. **The size of the gap.** Over all 56 exact and MCMC points the mean-field gap is off by $0.0075$ on average, and by at most $0.01$ for $N \ge 15$ (Figure 3b). It is worst at $N = 4$ (error up to $0.07$), where $c_{ij}$ has only two terms.
4. **Where the peak is.** At fixed $N$, $(p^{\ast})^3$ rises at rate $\approx 3(N-2)e^{-\theta(N-2)}$ and $e^\theta/(7+e^\theta)$ at rate $7e^\theta/(7+e^\theta)^2$. Setting them equal gives
   $$\theta_{\text{peak}}\,(N - 2) \approx \ln(N - 2) + \ln\tfrac{192}{7},$$
   so the peak sits at $\theta \sim \ln N / N$, later than the switch. Its height tends to $7/8$ as $N \to \infty$.

| $N$ | 4 | 5 | 6 | 7 |
|---|---|---|---|---|
| exact peak $\theta$ | 1.87 | 1.36 | 1.09 | 0.92 |
| mean-field peak $\theta$ | 1.75 | 1.30 | 1.06 | 0.90 |

![Mean-field collapse and fit](figures/meanfield_collapse.png)

**Figure 3.** (a) Probability that the 3-vertex sample is a triangle, $P_N(3)$, against $a = \theta(N-2)$, for the four values of $\theta$ in Figure 2. Filled markers: exact ($N \le 7$); open markers: MCMC. Black line: the mean-field prediction $(p^{\ast}(a))^3$. (b) The gap against $N$ (markers, as in Figure 2) with the mean-field prediction for each $\theta$ (lines). The kinks in the lines are real: TV is a sum of absolute values, so its slope changes when one of the differences $P_N(k) - P_3(k)$ changes sign. Code: [`scripts/plot_meanfield.py`](scripts/plot_meanfield.py).

The approximation ignores correlations between edges, which is why it improves as $N$ grows and $c_{ij}$ concentrates around its mean. For dense graphs in the limit of large $N$, Chatterjee and Diaconis [4] make this rigorous: with a nonnegative triangle parameter the model is close to an Erdős–Rényi graph whose density solves a variational problem of the same form.

## Other Sampling Schemes

So far the sample has been a fixed set of vertices, chosen without looking at the network. Real samples are often reached through the network instead: you start from an edge or a person and follow links. Crane [1, Ch. 3] treats this as a sampling scheme that can depend on $Y_N$. I compare four schemes, each observing the induced subgraph on 3 vertices ([`src/netconsist/sampling.py`](src/netconsist/sampling.py)):

| Scheme | How the 3 vertices are chosen | P(triangle) for a given graph |
|---|---|---|
| vertex | uniformly at random | $T / \binom{N}{3}$ |
| edge | a random edge, then a random third vertex | $3T / \big(E(N-2)\big)$ |
| path | a random 2-path $i - j - k$ | $3T / W$ (global clustering) |
| snowball | a random vertex of degree $\ge 2$, then 2 of its neighbours | average local clustering |

"Snowball" is used narrowly here: one seed, one wave, two contacts. Snowball sampling usually follows all contacts, or a fixed number of them, over several waves, which gives samples of varying size.

$E$, $T$ and $W$ are the numbers of edges, triangles and 2-paths. I condition on the scheme being able to produce a sample (edge sampling needs at least one edge, for example), and compare samples with $Y_3$ by their number of edges, since the sampler doesn't know which vertex is vertex 1. Edge, path and snowball samples always contain at least one or two edges, so they can never match a $Y_3$ that might be empty. To separate that from a real difference, I also compare with $Y_3$ sampled by the same scheme, which is $Y_3$ given that it has at least one edge (edge) or two (path, snowball). For exchangeable models, vertex sampling is the same as selection. Values are exact for $N \le 7$ and from MCMC above that, and the tests check each formula against a brute-force enumeration of every possible sample. Derivations: [`docs/project-notes/2026-12-26_sampling_schemes.pdf`](docs/project-notes/2026-12-26_sampling_schemes.pdf).

![Sampling schemes](figures/sampling_schemes.png)

**Figure 4.** TV distance from $Y_3$ (left), TV distance from $Y_3$ sampled by the same scheme (middle) and probability that the sample is a triangle (right) under each scheme, for Erdős–Rényi with $p = 1/2$ (top) and the triangle ERGM with $\theta = 0.1$ (bottom). Filled markers are exact, open markers MCMC (4 chains × 2,000 samples). Dashed line: the triangle probability for $Y_3$. Dotted line: the limit $7/(7 + e^\theta)$. In the top-left panel the path and snowball lines overlap. Data: [`results/sampling_schemes.csv`](results/sampling_schemes.csv); code: [`scripts/plot_sampling_schemes.py`](scripts/plot_sampling_schemes.py).

What I found:

- Erdős–Rényi is only consistent under vertex sampling. Edge sampling always includes one edge, so the triangle frequency goes to $p^2 = 1/4$ instead of $1/8$. Path and snowball sampling always include two edges, and it goes to $p = 1/2$, four times too high. So whether a model is consistent depends on how the sample is drawn, not just on the model.
- TV doesn't show this well. Path and snowball samples never have fewer than two edges, so over a wide range of triangle frequencies their TV distance stays at $P_3(0) + P_3(1)$, which is $1/2$ here. That's why I plot the triangle frequency as well.
- The gap isn't only there because those samples can't be empty. Against $Y_3$ sampled by the same scheme, the Erdős–Rényi gap is smaller but still grows with $N$: for path sampling from $0.06$ at $N = 4$ to $0.19$ at $N = 7$ and $1/4$ in the limit, and for edge sampling to $5/28 \approx 0.18$. A larger network gives the sampler more edges and paths to choose from, and triangles contain more of them.
- Path and snowball sampling aren't the same for small networks. Path sampling gives more weight to high-degree vertices (global clustering), while snowball sampling weights vertices equally (average local clustering). They converge as $N$ grows.
- For the triangle ERGM, the scheme matters while the network still looks like Erdős–Rényi, below the switch at $N \approx 25$ for $\theta = 0.1$. Once the network is nearly complete, every scheme sees a triangle and all four gaps from $Y_3$ approach $7/(7 + e^\theta)$.

## Growing the Network: Preferential Attachment

Everything above goes from a large network down to a sample. Chapter 4 of Crane goes the other way and builds $Y_N$ by growing $Y_n$. The main example is preferential attachment: each new vertex joins $m$ distinct existing vertices, chosen with probability proportional to $\deg(v) + \delta$, where $\delta > -m$. (My course notes use a different convention: they pick $m$ whole vertices with weight $\deg(v) + \delta/m$. That is the same model with $\delta$ replaced by $\delta/m$, so its exponent would be $3 + \delta/m^2$. I put the full $\delta$ on each vertex to match van der Hofstad, where $\delta/m$ is the offset of each of the $m$ single-edge vertices that are merged into one [5, Section 8.2].) The notes left two questions about it: what does $\delta$ mean, and why do power laws show up?

I start from a complete graph on $m + 1$ vertices and grow it to $n = 10^6$ ([`src/netconsist/attachment.py`](src/netconsist/attachment.py)). For large $n$, the fraction of vertices with degree $k \ge m$ should approach

$$p_k = \Big(2 + \frac{\delta}{m}\Big)\frac{\Gamma(k+\delta)\,\Gamma(m+2+\delta+\delta/m)}{\Gamma(m+\delta)\,\Gamma(k+3+\delta+\delta/m)},$$

which decays like $k^{-(3+\delta/m)}$. Van der Hofstad [5, Theorem 8.3] proves this for a version of the model that allows self-loops and repeated edges. Mine doesn't allow either, so I check the formula against the simulation. Derivation: [`docs/project-notes/2026-12-29_preferential_attachment_notes.pdf`](docs/project-notes/2026-12-29_preferential_attachment_notes.pdf).

![Preferential attachment](figures/preferential_attachment.png)

**Figure 5.** Preferential attachment with $m = 2$. (a) Degree distribution for three values of $\delta$, simulated (markers, averaged over bins of increasing width) and $p_k$ (lines). At $\delta = -1.8$ the first marker averages degrees 2 and 3 (about $0.85$ and $0.07$ of the vertices), so it sits off the line, and the two highest-degree markers, including the biggest hub, fall below the bottom of the plot. (b) Tail exponent fitted to degrees $\ge 40$ with the estimator of Clauset, Shalizi and Newman [6], with error bars of $\pm 2$ standard errors. Data: [`results/attachment.csv`](results/attachment.csv); code: [`scripts/plot_attachment.py`](scripts/plot_attachment.py).

For $\delta \le 0$ the fitted exponent is within $0.05$ of $3 + \delta/m$ for the seed plotted here, and within $0.1$ across 16 seeds. At $\delta = -1.8$ it is low on average, because $p_k$ is the limit as $n \to \infty$ and the network is still too small. The average fit rises from $1.89$ at $n = 10^4$ to $2.07$ at $n = 10^6$ and $2.10$ at $n = 10^7$, towards the $2.12$ that the same estimator gives on the exact $p_k$. These numbers, and the hub sizes below, are in [`results/attachment_seeds.csv`](results/attachment_seeds.csv), made with [`scripts/attachment_seeds.py`](scripts/attachment_seeds.py).

For $\delta > 0$ the fit is also too low, for example $4.23$ instead of $4.5$ at $\delta/m = 1.5$, but here the simulation isn't the problem: applying the same estimator to the exact $p_k$ gives the same low values (dotted line). $p_k$ only behaves like a power law once $k$ is much larger than $m + \delta$, and $40$ isn't large enough there.

As for what $\delta$ means, a new vertex starts with weight $m + \delta$, so $\delta$ sets how much of a chance it gets before anyone has linked to it.

- As $\delta \to -m$ that weight goes to $0$, and vertices nobody has linked to are almost never chosen. The exponent goes to $2$. At $\delta = -1.8$, about 85% of vertices still have only their original 2 edges, and the biggest hub is joined to 13–19% of the network, over 16 seeds.
- At $\delta = 0$ this is the Barabási–Albert model with exponent $3$. Half the vertices keep degree 2, and the biggest hub reaches only 0.2–0.4% of the network.
- As $\delta \to \infty$ the degrees stop mattering and every vertex is equally likely to be chosen, so the power law disappears.

This is in line with how the largest degree grows in van der Hofstad's version, $n^{1/(2+\delta/m)}$ [5, Theorem 8.14]. It is $\sqrt{n}$ at $\delta = 0$ and gets close to $n$ as $\delta \to -m$.

So the power law comes from vertices gaining edges in proportion to the edges they already have, and $\delta$ controls how strong that effect is.

### Answering the Question

Does preferential attachment survive sampling? It depends on how the sample is taken.

**In order of arrival, yes.** A new vertex only adds edges between itself and older vertices. It never changes the edges among vertices that were already there, so the first $n$ arrivals of $Y_N$ *are* $Y_n$, and $S_{n,N}\,Y_N \overset{d}{=} Y_n$ for every $m$ and $\delta$. Unlike the triangle ERGM, the model has plenty of dependence between edges and is still consistent, because it is built by growing. Enumerating every history for $N \le 7$ gives a gap below $10^{-14}$ ([`tests/test_attachment.py`](tests/test_attachment.py)).

**For randomly chosen vertices, no.** Arrival order matters in this model, so vertex sampling is not the same as selection. The gap between 3 random vertices of $Y_N$ and $Y_3$ at $\delta = 0$ is:

| $N$ | 4 | 5 | 6 | 7 |
|---|---|---|---|---|
| $m = 1$ | 0.375 | 0.567 | 0.679 | 0.751 |
| $m = 2$ | 0.500 | 0.710 | 0.814 | 0.873 |

It tends to $1$. $Y_N$ has fewer than $mN$ edges among $\binom{N}{2}$ pairs, so the chance that 3 random vertices have any edge between them is at most $3mN/\binom{N}{2} \to 0$, while $Y_3$ always has at least two edges (it is a path for $m = 1$ and a triangle for $m = 2$).

The answer to the title is about both the model and the sample together. The triangle ERGM fails even for a fixed set of vertices, Erdős–Rényi survives vertex sampling but not sampling through its edges, and preferential attachment survives only if you know who came first.

## Running It

```bash
pip install -e ".[dev]"
pytest
python scripts/plot_gap.py
python scripts/plot_gap_vs_N.py  # writes results/gap_vs_N.csv
python scripts/plot_meanfield.py  # reads results/gap_vs_N.csv
python scripts/plot_sampling_schemes.py  # writes results/sampling_schemes.csv
python scripts/plot_attachment.py  # writes results/attachment.csv
python scripts/attachment_seeds.py  # writes results/attachment_seeds.csv
```

## Contributions and Use of AI

**My work.** The project stems from my Winter 2025 reading course at the University of Toronto with the Department of Mathematics. The starting example, the plan to compare the 3- and 4-node models, and the questions about preferential attachment are all in my [course notes](docs/reading-course-2025/), written before I used AI on this project. I set the project's scope, worked through the derivations and wrote them up by hand in [`docs/project-notes/`](docs/project-notes/), and ran, tested and revised the code. 

**Use of AI.**  I used Claude as an assistant in this project. It was used to write code and tests, suggested some of the extensions, including the mean-field approach and helped me draft this README.

## References

[1] H. Crane. *Probabilistic Foundations of Statistical Network Analysis*. Monographs on Statistics and Applied Probability 157. Chapman & Hall/CRC, Boca Raton, FL, 2018. ISBN 978-1-138-63015-4. Chapters 1–4.

[2] C. R. Shalizi and A. Rinaldo. Consistency under sampling of exponential random graph models. *Annals of Statistics*, 41(2):508–535, 2013. [doi:10.1214/12-AOS1044](https://doi.org/10.1214/12-AOS1044)

[3] P. W. Holland and S. Leinhardt. An exponential family of probability distributions for directed graphs. *Journal of the American Statistical Association*, 76(373):33–50, 1981.

[4] S. Chatterjee and P. Diaconis. Estimating and understanding exponential random graph models. *Annals of Statistics*, 41(5):2428–2461, 2013. [doi:10.1214/13-AOS1155](https://doi.org/10.1214/13-AOS1155)

[5] R. van der Hofstad. *Random Graphs and Complex Networks, Volume 1*. Cambridge University Press, 2017. Chapter 8.

[6] A. Clauset, C. R. Shalizi and M. E. J. Newman. Power-law distributions in empirical data. *SIAM Review*, 51(4):661–703, 2009. [doi:10.1137/070710111](https://doi.org/10.1137/070710111)