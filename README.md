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

**Figure 1.** Total variation distance between $S_{3,N}Y_N$ and $Y_3$ for the triangle ERGM, $P(y) \propto \exp(\theta \, T(y))$ with $T(y)$ the number of triangles in $y$, for $N = 4, 5, 6, 7$ and $\theta \in [0, 3]$. Both distributions are computed exactly by enumerating all graphs on $N$ vertices; see [`scripts/plot_gap.py`](scripts/plot_gap.py). The selection map and the definition of consistency follow Crane [1, Ch. 3]. That this model is not consistent under sampling is a special case of Shalizi and Rinaldo [2]; the figure shows the size of the gap for small $N$.

The gap is zero at $\theta = 0$, grows with $N$, and peaks at a moderate $\theta$. At large $\theta$, both distributions pile up on the complete graph, so the gap shrinks again. Explaining why it peaks where it does is one of the next steps.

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

## Roadmap

- [x] $p_1$ model (directed, with reciprocity $\rho$ and attractiveness $\alpha_i, \beta_j$). Check numerically the consistency I proved in Exercise 3.1. Derivation: [`docs/project-notes/2026-12-18_p1_consistency.pdf`](docs/project-notes/2026-12-18_p1_consistency.pdf).
- [x] Extend the exact computation to $N = 7$.
- [x] Use MCMC for larger $N$ and track how the gap grows.
- [ ] Explain the shape of the gap curve (where it peaks, and how that depends on $N$).
- [ ] Other sampling schemes from Ch. 3: edge and snowball sampling instead of vertex selection.
- [ ] Ch. 4 extension: simulate preferential attachment and check that the degree exponent is $3 + \delta/m$. Answer the question in my notes about what $\delta$ means as $\delta \to -m$.
- [ ] Two-page write-up (PDF).

## Running it

```bash
pip install -e ".[dev]"
pytest
python scripts/plot_gap.py
python scripts/plot_gap_vs_N.py   # about 15 seconds
```

## References

[1] H. Crane. *Probabilistic Foundations of Statistical Network Analysis*. Monographs on Statistics and Applied Probability 157. Chapman & Hall/CRC, Boca Raton, FL, 2018. ISBN 978-1-138-63015-4. Chapters 1–4.

[2] C. R. Shalizi and A. Rinaldo. Consistency under sampling of exponential random graph models. *Annals of Statistics*, 41(2):508–535, 2013. [doi:10.1214/12-AOS1044](https://doi.org/10.1214/12-AOS1044)

[3] P. W. Holland and S. Leinhardt. An exponential family of probability distributions for directed graphs. *Journal of the American Statistical Association*, 76(373):33–50, 1981.
