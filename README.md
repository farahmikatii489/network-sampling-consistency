# When does a network model survive sampling?

This project grew out of my 2025 reading course (MAT495, University of Toronto), where I worked through chapters 1–4 of Harry Crane's *Probabilistic Foundations of Statistical Network Analysis* [1]. My notes from the course are in [`docs/reading-course-2025/`](docs/reading-course-2025/). The project picks up an example I left unfinished on page 4 of those notes.

## The question

We usually observe a network on $n$ nodes that is part of a larger population network on $N$ nodes. Suppose a model is fitted to the observed part. Does it describe the same thing it would describe on the full network?

Following Crane [1, Ch. 3], a family of distributions ($Y_n$) is **consistent under selection** if the induced subgraph on the first $n$ vertices of $Y_N$ has the same distribution as $Y_n$:

$$S_{n,N}\,Y_N \overset{d}{=} Y_n \quad \text{for all } n \le N.$$

If this fails, a parameter fitted to a sample means something different from the same parameter on the population.

## What's here so far

For small $N$, I compute both sides **exactly**. I list every graph on $N$ vertices (so far up to $N = 6$ for undirected models, $2^{15}$ graphs, and $N = 5$ for directed ones, $2^{20}$ graphs), get the distribution of the induced subgraph, and measure the total variation distance from the $n$-vertex model.

| Model | Consistent under selection? |
|---|---|
| Erdős–Rényi–Gilbert, $P(\text{edge}) = p$ | Yes (tested exactly, $N = 5 \to n = 3$) |
| ERGM with edge term only | Yes (same model as above) |
| $p_1$ model (directed; reciprocity $\rho$, sender $\alpha_i$, receiver $\beta_j$) [3] | Yes (tested exactly, $N = 5 \to n = 2, 3, 4$; gap $< 10^{-14}$) |
| $p_1$ plus $\tau \cdot$ (number of transitive triads $i \to j \to k,\ i \to k$) | **No** (gap $\approx 0.30$ at $\tau = 0.5$, $N = 4 \to n = 3$) |
| ERGM with triangle term, $P(y) \propto \exp(\theta \, T(y))$, $T(y)$ = number of triangles | **No** for every $\theta \neq 0$ |

![Consistency gap of the triangle ERGM](figures/triangle_ergm_gap.png)

**Figure 1.** Total variation distance between $S_{3,N}Y_N$ and $Y_3$ for the triangle ERGM, $P(y) \propto \exp(\theta \, T(y))$ with $T(y)$ the number of triangles in $y$, for $N = 4, 5, 6$ and $\theta \in [0, 3]$. Both distributions are computed exactly by enumerating all graphs on $N$ vertices; see [`scripts/plot_gap.py`](scripts/plot_gap.py). The selection map and the definition of consistency follow Crane [1, Ch. 3]. That this model is not consistent under sampling is a special case of Shalizi and Rinaldo [2]; the figure shows the size of the gap for small $N$.

The gap is zero at $\theta = 0$, grows with $N$, and peaks at a moderate $\theta$. At large $\theta$, both distributions pile up on the complete graph, so the gap shrinks again. Explaining why it peaks where it does is one of the next steps.

For example, with $\theta = 1$, the 3-node model gives the triangle probability $e/(7 + e) \approx 0.280$. That matches the hand calculation in my notes. But if you take 3 nodes from the 4-node model with the same $\theta$, the probability is $\approx 0.478$.

## Roadmap

- [x] $p_1$ model (directed, with reciprocity $\rho$ and attractiveness $\alpha_i, \beta_j$). Check numerically the consistency I proved in Exercise 3.1. Derivation: [`docs/project-notes/2026-12-18_p1_consistency.pdf`](docs/project-notes/2026-12-18_p1_consistency.pdf).
- [ ] Extend the exact computation to $N = 7$. Then use MCMC for larger $N$ and track how the gap grows.
- [ ] Explain the shape of the gap curve (where it peaks, and how that depends on $N$).
- [ ] Other sampling schemes from Ch. 3: edge and snowball sampling instead of vertex selection.
- [ ] Ch. 4 extension: simulate preferential attachment and check that the degree exponent is $3 + \delta/m$. Answer the question in my notes about what $\delta$ means as $\delta \to -m$.
- [ ] Two-page write-up (PDF).

## Running it

```bash
pip install -e ".[dev]"
pytest
python scripts/plot_gap.py
```

## References

[1] H. Crane. *Probabilistic Foundations of Statistical Network Analysis*. Monographs on Statistics and Applied Probability 157. Chapman & Hall/CRC, Boca Raton, FL, 2018. ISBN 978-1-138-63015-4. Chapters 1–4.

[2] C. R. Shalizi and A. Rinaldo. Consistency under sampling of exponential random graph models. *Annals of Statistics*, 41(2):508–535, 2013. [doi:10.1214/12-AOS1044](https://doi.org/10.1214/12-AOS1044)

[3] P. W. Holland and S. Leinhardt. An exponential family of probability distributions for directed graphs. *Journal of the American Statistical Association*, 76(373):33–50, 1981.
