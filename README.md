# Return probabilities on a comb with finitely many weighted backbones

Zenodo: [doi:10.5281/zenodo.24728547](https://doi.org/10.5281/zenodo.24728547) (all versions).

**Author:** Yitzchak Shmalo (Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem)

## Overview

For a nearest-neighbor random walk on $\mathbb{Z}^2$ with horizontal moves allowed only on a fixed finite nonempty set of levels $B \subset \mathbb{Z}$ (vertical step probability $p_j \in (0, 1/2)$ and horizontal step probability $1/2 - p_j$ on $B$, and $p_j = 1/2$ off $B$), write $a_j = (2p_j)^{-1} - 1$, $m_j = 1 + a_j = (2p_j)^{-1}$, and $A = \sum_{j \in B} a_j > 0$. We prove the exact even-time return probability asymptotic
$$\mathbb{P}_o(C_{2n} = o) \sim \frac{m_0}{\sqrt{2 A}\,\Gamma(1/4)} n^{-3/4}$$
via an explicit uniform additive resolvent comparison, two-sided generating-function bounds, and a monotone Tauberian passage justified by reversibility.

## Contents

- `main.tex` / [`main.pdf`](main.pdf): Full paper in `amsart` format.
- `figures/`: Vector PDF figures (`fig1_multibackbone_comb_geometry.pdf`, `fig2_exact_return_convergence.pdf`, `fig3_resolvent_singular_scaling.pdf`).
- `explore.py` and `audit.py`: Independent exact-rational, symbolic, 70-digit arbitrary-precision, and direct 2D propagation verification scripts.

## Reproducing checks

```bash
python explore.py --all
python audit.py
pdflatex main.tex && pdflatex main.tex
```
