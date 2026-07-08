"""Brune (alternative) parametrization of R-matrix theory.

Implements the parameter transformations of C. R. Brune,
Phys. Rev. C 66 (2002) 044611 (arXiv:nucl-th/0207048):

* ``formal_to_physical``: solves the nonlinear eigenvalue problem
  E(Ẽ_i) a_i = Ẽ_i a_i  with  E(x) = e - sum_c (S_c(x) - B_c) g_c g_c^T
  (Brune Eq. 13), eigenvectors normalised a_i^T a_i = 1; the physical
  reduced widths are γ̃_ic = a_i^T γ_c (Eq. 14).
* ``physical_to_formal``: builds the real symmetric matrices M (Eq. 20)
  and N (Eq. 21) and solves the generalized eigenvalue problem
  N b = E M b (Eq. 24) with b^T M b = 1; the formal reduced widths are
  γ_c = b^T γ̃_c (Eq. 27).

Channels are represented by callables ``S_c(E)`` returning the shift
function as a function of the *entrance-frame* energy (any constant
offset such as the Q-value must be absorbed in the callable).
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh


def physical_to_formal(ers, gammas, shifts, b_c):
    """Convert physical (Brune) parameters to formal R-matrix parameters.

    Parameters
    ----------
    ers : (n,) array
        Physical level energies Ẽ_i.
    gammas : (n, nc) array
        Physical reduced width amplitudes γ̃_ic.
    shifts : sequence of nc callables
        Shift functions S_c(E).
    b_c : (nc,) array
        Boundary constants B_c of the target formal parametrization.

    Returns
    -------
    ers_formal : (n,) array
    gammas_formal : (n, nc) array
    """
    ers = np.asarray(ers, dtype=float)
    g = np.atleast_2d(np.asarray(gammas, dtype=float))
    n, nc = g.shape
    b_c = np.asarray(b_c, dtype=float)

    s = np.array([[shifts[c](e) for c in range(nc)] for e in ers])  # S_ic

    m = np.eye(n)
    nmat = np.zeros((n, n))
    for i in range(n):
        nmat[i, i] = ers[i] + np.sum(g[i] ** 2 * (s[i] - b_c))
        for j in range(n):
            if i == j:
                continue
            de = ers[i] - ers[j]
            # unlike model._stilde (same pairwise algebra), this one-off
            # conversion refuses degenerate energies instead of taking the
            # smooth S'(E) limit -- the transform is ill-conditioned there
            if abs(de) < 1e-9:
                raise ValueError(
                    "degenerate physical energies; merge the levels")
            m[i, j] = -np.sum(g[i] * g[j] * (s[i] - s[j])) / de
            nmat[i, j] = np.sum(
                g[i] * g[j] * ((ers[i] * s[j] - ers[j] * s[i]) / de - b_c))

    # symmetric-definite generalized eigenproblem (Brune Eq. 24);
    # scipy normalises the eigenvectors to b^T M b = 1 (Eq. 25)
    e_formal, b = eigh(nmat, m)
    g_formal = b.T @ g

    # eigh sorts eigenvalues in ascending order; restore the energy
    # ordering of the input levels and fix the eigenvector signs so each
    # formal level resembles its physical counterpart
    rank = np.argsort(np.argsort(ers))
    e_formal = e_formal[rank]
    g_formal = g_formal[rank]
    for i in range(n):
        jmax = np.argmax(np.abs(g[i]))
        if g_formal[i, jmax] * g[i, jmax] < 0:
            g_formal[i] = -g_formal[i]
    return e_formal, g_formal


def formal_to_physical(ers, gammas, shifts, b_c, tol=1e-13, maxiter=200):
    """Convert formal R-matrix parameters to physical (Brune) parameters.

    Solves Brune's nonlinear eigenvalue problem (Eq. 13) by fixed-point
    iteration, tracking for each level the eigenvalue closest to the
    previous iterate.  Arguments mirror :func:`physical_to_formal`.
    """
    ers = np.asarray(ers, dtype=float)
    g = np.atleast_2d(np.asarray(gammas, dtype=float))
    n, nc = g.shape
    b_c = np.asarray(b_c, dtype=float)

    def ematrix(x):
        em = np.diag(ers).astype(float)
        for c in range(nc):
            em -= (shifts[c](x) - b_c[c]) * np.outer(g[:, c], g[:, c])
        return em

    e_phys = np.empty(n)
    g_phys = np.empty((n, nc))
    for i in range(n):
        x = ers[i]
        for _ in range(maxiter):
            vals, vecs = np.linalg.eigh(ematrix(x))
            k = np.argmin(np.abs(vals - x))
            x_new = vals[k]
            if abs(x_new - x) < tol * max(1.0, abs(x)):
                x = x_new
                break
            x = x_new
        else:
            raise RuntimeError(
                f"Brune eigenvalue iteration did not converge for level {i}")
        a = vecs[:, k]  # normalised to a^T a = 1 by eigh
        e_phys[i] = x
        g_phys[i] = a @ g

    # fix the (arbitrary) eigenvector signs so that the dominant
    # component is positive, keeping continuity with the formal widths
    for i in range(n):
        if g_phys[i, np.argmax(np.abs(g[i]))] * g[i, np.argmax(np.abs(g[i]))] < 0:
            g_phys[i] = -g_phys[i]
    return e_phys, g_phys
