# Benchmark

[`examples/benchmark_mrmpy.py`](../examples/benchmark_mrmpy.py) times the
stages of a fit for one case, and compares optimizers and the sampler on the
same likelihood.

Timed on one core:

- building the Coulomb tables (first run only);
- model construction from the cache;
- the cross section on the grid;
- one likelihood evaluation.

Then, from the same starting point, it runs a least-squares fit (TRF), the
same fit from a displaced start, Nelder-Mead, differential evolution and
`emcee`, and reports the best χ², the number of likelihood calls and the time
of each.

Least squares is fast but depends on the starting point. Its covariance matrix
is nearly singular for strongly correlated parameters such as the reduced
widths and the normalization, so use the posterior for their errors. `emcee`
runs in parallel over the walkers.

To run it for your case:

```bash
python examples/build_cache.py --case my_reaction
python examples/benchmark_mrmpy.py --case my_reaction
```

The benchmark writes its results to JSON; `--out` sets the file name.
