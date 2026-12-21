# Changelog

## 0.8.1 (2026-12)

- Modified R-matrix model of THM half-off-shell cross sections, with any
  number of levels and channels per `J^pi`.
- On-shell observables from the same levels: angle-integrated cross section,
  S-factor, differential cross section and elastic scattering.
- Concurrent fits of several datasets, each with its own normalization,
  energy resolution and energy offset.
- Formal and Brune parametrizations.
- Choice of the boundary value in the THM transfer amplitude (`M_boundary`).
- Interference control: global switch, per-level override and groups.
- Fits with `emcee`, posteriors of partial widths and ANCs, and predictions
  evaluated over the posterior (`mrmpy calculate`).
- Import of AZURE2 projects, parameters and MCMC chains, with AME2020 masses.
