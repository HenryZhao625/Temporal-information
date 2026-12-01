# Unequal access to time-varying information in learning promotes collective cooperation

Tianxing Zhao, Lei Zhou, Renaud Lambiotte, and Aming Li.

This repository contains the Julia code and network inputs for the simulations on empirical networks (Fig. 2B) and synthetic networks (Fig. 2C).

## Run

Run from the repository root with Julia 1.10.

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. fig2/code/julia/empirical_temporal_information.jl --prepare-only
julia --project=. fig2/code/julia/synthetic_temporal_information.jl --prepare-only
```

`--prepare-only` checks the inputs and writes the parameter grids. Omit it to run the simulations. Results and checkpoints are saved under `fig2/results/`. For an independent repeat, use a new output directory, for example `--output=results/new_run`.

Each `inputparameters.tsv` lists the two-decimal `estimated_bcr` values used to set the simulation grids.

Both scripts default to 100 million trials per $b/c$ value and invasion direction. Progress is reported every 5 million trials.

## Empirical data sources

The empirical networks are derived from contact data from the SocioPatterns collaboration. [SocioPatterns](https://sociopatterns.org/)

- Office contacts, Génois et al. (2015). [Dataset and terms](https://sociopatterns.org/datasets/contacts-in-a-workplace/)
- High-school contacts from 2012, Fournet and Barrat (2014). [Dataset and terms](https://sociopatterns.org/datasets/high-school-dynamic-contact-networks/)
- Village contacts, Ozella et al. (2021). [Dataset and terms](https://sociopatterns.org/datasets/contact-patterns-in-a-village-in-rural-malawi/)
