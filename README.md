# The Singlet Universe

Carlos Stein Brito, NightCity Labs

The Universe is described by a single quantum state, a singlet of pairs of spins ½. Quantum mechanics follows from the relations between its parts, and Einstein's equation from the balance of heat at their horizons. From the Planck mass the theory calculates the scales of physics, the gauge couplings, the masses and mixing of the particles, inflation, dark matter and dark energy. The results are compared with 26 measured quantities.

**[Manuscript (PDF)](manuscript.pdf)** · **DOI: [10.5281/zenodo.25859615](https://doi.org/10.5281/zenodo.25859615)**

This repository has the manuscript, its source, and the programs that calculate its numbers and figures.

| | |
|---|---|
| [manuscript.pdf](manuscript.pdf) | the whole text |
| [results.csv](results.csv) | the calculated values beside the measured ones, with their errors and the chapter of each |
| [chapters/](chapters) | each chapter with its PDF, LaTeX source, figures and programs |
| [rules/](rules) | the calculation that solves the chapters on masses and couplings together, and its [results](rules/COMPARISON.md) |
| [shared/](shared) | programs and data used by several chapters |

## Running the calculations

Python 3.12 or later:

    pip install -r requirements.txt
    python3 run_checks.py

Each check recalculates the numbers and identities of a chapter and compares them with its text. `python3 run_checks.py 13 14` runs those of some chapters.

    python3 publication/reproduce.py

solves the chapters together in an empty folder and compares the result with the [table](rules/COMPARISON.md).

The figures of a chapter are made by `figures.py` in its folder. `python3 chapters/build_manuscript.py` builds the manuscript and needs LaTeX.

## Citation

C. Stein Brito, *The Singlet Universe* (2027), [doi:10.5281/zenodo.25859615](https://doi.org/10.5281/zenodo.25859615). The same in [CITATION.cff](CITATION.cff).

## License

Copyright 2027 Carlos Stein Brito. Everything in this repository is under the [Creative Commons Attribution 4.0 International license](LICENSE) (CC BY 4.0). You may share and adapt it, also commercially, if you give credit and say what you changed.
