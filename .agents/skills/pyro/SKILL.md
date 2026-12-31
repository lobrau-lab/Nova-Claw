---
name: pyro
description: Use the local Pyro probabilistic programming library (/Users/tk/projects/pyro) and evr-universe bridge for Bayesian inference, SVI, MCMC/NUTS, and confidence calibration.
---

# Pyro Probabilistic Programming (`/Users/tk/projects/pyro`)

**Source:** `https://github.com/lobrau-lab/pyro.git` (Apache-2.0)  
**EVR-Universe Bridge:** `/Users/tk/projects/evr-universe/evr/pyro_bridge.py`

## Usage
```bash
PYTHONPATH=/Users/tk/projects/evr-universe python3 -c "from evr.pyro_bridge import inspect_pyro; print(inspect_pyro())"
# Install editable into a PyTorch-enabled venv when running SVI/MCMC models:
# pip install -e /Users/tk/projects/pyro
```
Key subpackages: `pyro.distributions`, `pyro.infer` (SVI, MCMC, NUTS), `pyro.poutine`, `pyro.nn`, `pyro.contrib`.
