---
name: neuraldesigner-models
description: Discover and use the 60+ Neural Designer example datasets and .nd models in /Users/tk/projects/neuraldesigner-models via evr-universe.
---

# Neural Designer Example Models (`/Users/tk/projects/neuraldesigner-models`)

**Source:** `https://github.com/lobrau-lab/neuraldesigner-models.git`  
**Bridge:** `/Users/tk/projects/evr-universe/evr/neuraldesigner_bridge.py`

## Usage
```bash
PYTHONPATH=/Users/tk/projects/evr-universe python3 -c "from evr.neuraldesigner_bridge import list_examples, search_examples; print('total:', len(list_examples())); print(search_examples('ecg'))"
```
Each folder contains `<id>.nd` plus its companion dataset and third-party license notices under `licenses/`.
