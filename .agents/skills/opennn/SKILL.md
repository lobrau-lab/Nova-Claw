---
name: opennn
description: Use the local OpenNN C++ neural network library (/Users/tk/projects/opennn) and evr-universe bridge for neural network experiments, training, and benchmarks.
---

# OpenNN Local Library (`/Users/tk/projects/opennn`)

**Source:** `https://github.com/lobrau-lab/opennn.git` (OpenNN 26.0.3, C++ / CMake)  
**License:** `AGPL-3.0-only` (keep separate from Apache-2.0 first-party EVR binaries; invoke as an external tool/process or separate research build).

## Key Paths
- Checkout: `/Users/tk/projects/opennn`
- Upstream agent guide: `/Users/tk/projects/opennn/AGENTS.md`
- Library headers/sources: `/Users/tk/projects/opennn/opennn/`
- Examples & benchmarks: `/Users/tk/projects/opennn/examples/`, `/Users/tk/projects/opennn/benchmarks/`
- EVR-Universe Python bridge: `/Users/tk/projects/evr-universe/evr/opennn_bridge.py`

## Build & Inspect
```bash
# Inspect checkout status from evr-universe
PYTHONPATH=/Users/tk/projects/evr-universe python3 -c "from evr.opennn_bridge import inspect_opennn; print(inspect_opennn())"

# Build with CMake (requires: brew install cmake)
cmake -S /Users/tk/projects/opennn -B /Users/tk/projects/opennn/build -DOpenNN_BUILD_TESTS=ON
cmake --build /Users/tk/projects/opennn/build --parallel
```
