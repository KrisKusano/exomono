# ExoMono

LLM-assisted discovery, adversarial vetting, and pre-registration of long-period single-transit (*monotransit*) exoplanets combining NASA TESS photometry, ESA Gaia DR4 astrometry/photometry, and multi-survey archival datasets.

## Quickstart

### Prerequisites
- Python 3.12 (`py -3.12 -m venv .venv`)
- Bazel via Bazelisk (`bazelisk`)

### Build & Test
```powershell
# Run fast offline unit tests
bazelisk test //...

# Run live MAST / Gaia DR4 integration benchmarks (Phase 1+)
bazelisk test //... --config=integration
```
