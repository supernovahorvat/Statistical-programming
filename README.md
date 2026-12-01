# EVA-02 vs. Human Behavior: I2n Analysis

Scores the EVA-02-Base vision model's object-discrimination behavior against human
behavioral data, using the I2n metric from Brain-Score (Schrimpf et al.,
2018), applied to the DiCarlo lab's public objectome dataset (Rajalingham et al., 2018).

## Notebooks (run in this order)

1. **`02_data_inspection.ipynb`** - fetches and SHA1-verifies the public
   `dicarlo.Rajalingham2018.public` behavioral dataset directly from S3, and explores
   its structure (trial data, stimulus set, image format).
2. **`03_export_pipeline.ipynb`** - extracts EVA-02's 768-d features for all 2,160
   images, selects the 240-image held-out test set, and writes out four files to `data/`:
   `features.parquet`, `images.parquet`, `human_trials.parquet`, `export_info.json`.
3. **`04_i2n_analysis.ipynb`** - the actual analysis: fits a probe classifier, builds
   the model's and humans' d' matrices, and computes the final noise-ceiling-corrected
   I2n score.

**Not part of this pipeline:** `01_model_reference.ipynb` - including the activation-export
exploration it contains (extracting per-token/patch-level activations, not just the single
pooled feature vector used here) - belongs to a separate project, *Principles of Deep
Learning*, and isn't required to reproduce anything in this repo.

## Setup

```
pip install -r requirements.txt
```

The first run of `02_data_inspection.ipynb` downloads and hash-verifies the dataset
from the DiCarlo lab's public S3 bucket into `~/.brainio_manual` (cached locally after
that - later runs and later notebooks reuse the cache).

## Outputs (`data/`)

- `features.parquet` - one 768-d EVA-02 feature vector per image (2,160 images)
- `images.parquet` - per-image category, split (`scored`/`probe_train`), trial count
- `human_trials.parquet` - every individual human 2AFC trial
- `export_info.json` - model/preprocessing versions, the 240-image selection criterion
  and its bias check, and export-time diagnostics - the full data provenance record

## References

- Rajalingham, R., Issa, E. B., Bashivan, P., Kar, K., Schmidt, K., & DiCarlo, J. J. (2018).
  Large-scale, high-resolution comparison of the core visual object recognition behavior
  of humans, monkeys, and state-of-the-art deep artificial neural networks. *Journal of
  Neuroscience*, 38(33), 7255-7269. https://doi.org/10.1523/jneurosci.0388-18.2018
- Schrimpf, M., Kubilius, J., Hong, H., et al. (2018). Brain-Score: Which artificial
  neural network for object recognition is most brain-like? *bioRxiv*. https://doi.org/10.1101/407007
- Fang, Y., Sun, Q., Wang, X., Huang, T., Wang, X., & Cao, Y. (2023). EVA-02: A visual
  representation for Neon Genesis. *arXiv*. https://doi.org/10.48550/arXiv.2303.11331

The code in this repository was co-authored with Claude (Anthropic).
