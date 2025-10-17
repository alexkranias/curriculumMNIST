# Curriculum MNIST Pipeline

This repository provides a self-contained experiment demonstrating curriculum learning on MNIST. The main script `curriculum_mnist.py` performs the following:

1. Downloads and normalizes MNIST.
2. Trains a reference model (default MLP; `--model cnn` for the CNN) on the standard shuffled training set.
3. Scores every training example by entropy of its predictive distribution.
4. Sorts the dataset from easiest (low-entropy) to hardest (high-entropy).
5. Optionally exports exemplar images from each difficulty bucket (`--export-bucket-samples`).
6. Trains a second model with a curriculum that begins with easy samples and gradually introduces harder ones.
7. Exports comparison plots and metrics.

## Environment

- Python 3.9+
- Recommended: create a virtual environment.
- Install dependencies:

```bash
pip install torch torchvision matplotlib numpy
```

## Running the pipeline

```bash
python curriculum_mnist.py \
  --model mlp \
  --baseline-epochs 5 \
  --curriculum-stages 100 \
  --epochs-per-stage 1 \
  --batch-size 128
```

Key flags:

- `--data-dir`: download/cache location (default `./data`).
- `--results-dir`: where plots/metrics are written (default `./results`).
- `--baseline-epochs`: epochs for the initial model.
- `--model`: choose between `mlp` (default) and `cnn`.
- `--curriculum-stages`: number of difficulty buckets between easy and hard.
- `--epochs-per-stage`: epochs to train on each bucket consecutively.
- `--device`: optionally force `cuda:0`, `mps`, etc.
- `--export-bucket-samples`: save sample images from each bucket into `results/bucket_samples/`.
- `--samples-per-bucket`: how many images per bucket to export (default 8).
- `--samples-only`: skip curriculum training after exporting bucket samples.

Artifacts produced in `results_dir` include:

- `entropy_distribution.png`: entropy histogram with curriculum trend.
- `accuracy_comparison.png` and `loss_comparison.png`: training vs curriculum curves.
- `curriculum_entropy_schedule.png`: mean entropy per stage.
- `bucket_samples/`: optional exemplar images per difficulty bucket.
- `metrics.json`: raw metrics for both runs.

## Validation

1. Run the script with the default configuration to download MNIST and produce baseline results.
2. Inspect console logs to confirm baseline and curriculum models improve accuracy over time.
3. Open the generated figures to verify that curriculum metrics are plotted and that entropy ordering spans easy→hard.
4. Re-run with `--save-metrics` (default) and inspect `metrics.json` for numerical summaries.
5. Optional: adjust `--curriculum-stages` or `--epochs-per-stage` to explore alternative schedules.

## Notes

- Training on CPU is slower; for faster runs use a CUDA-capable GPU (`--device cuda`).
- Set `--seed` to enforce reproducibility across runs.

