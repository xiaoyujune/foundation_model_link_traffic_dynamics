# Foundation Model for Road Links

This repository contains code for training, evaluating, and analyzing a foundation model for road-link travel-time estimation. The main model is a masked autoencoder-style Transformer that learns representations from heterogeneous road-link features, then fine-tunes those representations for supervised travel-time prediction.

The code also includes benchmark models, transfer-testing utilities, and analysis scripts for model behavior and attention visualization.

## Repository Contents

| File | Purpose |
| --- | --- |
| `Training.py` | Trains the TrafficMAE model with self-supervised masked-feature reconstruction followed by supervised fine-tuning for travel-time prediction. |
| `FM_testing.py` | Runs inference with the fine-tuned foundation model and saves predictions and test metrics. |
| `train_linear_benchmark.py` | Trains link-specific Greenshields baseline models. |
| `train_nonlinear_benchmarks.py` | Trains nonlinear LightGBM and deep MLP benchmark models with Optuna tuning. |
| `testing_benchmarks.py` | Evaluates benchmark models across LA County and zero-shot transfer scenarios. |
| `analysis.py` | Produces model-analysis figures, including feature importance and embedding comparisons. |
| `visualize_attention.py` | Generates contextual attention visualizations for selected scenario examples. |
| `record/` | Stores trained model weights, preprocessors, training logs, benchmark artifacts, predictions, metrics, and generated figures. |

## Model Overview

The TrafficMAE model represents each road-link observation as a sequence of feature tokens:

- Numerical features are projected into dense embeddings.
- Categorical features are embedded with learned lookup tables.
- A Transformer encoder learns interactions among geometric, traffic, temporal, weather, and land-use features.
- During pretraining, random feature tokens are masked and reconstructed.
- During fine-tuning, the model predicts travel time from the learned road-link embedding.

The default target is travel time:

```text
travel_time = link_length / speed
```

## Input Data

The scripts expect pickle files containing pandas DataFrames with columns matching the feature definitions in `Training.py`.

Required training file:

```text
learning_data_2025-11-01_2025-12-07_LA_County.pkl
```

Required LA County test file:

```text
testing_data_2025-12-08_2025-12-14_LA_County.pkl
```

Example LA County test file included in this repository:

```text
example_testing_data_2025-12-08_2025-12-14_LA_County_10pct.pkl
```

This example file is a reproducible random 10% sample of `testing_data_2025-12-08_2025-12-14_LA_County.pkl`, selected with `random_state=42`. It is provided so users can inspect the expected data schema and run small-scale tests without downloading the full dataset.

Optional transfer-test files used by `testing_benchmarks.py`:

```text
testing_data_2025-11-01_2025-11-30_Orange_County.pkl
testing_data_2025-11-01_2025-11-30_SD_County.pkl
```

Expected columns include:

- Identifiers and time: `Link_ID`, `Time`
- Target-related fields: `Speed`
- Static road features: `Length`, `Num_Lanes`, `Free_Flow_Speed`, `Num_In_Links`, `Num_Out_Links`, `Orientation`, `Grade`, `Sinuosity`, `Max_Curvature`, `Mean_Curvature`, `Land_Use`
- Dynamic traffic features: `Previous_Speed`, `Previous_Flow`, `Previous_Density`, `Flow`, `Density`, `Truck_Proportion`
- Context features: `Time_of_Day`, `Day_of_Week`, `Holiday`, `Weather_Type`, `Temperature`, `Visibility`, `Precipitation`

Full set of training data will be available upon request, except private INRIX data.

## Environment Setup

Create and activate a Python environment, then install the main dependencies:

```bash
pip install torch pandas numpy scikit-learn lightgbm optuna matplotlib seaborn geopandas
```

The training scripts are configured for CUDA acceleration and large batch sizes. If you run on CPU, Apple Silicon, or a smaller GPU, reduce `BATCH_SIZE`, `num_workers`, and `pin_memory` settings in the scripts as needed.

## Usage

Run commands from the repository root.

### 1. Train the Foundation Model

Place the training data file in the repository root:

```text
learning_data_2025-11-01_2025-12-07_LA_County.pkl
```

Then run:

```bash
python Training.py
```

This creates or updates:

```text
record/traffic_preprocessor.pkl
record/traffic_mae_pretrained.pth
record/traffic_mae_finetuned.pth
record/log_pretrain.csv
record/log_finetune.csv
record/pretrain_models/
```

### 2. Test the Foundation Model

Place the full LA County testing file in the repository root:

```text
testing_data_2025-12-08_2025-12-14_LA_County.pkl
```

Then run:

```bash
python FM_testing.py
```

Default outputs are saved to:

```text
record/test_LA_county_2ndDec/final_metrics.txt
record/test_LA_county_2ndDec/predictions_results.csv
```

For a smaller demo run, you can edit the `data_path` argument in `FM_testing.py` to use:

```text
example_testing_data_2025-12-08_2025-12-14_LA_County_10pct.pkl
```

### 3. Train Benchmark Models

Train the Greenshields baseline:

```bash
python train_linear_benchmark.py
```

Train the LightGBM and MLP baselines:

```bash
python train_nonlinear_benchmarks.py
```

Benchmark artifacts are saved under `record/`, including preprocessors, model files, and selected hyperparameters.

### 4. Evaluate Benchmarks

After benchmark models are trained and the test files are available, run:

```bash
python testing_benchmarks.py
```

This evaluates Greenshields, LightGBM, and MLP baselines and compares them with precomputed foundation-model MAPE values across the configured scenarios.

### 5. Run Analysis and Visualization

Generate model-analysis figures:

```bash
python analysis.py
```

Generate attention heatmaps for hand-crafted contextual scenarios:

```bash
python visualize_attention.py
```

Check the paths inside these scripts before running them. Some paths may need to be changed from local absolute paths to repository-relative paths for a new environment.

## Outputs

Common outputs include:

- Pre-trained and fine-tuned foundation model weights: `record/`
- Saved preprocessing objects: `record/traffic_preprocessor.pkl`, `record/baseline_preprocessor.pkl`
- Prediction CSVs: `record/test_*/predictions_results.csv`
- Test metrics: `record/test_*/final_metrics.txt`
- Training logs: `record/log_pretrain.csv`, `record/log_finetune.csv`
- Benchmark model files and parameters under `record/`
- Analysis plots and attention visualizations under `record/`

## License

This project is released under the MIT License. See `LICENSE` for details.


