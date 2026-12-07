# A Learning Framework toward Foundation Models for Road-Link Traffic Dynamics

This repository implements a framework for learning reusable representations of
road-link traffic dynamics through self-supervised pre-training and supervised
fine-tuning. It combines road geometry, traffic measurements, weather, land use
and temporal context in a feature-token Transformer. The available Southern
California data provide a limited-scale proof-of-concept study; the implemented
model is referred to as the **FM prototype**.

The experiments evaluate travel-time estimation, zero-shot spatial transfer,
same-time traffic-state estimation, and short-term forecasting from neighboring
links. LightGBM, Deep MLP and a link-specific Greenshields model provide
benchmarks where applicable.

## Experiments

| Task | Inputs | Target | Methods |
| --- | --- | --- | --- |
| Travel-time estimation | Focal-link road attributes, traffic measurements and context; no current speed | Travel time at the same time | FM prototype, randomly initialized Transformer, LightGBM, Deep MLP, Greenshields |
| Zero-shot spatial transfer | Features from Orange County or San Diego County | Same-time travel time, without target-county fitting | LA-trained FM prototype and benchmarks |
| Same-time state estimation | Focal attributes and other traffic variables; the target and its `Previous_*` value are excluded | Speed, flow or density at time `t`, modeled separately | FM prototype, LightGBM, Deep MLP |
| Neighbor-based forecasting | Retained focal attributes at `t` and upstream/downstream speed, flow and density at `t`; all focal speed/flow/density measurements and their lags are excluded | Focal speed, flow or density at future horizons | FM prototype, LightGBM, Deep MLP |
| Representation and attention analysis | Trained encoders, permitted feature inputs and defined traffic scenarios | Feature sensitivity, latent representations and attention matrices | Numerical analysis of trained models and random-encoder controls |

## Repository structure

| Path | Purpose |
| --- | --- |
| `Training.py` | TrafficMAE architecture, feature definitions and preprocessing |
| `experiments/` | Shared preparation, five-seed training, forecasting, evaluation and representation analysis |
| `experiments/configs/` | Task-specific hyperparameters, feature policies and checkpoint identities |
| `FM_testing.py` | Saved-model travel-time inference |
| `train_linear_benchmark.py` | Link-specific Greenshields calibration |
| `train_nonlinear_benchmarks.py` | LightGBM and Deep MLP hyperparameter selection and training |
| `testing_benchmarks.py` | Numerical evaluation of saved benchmark models |
| `analysis.py` | Numerical feature-sensitivity and representation diagnostics |
| `attention_analysis.py` | Scenario-based attention extraction |

## Data availability

A [sample of the processed dataset](example_testing_data_2025-12-08_2025-12-14_LA_County_10pct.pkl)
is provided in this repository. The full dataset includes commercial data that
cannot be made publicly available. Requests for the full processed dataset may
be directed to the authors. Access is conditional on approval from the commercial
data providers to share processed data rather than raw data.

## License

MIT License. See [LICENSE](LICENSE).
