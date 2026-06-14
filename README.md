# FedTRAC

FedTRAC: Training-Response-Aware Collaboration for Federated EV Charging Demand Forecasting



## Project Structure

```
FedTRAC/
├── data/
│   ├── occupancy.csv              # Charging occupancy ratio per zone (%)
│   ├── duration.csv               # Charging session duration per zone (hours)
│   ├── volume.csv                 # Charging volume derived from pile rated power (kWh)
│   ├── volume-11kw.csv            # Alternative charging volume using vehicle-side 11kW estimate (kWh)
│   ├── e_price.csv                # Electricity price (Yuan/hour, hourly granularity)
│   ├── s_price.csv                # Service fee (Yuan/hour, hourly granularity)
│   ├── weather_central.csv        # Weather data from Shenzhen central station
│   ├── weather_airport.csv        # Weather data from Shenzhen airport station
│   ├── weather_header.txt         # Column descriptions for weather CSVs
│   ├── adj.csv                    # Zone adjacency matrix (1 = adjacent, 0 = not)
│   ├── distance.csv               # Euclidean distance between zone centroids (meters)
│   ├── poi.csv                    # Points of Interest across the city (Dec 2022)
│   ├── inf.csv                    # Zone metadata: pile capacity, lon/lat, area, perimeter
│   └── station_information.csv    # Station metadata (station_id, TAZID, charge_count)
├── src/
│   ├── train.py                   # Main entry point
│   ├── backbones/                 # Model definitions (Fcnn, Lstm)
│   ├── client/                    # Client-side training logic
│   ├── server/                    # Server-side aggregation (FedAvg, FedTRAC)
│   ├── evaluator/                 # Metric computation
│   └──  flutils/                   # Data loading, normalization, logging utilities
├── results/                       # Output CSVs (auto-created)
├── saved_models/                  # Saved model checkpoints (auto-created)
└── requirements.txt
```

## Environment Setup

**Python**: 3.9+

```bash
pip install -r requirements.txt
```




## Running Experiments

All commands must be run from the `src/` directory:

```bash
cd src
```

---

### 1. Quick Start (default settings)

```bash
python train.py
```

Defaults: FedTRAC + fcnn, city-level occupancy, seq_len=12, pred_len=3, 100 rounds.

---

### 2. Reproduce Main Results

#### FedTRAC — city level, occupancy, all prediction horizons

```bash
python train.py \
  --algos fedtrac \
  --models fcnn \
  --target occupancy \
  --data_level city \
  --pred_lens 3 6 12 \
  --rounds 100 \
  --cluster_k 50 \
  --cluster_every 10 \
  --cluster_feature delta_rmse \
  --budget_M 27500 \
  --seed 42
```



### 3. Model Variants

```bash
# LSTM backbone
python train.py --models lstm --pred_lens 3 6 12

# Both backbones
python train.py --models fcnn lstm --pred_lens 3
```




## Output Files

Results are written to `results/<run_id>/` where `<run_id>` is a timestamp (e.g. `20260613-114729`).

| File | Description |
|------|-------------|
| `evaluation_results.csv` | Final test metrics (MSE, RMSE, MAPE, RAE, MAE) per run |
| `round_metrics.csv` | Per-round validation metrics |
| `cluster_results.csv` | Per-cluster test metrics (FedTRAC only) |
| `cluster_progress.csv` | Per-round per-cluster training trace (FedTRAC only) |
| `client_results.csv` | Per-client test metrics (requires `--export_client_metrics`) |
| `train.log` | Full training log |

Model checkpoints are saved to `saved_models/`.

---

