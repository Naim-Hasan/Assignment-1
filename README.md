# Privacy-Preserving Federated Learning for ECG Arrhythmia Classification

**Assignment 2 | Healthcare Time-Series / Federated Learning**

This repository implements a simulation of federated ECG classification using ECG5000, a public five-class time-series benchmark from the UCR archive.

## Research question
Can a federated 1D-CNN classify ECG beats without pooling raw client data centrally, and how does label-distribution heterogeneity (Non-IID clients) affect performance compared with IID federated learning and centralized training?

## Methods mapped to the assignment
- **Preprocessing:** downloads ECG5000, checks finite values, standardizes each beat, and uses fixed-length sequences.
- **Global split:** stratified 80% train / 20% held-out test. Test data is not used for local training.
- **Clients:** five simulated clients by default. IID class-balanced partition and Non-IID Dirichlet label-skew partition (`alpha=0.3`).
- **Local validation:** each participating client's shard is split into local train/validation portions. Validation is held aside from local gradient updates.
- **Model:** compact 1D-CNN.
- **Federated method:** FedAvg, weighted by local training sample counts, 20 communication rounds, two local epochs per round, full client participation by default.
- **Comparisons:** FedAvg-IID, FedAvg-Non-IID, and centralized 1D-CNN reference.
- **Metrics:** Accuracy, Macro/Weighted Precision, Recall and F1, multiclass ROC-AUC (OvR) and Macro PR-AUC when defined; confusion matrices, per-class classification reports and round-wise curves.

## Privacy note
The experiment is a **simulation**. In each local update, the client trains on its assigned shard and sends model weights to the aggregator; the aggregator combines weights, not ECG examples. The script centrally loads the public dataset to create simulated clients, so it does not demonstrate a production deployment with separate hospitals, encrypted transport, secure aggregation, or differential privacy. Those are possible extensions.

## Setup
Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

The first run downloads ECG5000 into `data/`. Results and plots are written to `results/`.

## Reproducible configuration
```bash
python main.py --clients 5 --rounds 20 --local-epochs 2 --fraction 1.0 --alpha 0.3 --seed 42
```
Try stronger/weaker heterogeneity by changing `--alpha` (smaller values generally increase skew). Use `--fraction 0.6` for partial client participation.

## Output files
- `comparison.csv` – final baseline metrics
- `fedavg_iid_round_metrics.csv` / `fedavg_noniid_round_metrics.csv` – test metrics per round
- `learning_curves.png` – test accuracy and Macro-F1 by communication round
- `confusion_iid.npy` / `confusion_noniid.npy` – confusion matrix arrays
- `report_iid.txt` / `report_noniid.txt` – class-wise precision, recall and F1

## Important reporting rule
Do not claim numerical results until you run the code. Add the actual values from `results/comparison.csv` and describe observed patterns in your report. Dataset download or training may take time on CPU.

## GitHub
Create a repository, upload these files (and optionally the generated results), and include the output metrics/plots after execution. Do **not** commit patient-identifiable data; ECG5000 is a public benchmark.
