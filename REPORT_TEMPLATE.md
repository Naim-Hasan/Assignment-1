# Assignment 2 Report

## 1. Introduction
This project investigates privacy-preserving federated learning for ECG arrhythmia/heartbeat classification. Rather than training a single model directly on pooled ECG examples, simulated clients perform local training and a server aggregates model parameters.

## 2. Dataset
- Dataset: ECG5000 (UCR Time Series Classification Archive)
- Task: five-class heartbeat classification
- Input: fixed-length ECG time-series beat
- Preprocessing: remove non-finite samples and normalize each beat using its mean and standard deviation
- Split: stratified 80% training and 20% held-out test set

## 3. Federated setup
Five clients are simulated. IID clients receive approximately balanced class proportions. Non-IID clients are generated using a Dirichlet distribution with alpha 0.3, creating label-distribution skew. Each client reserves 15% of its local shard for validation. The held-out global test set is never used for local updates.

## 4. Model and algorithm
A lightweight 1D-CNN with convolution, batch normalization, ReLU, pooling, and a dense output layer is used. FedAvg aggregates client parameters weighted by the number of local training examples. The default experiment uses 20 communication rounds, two local epochs per round, and full client participation.

## 5. Experimental comparisons
1. FedAvg with IID client partitions
2. FedAvg with Non-IID client partitions
3. Centralized 1D-CNN trained on the pooled training partition as a reference

## 6. Evaluation
Report Accuracy, Macro and Weighted Precision, Recall and F1, multiclass ROC-AUC (one-vs-rest), Macro PR-AUC, per-class scores, confusion matrix, and metric trends over communication rounds.

## 7. Results
**Complete this section after running `python main.py`.** Copy the real values from `results/comparison.csv`. Do not invent results.

| Model | Accuracy | Macro Precision | Weighted Precision | Macro Recall | Weighted Recall | Macro F1 | Weighted F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FedAvg IID | | | | | | | | | |
| FedAvg Non-IID | | | | | | | | | |
| Centralized | | | | | | | | | |

Discuss:
- Which approach achieved the highest test Accuracy and Macro F1?
- What difference did Non-IID client skew make?
- Which classes had the lowest recall/F1, and why might class imbalance matter?
- Did performance stabilize over communication rounds? Refer to `learning_curves.png`.
- What does the confusion matrix reveal about errors between classes?

## 8. Privacy and limitations
Raw samples are not passed to the aggregator during federated rounds; client updates are represented by model weights. However, this is a simulation with public data loaded in one process, not a real multi-hospital deployment. Model updates may themselves leak information. The project does not implement secure aggregation, differential privacy, encrypted communication, or patient-level partitioning. ECG5000 is a benchmark and may not represent the full diversity of clinical ECG recordings.

## 9. Conclusion
Summarize the measured results and whether federated training offers a practical trade-off between classification quality and decentralized data handling. Base the conclusion on actual experiment outputs.
