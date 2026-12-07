# Part B Stage 3: Neural Challenger

Architecture: input -> Linear(64) -> BatchNorm -> ReLU -> Linear(32) -> BatchNorm -> ReLU -> Linear(1). He initialization is applied to linear layers. Parameter count formula/library: **4737/4737** (assertion passed). BCEWithLogitsLoss uses positive-class weight 14.2774; Adam optimizer; batch size 256.

## Epoch history
|   epoch |   train_loss |   val_pr_auc |   learning_rate |
|--------:|-------------:|-------------:|----------------:|
|       1 |     1.37315  |     0.203548 |          0.001  |
|       2 |     1.16671  |     0.260005 |          0.001  |
|       3 |     1.09818  |     0.277199 |          0.001  |
|       4 |     1.06055  |     0.296703 |          0.001  |
|       5 |     1.02725  |     0.306552 |          0.001  |
|       6 |     1.00615  |     0.313847 |          0.001  |
|       7 |     0.98265  |     0.311993 |          0.001  |
|       8 |     0.958589 |     0.308609 |          0.001  |
|       9 |     0.945683 |     0.314008 |          0.001  |
|      10 |     0.9243   |     0.310837 |          0.001  |
|      11 |     0.921785 |     0.298198 |          0.001  |
|      12 |     0.9024   |     0.301604 |          0.001  |
|      13 |     0.885158 |     0.298802 |          0.001  |
|      14 |     0.870654 |     0.304431 |          0.0005 |
|      15 |     0.859462 |     0.298855 |          0.0005 |
|      16 |     0.856134 |     0.294663 |          0.0005 |
|      17 |     0.848254 |     0.292032 |          0.0005 |

Early stopping triggered at epoch **17** with patience 8 and cap 60. Scheduler changes are shown in the learning-rate column. Checkpoint reload logits agree within 1e-6.

## Same-test comparison at Stage 2 threshold 0.56
| model            |   pr_auc |   recall |   precision |   cost_inr_per_1000 |
|:-----------------|---------:|---------:|------------:|--------------------:|
| Stage 2 pipeline | 0.338491 | 0.605096 |    0.204301 |             5430.6  |
| PyTorch MLP      | 0.261409 | 0.611465 |    0.178108 |             5838.21 |

## Recommendation (<=150 words)
Serve **Stage 2 pipeline** because it gives the better operating-cost-first result on the untouched test set, with PR-AUC used as the imbalance-aware accuracy check. The Stage 2 tree pipeline offers stronger feature-level interpretability through SHAP and simpler operational debugging; the MLP can capture nonlinear interactions but is harder to explain and depends on a fixed preprocessing artifact. Retain the challenger only if its cost improvement is material and stable under monitoring; otherwise prefer the Stage 2 pipeline for transparency, lower deployment complexity and easier incident diagnosis.
