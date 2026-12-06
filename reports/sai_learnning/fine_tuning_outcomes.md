Neural Uplift Model Tuning Summary
Objective
The neural multi-treatment uplift model was tuned using the validation set. The test set was not used during tuning.

Primary tuning metrics:
1. Mean validation AUUC
2. Mean validation Qini
3. Validation ROC-AUC
4. Validation log loss
AUUC and Qini were prioritized because this is an uplift-modeling project.
Initial Neural Model
Initial configuration:
- Input features: 28 customer/history features
- Treatments: 4
- Shared hidden features: 64
- Representation features: 32
- Treatment towers: single linear layers
- Treatment embeddings: disabled
- Learning rate: 0.001
- Epochs: 10
- Batch size: 256
- Optimizer: Adam
Initial results:
Metric	Result
Mean AUUC	305.62
Mean Qini	75.23


Experiment 1: Treatment Embeddings
Treatment embeddings of sizes 0, 4, 8, and 16 were tested.
Embedding size	Mean AUUC	Mean Qini
0	305.62	75.23
4	303.59	73.19
8	303.18	72.78
16	305.37	74.97


Conclusion
Treatment embeddings did not improve the model. The selected value remained:
treatment_embedding_features = 0


Experiment 2: Dropout, Weight Decay, and Network Size
Different dropout rates, weight-decay values, shared-network sizes, and training durations were tested.

The original configuration remained the strongest during this experiment.
Conclusion
Increasing the shared-network complexity did not provide a consistent uplift improvement.
Experiment 3: Treatment-Specific Tower Size
The original single linear treatment towers were replaced with small neural networks.

Tower hidden sizes tested:
- 0: original linear tower
- 16
- 32
- 64
Tower hidden size	Mean AUUC	Mean Qini
0	305.62	75.23
16	302.25	71.85
32	310.96	80.56
64	305.83	75.43


Conclusion
A 32-unit treatment-specific hidden layer produced the best result.
tower_hidden_features = 32


Experiment 4: Batch Size
Batch sizes 128, 256, and 512 were tested.
Batch size	Mean AUUC	Mean Qini
128	309.14	78.75
256	310.96	80.56
512	307.15	76.75


Conclusion
Batch size 256 remained the best choice.
batch_size = 256


Experiment 5: Optimizer
Adam and AdamW were compared.
Optimizer	Weight decay	Mean AUUC	Mean Qini
Adam	0.0	310.96	80.56
AdamW	0.00001	310.96	80.56
AdamW	0.0001	311.31	80.91


Conclusion
AdamW with a small amount of weight decay produced a slight improvement.
optimizer = AdamWweight_decay = 0.0001


Experiment 6: Weight-Decay Sweep
AdamW was tested with weight-decay values of 0.00005, 0.0001, 0.0002, and 0.0005.
Weight decay	Mean AUUC	Mean Qini
0.00005	311.12	80.72
0.0001	311.31	80.91
0.0002	311.89	81.49
0.0005	312.96	82.56


Conclusion
The best single validation run used:
weight_decay = 0.0005


Experiment 7: Random-Seed Stability
The best configuration was repeated with seeds 42, 123, and 2024.
Seed	Mean AUUC	Mean Qini
42	312.96	82.56
123	306.08	75.68
2024	311.99	81.59


Average results:
Average AUUC: 310.34
Average Qini: 79.94

Conclusion
The model was sensitive to random initialization. The best individual seed was not treated as guaranteed performance.
Experiment 8: Learning Rate
Learning rates 0.0005, 0.001, and 0.002 were tested across multiple seeds.
Learning rate	Average AUUC	Average Qini
0.0005	307.08	76.68
0.001	310.34	79.94
0.002	309.93	79.53


Conclusion
The learning rate of 0.001 remained the strongest overall.
learning_rate = 0.001


Experiment 9: Learning-Rate Scheduler
The following scheduler settings were compared:
- No scheduler
- ReduceLROnPlateau
The scheduler used:
factor = 0.5
patience = 2
minimum learning rate = 0.00001

The scheduler did not provide a meaningful improvement.
Conclusion
The final model uses:
scheduler = None


Experiment 10: Raw Category-Level Offer Features
The following offer features were added:
- reward
- difficulty
- duration
- channel count
The model received one feature vector for each treatment category.

The raw category-level offer features reduced performance compared with the original model.
Conclusion
Raw category-level offer features did not improve the model.
Experiment 11: Normalized Category-Level Offer Features
The same offer features were normalized before being passed to the model.

The best individual run was:
Seed: 123
AUUC: 316.48
Qini: 86.08

However, performance varied across six seeds:
Seed	Mean AUUC	Mean Qini
7	292.31	61.91
21	303.92	73.52
42	306.78	76.38
99	312.51	82.11
123	316.48	86.08
2024	305.02	74.62


Six-seed average:
Average AUUC: 306.17
Average Qini: 75.77

Conclusion
The normalized offer-feature model produced the best individual validation result, but its average performance was lower and less stable than the original model.

The category-level averages likely lose important differences between individual offers.
Final Selected Neural Configuration
The final neural model uses the original 28 customer/history features:
Input features: 28
Treatments: 4
Shared hidden features: 64
Representation features: 32
Treatment tower hidden features: 32
Treatment embeddings: disabled
Offer features: disabled
Optimizer: AdamW
Learning rate: 0.001
Weight decay: 0.0005
Batch size: 256
Epochs: 10
Dropout: 0.0
Scheduler: none

Final Neural Model Results
Neural model
Accuracy: 0.620342
ROC-AUC: 0.672608
Log loss: 0.649333

Propensity-weighted neural model
Accuracy: 0.620846
ROC-AUC: 0.674108
Log loss: 0.649330

Final Uplift Comparison
Model	Average AUUC	Average Qini
T-Learner	204.67	52.75
Weighted Neural	199.79	47.87
Neural	198.74	46.82


Final Interpretation
The T-Learner currently provides the strongest overall uplift performance.

The neural multi-treatment model:
- Performs better than the random baseline.
- Produces treatment-specific predictions.
- Performs competitively for some treatment arms.
- Does not outperform the T-Learner overall.
- Is sensitive to random seed.
- Does not consistently benefit from category-level offer features.
The offer-feature experiment should be reported as an ablation study rather than as the final model.