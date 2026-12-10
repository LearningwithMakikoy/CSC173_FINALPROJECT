# CSC173 Deep Computer Vision Project Progress Report
**Student:** Marcus Miguel L. Cuaton, 2023-1035  
**Date:** December 10, 2026 (working draft)  
**Repository:** [CSC173_FINALPROJECT](https://github.com/LearningwithMakikoy/CSC173_FINALPROJECT)

## 📊 Current Status
| Milestone | Status | Notes |
|-----------|--------|-------|
| Environment Setup | ✅ Completed | Python environment, required libraries, and initial execution checks completed |
| Dataset Preparation | ✅ Completed | 357 of 372 documented repetitions initially loaded; 356 retained after preprocessing |
| Data Preprocessing | ✅ Completed | Seven features retained, sequences resampled to 64 timesteps, and all 19 readiness checks passed |
| LSTM Model Development | ✅ Completed (checklist) | Independent LSTM constructed and compiled; forward-pass and readiness checks marked complete; final summary pending documentation |
| Initial Training | ⏳ Not Started | Model and training callbacks prepared for Stage 5 |
| Baseline Evaluation | ⏳ In Progress | Majority-class validation baseline established according to the Stage 4 checklist; numerical results pending documentation and held-out evaluation pending |
| Model Fine-tuning | ⏳ Not Started | Validation-based adjustments only if necessary |
| Video Inference | ⏳ Not Started | Requires trained model and compatible MediaPipe-derived features |

## 1. Dataset Progress
- **Total repetitions:** 372 source-reported original samples (247 valid and 125 invalid). Initial inspection successfully loaded 357 repetitions (247 valid and 110 invalid), with 15 documented invalid repetitions not successfully loaded. One further repetition was excluded during preprocessing, leaving 356 usable repetitions (95.70% of the documented dataset).
- **Final class distribution:** Pending transcription of the post-preprocessing counts from the saved Stage 3 or Stage 4 summary. The initial counts above do not represent the final class distribution.
- **Train/Val/Test split:** Approximately 70/15/15, using candidate Sources 1 and 2 for development and Sources 3 and 5 for held-out testing. Exact subset counts and percentages are pending transcription from the saved summary. The available leakage checks passed, but participant-independent separation could not be verified.
- **Classes implemented:** Valid Barbell Squat (0) and Invalid Barbell Squat (1).
- **Original input features:** 11 MediaPipe-derived temporal movement features.
- **Selected input features:** Seven — bilateral knee and hip angles, bilateral knee-angle difference, and bilateral landmark visibility scores.
- **Preprocessing applied:** Exclusion of four uninformative displacement features, interpolation of unreliable joint-angle observations, quality filtering, linear temporal resampling to 64 timesteps, recalculation of knee-angle differences, and Z-score standardization using training-only statistics.
- **Class imbalance treatment:** Balanced class weights calculated exclusively from training labels. No data augmentation applied.
- **Final model input:** `(64, 7)` per repetition.
- **Verification:** All 19 Stage 3 readiness checks passed, including input dimensions, finite values, binary labels, leakage checks, and saved artifact integrity.

**Sample data preview:** Aggregate class distribution, sequence-length distribution, feature quality, and dataset split visualizations were prepared in the preprocessing pipeline. Individual third-party sequence previews remain private.

![Dataset Split Distribution](images/dataset_split_distribution.png)

## 2. Training Progress

**Model Development**

An independent TensorFlow/Keras Long Short-Term Memory (LSTM) classifier has been prepared for binary barbell back squat validity classification. The Stage 4 checklist indicates that the model construction, compilation, callback configuration, forward-pass verification, and final summary generation have been completed. The exact Cell 44 output has not yet been incorporated into this report.

| Parameter | Configuration |
|-----------|---------------|
| Input Shape | 64 timesteps × 7 features |
| LSTM Units | 64 |
| Dropout Rate | 0.3 |
| Dense Units | 32 (ReLU) |
| Output Layer | 1 unit (sigmoid) |
| Trainable Parameters | 20,545 (architecture configuration) |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | Binary Cross-Entropy |
| Batch Size | 16 |
| Maximum Epochs | 50 |
| Early Stopping Patience | 5 epochs |
| Checkpoint Monitor | Validation loss |
| Classification Threshold | 0.5 |
| Random Seed | 42 |

Model checkpointing, early stopping with best-weight restoration, CSV logging, and termination on NaN loss have been configured. Balanced class weights will be supplied during training. The forward-pass test is a technical readiness check and does not establish predictive performance.

**Baseline Evaluation**

The majority-class baseline selects the most frequent class in the training subset and applies this prediction to the validation subset. Validation baseline results are pending transcription from the Stage 4 summary. The held-out test set remains reserved for the final baseline and LSTM comparison in Stage 5.

**Training Curves (so far)**

Actual model training has not commenced. No training or validation curves have been generated, and no epochs have been completed.

**Current Metrics:**
| Metric | Train | Val |
|--------|-------|-----|
| Loss | Pending | Pending |
| Accuracy | Pending | Pending |
| Precision (invalid) | Pending | Pending |
| Recall (invalid) | Pending | Pending |
| F1-score (invalid) | Pending | Pending |

The table above is reserved for actual LSTM training and validation results. Baseline metrics will be reported separately once the numerical output is available. No held-out test metrics are reported at this stage.

## 3. Challenges Encountered & Solutions
| Issue | Status | Resolution |
|-------|--------|------------|
| Restricted dataset license | Ongoing | Limit use to non-commercial local research under the applicable terms; acknowledge the source and exclude restricted or unapproved derived artifacts from publication |
| Annotation and sequence alignment discrepancies | Addressed | Retained only successfully matched repetitions; 15 documented invalid repetitions were not loaded rather than assigning uncertain labels |
| Constant and predominantly zero-valued features | Addressed | Removed bilateral shoulder and ankle displacement features; retained seven movement features |
| Variable sequence lengths | Resolved | Standardized each usable repetition to 64 timesteps through linear interpolation |
| Unreliable joint-angle observations | Addressed | Applied interpolation and minimum reliability checks; one additional repetition was excluded during preprocessing |
| Class imbalance | Addressed | Calculated balanced class weights using training labels only; no augmentation applied |
| Potential data leakage | Mitigated | Held out separate candidate source groups for testing; available sample, recording-group and cross-split duplicate checks passed; normalization fitted only on training data |
| Participant identification | Limitation | Participant-independent evaluation could not be verified using the available metadata |
| Environment compatibility | Addressed | Environment setup and initial execution checks completed |
| Potential model overfitting | Mitigation configured | Lightweight LSTM, dropout, early stopping and validation-loss checkpointing; effectiveness remains to be evaluated |
| Feature compatibility | Pending | Reproduce the retained MediaPipe feature definitions and apply the saved preprocessing configuration to independent video recordings |

## 4. Next Steps (Before Final Submission)
- [x] Verify environment and inspect original dataset files.
- [x] Implement feature selection, leakage-aware splitting, temporal resampling, and training-only normalization.
- [x] Save and verify preprocessing artifacts and class weights.
- [x] Implement and compile the independent LSTM model (Stage 4 checklist).
- [x] Establish the majority-class validation baseline (Stage 4 checklist).
- [x] Configure training callbacks and complete the forward-pass verification (Stage 4 checklist).
- [ ] Incorporate the exact Stage 4 summary, final split counts, class weights, and validation baseline metrics into the documentation.
- [ ] Train the LSTM using the configured training and validation datasets.
- [ ] Evaluate the best model and majority-class baseline on the held-out test dataset; generate training curves, classification report, and confusion matrix.
- [ ] Verify compatible features and run independent video inference with annotated pose visualization.
- [ ] Record the five-minute project demonstration video.
- [ ] Complete README.md using verified experimental results and publish permitted files only.
