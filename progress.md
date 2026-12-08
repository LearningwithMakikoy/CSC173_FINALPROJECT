# CSC173 Deep Computer Vision Project Progress Report
**Student:** Marcus Miguel L. Cuaton, 2023-1035  
**Date:** December 8, 2026 (working draft)  
**Repository:** [CSC173_FINALPROJECT](https://github.com/LearningwithMakikoy/CSC173_FINALPROJECT)

## 📊 Current Status
| Milestone | Status | Notes |
|-----------|--------|-------|
| Dataset Preparation | ⏳ In Progress | Source documentation and license reviewed; non-commercial local research selected; file-level inspection pending |
| Initial Training | ⏳ Not Started | Environment verification and preprocessing required |
| Baseline Evaluation | ⏳ Not Started | Held-out split pending |
| Model Fine-tuning | ⏳ Not Started | Validation-based adjustments only if needed |

## 1. Dataset Progress
- **Total repetitions:** 372 source-reported original samples (247 valid, 125 invalid); usable count pending verification.
- **Train/Val/Test split:** Proposed 70/15/15; actual split pending.
- **Classes implemented:** Planned valid and invalid barbell back squat classes; label conversion pending.
- **Preprocessing applied:** None yet. Planned integrity checks, resampling, training-only normalization, and class weighting.

**Sample data preview:** Pending permitted aggregate visualization.

## 2. Training Progress

**Training Curves (so far)**

Pending actual training; no curves generated.

**Current Metrics:**
| Metric | Train | Val |
|--------|-------|-----|
| Loss | Pending | Pending |
| Accuracy | Pending | Pending |
| Precision (invalid) | Pending | Pending |
| Recall (invalid) | Pending | Pending |
| F1-score (invalid) | Pending | Pending |

## 3. Challenges Encountered & Solutions
| Issue | Status | Resolution |
|-------|--------|------------|
| Restricted dataset license | Ongoing | Non-commercial local research under the license; acknowledge source and exclude restricted files from publication |
| Feature compatibility | Pending | Inspect exact sequence definitions and verify video-derived features |
| Class imbalance | Planned | Calculate class weights on training data only |
| Potential data leakage | Pending | Separate original samples before preprocessing and exclude augmented examples from evaluation |
| Environment compatibility | Pending | Verify Python, package versions, pose API, and device availability |

## 4. Next Steps (Before Final Submission)
- [ ] Verify environment and inspect original dataset files.
- [ ] Implement leakage-aware preprocessing and baseline.
- [ ] Train and evaluate independent LSTM.
- [ ] Verify compatible features and run independent video inference.
- [ ] Record 5-min demo video.
- [ ] Complete README.md using verified results and publish permitted files only.
