# Video-Based Barbell Squat Form Assessment Using Deep Learning and Human Pose Estimation
**CSC173 Intelligent Systems Final Project**  
*Mindanao State University – Iligan Institute of Technology*  
**Student:** Marcus Miguel L. Cuaton, 2023-1035  
**Semester:** [Pending confirmation of academic year and semester]  
[![Python](https://img.shields.io/badge/Python-3-blue)](https://python.org) [![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)](https://tensorflow.org) [![Keras](https://img.shields.io/badge/Keras-LSTM-red)](https://keras.io) [![MediaPipe](https://img.shields.io/badge/MediaPipe-Pose-green)](https://ai.google.dev/edge/mediapipe/solutions/guide) [![OpenCV](https://img.shields.io/badge/OpenCV-Video-blue)](https://opencv.org)

## Abstract

Manual assessment of barbell back squat execution requires knowledge of exercise mechanics and competition validity criteria. This project develops a proof-of-concept computer vision system for classifying individual barbell back squat repetitions as valid or invalid using human pose estimation and temporal deep learning. The primary dataset is obtained from the Squat_Evaluation repository, which documents 372 original competitive squat repetitions. Dataset inspection successfully loaded 357 labeled repetitions, of which 356 were retained after quality-based preprocessing. Four of the original 11 movement features were excluded because they were constant or predominantly zero-valued. The remaining seven features were standardized to 64 timesteps through linear interpolation and normalized using parameters fitted exclusively on training data. Separate candidate source groups were reserved for held-out testing, and all 19 preprocessing readiness checks passed. The independently prepared TensorFlow/Keras LSTM architecture contains 20,545 trainable parameters by design and uses dropout regularization and training-derived class weights. The proposed video inference pipeline uses MediaPipe Pose and OpenCV to extract compatible features from prerecorded side-view videos. Model training, held-out classification performance, and independent video inference remain to be verified.

*Interim abstract through Stage 4; final experimental results and findings will be incorporated after evaluation.*

## Table of Contents
- [Introduction](#introduction)
- [Related Work](#related-work)
- [Methodology](#methodology)
- [Experiments & Results](#experiments--results)
- [Discussion](#discussion)
- [Ethical Considerations](#ethical-considerations)
- [Conclusion](#conclusion)
- [Installation](#installation)
- [References](#references)
- [GitHub Pages](#github-pages)

## Introduction
### Problem Statement
Proper barbell back squat execution is important in resistance training and powerlifting. Assessing repetition validity manually requires familiarity with movement mechanics and competition criteria, which may not be readily available to individuals training without supervision. This project proposes a computer vision system that classifies individual barbell back squat repetitions using observable movement characteristics, including squat depth and repetition completion. The intended system is a proof of concept for automated visual feedback, not a substitute for professional coaching or official judging.

### Objectives
- Develop an independently trained deep learning model for binary barbell back squat validity classification.
- Utilize existing labeled temporal movement sequences for model training, for non-commercial academic research within the source license’s permitted scope.
- Implement human pose estimation to extract relevant movement features from prerecorded videos.
- Develop a lightweight LSTM network for temporal movement classification.
- Implement a reproducible preprocessing, training, validation, and testing pipeline.
- Evaluate performance using accuracy, precision, recall, F1-score, and a confusion matrix.
- Develop single-repetition video inference with annotated pose visualization and a prediction score.

*Problem demonstration pending authorized video capture.*

## Related Work
- The Squat_Evaluation project [1] applies temporal pose-derived features and LSTM classification to powerlifting squat validity. It provides the primary data source and informs feature compatibility requirements. This study develops its own training and evaluation pipeline rather than claim the source project's results as its own.
- BlazePose [2] demonstrates a body pose tracking approach for estimating human landmarks. MediaPipe Pose provides a practical pretrained component for extracting pose information from video [3]. Pose estimates are not direct measurements of physical joint mechanics, and their reliability depends on visibility and camera conditions.
- Hochreiter and Schmidhuber [4] introduced LSTM to address difficulties in learning long-term dependencies in recurrent networks. An LSTM is appropriate for this project because squat validity can depend on movement across a sequence rather than a single frame.
- The supplementary squat motion capture repository [5] provides an alternative representation of barbell movement for depth analysis. It has not been combined with the primary dataset because feature, annotation, and permission compatibility have not been established.

The contribution is an undergraduate implementation and evaluation of a pose-based squat classification pipeline, rather than a claim of a novel learning architecture or comprehensive biomechanical assessment.

## Methodology
### Dataset

The primary dataset utilized in this study was obtained from the Squat_Evaluation repository [1], which provides pre-extracted temporal movement features and competition-related validity annotations for barbell back squat repetitions. The source documentation reports 372 original repetitions, consisting of 247 valid and 125 invalid attempts. The dataset was inspected at source commit `6c2b80f3399be01ca53ba7e2a9b28a9c580fa13e`.

**Dataset Acquisition and Inspection**

JSON temporal sequences and CSV annotations were matched using their shared filename bases and repetition identifiers (`rep_id`). The original validity labels were converted into the project's internal representation: valid = 0 and invalid = 1. No existing augmented file pairs were identified or used.

| Dataset measure | Result |
|---|---:|
| Original matched file pairs | 372 |
| Source-documented original repetitions | 372 |
| Successfully loaded repetitions | 357 |
| Initially loaded valid repetitions | 247 |
| Initially loaded invalid repetitions | 110 |
| Documented repetitions not loaded | 15 |
| Loading issue entries | 30 |
| Additional exclusions during preprocessing | 1 |
| **Final usable repetitions** | **356** |
| Retention relative to documented dataset | 95.70% |
| Temporal frames before preprocessing | 163,286 |
| Explicit missing feature values before preprocessing | 0 |
| Exact duplicate sequences identified before preprocessing | 0 |

Fifteen documented invalid repetitions were not successfully loaded because sequence and annotation alignment could not be established. Loading issue entries are diagnostic events, not a count of unique excluded repetitions. One additional repetition was excluded during preprocessing. The final valid/invalid counts must be transcribed from the saved Stage 3 summary; the initial 247/110 counts should not be interpreted as the final class distribution.

**Temporal Movement Features**

The source dataset contains 11 MediaPipe-derived features. Feature inspection showed that both shoulder displacement features contained 99.73% zero values, while both ankle displacement features were entirely zero. These four features were removed because of their limited variation and the source's documented standing-reference limitations. Seven features were retained in the following order:

| Index | Retained feature | Representation |
|---:|---|---|
| 0 | `left_knee_angle` | Left knee angle (degrees) |
| 1 | `right_knee_angle` | Right knee angle (degrees) |
| 2 | `left_hip_angle` | Left hip angle (degrees) |
| 3 | `right_hip_angle` | Right hip angle (degrees) |
| 4 | `lr_knee_diff` | Absolute bilateral knee-angle difference (degrees) |
| 5 | `left_visibility` | Left-side landmark visibility score |
| 6 | `right_visibility` | Right-side landmark visibility score |

The exact landmark-to-feature calculations must be reproduced and verified during video inference. Removing displacement features limits direct assessment of bar descent and foot movement.

**Data Preprocessing**

The original loaded sequences ranged from 90 to 1,260 frames, with a median length of 420 frames. Zero-valued or otherwise invalid joint-angle observations were treated as unreliable and interpolated using neighboring reliable observations. Invalid visibility values were replaced with zero. A minimum sequence length of five frames and a minimum reliable observation fraction of 80% per body side were used as engineering quality criteria. The bilateral knee-angle difference was recalculated after cleaning.

Each usable sequence was resampled to 64 timesteps through linear interpolation. This standardizes relative movement progress but does not preserve absolute repetition duration. The resulting input shape for each repetition is `(64, 7)`.

**Dataset Splitting and Leakage Prevention**

An approximately 70/15/15 training, validation, and testing split was established using original repetitions only. Candidate Sources 1 and 2 were used for development, while Sources 3 and 5 were reserved exclusively for held-out testing. Available recording metadata (`video_id`) and filename-derived source groups were used as grouping proxies. Training and validation may share broader source groups; individual athlete identities are unavailable.

| Dataset subset | Candidate source groups | Valid | Invalid | Total |
|---|---|---:|---:|---:|
| Training | 1 and 2 | Pending | Pending | Pending |
| Validation | 1 and 2 | Pending | Pending | Pending |
| Testing | 3 and 5 | Pending | Pending | Pending |
| **Total** | | Pending | Pending | **356** |

*Exact subset counts and percentages are pending transcription from the saved Stage 3 summary.*

The available sample-overlap, recording-group, held-out source-group, and cross-split exact-duplicate checks passed. These checks mitigate leakage under the available identifiers but do not establish participant independence or exclude all near-duplicate sequences. The held-out test set remains reserved for final evaluation.

**Feature Normalization and Class Imbalance**

Z-score standardization was performed using `StandardScaler`, fitted exclusively on the training subset. The same fitted parameters were applied to the validation and testing subsets and will be reused during independent video inference. Balanced class weights were calculated from training labels only to address class imbalance. No data augmentation was applied.

The preprocessing pipeline passed all 19 final readiness checks, including input dimensions, binary labels, finite values, dataset separation, and saved artifact integrity. The preprocessing configuration, fitted scaler, processed tensors, and split manifest were saved locally for reproducibility.

The notebook includes aggregate class-distribution, sequence-length, feature-quality, and dataset-split visualizations. Their intended paths are `images/class_distribution.png`, `images/sequence_length_distribution.png`, `images/feature_quality.png`, and `images/dataset_split_distribution.png`. Embed the figures after confirming they exist in the repository. Individual third-party sequence previews remain private.

<!-- Enable after verifying the image files are present in the repository:
![Class Distribution](images/class_distribution.png)
![Sequence Length Distribution](images/sequence_length_distribution.png)
![Feature Quality](images/feature_quality.png)
![Dataset Split Distribution](images/dataset_split_distribution.png)
-->

**Independent Testing and Dataset Reuse**

Authorized side-view barbell back squat videos containing one complete repetition will be used for independent testing. These videos are separate from the pre-extracted training data. The supplementary dataset [5] has not been incorporated.

The dataset is used for non-commercial academic research within the local personal learning and research provision of its proprietary license [6]. The original dataset, source code, documentation, and pretrained checkpoints will not be redistributed. The temporal classifier is independently implemented in TensorFlow/Keras. Cloud execution and distribution of derived model artifacts are not expressly authorized by the license; restricted materials and trained artifacts will remain local.

### Architecture

The system separates pretrained human pose estimation from an independently developed temporal classifier. Only the LSTM classifier will be trained for this project.

**Model Training Pipeline:** Pre-extracted movement sequences → integrity checks and feature selection → temporal cleaning and resampling → leakage-aware dataset splitting → training-only normalization → LSTM training → validation-based model selection → held-out evaluation.

**Video Inference Pipeline:** Prerecorded side-view video → OpenCV frame extraction → MediaPipe Pose → compatible movement feature extraction → saved preprocessing and normalization → trained LSTM → classification score and annotated pose visualization.

![Proposed system architecture](images/architecture.png)

*Figure: Proposed training and video inference pipelines. The preprocessing stage is complete; model training and video inference are pending verification.*

**LSTM Classification Model**

The Stage 4 notebook prepares an independent TensorFlow/Keras Sequential model with an input shape of 64 timesteps and seven movement features. An LSTM layer with 64 units learns temporal movement patterns. A dropout layer with a rate of 0.3 provides regularization, followed by a fully connected layer of 32 units with ReLU activation. The output layer consists of one sigmoid neuron producing a score associated with the invalid class. The provisional threshold is 0.5; the score is not assumed to be a calibrated probability.

| Layer | Output shape | Expected trainable parameters |
|---|---|---:|
| Input | `(None, 64, 7)` | 0 |
| LSTM | `(None, 64)` | 18,432 |
| Dropout | `(None, 64)` | 0 |
| Dense (ReLU) | `(None, 32)` | 2,080 |
| Dense (Sigmoid) | `(None, 1)` | 33 |
| **Total** | | **20,545** |

The parameter count follows from the configured architecture and is subject to confirmation by the actual Stage 4 model summary and forward-pass output (Cell 44). The Stage 4 implementation is prepared; numerical execution results have not yet been supplied.

| Parameter | Value |
|-----------|-------|
| Sequence Length | 64 timesteps (verified in Stage 3) |
| Number of Input Features | 7 (verified in Stage 3) |
| LSTM Units | 64 |
| Dropout Rate | 0.3 |
| Dense Units | 32 (ReLU) |
| Output Units | 1 (Sigmoid) |
| Batch Size | 16 |
| Learning Rate | 0.001 |
| Epochs | Maximum 50; actual completed epochs pending |
| Optimizer | Adam |
| Loss Function | Binary cross-entropy |
| Early Stopping Patience | 5 epochs |
| Checkpoint Monitor | Validation loss |
| Random Seed | 42 |
| Classification Threshold | 0.5 (provisional) |
| Class Imbalance Treatment | Balanced training class weights |

Training callbacks are configured for validation-loss checkpointing (`ModelCheckpoint`), early stopping with restoration of best weights (`EarlyStopping`), epoch-level logging (`CSVLogger`), and termination on NaN loss (`TerminateOnNaN`). Class weights will be supplied during `model.fit()` rather than evaluation. Model selection will use validation data only.

### Training Code Snippet

The following excerpt is from the Stage 4 notebook (Cells 40–41). It constructs and compiles the independent LSTM model using the verified input dimensions and configured hyperparameters. The constants are defined in the preceding notebook cells.

```python
model = keras.Sequential([
    keras.Input(shape=(SEQUENCE_LENGTH, NUM_FEATURES), name='movement_sequence'),
    layers.LSTM(LSTM_UNITS, name='temporal_lstm'),
    layers.Dropout(DROPOUT_RATE, name='regularization'),
    layers.Dense(DENSE_UNITS, activation='relu', name='movement_dense'),
    layers.Dense(1, activation='sigmoid', name='invalid_score')
], name='barbell_squat_lstm')

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss=keras.losses.BinaryCrossentropy(),
    metrics=[
        keras.metrics.BinaryAccuracy(name='accuracy', threshold=THRESHOLD),
        keras.metrics.Precision(name='precision_invalid', thresholds=THRESHOLD),
        keras.metrics.Recall(name='recall_invalid', thresholds=THRESHOLD),
        keras.metrics.AUC(name='roc_auc'),
        keras.metrics.AUC(name='pr_auc', curve='PR')
    ]
)
```

The actual training call, completed epoch count, and selected checkpoint will be documented after Stage 5. Model construction and a forward-pass check do not establish classification performance.

## Experiments & Results
### Metrics

**Majority-Class Baseline**

The Stage 4 notebook determines the majority class using the training labels only and applies that fixed prediction to the validation subset. The validation baseline's numerical results are pending transcription from Cell 44. The same training-derived baseline will be compared with the LSTM on the held-out test set in Stage 5.

**Held-Out Test Evaluation**

| Model | Accuracy | Precision | Recall | F1-Score | Inference Time |
|-------|----------|-----------|--------|----------|----------------|
| Majority-Class Baseline | Pending | Pending | Pending | Pending | N/A |
| **Proposed LSTM** | Pending | Pending | Pending | Pending | Pending |

Precision, recall, and F1-score in the table refer to the invalid class (positive label 1). Per-class performance, macro-averaged F1-score, balanced accuracy, and the confusion matrix will also be reported. The held-out test set will not be used for hyperparameter selection. Inference timing, if measured, will distinguish model-only prediction from end-to-end video processing.

Actual model training has not been confirmed. No completed epochs, training curves, final test metrics, or independent video prediction results are available for this report. The following evaluation figures will be included only when generated and verified: `images/loss_accuracy.png` and `images/confusion_matrix.png`.

**Implementation Status**

| Stage | Status |
|---|---|
| Project and Environment Setup | Completed |
| Dataset Acquisition and Inspection | Completed |
| Data Preprocessing | Completed — 19/19 readiness checks passed |
| LSTM Model Development | Implementation prepared; Cell 44 output pending documentation |
| Model Training and Evaluation | Pending |
| Human Pose Estimation and Video Inference | Pending |
| Final Documentation and Submission | In progress |

### Demo
*Pending successful inference on authorized independent videos using compatible features. Prediction scores will be described as model outputs, not calibrated probabilities unless calibration is performed. A five-minute demonstration and links to existing authorized files will be added after recording.*

## Discussion
- **Strengths:** The preprocessing pipeline establishes a reproducible seven-feature, 64-timestep representation and retains 356 usable repetitions. All 19 readiness checks passed. Training-only normalization, balanced class weights, and held-out source-group separation provide a structured foundation for evaluation. The lightweight LSTM separates temporal classification from pose estimation, although empirical predictive strengths remain pending.
- **Limitations:** The dataset is small and imbalanced. Fifteen documented invalid repetitions were not loaded, and one additional repetition was excluded during quality filtering. These exclusions may introduce selection bias. Athlete identities and participant diversity are not established, and training and validation share candidate source groups. Available leakage checks do not exclude all participant overlap or near-duplicate movements. The held-out sources may differ in class composition from development data. Removing the four displacement features reduces direct information about bar descent and foot movement, while fixed-length resampling does not preserve absolute repetition duration. Camera angle, occlusion, missing landmarks, differences between competition and gym recordings, and two-dimensional pose estimation may limit video inference. Feature compatibility remains unverified.
- **Insights:** Feature inspection demonstrated that the bilateral shoulder displacement measurements were predominantly zero-valued and the bilateral ankle displacement measurements were entirely zero-valued. This supports the reduction from 11 to seven input features. The quality and artifact checks demonstrate preprocessing readiness, not predictive performance. The effectiveness of class weighting, dropout, early stopping, and the LSTM architecture will be assessed through training and held-out testing.

## Ethical Considerations
- **Bias:** The training data may not represent all body proportions, lifting styles, camera conditions, or participant groups. Performance beyond the evaluated population cannot be assumed.
- **Privacy:** Independent videos will be collected with participant consent, stored privately, and published only with authorization. The original dataset and restricted source materials will not be redistributed. Model artifacts and any figures containing restricted sample-level data will remain private. Only independently produced and publishable aggregate findings and authorized demonstrations will be included.
- **Misuse:** The system is a research proof of concept. Its output is not medical advice, injury prediction, professional coaching, or an official powerlifting ruling.

## Conclusion
*Interim conclusion through Stage 4.* This project has established a reproducible preprocessing pipeline for temporal barbell back squat validity classification. Of 372 source-documented repetitions, 356 were retained after dataset loading and quality filtering. Seven movement features were selected and standardized to 64 timesteps, with training-only normalization and balanced class weights. All 19 preprocessing readiness checks passed. An independent lightweight TensorFlow/Keras LSTM architecture and majority-class baseline procedure have been prepared for training and evaluation.

The remaining objectives are to verify model development output, train and evaluate the classifier on the reserved test data, reproduce compatible MediaPipe features from independent videos, and generate annotated predictions. No claims regarding classification accuracy or successful video inference can yet be made. Future improvements include larger participant-separated datasets, stronger robustness to camera and landmark variation, and more reliable depth assessment using additional views or three-dimensional measurements.

## Installation

1. Clone the project repository:
   ```bash
   git clone https://github.com/LearningwithMakikoy/CSC173_FINALPROJECT.git
   cd CSC173_FINALPROJECT
   ```
   On Windows, if the original proposal filename still contains a colon, rename it through the GitHub web interface before cloning.
2. Create and activate a local Python virtual environment and install the project dependencies. For Windows Git Bash, using Python 3.11 if installed:
   ```bash
   py -3.11 -m venv .venv
   source .venv/Scripts/activate
   python -m pip install -r requirements.txt
   python -m pip install ipykernel
   python -m pip check
   ```
3. Review the source license [6] and obtain the data separately for permitted local research. To reproduce the inspected source revision:
   ```bash
   mkdir -p data
   git clone https://github.com/Kosuke-0305/Squat_Evaluation.git data/Squat_Evaluation
   git -C data/Squat_Evaluation checkout 6c2b80f3399be01ca53ba7e2a9b28a9c580fa13e
   ```
   Do not commit the third-party dataset, source code, or checkpoints.
4. Open `notebooks/squat_assessment.ipynb` in VS Code or Jupyter and select the local virtual environment kernel. Execute the environment, dataset inspection, and preprocessing sections in order. Google Colab may be used for dependency or synthetic-data checks; actual restricted data processing is intended to remain local.
5. Run Stage 3 through Cell 36. The preprocessing configuration (`models/preprocessing_config.json`), fitted scaler (`models/scaler.joblib`), processed dataset (`local_outputs/processed_dataset.npz`), and summary (`local_outputs/stage3_summary.json`) are local artifacts. Stage 4 Cells 37–44 reload these files, configure the validation baseline and LSTM, and perform readiness checks without fitting the model.
6. Stage 5 training and held-out evaluation and Stage 6 video inference instructions will be completed once those notebook sections are executed and verified. Aggregate evaluation figures will be stored in `images/` and authorized demonstrations in `demo/`. Restricted artifacts are not distributed; no trained model download is currently provided.

**requirements.txt (provisional dependencies; exact tested versions pending):**
```text
tensorflow
keras
mediapipe
opencv-contrib-python
numpy
pandas
scikit-learn
matplotlib
joblib
```

`joblib` is used for the saved normalization scaler. The dependency list reflects the prepared notebook requirements; exact installed versions and the selected execution device will be recorded from the actual environment output.

## References
[1] K. Katsunuma, “Squat_Evaluation,” GitHub repository. [Online]. Available: https://github.com/Kosuke-0305/Squat_Evaluation

[2] V. Bazarevsky et al., “BlazePose: On-device real-time body pose tracking,” arXiv:2006.10204, 2020. [Online]. Available: https://arxiv.org/abs/2006.10204

[3] Google AI Edge, “Pose Landmarker.” [Online]. Available: https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker

[4] S. Hochreiter and J. Schmidhuber, “Long short-term memory,” *Neural Computation*, vol. 9, no. 8, pp. 1735–1780, 1997, doi: 10.1162/neco.1997.9.8.1735.

[5] jucamohedano, “squats_project_v2,” GitHub repository. [Online]. Available: https://github.com/jucamohedano/squats_project_v2

[6] K. Katsunuma, “Squat Validity Judgment using LSTM — Proprietary License,” 2026. [Online]. Available: https://github.com/Kosuke-0305/Squat_Evaluation/blob/main/LICENSE

## GitHub Pages
Pending configuration. After permitted content is ready, open repository Settings → Pages → Deploy from a branch, select `main` and `/ (root)`, and save. Verify the deployed URL before adding it here.
