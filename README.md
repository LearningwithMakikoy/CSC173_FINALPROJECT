# Video-Based Barbell Squat Form Assessment Using Deep Learning and Human Pose Estimation
**CSC173 Intelligent Systems Final Project**  
*Mindanao State University – Iligan Institute of Technology*  
**Student:** Marcus Miguel L. Cuaton, 2023-1035  
**Semester:** [Pending confirmation of academic year and semester]  
[![Python](https://img.shields.io/badge/Python-planned-blue)](https://python.org) [![TensorFlow](https://img.shields.io/badge/TensorFlow-planned-orange)](https://tensorflow.org) [![Keras](https://img.shields.io/badge/Keras-planned-red)](https://keras.io) [![MediaPipe](https://img.shields.io/badge/MediaPipe-planned-green)](https://ai.google.dev/edge/mediapipe/solutions/guide) [![OpenCV](https://img.shields.io/badge/OpenCV-planned-blue)](https://opencv.org)

## Abstract

*Pending completion of experiments.* This project proposes a video-based computer vision system for classifying barbell back squat repetitions as valid or invalid using human pose estimation and temporal deep learning. The planned approach uses pre-extracted movement sequences from the Squat_Evaluation repository and an independently implemented Long Short-Term Memory (LSTM) classifier. MediaPipe Pose and OpenCV will be used to process independent side-view videos and produce movement features compatible with the training data. The study will evaluate classification performance on held-out repetitions and assess the feasibility of video-based inference. The final abstract (150–250 words) will include verified dataset statistics, experimental results, and findings after implementation.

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
- The Squat_Evaluation project [1] applies temporal pose-derived features and LSTM classification to powerlifting squat validity. It provides the proposed primary data source and informs feature compatibility requirements. This study will implement its own training and evaluation pipeline rather than claim the source project's results as its own.
- BlazePose [2] demonstrates a body pose tracking approach for estimating human landmarks. MediaPipe Pose provides a practical pretrained component for extracting pose information from video [3]. Pose estimates are not direct measurements of physical joint mechanics, and their reliability depends on visibility and camera conditions.
- Hochreiter and Schmidhuber [4] introduced LSTM to address difficulties in learning long-term dependencies in recurrent networks. An LSTM is appropriate for this project because squat validity can depend on movement across a sequence rather than a single frame.
- The supplementary squat motion capture repository [5] provides an alternative representation of barbell movement for depth analysis. It will not be combined with the primary dataset unless annotation, feature, and permission compatibility are established.

The contribution is an undergraduate implementation and evaluation of a pose-based squat classification pipeline, rather than a claim of a novel learning architecture or comprehensive biomechanical assessment.

## Methodology
### Dataset
- **Primary source:** Squat_Evaluation [1]. The source/proposal reports 372 original competitive barbell squat repetitions (247 valid, 125 invalid) and 11 temporal movement features. Actual file-level counts, sequence shapes, feature order, missing values, and augmentation status remain pending verification.
- **Classes:** Valid Barbell Squat and Invalid Barbell Squat. Proposed internal mapping: valid = 0, invalid = 1; source label conversion must be verified.
- **Annotations:** Source competition-related validity labels, including depth and repetition completion deviations. Exact annotation mapping remains pending.
- **Split:** Target 70/15/15 train/validation/test on original repetitions only. Participant or recording grouping will be used where identifiers exist. If grouping is unavailable, the resulting leakage risk will be reported.
- **Preprocessing:** Inspect sequence integrity, handle missing values using a documented rule, resample to a common length, and fit normalization exclusively on training data. Apply the same transformations to validation, test, and inference data.
- **Class imbalance:** Initially use training-derived class weights instead of source-provided augmented samples. No augmented samples will enter validation or test sets.
- **Independent testing:** Authorized side-view barbell back squat videos, each containing one complete repetition, will be processed separately from the training dataset.
- **Reuse terms:** This study uses the publicly accessible Squat_Evaluation dataset [1] for non-commercial academic research. The proprietary license [6] permits personal learning and research in a local environment. The original dataset, source code, documentation, and checkpoints will not be redistributed. The classifier will be implemented independently in TensorFlow/Keras. Cloud execution and publication of independently trained weights are not expressly authorized by the license; restricted materials and trained artifacts will remain local.

The primary dataset utilized in this study is obtained from the Squat_Evaluation repository, which provides pre-extracted temporal movement features and validity annotations derived from competitive powerlifting squat recordings. The source documentation reports 372 original barbell squat repetitions, consisting of 247 valid and 125 invalid attempts.

The dataset provides 11 temporal movement features extracted using MediaPipe pose estimation, including bilateral knee and hip angles, shoulder and ankle displacements, knee-angle differences, and landmark visibility scores.

The dataset inspection procedure matches JSON movement sequences with their corresponding CSV annotations using repetition identifiers. Existing augmented samples are excluded from the initial dataset to minimize potential data leakage. The original classification labels are converted into a consistent binary representation, where 0 represents a valid squat and 1 represents an invalid squat.

The dataset inspection also examines class distribution, sequence lengths, missing values, constant features, duplicate sequences, and available recording identifiers. These findings will establish the preprocessing configuration for the proposed LSTM classifier.

The dataset is intended exclusively for non-commercial academic research within the applicable licensing terms. The original dataset, source code, and pretrained checkpoints will not be redistributed through the project repository.

Following initial dataset inspection, 357 of the 372 source-documented barbell squat repetitions were successfully loaded. Of these, 247 were classified as valid and 110 as invalid. Fifteen invalid repetitions were excluded during the initial loading procedure due to unresolved annotation and sequence alignment discrepancies.

The preprocessing procedure subsequently excluded one additional repetition, resulting in a final usable dataset of 356 repetitions. This represents approximately 95.70% of the original source-documented dataset.

Four of the original 11 temporal movement features were excluded due to constant or predominantly zero-valued observations. The remaining seven features were standardized to 64 timesteps through linear temporal interpolation.

The preprocessing pipeline passed all 19 verification checks, covering input dimensions, binary classification labels, finite numerical values, dataset separation, normalization parameters, and saved artifact integrity. These checks establish the technical readiness of the dataset for subsequent LSTM model training, although participant-independent evaluation remains unverified.

*Dataset audit and aggregate class distribution figure pending.*

### Architecture
**Model Training Pipeline:** Pre-extracted sequences → integrity checks → split originals → sequence preparation and training-only normalization → LSTM training → validation-based model selection → held-out evaluation.

**Video Inference Pipeline:** Prerecorded side-view video → OpenCV frame extraction → MediaPipe Pose → dataset-compatible feature extraction → saved preprocessing → trained LSTM → classification and annotated pose visualization.

The LSTM will accept fixed-length sequences of verified movement features. Its proposed architecture contains an LSTM layer with 64 units, dropout regularization, a 32-unit ReLU dense layer, and a sigmoid output for binary classification. MediaPipe is pretrained; only the temporal classifier will be independently trained. Feature compatibility must be demonstrated before reporting video inference success.

![Proposed system architecture](images/architecture.png)

*Figure: Proposed training and video inference pipelines; implementation and evaluation are pending.*

| Parameter | Value |
|-----------|-------|
| Sequence Length | Pending dataset audit |
| Number of Input Features | 11 proposed; pending verification |
| LSTM Units | 64 (proposed) |
| Dropout Rate | 0.3 (proposed) |
| Dense Units | 32 (proposed) |
| Batch Size | 16 (proposed) |
| Learning Rate | 0.001 (proposed) |
| Epochs | Maximum 50 proposed; completed epochs pending |
| Optimizer | Adam (proposed) |
| Loss Function | Binary cross-entropy (proposed) |
| Early Stopping Patience | 5 (proposed) |
| Random Seed | 42 (proposed) |

### Training Code Snippet
*Pending independently implemented training code and verification. A representative excerpt from the final notebook will be inserted here.*

## Experiments & Results
### Metrics
| Model | Accuracy | Precision | Recall | F1-Score | Inference Time |
|-------|----------|-----------|--------|----------|----------------|
| Majority-Class Baseline | Pending | Pending | Pending | Pending | N/A |
| **Proposed LSTM** | Pending | Pending | Pending | Pending | Pending |

The primary precision, recall, and F1-score columns are planned to represent the invalid class (positive label). A per-class report and macro-averaged F1-score will also be provided. The held-out test set will not be used for hyperparameter selection. Inference timing, if measured, will distinguish model-only prediction from end-to-end video processing.

*Training curves, confusion matrix, class-specific metrics, and baseline comparison pending actual execution.*

### Demo
*Pending successful inference on authorized independent videos using compatible features. Prediction scores will be described as model outputs, not calibrated probabilities unless calibration is performed. A five-minute demonstration and links to existing authorized files will be added after recording.*

## Discussion
- **Strengths:** The proposed design separates pose estimation from temporal classification and prioritizes a lightweight model suitable for an individual project. Empirical strengths remain pending evaluation.
- **Limitations:** Anticipated limitations include a small imbalanced dataset, unknown participant diversity, potential recording-level leakage, camera perspective, missing landmarks, differences between competition and gym recordings, and difficulty reproducing source feature definitions. The source repository also reports that missing standing-position baselines frequently cause shoulder and ankle displacement features to default to zero [1]; the prevalence and impact must be audited before selecting the final features. Two-dimensional pose estimates cannot establish full three-dimensional biomechanics or all judging criteria.
- **Insights:** Pending dataset inspection, training, held-out testing, and independent video experiments. Any failed inference or deviations from the proposal will be reported explicitly.

## Ethical Considerations
- **Bias:** The training data may not represent all body proportions, lifting styles, camera conditions, or participant groups. Performance beyond the evaluated population cannot be assumed.
- **Privacy:** Independent videos will be collected with participant consent, stored privately, and published only with authorization. The original dataset and restricted source materials will not be redistributed. Model artifacts and any figures containing restricted sample-level data will remain private. Only independently produced and publishable aggregate findings and authorized demonstrations will be included.
- **Misuse:** The system is a research proof of concept. Its output is not medical advice, injury prediction, professional coaching, or an official powerlifting ruling.

## Conclusion
*Pending experiments.* The intended system combines pose estimation and an independently trained temporal classifier to assess barbell back squat repetitions. The final conclusion will report achieved objectives and measured findings. Potential future directions include larger participant-separated datasets, stronger robustness to camera and pose-estimation variation, and more reliable depth assessment using additional views or three-dimensional measurements.

## Installation
1. Open the [project repository](https://github.com/LearningwithMakikoy/CSC173_FINALPROJECT). On Windows, the existing proposal filename contains a colon; rename that file through the GitHub web interface to a Windows-compatible name before cloning, if necessary.
2. Create a Python virtual environment, then install the planned dependencies using `python -m pip install -r requirements.txt`. Install `ipykernel` separately for local notebook execution. Exact tested versions will be recorded after environment verification.
3. Consult the primary source license [6]. Obtain the source data separately in a permitted local environment; never commit source data to this repository.
4. Open `notebooks/squat_assessment.ipynb` in VS Code/Jupyter locally. Google Colab may be used for dependency and synthetic-data checks. Actual dataset processing and model training will be performed locally to follow the license’s explicit local-research provision.
5. Model training, evaluation, and video inference instructions will be added once the notebook sections are implemented and tested.
6. Figures and authorized demonstrations will be listed when available. No trained weights are currently distributed.

**requirements.txt (provisional):**
```text
tensorflow
keras
mediapipe
opencv-contrib-python
numpy
pandas
scikit-learn
matplotlib
```

## References
[1] K. Katsunuma, “Squat_Evaluation,” GitHub repository. [Online]. Available: https://github.com/Kosuke-0305/Squat_Evaluation

[2] V. Bazarevsky et al., “BlazePose: On-device real-time body pose tracking,” arXiv:2006.10204, 2020. [Online]. Available: https://arxiv.org/abs/2006.10204

[3] Google AI Edge, “Pose Landmarker.” [Online]. Available: https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker

[4] S. Hochreiter and J. Schmidhuber, “Long short-term memory,” *Neural Computation*, vol. 9, no. 8, pp. 1735–1780, 1997, doi: 10.1162/neco.1997.9.8.1735.

[5] jucamohedano, “squats_project_v2,” GitHub repository. [Online]. Available: https://github.com/jucamohedano/squats_project_v2

[6] K. Katsunuma, “Squat Validity Judgment using LSTM — Proprietary License,” 2026. [Online]. Available: https://github.com/Kosuke-0305/Squat_Evaluation/blob/main/LICENSE

## GitHub Pages
Pending configuration. After permitted content is ready, open repository Settings → Pages → Deploy from a branch, select `main` and `/ (root)`, and save. Verify the deployed URL before adding it here.
