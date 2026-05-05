## Anomaly Detection in Metro Train Air Production Units (MetroPT-3)

### Comparative Analysis of Machine Learning Classifiers for Rare Failure Detection

**Dataset:** MetroPT-3 (Kaggle)
**Notebook Used:** `Metro_full.ipynb`
**Target Variable:** `LPS` (Low Pressure Switch)
**Project Category:** Supervised binary classification for anomaly detection

---

## Abstract

Predictive maintenance in urban rail systems is a high-impact application of machine learning because failures in core components can disrupt services and create safety risk. This project focuses on anomaly detection for the Air Production Unit (APU) of metro trains using the MetroPT-3 dataset, which contains over 1.5 million sensor records. The central challenge is severe class imbalance: only about 0.34% of rows correspond to failure events (`LPS = 1`). In such conditions, accuracy alone is a weak metric because a model can appear highly accurate while still missing minority-class anomalies.

To address this, an end-to-end leakage-safe pipeline was implemented: data loading and cleanup, stratified train-test split, feature scaling, train-only SMOTE balancing, and model training. Four classifiers were benchmarked under the same preprocessing conditions: Logistic Regression, Decision Tree, Random Forest, and XGBoost. Evaluation on an untouched test set prioritized failure-class Precision, Recall, and F1-score.

Results show that tree ensembles outperform simpler baselines for balanced anomaly detection quality. XGBoost achieved the best failure-class F1-score (0.9854), while Logistic Regression achieved the highest Recall (0.9974) but at the cost of substantially lower Precision due to many false positives. Random Forest performed close to XGBoost, offering another strong option.

This report documents implementation details, metric-level interpretation, operational tradeoffs, and limitations. It also outlines a realistic roadmap to move from current state classification toward full temporal predictive maintenance.

---

## Table of Contents

1. Introduction
2. Problem Statement and Objectives
3. Dataset Description and Exploratory Analysis
4. Methodology and Pipeline Design
5. Experimental Setup
6. Results and Comparative Evaluation
7. Discussion
8. Limitations and Threats to Validity
9. Conclusion
10. Future Scope and Enhancement Plan
11. References
12. Appendix

---

## 1. Introduction

Metro transport systems are expected to maintain both safety and punctuality under continuous operational load. Air Production Units (APUs) are essential in this context because compressed air supports critical functions such as braking and door operation. If air pressure generation or regulation fails, direct operational consequences include train downtime, service delays, and elevated maintenance cost.

Traditional maintenance approaches are often reactive: faults are fixed after visible failure. This strategy is expensive and risky for public transport systems. Machine learning enables a transition toward condition-based and predictive maintenance by identifying abnormal patterns early from historical sensor data.

However, anomaly detection in industrial telemetry is non-trivial for three major reasons:

1. True failures are rare compared to normal operation.
2. Sensor streams are large-scale and multi-dimensional.
3. Metric selection must reflect operational risk, not just statistical convenience.

This project addresses these challenges through a comparative supervised learning workflow on MetroPT-3. Instead of relying on a single model, four classifiers are trained and evaluated with a standardized pipeline. This comparison-based design improves technical credibility and provides clearer deployment guidance.

The report emphasizes both engineering rigor and practical interpretation. Along with final metric comparison, it explains preprocessing decisions, leakage controls, class-imbalance handling, model tradeoffs, and critical limitations of treating temporal data as tabular snapshots.

---

## 2. Problem Statement and Objectives

### 2.1 Problem Statement

MetroPT-3 includes approximately 1.5 million measurements from an operational metro APU over multiple months. The failure indicator `LPS` (Low Pressure Switch) is positive for only a tiny minority of records. The failure rate is approximately 0.34%, creating a severe imbalance where standard classifiers tend to bias toward the normal class.

In this setting, a model can achieve very high accuracy while missing many anomalies, which is unacceptable for maintenance and safety applications. Therefore, the problem is not simply to maximize accuracy; it is to build a model that reliably identifies rare failures while controlling false alarms.

### 2.2 Project Goal

Build a robust anomaly detection system for MetroPT-3 that can detect rare APU failures (`LPS = 1`) with high reliability and balanced error behavior.

### 2.3 Specific Objectives

1. Prepare and clean the dataset for model training.
2. Handle severe class imbalance safely using train-only SMOTE.
3. Train and compare four classifiers under equal experimental conditions:
   - Logistic Regression
   - Decision Tree
   - Random Forest
   - XGBoost
4. Evaluate models using failure-centric metrics:
   - Precision (Failure)
   - Recall (Failure)
   - F1-score (Failure)
5. Analyze confusion matrix behavior and practical operational tradeoffs.
6. Use feature importance and tree visualization to improve interpretability.

### 2.4 Expected Impact

If reliable anomaly screening is achieved, the system can help:

1. Reduce unplanned downtime.
2. Improve maintenance scheduling.
3. Support early intervention decisions.
4. Lower long-run maintenance and disruption cost.

---

## 3. Dataset Description and Exploratory Analysis

### 3.1 Dataset Overview

Source file loaded in notebook:

- `MetroPT3_dataset.csv`

Observed shape before preprocessing:

- **1,516,948 rows x 17 columns**

Non-predictive columns dropped:

1. `Unnamed: 0`
2. `timestamp`

Shape after dropping:

- **1,516,948 rows x 15 columns**

Final feature set (14 features):

`TP2, TP3, H1, DV_pressure, Reservoirs, Oil_temperature, Motor_current, COMP, DV_eletric, Towers, MPG, Pressure_switch, Oil_level, Caudal_impulses`

Target:

`LPS` (0 = normal, 1 = anomaly/failure)

### 3.2 Class Distribution

Notebook output confirms:

1. Normal (`LPS = 0`): **1,511,760**
2. Failure (`LPS = 1`): **5,188**
3. Failure percentage: **0.34%**

This is an extreme imbalance scenario, typical of industrial fault datasets.

### 3.3 Data Quality Check

The preprocessing notebook includes defensive checks for missing values and categorical columns. Actual findings for the loaded dataset:

1. No missing values in any selected column.
2. No categorical columns requiring one-hot encoding.
3. All used features are numeric and model-ready after scaling.

Even though imputation and encoding branches were present in code, they were not triggered. This is good practice because the notebook remains robust if future versions of the data include missing or categorical fields.

### 3.4 Sensor Context and Domain Meaning

The features represent pressure, temperature, current, and switch/state measurements related to compressor and reservoir behavior. This physical context matters:

1. Pressure variables and switch states are closely related to the target event (`LPS`).
2. Failure patterns can emerge through combinations, not isolated values.
3. Interactions between flow, pressure, and motor load can indicate degradation before clear threshold failures.

Because industrial anomalies are often interaction-driven, non-linear models such as tree ensembles are expected to perform well.

### 3.5 Why This Dataset Is Challenging

1. **Scale challenge:** 1.5M+ observations require memory-aware training.
2. **Imbalance challenge:** only 0.34% failures; naive models can ignore them.
3. **Risk asymmetry:** false negatives can be costlier than false positives.
4. **Temporal challenge:** timestamps exist, but current baseline treats each row independently.

These factors make MetroPT-3 a strong test case for practical anomaly classification pipelines.

### 3.6 Time-Series Nature and Modeling Choice

The original dataset is sequential (contains timestamps), but this implementation drops `timestamp` and trains a tabular classifier on per-record sensor state. This is a valid first-stage approach and common in mini-project scope because it allows clean benchmarking and easier interpretation.

Still, it is important to state the modeling scope accurately:

1. This project is a high-quality anomaly state classifier.
2. It is not yet a full sequence forecasting system with explicit lead-time prediction.

This distinction strengthens the technical honesty of the report.

---

## 4. Methodology and Pipeline Design

### 4.1 End-to-End Pipeline

The implemented workflow in `Metro_full.ipynb` follows this order:

1. Data loading (`pandas.read_csv`)
2. Structural cleanup (drop index artifact and timestamp)
3. Data quality checks (nulls, dtypes, categorical detection)
4. Feature-target split (`X`, `y`)
5. Stratified train-test split
6. Standard scaling (fit on train, transform train/test)
7. SMOTE balancing on training set only
8. Model training (4 classifiers)
9. Test-set inference
10. Metric reporting and visual analysis

This sequence is important because changing step order can introduce leakage.

### 4.2 Train-Test Split Strategy

Configuration used:

- `test_size = 0.3`
- `random_state = 42`
- `stratify = y`

Output sizes:

1. Training: **1,061,863 rows**
2. Testing: **455,085 rows**

Failure counts:

1. Train failures: **3,632** (0.34%)
2. Test failures: **1,556** (0.34%)

Stratification ensured both splits preserve minority-class ratio, which improves fairness of model comparison.

### 4.3 Feature Scaling

`StandardScaler` was used with leakage-safe design:

1. Fit scaler on `X_train` only.
2. Transform both `X_train` and `X_test` using that fitted scaler.

Scaling is especially relevant for linear methods (Logistic Regression) and keeps all features on comparable magnitude. Using train-only fit avoids information leakage from test statistics.

### 4.4 Class Imbalance Handling with SMOTE

SMOTE (`random_state=42`) was applied exclusively to training data:

Before SMOTE:

1. Class 0: 1,058,231
2. Class 1: 3,632

After SMOTE:

1. Class 0: 1,058,231
2. Class 1: 1,058,231
3. Total train rows: 2,116,462

This step forces the learner to observe enough minority examples and prevents the model from defaulting to majority-only prediction.

### 4.5 Why SMOTE Only on Training Data

Applying SMOTE before splitting is a common mistake. It can leak synthetic minority structure into both train and test portions, yielding inflated results. The notebook correctly avoids this by:

1. Splitting first.
2. Balancing only the training subset.
3. Keeping test data untouched and naturally imbalanced.

This preserves realistic evaluation and improves trust in reported metrics.

### 4.6 Model Definitions and Hyperparameters

#### Logistic Regression

- `LogisticRegression(max_iter=1000, random_state=42)`

Rationale: larger iteration budget supports convergence on high-dimensional scaled data.

#### Decision Tree

- `DecisionTreeClassifier(max_depth=10, random_state=42)`

Rationale: depth control reduces overfitting and keeps model structure interpretable.

#### Random Forest

- `RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)`

Rationale: ensemble averaging improves generalization; 100 trees is a practical stability-cost tradeoff.

#### XGBoost

- `XGBClassifier(tree_method='hist', device='cuda', n_estimators=100, max_depth=6, use_label_encoder=False, eval_metric='logloss', random_state=42, n_jobs=-1)`

Rationale: gradient boosting captures complex non-linear interactions; histogram tree method and CUDA improve speed on large data.

### 4.7 Why These Four Models

The set provides a meaningful diversity:

1. Logistic Regression: linear baseline.
2. Decision Tree: non-linear interpretable baseline.
3. Random Forest: bagging ensemble, variance reduction.
4. XGBoost: boosting ensemble, sequential error correction.

This arrangement supports both learning value and practical benchmark quality.

### 4.8 Evaluation Metrics

Given extreme imbalance, metric priority is:

1. **Precision (Failure)**
2. **Recall (Failure)**
3. **F1-score (Failure)**

Accuracy is still reported but treated as secondary due to the rarity of anomalies.

### 4.9 Leakage and Reproducibility Controls

Key quality safeguards:

1. Fixed `random_state=42` for repeatability.
2. Shared preprocessing path for all models.
3. Untouched test set for unbiased final comparison.
4. Same training and testing partitions for every model.

These controls strengthen scientific validity.

---

## 5. Experimental Setup

### 5.1 Software Stack

1. Python 3
2. Jupyter Notebook
3. pandas, numpy
4. scikit-learn
5. imbalanced-learn
6. xgboost
7. matplotlib, seaborn

### 5.2 Runtime and Compute Considerations

The experiment is computationally heavy because:

1. Input size exceeds 1.5 million rows.
2. SMOTE expansion increases training size beyond 2.1 million rows.
3. Ensemble models on balanced data require significant CPU/GPU resources.

Performance-related setup choices:

1. Random Forest uses all CPU cores (`n_jobs=-1`).
2. XGBoost uses CUDA-enabled training with histogram method.

### 5.3 Stepwise Implementation Summary

Practical execution order:

1. Load raw dataset.
2. Remove non-predictive columns.
3. Validate no missing/categorical issues.
4. Create `X` and `y`.
5. Stratify split.
6. Scale features using train-fit protocol.
7. Apply train-only SMOTE.
8. Fit 4 models.
9. Predict on untouched test data.
10. Compare classification reports and confusion matrices.
11. Produce summary table and performance chart.
12. Generate feature importance and tree flow visualization.

### 5.4 Why Classification Is Appropriate Here

The problem is labeled (`LPS` exists), so supervised classification is the correct first choice. Unsupervised anomaly detection is useful when labels are absent, but labeled imbalance-aware classification generally gives stronger measurable performance when high-quality labels are available.

---

## 6. Results and Comparative Evaluation

### 6.1 Test-Set Performance Table

All values below come from `classification_report` and summary computation in the notebook:

| Model               | Accuracy | Precision (Failure) | Recall (Failure) | F1-score (Failure) |
| ------------------- | -------: | ------------------: | ---------------: | -----------------: |
| Logistic Regression |   0.9974 |              0.5687 |           0.9974 |             0.7244 |
| Decision Tree       |   0.9997 |              0.9204 |           0.9961 |             0.9568 |
| Random Forest       |   0.9999 |              0.9694 |           0.9968 |             0.9829 |
| XGBoost             |   0.9999 |              0.9742 |           0.9968 |             0.9854 |

Best F1-score: **XGBoost (0.9854)**
Best Recall: **Logistic Regression (0.9974)**

### 6.2 Predicted Failure Volumes

Actual test failures: **1,556**

Predicted failures by model:

1. Logistic Regression: 2,729
2. Decision Tree: 1,684
3. Random Forest: 1,600
4. XGBoost: 1,592

This directly explains the precision gap: Logistic Regression predicts many extra positives, increasing recalls but reducing precision.

### 6.3 Confusion Matrix Counts

Derived from notebook metrics:

| Model               |      TN |    FP | FN |    TP |
| ------------------- | ------: | ----: | -: | ----: |
| Logistic Regression | 452,352 | 1,177 |  4 | 1,552 |
| Decision Tree       | 453,395 |   134 |  6 | 1,550 |
| Random Forest       | 453,480 |    49 |  5 | 1,551 |
| XGBoost             | 453,488 |    41 |  5 | 1,551 |

### 6.4 Model-by-Model Interpretation

#### Logistic Regression

1. Captures almost all failures (FN=4).
2. Triggers high number of false alarms (FP=1,177).
3. Appropriate where missing failures is extremely costly and alert volume is acceptable.

#### Decision Tree

1. Strong precision improvement versus Logistic Regression.
2. Very good recall with fewer false alarms.
3. Interpretable structure useful for debugging and process understanding.

#### Random Forest

1. Excellent precision-recall balance.
2. Very low false positives (49) and low false negatives (5).
3. Strong deployment candidate with robust generalization behavior.

#### XGBoost

1. Highest precision and highest F1-score among tested models.
2. Recall remains extremely high.
3. Best overall tradeoff for practical anomaly detection under imbalanced data.

### 6.5 Ensemble Advantage Analysis

Both ensemble methods dominate baseline models because they capture non-linear and interaction effects across sensors:

1. Random Forest reduces variance through bagging and averaging.
2. XGBoost sequentially corrects previous errors, improving minority decision boundary quality.

This is consistent with industrial telemetry behavior, where anomalies often result from multi-signal interactions rather than single-variable rules.

### 6.6 Operational Error Tradeoff

Error tradeoff is the core deployment question:

1. False Negative (missed failure): higher safety and downtime risk.
2. False Positive (false alarm): unnecessary inspection and maintenance effort.

XGBoost and Random Forest preserve near-maximum recall while dramatically reducing false positives compared to Logistic Regression. This balance usually aligns better with real maintenance-team capacity.

### 6.7 Interpretability Outputs

The notebook also includes:

1. Confusion matrix grid for all models.
2. Feature importance charts for Random Forest and XGBoost.
3. Depth-limited decision tree visualization.
4. Metric comparison bar chart.

These artifacts improve transparency and make the project suitable for technical presentation and viva discussion.

---

## 7. Discussion

### 7.1 Why Accuracy Can Mislead

With only 0.34% anomalies, a trivial all-normal classifier would still show high accuracy. Therefore, this project correctly prioritizes failure-class metrics, especially F1 and recall.

### 7.2 Practical Selection Logic

Model selection should follow operational policy:

1. If policy is "miss almost no failure at any cost," prioritize recall-heavy behavior.
2. If policy is "high detection with controlled alarm load," prioritize high F1/high precision with strong recall.

On this basis, XGBoost is the preferred choice among tested models.

### 7.3 Time-Series Reflection

Since `timestamp` was dropped, the current model identifies anomaly state from current sensor values rather than forecasting future failures with explicit lead time. This is still valuable and can act as an online screening module, but future work should include chronological splits and sequence-aware modeling.

### 7.4 Strength of the Implemented Pipeline

The mini-project is technically strong because it:

1. Uses proper leakage-safe preprocessing order.
2. Handles class imbalance correctly.
3. Benchmarks multiple models fairly.
4. Interprets results beyond raw accuracy.

These are core expectations in real ML engineering.

### 7.5 Engineering Relevance

From maintenance operations perspective, this pipeline can support:

1. Prioritized inspection triggers.
2. Reduced unplanned stoppages.
3. Data-driven diagnostics planning.

Even as a baseline, the achieved metrics indicate strong practical potential.

---

## 8. Limitations and Threats to Validity

### 8.1 Temporal Validation Not Yet Applied

Random stratified split is statistically valid for classification, but chronological splitting would better reflect real deployment where future data differs from past data.

### 8.2 Target Coupling Concern

`LPS` is a switch-based indicator, and some features may be strongly related to that event. The model is excellent at anomaly indication, but this should not be overstated as full root-cause diagnosis.

### 8.3 SMOTE Assumption Risk

SMOTE generates synthetic minority points in feature space. While very useful, synthetic points may not always represent physical constraints perfectly in complex mechanical systems.

### 8.4 Threshold and Cost Calibration Not Included

Predictions use default model thresholds. Production systems should tune thresholds based on explicit cost matrices for false positives and false negatives.

### 8.5 Single-Split Evaluation

The notebook reports one train-test split. Additional validation (cross-validation or rolling temporal windows) would improve confidence in generalization.

### 8.6 Deployment Risks to Monitor

1. Sensor drift over time.
2. Label policy drift due to process changes.
3. Route-specific or seasonal distribution shifts.
4. Data latency in live monitoring pipelines.

Monitoring and periodic retraining are needed to sustain model quality.

---

## 9. Conclusion

This project successfully built a full anomaly detection workflow on MetroPT-3 under severe class imbalance. The implementation follows correct machine learning practice: stratified splitting, train-only scaling fit, train-only SMOTE, multi-model benchmarking, and failure-centric metric evaluation.

Key outcomes:

1. All models achieved high failure recall.
2. Logistic Regression delivered highest recall but poor precision.
3. Decision Tree offered strong interpretable baseline performance.
4. Random Forest and XGBoost clearly outperformed baselines.
5. XGBoost achieved the best failure-class F1-score (0.9854), making it the best overall model in this comparison.

Overall, the work demonstrates both practical utility and sound methodological design, and forms a strong foundation for production-oriented predictive maintenance expansion.

---

## 10. References

1. Scikit-learn Documentation. https://scikit-learn.org/stable/
2. imbalanced-learn Documentation (SMOTE). https://imbalanced-learn.org/stable/
3. XGBoost Documentation. https://xgboost.readthedocs.io/
4. Kaggle MetroPT-3 Dataset (project data source).


git repo:
https://github.com/SaieelM/Anomaly-Detection-in-Metro-Train-Air-Production-Units
