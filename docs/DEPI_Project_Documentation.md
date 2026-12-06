# SMART IDS v3 — DEPI Graduation Project Documentation

> **Program:** Digital Egypt Pioneers Initiative (DEPI)  
> **Track:** AI & Data Science  
> **Project Title:** SMART IDS v3 — Hybrid Multi-Modal Network Intrusion Detection, Explainable Attribution & Safe Active Mitigation Platform (CICIDS2017)  
> **Supervisor / Lecturer:** Ahmed Elsafty  
> **Schedule Cohort:** Standard DEPI (`16 Oct 2026 – 4 Dec 2026`)  
> **Repository:** [`nhahub/NHA-5-211`](https://github.com/nhahub/NHA-5-211)  

---

## Document Control & Team Roster

| Team Member | Primary Domain | Detailed Engineering Responsibilities & Owned Modules |
|---|---|---|
| **Mohamed Reda** | **Data Engineering & Preprocessing** | CICIDS2017 multi-CSV ingestion, header trimming, Web Attack mojibake normalization, stateless cleaning (`±Inf`/NaN/exact deduplication/ID column removal), real-timestamp alignment (`flow_telemetry_signature`, `99.99%` match rate), leakage-free train-only imputation/5-sigma clipping/scaling, post-clipping near-duplicate collision removal, dynamic SMOTE (`k_neighbors ≤ 5`), and split engines (`random`, `time_block`, `by_day`) in `src/data/` (`loader.py`, `cleaner.py`, `feature_engineering.py`, `preprocessing.py`). |
| **Abdelrahman Atef** | **Modeling & Ensemble Architecture** | Design and implementation of all supervised and unsupervised architectures: gradient-boosted `XGBoost` with multi-profile persistence (`class_weight` & `none`), neural baselines (`MLP` 512→256→128→64 and `1D-CNN` Conv1D + GAP), unsupervised `Autoencoder`, `Autoencoder (Deep Reg)`, and `VAE`, post-hoc `float64` Brent `TemperatureScaler`, validation-only `StackingMetaLearner`, and `HybridEnsembleEngine` in `src/models/` (`xgboost_model.py`, `mlp.py`, `cnn.py`, `autoencoder.py`, `ensemble.py`). |
| **Samah Omar** | **Training Orchestration & Environment** | End-to-end training orchestrator (`train_all_models`, `train_xgboost_only_profiles`, `refit_xgboost_downstream_artifacts`), Optuna TPE hyperparameter tuning gated against 5-fold CV std, per-model imbalance strategy selection with simplicity tie-breaking, validation-only downstream refit, hardware profiling (`CUDA`/`CPU`), seed determinism, Pydantic configuration schemas (`configs/*.yaml`, `src/config.py`), `Dockerfile`, and GitHub Actions CI (`ci.yml`, `scripts/train.py`, `src/training/`). |
| **Dalia Omar** | **Evaluation, Drift Protocols & Reporting** | Multi-protocol benchmarking (`random`, real-timestamp `time_block`, open-set cross-day `by_day`, Leave-One-Attack-Out, `Destination Port` feature ablation, 5-fold Stratified CV with pooled OOF Wilson CIs, and `200k` vs. `500k` sensitivity), 1,000-resample bootstrap 95% CIs, paired bootstrap significance tests, KS drift failure analysis, recall-vs-FPR mitigation screening, single-flow/batch latency benchmarking, automated Markdown/CSV/JSON report generation (`src/evaluation/`, `scripts/evaluate.py`, `scripts/generate_test_report.py`). |
| **Nada Hussien** | **Detection, Anomaly Scoring & Explainability** | Unsupervised zero-day baseline integration (`Isolation Forest`, `One-Class SVM`, `LOF`, leave-attack-out `AnomalyFusionDetector`), `UnifiedDetectionEngine` end-to-end inference service (`FlowPrediction` contract, schema-validated batch scoring), 4-tier `threat_scoring` logic, global & local SHAP explainability (`TreeExplainer` for XGBoost; `GradientExplainer` vs. `KernelExplainer` benchmark for MLP; waterfall plots), and SHA-256 `MANIFEST.json` + Git LFS pointer-aware `ModelRegistry` (`src/detection/`, `src/explainability/`, `src/utils/model_registry.py`). |
| **Najwa Baraka** | **SOC Dashboard Display & Active Response** | 6-tab interactive dark-themed Streamlit SOC dashboard (`app.py`, `dashboard/`): Overview KPI strip, filterable Detection Log, Threat Analytics & Model Confidence charts, Threat Map, Dataset Explorer, interactive Model Performance curves (Confusion Matrices, ROC, Precision-Recall, Autoencoder diagnostics), live Single/Batch Flow Prediction with mitigation alert cards, XAI drill-downs, and canonical 4-tier `ActiveResponseEngine` with `ipaddress` range guards, dry-run OS firewall previews, and JSON/CSV audit export (`src/response/response_engine.py`). |

---

## 1. Project Planning & Management

### 1.1 Project Proposal (Overview, Objectives & Scope)

#### Overview
**SMART IDS v3** is a modular, leakage-verified network intrusion detection and security operations platform built on the benchmark **CICIDS2017** dataset (`2,830,743` raw flows across 8 capture files, `77` numeric flow telemetry features, `13` canonical traffic classes). Rather than relying on static network signatures (which miss polymorphic attacks) or on naive random-split accuracy (which masks rare-class failure and temporal concept drift), SMART IDS v3 benchmarks gradient-boosted trees (`XGBoost`), neural baselines (`MLP`, `1D-CNN`), and benign-only unsupervised anomaly detectors (`Autoencoder`, `Autoencoder (Deep Reg)`, `VAE`, `Isolation Forest`, `One-Class SVM`, `LOF`) under strict zero-leakage preprocessing, chronological validation, SHAP explainability, and safe dry-run response simulation.

#### Core Objectives
1. **Zero-Leakage Data Engineering:** Clean raw CICFlowMeter CSV exports, drop structural identifiers (`Flow ID`, `Source IP`, `Destination IP`, `Source Port`, `Timestamp`) prior to training, split data *before* fitting imputers/clippers/scalers, deduplicate post-clipping collisions across splits, and enforce disjointness via `strict_leakage_check`.
2. **Honest Multi-Protocol Evaluation:** Evaluate models not only on stratified `random` splits, but also under real-timestamp chronological drift (`time_block`, `99.99%` timestamp alignment), open-set cross-day generalization (`by_day`: Mon–Wed train, Thu val, Thu–Fri unseen attacks), Leave-One-Attack-Out novelty holdout, shortcut-feature ablation (`Destination Port`), and 5-fold cross-validation.
3. **Production Deployment Profile Selection:** Select XGBoost's active imbalance strategy (`class_weight` vs. `none`) strictly on `time_block` **validation** Macro-F1 (never test data), shipping both profiles under Git LFS (`models/xgb_model.json` active; `models/xgb_model_none.json` alternate ultra-low-FPR profile).
4. **Orthogonal Zero-Day Tracking & XAI:** Pair supervised 13-class attribution with benign-only reconstruction anomaly scoring (`95th` percentile benign validation MSE threshold) and game-theoretic SHAP feature attributions (`TreeExplainer` + `GradientExplainer`/`KernelExplainer`).
5. **Interactive SOC Platform & Safe Mitigation:** Deliver a 6-tab Streamlit SOC interface (`app.py`) with interactive Plotly diagnostics, single/batch flow scoring, and a strictly dry-run `ActiveResponseEngine`.

#### Scope Boundaries
- **In Scope:** Offline CICFlowMeter flow CSV ingestion, schema-validated batch/single-flow inference, multi-model training/calibration/stacking, SHAP explainability, reproducible CLI scripts, Docker packaging, GitHub Actions CI, and simulated firewall command previews (`NOT EXECUTED (dry-run)`).
- **Out of Scope:** Live kernel-level packet capture (`libpcap`/`eBPF`), real-time PCAP-to-flow extraction, and unattended execution of OS firewall mutations on host networks.

### 1.2 Project Plan & Timeline (Standard DEPI Schedule)

```mermaid
flowchart LR
    P1["1. Planning & Management<br/>(Oct 16, 2026)"] --> P2["2. Literature Review<br/>(Oct 16, 2026)"]
    P2 --> P3["3. Requirements Gathering<br/>(Oct 16, 2026)"]
    P3 --> P4["4. System Analysis & Design<br/>(Oct 17 – Nov 6, 2026)"]
    P4 --> P5["5. Implementation & Training<br/>(Oct 17 – Nov 30, 2026)"]
    P5 --> P6["6. Testing, Reports & Presentation<br/>(Nov 15 – Dec 4, 2026)"]
```

| Milestone / Phase | DEPI Target Date | Key Deliverables | Lead Owner(s) | Status |
|---|---|---|---|---|
| **Project Planning & Management** | `16 Oct 2026` | Proposal, team charter, WBS, risk register, KPI baselines | All Team / Abdelrahman Atef | Completed |
| **Literature Review** | `16 Oct 2026` | CICIDS2017 pitfalls survey (Engelen et al., Sommer & Paxson), imbalance & XAI methods | Dalia Omar, Abdelrahman Atef | Completed |
| **Requirements Gathering** | `16 Oct 2026` | Stakeholder analysis, user stories, FR/NFR catalog | Najwa Baraka, Nada Hussien | Completed |
| **System Analysis & Design** | `6 Nov 2026` | Modular architecture, leakage-free pipeline design, UML/DFD/ERD specs, UI wireframes | Mohamed Reda, Abdelrahman Atef, Najwa Baraka | Completed |
| **Implementation (Source Code & Execution)** | `30 Nov 2026` | Modular `src/` packages, `scripts/`, dual XGBoost profiles, downstream validation refit, 6-tab Streamlit SOC dashboard, Docker & CI | All Team | Completed |
| **Final Presentation, Testing & Reports** | `4 Dec 2026` | `51`-test pytest suite (`50 passed, 1 skipped` in LFS stub mode), evaluation reports, DEPI docs (MD/PDF/DOCX), final slides | Dalia Omar, Samah Omar, Najwa Baraka | Completed |

### 1.3 Task Assignment & RACI Responsibility Matrix

*(**R** = Responsible, **A** = Accountable, **C** = Consulted, **I** = Informed)*

| Work Package | Mohamed Reda | Abdelrahman Atef | Samah Omar | Dalia Omar | Nada Hussien | Najwa Baraka | Ahmed Elsafty |
|---|---|---|---|---|---|---|---|
| Data Ingestion, Cleaning & Splits | **R / A** | C | C | C | I | I | I |
| Feature Schema, SMOTE & Anti-Leakage | **R / A** | C | C | C | C | I | I |
| Model Design (`XGBoost`, `MLP`, `CNN`, `AE`) | C | **R / A** | C | C | C | I | I |
| Hyperparameter Optuna & Trainer Pipeline | I | C | **R / A** | C | I | I | I |
| Multi-Protocol Evaluation & Drift Audits | C | C | C | **R / A** | C | I | I |
| Anomaly Baselines, Fusion & SHAP XAI | I | C | I | C | **R / A** | C | I |
| Streamlit SOC Dashboard & Active Response | I | I | C | C | C | **R / A** | I |
| CI/CD, Docker, Git LFS & Verification | C | C | **R / A** | **R** | C | C | I |
| Academic Review & Final Assessment | I | I | I | I | I | I | **A** |

### 1.4 Risk Assessment & Mitigation Plan

| Risk ID | Identified Risk | Severity | Likelihood | Implemented Mitigation |
|---|---|---|---|---|
| **R-01** | **Train/Test Data Leakage & Scaling Contamination** | Critical | High | Raw data is split strictly *before* fitting `MedianImputer`, `SigmaOutlierClipper`, and `StandardScaler`. Post-clipping near-duplicate collisions across splits are pruned, and `strict_leakage_check` asserts `0` overlap across all partitions. |
| **R-02** | **Optimistic Random-Split Bias & Temporal Concept Drift** | High | High | Added chronological `time_block` (real `Timestamp` alignment `99.99%`) and open-set cross-day `by_day` evaluations. Selected XGBoost's production profile (`class_weight`) on `time_block` validation rather than optimistic `random` validation. |
| **R-03** | **Severe Class Imbalance & Rare-Class Instability** | High | High | Evaluated `{none, class_weight, smote}` per model with simplicity tie-breaking (`tol = 0.0020`). Used capped SMOTE (`k ≤ 5`) for neural baselines, skipped SMOTE on `< 30` rows, added 5-fold pooled OOF Wilson CIs, and displayed `F1_Macro_Reliable` strictly alongside all-class `F1_Macro`. |
| **R-04** | **GitHub Actions Quota / Missing Binary Failure (`git lfs`)** | Medium | Medium | CI workflow (`ci.yml`) runs with `lfs: false` (graceful stub detection in `ModelRegistry` & dashboard banner); tests requiring real binaries skip cleanly (`test_real_lfs_artifact_smoke`), while `scripts/download_models.py` offers an HTTP/Release mirror. |
| **R-05** | **Dangerous Live Firewall Execution or Command Injection** | Critical | Low | `ActiveResponseEngine` enforces `enforce_academic_dry_run_only=True` in the dashboard (`NOT EXECUTED (dry-run)`), validates IPs via Python `ipaddress`, rejects shell metacharacters, and refuses private/loopback/link-local/reserved ranges. |
| **R-06** | **Arbitrary Code Execution via `joblib` Deserialization (`*.pkl`)** | High | Low | Documented explicit trust boundary in `README.md` and `docs/evaluation_caveats.md`; added SHA-256 integrity manifest verification (`models/MANIFEST.json`, `19` artifacts) on model load. |

### 1.5 Key Performance Indicators (KPIs) & Measured Attainment

| KPI Category | Target Metric | Target Threshold | Measured / Verified Result |
|---|---|---|---|
| **Supervised Attribution (`random`)** | `XGBoost` (`class_weight`) All-Class `F1_Macro` | `≥ 0.9000` | **`0.9661`** (`95%` CI `[0.9310, 0.9829]`; `Acc = 0.9986`; `F1_Macro_Reliable = 0.9931`) |
| **Chronological Drift (`time_block`)** | `XGBoost` (`class_weight`) `F1_Macro` | `≥ 0.8000` | **`0.8646`** (`95%` CI `[0.8460, 0.8763]`; `F1_Macro_Reliable = 0.9240`; outperforming `none` at `0.7571`) |
| **Throughput & Latency** | `XGBoost` Batch Throughput & Single-Flow Latency | `≥ 50,000` flows/s; `< 2 ms` P95 | **`155,163.3` flows/s** batch; **`754.9 µs`** median (`1,493.0 µs` P95) single-flow (`booster.inplace_predict`) |
| **Zero-Leakage Guarantee** | Cross-Split Exact Feature Collisions | `0` collisions (`passed = True`) | **`0`** collisions across `random`, `time_block`, and `by_day` (`strict_mode = True`) |
| **Automated Test & Lint Coverage** | `pytest` Pass Rate & `ruff` Compliance | `100%` pass, `0` lint/format errors | **`51 / 51` passed** (`50 passed, 1 skipped` in LFS stub simulation); **`0` Ruff errors** across 67 files |
| **UI Responsiveness & Safety** | Interactive SOC Dashboard Uptime & Dry-Run Guard | `0` uncaught exceptions in real & stub modes | Verified via Streamlit `AppTest` smoke & empty/stub `models/` degradation tests |

---

## 2. Literature Review, Lecturer Evaluation & Suggested Improvements

### 2.1 Academic & Literature Context
1. **CICIDS2017 Benchmark Construction & Pitfalls:** Sharafaldin, Lashkari, and Ghorbani (2018) introduced CICIDS2017 as an 80-feature CICFlowMeter intrusion dataset covering 5 capture days (Monday–Friday). Later audits by **Engelen et al. (*IEEE S&P Workshops*, 2021)** documented duplicated TCP teardown flows, `±Inf`/`NaN` artifacts, and mislabeled borderline flows, demonstrating why stateless deduplication, conservative label handling, and chronological/cross-day validation are essential.
2. **Closed-Set vs. Open-Set Intrusion Detection:** **Sommer & Paxson (*IEEE S&P*, 2010)** emphasized that machine learning excels at classifying known attack behaviors but faces fundamental semantic gaps in open-set anomaly detection and high false-positive operational costs. Our `by_day` results (`XGBoost` detecting `28.29%` of completely unseen Thu–Fri attack families; benign-only `Autoencoder` achieving `34.00%` recall at `5.42%` FPR) empirically confirm this distinction.
3. **Tree Ensembles vs. Deep Tabular Neural Baselines:** Consistent with tabular ML literature, gradient-boosted trees (`XGBoost`) generalize substantially better under temporal shift (`0.8646` `time_block` `F1_Macro`) than `1D-CNN` (`0.3073`) and `MLP` (`0.2770`) while requiring only `10.66 s` vs. `859.55 s` training time.
4. **Explainable AI (SHAP):** Following Lundberg & Lee (2017), exact TreeSHAP enables sub-second global and local attribution (`0.70 s` for `500` flows) vs. deep `GradientExplainer` (`3.81 s`) and model-agnostic `KernelExplainer`, uncovering dataset shortcut reliance such as `Destination Port` dominance.

### 2.2 Feedback & Evaluation (Lecturer Assessment)

> **Evaluator:** Ahmed Elsafty — DEPI AI & Data Science Supervisor  
> **Review Status:** `[Pending Final Presentation Review — 4 Dec 2026]`

| Evaluation Area | Lecturer Comments / Observations | Action / Resolution |
|---|---|---|
| **Data Engineering & Leakage Control** | `[Pending Lecturer Feedback]` | — |
| **Modeling & Experimental Rigor** | `[Pending Lecturer Feedback]` | — |
| **Explainability & SOC Interface** | `[Pending Lecturer Feedback]` | — |
| **Documentation & Presentation** | `[Pending Lecturer Feedback]` | — |

### 2.3 Suggested Improvements (Grounded in Measured Limitations)
Derived directly from [`docs/evaluation_caveats.md`](evaluation_caveats.md) and [`reports/evaluation_summary.json`](../reports/evaluation_summary.json):
1. **Mitigate `Bot` Temporal Concept Drift:** Even with `class_weight`, `Bot` recall on chronological `time_block` remains `0.000` (`0 / 28` flows, `KS = 1.0000` shift on `Flow Duration`). Temporal domain adaptation, sliding-window recalibration, or destination/host-behavior aggregation features across consecutive flows are high-priority upgrades.
2. **Apply External Corrected Labels (Engelen et al., 2021):** The pipeline supports `data/engelen2021_label_corrections.csv` via [`apply_label_corrections`](../src/data/loader.py), which was unavailable locally during this run (`applied = False`). Re-running evaluation with Distrinet KU Leuven corrected labels will quantify label-noise impact.
3. **Reduce `Destination Port` Shortcut Sensitivity & Open-Set Miss Rate:** Dropping `Destination Port` shifted `XGBoost` `F1_Macro` by `-0.0140` (`0.9465 → 0.9325`), and cross-day unseen-attack binary recall remains `28.29%` (`XGBoost 1 - P_Benign`). Incorporating payload-agnostic temporal graph features or active human-in-the-loop SOC feedback can raise unseen recall without exploding Benign FPR.
4. **Live Flow Collector & SOAR Connectors:** Add optional streaming ingestion (`Kafka` / `Zeek` / `CICFlowMeter` live socket) and audited REST firewall connectors (disabled by default behind RBAC approval) once deployed beyond academic dry-run mode.
5. **ONNX Runtime Deployment:** Export Keras baselines once `tf2onnx` wheels support Python `3.13` + TensorFlow `2.21` + NumPy `2.x`.

### 2.4 Final Grading Criteria

> **Status:** `[To be completed by Supervisor Ahmed Elsafty per official DEPI rubric]`

| Grading Component | Weight (%) | Score | Max Marks | Reviewer Notes |
|---|---:|---:|---:|---|
| **Documentation (Planning, Analysis, Design, Manual)** | `[TBD]` | `[TBD]` | `[TBD]` | Cover guidelines Sections 1–7 on GitHub |
| **Implementation (Code Quality, Architecture, Git/CI)** | `[TBD]` | `[TBD]` | `[TBD]` | Modular `src/`, Ruff compliance, config-driven pipeline |
| **Testing & Quality Assurance** | `[TBD]` | `[TBD]` | `[TBD]` | `pytest` unit/integration tests + honest reporting |
| **Final Presentation & Live Demo** | `[TBD]` | `[TBD]` | `[TBD]` | Architecture walkthrough & Streamlit SOC demo |
| **Total** | **100%** | **`[TBD]`** | **`[TBD]`** | — |

---

## 3. Requirements Gathering

### 3.1 Stakeholder Analysis

| Stakeholder | Role / Interest | Key Needs & Pain Points | Success Criteria |
|---|---|---|---|
| **SOC Analyst (Tier 1 / Tier 2)** | Primary dashboard operator | Needs instant triage KPIs, confidence scores, explainable feature reasons (`why` a flow was flagged), and safe one-click mitigation previews. | Clear 4-tier badges, local SHAP bar chart, CSV upload & filterable event table. |
| **ML / Security Engineer** | Pipeline maintainer & researcher | Needs leak-free splits, reproducible configs, automated Optuna/imbalance selection, honest drift metrics, and artifact integrity checks. | Single YAML config, SHA-256 `MANIFEST.json`, `0` leakage violations, CI smoke tests. |
| **DEPI Supervisor (`Ahmed Elsafty`)** | Academic & industry evaluator | Expects scientific honesty (no cherry-picked metrics), complete lifecycle diagrams, clean modular code, and verifiable test reports. | Complete DEPI docs, reproducible scripts, explicit caveats for `Bot` / `Heartbleed` / `by_day`. |
| **Network Administrator** | Infrastructure owner | Must guarantee automated IDS actions never corrupt host firewalls or block private/loopback ranges accidentally. | Mandatory dry-run mode, `ipaddress` syntax & protected-range gate, append-only audit logs. |

### 3.2 User Stories & Use Cases

- **US-01 (Ingestion & Leakage Safety):** *As an ML Engineer, I want raw CICIDS2017 CSVs cleaned, deduplicated, and split before scaling so validation and test metrics contain zero data leakage.*
- **US-02 (Multi-Profile Training):** *As an ML Engineer, I want to train and switch between `XGBoost` `class_weight` (recall-focused) and `none` (ultra-low-FPR) profiles via config without retraining deep neural baselines.*
- **US-03 (Drift & Open-Set Auditing):** *As a Researcher, I want automated evaluation under `random`, `time_block`, and `by_day` splits with 95% bootstrap CIs so real temporal weaknesses are surfaced transparently.*
- **US-04 (SOC Monitoring & Triage):** *As a SOC Analyst, I want to filter flow logs by Threat Level (`Low`/`Medium`/`High`/`Critical`), Attack Class, and confidence, and export incidents to CSV/JSON.*
- **US-05 (Live Flow & Batch Prediction):** *As a SOC Analyst, I want to submit single-flow attributes or batch CSV files, inspect predicted attack probabilities + zero-day Autoencoder MSE + local SHAP drivers, and see automated dry-run response actions.*
- **US-06 (Safe Mitigation Simulation):** *As a Network Admin, I want critical detections to generate non-executed `iptables`/`nftables`/`netsh`/PowerShell command previews while automatically refusing invalid or private/loopback IPs.*

### 3.3 Functional Requirements

| ID | Functional Requirement | Implementing Component |
|---|---|---|
| **FR-01** | Discover and merge CICIDS2017 CSVs (`data/raw/`), strip headers, normalize Web Attack labels, drop structural IDs, and fall back gracefully to synthetic demo data (`data/synthetic/`) when raw CSVs are absent. | `src/data/loader.py`, `src/data/cleaner.py` |
| **FR-02** | Execute split-isolated preprocessing (`random`, `time_block` with real `Timestamp` alignment, `by_day`) with train-only imputation, 5-sigma clipping, scaling, post-clipping deduplication, and capped SMOTE. | `src/data/feature_engineering.py`, `src/data/preprocessing.py` |
| **FR-03** | Train `MLP`, `1D-CNN`, `XGBoost` (profiles `class_weight` & `none`), `Autoencoder`, `Autoencoder (Deep Reg)`, `VAE`, `Isolation Forest`, `One-Class SVM`, and `LOF`, plus validation-only `TemperatureScaler` & `StackingMetaLearner`. | `src/models/`, `src/training/trainer.py`, `src/training/optimization.py` |
| **FR-04** | Run unified evaluation across 13-class supervised metrics, binary novelty detectors, paired bootstrap significance, `time_block`, `by_day`, LOO unseen attack, feature ablation, 5-fold CV, and `200k`/`500k` sensitivity. | `src/evaluation/`, `scripts/evaluate.py` |
| **FR-05** | Serve unified inference (`UnifiedDetectionEngine`) combining calibrated supervised predictions, Autoencoder MSE novelty overrides, threat scoring (`Low`/`Medium`/`High`/`Critical`), and SHAP attribution. | `src/detection/inference.py`, `src/explainability/shap_explainer.py` |
| **FR-06** | Enforce dry-run active mitigation (`LOG`, `ALERT`, `RATE_LIMIT`, `BLOCK`), validate IPs, guard protected ranges, generate cross-OS firewall previews, and write append-only logs (`ids_response_log.txt`, `incident_history.json`). | `src/response/response_engine.py` |
| **FR-07** | Provide a 6-tab interactive Streamlit SOC dashboard (`Overview`, `Dataset Explorer`, `Model Performance`, `Predict Flow`, `Explainability`, `Active Response`) with interactive Plotly confusion matrices, ROC/PR curves, and AE diagnostics. | `app.py`, `dashboard/` |

### 3.4 Non-Functional Requirements

| ID | Category | Requirement | Verification |
|---|---|---|---|
| **NFR-01** | **Performance** | `XGBoost` batch throughput `≥ 50,000` flows/s; single-flow median inference `< 2 ms`. | Measured `155,163.3` flows/s batch; `754.9 µs` median (`evaluation_summary.json`). |
| **NFR-02** | **Reliability & Graceful Degradation** | Dashboard and CLI tests must run without crashing when Git LFS model binaries are unfetched stubs (`lfs: false`). | Verified by `ModelRegistry` stub handling & `test_streamlit_apptest_graceful_degradation_without_models`. |
| **NFR-03** | **Security & Safety** | Strict input IP validation (prevent command injection), dry-run default safety lock, SHA-256 `MANIFEST.json` verification on load. | Verified in `tests/test_response_and_threat.py` and `tests/test_repo_and_edge_cases.py`. |
| **NFR-04** | **Reproducibility & Configurability** | Global random seeds (`42`), deterministic splits, zero hardcoded absolute machine paths (`sanitize_machine_paths`), YAML + Pydantic validation. | Tested in `test_no_absolute_machine_paths_in_artifacts_and_sanitizer`. |
| **NFR-05** | **Maintainability & CI** | Clean modular architecture passing `ruff check`, `ruff format --check`, `scripts/check_readme_numbers.py`, and `pytest` on every PR/push. | Enforced by `.github/workflows/ci.yml`. |

---

## 4. System Analysis & Design

### 4.1 Problem Statement, Objectives & Software Architecture

#### Problem Statement
Enterprise and campus networks generate millions of bidirectional flows daily where benign traffic exceeds `80%` of total volume and attack types range from high-volume floods (`DoS Hulk`, `DDoS`) to ultra-rare intrusions (`Heartbleed`, `Infiltration`, `Bot`, `Web Attack`). Conventional rule-based IDS engines cannot generalize to mutated or unseen traffic, while off-the-shelf ML notebooks suffer from train-test scaling leakage, random-split burst memorization, uncalibrated confidence scores, opaque black-box alerts, and unsafe firewall scripts. **SMART IDS v3** solves these gaps via a layered, production-structured hybrid pipeline.

#### Layered Modular Software Architecture
SMART IDS v3 uses a **Layered Pipeline + Presentation Separation Architecture**:
- **Configuration & Reproducibility Layer:** `configs/config.yaml`, `configs/model_config.yaml`, Pydantic schemas (`src/config.py`), `src/utils/` (`reproducibility.py`, `model_registry.py`, `logging.py`).
- **Data Engineering Layer:** `src/data/` (`loader.py`, `cleaner.py`, `feature_engineering.py`, `preprocessing.py`).
- **Model & Training Layer:** `src/models/` (`xgboost_model.py`, `mlp.py`, `cnn.py`, `autoencoder.py`, `ensemble.py`) and `src/training/` (`trainer.py`, `optimization.py`, `callbacks.py`).
- **Evaluation & Explainability Layer:** `src/evaluation/` (`metrics.py`, `protocols.py`, `benchmarking.py`, `visualizations.py`, `report_writer.py`) and `src/explainability/shap_explainer.py`.
- **Detection & Active Response Services:** `src/detection/` (`inference.py`, `anomaly_detection.py`, `threat_scoring.py`) and `src/response/response_engine.py`.
- **Presentation Layer (SOC UI & CLI):** `app.py` + `dashboard/` (`components/`, `pages/`, `styles/`, `data_access.py`) and `scripts/` (`train.py`, `evaluate.py`, `download_models.py`, `export_onnx.py`, `generate_test_report.py`, `check_readme_numbers.py`).

#### Use Case Diagram & Descriptions

```mermaid
flowchart LR
    Analyst(["SOC Analyst"])
    MLEng(["ML / Security Engineer"])
    Admin(["Network Administrator"])

    UC1(["UC1: Ingest & Preprocess CICIDS2017"])
    UC2(["UC2: Train Multi-Modal Models & Profiles"])
    UC3(["UC3: Run Multi-Protocol Drift Evaluation"])
    UC4(["UC4: Triage Detection Log & Analytics"])
    UC5(["UC5: Score Single Flow or Batch CSV"])
    UC6(["UC6: Inspect SHAP Feature Attributions"])
    UC7(["UC7: Preview Dry-Run Firewall Mitigation"])

    MLEng --> UC1
    MLEng --> UC2
    MLEng --> UC3
    Analyst --> UC4
    Analyst --> UC5
    Analyst --> UC6
    Analyst --> UC7
    Admin --> UC7
```

| Use Case | Primary Actor | Preconditions | Main Flow Summary | Postcondition |
|---|---|---|---|---|
| **UC1: Preprocess** | ML Engineer | Raw CSVs in `data/raw/` (or synthetic mode) | Load, strip/clean, deduplicate, split (`random`/`time_block`/`by_day`), fit train transformers, SMOTE train only, verify `0` leakage. | Saves `preprocessed_splits.npz`, transformers, `preprocessing_audit.json`. |
| **UC2: Train & Refit** | ML Engineer | `preprocessed_splits.npz` prepared | Per-model imbalance selection (`MLP`, `CNN`, `XGBoost`), Optuna CV-std gate, benign-only AE/baselines, validation calibration/stacking, dual XGBoost profiles (`class_weight`/`none`). | Saves checkpoints, `model_metadata.json`, `MANIFEST.json`. |
| **UC3: Evaluate** | ML Engineer | Validated artifacts in `models/` | Benchmark `random`, `time_block`, `by_day`, LOO, ablation, 5-fold CV, `200k`/`500k` sensitivity, SHAP, and latency. | Writes `evaluation_summary.json`, CSV, MD reports & PNG figures. |
| **UC4–UC6: SOC Triage & Predict** | SOC Analyst | Streamlit running (`streamlit run app.py`) | Inspect Overview KPIs/charts, filter events by Threat Level, score flow/CSV via `UnifiedDetectionEngine`, view interactive ROC/PR/CM & SHAP drivers. | Returns `FlowPrediction` + Plotly diagnostics. |
| **UC7: Mitigate** | SOC Analyst / Admin | Threat alert triggered or manual input | Map confidence & anomaly ratio to 4-tier action, validate public IP via `ipaddress`, record audit entry, generate dry-run OS commands. | Appends `ids_response_log.txt` & `incident_history.json`. |

---

### 4.2 Data Modeling, Artifact Storage & Logical/Physical Schema (ERD)

SMART IDS v3 uses **file-backed structured storage** (CSV/NPZ/JSON/Joblib/Keras/XGBoost JSON with SHA-256 integrity manifest) rather than an external RDBMS, ensuring zero-setup portability across local workstations, Docker containers, and CI runners.

```mermaid
erDiagram
    RAW_CICIDS2017_FLOW {
        string Destination_Port
        float Flow_Duration
        float Total_Fwd_Packets
        float Flow_Bytes_Per_Sec
        string Label_13_Canonical
        datetime Optional_TrafficLabelling_Timestamp
    }
    PREPROCESSED_SPLIT {
        string split_strategy
        ndarray X_train_scaled_138190x77
        ndarray X_val_scaled_24112x77
        ndarray X_test_scaled_28324x77
        float anomaly_threshold_p95
        bool strict_leakage_passed
    }
    MODEL_MANIFEST_ARTIFACT {
        string artifact_name PK
        string sha256_digest
        int size_bytes
        string model_family
        string active_profile
    }
    FLOW_PREDICTION_EVENT {
        datetime timestamp
        string src_ip
        int dst_port
        string predicted_class
        float confidence_score
        float anomaly_score
        bool is_anomaly
        string threat_level
        string selected_model
    }
    INCIDENT_AUDIT_LOG {
        string event_timestamp
        string src_ip FK
        string attack_class
        string threat_level
        string action
        bool blocked_simulated
        string execution_status
        string linux_iptables_preview
    }

    RAW_CICIDS2017_FLOW ||--|| PREPROCESSED_SPLIT : "cleaned & split-isolated"
    PREPROCESSED_SPLIT ||--|{ MODEL_MANIFEST_ARTIFACT : "trains & calibrates"
    MODEL_MANIFEST_ARTIFACT ||--o{ FLOW_PREDICTION_EVENT : "infers & explains"
    FLOW_PREDICTION_EVENT ||--o| INCIDENT_AUDIT_LOG : "triggers dry-run response"
```

#### Physical Storage & Schema Specification

| Storage Entity | Path / Format | Schema & Normalization Notes |
|---|---|---|
| **Preprocessed Splits** | `data/processed/preprocessed_splits.npz` (`NumPy` compressed) + `test_metadata.csv` | `float32` scaled feature matrices (`77` columns) + `int64` canonical class indices (`0–12`), strictly separated (`train` / `val` / `test`) with separate precomputed `X_train_sm` / `y_train_sm`. |
| **Feature & Class Encoders** | `models/feature_names.json`, `models/label_encoder.pkl`, `scaler.pkl`, `imputer.pkl`, `outlier_clipper.pkl` | Enforces exact feature column ordering (`SchemaValidationError` on missing columns) and canonical 13-class label mapping (`LabelEncoder`). |
| **Model Registry & Profiles** | `models/xgb_model.json` (`class_weight`), `models/xgb_model_none.json` (`none`), `best_mlp.keras`, `best_cnn.keras`, `best_autoencoder*.keras`, `best_vae.keras`, `calibrators.pkl`, `stacking_meta.pkl`, `anomaly_*.pkl` | Indexed by `models/model_metadata.json` and integrity-checked via `models/MANIFEST.json` (`19` SHA-256 digests). Large binaries are tracked by Git LFS (`.gitattributes`). |
| **Evaluation & XAI Store** | `reports/evaluation_summary.json`, `reports/model_comparison.csv`, `artifacts/training_diagnostics.json`, `artifacts/shap_summary.json` | Canonical single source of truth for all metrics, CIs, drift statistics, and SHAP rankings. |
| **Incident Audit Store** | `artifacts/ids_response_log.txt` (append-only text), `artifacts/incident_history.json` | Persists sanitized IP, attack class, confidence, threat tier, action (`LOG`/`ALERT`/`RATE_LIMIT`/`BLOCK`), and `NOT EXECUTED (dry-run)` command previews. |

---

### 4.3 Data Flow & System Behavior Diagrams

#### Context-Level & Level-1 Data Flow Diagram (DFD)

```mermaid
flowchart TB
    EXT_DATA[("CICIDS2017 Raw CSVs /\nUploaded SOC Flow CSV")]
    EXT_USER(["SOC Analyst / ML Engineer"])

    P1["1.0 Clean, Align &\nLeak-Free Preprocess"]
    P2["2.0 Train & Calibrate\nModels (Profiles)"]
    P3["3.0 Unified Inference\n& Anomaly Detection"]
    P4["4.0 SHAP Attribution\n& Threat Scoring"]
    P5["5.0 Dry-Run Active\nResponse & Audit"]

    DS_SPLITS[("D1: preprocessed_splits.npz")]
    DS_MODELS[("D2: models/ & MANIFEST.json")]
    DS_REPORTS[("D3: reports/ & artifacts/")]
    DS_AUDIT[("D4: ids_response_log.txt")]

    EXT_DATA --> P1
    P1 --> DS_SPLITS
    DS_SPLITS --> P2
    P2 --> DS_MODELS
    EXT_DATA --> P3
    DS_MODELS --> P3
    P3 --> P4
    DS_MODELS --> P4
    P4 --> P5
    P5 --> DS_AUDIT
    P4 --> DS_REPORTS
    DS_REPORTS --> EXT_USER
    P5 --> EXT_USER
```

#### Sequence Diagram (Live Prediction, Explanation & Response)

```mermaid
sequenceDiagram
    actor Analyst as SOC Analyst
    participant UI as Streamlit Dashboard (app.py)
    participant Eng as UnifiedDetectionEngine
    participant Pre as Imputer/Clipper/Scaler
    participant Sup as XGBoost / MLP / CNN
    participant AE as AnomalyDetector (MSE)
    participant SHAP as TreeExplainer
    participant Resp as ActiveResponseEngine

    Analyst->>UI: Submit single flow or CSV batch
    UI->>Eng: predict_batch(raw_df, model_choice, anomaly_threshold)
    Eng->>Pre: align_feature_schema -> impute -> clip -> scale
    Pre-->>Eng: X_scaled (N x 77)
    Eng->>Sup: _predict_supervised_proba(X_scaled) + TemperatureScaler
    Eng->>AE: score(X_scaled) vs benign P95 threshold
    Sup-->>Eng: Calibrated class probabilities
    AE-->>Eng: reconstruction MSE + is_anomaly flag
    Eng->>Eng: HybridEnsembleEngine.decide() + get_threat_level()
    Eng->>SHAP: explain_single_sample() (for single flow)
    SHAP-->>Eng: Top contributing features
    Eng->>Resp: apply_active_response(src_ip, class, conf, dry_run=True)
    Resp-->>Eng: Decision + non-executed firewall preview
    Eng-->>UI: FlowPrediction + alert banner + interactive charts
```

#### Activity Diagram (End-to-End Training & Evaluation Lifecycle)

```mermaid
flowchart TD
    S(["Start Pipeline"]) --> A["Load Configs (config.yaml, model_config.yaml)"]
    A --> B["Ingest CICIDS2017 CSVs & Clean Rows"]
    B --> C["Split Before Fitting (Train / Val / Test)"]
    C --> D["Fit Imputer, 5-Sigma Clipper & Scaler on Train Only"]
    D --> E["Post-Clipping Cross-Split Dedup & Leakage Check"]
    E --> F["Per-Model Imbalance Selection (MLP, CNN, XGBoost)"]
    F --> G["Train Neural Baselines + Bounded Loss Trials"]
    G --> H["Train XGBoost Profiles (class_weight + none) + Optuna CV Gate"]
    H --> I["Train Benign-Only Autoencoder, VAE, Deep AE & Baselines"]
    I --> J["Refit Calibrators & Stacking on Validation Only"]
    J --> K["Run Multi-Protocol Eval (random, time_block, by_day, CV, Ablation)"]
    K --> L["Write evaluation_summary.json, CSV, MD Reports & MANIFEST.json"]
    L --> Z(["End"])
```

#### State Diagram (Flow Triage & Active Response State Machine)

```mermaid
stateDiagram-v2
    [*] --> RawFlow : Flow Submitted
    RawFlow --> Validated : Schema Aligned & Scaled
    RawFlow --> Rejected : Missing Feature Column (SchemaValidationError)
    Validated --> BenignLogged : BENIGN & MSE <= Threshold (Low / LOG)
    Validated --> AnomalousAlert : Attack OR MSE > Threshold
    AnomalousAlert --> TierLow : Conf < Floor (LOG)
    AnomalousAlert --> TierMedium : 0.40 <= Conf < 0.70 (ALERT)
    AnomalousAlert --> TierHigh : 0.70 <= Conf < 0.90 (RATE_LIMIT)
    AnomalousAlert --> TierCritical : Conf >= 0.90 OR Severe Anomaly (BLOCK)
    TierCritical --> ProtectedSkipped : Invalid or Private/Loopback IP
    TierCritical --> DryRunBlocked : Valid Routable IP (DRY-RUN Preview Logged)
    BenignLogged --> [*]
    TierLow --> [*]
    TierMedium --> [*]
    TierHigh --> [*]
    ProtectedSkipped --> [*]
    DryRunBlocked --> [*]
```

#### Class Diagram (Core Modules & Relationships)

```mermaid
classDiagram
    class AppConfig {
        +ProjectConfig project
        +DataConfig data
        +DeploymentConfig deployment
        +EvaluationConfig evaluation
        +ResponseConfig response
        +SecurityConfig security
    }
    class ModelRegistry {
        +Path models_dir
        +str xgboost_profile
        +load_all(load_keras, xgboost_profile) LoadedArtifacts
        +save_artifact_manifest() Path
        +verify_artifact_file(path) bool
    }
    class LoadedArtifacts {
        +dict models
        +dict calibrators
        +StackingMetaLearner stacker
        +dict anomaly_baselines
        +str active_xgboost_profile
        +list lfs_pointers
    }
    class UnifiedDetectionEngine {
        +LoadedArtifacts artifacts
        +HybridEnsembleEngine ensemble
        +AnomalyDetector anomaly_detector
        +ActiveResponseEngine response_engine
        +predict_batch(df, model_choice) tuple
    }
    class HybridEnsembleEngine {
        +decide(model_probas, anomaly_scores, threshold) EnsembleDecision
    }
    class ActiveResponseEngine {
        +bool dry_run
        +int rate_limit_pps
        +apply_active_response(src_ip, attack_class, confidence) dict
        +unblock_ip(ip) bool
    }

    ModelRegistry --> LoadedArtifacts : produces
    AppConfig --> ModelRegistry : configures
    UnifiedDetectionEngine o-- LoadedArtifacts : uses
    UnifiedDetectionEngine o-- HybridEnsembleEngine : delegates fusion
    UnifiedDetectionEngine o-- ActiveResponseEngine : triggers response
```

---

### 4.4 UI/UX Design & Prototyping

#### Dashboard Wireframe & 6-Tab Architecture (`app.py`)

```text
+---------------------------------------------------------------------------------------------------+
|  [Sidebar: Smart IDS v3 Control]     |  SMART IDS v3  Security Dashboard (Header Banner)          |
|  - Dry-Run Safety Toggle (ON)        |  [Mode Badge: CICIDS2017 Benchmark / Synthetic / LFS Warn] |
|  - Active Detection Model            +------------------------------------------------------------+
|  - Actionable Confidence Floor       | Tabs: [Overview] [Dataset Explorer] [Model Performance]    |
|  - AE Anomaly Threshold (MSE)        |       [Predict Flow] [Explainability] [Active Response]    |
|  - Feed: Test Split / CSV / Demo     +------------------------------------------------------------+
|  - Auto-Refresh (5s) Toggle          | KPI Cards (6): Total Flows | Benign | Attacks | Critical   |
|  - Loaded Models & Schema Status     |                Zero-Day Anomalies | Model Artifacts Online  |
|                                      +------------------------------------------------------------+
|                                      | Overview Sub-Tabs:                                         |
|                                      |  [Detection Log]  -> Threat/Class/Conf filters + CSV Export|
|                                      |  [Analytics]      -> Donuts, Timeline, Hist, Model Conf Bar|
|                                      |  [Threat Map]     -> Top IPs, Top Ports, AttackxPort Heat  |
+---------------------------------------------------------------------------------------------------+
```

#### UI/UX Guidelines Implemented
- **SOC Dark Palette (`dashboard/styles/theme.py`):** Deep slate/navy backdrop (`#0e1117` to `#0f172a`), gradient KPI cards (`#1a1d2e → #16213e`, `#2a2d3e` border), `#3b82f6` left-accented `.section-header` dividers, and Inter + JetBrains Mono typography.
- **Severity & Accessibility Cues:** Semantic color + emoji + text tier badges (`🟢 Low`, `🟡 Medium`, `🟠 High`, `🔴 Critical` with CSS pulse animation), `html.escape` XSS protection on rendered dynamic fields, and PyArrow-safe `"N/A"` formatting (`_display_df_with_na`) for unmeasured metrics.
- **Interactive Analytics:** `Overview -> Analytics` and `Model Performance` use interactive **Plotly** charts (zoom, hover tooltips, clickable legend isolation, model selectors for Normalized Confusion Matrices, One-vs-Rest ROC curves, Precision-Recall curves, and Autoencoder threshold sweep/log10 MSE separation), gracefully degrading to summary bar charts when LFS binaries are unfetched stubs.
- **Filter Ergonomics:** `Filter Threat Level` defaults to unselected (`[]`) to display the full log table immediately and filters dynamically when specific threat tiers are selected.

---

### 4.5 System Deployment & Integration

#### Technology Stack

| Layer | Technology / Library | Version | Role |
|---|---|---|---|
| **Core Runtime** | Python | `3.13.12` | Application & ML pipeline runtime |
| **Gradient Boosting** | XGBoost (`CUDA` / `CPU hist`) | `3.4.1` | Primary multi-class classifier (`class_weight` & `none` profiles) |
| **Deep Learning** | TensorFlow / Keras | `2.21.0` / `3.15.1` | `MLP`, `1D-CNN`, `Autoencoder`, `Deep AE`, `VAE` |
| **Tabular ML & Stats** | Scikit-learn, SciPy, Imbalanced-learn | `1.9.1`, —, `0.14.2` | Preprocessing, SMOTE, `Isolation Forest`, `One-Class SVM`, `LOF`, calibration |
| **Optimization & XAI** | Optuna, SHAP | `5.1.0`, `0.54.1` | TPE hyperparameter search, `TreeExplainer`, `GradientExplainer`, `KernelExplainer` |
| **Data & Serialization** | Pandas, NumPy, PyArrow, Joblib, Pydantic, PyYAML | `3.1.1`, `2.5.5`, `26.0.1`, `1.6.0`, `2.14.3`, `6.0.3` | Feature engineering, NPZ/JSON/PKL persistence, schema validation |
| **Dashboard & Visuals** | Streamlit, Plotly, Matplotlib, Seaborn | `1.67.0`, `7.1.0`, `3.11.2`, `0.13.2` | 6-tab interactive SOC web UI & publication figures |
| **QA, Containers & CI** | pytest, Ruff, Docker, Git LFS, GitHub Actions | `9.2.0`, `0.17.5` | Automated testing, formatting, containerized deployment |

#### Component & Deployment Diagrams

```mermaid
flowchart LR
    subgraph CLI["Offline CLI & Scripts"]
        TR["scripts/train.py"]
        EV["scripts/evaluate.py"]
        DL["scripts/download_models.py"]
    end

    subgraph Core["src/ Domain Packages"]
        DATA["src/data"]
        MOD["src/models + training"]
        DET["src/detection + explainability + response"]
        REG["src/utils/model_registry"]
    end

    subgraph UI["Streamlit Container (Port 8501)"]
        APP["app.py + dashboard/"]
    end

    TR --> DATA & MOD --> REG
    EV --> DATA & DET & REG
    DL --> REG
    APP --> DET & REG
```

```mermaid
flowchart TB
    DEV["Developer Workstation / GPU Host\n(Windows/Linux + CUDA RTX 3050)"] -->|git push| GH["GitHub Repo + Git LFS\n(nhahub/NHA-5-211)"]
    GH -->|lfs: false| CI["GitHub Actions Runner\n(ubuntu-latest: ruff + pytest stub mode)"]
    GH -->|workflow_dispatch lfs: true| SMOKE["GitHub Actions LFS Smoke Job"]
    GH -->|git lfs pull or HTTP release| DOCKER["Docker Container\n(python:3.13-slim, port 8501, HEALTHCHECK)"]
    DOCKER --> BROWSER(["SOC Analyst Browser\nhttp://localhost:8501"])
```

---

### 4.6 Additional Deliverables Verification

- **Inference API Contract:** Rather than exposing an unauthenticated HTTP REST service, SMART IDS v3 provides a typed Python service API via [`UnifiedDetectionEngine.predict_batch`](../src/detection/inference.py) returning structured `FlowPrediction` objects and schema-validated DataFrames.
- **Testing & Validation Plan:** Automated unit, integration, regression, Streamlit `AppTest` smoke, and Git LFS stub-simulation checks (`51` tests across `5` modules; full details in Section 6).
- **Deployment Strategy:** Local `.venv` execution (`streamlit run app.py`) and reproducible containerization (`Dockerfile` with `ARG REQUIRE_MODELS=false`, healthcheck on `/_stcore/health`, and `scripts/download_models.py` fallback when Git LFS bandwidth is constrained).

---

## 5. Implementation (Source Code & Execution)

### 5.1 Source Code Structure & Engineering Standards

```text
IDS_Final/
├── app.py                        # 6-tab Streamlit SOC Dashboard entry point
├── configs/
│   ├── config.yaml               # Paths, data splits, deployment profile, eval, response & dashboard config
│   └── model_config.yaml         # MLP, 1D-CNN, Autoencoder, XGBoost, Optuna, and Ensemble hyperparameters
├── src/
│   ├── config.py                 # Pydantic-validated AppConfig & ModelConfig + sanitize_machine_paths
│   ├── data/                     # loader.py, cleaner.py, feature_engineering.py, preprocessing.py
│   ├── models/                   # xgboost_model.py, mlp.py, cnn.py, autoencoder.py, ensemble.py
│   ├── training/                 # trainer.py, optimization.py, callbacks.py
│   ├── detection/                # inference.py, anomaly_detection.py, threat_scoring.py
│   ├── explainability/           # shap_explainer.py (Tree/Gradient/KernelExplainer + waterfall)
│   ├── response/                 # response_engine.py (ipaddress validation, dry-run firewall previews)
│   ├── evaluation/               # metrics.py, protocols.py, benchmarking.py, visualizations.py, report_writer.py
│   └── utils/                    # model_registry.py (LFS stub detection + SHA-256 MANIFEST), reproducibility.py, logging.py
├── dashboard/
│   ├── data_access.py            # Cached artifact/report loaders & diagnostic ROC/PR payload builder
│   ├── components/               # cards.py, charts.py (interactive Plotly visuals), sidebar.py
│   ├── pages/                    # overview.py, dataset_explorer.py, model_performance.py, predict_flow.py, explainability.py, active_response.py
│   └── styles/theme.py           # Dark SOC theme CSS
├── scripts/                      # train.py, evaluate.py, download_models.py, export_onnx.py, generate_test_report.py, check_readme_numbers.py
├── tests/                        # 5 pytest modules (51 automated tests)
├── docs/                         # Technical & DEPI documentation deliverables
├── reports/                      # evaluation_summary.json, model_comparison.{csv,md}, experimental_results.md, test_report.md, figures/
├── models/                       # Trained binaries (Git LFS), model_metadata.json, MANIFEST.json
├── Dockerfile & .github/workflows/ci.yml
└── requirements.txt
```

- **Coding Standards & Reusability:** Enforced via **Ruff `0.17.5`** (`line-length` / lint rules including bugbear, simplify, import sorting) and type annotations (`from __future__ import annotations`).
- **Security & Error Handling:** Explicit `SchemaValidationError` on missing columns, `FileNotFoundError` when an active profile binary is missing, `ipaddress` guard against command injection, and zero absolute Windows/home paths inside serialized JSON reports (`sanitize_machine_paths`).

### 5.2 Version Control & CI/CD Collaboration
- **Repository:** Hosted on GitHub at [`https://github.com/nhahub/NHA-5-211`](https://github.com/nhahub/NHA-5-211).
- **Branching & Commit Discipline:** Structured feature-branch workflow (`timestamp-eval`, `xgb-profiles`, merged cleanly into `main`) with one scoped, verified commit per implementation phase (`Phase 1`–`Phase 5`) after passing `ruff check`, `ruff format --check`, and `pytest`.
- **Automated CI (`.github/workflows/ci.yml`):**
  - `lint-and-test` runs on every `push` and `pull_request` to `main` on `ubuntu-latest` (`Python 3.13`, `lfs: false`): runs `ruff check src dashboard scripts tests app.py`, `ruff format --check src dashboard scripts tests app.py`, and `pytest tests/ -v --tb=short`.
  - `lfs-artifact-smoke` runs on `workflow_dispatch` with `lfs: true` to verify real binary loading and XGBoost inference smoke end-to-end.

### 5.3 Deployment & Execution Guide

#### System Requirements
- **Software:** Python `3.13` (`uv` or `venv`), Git + Git LFS (for pre-trained binaries), Docker Desktop (optional).
- **Hardware:** Multi-core x86_64 CPU, `≥ 16 GB` RAM recommended when preprocessing the full `2,830,743`-row CICIDS2017 corpus (`200k` default sample works comfortably in standard laptops); optional NVIDIA CUDA GPU accelerates XGBoost natively on Windows/Linux.

#### Local Setup & Execution (PowerShell / Bash)

```powershell
# 1. Create virtual environment and install pinned dependencies
uv venv --python 3.13 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt

# 2. Pull Git LFS model binaries (or train locally below)
git lfs install
git lfs pull

# 3. Optional: place the 8 CICIDS2017 CSVs in data/raw/ (omit for synthetic demo mode)
.venv\Scripts\python.exe scripts/train.py --run-eval

# Optional fast commands:
.venv\Scripts\python.exe scripts/train.py --only-xgboost --profiles none,class_weight
.venv\Scripts\python.exe scripts/evaluate.py --time-block-only

# 4. Launch the interactive SOC Dashboard
.venv\Scripts\streamlit.exe run app.py
```

#### Docker Deployment
```bash
git lfs install && git lfs pull   # Or: python scripts/download_models.py --repo nhahub/NHA-5-211 --tag models-v3
docker build -t smart-ids-v3 .    # Add --build-arg REQUIRE_MODELS=true to fail build if LFS stubs remain
docker run --rm -p 8501:8501 smart-ids-v3
```

---

## 6. Testing & Quality Assurance

### 6.1 Test Plan & Case Matrix (`51` Automated Tests)

| Test Module | Count | Key Verified Scenarios & Expected Outcomes |
|---|---:|---|
| [`tests/test_dashboard_components.py`](../tests/test_dashboard_components.py) | 4 | Charts & threat badges render cleanly (`plot_model_confidence_bar`, interactive CM/ROC/PR/AE charts); `filter_detection_logs` shows all rows when threat filter is empty and filters when populated; `AppTest` smoke passes with existing artifacts (6 top tabs, no `System Settings`) and degrades gracefully in LFS stub mode. |
| [`tests/test_data_pipeline.py`](../tests/test_data_pipeline.py) | 10 | CSV auto-discovery & header trimming; `±Inf`/NaN cleaning & Web Attack mojibake normalization; `SchemaValidationError`; zero-leakage preprocessing & dynamic SMOTE `k`; post-clipping deduplication; `by_day` & feature dropping; SMOTE cap; chronological `time_block` Timestamp ordering (`align_real_timestamps`) & missing-dir fallback; sample-size & label-correction hooks. |
| [`tests/test_models_and_inference.py`](../tests/test_models_and_inference.py) | 18 | Build/train/save/reload/infer for all 4 core models; hybrid zero-day override; `by_day` & feature ablation row parity; bootstrap 95% CIs & 5-fold CV; `float64` `TemperatureScaler` precision; Optuna CV-std gating & `StackingMetaLearner`; classical anomaly baselines; paired bootstrap conclusion accuracy; per-model imbalance selection & epoch capping; pooled OOF Wilson CIs & `F1_Macro_Reliable`; KS drift analysis; Deep AE/VAE & LOO fusion; validation-only `time_block` XGBoost profile selection; validation-only downstream refit keeping MLP/CNN calibrators untouched. |
| [`tests/test_repo_and_edge_cases.py`](../tests/test_repo_and_edge_cases.py) | 14 | Partial/corrupt registry handling; schema reordering & batch CSV scoring; split error paths; latency benchmark & ONNX script; port-only ablation parity; test report parser; `MANIFEST.json` SHA-256 verification; download fallback; real LFS binary smoke (`test_real_lfs_artifact_smoke`); 15-stub graceful degradation; zero machine paths; optional data check; README/report metric sync (`check_readme_numbers.py`); `DeploymentConfig` & `--only-xgboost` dual profiles. |
| [`tests/test_response_and_threat.py`](../tests/test_response_and_threat.py) | 5 | Threat tier boundary classification & Benign safety override; IP validation preventing command injection; dry-run idempotency & audit log persistence; local XGBoost SHAP explanation; cross-OS firewall command previews & protected IP range guards. |

### 6.2 Automated Verification Results

- **Latest Static Analysis & Suite Run (post-dashboard interactive update, `2026-12-03`):**
  - `.venv\Scripts\python.exe -m ruff check src dashboard scripts tests app.py` → **`All checks passed!`**
  - `.venv\Scripts\python.exe -m ruff format --check src dashboard scripts tests app.py` → **`67 files already formatted`**
  - `.venv\Scripts\python.exe scripts/check_readme_numbers.py` → **`PASSED`**
  - `.venv\Scripts\python.exe -m pytest tests/ -q --tb=short` → **`51 passed in 159.18s`** (`0 failed, 0 skipped`)
- **Full Dual-Mode Verification Record ([`reports/test_report.md`](../reports/test_report.md), generated `2026-11-21` by `scripts/generate_test_report.py`):**

| Verification Mode | Collected | Passed | Failed | Error | Skipped | Duration | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| **Full Artifacts (Local Binaries)** | 51 | 51 | 0 | 0 | 0 | 912.90 s | **PASSED** |
| **LFS Pointer Stubs (`lfs: false` CI mirror, 15 stubs)** | 51 | 50 | 0 | 0 | 1 (`test_real_lfs_artifact_smoke`) | 835.81 s | **PASSED** |

### 6.3 Summary of Benchmark Results (Genuine CICIDS2017 Run)

| Protocol / Model | Imbalance Strategy | `F1_Macro` (`95%` CI) | `F1_Macro_Reliable` | Notes & Honest Caveats |
|---|---|---:|---:|---|
| **`random` — XGBoost (Active Default)** | `class_weight` | **`0.9661`** `[0.9310, 0.9829]` | **`0.9931`** | Accuracy `0.9986`, ROC-AUC `0.9995`, `155,163.3` flows/s batch. |
| **`random` — 1D-CNN (Baseline)** | `smote` | `0.8447` `[0.7649, 0.8819]` | `0.9562` | Accuracy `0.9904`, train duration `859.55 s`. |
| **`random` — MLP (Baseline)** | `smote` | `0.7934` `[0.7544, 0.8176]` | `0.9286` | Accuracy `0.9766`; lifted from `0.6728` after per-model SMOTE selection. |
| **`random` — Autoencoder (Best Unsupervised)** | `benign_only` | `0.6926` `[0.6820, 0.7020]` | N/A | Binary novelty; ROC-AUC `0.8676`, FPR `0.0522` at P95 (`0.0238`). |
| **`time_block` — XGBoost (`class_weight` vs `none`)** | `class_weight` / `none` | **`0.8646`** vs `0.7571` | `0.9240` | Real `Timestamp` (`99.99%`); Benign FPR `0.0144` vs `0.0002`, focus recall `0.7968` vs `0.4547`; `Bot` recall `0.000` (`KS = 1.0`). |
| **`by_day` — Open-Set Binary (`1 - P_Benign`)** | `class_weight` | Binary `F1 = 0.4407` | N/A | Detects `28.29%` of unseen Thu–Fri attacks (`FPR = 0.0004`, precision `0.9970`). |

### 6.4 Bug Reports & Engineering Resolutions

| Bug / Weakness Identified | Root Cause | Fix & Verification |
|---|---|---|
| **Cross-split feature collisions after outlier clipping** | Equalizing extreme values at `5-sigma` caused previously distinct rows in train/val/test to collapse onto identical feature vectors. | Added deterministic post-clipping/post-scaling deduplication removing cross-split overlaps (`642` rows removed on `random`), verified by `strict_leakage_check`. |
| **`TemperatureScaler` float32 gradient underflow** | Fitting `minimize_scalar` on `float32` neural probabilities failed finite-difference optimization. | Cast probabilities strictly to `float64` in `TemperatureScaler._to_logits`, verified in `test_temperature_scaler_handles_float32_overconfidence`. |
| **Shared imbalance strategy hurt neural baselines** | Selecting `'none'` globally via XGBoost dropped `MLP` Macro-F1 to `0.6728` (`Bot = 0`). | Implemented independent per-model `{none, class_weight, smote}` validation selection (`MLP` & `1D-CNN` -> `smote`, lifting `MLP` to `0.7934`). |
| **Chronological `time_block` defaulted to XGBoost `'none'`** | Random-split validation favored `'none'` (`0.9518` vs `0.9446`), missing drifted attacks under real time order. | Built validation-only `time_block` profile selection choosing `class_weight` (`0.8754` vs `0.8534`) while shipping both profiles under Git LFS. |
| **GitHub Actions CI crashed on `lfs: false` stubs** | `ModelRegistry` and dashboard `AppTest` failed when ~130-byte LFS pointers existed in CI checkouts. | Implemented `is_git_lfs_pointer` graceful degradation across registry, inference & dashboard, verified with 15-stub CI mirror tests (`50 passed, 1 skipped`). |

---

## 7. Final Presentation & Reports

### 7.1 End-User & SOC Analyst Manual

1. **Launch the Application:** Run `.venv\Scripts\streamlit.exe run app.py` (or `docker run --rm -p 8501:8501 smart-ids-v3`) and open `http://localhost:8501`.
2. **Configure Left Sidebar:**
   - Verify **Dry-Run Safety Mode** is `ON` (academic lock).
   - Select **Active Detection Model** (`Hybrid Ensemble`, `XGBoost`, `MLP`, `CNN`, or `Autoencoder`).
   - Adjust **Actionable Confidence Floor** (default `0.40`) and **Autoencoder Anomaly Threshold (MSE)** (`0.0238` calibrated 95th percentile).
   - Choose **Overview Data Feed**: `Test Evaluation Split` (real evaluated flows), `Upload Flow CSV` (custom CICFlowMeter CSV), or `Demo Telemetry (Synthetic)`.
   - Optionally toggle **Auto-Refresh (5s)** for live kiosk/demo presentation.
3. **Tab 1 — `🏠 Overview`:** Inspect top KPI cards, switch between `📋 Detection Log` (leave **Filter Threat Level** empty to see all events, or pick tiers to filter; download filtered CSV), `📊 Analytics` (Class/Tier donuts, timeline, histogram, Model Confidence bar chart), and `🗺️ Threat Map` (Top Attacking IPs, Destination Ports, Attack × Port Heatmap).
4. **Tab 2 — `📊 Dataset Explorer`:** Inspect raw vs. synthetic corpus sample shapes, class distribution, and missingness audits.
5. **Tab 3 — `📈 Model Performance`:** Inspect benchmark tables, XGBoost deployment profile selection (`class_weight` vs `none`), convergence curves, `time_block` & `by_day` drift comparisons, and **Interactive Confusion Matrices, ROC Curves, Precision-Recall Curves & Autoencoder Threshold Diagnostics**.
6. **Tab 4 — `🔮 Predict Flow`:** Use **Single Flow Inference** (with presets for HTTP Flood, PortScan, or SSH Brute-Force) or **Batch CSV Prediction**; inspect predicted class, confidence, zero-day AE MSE, mitigation alert panel, per-class probabilities, and local SHAP attribution bar chart.
7. **Tab 5 — `🧠 Explainability`:** Compare XGBoost `TreeExplainer` vs. MLP `GradientExplainer`/`KernelExplainer` top features and run single-flow interactive SHAP waterfall explanations.
8. **Tab 6 — `🛡️ Active Response`:** Test manual IP/tier simulations (try `127.0.0.1` or `INVALID_IP` to verify protected-range & injection guards), batch-process critical alerts, view non-executed OS firewall previews, and export incident history as JSON or CSV.

### 7.2 Technical Documentation Index
- **System Architecture & Pipeline Diagrams:** [`docs/architecture.md`](architecture.md)
- **Dataset & Zero-Leakage Methodology:** [`docs/dataset_and_methodology.md`](dataset_and_methodology.md)
- **Hyperparameters & Configuration Reference:** [`docs/model_configuration.md`](model_configuration.md)
- **Full Benchmark Tables (`random`, `time_block`, `by_day`, CV, Sensitivity):** [`docs/results_details.md`](results_details.md)
- **Methodological Caveats, Limitations & Trust Boundaries:** [`docs/evaluation_caveats.md`](evaluation_caveats.md)
- **Optional Local Corpora (`TrafficLabelling` & Engelen Labels):** [`docs/optional_data.md`](optional_data.md)
- **Auto-Generated Evaluation Report & Test Matrix:** [`reports/model_comparison_report.md`](../reports/model_comparison_report.md) · [`reports/experimental_results.md`](../reports/experimental_results.md) · [`reports/test_report.md`](../reports/test_report.md)

### 7.3 Project Presentation Summary & Demo Status
- **Executive Presentation Summary:** Slides/deck should highlight: (1) CICIDS2017 leakage traps & our zero-leakage preprocessing solution; (2) per-model imbalance tuning & why `XGBoost` (`0.9661` `random`, `0.8646` `time_block`, `155k` flows/s) beats neural baselines; (3) time-aware deployment profile trade-off (`class_weight` vs. ultra-low-FPR `none`); (4) honest negative results (`Bot` temporal drift `KS = 1.0`, `by_day` `71.71%` unseen miss rate, supplementary Autoencoder role); and (5) live walkthrough of the 6-tab Streamlit SOC interface and dry-run Active Response Engine.
- **Video Demonstration:** *Optional — not yet recorded (`Streamlit` local interactive demo & CLI reproduction ready for live DEPI presentation on `4 Dec 2026`).*
