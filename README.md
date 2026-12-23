# Intelligent Feature Selection Expert System

A complete, modular Python and Streamlit **Feature Selection Expert System** combining rule-based reasoning (112 validated rules), forward and backward chaining inference, statistical analysis, leakage-free machine learning evaluation, and explainable recommendations.

## 1. Project Overview & Problem Statement
Selecting an appropriate feature-selection technique for tabular machine learning is non-trivial: filter methods are fast but ignore feature interactions and redundancy; wrapper methods optimize predictive performance directly but risk overfitting and combinatorial blowup on wide datasets; embedded methods integrate selection into training but impose specific scaling or task assumptions. Naive heuristics based solely on dataset size frequently fail when multicollinearity, class imbalance, missingness, negative values, or target leakage are present.

## 2. Objectives
- Automatically profile uploaded tabular datasets (CSV, Excel, Parquet) and classify the ML task (binary/multiclass/multilabel classification, regression, or unsupervised).
- Apply a structured, auditable rule-based knowledge base (112 rules across 7 domains) using both forward chaining and backward chaining.
- Rank 31 implemented feature-selection methods using a transparent, configurable 5-weight heuristic suitability score overridden by hard domain and computational constraints.
- Enforce strict data-leakage prevention (train/test splitting before fitting preprocessing and supervised feature selection, plus fold-isolated cross-validation).
- Provide explainable inference traces, optional Ollama Cloud plain-English narratives (`deepseek-v4.1-flash`, with full offline local fallback), automated tests, and multi-format report exports (CSV, JSON, HTML, PDF).

## 3. Features
- **31 Feature Selection Methods** across Filter (12), Wrapper (7), Embedded (8), and Unsupervised (4) categories, plus a clearly separated **PCA Dimensionality Diagnostic** (explicitly distinguished from feature selection).
- **112 Expert Rules** (`FS001`–`FS112`) stored in 7 modular JSON files with automated schema, range, uniqueness, and circular-dependency validation.
- **Dual Inference Engine**: Forward chaining with priority/specificity/confidence conflict resolution + Backward chaining with missing-fact inquiry generation.
- **Leakage Prevention**: Train-only fitting for imputation, One-Hot Encoding (never arbitrary ordinal encoding on nominal categories), scaling, and supervised feature selection; supports Stratified K-Fold, K-Fold, GroupKFold, and TimeSeriesSplit.
- **Interactive Streamlit Dashboard**: Executive Dashboard & Feature Rankings, Dataset Explorer, Recommendations & Explainability, Multi-Method Comparison, Knowledge Base Explorer, and Report Generator (CSV, JSON, HTML, PDF).
- **Zero-API-Key Operation**: Works completely offline without an API key; optional Ollama Cloud integration via `OLLAMA_API_KEY`.

## 4. System Architecture
```
feature_selection_expert_system/
├── app.py                          # Main Streamlit application & Expert System Wizard
├── requirements.txt                # Python dependencies (Linux & Windows)
├── README.md                       # Project documentation
├── RESEARCH_REPORT.md              # 18-section research report with real benchmarks
├── .env.example                    # Optional OLLAMA_API_KEY template
├── .gitignore
├── core/
│   ├── expert_system.py            # High-level orchestrator facade
│   ├── dataset_analyzer.py         # Profiling, redundancy, leakage detection, fact extraction
│   ├── validation.py               # File loading & structural/parameter validation
│   ├── knowledge_base.py           # JSON rule loader, schema validator, DFS cycle detector
│   ├── rule_engine.py              # Condition & exclusion evaluator
│   ├── forward_chaining.py         # Data-driven inference with loop guard
│   ├── backward_chaining.py        # Goal-driven verification & missing-fact questions
│   ├── inference_engine.py         # Conflict resolution & unified inference facade
│   ├── recommendation_engine.py    # 5-weight heuristic scoring + hard constraints
│   ├── preprocessing.py            # Leakage-safe train-only ColumnTransformer/Pipeline
│   ├── feature_selector.py         # Selector orchestrator mapping scores to original columns
│   ├── evaluation.py               # Holdout + fold-isolated CV baseline vs selected comparison
│   └── explanation_engine.py       # Traceable XAI + optional Ollama Cloud fallback
├── knowledge_base/                 # 7 modular JSON rule bases (112 rules total)
│   ├── filter_rules.json           # FS001-FS016
│   ├── wrapper_rules.json          # FS017-FS032
│   ├── embedded_rules.json         # FS033-FS048
│   ├── classification_rules.json   # FS049-FS064
│   ├── regression_rules.json       # FS065-FS080
│   ├── preprocessing_rules.json    # FS081-FS096
│   └── edge_case_rules.json        # FS097-FS112
├── algorithms/
│   ├── registry.py                 # Metadata & constraints for all 31 methods
│   ├── filter_methods.py           # 12 filter algorithms
│   ├── wrapper_methods.py          # 7 wrapper algorithms (exhaustive guarded <= 12 features)
│   ├── embedded_methods.py         # 8 embedded algorithms
│   └── unsupervised_methods.py     # 4 unsupervised selectors + separate PCA diagnostic
├── ui/
│   ├── dashboard.py                # Executive KPIs, alerts, and feature rankings
│   ├── dataset_explorer.py         # Preview, missingness, target plot, heatmap, PCA diagnostic
│   ├── recommendation.py           # Ranked cards, inference trace, backward-chaining verifier
│   ├── comparison.py               # Multi-method head-to-head benchmark
│   ├── knowledge_base.py           # Searchable rule explorer & audit view
│   └── report_generator.py         # CSV, JSON, HTML, and PDF export engine
├── sample_data/
│   └── generate_sample_data.py     # Deterministic classification, regression & unsupervised datasets
└── tests/                          # Automated pytest / unittest suite (33 tests)
    ├── conftest.py
    ├── test_knowledge_base.py
    ├── test_inference.py
    ├── test_dataset_analysis.py
    ├── test_feature_selection.py
    ├── test_leakage.py
    ├── test_evaluation.py
    └── test_edge_cases.py
```

## 5. Installation & Execution

### Linux / macOS
```bash
cd feature_selection_expert_system
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

### Windows (PowerShell / CMD)
```powershell
cd feature_selection_expert_system
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

### Optional Ollama Cloud Configuration
Copy `.env.example` to `.env` and set `OLLAMA_API_KEY` if you want optional AI-assisted plain-English summaries via `https://ollama.com` (`deepseek-v4.1-flash`). The system works completely without an API key and falls back automatically to deterministic local explanations.

## 6. Supported Algorithms
- **Filter (12)**: Variance Threshold, Pearson Correlation, Spearman Correlation, Chi-Square Test, ANOVA F-Test, Mutual Information, Information Gain, Fisher Score, ReliefF, Correlation-Based Feature Selection (CFS), Minimum Redundancy Maximum Relevance (mRMR), Univariate Feature Selection (SelectKBest).
- **Wrapper (7)**: Forward Feature Selection, Backward Feature Elimination, RFE, RFECV, Sequential Forward Selection (SFS), Sequential Backward Selection (SBS), Exhaustive Feature Selection (hard-limited to ≤ 12 features).
- **Embedded (8)**: L1 Lasso, L1 Logistic Regression, Elastic Net, Random Forest Feature Importance, Extra Trees Feature Importance, Gradient Boosting Feature Importance, SelectFromModel, Tree-Based Feature Selection.
- **Unsupervised (4 + Diagnostic)**: Variance Threshold, Correlation-Based Redundancy Removal, Hierarchical Feature Clustering, Unsupervised Dispersion & Laplacian Relevance, plus a clearly separated **PCA Dimensionality Diagnostic** (explicitly not presented as feature selection).

## 7. Mathematical Model & Recommendation Strategy
Each eligible method $M$ is scored via a normalized weighted linear suitability model:
$$\text{Score}(M) = 100 \times \left(w_D \cdot D(M) + w_T \cdot T(M) + w_C \cdot C(M) + w_I \cdot I(M) + w_R \cdot R(M) + \Delta_{\text{rules}}(M)\right)$$
where $w_D + w_T + w_C + w_I + w_R = 1$ ($w_i \ge 0$), representing Data Compatibility, Task Compatibility, Computational Feasibility, Interpretability, and User Requirement Compatibility, bounded in $[0, 100]$. Hard constraints (e.g., Chi-Square non-negativity, supervised/unsupervised task match, constant target, exhaustive search $>12$ features, strict execution time limits) strictly override scores and reject incompatible methods. Scores are explicitly labeled as **heuristic suitability scores**, never probabilities.

## 8. Edge-Case Handling
Handles empty/corrupted/unsupported files, duplicate column names, duplicate rows, infinite/NaN values, single-row/single-feature datasets, constant/near-constant features, constant targets, negative values in Chi-Square, invalid `k` (≤ 0 or > available), high-cardinality/rare categories, circular rule detection, missing facts in backward chaining, and all-methods-rejected fallback guidance.

## 9. Automated Testing
Run the full test suite with:
```bash
python -m pytest
```
(Also runnable with Python's built-in `python -m unittest discover -s tests -v`.) All 33 automated tests verify the 112-rule knowledge base, forward/backward chaining, all 31 algorithms, determinism, leakage prevention, model evaluation, exports, Ollama local fallback, and edge cases.

## 10. Limitations & Future Enhancements
- **Limitations**: Exhaustive search is intentionally capped at 12 features; ReliefF subsamples large datasets (`max_samples=400`) to remain responsive; multilabel classification currently supports variance, Mutual Information, and tree-based multi-output importance rather than every single-target statistical test.
- **Future Enhancements**: Add permutation importance and SHAP-based stability selection, Boruta wrapper support, automated hyperparameter tuning inside nested CV, and persistent experiment tracking via Joblib/SQLite.
