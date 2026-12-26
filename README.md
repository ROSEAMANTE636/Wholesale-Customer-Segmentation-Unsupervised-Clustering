# Wholesale-Customer-Segmentation-Unsupervised-Clustering
Wholesale Customer Segmentation Using K-Means, DBSCAN, and Hierarchical Clustering

# Wholesale Customer Segmentation Using Machine Learning

## Project Overview
This AIM PG Diploma in AI & ML capstone explores customer purchasing patterns using unsupervised machine learning. It compares K-Means, DBSCAN and Ward Hierarchical Clustering, profiles the resulting customer segments, and proposes a controlled commercial pilot. The findings are descriptive, not evidence of increased sales or causal customer behaviour.

## Problem Statement
A wholesale distributor serves customers with different purchasing patterns across product categories. The objective is to group customers by similarity in annual category spending so the business can explore differentiated assortment, account outreach and service strategies.

**Task type:** Unsupervised clustering (not fraud detection, classification or regression).

**Technical success measures:** Silhouette Score (primary), Davies-Bouldin Index, Calinski-Harabasz Index, cluster coverage, size and assignment stability.

**Business KPIs for a future randomized pilot:** incremental gross margin net of campaign costs, conversion/response uplift, cost per response and segment coverage. These cannot be calculated from the provided dataset alone.

## Dataset
**Wholesale Customers**, originally from the UCI Machine Learning Repository:
- Kaggle copy: https://www.kaggle.com/datasets/kirollosashraf/wholesale-customers
- UCI source: https://archive.ics.uci.edu/dataset/292/wholesale+customers
- DOI: https://doi.org/10.24432/C5030X

The dataset contains **440 customer records and 8 columns**:
- `Channel`: 1 = Horeca (hotel/restaurant/cafe); 2 = Retail.
- `Region`: 1 = Lisbon; 2 = Oporto; 3 = Other.
- `Fresh`, `Milk`, `Grocery`, `Frozen`, `Detergents_Paper`, `Delicassen`: annual category spending in unspecified monetary units.

The Kaggle/UCI CSV uses `Delicassen`. Some versions of the notebook use `delicatessen`; rename the column consistently before selecting features. The dataset has no customer identifier, protected demographic attributes, outcome label, profit or campaign-cost data.

## Tools and Technologies
Python, Jupyter Notebook, Pandas, NumPy, Matplotlib, Seaborn, SciPy, Scikit-learn, Joblib, SHAP and LIME.

## Data Preparation and Exploratory Analysis
- Check feature types, nulls, duplicates, invalid values and IQR-based outlier flags. The analyzed dataset had **no missing cells and no exact duplicate rows**.
- Retain extreme spending records rather than automatically excluding potentially important customers; their validity has not been independently confirmed.
- Apply `np.log1p()` to skewed spending features, followed by `StandardScaler`.
- Use the six spending variables for clustering; reserve `Channel` and `Region` for descriptive audits.
- Engineer total spend, category breadth, dominant category and spending bands for interpretation, not as additional primary clustering inputs.
- Explore distributions, correlations, a Hopkins clustering-tendency diagnostic and PCA visualizations. The first two PCA components explain approximately **71.3%** of standardized log-spend variance.

## Machine Learning Models
- **K-Means:** evaluate `k=2` through `k=8`; use the Elbow Method and Silhouette Score.
- **Ward Hierarchical Clustering:** evaluate `k=2` through `k=8` and inspect a dendrogram.
- **DBSCAN:** evaluate `eps` and `min_samples`, including noise coverage.

Use `random_state=42` for applicable randomized steps. The notebook saves a pipeline, comparison results, segmented customer data and configuration under `models/` when executed.

## Model Results
The technical and business presentations report these experimental results for standardized log-spending features:

| Model | Best tested parameters | Silhouette Score | Interpretation |
| --- | --- | ---: | --- |
| K-Means | `k=2` | 0.290 | Full coverage; modest cluster separation |
| Ward Hierarchical | `k=2` | 0.258 | Full coverage; somewhat weaker silhouette |
| DBSCAN | `eps=0.8`, `min_samples=10` | 0.537 | Scored on non-noise observations only |

**K-Means segment sizes:** 252 and 188 customers.

**DBSCAN:** 334 of 440 observations were labelled noise, leaving 106 assigned to clusters (**24.1% coverage**). Its higher silhouette is therefore **not directly comparable** to the full-coverage methods.

The analysis also calculates Davies-Bouldin and Calinski-Harabasz scores, but the presentation does not establish exact numerical values for these secondary metrics; run the notebook to obtain and report them. Do not interpret silhouette or other internal clustering scores as predictive accuracy or proven business uplift.

## Ethical AI and Bias & Fairness Analysis
The technical presentation includes a dedicated **Bias & Fairness Analysis** section addressing:

1. **Explainability:** SHAP, LIME, Partial Dependence Plots (PDP) and Individual Conditional Expectation (ICE) can be applied to a Random Forest *surrogate* trained to reproduce K-Means labels. These explain the surrogate's assignment behaviour, not causal drivers of customer spending. Evaluate surrogate fidelity on held-out data before interpreting explanations.
2. **Limitations:** segment and channel imbalance, possible leakage from derived spending features, parameter-selection overfitting, moderate separation and sensitivity to outliers. Use feature isolation, held-out surrogate testing, subsample stability and business review.
3. **Sensitive groups:** gender, race, age and socioeconomic status are **absent**. Consequently, protected-group demographic parity and disparate impact cannot be estimated, and equalised odds is unavailable without ground-truth outcomes.
4. **Available context audits:** compare segment assignment rates across `Channel` and `Region`, reporting group sizes, parity gaps and impact ratios. These variables are business context, **not validated protected-group proxies**; differences alone do not establish discrimination.
5. **Mitigations for future assessment:** consider reweighting, additional lawful and consented data collection, human review, and post-processing. Threshold adjustment applies only to a downstream scoring decision or surrogate probabilities, not directly to hard K-Means assignments. Evaluate any mitigation for both fairness and cluster utility before deployment.

The companion Step 5 notebook provides runnable SHAP, LIME, PDP/ICE, context-group audits and mitigation experiments. These analyses must be executed against the real CSV before claiming numerical fairness or explanation results.

## Limitations
- Small, historical dataset (440 records), with no unique customer IDs or transaction-level time series.
- No protected demographics, customer outcomes, profit or campaign costs.
- Skewed spending and extreme values can affect distance-based clustering.
- K-Means silhouette of 0.290 indicates modest separation rather than distinct natural populations.
- DBSCAN's high noise proportion limits coverage and cross-model comparison.
- Surrogate explainability is descriptive; it does not demonstrate causal relationships or demographic fairness.
- A randomized business pilot is required to establish incremental commercial value.

## Conclusion
K-Means with two clusters offers a practical, full-coverage starting point for profiling wholesale purchasing behaviour, while Ward and DBSCAN provide alternative structural perspectives. Segments should be treated as hypotheses for commercial review and a controlled pilot, with safeguards and a documented fairness-data gap before scaling.

## Project Files
- `Wholesale_Segmentation_Business_Deck_v2.pptx` — business-facing presentation.
- `Wholesale_Segmentation_Technical_Deck_v2.pptx` — technical presentation including Bias & Fairness Analysis.
- `Wholesale_Customer_Clustering_Analysis.ipynb` — main clustering and EDA notebook (where available).
- `Wholesale_Step5_Bias_Fairness_Audit.ipynb` — companion explainability and fairness notebook.
- `Wholesale customers data.csv` — input dataset (download separately).
- `REQUIREMENTS.txt` — Python dependencies.
- `models/` — generated artifacts after running the notebook; not bundled with this README.

## Setup and Execution
1. Download the Wholesale Customers CSV from Kaggle or UCI and place it alongside the notebook.
2. Install dependencies using `python -m pip install -r REQUIREMENTS.txt` in the notebook's Python environment.
3. Restart the Jupyter kernel after installing dependencies.
4. Run the main clustering notebook in order, then the Step 5 audit notebook. Ensure the data file name and `Delicassen`/`delicatessen` spelling match the notebook.
5. Review generated `models/` artifacts and confirm actual fairness and model-evaluation values before including them in a final report.

**Citation:** Cardoso, M. / Abreu, N. *Wholesale customers*. UCI Machine Learning Repository. DOI: 10.24432/C5030X.
