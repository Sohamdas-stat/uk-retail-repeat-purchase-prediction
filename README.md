# UK retail repeat purchase prediction

**Can a customer's first shopping day help predict whether they will buy again within 90 days?** This project compares seven models using three features available at the close of that day in the UK market. They are total expenditure, number of distinct products and whether the purchase fell on a weekend.

[Explore the notebooks](notebooks/) · [Download the aggregate scores](results/test_comparison_180.csv) · [Get the source data](https://archive.ics.uci.edu/dataset/502/online+retail+ii)

## Results

Of the 486 test customers, 220 returned within 90 days. The **1-layer NeuralNet** and **2-layer NeuralNet** each classified **292 of 486 customers correctly (60.08%)** at the training return rate cutoff. The **2-layer NeuralNet** had the highest observed ROC-AUC at **0.604**. A rule that predicted no returns would have classified 266 customers correctly (54.73%).

![Test accuracy and ROC-AUC for seven models and a constant baseline at three probability thresholds](results/method_comparison_180.png)

The models show modest discrimination. The larger network ranked customers slightly better than hierarchical logistic regression, but the observed difference is too small to establish a reliable advantage. The test period informed several earlier modelling choices, so these results are exploratory. A later, untouched cohort would be needed to estimate performance independently.

## Probability calibration

The seven models predicted an average return probability between **35.55% and 36.31%**. The observed rate was **45.27%**. Even the closest model underestimated returns by about nine percentage points.

![Seven calibration plots showing observed return rates against mean predicted probabilities for UK test buyers](results/calibration_180.png)

Each point represents 93–101 buyers grouped by their predicted probability within one model. Points above the dashed diagonal indicate underprediction. Vertical bars show 95% Wilson intervals for observed return rates. See [the calibration analysis](notebooks/method_comparison.ipynb) for assumptions and interpretation.

## Study design

The analysis starts with [UCI Online Retail II](https://doi.org/10.24432/C5CG6D). It reconciles likely same-day reversals, groups purchases by customer and date, and identifies each customer's first observed UK shopping day. A repeat purchase on days 1 through 90 counts as a return. Customers may have purchased before the records began.

| Period | Dates | Purpose |
|---|---|---|
| Opening history | 1 Dec 2009 – 29 May 2010 | Identify previously observed customers over 180 days |
| Training | 30 May – 31 Dec 2010 | Fit on 1,480 buyers |
| Outcome gap | 1 Jan – 31 Mar 2011 | Allow training outcomes to mature before testing |
| Testing | 1 Apr – 9 Sep 2011 | Evaluate on the same 486 buyers for every model |
| Follow-up | 10 Sep – 8 Dec 2011 | Give the last test buyers a complete 90 days |

The three decision thresholds are the training return rate (36.62%), the midpoint between that rate and 50% (43.31%), and 50%. A probability at or above the cutoff predicts a return. The constant baseline assigns each buyer the training return rate. ROC-AUC stays the same across cutoffs because it uses the full ranking.

## Reproduce the analysis

Use Python 3.15 for the recorded environment. The following commands assume macOS or Linux and start in the repository root. The pinned dependencies reflect the original Mac installation. PyTorch uses CUDA, Apple MPS or CPU according to availability.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name retail-lab --display-name "Retail lab"
mkdir -p data/raw
curl -fL https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip -o data/raw/retail.zip
unzip -n data/raw/retail.zip -d data/raw
python -m jupyterlab
```

Check that the workbook is at `data/raw/online_retail_II.xlsx`. Choose **Retail lab** and run each notebook from top to bottom. For step 6, open a JupyterLab terminal at the repository root and run `.venv/bin/python scripts/fit_bart.py`.

| Step | File | What it does |
|---|---|---|
| 1 | [Clean transactions](notebooks/retail_01_cleaning.ipynb) | Audit the workbook, resolve reversals and construct shopping days |
| 2 | [Explore the data](notebooks/retail_02_visualization.ipynb) | Compare countries, UK sales, prices and cohort sizes |
| 3 | [Frequentist methods](notebooks/retail_03_frequentist.ipynb) | Fit logistic regression and XGBoost |
| 4 | [Bayesian methods](notebooks/retail_04_bayesian.ipynb) | Fit logistic regression with and without monthly random intercepts and assess prior sensitivity |
| 5 | [Neural networks](notebooks/retail_05_neural_net.ipynb) | Compare the 1-layer NeuralNet (3 → 8 → 1) and 2-layer NeuralNet (3 → 8 → 4 → 1) using three seeds and 20% dropout in the second model |
| 6 | [Bayesian additive regression trees](scripts/fit_bart.py) | Fit four probit BART chains and check sampling diagnostics |
| 7 | [Compare methods](notebooks/method_comparison.ipynb) | Verify customer alignment, compare performance and plot calibration |

[Shared reporting functions](scripts/retail_reporting.py) calculate metrics from saved probabilities. Generated predictions, model weights and intermediate data stay under the ignored `data/` directory. The comparison writes fresh results to `data/processed/retail_study/final_comparison/lookback_180/`. The [results folder](results/) contains the aggregate snapshot shown above. Numerical results can vary by hardware and library version.

## Data and attribution

D. Chen (2012), [Online Retail II](https://doi.org/10.24432/C5CG6D), UCI Machine Learning Repository, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The first notebook documents the cleaning and transformations. The workbook and customer-level records are excluded from this repository.

This study grew out of [Juliette Bouli-Mengue's customer analytics project](https://github.com/juliettebm/customer-analytics-retail). The [MIT license](LICENSE) preserves the original copyright notice.
