# TDS10 Hackathon – Plan

**Group C – Hunger Games:** Riccardo Palleschi (leader), Alice Nasciuti, Eleonora Raimondo.
**Deadline:** Sun 6 Dec 2026, 23:59 Europe/Rome.
**Status:** 24 Nov 2026. All group decisions (D1–D7) are agreed. Script, report and prediction file are built and waiting for the group's review (section 6). Nothing has been uploaded to Kaggle or MyLuiss.

Task: predict annual household electricity use (`KWH`) and explain what drives it. Score: RMSE in kWh. Grade: 0–3 for the quality of script and report, plus 1 for the best private-leaderboard score.

Course-tool mapping, package installation and the submission-day checklist are in `REFERENCE.md`.

Course content is taken from this year's MyLuiss page (course 4534), checked on 24 Nov. Last year's material is not used.

## 1. What the data tell us

These facts come from the three Kaggle CSVs. All RMSE figures in this plan are from a quick check on five folds, run on 24 Nov with the course packages; the script recomputes them with ten folds and a held-out 20%.

| Fact | Evidence | What it decides |
|------|----------|-----------------|
| The data are clean | 12,947 training rows, 5,549 test rows; no missing values; no test category missing from train; test ranges inside train ranges | Preprocessing is short; no imputation |
| The problem is noisy | A plain linear regression explains about 38% of the variance: RMSE ≈ 5,500 kWh against ≈ 7,000 for predicting the mean. Heating fuel, air conditioning and similar drivers are not in the data | No model will be very accurate; the quality of the explanation matters most |
| A single split cannot rank models | On five shared folds the linear model scored 5,237 to 5,807, a 570 range from the choice of rows alone. Model differences are much smaller (section 4.1) but nearly all have the same sign in every fold | Compare models fold by fold on identical folds; ignore the public leaderboard (≈ 1,665 rows) |
| `KWH` is skewed, with extremes at both ends | Median 9,336, mean 10,863, max 107,323, min 42; two rows above 100,000 | Response scale and outlier policy are real decisions (D1, D2) |
| Housing type is a label, not a quantity | Mean `KWH` by type 1–5: 12,474 / 12,349 / 8,597 / 6,834 / 5,931 | `TYPEHUQ` must be a factor |
| Region carries information that degree days do not | Regions differ in climate (South: 2,558 heating and 2,208 cooling degree days; Midwest: 6,247 and 929), yet removing region from the linear model costs 192 kWh of RMSE and removing both degree-day variables costs 63. The South–Northeast gap in mean `KWH` is 5,080 and is still 4,308 after controlling for degree days and everything else. The effect of a cooling degree day differs by region: +3.4 kWh in the Midwest, +1.3 in the West, about 0 in the South, −2.7 in the Northeast | Keep region and both degree-day variables; let the climate effect differ by region (interactions or region-specific curves); explain in the report that region stands for more than temperature |
| Several effects are curved | `KWH` by household size: 7,455 (1), 10,823 (2), 13,340 (4), then flat; income is flat up to about 35,000 dollars | Non-linear terms: polynomials, splines, GAM, trees |
| Size variables overlap moderately | Correlations among floor area, rooms and windows: 0.59–0.67 | No need for PCA; watch VIF |

## 2. Decisions

### 2.1 Group decisions

| # | Decision | What we do | Why | Status |
|---|----------|------------|-----|--------|
| D1 | Response scale | Square root of `KWH` for prediction, with the back-transform correction. The report shows that raw, square root and log were tested, why square root was chosen, and what the correction is | Square root beats raw in all five folds for every model tested and is stable; log is similar on average but unstable (section 4.2) | Agreed |
| D2 | Outliers | Keep every row, and justify it in the report | Dropping training rows makes predictions worse on untrimmed folds: 5,516 with all rows, 5,527 without `KWH` > 40,000, 5,613 with the IQR rule. The test set contains such households too | Agreed |
| D3 | Final-model rule | Keep the simpler model. A more complex one replaces it only if it wins by more than one standard error on shared folds and by enough to justify the loss of simplicity | Graded mostly on clarity; small differences are within fold noise | Agreed |
| D4 | Interpretation | One model does both jobs. The final model is interpreted with what it offers: effect curves and coefficients for the spline model; variable importance and effect plots if an ensemble wins under D3. Other models appear only in the comparison table | The brief asks for one clearly stated final model whose results are interpreted. Explaining the drivers with a second model would blur which model the conclusions come from | Agreed |
| D5 | Blending | Not used. One final model | Simpler to explain and to keep consistent across report, script and Kaggle | Agreed |
| D6 | Code in the report | Pulled from the script with `knitr::read_chunk()` | The PDF shows the code that ran | Agreed |
| D7 | Kaggle uploads | Riccardo uploads | One place for the 2-per-day count and the log | Agreed |

Terms: an **ensemble** is one course method that builds many trees and combines them itself (bagging, random forest, boosting); it counts as one model. A **blend** would be us averaging the predictions of two different final models; that is what D5 rules out.

### 2.2 Settled by the data or by the brief

| Topic | Choice | Reason |
|-------|--------|--------|
| Validation design | 80 / 20 split; 10-fold CV on the 80% with one shared `fold_id`; the 20% used once for the finalists' diagnostics | Guidelines' hint; fold noise exceeds model differences |
| Model comparison | Fold-by-fold RMSE difference against the baseline linear model, always in kWh | Same reason |
| Public leaderboard | Format check only, never for selection | Guidelines; too few rows |
| Tools | Course tools only | Anything else must be justified in the report |
| Final prediction | Refit the chosen model on all training rows; `set.seed()` immediately before; no parallel fitting | Exact reproduction of the Kaggle file |
| Files | `Group_C.R` and `Group_C.Rmd` side by side; data in a git-ignored `data/`; no absolute paths | The grader runs the script unchanged |

## 3. Variable treatment

"Fixed" means we do it in every model. "Tested" means we try the listed options and keep the one with the lower cross-validated error.

| Variable | What we do | Why | Fixed or tested |
|----------|------------|-----|-----------------|
| `ID` | Not used as a predictor; kept only to label the rows of the submission | It is a row number, not information about the home | Fixed |
| `TYPEHUQ` (housing type, stored as 1–5) | Turn it into a factor, so each type gets its own effect. Baseline: single-family detached | The numbers are labels. Mean `KWH` by type is 12,474 / 12,349 / 8,597 / 6,834 / 5,931, not a straight line | Fixed |
| `REGIONC` (region, stored as text) | Factor. Baseline: South | Same reason; fixing it ourselves sets the baseline and keeps test consistent with train | Fixed |
| `TEMPHOME` (thermostat, °F) | Add a 0/1 column `NO_HEAT_CTRL` that is 1 for the 522 rows coded `-2`; in those rows replace `-2` with the median real temperature | `-2` means "no heating or no thermostat", not −2 °F. Left alone it would be read as an extremely cold setting and distort the temperature effect | Fixed |
| `WINDOWS` (bands 1–7), `EDUCATION` (levels 1–5), `MONEYPY` (16 income bands), `NHSLDMEM` (1 to 7+) | Option A: use the number as it is (one slope). Option B: treat each value as its own category. Option C: fit a curve | These are ordered steps, and a single slope assumes every step has the same effect. Income, for example, is flat up to about 35,000 dollars and rises after | Tested |
| `NUMFRIG` (refrigerators, 0–9) | Option A: as it is. Option B: group 4 and above into "4 or more" | Only 6 rows have 7–9, one of them with 104,637 kWh; those few rows can bend the fitted line | Tested |
| `TOTSQFT_EN`, `HDD65`, `CDD65` (floor area, degree days) | Option A: straight line. Option B: log or polynomial. Option C: spline, possibly different by region or housing type | True measurements whose effect is curved or differs by region | Tested |

`TOTROOMS` is a plain count and is used as it is, with a curve tested in the GAM.

## 4. Models to compare

| Step | Model | Tuned by | Why it is in the list |
|------|-------|----------|-----------------------|
| 0 | Mean of `KWH` | – | Reference |
| 1 | Linear regression, all predictors | – | Baseline and first interpretation |
| 2 | Raw, log and square-root response | CV in kWh | Shown in the report as tested; square root chosen (D1) |
| 3 | Interactions and polynomials from the EDA | F tests, CV | Slopes that differ by housing type or region |
| 4 | Forward and backward stepwise | CV over model size | Parsimonious linear model |
| 5 | Ridge, LASSO, elastic net | `cv.glmnet` on shared folds | Shrinkage once interactions are added |
| 6 | GAM with smooth terms | df by CV | Main interpretable candidate |
| 7 | Pruned regression tree | Cost-complexity pruning, size by CV | Readable rules |
| 8 | Bagging and random forest | Number of predictors tried per split (`mtry`), out-of-bag error | Accuracy; variable importance |
| 9 | Boosting | Number of trees, depth, shrinkage by CV | Accuracy |

Steps 7–9 are this year's week 11, "Tree-based Methods" (slides posted on MyLuiss on 24 Nov): regression trees, pruning by CV, bagging, out-of-bag error, random forests, variable importance, boosting. The lab that shows the R functions is on **Mon 30 Nov**, so the packages and calls for these steps are confirmed then. BART is not in this year's slides and is dropped; using it would need a justification in the report.

### 4.1 Quick-check results (24 Nov)

Mean RMSE in kWh over the same five folds. "Gain" is the mean fold-by-fold difference from the linear regression, with its standard error.

| Model | RMSE | Gain | SE |
|-------|------|------|----|
| Boosting, depth 4 | 5,346 | −170 | 22 |
| Natural splines by region and housing type, square-root response | 5,365 | −151 | 12 |
| Boosting, depth 2 | 5,365 | −151 | 15 |
| LASSO / elastic net / ridge on all two-way interactions | 5,400–5,404 | −112 to −117 | 20 |
| Random forest (4 predictors per split) | 5,425 | −91 | 20 |
| Natural splines by region and housing type | 5,430 | −86 | 12 |
| Boosting, depth 1 | 5,457 | −59 | 11 |
| Linear, square-root response | 5,460 | −56 | 8 |
| GAM, additive | 5,470 | −46 | 2 |
| Linear, log response | 5,479 | −37 | 38 |
| Bagging | 5,492 | −24 | 24 |
| Linear + hand-picked interactions | 5,498 | −18 | 6 |
| Linear regression; stepwise; ridge / LASSO / elastic net on the 12 predictors; principal components | 5,516–5,521 | 0 to +5 | – |
| Tree pruned by CV (about 120–140 leaves in four folds) | 5,898 | +381 | 57 |
| Tree, default size | 6,028 | +512 | 26 |
| Mean of `KWH` | 7,018 | +1,502 | 30 |

What this changes:
- **Selection and shrinkage on the 12 predictors add nothing.** Stepwise keeps every predictor; the penalised models equal plain regression. They stay in the script as attempts, with one sentence in the report.
- **Shape and interactions are where the gain is**, about 90–170 kWh.
- **The top two are close.** Boosting beats the spline model by 19 kWh on average (standard error about 12), and its settings were picked as the best of 180 combinations on these same folds, which flatters it slightly. Under D3 the spline model is the current front-runner; the script's ten-fold comparison and the held-out 20% settle it.
- **A single tree is not competitive**, and the size CV prefers is too large to read.
- **Every model above used all 12,947 rows and all 12 predictors.** In the full linear model every predictor is significant at 1% except `WINDOWS` (p = 0.06); both factors pass their F tests.
- Caveats: five folds, no held-out set, the spline model's form was written once and not tuned.

Diagnostics for the finalists: residuals vs fitted, Breusch–Pagan, Q-Q plot (`shapiro.test` does not accept more than 5,000 rows), studentized residuals, leverage, VIF; predicted vs observed and residuals by region and housing type on the 20%.

### 4.2 Response-scale test (24 Nov)

Only the three scales covered in the course are considered: raw `KWH`, square root and log (week 5, lab 5). Each model was fitted on the transformed response, its predictions were turned back into kWh, and RMSE was measured in kWh on the same five folds.

| Scale | Linear, uncorrected | Linear, corrected | Splines by region and type, corrected | Boosting, corrected |
|-------|------|------|------|------|
| Raw `KWH` | 5,516 | 5,516 | 5,430 | 5,358 |
| Square root | 5,490 | 5,460 | 5,366 | 5,329 |
| Log | 5,553 | 5,479 | 5,345 | 5,342 |

**"Corrected"** refers to the step back to kWh. Squaring a square-root prediction, or taking `exp()` of a log prediction, gives a value that is too low on average, because the transformation is curved: the average of the squares is larger than the square of the average. The correction adds back what is missing, estimated from the training residuals:
- square root: prediction in kWh = (predicted square root)² + mean of the squared residuals;
- log: prediction in kWh = exp(predicted log) × mean of exp(residuals).

Findings:
- Square root beats raw `KWH` in all five folds for all three models: 56 kWh for the linear model, 64 for the splines, 29 for boosting, with standard errors of 5–9.
- Log is similar on average but unstable: its gain has a standard error of 26–38 kWh, and for the linear model it beats raw in only three folds. Households with almost no consumption (42 kWh) become extreme values on the log scale.
- The correction matters: uncorrected, log is worse than raw (5,553 against 5,516).
- Residuals of the linear model: skewness 1.79 raw, 0.53 square root, −0.62 log. The Breusch–Pagan statistic falls from 656 raw to 326 square root and 123 log.

## 5. Report

Six sections named as in the Report Guide. Page budget, out of 16:

| Section | Pages | What we show |
|---------|-------|--------------|
| Title page | 1 | Author lines below |
| Introduction | 0.5 | Aim, data source, RMSE |
| Data preprocessing | 1.5 | Section 3 of this plan, with reasons |
| Exploratory data analysis | 3 | One summary table and five figures (below) |
| Model selection and diagnostics | 5 | Validation design; the model families; one comparison table; finalists' diagnostics |
| Final model and prediction | 1.5 | The model in one sentence, its settings, the prediction code |
| Conclusions | 1 | Which home and household characteristics matter most; effects of climate, house size and household composition in kWh or percent; what the data cannot tell |
| Spare | 2.5 | |

Figures: (1) histogram of `KWH` and `log(KWH)`; (2) `KWH` by housing type and by region; (3) `KWH` against floor area, and mean `KWH` by household size; (4) `KWH` across degree days, by region; (5) correlation plot of the numeric predictors.

Header lines, in the template's format:

```yaml
subtitle: "Group C -- Hunger Games"
author:
- "\\normalsize\\textbf{Student 1} (leader): Palleschi Riccardo, 319401, riccardo.palleschi@studenti.luiss.it"
- "\\normalsize\\textbf{Student 2}: Nasciuti Alice, 318631, alice.nasciuti@studenti.luiss.it"
- "\\normalsize\\textbf{Student 3}: Raimondo Eleonora, 321521, e.raimondo@studenti.luiss.it"
```

## 6. Build result (24 Nov, revised 26 Nov after two reviews)

Files: `Group_C.R`, `Group_C.Rmd`, `Group_C.pdf` (15 pages), `submission.csv`, and a copy with a log entry in `submissions/`.

**Final model.** Linear regression for `sqrt(KWH)`: ten terms enter linearly, heating and cooling degree days enter as natural splines (3 degrees of freedom) with a separate curve for each region, and the number of rooms is interacted with both degree-day variables (43 coefficients).

| Model | CV RMSE (10 shared folds, 80%) | RMSE on the held-out 20% |
|-------|------|------|
| Mean of `KWH` | 7,088 | 6,716 |
| Linear, square root | 5,508 | 5,264 |
| Linear + climate curves by region (final model until 26 Nov) | 5,424 | 5,150 |
| **Climate curves + rooms by climate (final)** | **5,386** | **5,136** |
| Boosting, depth 2 | 5,405 | 5,159 |

How the decisions played out:
- **D1.** Square root beats raw `KWH` by 64 kWh in all ten folds. Log gains the same on average but in only five folds, and its gain comes from seven homes above 60,000 kWh: scored without them it is 27 kWh worse than raw.
- **D2.** No trimming rule improves the error (5,508 with all rows; 5,513 without studentized residuals above 3 on the square-root scale; 5,524 without homes above 40,000 kWh; 5,608 with the IQR rule).
- **D3.** Rooms by degree days lowers the error by 38 kWh (standard error 11.5) for two coefficients, so it was added on 26 Nov. Boosting is now 20 kWh behind the final model. Income by degree days (5 kWh) and housing type by region (2 kWh) pass the one-standard-error test but are too small to justify, so they stay out.
- **Variable forms.** Factors or curves for the ordered codes change nothing; capping `NUMFRIG` and the log of floor area make things worse. They stay as plain numbers.
- **Not competitive.** Stepwise and the penalised models on the 12 predictors equal plain regression; random forest 5,520; pruned tree 5,890.

Checks done: the script runs in about 8 minutes in a clean session; `submission.csv` is byte-identical between a script run and the knitted report; 5,549 rows, header `ID,KWH`, no missing values.

Still open:
- The tree-based section uses `tree`, `randomForest` and `gbm`. The course lab on trees is on Mon 30 Nov; if it uses other functions, that section should be aligned with it. It does not affect the final model or the predictions.
- Every member has to read the script and the report and be able to explain them.
- Upload, final selection on Kaggle and the MyLuiss upload are still to do (checklist in `REFERENCE.md`).
