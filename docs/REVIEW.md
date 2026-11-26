# Independent Review — Group C Submission

> This review covers the 24 Nov version (final model without rooms by degree days). The current build is summarised in `docs/PLAN.md`, section 6.

**Scope:** Full review of `Group_C.R`, `Group_C.Rmd`, `Group_C.pdf`, and `submission.csv` against `Hackathon_Guidelines.pdf`, `Report-Guide.Rmd` / `Report-Guide.pdf`, the 2026–27 course labs and slides (including `week11-trees-2026.pdf`), and group decisions D1–D7 (`docs/PLAN.md`).

**Impact on `submission.csv`:** No changes were made to the final model or test predictions. The MD5 checksum of `submission.csv` is unchanged (`3f874ef0de3372d0fade2b3377d2c2ed`).

---

## Summary of Findings

| # | Category | File & Lines | Confidence | Implemented |
|---|----------|--------------|------------|-------------|
| 1 | Correctness / leakage | `Group_C.R` L381–410 | High | Yes |
| 2 | Report accuracy | `Group_C.Rmd` L452–456, L328–331 | High | Yes |
| 3 | Report accuracy | `Group_C.Rmd` L297–299 | High | Yes |
| 4 | Report accuracy | `Group_C.Rmd` L486–489 | High | Yes |
| 5 | Script completeness | `Group_C.R` L56 vs `Group_C.Rmd` L89 | High | Yes |
| 6 | Brief / layout | `Group_C.Rmd` L250–254, L402–406 | High | Yes |
| 7 | Brief / readability | `Group_C.R` L217–220, `Group_C.Rmd` L180 | High | Yes |
| 8 | Brief / readability | `Group_C.R` L969, L984–985 | High | Yes |
| 9 | Clarity / layout | `Group_C.Rmd` L257, L315, L464, L489 | High | Yes |
| 10 | Decision D3 / modelling | `Group_C.R` L474–484, `Group_C.Rmd` L328–331 | Medium | No (recommendation) |
| 11 | Regularisation CV | `Group_C.R` L578–596 | Medium | No (recommendation) |
| 12 | Preprocessing split | `Group_C.R` L93 | Medium | No (recommendation) |
| 13 | Tree pruning grid | `Group_C.R` L661–675 | Medium | No (recommendation) |
| 14 | Back-transform variance | `Group_C.R` L266–268, L736 | Medium | No (recommendation) |
| 15 | Course lab alignment | `Group_C.R` L27–29, L659–753 | Medium | No (recommendation) |
| 16 | Knitr cache safety | `Group_C.Rmd` L335–428 | Medium | No (recommendation) |
| 17 | Minor wording & notes | `Group_C.Rmd` L134, L511, L534; `Group_C.R` L481 | Low / Medium | No (recommendation) |

---

## High-Confidence Findings (Implemented)

### 1. Data leakage in the outlier-removal CV check
- **Location:** `Group_C.R`, lines 381–410 (`outliers` chunk); `Group_C.R`, lines 168–170 (`eda-response` chunk).
- **What was wrong:** Two outlier filters passed to `cv_lm_trimmed()` were computed outside the CV folds:
  1. `iqr_bounds` was computed on the full `train` dataset (12,947 rows, including the held-out 20% `valid_part` and the held-out CV fold) in `eda-response` and reused inside CV at line 399.
  2. `studentized <- rstudent(lm_raw)` was computed on all of `train_part` (including the held-out CV fold `j`) rather than refitting on `train_part[fold_id != j, ]`.
- **Evidence:** Recomputing both rules inside each CV training fold changes the trimmed CV RMSEs from `5,532` to `5,533` kWh (studentized residuals > 3, `151` rows on `train_part`) and from `5,606` to `5,608` kWh (IQR rule, `331` rows on `train_part`, vs `326` using full-`train` bounds). Computing studentized residuals on the `sqrt(KWH)` model inside each fold also worsens RMSE (`5,513` vs `5,508` kWh). The decision to keep all rows (D2) is unaffected.
- **Confidence:** High.
- **Implemented:** Yes. Refactored `cv_lm_trimmed()` in `Group_C.R` to take a filtering function `keep_fn(fit_data)` evaluated strictly inside each training fold, and computed `Rows_dropped` in `outlier_table` on `train_part` only.

### 2. Contradicted claim about housing-type interactions and reversed over-prediction order
- **Location:** `Group_C.Rmd`, lines 452–456 (Section 4.6, Validation) and lines 328–331 (Section 4.3, Climate by region).
- **What was wrong:**
  1. Lines 455–456 claimed *"the interactions with housing type that we tried did not improve the CV error"*. That contradicted `interaction_table` in `Group_C.R`, where `+ TYPEHUQ:REGIONC` reduced CV RMSE by `-5.24` kWh (`SE = 1.36`, `5,418.7` vs `5,423.9` kWh) and `+ NHSLDMEM:TYPEHUQ` reduced it by `-0.88` kWh (`SE = 1.34`).
  2. Lines 452–455 wrote *"over-predicts attached houses and small apartment buildings by about 380–550 kWh"*, reversing the order of the two categories relative to the numbers (`Attached` mean error is `-554.7` kWh, `Apt 2-4` mean error is `-376.6` kWh).
- **Evidence:** Direct execution of `climate-by-region` and `diagnostics` chunks in `Group_C.R`.
- **Confidence:** High.
- **Implemented:** Yes. Updated `Group_C.Rmd` to report attached houses (~550 kWh) and small apartment buildings (~380 kWh) in matching order, and to state accurately that the tested interactions improved CV error by at most 5 kWh (for 12 extra parameters in `TYPEHUQ:REGIONC`). See Finding 10 regarding the tension with Decision D3.

### 3. Imprecise significance claim for `lm_raw`
- **Location:** `Group_C.Rmd`, lines 297–299 (Section 4.3).
- **What was wrong:** The text stated *"In the linear model on raw `KWH` every coefficient is significant at the 1% level except that of `WINDOWS`"*. In `summary(lm_raw)`, the `(Intercept)` has p-value `0.115` (not significant at 1% or 5%); it is every *predictor* coefficient (all 18 non-intercept terms except `WINDOWS`, `p = 0.090`) that has `p < 0.001`.
- **Evidence:** Printed `summary(lm_raw)$coefficients` from `Group_C.R`.
- **Confidence:** High.
- **Implemented:** Yes. Changed `"every coefficient"` to `"every predictor coefficient"` in `Group_C.Rmd`.

### 4. Imprecise description of the reference household's climate
- **Location:** `Group_C.Rmd`, lines 486–489 (Section 5, Interpretation).
- **What was wrong:** The text described the reference household as *"a detached house in the South with the median value of every numeric predictor"*. In `Group_C.R` lines 905–906, `HDD65` (`2,713`) and `CDD65` (`1,828`) are set to the **South's** medians rather than the overall training medians (`4,404` and `1,175`).
- **Evidence:** Direct inspection of `reference` in `Group_C.R` lines 897–907.
- **Confidence:** High.
- **Implemented:** Yes. Updated `Group_C.Rmd` to specify *"with the South's median degree days and the median value of every other numeric predictor"*.

### 5. Missing duplicated-ID check on `test_raw`
- **Location:** `Group_C.R`, line 56 (`inspect-data` chunk) vs `Group_C.Rmd`, line 89.
- **What was wrong:** The report states *"no duplicated identifiers"* right after discussing both training and test sets, while `Group_C.R` only checked `duplicated(train_raw$ID)`.
- **Evidence:** Verified `sum(duplicated(test_raw$ID)) == 0`.
- **Confidence:** High.
- **Implemented:** Yes. Added `print(sum(duplicated(test_raw$ID)))` to `Group_C.R`.

### 6. Tables 2 and 4 ran past the right page margin
- **Location:** `Group_C.Rmd`, lines 250–254 (`scale-kable`, Table 2) and lines 402–406 (`comparison-kable`, Table 4).
- **What was wrong:** Both tables overflowed the right text margin (`541.1 pt` on 612 pt Letter paper with 2.5 cm margins).
- **Evidence:** `pdftotext -bbox-layout Group_C.pdf -` measured Table 2 extending to `561.8 pt` (+20.7 pt overflow on page 7) and Table 4 extending to `554.2 pt` (+13.1 pt overflow on page 10), also visible in the rendered PDF.
- **Confidence:** High.
- **Implemented:** Yes. Shortened the column headers in `Group_C.Rmd` (`"Uncorrected"`, `"Corrected"`, `"Gain vs raw"`, `"SE"`, `"Folds better"` for Table 2; `"CV RMSE"`, `"SE"`, `"Diff. vs chosen"`, `"SE of diff."` for Table 4). Verified 0 words outside `[70.9, 541.1] pt` across all pages.

### 7. Overlapping correlation numbers in Figure 4
- **Location:** `Group_C.R`, lines 217–220 (`fig-correlation`); `Group_C.Rmd`, line 180.
- **What was wrong:** With `fig.width=5.2, fig.height=4.1, out.width="58%"` and `number.cex = 0.8`, the printed correlation coefficients in the 10×10 lower triangle physically collided horizontally (e.g., `-0.10-0.05-0.09-0.80` and `0.590.65` on page 6 of the original PDF), violating the Hackathon Guidelines' requirement for readable plots.
- **Evidence:** Visual inspection of page 6 of the original `Group_C.pdf`.
- **Confidence:** High.
- **Implemented:** Yes. Increased Figure 4 to `fig.width=6.8, fig.height=5.2, out.width="78%"` in `Group_C.Rmd` and adjusted `number.cex = 0.72, tl.cex = 0.85, mar = c(0, 0, 0, 0)` in `Group_C.R`. Verified crisp, non-overlapping labels in the re-knitted PDF.

### 8. Legend collision and slight x-axis clipping in Figure 7
- **Location:** `Group_C.R`, lines 969 and 984–985 (`fig-effects`).
- **What was wrong:** In Figure 7, `legend("bottomright", ...)` caused the red `"South"` legend line to intersect the orange `West` curve near `CDD65 = 3,300`. In addition, `xlim = c(0, 4500)` slightly clipped the upper end of the `West` 10th–90th percentile grid (`4,519` CDD).
- **Evidence:** Visual inspection of page 12 of the original `Group_C.pdf` and printing `range(cdd_grid)` for `West` (`[129, 4519]`).
- **Confidence:** High.
- **Implemented:** Yes. Expanded `xlim = c(0, 4600)` and moved the legend to `"topleft"` (empty whitespace above all curves). Verified clean layout in the re-knitted PDF.

### 9. Missing table cross-references and split code blocks / orphaned Table 3
- **Location:** `Group_C.Rmd`, lines 257, 315, 464, 489.
- **What was wrong:**
  1. Tables 2, 3, and 6 were never referenced by number in the prose (unlike Tables 1, 4, and 5).
  2. In the original PDF, Table 3 floated to page 9 after its discussion on page 8, appearing orphaned at the top of Section 4.4.
  3. The `validation-design` code block split across pages 6–7 and the `final-model` code block split across pages 11–12 (leaving two orphan lines on page 12).
- **Evidence:** Visual inspection of pages 6–12 of the original `Group_C.pdf`.
- **Confidence:** High.
- **Implemented:** Yes. Added explicit in-text references to Tables 2, 3, and 6, and added `\newpage` before Section 5 (`# Final model and prediction`). With the larger Figure 4, `validation-design` now sits intact on page 7, Table 3 sits directly above its discussion on page 9, and `final-model` sits intact on page 12.

---

## Medium- and Low-Confidence Findings (Recommendations Only)

### 10. Tension between Decision D3 and omitting `TYPEHUQ:REGIONC`
- **Location:** `Group_C.R`, lines 474–484; `Group_C.Rmd`, lines 328–331 and 409–411.
- **What is wrong:** `+ TYPEHUQ:REGIONC` improves 10-fold CV RMSE over `Linear + climate curves by region` by `-5.24` kWh with a fold-by-fold SE of `1.36` kWh (`3.85` SE). Strictly applying Decision D3 (*"keep the simpler model unless a more complex one is better by more than one standard error of the fold-by-fold difference"*) would favour adding `TYPEHUQ:REGIONC` (+12 parameters), even though the absolute gain is only ~0.1% of RMSE.
- **Evidence:** Computed `interaction_table`: `CV_RMSE = 5418.68`, `Difference = -5.24`, `SE = 1.36`.
- **Confidence:** Medium (modelling/parsimony choice; left untouched per review rule 4).
- **Recommendation:** Either note explicitly in Section 4.6 that D3 is applied to compare distinct model families while small within-family interaction gains (<10 kWh for 12 extra parameters) are omitted for parsimony, or consider testing `TYPEHUQ:REGIONC` as a deliberate model-revision decision by the group.

### 11. `glmnet` single-lambda refit, lower grid boundary, and non-nested CV tuning
- **Location:** `Group_C.R`, lines 578–596 (`regularisation`), plus `stepwise`, `tree`, `random-forest`, and `boosting`.
- **What is wrong:**
  1. `cv_glmnet_kwh()` calls `glmnet(..., lambda = cv_fit$lambda.min)` with a single scalar `lambda`, which the `glmnet` documentation advises against (warm starts along `lambda_grid` are preferred). Fitting the full path and predicting at `s = cv_fit$lambda.min` changes `Ridge, all interactions` by `-0.56` kWh (`5447.98` → `5447.42`) and `Lasso, all interactions` by `+0.14` kWh (`5449.19` → `5449.34`).
  2. For `Lasso, main effects`, `lambda.min = 0.001` hits the lower edge of `lambda_grid <- 10^seq(2, -3, length.out = 60)` (benign here since it already matches OLS `5508.05` vs `5508.02`).
  3. Across `stepwise`, `regularisation`, `tree`, `random-forest` (OOB `mtry` chosen on all `tree_part`), and `boosting` (90 depth × trees combinations), hyperparameters are chosen on the same 10 folds (or `tree_part`) used to report CV RMSE in Table 4 rather than via nested CV. This slightly flatters tuned models (notably boosting), which is already controlled for by the untouched 20% validation set (where the chosen linear spline model beats boosting: `5,150` vs `5,159` kWh).
- **Evidence:** Direct comparison of single-lambda vs path fits and inspection of `regularisation_table` and `boosting_cv`.
- **Confidence:** Medium.
- **Recommendation:** In `cv_glmnet_kwh()`, fit `glmnet(..., lambda = lambda_grid)` and predict with `s = cv_fit$lambda.min`, and optionally extend `lambda_grid` down to `10^-4`. Optionally mention in Section 4.6 that selecting boosting's 90 grid settings on the CV folds makes its 19 kWh CV edge slightly optimistic, consistent with the validation check.

### 12. `typical_temp` computed on full `train_raw` before the 80/20 split
- **Location:** `Group_C.R`, line 93 (`prepare-data`).
- **What is wrong:** `typical_temp <- median(train_raw$TEMPHOME[train_raw$TEMPHOME != -2])` uses all 12,947 rows before the 80/20 split and 10-fold CV.
- **Evidence:** Checked the median on full `train_raw`, on the 80% `train_part`, and on all 10 CV training folds: it is identically `70` in every single split (`70, 70, ..., 70`), so there is zero numerical impact.
- **Confidence:** Medium.
- **Recommendation:** No change required unless you want to note in a comment that the median is 70 °F across all folds.

### 13. `prune.tree(large_tree, best = 120)` when fold 10 has only 115 leaves
- **Location:** `Group_C.R`, lines 661–675 (`tree`).
- **What is wrong:** Across the 10 folds, `large_tree` grows `154, 138, 151, 139, 144, 136, 129, 143, 148, 115` leaves. In fold 10, `best = 120` silently returns the unpruned 115-leaf tree.
- **Evidence:** Measured `sum(large_tree$frame$var == "<leaf>")` across all 10 folds. Optimal size is 80 leaves (`5,891` vs `5,941` kWh at 120), so the result is unaffected.
- **Confidence:** Medium.
- **Recommendation:** Lower `mindev` slightly (e.g., `0.0003`) or cap `tree_sizes` at `100` so every fold reaches every candidate size.

### 14. Back-transformation residual variance estimator (`n` vs `n - p`, and in-sample boosting residuals)
- **Location:** `Group_C.R`, lines 266–268 (`helpers`), line 736 (`boosting`).
- **What is wrong:**
  1. For `lm`, `mean(resid(fit)^2)` uses denominator `n` rather than `n - p` (`summary(fit)$sigma^2`). On `final_model` (`n = 12,947, p = 41`), this is `546.40` vs `548.13` (a ~1.7 kWh shift on ~10,863 kWh predictions, ~0.015%).
  2. For `boosting` (line 736), `fit_data$SQRT_KWH - pred_fit[, b]` uses in-sample training residuals, which shrink below the true error variance as trees and depth increase (unlike `randomForest` at line 713, which uses OOB residuals `fit$predicted`).
- **Evidence:** Direct inspection of `summary(final_model)$sigma^2` vs `mean(resid(final_model)^2)`.
- **Confidence:** Medium.
- **Recommendation:** Keep `sqrt_to_kwh` uniform for clarity (not a correctness bug for OLS; changing it would alter `submission.csv` by ~1.7 kWh), and be aware of the slight under-correction for deep boosted ensembles.

### 15. Confirm tree-based R packages after Lab 11 (Mon 30 Nov)
- **Location:** `Group_C.R`, lines 27–29 and 659–753.
- **What is wrong:** `week11-trees-2026.pdf` covers regression trees, cost-complexity pruning, bagging, OOB error, random forests, variable importance, and boosting (James et al. 2023, Ch. 8), but does not include R code; the corresponding lab is scheduled for Mon 30 Nov. `tree`, `randomForest`, and `gbm` are the standard ISLR2 Ch. 8 packages.
- **Evidence:** Reviewed `week11-trees-2026.pdf` and all existing labs (Labs 1–10). All other packages (`splines`, `glmnet`, `gam`, `corrplot`, `car`, `lmtest`) appear directly in Labs 5–10.
- **Confidence:** Medium.
- **Recommendation:** After Lab 11 on 30 Nov, confirm whether the course uses `tree` or `rpart` (and `randomForest`/`gbm`), and align or add a one-sentence justification if any package differs.

### 16. `knitr` caching with a shared mutated list (`cv_results`)
- **Location:** `Group_C.Rmd`, lines 335–428 (`cache=TRUE` chunks).
- **What is wrong:** Multiple cached chunks mutate the shared `cv_results` list without `dependson`. Editing an upstream chunk without deleting `Group_C_cache/` causes later cached chunks to restore stale `cv_results`.
- **Evidence:** Inspected `.rdx`/`.rdb` environments in `Group_C_cache/latex/`.
- **Confidence:** Medium.
- **Recommendation:** Always delete `Group_C_cache/` before any final knit (already noted in `README.md`), or have each cached chunk return its own vector and assemble `cv_results` in one uncached chunk before `comparison`.

### 17. Minor wording and script polish
- **Locations & details:**
  - `Group_C.Rmd` line 134 (Table 1 caption): `TEMPHOME` is summarised after replacing `-2` with `70`; adding "(after preprocessing)" to Table 1's caption would preempt any reader wondering why Min is `50.0` rather than `-2`. *(Low)*
  - `Group_C.Rmd` line 511 (Figure 7 text): *"while the Northeast is flat"* — predicted consumption in the Northeast arches modestly from `7,162` kWh (`CDD = 553`) to `7,881` kWh (`CDD = 1,147`) and back to `7,239` kWh (`CDD = 1,317`). *"nearly flat"* would be slightly more exact. *(Medium)*
  - `Group_C.Rmd` line 534 (Conclusions): *"Each extra refrigerator adds about 1,400 kWh"* — on the square-root scale the kWh increment varies with baseline consumption, so *"A second refrigerator adds about 1,400 kWh to the reference home"* is slightly more exact. *(Medium)*
  - `Group_C.R` line 481: `suppressWarnings(lapply(extra_interactions, cv_lm))` is unnecessary — running `lapply(extra_interactions, cv_lm)` without `suppressWarnings()` produces zero warnings. *(Low)*
