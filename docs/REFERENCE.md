# Reference material

Kept out of `PLAN.md` to keep that file about decisions. Three things that are needed later: which course tools map to which step, the package install line, and the checklist for submission day.

## 1. Course tools and where we use them

Only these tools are used unless a different one is justified in the report.

Source: this year's MyLuiss course page (id 4534), checked on 24 Nov 2026. The decks in the Obsidian folder are this year's, but four of them (weeks 6, 8–9 model selection, 8–9 PCA, 10) have since been updated on MyLuiss with clearer wording and extra detail; no method was added or removed. The `2025-2026` folder is last year's course and is not used.

| Week / lab | Topic | Functions seen in the labs | Use in this project |
|------------|-------|----------------------------|---------------------|
| W1–2, lab 1–2 | Statistical learning, bias–variance, train vs test error; data exploration | `summary`, `hist`, `ggplot`, `cor`, IQR outlier rule, `log`, `scale`, `shapiro.test` | EDA; framing prediction vs inference |
| W3, lab 3–4 | Multiple linear regression, R², RSE, t and F tests, prediction intervals, manual forward / backward / mixed selection | `lm`, `summary`, `predict`, `anova` | Baseline model and interpretation |
| W5, lab 5 | Factors and dummies, baseline level, ordinal variables (dummies vs integer coding), interactions, polynomials, non-linearity, heteroskedasticity, outliers (studentized residuals), leverage, collinearity (VIF) | `factor`, `relevel`, `contrasts`, `poly`, `car::vif`, `lmtest::bptest`, `qqnorm`, residual plots | Preprocessing choices; diagnostics; log or square-root response |
| W6, lab 6 | Classification (logistic, KNN) | `glm(family = binomial)`, `knn` | Not applicable: the response is numeric |
| W7, lab 7 | Validation set, LOOCV, K-fold CV, bootstrap | `sample`, `cv.glm`, `boot`, `boot.ci` | Split, CV, optional bootstrap intervals for coefficients |
| W9, lab 8 | Best subset, forward / backward stepwise, AIC / BIC / adjusted R², CV done inside each fold; ridge | hand-written `forward_selection()` / `backward_selection()`, `fold_id <- sample(rep(1:K, length.out = n))`, `glmnet`, `cv.glmnet` | Variable selection; shrinkage |
| W9, lab 9 | LASSO, elastic net, group LASSO, PCA (PCR and PLS on slides only) | `glmnet(alpha = )`, `cv.glmnet(foldid = )`, `grpreg`, `prcomp` | Regularised models on main effects plus interactions |
| W10, lab 10 | Polynomials, step functions, regression splines, smoothing splines, local regression, GAMs | `poly`, `cut`, `bs`, `ns`, `smooth.spline`, `loess`, `gam::gam` with `s()` and `lo()`, `anova(test = "F")` | Non-linear effects; the main interpretable candidate |
| W11, lab on Mon 30 Nov | Tree-based methods: regression trees, cost-complexity pruning by CV, bagging, out-of-bag error, random forests, variable importance, boosting. No BART this year | Not shown yet; the slides contain no R code. Likely `tree` or `rpart`, `randomForest`, `gbm`: confirm at the lab | Ensemble candidates |

Notes that affect the plan:
- `shapiro.test()` accepts at most 5,000 observations, and we have 12,947. Normality is judged with a Q-Q plot and a histogram of residuals. With this sample size any test rejects for tiny deviations, so plots carry the argument.
- The stepwise functions in lab 8 are written by hand; we reuse that code and that fold construction instead of `leaps` or `step()`.
- Week 5 lists both `log` and square root as concave transformations of the response, so both are course tools.

## 2. Environment

R 4.6.2, pandoc and LaTeX are installed on this Mac. As of 24 Nov every package below is installed here except `car`, whose dependency `nloptr` failed to build; VIF can be computed with the week-5 formula if that is not fixed. For another machine, install once from the console:

```r
install.packages(c("rmarkdown", "knitr", "ggplot2", "dplyr", "corrplot", "car",
                   "lmtest", "boot", "glmnet", "grpreg", "gam",
                   "tree", "randomForest", "gbm"))
```

The Kaggle data are currently only in the downloaded zip; when building starts they go into `data/`, which is git-ignored.

## 3. Submission-day checklist (Sat 5 Dec)

- [ ] In a fresh R session, `source("Group_C.R")` runs without errors, with only the three CSVs added.
- [ ] Run time acceptable for a grader (target under 15 minutes).
- [ ] The `submission.csv` it writes equals the file selected on Kaggle (`tools::md5sum()` or `all.equal()` on `KWH`).
- [ ] CSV header is exactly `ID,KWH`; 5,549 rows; no NA.
- [ ] Final submission selected by hand in the "Submissions" tab.
- [ ] Final model in the script = final model in the report's "Final model and prediction" section = selected submission.
- [ ] A `set.seed()` before every random step; no parallel fitting.
- [ ] No data other than the three competition files is read.
- [ ] Files are named `Group_C.R` and `Group_C.pdf`; report subtitle and Kaggle team name agree.
- [ ] PDF: at most 16 pages with the title page, 12 pt, all members' details, leader marked.
- [ ] No raw console dumps, no unreadable plots, no stepwise output.
- [ ] Every member can explain every line of code and every claim.
- [ ] Leader uploads both files to MyLuiss.

