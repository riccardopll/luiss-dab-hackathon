# TDS10 – Hackathon Report

**Group C – Hunger Games**

- **Student 1** (leader): Palleschi Riccardo, 319401, riccardo.palleschi@studenti.luiss.it
- **Student 2**: Nasciuti Alice, 318631, alice.nasciuti@studenti.luiss.it
- **Student 3**: Raimondo Eleonora, 321521, e.raimondo@studenti.luiss.it

Last compiled on: 27 November 2026

**Abstract**

We model 2020 annual electricity consumption for U.S. households using
twelve predictors covering the home, local climate and household
characteristics. Comparing linear, penalised, additive and tree-based
methods on shared 10-fold cross-validation splits, we select a linear
regression for the square root of consumption where heating and cooling
degree days follow separate natural spline curves in each region and the
effect of room count varies with climate. This model predicts as
accurately as the best boosting model while remaining straightforward to
interpret. Consumption is mainly associated with household size,
dwelling size, refrigerators, housing type and region.

## 1. Introduction

Residential buildings account for a substantial share of electricity
demand. In this project we have two goals: to **predict** annual
electricity consumption (`KWH`, measured in kilowatt-hours) for
individual U.S. households, and to **understand** which features of the
dwelling, the local climate and the household are linked to higher or
lower usage.

The dataset comes from the 2020 Residential Energy Consumption Survey
(RECS), published by the U.S. Energy Information Administration (2023,
Public Use Microdata, version 7). Each observation is one occupied
housing unit, with 12,947 households in the training set and 5,549 in
the test set. Twelve predictors are available, which fall naturally into
three groups:

- **Dwelling features**: floor area in square feet (`TOTSQFT_EN`), total
  rooms (`TOTROOMS`), a 1–7 band for the number of windows (`WINDOWS`)
  and housing type (`TYPEHUQ`);
- **Climate and location**: annual heating and cooling degree days
  (`HDD65`, `CDD65`) and U.S. census region (`REGIONC`);
- **Household characteristics**: number of residents (`NHSLDMEM`),
  annual income band midpoint (`MONEYPY`), education level
  (`EDUCATION`), refrigerators in use (`NUMFRIG`) and typical winter
  thermostat setting (`TEMPHOME`).

Predictive accuracy is measured by the root mean squared error (RMSE) in
kWh. All exploration, model selection and diagnostics are carried out
strictly on the training set; the test set is touched only once at the
end to produce our submission.

## 2. Data preprocessing

The training table contains 14 columns: a household ID, the twelve
predictors and `KWH`. Both files are clean: there are **no missing
values** anywhere (0 in total), no duplicated IDs, and every categorical
value present in the test set also appears in the training set. Before
modelling, we make four preparation choices:

1.  **Encode categorical predictors as factors.** `TYPEHUQ` is recorded
    as integers 1–5, but those codes stand for distinct dwelling types
    (mobile home, detached house, attached home and apartments);
    treating them as a number would force a single linear slope across
    unrelated categories. `REGIONC` is stored as text. Converting both
    to factors gives each category its own intercept shift relative to
    the largest baseline group (detached house and South).
2.  **Recode the thermostat flag `-2`.** In 522 training households
    (4.0%), `TEMPHOME` equals `-2`, the RECS code for “no heating
    equipment or no thermostat”. Left unchanged, a regression would read
    `-2` as an extreme sub-zero temperature. We create a 0/1 indicator
    `NO_HEAT_CTRL` for these homes and replace `-2` with the median
    valid temperature computed on the training set alone.
3.  **Keep ordered codes numeric.** `WINDOWS`, `EDUCATION`, `MONEYPY`
    and `NHSLDMEM` represent ordered levels. We retain them as numeric
    predictors after confirming in Section 4.3 that factor or spline
    encodings do not lower cross-validated error.
4.  **Keep all observations.** Although `KWH` has very large values,
    they belong to genuine households, and the test set comes from the
    same survey; removing them hurts out-of-sample predictions (Section
    4.2).

We drop `ID` from the predictors (saving the test IDs for submission)
and apply the exact same `prepare_data()` function to both sets so
factor levels match.

``` r
# Same coding for train and test
housing_labels <- c("Detached", "Mobile", "Attached", "Apt 2-4",
                    "Apt 5+")

prepare_data <- function(data, typical_temp) {
  # Housing type is a category; detached (code 2, 67% of homes) is the baseline
  data$TYPEHUQ <- factor(data$TYPEHUQ, levels = c(2, 1, 3, 4, 5),
                         labels = housing_labels)
  # South (largest region) is the baseline
  data$REGIONC <- factor(
    data$REGIONC, levels = c("SOUTH", "MIDWEST", "NORTHEAST", "WEST"),
    labels = c("South", "Midwest", "Northeast", "West"))
  # -2 would be read as -2 degrees F: flag it and use the training median
  data$NO_HEAT_CTRL <- as.numeric(data$TEMPHOME == -2)
  data$TEMPHOME[data$TEMPHOME == -2] <- typical_temp
  data
}

# Median from training rows only
typical_temp <- median(train_raw$TEMPHOME[train_raw$TEMPHOME != -2])

train <- prepare_data(train_raw, typical_temp)
test  <- prepare_data(test_raw,  typical_temp)

# ID is not a predictor; test IDs are kept for the submission
train$ID <- NULL
test_id  <- test$ID
test$ID  <- NULL

# Same factor levels in both sets, no missing values
stopifnot(identical(levels(train$TYPEHUQ), levels(test$TYPEHUQ)),
          identical(levels(train$REGIONC), levels(test$REGIONC)),
          !anyNA(train), !anyNA(test))
```

## 3. Exploratory data analysis

Table 1 reports summary statistics for `KWH` and the numeric predictors
after preprocessing. Table 2 summarises the frequency, mean consumption
and mean degree days of each housing type and region.

**Table 1:** Summary statistics for KWH and numeric predictors
(training set, after preprocessing)

|            |   Mean |     SD |   Min | Median |     Max | Corr. with KWH |
|------------|-------:|-------:|------:|-------:|--------:|---------------:|
| KWH        | 10,863 |  7,022 |    42 |  9,336 | 107,323 |           1.00 |
| TOTSQFT_EN |  1,960 |  1,163 |   200 |  1,700 |  15,000 |           0.39 |
| TOTROOMS   |    6.5 |    2.4 |   1.0 |    6.0 |    15.0 |           0.41 |
| WINDOWS    |    3.9 |    1.4 |   1.0 |    4.0 |     7.0 |           0.33 |
| HDD65      |  4,268 |  2,324 |     0 |  4,404 |  17,383 |          -0.15 |
| CDD65      |  1,527 |  1,143 |     0 |  1,175 |   5,534 |           0.19 |
| NHSLDMEM   |    2.5 |    1.4 |   1.0 |    2.0 |     7.0 |           0.32 |
| NUMFRIG    |    1.5 |    0.7 |   0.0 |    1.0 |     9.0 |           0.34 |
| TEMPHOME   |   69.8 |    3.6 |  50.0 |   70.0 |    90.0 |           0.07 |
| MONEYPY    | 78,291 | 54,160 | 2,500 | 67,500 | 175,000 |           0.22 |
| EDUCATION  |    3.4 |    1.1 |   1.0 |    3.0 |     5.0 |           0.04 |

**Table 2:** Frequency, mean KWH and mean degree days by housing type
and region (training set)

| Variable     | Category  | Homes | Share (%) | Mean KWH | Mean HDD65 | Mean CDD65 |
|:-------------|:----------|------:|----------:|---------:|-----------:|-----------:|
| Housing type | Detached  | 8,647 |      66.8 |   12,349 |      4,334 |      1,504 |
| Housing type | Mobile    |   686 |       5.3 |   12,474 |      3,986 |      1,617 |
| Housing type | Attached  | 1,215 |       9.4 |    8,597 |      4,341 |      1,492 |
| Housing type | Apt 2-4   |   694 |       5.4 |    6,834 |      4,264 |      1,549 |
| Housing type | Apt 5+    | 1,705 |      13.2 |    5,931 |      4,000 |      1,621 |
| Region       | South     | 4,457 |      34.4 |   13,503 |      2,558 |      2,208 |
| Region       | Midwest   | 2,676 |      20.7 |   10,525 |      6,247 |        929 |
| Region       | Northeast | 2,583 |      20.0 |    8,423 |      5,495 |        919 |
| Region       | West      | 3,231 |      25.0 |    9,451 |      4,008 |      1,569 |

**Distribution of the response.** Annual consumption is strongly
right-skewed: the median is 9,336 kWh while the mean is 10,863 kWh, with
a maximum of 107,323 kWh. Skewness drops from 1.91 on the raw scale to
0.58 after taking the square root, whereas a logarithmic transform
swings the skewness negative (-0.56) because a handful of households use
very little electricity (as low as 42 kWh; Figure 1).

![Figure 1](figures/fig-response-1.png)

**Figure 1.** Distribution of annual electricity consumption on the
raw, square-root and log scales.

**Dwelling type, region and household size.** Figure 2 highlights three
clear patterns. Detached houses (67% of the sample; 12,349 kWh) and
mobile homes (12,474 kWh) average roughly twice the usage of apartments
in buildings with five or more units (5,931 kWh), confirming that
`TYPEHUQ` is categorical rather than numeric. Regionally, mean
consumption is highest in the South (13,503 kWh) and lowest in the
Northeast (8,423 kWh). Electricity use also climbs with household size,
rising sharply from one to four members and flattening slightly for
larger households.

![Figure 2](figures/fig-home-household-1.png)

**Figure 2.** Electricity consumption across housing types, regions
and household sizes (outliers hidden).

**Floor area and climate.** Larger homes generally use more electricity,
though dispersion around the smooth trend is wide (Figure 3, left). More
importantly, the relationship between degree days and consumption varies
noticeably across regions (middle and right panels): cooling degree days
are associated with rising usage in the Midwest and West, consumption in
the South stays high across its entire climate range, and heating degree
days follow different slopes in different regions. This suggests
allowing climate effects to **vary by region**.

![Figure 3](figures/fig-size-climate-1.png)

**Figure 3.** Consumption against floor area (with a lowess curve;
axes capped at 8,000 square feet and 40,000 kWh) and against cooling and
heating degree days by region.

![Figure 4](figures/fig-correlation-1.png)

**Figure 4.** Pairwise correlations among the numeric predictors.

**Correlations among predictors.** As shown in Figure 4, the three size
indicators (`TOTSQFT_EN`, `TOTROOMS`, `WINDOWS`) are moderately
correlated (0.59–0.67), and income correlates moderately with education
(0.47). Heating and cooling degree days show a strong negative
correlation (-0.80), since warmer areas have fewer heating days.

Taken together, the exploratory analysis points to four modelling
priorities: test transformations of the right-skewed response (Section
4.2), enter housing type and region as factors, test nonlinear terms
(especially region-specific climate curves), and retain every predictor,
as their correlations are moderate.

## 4. Model selection and diagnostics

### 4.1. Validation design

We randomly divide the training data into an 80% **training part** and a
20% **validation part**. All model fitting, tuning and comparison happen
on the training part via 10-fold cross-validation, always using the
**same ten folds**. The validation part is never used to choose between
models and serves only as a final check, although it was first scored
for the climate-curves model, before rooms by degree days was added
(Table 6), and an early exploratory check used all training rows before
the split was fixed.

``` r
# 80% for fitting and CV; 20% held out for the final check only
set.seed(seed)
n <- nrow(train)
valid_rows <- sample(n, round(0.2 * n))
train_part <- train[-valid_rows, ]
valid_part <- train[valid_rows, ]

# One set of 10 folds for every model, so models are compared fold by fold
K <- 10
set.seed(seed)
fold_id <- sample(rep(1:K, length.out = nrow(train_part)))
```

Sharing the exact same folds is essential here. Because a few very
high-usage homes strongly affect squared error, the RMSE of a single
model varies by several hundred kWh from one fold to another, which is
larger than the gap between most competing models. Comparing models
**fold by fold** cancels out this split variation and lets us quantify
differences via their mean and standard error.

### 4.2. Response scale and outliers

Using an additive linear model with all predictors, we compare three
response scales from the course: raw `KWH`, `sqrt(KWH)` and `log(KWH)`.
Each model is fitted on its transformed target, predictions are
converted back to kWh, and CV RMSE is evaluated in kWh.

Back-transforming requires a **bias correction**. Because squaring is
convex, simply squaring a predicted square root under-predicts average
kWh (the mean of squares exceeds the square of the mean). Adding the
fitted model’s mean squared residual restores the missing variance term;
similarly, for `log(KWH)` we multiply `exp(prediction)` by the mean of
exponentiated residuals. The square-root correction follows from
`E[Y] = E[sqrt(Y)]^2 + Var(sqrt(Y))`, and the log correction is Duan’s
smearing estimator (Duan, N. (1983), *Journal of the American
Statistical Association*, 78(383), 605–610); neither is covered in the
course labs:

``` r
rmse <- function(observed, predicted) {
  sqrt(mean((observed - predicted)^2))
}

# Squaring a sqrt(KWH) prediction is biased down, because
# E[Y] = E[sqrt(Y)]^2 + Var(sqrt(Y)); the mean squared residual adds it back
sqrt_to_kwh <- function(pred_sqrt, resid_sqrt) {
  pred_sqrt^2 + mean(resid_sqrt^2)
}
```

**Table 3:** Additive linear model across three response scales:
10-fold CV RMSE in kWh

|             | Uncorrected | Corrected | Gain vs raw |  SE | Folds better |
|-------------|------------:|----------:|------------:|----:|-------------:|
| Raw KWH     |       5,572 |     5,572 |           0 |   0 |            0 |
| Square root |       5,537 |     5,508 |         -64 |  10 |           10 |
| Log         |       5,581 |     5,507 |         -64 |  39 |            5 |

As Table 3 shows, `sqrt(KWH)` cuts CV RMSE by 64 kWh and beats raw `KWH`
in **every single fold** (SE 10 kWh). Once corrected, `log(KWH)`
achieves the same average reduction (64 kWh), yet its performance
fluctuates widely (SE 39 kWh, improving on raw `KWH` in only 5 of 10
folds). This average gain is driven by a few extreme households: when
the 7 homes above 60,000 kWh are excluded from scoring (while still
fitting on all rows), `log(KWH)` is 27 kWh **worse** than raw `KWH`,
whereas `sqrt(KWH)` remains 43 kWh better in all ten folds. Without
correction, `log(KWH)` performs worse than raw `KWH` even when all homes
are scored. **We therefore use the square-root scale.** It also improves
residual diagnostics: the Breusch–Pagan statistic drops from 547 to 262
(both on 18 degrees of freedom), and residual skewness drops from 1.89
to 0.56, though some heteroskedasticity and a heavy upper tail remain
(Figure 5).

![Figure 5](figures/fig-scale-diagnostics-1.png)

**Figure 5.** Residual diagnostics for the additive linear model on
the raw and square-root scales.

**Outliers.** To check whether extreme observations harm the fit, we
remove high-consumption or high-residual rows strictly inside each CV
training fold (recomputing every filter on the training fold alone)
while still evaluating on the complete held-out fold. No trimming rule
improves accuracy: relative to 5,508 kWh with all rows, CV RMSE rises to
5,513 kWh when dropping the 102 rows with
|studentized residual| > 3 on the square-root scale (a
difference of 5 kWh, SE 3), to 5,524 kWh when dropping the 45 homes
above 40,000 kWh, and to 5,608 kWh under the IQR rule (331 rows). These
extreme observations are real high-usage households, and the test set
comes from the same survey; hiding them during fitting makes the model
under-predict such homes. **We keep every row.**

### 4.3. Linear models

In the baseline linear regression on raw `KWH`, every predictor
coefficient is significant at the 1% level except `WINDOWS` (p-value
0.09), and the largest VIF is 3.7 (`HDD65`), confirming that
collinearity is not severe. Because of the factors, `car::vif()` returns
generalised VIFs, so we square `GVIF^(1/(2*Df))` to compare them with
ordinary VIFs.

**Functional forms.** Switching to the square-root scale, we test
changing one term at a time: coding ordered variables as factors or
splines, capping `NUMFRIG` at 4, and using logarithmic, quadratic or
spline forms for floor area and other continuous terms. Nearly all
changes move CV RMSE by less than 10 kWh. Capping `NUMFRIG` and taking
`log(TOTSQFT_EN)` make predictions noticeably worse (by 26 and 24 kWh).
Only natural splines for heating and cooling degree days bring a
substantial reduction (-37 kWh). We therefore keep ordered codes numeric
and focus nonlinear modelling on climate.

**Climate interacted with region.** Following Figure 3, we allow both
degree-day variables to interact with `REGIONC` with increasing
flexibility (Table 4).

**Table 4:** Adding region-specific degree-day terms to the
square-root linear model: 10-fold CV RMSE in kWh

|                          | CV RMSE | Difference vs linear |  SE |
|--------------------------|--------:|---------------------:|----:|
| Straight lines by region |   5,503 |                   -5 |   4 |
| Degree 2 by region       |   5,435 |                  -73 |  13 |
| Splines df 2 by region   |   5,433 |                  -75 |  13 |
| Splines df 3 by region   |   5,424 |                  -84 |  13 |
| Splines df 4 by region   |   5,425 |                  -83 |  15 |

Straight lines per region barely improve on the additive model, showing
that **curved** regional effects are needed. Natural cubic splines with
3 degrees of freedom achieve the lowest error, while 4 degrees of
freedom add no gain. The degrees of freedom are a tuning value, set like
the number of boosting trees by the lowest CV error; the parsimony rule
of Section 4.6 applies to adding terms and to choosing between model
families. A nested F test strongly supports adding these region-specific
curves (p-value below 0.001).

**Dwelling size interacted with climate.** A larger home has more space
to heat and cool, so the effect of dwelling size should depend on
climate. On top of the regional curves, we test interacting each size
measure with both degree-day variables (two coefficients each). Rooms by
degree days lowers CV RMSE by 38 kWh (SE 12, improving in 9 of 10
folds), floor area by degree days by 47 kWh (SE 19), and windows by
degree days by 13 kWh. Rooms and floor area cannot be distinguished
(paired difference 9 kWh, SE 9). We keep **rooms by degree days**: its
gain is steadier across folds, and the extra gain of floor area comes
from the largest consumers. Scored without the 7 homes above 60,000 kWh,
the two gain the same (24 and 25 kWh). A nested F test supports both
added terms (p-value below 0.001).

Finally, we test five further interactions on top of this specification
(floor area curve by housing type, housing type by region, income by
degree days, household size by housing type, and refrigerators by
region). None moves CV RMSE by more than 7 kWh, though two reduce error
by more than one standard error: income by degree days (5 kWh, SE 1.3, 2
coefficients) and housing type by region (2 kWh, SE 1.4, 12
coefficients). Gains this small (under 0.1% of RMSE) do not justify
letting two more effects vary with climate or region, so we leave them
out (Section 4.6).

### 4.4. Subset selection and regularisation

**Stepwise selection.** Both forward and backward selection (repeated
from scratch inside every CV fold so selection never uses held-out rows)
agree that CV RMSE keeps falling until all 13 terms are included. On the
training part, the first five predictors to enter are TOTROOMS, REGIONC,
NHSLDMEM, NUMFRIG, TYPEHUQ, and WINDOWS enters last. No variable is
dropped.

**Ridge, lasso and elastic net.** On the main effects, cross-validation
picks a penalty close to zero and matches ordinary least squares (5,508
kWh), because the sample is large relative to the number of predictors.
Expanding to all two-way interactions (162 columns), lasso keeps 101
terms and achieves 5,449 kWh. While better than the plain linear model,
it does not beat our targeted climate interactions and is far less
transparent.

### 4.5. Non-linear and tree-based models

- **GAM.** Fitting smoothing splines to seven numeric predictors (the
  other terms enter linearly) yields 5,472 kWh: curvature helps over the
  linear model, but a purely additive GAM cannot capture climate curves
  that differ by region.
- **Regression tree.** Pruning by CV selects 80 leaves with an RMSE of
  5,890 kWh, which is much less accurate than the other methods and too
  deep to read as simple rules. We prune with `prune.tree(best = ...)`
  inside our shared folds instead of `cv.tree()`, so the tree is scored
  on the same folds as all other models.
- **Random forest.** Out-of-bag error selects 3 predictors per split
  (bagging with all 13, the twelve predictors plus `NO_HEAT_CTRL`, is 61
  kWh worse), reaching a CV RMSE of 5,520 kWh.
- **Boosting.** With shrinkage 0.05, CV selects 800 trees of depth 2,
  giving 5,405 kWh, the lowest cross-validated error among the
  non-linear models.

### 4.6. Comparison and choice

Table 5 summarises the 10-fold CV errors of our main models on the
shared folds. These errors are slightly optimistic for all models,
because specifications and tuning parameters were selected on the same
folds.

**Table 5:** 10-fold CV RMSE in kWh on shared folds. Differences are
paired fold by fold against the chosen model

|                                   | CV RMSE |  SE | Diff. vs chosen | SE of diff. |
|-----------------------------------|---------|----:|-----------------|-------------|
| Mean of KWH                       | 7,088   | 118 | 1,703           | 55          |
| Linear, raw KWH                   | 5,572   |  94 | 186             | 25          |
| Linear, sqrt KWH                  | 5,508   |  87 | 122             | 20          |
| Forward stepwise                  | 5,508   |  87 | 122             | 20          |
| Lasso, all interactions           | 5,449   |  81 | 64              | 12          |
| GAM, additive                     | 5,472   |  89 | 87              | 19          |
| Linear + climate curves by region | 5,424   |  90 | 38              | 12          |
| Climate curves + rooms by climate | 5,386   |  84 | 0               | 0           |
| Pruned regression tree            | 5,890   | 104 | 504             | 53          |
| Random forest                     | 5,520   |  93 | 134             | 26          |
| Boosting, depth 1                 | 5,443   |  86 | 57              | 19          |
| Boosting, depth 2                 | 5,405   |  84 | 20              | 17          |
| Boosting, depth 4                 | 5,409   |  85 | 23              | 17          |

Rather than picking purely by raw RMSE, we follow a parsimony rule:
**keep the simpler, interpretable model unless a more complex
alternative lowers CV RMSE by more than one standard error of the paired
fold-by-fold difference and by at least 0.5% of RMSE (about 27 kWh).**

- Region-specific climate curves beat the plain square-root linear model
  by 84 kWh (SE 13), and rooms by degree days saves another 38 kWh
  (SE 12) for two coefficients. Both additions clearly pass the rule.
- Income by degree days and housing type by region (Section 4.3) meet
  the first condition but not the second, reducing CV RMSE by only 5 and
  2 kWh, well below the 27 kWh threshold.
- The best boosting model trails the chosen model by 20 kWh (paired SE
  17 kWh), a gap of about one standard error. No model in Table 5 has a
  lower CV RMSE than the chosen one.

We therefore select the **linear model with climate curves by region and
rooms by degree days**. It predicts at least as well as boosting while
remaining an ordinary linear regression whose individual effects can be
read directly, whereas boosting offers only variable-importance rankings
and average partial-dependence curves.

**Table 6:** Final check on the held-out 20% validation set

|  | CV RMSE (training part) | RMSE on validation part |
|----|---:|---:|
| Mean of KWH | 7,088 | 6,716 |
| Linear, sqrt KWH | 5,508 | 5,264 |
| Linear + climate curves by region | 5,424 | 5,150 |
| Climate curves + rooms by climate | 5,386 | 5,136 |
| Boosting, depth 2 | 5,405 | 5,159 |

**Validation and diagnostics.** On the held-out validation part (Table
6), the chosen model achieves the lowest error, ahead of both the
regional-curves model and boosting, and all three clearly outperform the
plain linear model. Every model records a lower RMSE on the validation
split than in CV, including the constant mean, because the 20% split
happens to contain fewer extreme consumers (0 homes above 60,000 kWh,
against 7 in the training part). The gaps between the top three models
are small: in a paired bootstrap of the validation homes (1,000
resamples), the 95% interval for the chosen model’s RMSE advantage is
[-44, 100] kWh over boosting and [-14, 40] kWh over the climate-curves
model. Both intervals include zero, so validation does not separate the
top three models; our choice rests on cross-validation and simplicity.
On this held-out set, our model explains 42% of the variance of `KWH`.

Training residuals show little remaining curvature (Figure 6, left),
though the upper tail stays heavier than normal, so the very highest
users are under-predicted (middle and right panels). Some
heteroskedasticity remains (Breusch–Pagan statistic 322 on 42 degrees of
freedom), residual skewness is 0.51, and 1.0% of studentized residuals
exceed 3 in absolute value. The largest Cook’s distance is 0.06, so no
single household drives the fit.

Mean validation errors by region lie between -57 and 161 kWh, showing no
systematic regional bias. By housing type, however, a small bias
appears: across out-of-fold predictions on the full training part,
apartments in buildings with five or more units are over-predicted by
250 kWh on average (SE 85), while the under-prediction of detached
houses (70 kWh, SE 72) is not distinguishable from zero. This stems from
the back-transform, which adds the same variance correction (548 kWh) to
every home even though the mean squared residual is 352 for
large-building apartments and 596 for detached houses. Using a separate
correction per housing type changes CV RMSE by only 1.3 kWh, so we
retain the single correction.

![Figure 6](figures/fig-diagnostics-1.png)

**Figure 6.** Diagnostics for the chosen model: residuals on the
training part (left, middle) and predicted vs observed values on the
validation part (right).

## 5. Final model and prediction

Our final model is a linear regression for `sqrt(KWH)` in which ten
terms enter linearly, `HDD65` and `CDD65` enter as natural cubic splines
with 3 degrees of freedom interacted with `REGIONC`, and `TOTROOMS`
interacts with both degree-day variables (43 coefficients in total):

    sqrt(KWH) = b0 + x'b + f_region(HDD65) + g_region(CDD65)
                + c1 * TOTROOMS * HDD65 + c2 * TOTROOMS * CDD65 + error

where `x` holds the ten linear terms and `f_region` and `g_region` are
the spline curves of each region. We refit it on all 12,947 training
households and convert test-set predictions back to kWh using the
residual-variance correction.

``` r
# Chosen model refitted on all training households
final_formula <- sqrt(KWH) ~ TOTSQFT_EN + TOTROOMS + WINDOWS +
  NHSLDMEM + NUMFRIG + TEMPHOME + MONEYPY + EDUCATION + TYPEHUQ +
  NO_HEAT_CTRL + ns(HDD65, 3) * REGIONC + ns(CDD65, 3) * REGIONC +
  TOTROOMS:CDD65 + TOTROOMS:HDD65

final_model <- lm(final_formula, data = train)

# Test-set predictions in kWh
predict_kwh <- function(new_data) {
  pred_sqrt <- predict(final_model, newdata = new_data)
  as.numeric(sqrt_to_kwh(pred_sqrt, resid(final_model)))
}
test_pred <- predict_kwh(test)
```

After checking the predictions against `sample_submission.csv`, the
script writes `submission.csv` with 5,549 positive predictions from
1,289 to 43,972 kWh. On the full training set, the model has an $R^2$ of
0.45 on the square-root scale.

**Table 7:** Final model coefficients outside the regional climate
curves (square-root scale; housing types relative to detached)

| Term                         | Estimate |   SE | Bootstrap SE |  p-value |
|:-----------------------------|---------:|-----:|-------------:|---------:|
| Floor area (per 1,000 sq ft) |     4.48 | 0.26 |         0.30 | \< 0.001 |
| Rooms (at zero degree days)  |    -1.12 | 0.47 |         0.51 |    0.018 |
| Windows (band)               |     0.52 | 0.22 |         0.22 |    0.016 |
| Household members            |     4.99 | 0.16 |         0.17 | \< 0.001 |
| Refrigerators                |     6.39 | 0.32 |         0.41 | \< 0.001 |
| Thermostat (F)               |     0.25 | 0.06 |         0.06 | \< 0.001 |
| Income (per \$10,000)        |     0.41 | 0.05 |         0.05 | \< 0.001 |
| Education (level)            |    -0.90 | 0.21 |         0.21 | \< 0.001 |
| Mobile home                  |     8.56 | 0.97 |         1.12 | \< 0.001 |
| Attached house               |    -7.00 | 0.76 |         0.70 | \< 0.001 |
| Apartment, 2-4 units         |    -9.19 | 1.01 |         0.94 | \< 0.001 |
| Apartment, 5+ units          |   -10.94 | 0.81 |         0.74 | \< 0.001 |
| No heating or no thermostat  |    -2.96 | 1.29 |         1.21 |    0.021 |
| Rooms x CDD65 (per 1,000)    |     1.05 | 0.13 |         0.16 | \< 0.001 |
| Rooms x HDD65 (per 1,000)    |     0.18 | 0.06 |         0.06 |    0.004 |

**Coefficients.** In Table 7, every coefficient is significant at the 1%
level except `WINDOWS`, `NO_HEAT_CTRL` and the `TOTROOMS` main effect
(p-values between 0.016 and 0.021). Because residual variance is not
constant, we also compute bootstrap standard errors (400 household
resamples): they range from 0.92 to 1.28 times the classical standard
errors and leave these conclusions unchanged. The `TOTROOMS` main effect
is negative because it represents the effect of an additional room when
both degree-day variables are zero; evaluated at the observed degree
days in our sample, the room-count effect is positive for 97% of homes
and slightly negative only in parts of the West with very few cooling
degree days. Table 7 is best read for the direction and significance of
each effect; Table 8 below gives its size in kWh.

**Interpreting the effects in kWh.** Because coefficients on the
square-root scale do not translate into constant kWh slopes, we evaluate
concrete one-at-a-time changes around a reference household: a detached
house in the South with the South’s median degree days and the
training-set median for every other numeric predictor, predicted at
11,914 kWh per year. Each numeric predictor moves from its first to
third quartile so the effects in Table 8 are comparable across
variables. Because of the square-root scale, any given change shifts kWh
more when baseline usage is already high.

**Table 8:** Predicted annual kWh change from altering one
characteristic of the reference household (numeric predictors: first to
third quartile)

| Change in the reference household       | Effect (kWh per year) |
|:----------------------------------------|----------------------:|
| Floor area (sq ft): 1,100 to 2,510      |                 1,352 |
| Rooms: 5 to 8                           |                   834 |
| Windows (band): 3 to 5                  |                   224 |
| Household members: 1 to 3               |                 2,129 |
| Refrigerators: 1 to 2                   |                 1,405 |
| Thermostat (F): 68 to 72                |                   214 |
| Income (\$): 32,500 to 125,000          |                   811 |
| Education (level): 2 to 4               |                  -385 |
| Detached house to mobile home           |                 1,900 |
| Detached house to attached house        |                -1,443 |
| Detached house to apartment (2-4 units) |                -1,876 |
| Detached house to apartment (5+ units)  |                -2,214 |
| No heating or no thermostat             |                  -623 |

![Figure 7](figures/fig-effects-1.png)

**Figure 7.** Predicted consumption of the reference home from the
coolest to the hottest areas of each region (pairing each cooling
degree-day level with its typical regional heating degree days).

The room-count effect depends on climate: moving from 5 to 8 rooms adds
830 kWh to the reference home at the South’s median degree days, versus
420 kWh when the same home is placed at the West’s median degree days.
Figure 7 illustrates the fitted regional climate curves: hotter
locations correspond to higher consumption in the South, in the Midwest
and (above roughly 2,500 cooling degree days) in the West, while the
Northeast curve shows no upward trend. Region also matters well beyond
local weather: at identical degree days (3,000 heating and 2,000
cooling), the reference house is predicted at 11,200 kWh in the South
compared with 8,800 kWh in the West.

## 6. Conclusions

**Prediction.** The chosen regression achieves a 10-fold CV RMSE of
5,386 kWh and a validation RMSE of 5,136 kWh, a clear improvement over
predicting the training mean (7,088 kWh). Even the most flexible tree
ensembles leave a large share of consumption unexplained, which suggests
that important determinants are not among the variables provided; the
heating fuel and the presence of air conditioning are likely examples.

**Main drivers of consumption.**

- **Household.** Among the numeric predictors, household size has the
  largest single effect in Table 8: moving from one to three residents
  adds roughly 2,100 kWh per year to the reference home. Adding a second
  refrigerator raises its predicted usage by about 1,400 kWh, likely
  capturing broader appliance ownership as well as the extra unit
  itself. Income shows a smaller positive association, whereas higher
  education has a modest negative association once income is held
  constant.
- **Dwelling.** Increasing floor area from its first to third quartile
  adds about 1,400 kWh per year alone. Because larger homes typically
  also have more rooms and windows, raising all three together adds
  about 2,400 kWh, comparable to household size, and extra rooms add
  more usage in hot climates. Structure type matters independently of
  size: holding all other characteristics equal, an apartment in a large
  building (5+ units) uses roughly 2,200 kWh less than a detached house,
  while a mobile home uses roughly 1,900 kWh more.
- **Climate and region.** Placed at each region’s median climate, the
  same reference home is predicted at 11,900 kWh in the South, 8,300 kWh
  in the Midwest, 8,000 kWh in the West and 7,600 kWh in the Northeast.
  Degree days alone do not account for these gaps, and their curves
  differ across regions (Figure 7). A plausible interpretation, though
  outside knowledge that our data cannot verify, is that region reflects
  differences in how homes are heated and cooled.

**Implications.** For an electricity supplier, the model is a
transparent way to estimate household demand from basic survey data.
Efficiency programmes would likely save the most among large detached
and mobile homes in hot regions, where usage and the extra consumption
of each room are highest, and homes with a second refrigerator are a
natural group to target, although that effect partly reflects wider
appliance ownership. Since region matters beyond degree days, regional
policies should not rely on climate alone.

**Limitations.** Because residuals remain right-skewed, the very largest
electricity users are still under-predicted; the single back-transform
correction also slightly over-predicts apartments in large buildings.
Moreover, as these estimates come from cross-sectional survey data, they
describe associations rather than causal effects. Our linear model with
region-specific climate curves and rooms by degree days predicts as
accurately as the best boosting ensemble while making every prediction
transparent and easy to explain.
