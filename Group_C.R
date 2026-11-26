###############################################################################
# TDS10 - Data Analysis for Business - Hackathon
# Group C - Hunger Games
# Members: Palleschi Riccardo (leader), Nasciuti Alice, Raimondo Eleonora
#
# Goal: predict annual household electricity consumption (KWH) in the U.S.
#       and identify its main drivers. Evaluation metric: RMSE in kWh.
#
# Usage: place train.csv, test.csv and sample_submission.csv in the working
# directory (or in a "data/" subfolder) and run this script top to bottom
# (runtime is roughly 8 minutes). Outputs submission.csv for Kaggle.
#
# Required packages (install once from the R Console before running):
# install.packages(c("glmnet", "gam", "tree", "randomForest", "gbm",
#                    "corrplot", "car", "lmtest"))
#
# Note: "## ---- name ----" lines label code chunks so knitr::read_chunk() in
# Group_C.Rmd executes this exact script rather than a separate copy.
###############################################################################


## ---- setup ----
library(splines)       # natural cubic splines via ns()
library(glmnet)        # ridge, lasso and elastic net
library(gam)           # generalised additive models
library(tree)          # regression trees and pruning
library(randomForest)  # bagging and random forests
library(gbm)           # gradient boosting
library(corrplot)      # correlation matrix plot
library(car)           # variance inflation factors via vif()
library(lmtest)        # Breusch-Pagan test via bptest()

seed <- 2026           # fixed seed reset before every random step


## ---- load-data ----
# Look for each CSV in the working directory first, then fall back to data/
find_file <- function(file_name) {
  if (file.exists(file_name)) file_name else file.path("data", file_name)
}
train_raw  <- read.csv(find_file("train.csv"))
test_raw   <- read.csv(find_file("test.csv"))
sample_sub <- read.csv(find_file("sample_submission.csv"))


## ---- inspect-data ----
print(dim(train_raw))
print(dim(test_raw))
str(train_raw)
print(summary(train_raw))

# Check for missing values, duplicate IDs and train/test ID overlap
print(colSums(is.na(train_raw)))
print(colSums(is.na(test_raw)))
print(sum(duplicated(train_raw$ID)))
print(sum(duplicated(test_raw$ID)))
print(length(intersect(train_raw$ID, test_raw$ID)))

# Inspect TEMPHOME == -2 (RECS code for no heating or no thermostat)
print(table(train_raw$TEMPHOME == -2))
print(table(train_raw$REGIONC, train_raw$TEMPHOME == -2))

# Inspect distributions of categorical and discrete coded predictors
print(table(train_raw$TYPEHUQ))
print(table(train_raw$REGIONC))
print(table(train_raw$WINDOWS))
print(table(train_raw$MONEYPY))
print(table(train_raw$NUMFRIG))


## ---- prepare-data ----
# Shared preprocessing function so train and test use identical coding
housing_labels <- c("Detached", "Mobile", "Attached", "Apt 2-4",
                    "Apt 5+")

prepare_data <- function(data, typical_temp) {
  # TYPEHUQ codes 1-5 are dwelling categories, not numbers.
  # Set single-family detached (code 2, 67% of homes) as the baseline.
  data$TYPEHUQ <- factor(data$TYPEHUQ, levels = c(2, 1, 3, 4, 5),
                         labels = housing_labels)
  # Convert region to factor with South (largest group) as baseline
  data$REGIONC <- factor(
    data$REGIONC, levels = c("SOUTH", "MIDWEST", "NORTHEAST", "WEST"),
    labels = c("South", "Midwest", "Northeast", "West"))
  # Flag TEMPHOME = -2 (no heating/thermostat) with a dummy and replace
  # -2 by the training median so it is not read as -2 degrees F
  data$NO_HEAT_CTRL <- as.numeric(data$TEMPHOME == -2)
  data$TEMPHOME[data$TEMPHOME == -2] <- typical_temp
  data
}

# Compute the replacement temperature from training rows only
typical_temp <- median(train_raw$TEMPHOME[train_raw$TEMPHOME != -2])

train <- prepare_data(train_raw, typical_temp)
test  <- prepare_data(test_raw,  typical_temp)

# Remove ID from predictors; keep test IDs for the submission file
train$ID <- NULL
test_id  <- test$ID
test$ID  <- NULL

# Verify aligned factor levels and zero NAs before modelling
stopifnot(identical(levels(train$TYPEHUQ), levels(test$TYPEHUQ)),
          identical(levels(train$REGIONC), levels(test$REGIONC)),
          !anyNA(train), !anyNA(test))


## ---- section-exploratory-data-analysis ----
# =============================================================================
# 1. EXPLORATORY DATA ANALYSIS
# =============================================================================

## ---- eda-summary-table ----
numeric_vars <- c("KWH", "TOTSQFT_EN", "TOTROOMS", "WINDOWS", "HDD65", "CDD65",
                  "NHSLDMEM", "NUMFRIG", "TEMPHOME", "MONEYPY", "EDUCATION")
summary_table <- data.frame(
  Mean   = sapply(train[numeric_vars], mean),
  SD     = sapply(train[numeric_vars], sd),
  Min    = sapply(train[numeric_vars], min),
  Median = sapply(train[numeric_vars], median),
  Max    = sapply(train[numeric_vars], max),
  Corr   = sapply(train[numeric_vars], function(x) cor(x, train$KWH))
)
print(round(summary_table, 2))

# Counts, shares, mean KWH and mean degree days for categorical predictors
frequency_of <- function(groups) {
  data.frame(Homes    = as.vector(table(groups)),
             Share    = as.vector(100 * prop.table(table(groups))),
             Mean_KWH = tapply(train$KWH, groups, mean),
             Mean_HDD = tapply(train$HDD65, groups, mean),
             Mean_CDD = tapply(train$CDD65, groups, mean))
}
type_table   <- frequency_of(train$TYPEHUQ)
region_table <- frequency_of(train$REGIONC)
print(round(type_table))
print(round(region_table))


## ---- fig-response ----
# Shared layout for three-panel figures so labels stay readable in the PDF
three_panels <- function(bottom_margin = 4.5) {
  par(mfrow = c(1, 3), mar = c(bottom_margin, 4.5, 2.5, 1), cex.lab = 1.4,
      cex.axis = 1.3, cex.main = 1.5)
}

# Axis labels are placed by hand where R would otherwise drop some of them
three_panels()
hist(train$KWH / 1000, breaks = 50, col = "grey60", border = "white",
     main = "KWH", xlab = "Thousand kWh", yaxt = "n")
axis(2, at = seq(0, 2000, by = 1000))
hist(sqrt(train$KWH), breaks = 50, col = "grey60", border = "white",
     main = "Square root of KWH", xlab = "sqrt(kWh)", xaxt = "n")
axis(1, at = seq(0, 300, by = 100))
hist(log(train$KWH), breaks = 50, col = "grey60", border = "white",
     main = "Log of KWH", xlab = "log(kWh)")


## ---- eda-response ----
skewness <- function(x) mean((x - mean(x))^3) / sd(x)^3
response_skewness <- c(raw  = skewness(train$KWH),
                       sqrt = skewness(sqrt(train$KWH)),
                       log  = skewness(log(train$KWH)))
print(round(response_skewness, 2))
print(quantile(train$KWH, c(0.01, 0.25, 0.5, 0.75, 0.99)))

# Inspect the 5 highest and 5 lowest consumers to confirm values are plausible
shown <- c("KWH", "TOTSQFT_EN", "NUMFRIG", "TYPEHUQ", "REGIONC")
print(train[order(-train$KWH)[1:5], shown])
print(train[order(train$KWH)[1:5], shown])

# Share of observations flagged by the standard 1.5 * IQR rule (Lab 2)
q1 <- quantile(train$KWH, 0.25)
q3 <- quantile(train$KWH, 0.75)
iqr_bounds <- c(q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1))
share_iqr_outliers <- mean(train$KWH < iqr_bounds[1] |
                           train$KWH > iqr_bounds[2])
print(share_iqr_outliers)


## ---- fig-home-household ----
three_panels(bottom_margin = 7.5)
boxplot(KWH / 1000 ~ TYPEHUQ, data = train, outline = FALSE, las = 2,
        col = "grey85", xlab = "", ylab = "Thousand kWh", main = "Housing type")
boxplot(KWH / 1000 ~ REGIONC, data = train, outline = FALSE, las = 2,
        col = "grey85", xlab = "", ylab = "Thousand kWh", main = "Region")
boxplot(KWH / 1000 ~ NHSLDMEM, data = train, outline = FALSE,
        col = "grey85", xlab = "Members (7 = 7 or more)",
        ylab = "Thousand kWh", main = "Household size")


## ---- fig-size-climate ----
region_colours <- c(South = "firebrick", Midwest = "steelblue",
                    Northeast = "darkgreen", West = "darkorange")

# Fit one lowess curve per region and trim to its 10th-90th percentile range
# so sparse extreme climate values do not distort the endpoints
plot_curves_by_region <- function(x_name, x_label) {
  plot(NULL, xlim = quantile(train[[x_name]], c(0.02, 0.98)), ylim = c(5, 16),
       xlab = x_label, ylab = "Thousand kWh", main = x_label)
  for (region in levels(train$REGIONC)) {
    rows  <- train$REGIONC == region
    curve <- lowess(train[[x_name]][rows], train$KWH[rows] / 1000, f = 2/3)
    keep  <- curve$x >= quantile(train[[x_name]][rows], 0.10) &
             curve$x <= quantile(train[[x_name]][rows], 0.90)
    lines(curve$x[keep], curve$y[keep], col = region_colours[region], lwd = 2)
  }
}

three_panels()
plot(train$TOTSQFT_EN, train$KWH / 1000, pch = 16, cex = 0.3, col = "grey70",
     xlim = c(0, 8000), ylim = c(0, 40), xlab = "Floor area (square feet)",
     ylab = "Thousand kWh", main = "Floor area")
lines(lowess(train$TOTSQFT_EN, train$KWH / 1000, f = 0.3), lwd = 2)
plot_curves_by_region("CDD65", "Cooling degree days")
legend("bottomright", legend = names(region_colours), col = region_colours,
       lwd = 2, bty = "n", cex = 1.2)
plot_curves_by_region("HDD65", "Heating degree days")


## ---- fig-correlation ----
predictor_cor <- cor(train[setdiff(numeric_vars, "KWH")])
corrplot(predictor_cor, method = "color", type = "lower", diag = FALSE,
         addCoef.col = "black", number.cex = 0.72, tl.col = "black",
         tl.cex = 0.85, mar = c(0, 0, 0, 0))


## ---- eda-extra ----
# Extra exploratory checks kept in the script and omitted from the report
print(round(cor(train[numeric_vars]), 2))
print(round(tapply(train$KWH, train$WINDOWS, mean)))
print(round(tapply(train$KWH, train$MONEYPY, mean)))
print(round(tapply(train$KWH, train$EDUCATION, mean)))
print(round(tapply(train$KWH, train$NUMFRIG, mean)))
print(round(tapply(train$KWH, train$TOTROOMS, mean)))
print(round(tapply(train$KWH, train$NHSLDMEM, mean)))
print(round(tapply(train$KWH, train$NO_HEAT_CTRL, mean)))
print(round(tapply(train$KWH, list(train$REGIONC, train$TYPEHUQ), mean)))
# Within-region correlations between KWH and heating/cooling degree days
print(round(sapply(split(train, train$REGIONC), function(d)
  c(CDD65 = cor(d$KWH, d$CDD65), HDD65 = cor(d$KWH, d$HDD65))), 2))


## ---- section-validation-design ----
# =============================================================================
# 2. VALIDATION DESIGN
# =============================================================================

## ---- validation-design ----
# Split training data: 80% for CV fitting/tuning, 20% held untouched
# until the final validation check
set.seed(seed)
n <- nrow(train)
valid_rows <- sample(n, round(0.2 * n))
train_part <- train[-valid_rows, ]
valid_part <- train[valid_rows, ]

# Shared 10-fold CV split: using identical folds removes split noise
# so models can be compared fold by fold
K <- 10
set.seed(seed)
fold_id <- sample(rep(1:K, length.out = nrow(train_part)))


## ---- helpers ----
rmse <- function(observed, predicted) {
  sqrt(mean((observed - predicted)^2))
}

# Back-transform sqrt(KWH) predictions to kWh. Simply squaring gives a
# downward bias because E[Y] = E[sqrt(Y)]^2 + Var(sqrt(Y)); adding the
# fitted model's mean squared residual corrects this bias.
sqrt_to_kwh <- function(pred_sqrt, resid_sqrt) {
  pred_sqrt^2 + mean(resid_sqrt^2)
}


## ---- cv-function ----
# Predict in kWh from an lm fitted on raw, sqrt or log KWH.
# For log(KWH), multiplying by mean(exp(resid)) applies the smearing correction.
lm_pred_kwh <- function(fit, new_data, response, correct = TRUE) {
  pred <- predict(fit, newdata = new_data)
  if (response == "sqrt") {
    pred <- if (correct) sqrt_to_kwh(pred, resid(fit)) else pred^2
  }
  if (response == "log") {
    pred <- if (correct) exp(pred) * mean(exp(resid(fit))) else exp(pred)
  }
  pred
}

# Reusable K-fold CV wrapper for lm(); always returns fold RMSEs in kWh.
# scored_up_to caps KWH for held-out scoring (fitting always uses all rows)
# to check sensitivity to the largest consumers.
response_text <- c(raw = "KWH", sqrt = "sqrt(KWH)", log = "log(KWH)")

cv_lm <- function(predictors, response = "sqrt", correct = TRUE,
                  scored_up_to = Inf) {
  model_formula <- as.formula(paste(response_text[response], "~", predictors))
  fold_rmse <- rep(NA, K)
  for (j in 1:K) {
    fit_data <- train_part[fold_id != j, ]
    held_out <- train_part[fold_id == j, ]
    held_out <- held_out[held_out$KWH <= scored_up_to, ]
    fit <- lm(model_formula, data = fit_data)
    fold_rmse[j] <- rmse(held_out$KWH,
                         lm_pred_kwh(fit, held_out, response, correct))
  }
  fold_rmse
}

# Out-of-fold kWh predictions for a sqrt(KWH) linear model (each fold
# predicted from a fit excluding that fold)
out_of_fold_kwh <- function(predictors) {
  model_formula <- as.formula(paste("sqrt(KWH) ~", predictors))
  pred <- rep(NA, nrow(train_part))
  for (j in 1:K) {
    fit <- lm(model_formula, data = train_part[fold_id != j, ])
    pred[fold_id == j] <- lm_pred_kwh(fit, train_part[fold_id == j, ], "sqrt")
  }
  pred
}

# Container storing the K fold RMSEs of every candidate model
cv_results <- list()


## ---- section-linear-models ----
# =============================================================================
# 3. LINEAR MODELS, RESPONSE SCALE AND OUTLIERS
# =============================================================================

## ---- baseline ----
# Additive linear specification with all predictors
main_effects <- "TOTSQFT_EN + TOTROOMS + WINDOWS + HDD65 + CDD65 + NHSLDMEM +
                 NUMFRIG + TEMPHOME + MONEYPY + EDUCATION + TYPEHUQ + REGIONC +
                 NO_HEAT_CTRL"

# Null benchmark: predict the training-fold mean KWH for every household
cv_results[["Mean of KWH"]] <- sapply(1:K, function(j)
  rmse(train_part$KWH[fold_id == j], mean(train_part$KWH[fold_id != j])))

lm_raw <- lm(as.formula(paste("KWH ~", main_effects)), data = train_part)
print(summary(lm_raw))
# car::vif() returns generalised VIFs because of the factors; squaring
# GVIF^(1/(2*Df)) gives a value comparable with the VIF of a 1-df term
vif_table <- vif(lm_raw)
comparable_vif <- vif_table[, "GVIF^(1/(2*Df))"]^2
print(round(vif_table, 2))
print(round(comparable_vif, 2))


## ---- response-scale ----
# Compare raw, sqrt and log response scales (Week 5) with and without the
# back-transformation correction, evaluated on the same folds in kWh
cv_results[["Linear, raw KWH"]]  <- cv_lm(main_effects, "raw")
cv_results[["Linear, sqrt KWH"]] <- cv_lm(main_effects, "sqrt")
cv_results[["Linear, log KWH"]]  <- cv_lm(main_effects, "log")
cv_sqrt_uncorrected <- cv_lm(main_effects, "sqrt", correct = FALSE)
cv_log_uncorrected  <- cv_lm(main_effects, "log",  correct = FALSE)

gain_vs_raw <- function(fold_rmse) {
  difference <- fold_rmse - cv_results[["Linear, raw KWH"]]
  c(mean(difference), sd(difference) / sqrt(K), sum(difference < 0))
}
scale_table <- data.frame(
  Uncorrected = c(mean(cv_results[["Linear, raw KWH"]]),
                  mean(cv_sqrt_uncorrected), mean(cv_log_uncorrected)),
  Corrected   = c(mean(cv_results[["Linear, raw KWH"]]),
                  mean(cv_results[["Linear, sqrt KWH"]]),
                  mean(cv_results[["Linear, log KWH"]])),
  rbind(gain_vs_raw(cv_results[["Linear, raw KWH"]]),
        gain_vs_raw(cv_results[["Linear, sqrt KWH"]]),
        gain_vs_raw(cv_results[["Linear, log KWH"]])),
  row.names = c("Raw KWH", "Square root", "Log")
)
names(scale_table)[3:5] <- c("Gain", "SE_gain", "Folds_better")
print(round(scale_table, 1))

# Repeat the comparison excluding the largest consumers from held-out scoring
# (models are still fitted on all rows) to test dependence on extreme homes
extreme_kwh <- 60000
n_extreme <- sum(train_part$KWH > extreme_kwh)
cv_raw_no_extremes <- cv_lm(main_effects, "raw", scored_up_to = extreme_kwh)
gain_without_extremes <- function(response) {
  difference <- cv_lm(main_effects, response, scored_up_to = extreme_kwh) -
    cv_raw_no_extremes
  c(Gain = mean(difference), SE_gain = sd(difference) / sqrt(K),
    Folds_better = sum(difference < 0))
}
scale_without_extremes <- rbind("Square root" = gain_without_extremes("sqrt"),
                                "Log"         = gain_without_extremes("log"))
print(n_extreme)
print(round(scale_without_extremes, 1))

# Correlation between the log-vs-sqrt RMSE gap and each fold's maximum KWH
largest_in_fold <- tapply(train_part$KWH, fold_id, max)
print(cor(cv_results[["Linear, log KWH"]] - cv_results[["Linear, sqrt KWH"]],
          largest_in_fold))


## ---- scale-diagnostics ----
lm_sqrt <- lm(as.formula(paste("sqrt(KWH) ~", main_effects)), data = train_part)
lm_log  <- lm(as.formula(paste("log(KWH) ~",  main_effects)), data = train_part)

# Check homoskedasticity (Breusch-Pagan) and residual skewness across scales
scale_diagnostics <- data.frame(
  BP_statistic = c(bptest(lm_raw)$statistic, bptest(lm_sqrt)$statistic,
                   bptest(lm_log)$statistic),
  Residual_skewness = c(skewness(resid(lm_raw)), skewness(resid(lm_sqrt)),
                        skewness(resid(lm_log))),
  row.names = c("Raw KWH", "Square root", "Log")
)
print(round(scale_diagnostics, 2))


## ---- fig-scale-diagnostics ----
three_panels()
plot(fitted(lm_raw) / 1000, resid(lm_raw) / 1000, pch = 16, cex = 0.3,
     col = "grey60", xlab = "Fitted values (thousand kWh)",
     ylab = "Residuals (thousand kWh)", main = "Raw KWH")
abline(h = 0, lty = 2)
residual_ticks <- seq(-100, 100, by = 100)
plot(fitted(lm_sqrt), resid(lm_sqrt), pch = 16, cex = 0.3, col = "grey60",
     xlab = "Fitted values (sqrt kWh)", ylab = "Residuals (sqrt kWh)",
     main = "Square root of KWH", yaxt = "n")
axis(2, at = residual_ticks)
abline(h = 0, lty = 2)
qqnorm(resid(lm_sqrt), pch = 16, cex = 0.3, col = "grey60",
       main = "Q-Q plot, square root", yaxt = "n")
axis(2, at = residual_ticks)
qqline(resid(lm_sqrt), col = "red")


## ---- outliers ----
# Test whether trimming extreme households helps out-of-sample accuracy.
# Each filter is computed strictly inside the training fold (no leakage), while
# RMSE is scored on the full held-out fold because test data are not trimmed.
studentized <- rstudent(lm_sqrt)
leverage_limit <- 2 * length(coef(lm_sqrt)) / nrow(train_part)
print(c(above_3 = sum(abs(studentized) > 3),
        leverage_rule = sum(hatvalues(lm_sqrt) > leverage_limit)))

# Compute studentized residuals on the fitted square-root scale
keep_under_40k <- function(d) d$KWH <= 40000
keep_rstudent <- function(d) {
  abs(rstudent(lm(as.formula(paste("sqrt(KWH) ~", main_effects)),
                  data = d))) <= 3
}
keep_iqr <- function(d) {
  q1_d <- quantile(d$KWH, 0.25)
  q3_d <- quantile(d$KWH, 0.75)
  d$KWH >= q1_d - 1.5 * (q3_d - q1_d) & d$KWH <= q3_d + 1.5 * (q3_d - q1_d)
}

cv_lm_trimmed <- function(keep_fn) {
  fold_rmse <- rep(NA, K)
  for (j in 1:K) {
    fit_data <- train_part[fold_id != j, ]
    held_out <- train_part[fold_id == j, ]
    fit_data <- fit_data[keep_fn(fit_data), ]
    fit <- lm(as.formula(paste("sqrt(KWH) ~", main_effects)), data = fit_data)
    fold_rmse[j] <- rmse(held_out$KWH, lm_pred_kwh(fit, held_out, "sqrt"))
  }
  fold_rmse
}
outlier_rules <- list("Keep all rows" = function(d) rep(TRUE, nrow(d)),
                      "Drop KWH > 40,000" = keep_under_40k,
                      "Drop |studentized residual| > 3" = keep_rstudent,
                      "Drop IQR-rule outliers" = keep_iqr)
outlier_results <- lapply(outlier_rules, cv_lm_trimmed)
outlier_differences <- sapply(outlier_results, function(fold_rmse)
  fold_rmse - outlier_results[["Keep all rows"]])
outlier_table <- data.frame(
  Rows_dropped = sapply(outlier_rules, function(rule) sum(!rule(train_part))),
  CV_RMSE      = sapply(outlier_results, mean),
  Difference   = colMeans(outlier_differences),
  SE           = apply(outlier_differences, 2, sd) / sqrt(K)
)
print(round(outlier_table, 1))


## ---- variable-forms ----
# Check one-at-a-time functional forms on the sqrt scale: factors or splines
# for ordered codes, capped NUMFRIG, and nonlinear terms for size and climate
replace_term <- function(old_term, new_term) {
  sub(old_term, new_term, main_effects, fixed = TRUE)
}
alternative_forms <- c(
  "WINDOWS as factor"        = replace_term("WINDOWS", "factor(WINDOWS)"),
  "EDUCATION as factor"      = replace_term("EDUCATION", "factor(EDUCATION)"),
  "MONEYPY as factor"        = replace_term("MONEYPY", "factor(MONEYPY)"),
  "MONEYPY as spline"        = replace_term("MONEYPY", "ns(MONEYPY, 3)"),
  "NHSLDMEM as factor"       = replace_term("NHSLDMEM", "factor(NHSLDMEM)"),
  "NHSLDMEM as spline"       = replace_term("NHSLDMEM", "ns(NHSLDMEM, 3)"),
  "NUMFRIG capped at 4"      = replace_term("NUMFRIG", "pmin(NUMFRIG, 4)"),
  "log(TOTSQFT_EN)"          = replace_term("TOTSQFT_EN", "log(TOTSQFT_EN)"),
  "TOTSQFT_EN, degree 2"     = replace_term("TOTSQFT_EN",
                                            "poly(TOTSQFT_EN, 2)"),
  "TOTSQFT_EN as spline"     = replace_term("TOTSQFT_EN", "ns(TOTSQFT_EN, 4)"),
  "TOTROOMS as spline"       = replace_term("TOTROOMS", "ns(TOTROOMS, 3)"),
  "TEMPHOME as spline"       = replace_term("TEMPHOME", "ns(TEMPHOME, 3)"),
  "Degree days as splines"   = replace_term("HDD65 + CDD65",
                                            "ns(HDD65, 3) + ns(CDD65, 3)")
)
form_results <- lapply(alternative_forms, cv_lm)

# Paired fold-by-fold differences against a reference model (negative = better)
difference_table <- function(results, reference) {
  differences <- sapply(results, function(fold_rmse) fold_rmse - reference)
  data.frame(CV_RMSE    = sapply(results, mean),
             Difference = colMeans(differences),
             SE         = apply(differences, 2, sd) / sqrt(K))
}
form_table <- difference_table(form_results, cv_results[["Linear, sqrt KWH"]])
print(round(form_table, 1))


## ---- climate-by-region ----
# EDA showed degree-day curves differ by region; test linear, quadratic and
# natural spline interactions with REGIONC while keeping other terms linear
linear_part <- "TOTSQFT_EN + TOTROOMS + WINDOWS + NHSLDMEM + NUMFRIG +
                TEMPHOME + MONEYPY + EDUCATION + TYPEHUQ + NO_HEAT_CTRL"

climate_forms <- c(
  "Straight lines by region" = "HDD65 * REGIONC + CDD65 * REGIONC",
  "Degree 2 by region" = "poly(HDD65, 2) * REGIONC + poly(CDD65, 2) * REGIONC",
  "Splines df 2 by region" = "ns(HDD65, 2) * REGIONC + ns(CDD65, 2) * REGIONC",
  "Splines df 3 by region" = "ns(HDD65, 3) * REGIONC + ns(CDD65, 3) * REGIONC",
  "Splines df 4 by region" = "ns(HDD65, 4) * REGIONC + ns(CDD65, 4) * REGIONC"
)
climate_results <- lapply(climate_forms, function(climate_terms)
  cv_lm(paste(linear_part, "+", climate_terms)))
climate_table <- difference_table(climate_results,
                                  cv_results[["Linear, sqrt KWH"]])
print(round(climate_table, 1))

climate_curves <- paste(linear_part, "+",
                        climate_forms["Splines df 3 by region"])
cv_results[["Linear + climate curves by region"]] <-
  climate_results[["Splines df 3 by region"]]

# Nested F test comparing plain sqrt linear model vs region-specific splines
fit_climate_curves <- lm(as.formula(paste("sqrt(KWH) ~", climate_curves)),
                         data = train_part)
print(anova(lm_sqrt, fit_climate_curves))

# Test interacting each dwelling-size measure with both degree-day variables
# on top of the regional climate curves
size_by_climate <- c(
  "Rooms by degree days"      = "TOTROOMS:CDD65 + TOTROOMS:HDD65",
  "Floor area by degree days" = "TOTSQFT_EN:CDD65 + TOTSQFT_EN:HDD65",
  "Windows by degree days"    = "WINDOWS:CDD65 + WINDOWS:HDD65"
)
size_predictors <- sapply(size_by_climate, function(size_terms)
  paste(climate_curves, "+", size_terms))
size_results <- lapply(size_predictors, cv_lm)
size_table <- difference_table(
  size_results, cv_results[["Linear + climate curves by region"]])
size_table$Folds_better <- sapply(size_results, function(fold_rmse)
  sum(fold_rmse < cv_results[["Linear + climate curves by region"]]))
print(round(size_table, 1))

# Compare rooms vs floor area by paired CV difference, then score both gains
# without the largest consumers (as done for the response scale)
rooms_vs_floor_area <- size_results[["Floor area by degree days"]] -
  size_results[["Rooms by degree days"]]
print(c(Difference = mean(rooms_vs_floor_area),
        SE = sd(rooms_vs_floor_area) / sqrt(K)))
cv_curves_no_extremes <- cv_lm(climate_curves, scored_up_to = extreme_kwh)
size_without_extremes <- t(sapply(size_predictors[1:2], function(predictors) {
  difference <- cv_lm(predictors, scored_up_to = extreme_kwh) -
    cv_curves_no_extremes
  c(Gain = mean(difference), SE_gain = sd(difference) / sqrt(K),
    Folds_better = sum(difference < 0))
}))
print(round(size_without_extremes, 1))

# Chosen specification: regional climate curves plus rooms by degree days
chosen_name <- "Climate curves + rooms by climate"
chosen_predictors <- size_predictors[["Rooms by degree days"]]
cv_results[[chosen_name]] <- size_results[["Rooms by degree days"]]
fit_chosen <- lm(as.formula(paste("sqrt(KWH) ~", chosen_predictors)),
                 data = train_part)
print(anova(fit_climate_curves, fit_chosen))

# Check whether further domain-plausible interactions improve on the chosen
# specification; Extra_terms counts the coefficients each one adds
extra_interactions <- c(
  "Floor area curve by housing type" = sub(
    "TOTSQFT_EN", "ns(TOTSQFT_EN, 4) * TYPEHUQ", chosen_predictors,
    fixed = TRUE),
  "Housing type by region" = paste(chosen_predictors, "+ TYPEHUQ:REGIONC"),
  "Income by degree days" = paste(chosen_predictors,
                                  "+ MONEYPY:CDD65 + MONEYPY:HDD65"),
  "Household size by housing type" = paste(chosen_predictors,
                                           "+ NHSLDMEM:TYPEHUQ"),
  "Refrigerators by region" = paste(chosen_predictors, "+ NUMFRIG:REGIONC")
)
interaction_results <- lapply(extra_interactions, cv_lm)
interaction_table <- difference_table(interaction_results,
                                      cv_results[[chosen_name]])
count_coefficients <- function(predictors) {
  length(coef(lm(as.formula(paste("sqrt(KWH) ~", predictors)),
                 data = train_part)))
}
interaction_table$Extra_terms <-
  sapply(extra_interactions, count_coefficients) - length(coef(fit_chosen))
print(round(interaction_table, 1))


## ---- section-model-selection-and-regularisation ----
# =============================================================================
# 4. SUBSET SELECTION AND REGULARISATION
# =============================================================================

## ---- stepwise ----
# Forward and backward stepwise selection by RSS (Lab 8). Selection is repeated
# inside each CV fold so the held-out fold never influences which terms enter.
candidate_terms <- c("TOTSQFT_EN", "TOTROOMS", "WINDOWS", "HDD65", "CDD65",
                     "NHSLDMEM", "NUMFRIG", "TEMPHOME", "MONEYPY", "EDUCATION",
                     "TYPEHUQ", "REGIONC", "NO_HEAT_CTRL")
p <- length(candidate_terms)

make_formula <- function(terms) {
  if (length(terms) == 0) terms <- "1"
  as.formula(paste("sqrt(KWH) ~", paste(terms, collapse = " + ")))
}
rss_of <- function(terms, data) {
  sum(resid(lm(make_formula(terms), data = data))^2)
}

forward_selection <- function(data) {
  selected <- character(0)
  path <- vector("list", p + 1)
  path[[1]] <- selected                      # intercept-only model (k = 0)
  for (k in 1:p) {
    remaining <- setdiff(candidate_terms, selected)
    rss <- sapply(remaining, function(term) rss_of(c(selected, term), data))
    selected <- c(selected, remaining[which.min(rss)])
    path[[k + 1]] <- selected
  }
  path
}

backward_selection <- function(data) {
  current <- candidate_terms
  path <- vector("list", p + 1)
  path[[p + 1]] <- current                   # full model (k = p)
  for (k in p:1) {
    rss <- sapply(current, function(term) rss_of(setdiff(current, term), data))
    current <- setdiff(current, names(which.min(rss)))
    path[[k]] <- current
  }
  path
}

forward_fold_rmse  <- matrix(NA, K, p + 1)
backward_fold_rmse <- matrix(NA, K, p + 1)
for (j in 1:K) {
  fit_data <- train_part[fold_id != j, ]
  held_out <- train_part[fold_id == j, ]
  forward_path  <- forward_selection(fit_data)
  backward_path <- backward_selection(fit_data)
  for (k in 0:p) {
    fit <- lm(make_formula(forward_path[[k + 1]]), data = fit_data)
    forward_fold_rmse[j, k + 1] <- rmse(
      held_out$KWH, sqrt_to_kwh(predict(fit, newdata = held_out), resid(fit)))
    fit <- lm(make_formula(backward_path[[k + 1]]), data = fit_data)
    backward_fold_rmse[j, k + 1] <- rmse(
      held_out$KWH, sqrt_to_kwh(predict(fit, newdata = held_out), resid(fit)))
  }
}
stepwise_table <- data.frame(Predictors = 0:p,
                             Forward    = colMeans(forward_fold_rmse),
                             Backward   = colMeans(backward_fold_rmse))
print(round(stepwise_table))

best_forward_size <- which.min(stepwise_table$Forward) - 1
best_backward_size <- which.min(stepwise_table$Backward) - 1
cv_results[["Forward stepwise"]]  <- forward_fold_rmse[, best_forward_size + 1]
cv_results[["Backward stepwise"]] <-
  backward_fold_rmse[, best_backward_size + 1]

# Forward entry order on the full training part (for reporting)
forward_order <- forward_selection(train_part)[[p + 1]]
print(forward_order)


## ---- regularisation ----
# Ridge (alpha = 0), elastic net (0.5) and lasso (1) on sqrt(KWH), evaluated
# first on main effects and then on all pairwise interactions
x_main  <- model.matrix(as.formula(paste("KWH ~", main_effects)),
                        train_part)[, -1]
x_inter <- model.matrix(as.formula(paste("KWH ~ (", main_effects, ")^2")),
                        train_part)[, -1]
y_sqrt  <- sqrt(train_part$KWH)
lambda_grid <- 10^seq(2, -4, length.out = 70)

# Tune lambda with cv.glmnet on the shared folds (Lab 9), then score the
# selected lambda in kWh with the sqrt correction (fit each fold along the
# full lambda path, as glmnet recommends, and predict at lambda.min)
cv_glmnet_kwh <- function(x, alpha) {
  cv_fit <- cv.glmnet(x, y_sqrt, alpha = alpha, lambda = lambda_grid,
                      foldid = fold_id)
  fold_rmse <- rep(NA, K)
  for (j in 1:K) {
    fit_rows <- fold_id != j
    fit <- glmnet(x[fit_rows, ], y_sqrt[fit_rows], alpha = alpha,
                  lambda = lambda_grid)
    resid_sqrt <- y_sqrt[fit_rows] -
      predict(fit, x[fit_rows, ], s = cv_fit$lambda.min)
    pred_kwh   <- sqrt_to_kwh(
      predict(fit, x[!fit_rows, ], s = cv_fit$lambda.min), resid_sqrt)
    fold_rmse[j] <- rmse(train_part$KWH[!fit_rows], pred_kwh)
  }
  list(lambda = cv_fit$lambda.min, fold_rmse = fold_rmse,
       nonzero = sum(coef(cv_fit, s = "lambda.min")[-1] != 0))
}

ridge_main  <- cv_glmnet_kwh(x_main, 0)
enet_main   <- cv_glmnet_kwh(x_main, 0.5)
lasso_main  <- cv_glmnet_kwh(x_main, 1)
ridge_inter <- cv_glmnet_kwh(x_inter, 0)
enet_inter  <- cv_glmnet_kwh(x_inter, 0.5)
lasso_inter <- cv_glmnet_kwh(x_inter, 1)

cv_results[["Ridge, main effects"]]       <- ridge_main$fold_rmse
cv_results[["Elastic net, main effects"]] <- enet_main$fold_rmse
cv_results[["Lasso, main effects"]]       <- lasso_main$fold_rmse
cv_results[["Ridge, all interactions"]]       <- ridge_inter$fold_rmse
cv_results[["Elastic net, all interactions"]] <- enet_inter$fold_rmse
cv_results[["Lasso, all interactions"]]       <- lasso_inter$fold_rmse

regularisation_table <- data.frame(
  Columns = rep(c(ncol(x_main), ncol(x_inter)), each = 3),
  Lambda  = c(ridge_main$lambda, enet_main$lambda, lasso_main$lambda,
              ridge_inter$lambda, enet_inter$lambda, lasso_inter$lambda),
  Nonzero = c(ridge_main$nonzero, enet_main$nonzero, lasso_main$nonzero,
              ridge_inter$nonzero, enet_inter$nonzero, lasso_inter$nonzero),
  row.names = c("Ridge, main effects", "Elastic net, main effects",
                "Lasso, main effects", "Ridge, all interactions",
                "Elastic net, all interactions", "Lasso, all interactions")
)
print(regularisation_table)


## ---- section-non-linear-models ----
# =============================================================================
# 5. GENERALISED ADDITIVE MODEL
# =============================================================================

## ---- gam ----
# Additive GAM with smoothing splines on continuous predictors (Lab 10)
gam_formula <- sqrt(KWH) ~ s(TOTSQFT_EN, 4) + s(HDD65, 4) + s(CDD65, 4) +
  s(NHSLDMEM, 3) + s(MONEYPY, 3) + s(TOTROOMS, 3) + s(TEMPHOME, 3) +
  WINDOWS + NUMFRIG + EDUCATION + TYPEHUQ + REGIONC + NO_HEAT_CTRL

gam_fold_rmse <- rep(NA, K)
for (j in 1:K) {
  fit_data <- train_part[fold_id != j, ]
  held_out <- train_part[fold_id == j, ]
  fit <- gam(gam_formula, data = fit_data)
  gam_fold_rmse[j] <- rmse(
    held_out$KWH, sqrt_to_kwh(predict(fit, newdata = held_out), resid(fit)))
}
cv_results[["GAM, additive"]] <- gam_fold_rmse


## ---- section-tree-based-methods ----
# =============================================================================
# 6. TREE-BASED METHODS
# =============================================================================

## ---- tree-data ----
# Store sqrt(KWH) as an explicit response column for tree/forest/gbm formulas
tree_part <- train_part
tree_part$SQRT_KWH <- sqrt(tree_part$KWH)
tree_part$KWH <- NULL


## ---- tree ----
# Grow a deep regression tree inside each fold (several hundred leaves, so
# every candidate size exists in every fold) and prune to candidate sizes
tree_sizes <- c(3, 5, 8, 12, 20, 40, 80, 120, 160)
tree_fold_rmse <- matrix(NA, K, length(tree_sizes))
for (j in 1:K) {
  fit_data <- tree_part[fold_id != j, ]
  held_out <- tree_part[fold_id == j, ]
  observed <- train_part$KWH[fold_id == j]
  large_tree <- tree(SQRT_KWH ~ ., data = fit_data,
                     control = tree.control(nrow(fit_data), mindev = 0.0002))
  for (s in seq_along(tree_sizes)) {
    pruned <- prune.tree(large_tree, best = tree_sizes[s])
    resid_sqrt <- fit_data$SQRT_KWH - predict(pruned, newdata = fit_data)
    tree_fold_rmse[j, s] <- rmse(
      observed, sqrt_to_kwh(predict(pruned, newdata = held_out), resid_sqrt))
  }
}
tree_table <- data.frame(Leaves  = tree_sizes,
                         CV_RMSE = colMeans(tree_fold_rmse))
print(round(tree_table))
best_tree_column <- which.min(tree_table$CV_RMSE)
best_tree_size <- tree_sizes[best_tree_column]
cv_results[["Pruned regression tree"]] <- tree_fold_rmse[, best_tree_column]


## ---- random-forest ----
# Tune mtry (predictors sampled per split; mtry = 13 is bagging) via OOB error
# in kWh. fit$predicted stores out-of-bag predictions on the sqrt scale.
n_trees_forest <- 300
mtry_values <- c(2, 3, 4, 6, 13)
oob_rmse <- rep(NA, length(mtry_values))
for (m in seq_along(mtry_values)) {
  set.seed(seed)
  fit <- randomForest(SQRT_KWH ~ ., data = tree_part, mtry = mtry_values[m],
                      ntree = n_trees_forest)
  oob_rmse[m] <- rmse(train_part$KWH, sqrt_to_kwh(
    fit$predicted, tree_part$SQRT_KWH - fit$predicted))
}
forest_table <- data.frame(mtry = mtry_values, OOB_RMSE = oob_rmse)
print(round(forest_table))
best_mtry <- mtry_values[which.min(oob_rmse)]

# Evaluate the selected mtry on the shared 10 folds. Use OOB residuals for the
# back-transform correction because forests fit training rows almost perfectly
# (the regression tree and boosting use training residuals).
forest_fold_rmse <- rep(NA, K)
for (j in 1:K) {
  fit_data <- tree_part[fold_id != j, ]
  held_out <- tree_part[fold_id == j, ]
  set.seed(seed + j)
  fit <- randomForest(SQRT_KWH ~ ., data = fit_data, mtry = best_mtry,
                      ntree = n_trees_forest)
  forest_fold_rmse[j] <- rmse(
    train_part$KWH[fold_id == j],
    sqrt_to_kwh(predict(fit, newdata = held_out),
                fit_data$SQRT_KWH - fit$predicted))
}
cv_results[["Random forest"]] <- forest_fold_rmse


## ---- boosting ----
# Tune interaction depth (1, 2, 4) and tree count (50..1500) at shrinkage 0.05
# on the shared folds; n.cores = 1 keeps results deterministic
tree_counts <- seq(50, 1500, by = 50)
depths <- c(1, 2, 4)
boosting_fold_rmse <- array(NA, c(K, length(depths), length(tree_counts)))
for (d in seq_along(depths)) {
  for (j in 1:K) {
    fit_data <- tree_part[fold_id != j, ]
    held_out <- tree_part[fold_id == j, ]
    set.seed(seed + j)
    fit <- gbm(SQRT_KWH ~ ., data = fit_data, distribution = "gaussian",
               n.trees = max(tree_counts), interaction.depth = depths[d],
               shrinkage = 0.05, n.cores = 1)
    pred_fit  <- predict(fit, newdata = fit_data, n.trees = tree_counts)
    pred_held <- predict(fit, newdata = held_out, n.trees = tree_counts)
    for (b in seq_along(tree_counts)) {
      boosting_fold_rmse[j, d, b] <- rmse(
        train_part$KWH[fold_id == j],
        sqrt_to_kwh(pred_held[, b], fit_data$SQRT_KWH - pred_fit[, b]))
    }
  }
}
boosting_cv <- apply(boosting_fold_rmse, c(2, 3), mean)   # mean over K folds
boosting_table <- data.frame(
  Depth = depths,
  Best_trees = tree_counts[apply(boosting_cv, 1, which.min)],
  CV_RMSE = apply(boosting_cv, 1, min)
)
print(round(boosting_table))
for (d in seq_along(depths)) {
  cv_results[[paste0("Boosting, depth ", depths[d])]] <-
    boosting_fold_rmse[, d, which.min(boosting_cv[d, ])]
}
best_depth <- depths[which.min(boosting_table$CV_RMSE)]
best_trees <- boosting_table$Best_trees[which.min(boosting_table$CV_RMSE)]


## ---- section-comparison-and-choice-of-the-final-model ----
# =============================================================================
# 7. MODEL COMPARISON, VALIDATION AND DIAGNOSTICS
# =============================================================================

## ---- comparison ----
fold_matrix <- do.call(rbind, cv_results)                 # rows = models
difference_from_chosen <- sweep(fold_matrix, 2, cv_results[[chosen_name]])
comparison <- data.frame(
  CV_RMSE    = rowMeans(fold_matrix),
  SE         = apply(fold_matrix, 1, sd) / sqrt(K),
  Difference = rowMeans(difference_from_chosen),
  SE_diff    = apply(difference_from_chosen, 1, sd) / sqrt(K)
)
comparison <- comparison[order(comparison$CV_RMSE), ]
print(round(comparison, 1))

# Decision rule: keep the simpler interpretable model unless a more complex one
# lowers CV RMSE by more than one SE of the paired fold-by-fold difference and
# by enough to justify the added complexity
better_than_chosen <- rownames(comparison)[
  comparison$Difference < 0 & abs(comparison$Difference) > comparison$SE_diff]
print(better_than_chosen)


## ---- validation-check ----
# Single check on the untouched 20% validation set for the benchmark, plain
# sqrt linear model, regional climate curves, chosen model and best boosting
fit_linear <- lm_sqrt
set.seed(seed)
fit_boosting <- gbm(SQRT_KWH ~ ., data = tree_part, distribution = "gaussian",
                    n.trees = best_trees, interaction.depth = best_depth,
                    shrinkage = 0.05, n.cores = 1)

valid_pred_linear <- sqrt_to_kwh(predict(fit_linear, newdata = valid_part),
                                 resid(fit_linear))
valid_pred_curves <- sqrt_to_kwh(
  predict(fit_climate_curves, newdata = valid_part), resid(fit_climate_curves))
valid_pred_chosen <- sqrt_to_kwh(predict(fit_chosen, newdata = valid_part),
                                 resid(fit_chosen))
valid_pred_boosting <- sqrt_to_kwh(
  predict(fit_boosting, newdata = valid_part, n.trees = best_trees),
  tree_part$SQRT_KWH -
    predict(fit_boosting, newdata = tree_part, n.trees = best_trees))

validation_table <- data.frame(
  CV_RMSE = c(mean(cv_results[["Mean of KWH"]]),
              mean(cv_results[["Linear, sqrt KWH"]]),
              mean(cv_results[["Linear + climate curves by region"]]),
              mean(cv_results[[chosen_name]]),
              min(boosting_table$CV_RMSE)),
  Validation_RMSE = c(rmse(valid_part$KWH, mean(train_part$KWH)),
                      rmse(valid_part$KWH, valid_pred_linear),
                      rmse(valid_part$KWH, valid_pred_curves),
                      rmse(valid_part$KWH, valid_pred_chosen),
                      rmse(valid_part$KWH, valid_pred_boosting)),
  row.names = c("Mean of KWH", "Linear, sqrt KWH",
                "Linear + climate curves by region", chosen_name,
                paste0("Boosting, depth ", best_depth))
)
print(round(validation_table))
valid_r2 <- 1 - sum((valid_part$KWH - valid_pred_chosen)^2) /
  sum((valid_part$KWH - mean(valid_part$KWH))^2)
print(valid_r2)

# Extreme consumers in each part: explains why every model scores a lower
# RMSE on the validation part than in CV
extreme_counts <- c(Training_part   = sum(train_part$KWH > extreme_kwh),
                    Validation_part = sum(valid_part$KWH > extreme_kwh))
print(extreme_counts)


## ---- diagnostics ----
# Residual checks on the training part for the chosen model
chosen_diagnostics <- c(
  BP_statistic      = unname(bptest(fit_chosen)$statistic),
  BP_df             = unname(bptest(fit_chosen)$parameter),
  Residual_skewness = skewness(resid(fit_chosen)),
  Share_above_3     = mean(abs(rstudent(fit_chosen)) > 3),
  Max_leverage      = max(hatvalues(fit_chosen)),
  Max_cooks         = max(cooks.distance(fit_chosen))
)
print(round(chosen_diagnostics, 3))

# Check for systematic bias across regions and housing types on validation data
valid_error <- valid_part$KWH - valid_pred_chosen
error_by_region <- data.frame(
  Mean_error = tapply(valid_error, valid_part$REGIONC, mean),
  RMSE = tapply(valid_error, valid_part$REGIONC, function(e) sqrt(mean(e^2))))
error_by_type <- data.frame(
  Mean_error = tapply(valid_error, valid_part$TYPEHUQ, mean),
  RMSE = tapply(valid_error, valid_part$TYPEHUQ, function(e) sqrt(mean(e^2))))
print(round(error_by_region))
print(round(error_by_type))

# Repeat the housing-type bias check on out-of-fold predictions across the
# full training part (4x larger groups). Mean_sq_resid shows why types with
# lower residual variance are over-predicted by the common sqrt_to_kwh() shift.
out_of_fold_error <- train_part$KWH - out_of_fold_kwh(chosen_predictors)
standard_error <- function(e) sd(e) / sqrt(length(e))
bias_by_type <- data.frame(
  Homes         = as.vector(table(train_part$TYPEHUQ)),
  Mean_error    = tapply(out_of_fold_error, train_part$TYPEHUQ, mean),
  SE            = tapply(out_of_fold_error, train_part$TYPEHUQ, standard_error),
  Mean_sq_resid = tapply(resid(fit_chosen)^2, train_part$TYPEHUQ, mean)
)
print(round(bias_by_type, 1))
print(mean(resid(fit_chosen)^2))

# Paired CV check: test a separate variance correction per housing type
type_correction_rmse <- rep(NA, K)
for (j in 1:K) {
  fit_data <- train_part[fold_id != j, ]
  held_out <- train_part[fold_id == j, ]
  fit <- lm(formula(fit_chosen), data = fit_data)
  correction <- tapply(resid(fit)^2, fit_data$TYPEHUQ, mean)
  pred_kwh <- predict(fit, newdata = held_out)^2 +
    correction[as.character(held_out$TYPEHUQ)]
  type_correction_rmse[j] <- rmse(held_out$KWH, pred_kwh)
}
type_correction_gain <- type_correction_rmse - cv_results[[chosen_name]]
print(c(Difference = mean(type_correction_gain),
        SE = sd(type_correction_gain) / sqrt(K)))


## ---- fig-diagnostics ----
three_panels()
plot(fitted(fit_chosen), resid(fit_chosen), pch = 16, cex = 0.3, col = "grey60",
     xlab = "Fitted values (sqrt kWh)", ylab = "Residuals (sqrt kWh)",
     main = "Residuals vs fitted", yaxt = "n")
axis(2, at = residual_ticks)
abline(h = 0, lty = 2)
lines(lowess(fitted(fit_chosen), resid(fit_chosen)), col = "red", lwd = 2)
qqnorm(resid(fit_chosen), pch = 16, cex = 0.3, col = "grey60",
       main = "Q-Q plot", yaxt = "n")
axis(2, at = residual_ticks)
qqline(resid(fit_chosen), col = "red")
plot(valid_pred_chosen / 1000, valid_part$KWH / 1000, pch = 16, cex = 0.4,
     col = "grey60", xlim = c(0, 40), ylim = c(0, 60),
     xlab = "Predicted (thousand kWh)", ylab = "Observed (thousand kWh)",
     main = "Validation part")
abline(0, 1, col = "red", lwd = 2)


## ---- section-final-model-and-prediction ----
# =============================================================================
# 8. FINAL MODEL, PREDICTIONS AND INTERPRETATION
# =============================================================================

## ---- final-model ----
# Refit the chosen model on all training households
final_formula <- sqrt(KWH) ~ TOTSQFT_EN + TOTROOMS + WINDOWS +
  NHSLDMEM + NUMFRIG + TEMPHOME + MONEYPY + EDUCATION + TYPEHUQ +
  NO_HEAT_CTRL + ns(HDD65, 3) * REGIONC + ns(CDD65, 3) * REGIONC +
  TOTROOMS:CDD65 + TOTROOMS:HDD65

final_model <- lm(final_formula, data = train)

# Predict test-set consumption in kWh with the back-transform correction
predict_kwh <- function(new_data) {
  pred_sqrt <- predict(final_model, newdata = new_data)
  as.numeric(sqrt_to_kwh(pred_sqrt, resid(final_model)))
}
test_pred <- predict_kwh(test)


## ---- write-submission ----
# Verify that the explicit final_formula matches the CV-selected specification
stopifnot(setequal(attr(terms(final_formula), "term.labels"),
                   attr(terms(formula(fit_chosen)), "term.labels")))

# Verify columns, row order and valid predictions before writing submission
submission <- data.frame(ID = test_id, KWH = test_pred)
stopifnot(identical(names(submission), names(sample_sub)),
          identical(submission$ID, sample_sub$ID),
          !anyNA(submission$KWH), all(submission$KWH > 0))
write.csv(submission, "submission.csv", row.names = FALSE)


## ---- final-summary ----
print(summary(final_model)$r.squared)
print(summary(submission$KWH))

# Extract estimates, SEs and p-values outside the regional climate curves
reported_terms <- c("TOTSQFT_EN", "TOTROOMS", "WINDOWS", "NHSLDMEM", "NUMFRIG",
                    "TEMPHOME", "MONEYPY", "EDUCATION", "TYPEHUQMobile",
                    "TYPEHUQAttached", "TYPEHUQApt 2-4", "TYPEHUQApt 5+",
                    "NO_HEAT_CTRL", "TOTROOMS:CDD65", "TOTROOMS:HDD65")
coefficient_table <- as.data.frame(
  summary(final_model)$coefficients[reported_terms, c(1, 2, 4)])
names(coefficient_table) <- c("Estimate", "SE", "P_value")

# Compute bootstrap SEs (Week 7) because residual variance is non-constant:
# refit on households resampled with replacement and take each coefficient's SD
n_bootstrap <- 400
set.seed(seed)
bootstrap_coefficients <- replicate(n_bootstrap, {
  resampled <- train[sample(nrow(train), replace = TRUE), ]
  coef(lm(final_formula, data = resampled))[reported_terms]
})
coefficient_table$Bootstrap_SE <- apply(bootstrap_coefficients, 1, sd)
coefficient_table$Bootstrap_z <- coefficient_table$Estimate /
  coefficient_table$Bootstrap_SE
print(signif(coefficient_table, 3))
print(range(coefficient_table$Bootstrap_SE / coefficient_table$SE))


## ---- effects ----
# Translate sqrt-scale coefficients into annual kWh effects around a reference
# household (detached house in the South, South's median degree days, and
# training-set medians for all other numeric predictors)
reference <- data.frame(
  TOTSQFT_EN = median(train$TOTSQFT_EN), TOTROOMS = median(train$TOTROOMS),
  WINDOWS = median(train$WINDOWS), NHSLDMEM = median(train$NHSLDMEM),
  NUMFRIG = median(train$NUMFRIG), TEMPHOME = median(train$TEMPHOME),
  MONEYPY = median(train$MONEYPY), EDUCATION = median(train$EDUCATION),
  TYPEHUQ = factor("Detached", levels = levels(train$TYPEHUQ)),
  REGIONC = factor("South", levels = levels(train$REGIONC)),
  NO_HEAT_CTRL = 0,
  HDD65 = median(train$HDD65[train$REGIONC == "South"]),
  CDD65 = median(train$CDD65[train$REGIONC == "South"])
)
reference_kwh <- predict_kwh(reference)

# Predicted kWh difference when changing variables in 'from' to 'to' (lists)
effect_of <- function(from, to, home = reference) {
  low <- home
  high <- home
  for (variable in names(from)) {
    low[[variable]]  <- from[[variable]]
    high[[variable]] <- to[[variable]]
  }
  predict_kwh(high) - predict_kwh(low)
}
housing <- function(type) factor(type, levels = levels(train$TYPEHUQ))

# Move each numeric predictor from its 1st to 3rd training quartile so
# effects are comparable across variables
quartile_labels <- c(TOTSQFT_EN = "Floor area (sq ft)", TOTROOMS = "Rooms",
                     WINDOWS = "Windows (band)", NHSLDMEM = "Household members",
                     NUMFRIG = "Refrigerators", TEMPHOME = "Thermostat (F)",
                     MONEYPY = "Income ($)", EDUCATION = "Education (level)")
first_quartile <- lapply(train[names(quartile_labels)], quantile, 0.25,
                         names = FALSE)
third_quartile <- lapply(train[names(quartile_labels)], quantile, 0.75,
                         names = FALSE)
quartile_effects <- sapply(names(quartile_labels), function(variable)
  effect_of(first_quartile[variable], third_quartile[variable]))

other_types <- setdiff(levels(train$TYPEHUQ), "Detached")
type_effects <- sapply(other_types, function(type)
  effect_of(list(TYPEHUQ = housing("Detached")), list(TYPEHUQ = housing(type))))

with_commas <- function(values) {
  format(unlist(values), big.mark = ",", trim = TRUE)
}
effects_table <- data.frame(
  Change = c(paste0(quartile_labels, ": ", with_commas(first_quartile),
                    " to ", with_commas(third_quartile)),
             paste("Detached house to", c("mobile home", "attached house",
                                          "apartment (2-4 units)",
                                          "apartment (5+ units)")),
             "No heating or no thermostat"),
  Effect_kWh = c(quartile_effects, type_effects,
                 effect_of(list(NO_HEAT_CTRL = 0), list(NO_HEAT_CTRL = 1))),
  row.names = c(names(quartile_labels), other_types, "NO_HEAT_CTRL")
)
print(reference_kwh)
print(data.frame(effects_table$Change, round(effects_table$Effect_kWh)))

# Joint size effect: move floor area, rooms and windows from Q1 to Q3 together
size_variables <- c("TOTSQFT_EN", "TOTROOMS", "WINDOWS")
joint_size_effect <- effect_of(first_quartile[size_variables],
                               third_quartile[size_variables])
print(round(joint_size_effect))

# Reference home evaluated at each region's median degree days
regional_home <- function(region) {
  home <- reference
  home$REGIONC <- factor(region, levels = levels(train$REGIONC))
  home$HDD65 <- median(train$HDD65[train$REGIONC == region])
  home$CDD65 <- median(train$CDD65[train$REGIONC == region])
  home
}
region_effect <- sapply(levels(train$REGIONC), function(region)
  predict_kwh(regional_home(region)))
print(round(region_effect))

# Effect of the Q1-to-Q3 room increase for the reference home (region kept
# at South) placed at each region's median degree days
rooms_effect_by_climate <- sapply(levels(train$REGIONC), function(region) {
  home <- reference
  home$HDD65 <- median(train$HDD65[train$REGIONC == region])
  home$CDD65 <- median(train$CDD65[train$REGIONC == region])
  effect_of(first_quartile["TOTROOMS"], third_quartile["TOTROOMS"],
            home = home)
})
print(round(rooms_effect_by_climate))

# Room-count slope on sqrt(KWH) at each home's degree days (the main term
# alone gives the slope when HDD65 = CDD65 = 0)
rooms_slope <- coef(final_model)["TOTROOMS"] +
  coef(final_model)["TOTROOMS:CDD65"] * train$CDD65 +
  coef(final_model)["TOTROOMS:HDD65"] * train$HDD65
print(round(quantile(rooms_slope, c(0, 0.05, 0.25, 0.5, 0.75, 1)), 2))
share_negative_rooms_slope <- mean(rooms_slope < 0)
print(share_negative_rooms_slope)
print(table(train$REGIONC[rooms_slope < 0]))
print(sapply(train[rooms_slope < 0, c("CDD65", "HDD65")], median))

# Isolate regional difference at identical degree days (3,000 HDD, 2,000 CDD)
same_climate <- reference[c(1, 1), ]
same_climate$HDD65 <- 3000
same_climate$CDD65 <- 2000
same_climate$REGIONC <- factor(c("South", "West"),
                               levels = levels(train$REGIONC))
same_climate_kwh <- predict_kwh(same_climate)
print(round(same_climate_kwh))


## ---- fig-effects ----
# Plot predicted consumption across each region's 10th-90th percentile of CDD65.
# Because HDD65 and CDD65 are strongly negatively correlated (-0.80), each CDD65
# value is paired with its typical regional HDD65 via lowess rather than held
# at an unrealistic fixed value.
par(mar = c(4.5, 4.5, 1, 1))
plot(NULL, xlim = c(0, 4600), ylim = c(6, 16), yaxt = "n",
     xlab = "Cooling degree days", ylab = "Predicted thousand kWh")
axis(2, at = seq(6, 16, by = 2), las = 1)
for (region in levels(train$REGIONC)) {
  rows <- train$REGIONC == region
  cdd_grid <- seq(quantile(train$CDD65[rows], 0.10),
                  quantile(train$CDD65[rows], 0.90), length.out = 50)
  typical_hdd <- approx(lowess(train$CDD65[rows], train$HDD65[rows]),
                        xout = cdd_grid, ties = mean)$y
  homes <- reference[rep(1, 50), ]
  homes$REGIONC <- factor(region, levels = levels(train$REGIONC))
  homes$CDD65 <- cdd_grid
  homes$HDD65 <- typical_hdd
  lines(cdd_grid, predict_kwh(homes) / 1000, col = region_colours[region],
        lwd = 2)
}
legend("topleft", legend = names(region_colours), col = region_colours,
       lwd = 2, bty = "n")


## ---- session-info ----
sessionInfo()
