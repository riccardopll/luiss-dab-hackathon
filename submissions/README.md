# Kaggle submissions log

Limit: 2 uploads per day per team; the day resets at 01:00 Rome time. Riccardo uploads (decision D7).
The final submission must be selected by hand in the "Submissions" tab before Sun 6 Dec 2026, 23:59.

| Date | File | Model | CV RMSE (10 folds) | Validation RMSE | Public RMSE | Uploaded | md5 |
|------|------|-------|--------------------|-----------------|-------------|----------|-----|
| 2026-11-24 | `2026-11-24_linear-climate-curves-by-region.csv` | Linear regression for `sqrt(KWH)` with degree-day splines by region (superseded on 26 Nov) | 5,424 | 5,150 | – | No | `3f874ef0de3372d0fade2b3377d2c2ed` |
| 2026-11-26 | `2026-11-26_climate-curves-rooms-by-climate.csv` | The model above plus rooms by degree days (the report's final model) | 5,386 | 5,136 | 5,337.33 | 27 Nov 2026 | `6c787d22761f7f53ded90f8dfeeb27fa` |

The latest file is byte-identical to the `submission.csv` written by `Group_C.R` (checked with `Rscript` and when knitting the report).
