# luiss-dab-hackathon

LUISS Data Analysis for Business (TDS10) hackathon project, Group C - Hunger Games.

| File | What it is |
|------|------------|
| `Group_C.R` | The whole analysis. Runs top to bottom in about 8 minutes and writes `submission.csv` |
| `Group_C.Rmd` | The report source. Each chunk runs the block of `Group_C.R` with the same name |
| `Group_C.pdf` | The knitted report |
| `submissions/` | The prediction files and a log of what was uploaded to Kaggle |
| `docs/PLAN.md` | The plan and the group decisions |
| `docs/REFERENCE.md` | Course-tool mapping, package list, submission-day checklist |

## Running it

1. Put `train.csv`, `test.csv` and `sample_submission.csv` in `data/` (not tracked by git) or next to the script.
2. Script: `Rscript Group_C.R`, or `source("Group_C.R")` in RStudio.
3. Report: open `Group_C.Rmd` and click Knit, or `rmarkdown::render("Group_C.Rmd")`. The first knit takes about 10 minutes; later ones reuse the cached slow steps. The cache is rebuilt automatically when `Group_C.R` changes; delete `Group_C_cache/` before the final knit anyway.

The repository is private and must stay private (competition rules).
