# Pricing New Airbnb Listings in Denver

A machine learning project that predicts a launch nightly price for new Denver short-term rentals, with a price range. Built as a capstone for the Flatiron School AI & Data Science Immersive Program.

**Status:** MVP (peer feedback stage). The final model was scored once on the
held-out test set (notebook `05`); results are below.

## The problem

New hosts and small property managers have no reliable way to choose a launch
price: too high and the listing sits empty, too low and they lose money every
night. This project builds a model from existing Denver listings that suggests
a price and an 80% range for a new listing.

## Data

Data: Inside Airbnb (insideairbnb.com), Denver, Colorado, United States,
listings snapshot dated 25 September 2026 (the `last_scraped` values in the
file are 28-29 September 2026). Publicly available data, licensed under CC BY
4.0. https://insideairbnb.com/get-the-data/.

4,955 listings; 4,277 after cleaning (kept listings with a price, removed 5
with an implausible price above $500 per guest). Details and download steps are
in [`data/README.md`](data/README.md). Prices are hosts' **asking prices**.

## Approach

1. **Explore** (`01_eda`): found two price regimes by minimum stay (about 51% of
   listings require 1-4 nights and have a median price near $250; about 48%
   require 28+ nights and sit near $100). Added a `long_stay` flag. The long-stay group is mostly unlicensed (25% vs 99% for short stays), which suggests a different kind of rental, so the short-stay group is the closer match to a host launching a short-term rental.
2. **Prepare** (`02_preprocessing`): features a new host would know (size,
   room type, location, amenities, minimum stay); no reviews, ratings,
   availability or price-derived columns. 80/20 train/test split **by host**
   so one host's listings never appear on both sides. A scikit-learn
   `Pipeline` handles imputing, scaling and encoding, and the model predicts
   log price.
3. **Model** (`03_modeling`): Ridge, random forest and gradient boosting,
   tuned with a randomized search then a narrow grid, scored with 5-fold
   host-grouped cross-validation on the training set only.
4. **Interpret** (`04_interpretation`): permutation importance, partial
   dependence, error analysis and a price range.
5. **Evaluate** (`05_final_evaluation`): the frozen model and two baselines
   scored once on the held-out test set.

## Results (cross-validated, training set)

| Model                                     | MAE       | Median error | Within 20% of listed price |
| ----------------------------------------- | --------- | ------------ | -------------------------- |
| Baseline: neighborhood + room type median | $119.6    | 46%          | 21%                        |
| Baseline: + long-stay flag                | $91.7     | 31%          | 35%                        |
| Ridge (tuned)                             | $61.9     | 20.1%        | 49.8%                      |
| Random forest (tuned)                     | $60.7     | 19.7%        | 50.6%                      |
| **Gradient boosting (tuned, final)**      | **$59.5** | **19.0%**    | **52.0%**                  |

For short-stay listings alone, the final model has MAE $82.8, median error
18.9%, and 52.2% within 20% (the neighborhood + room type baseline: $158.0).
Accuracy in percentage terms is the same for short-stay and long-stay
listings; dollar error is larger for short-stay because prices are higher.

- Gradient boosting beat both other models in all 5 folds.
- Compared with the neighborhood + room type baseline, MAE falls about 50%
  overall and 48% for short-stay. Compared with the stronger baseline that
  also uses stay length, it falls about 35% (37% for short-stay).
- **The pitch targets were not met:** 52% within 20% against a 55% goal, and a
  19% median error against under 18%.
- **Price range:** the middle 80% of actual/predicted ratios is 0.69x to
  1.48x, so a $250 prediction comes with a range of about $170 to $370. Built
  on four folds and applied to the fifth, it covered 78-81% of listings.

## Test-set results (scored once)

The final model was scored once on the 801 held-out listings
(`05_final_evaluation`).

|                                           | MAE       | Median error | Within 20% of listed price |
| ----------------------------------------- | --------- | ------------ | -------------------------- |
| **Gradient boosting (final)**             | **$56.8** | **19.3%**    | **50.9%**                  |
| Baseline: neighborhood + room type median | $107.6    | 42.5%        | 25.0%                      |
| Baseline: + long-stay flag                | $86.9     | 30.6%        | 35.0%                      |

Short-stay listings alone (419): MAE $75.5, median error 19.7%, 50.1% within
20% (baseline MAEs: $138.1 and $120.3). Long-stay listings (379): MAE $36.1,
median error 18.9%, 51.7% within 20%.

The cross-validated results held up (50.9% vs 52.0% within 20%; the gap is
within sampling error of about 1.8 points). MAE falls 47% against the first
baseline and 35% against the stronger one. **The pitch targets were not
met:** 50.9% within 20% (goal 55%), a 19.3% median error (goal under 18%) and
a 47% MAE cut (goal: at least half; cross-validation had reached 50%).

The 80% price range (0.69x to 1.48x the prediction), built from training-set
errors, contained the actual price for 82.3% of test listings (82.1%
short-stay, 82.3% long-stay).

## What drives the model

Minimum stay and property size dominate (shuffling them raises average error
by 0.28 and 0.23 in log terms); location, room type and amenities are each
about 10 to 14 times smaller, and no single amenity matters much. This describes
what the model relies on, not what causes price: minimum stay separates two
different rental markets and is not a lever for raising a nightly price.

## Limitations

- Asking prices, not what guests paid; one snapshot, so no seasonality; only
  listings open to booking.
- About 45% of listings come from hosts with more than one listing, so the
  model reflects professional operators' pricing.
- Weak for shared rooms (24 listings), predictions above $500 (37% within
  20%) and properties for 9+ guests (36% within 20%); the single price range
  is probably too narrow there.
- Cross-validated results were slightly optimistic (52.0% vs 50.9% within 20%
  on the test set, within sampling error). The test set was scored once and
  not used for any decision. With 801 listings (419 short-stay), segment
  results carry roughly ±2 to ±5 points of uncertainty.
- Price-range coverage was not checked separately for shared rooms, 9+
  guest properties or predictions above $500.

## Changes since the pitch

Added the long-stay flag and a second baseline after the EDA showed how
strongly minimum stay drives price. Preliminary numbers in the pitch differ by
about 1% from the same models rerun here. Rerunning the same notebook in the
Anaconda base environment (Python 3.11.5, scikit-learn 1.3.0) reproduces the
pitch table exactly, so the difference comes from library versions changing
the cross-validation folds, not from the code. Differences under about $0.70
in cross-validated MAE are within that noise. The pinned environment below was
built from scratch (conda 23.7.4, `--solver=libmamba`), and rerunning
notebook 02 in it reproduces the results in this README exactly.

## How to run

```bash
conda env create -f environment.yml --solver=libmamba
conda activate ds-capstone
```

The notebooks were saved with a kernel named "learn-env", so VS Code will ask you to pick a kernel; choose "ds-capstone".

Open the notebooks in `notebooks/` and run them in order (they use relative
paths, so run from that folder). Results were produced with Python 3.10,
scikit-learn 1.7.2, pandas 2.3.3 and numpy 2.2.5. `02` writes the split to
`data/processed/`; `03` writes tuned settings to `models/` and is the slowest
notebook; `04` reads them and `05` scores the test set using the saved settings.

## Repository

```
data/raw/            Inside Airbnb listings (unmodified)
data/processed/      saved train/test split IDs
docs/                project pitch and flowchart
models/              tuned settings and results tables
notebooks/           00 data check, 01 EDA, 02 preprocessing, 03 modeling, 04 interpretation, 05 final evaluation
src/                 shared cleaning, pipeline and evaluation code
environment.yml      pinned environment
```

## Data citation

Inside Airbnb. (2026). Denver, Colorado, United States Airbnb listings data,
September 2026 [Data set]. Housing Justice Data Lab.
https://insideairbnb.com/get-the-data/
