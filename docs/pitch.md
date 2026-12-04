# Project 2 Pitch: Pricing New Airbnb Listings in Denver

## 1. Business Problem Scenario

**Business problem:** New short-term rental hosts and property managers in
Denver have no reliable way to choose a launch price. Too high and the listing
sits empty with no reviews, which makes it harder to rank later. Too low and
the host loses money every night. Most rely on guesswork or copying a few
nearby listings.

**Stakeholders:** Independent hosts launching a first listing; small
property-management firms adding units.

**Goal:** Give a new host a data-backed recommended nightly price and range,
and show which features (size, neighborhood, amenities) drive price.

**Why machine learning:** Price depends on many interacting factors that a
simple rule of thumb can't capture. A model can learn these patterns from
thousands of existing listings.

**Dataset:** Inside Airbnb, Denver detailed listings (Sept 2026 snapshot).
4,955 listings, about 4,282 with a price, 90 columns. See `data/README.md`.

**Success metrics**

- Technical: MAE in dollars, R², and the share of predictions within [TODO]%
  of the listed price, compared against a baseline of the neighborhood median.
- Business: [TODO]

**Limitations:** asking price rather than booked price; only listings open to
booking; single snapshot (no seasonality); mostly entire homes.

## 2. Problem-Solving Process

### 2.1 Data Acquisition and Understanding

- **Acquisition:** Download Inside Airbnb's Denver detailed listings file
  (Sept 2026 snapshot) and keep it unmodified in `data/raw/`. Steps are
  documented in `data/README.md`.
- **Quality assessment plan:** Check shape and dtypes; missing values per
  column (some columns are entirely empty); duplicate listing IDs; invalid
  prices (the max is $96,899, which is not a real nightly rate); and whether
  missing prices are related to availability.
- **Visualization strategy:** Price distribution (raw and log); price by room
  type, neighborhood and number of guests; a map of listings colored by price;
  correlations among numeric features; amenity frequency versus price.

### 2.2 Data Preparation and Feature Engineering

- **Cleaning:** Convert price from text to a number; drop listings with no
  price or with clearly invalid values, using a documented rule based on price
  relative to size; remove columns that are empty or unavailable to a new host.
- **Preventing leakage:** Use only features a new host would know at launch.
  Exclude reviews, ratings, availability, superhost status and any column
  derived from price or bookings.
- **Feature engineering:** Bathrooms parsed from the text field; amenity
  count plus flags for key amenities (e.g. parking, air conditioning,
  hot tub); distance to downtown from latitude and longitude; rare property
  types grouped together.
- **Pipeline:** A scikit-learn `ColumnTransformer` inside a `Pipeline`:
  median imputation and scaling for numeric features, most-frequent imputation
  and one-hot encoding for categorical features (unknown categories ignored),
  followed by the model. The data is split 80/20 before any fitting, and the
  test set is used once at the end.

### 2.3 Modeling Strategy

- **Target:** log of nightly price, converted back to dollars for reporting.
- **Split:** 80/20 train/test, split by host so that one host's listings never
  appear on both sides. The test set is used once, at the end.
- **Baseline:** predict the median price of the listing's neighborhood and room
  type. Any real model has to beat this.
- **Algorithms (three, plus the baseline):**
  1. Ridge regression: simple, interpretable, a linear reference point.
  2. Random forest: captures interactions (e.g. size x neighborhood) with
     little tuning.
  3. Gradient boosting (HistGradientBoostingRegressor, optionally XGBoost):
     usually strongest on tabular data.
- **Cross-validation:** 5-fold GroupKFold on the training set, grouped by host,
  to prevent repeated-host leakage.
- **Hyperparameter tuning:** randomized search over wide ranges, then a
  narrower grid search around the best settings, scored with the same
  grouped cross-validation. Each model is tuned with the same budget so the
  comparison is fair.
- **Metrics:** MAE in dollars; median absolute percentage error; R2 on log
  price; and the share of predictions within [TODO]% of the listed price.
  Dollar MAE alone is dominated by expensive listings, so percentage-based
  metrics matter for the typical host.
- **Selection:** best cross-validated score, with a preference for the simpler
  model if the difference is small.

## 3. Timeline and Scope
