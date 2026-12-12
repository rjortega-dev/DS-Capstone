# Project 2 Pitch: Pricing New Airbnb Listings in Denver

## 1. Business Problem Scenario

**Business problem:** New short-term rental hosts and property managers in Denver have no reliable way to choose a launch price. Too high and the listing sits empty with no reviews, which makes it harder to rank later. Too low and the host loses money every night. Most rely on guesswork or copying a few nearby listings.

**Stakeholders:** Independent hosts launching a first listing; small property-management firms adding units.

**Goal:** Give a new host a data-backed recommended nightly price and range, and show which features (size, neighborhood, amenities) are associated with higher prices.

**Why machine learning:** Price depends on many interacting factors that a simple rule of thumb can't capture. A model can learn these patterns from thousands of existing listings.

**Dataset:** Inside Airbnb, Denver detailed listings (Sept 2026 snapshot). 4,955 listings, about 4,282 with a price, 90 columns. After cleaning, 4,277 listings remain. See `data/README.md`.

**Key variables:** room type, property type, guest capacity, bedrooms, beds, bathrooms, neighborhood, latitude/longitude, minimum nights, and the amenities list. The target is the nightly asking price.

**Why this fits:** The listings are what a new host would actually compete against, and they describe the same property facts a host knows before launch, so a model trained on them can price a new unit.

**Success metrics**

- Technical: MAE in dollars, median absolute percentage error, R² on log price, and the share of predictions within 20% of the listed price. A simple baseline (median price by neighborhood and room type) gets about 21% of predictions within 20%, with a median error of 46%. Target: at least 55% of predictions within 20% of the listed price and a median error under 18%, which would more than double the baseline's 21%. Set after preliminary results, as a modest stretch beyond the untuned models.
- Business: Cut the typical pricing error by at least half compared with the neighborhood-median guess (about $119 per night today), so a new host's launch price lands closer to the market rate. Checked on the held-out test set as the average dollar error per night and the share of listings priced within 20%.

**Limitations:**

- Asking price rather than booked price.
- Only listings open to booking on the scrape date.
- Single snapshot, so no seasonality.
- Mostly entire homes (about 85%).
- About 45% of listings come from hosts with more than one listing, so the model learns the pricing of professional operators. A first-time host with one unit may price differently.

## 2. Problem-Solving Process

### 2.1 Data Acquisition and Understanding

- **Acquisition:** Download Inside Airbnb's Denver detailed listings file (Sept 2026 snapshot) and keep it unmodified in `data/raw/`. Steps are documented in `data/README.md`.
- **Quality assessment (done in `notebooks/00_data_check.ipynb`):** shape and dtypes; missing values per column (14 columns are entirely empty); invalid prices (max of $96,899); the relationship between missing prices and availability (missing prices mostly have no open dates); and repeated hosts.
- **Visualization strategy:** Price distribution (raw and log); price by room type, neighborhood and number of guests; a map of listings colored by price; correlations among numeric features; amenity frequency versus price.

### 2.2 Data Preparation and Feature Engineering

- **Cleaning:** Convert price from text to a number. Drop listings with no price, and drop the 5 listings priced above $500 per guest, which is a clear break from the rest of the distribution (the 99.9th percentile is about $626 per guest).
- **Preventing leakage:** Use only features a new host would know at launch. Excluded: price-derived columns (`price_quote_*`, `estimated_revenue_*`, `estimated_occupancy_*`), reviews and ratings, availability and calendar fields, and host-history fields. `host_id` is used only to group the train/test split and cross-validation, never as a feature. The license field is left out because the license number appears to encode a year, which would stand in for host tenure.
- **Feature engineering:** Bathroom count and a shared-bathroom flag parsed from `bathrooms_text`; total amenity count; 16 yes/no amenity flags chosen by hand from common amenities (e.g. hot tub, pool, parking, air conditioning, washer); distance to downtown from latitude and longitude; rare property types and neighborhoods grouped into an "infrequent" category by the encoder.
- **Pipeline:** A scikit-learn `ColumnTransformer` inside a `Pipeline`: median imputation and scaling for numeric features, most-frequent imputation and one-hot encoding for categorical features, followed by the model, with log-transformed price as the target. The amenity flags are computed before the pipeline since they come from a fixed hand-picked list and learn nothing from the data. The data is split before any fitting.

### 2.3 Modeling Strategy

- **Target:** log of nightly price, converted back to dollars for reporting.
- **Split:** 80/20 train/test, split by host (3,476 training and 801 test listings, with no host on both sides). No modeling decision (features, tuning, model choice) uses the test set; it is scored once, at the end.
- **Baseline:** median price for the listing's neighborhood and room type. Result under 5-fold grouped cross-validation: MAE $118.58, median percentage error 46%, 21% of predictions within 20% of the listed price.
- **Algorithms (three, plus the baseline):**
  1. Ridge regression: simple, interpretable, a linear reference point.
  2. Random forest: captures interactions (e.g. size x neighborhood) with little tuning.
  3. Gradient boosting (HistGradientBoostingRegressor, optionally XGBoost): usually strongest on tabular data.
- **Cross-validation:** 5-fold GroupKFold on the training set, grouped by host, to prevent repeated-host leakage.
- **Hyperparameter tuning:** randomized search over wide ranges, then a narrower grid search around the best settings, scored with the same grouped cross-validation. Each model gets the same tuning budget so the comparison is fair.
- **Metrics:** MAE in dollars; median absolute percentage error; R² on log price; and the share of predictions within 20% of the listed price. Dollar MAE alone is dominated by expensive listings, so percentage-based metrics matter for the typical host.
- **Selection:** best cross-validated score, with a preference for the simpler model if the difference is small.
- **Preliminary results (untuned, 5-fold grouped CV on training data):**

  | Model                                      | MAE     | Median % error | Within 20% | R² (log) |
  | ------------------------------------------ | ------- | -------------- | ---------- | -------- |
  | Baseline (neighborhood + room type median) | $118.58 | 46.1%          | 21.2%      | 0.09     |
  | Ridge                                      | $69.41  | 25.7%          | 39.5%      | 0.67     |
  | Gradient boosting                          | $61.12  | 19.6%          | 50.7%      | 0.75     |
  | Random forest                              | $61.14  | 19.3%          | 51.6%      | 0.75     |

  Both tree models roughly halve the baseline's dollar error and are nearly tied (the difference is tiny). Tuning will decide between them.

### 2.4 Results Interpretation and Communication

- **Turning metrics into business insight:** Report error in plain terms: the
  typical miss in dollars per night, and the share of listings priced within
  20% of the listed price (about ±$32 on a $160 listing). Compare against the
  neighborhood-median guess a host might use today. The recommended price
  range comes from the spread of out-of-fold prediction errors, for example
  the middle 80% of errors around the predicted price.
- **Where the model works and where it doesn't:** Break errors down by price
  band, room type and neighborhood, so a host knows when to trust the
  estimate (typical entire homes) and when not to (luxury or very large
  properties).
- **Visualizations:**
  - Model comparison across cross-validation folds (bar chart with spread).
  - Predicted versus actual price, and error by price band.
  - Permutation importance: how much accuracy drops when a feature is
    shuffled.
  - Partial-dependence plots for a few features (e.g. guests, bedrooms,
    distance to downtown, a couple of amenities).
  - A map of listings colored by prediction error.
- **Explaining it to non-technical stakeholders:** Lead with the decision
  ("here is a price and range for your new listing") before the method.
  Use one worked example listing. Describe the model as "learning from
  thousands of comparable listings," avoid jargon, and state limits plainly:
  these are asking prices, importance shows association and not cause, and
  the model reflects Denver in one season.

### 2.5 Conceptual Framework

![Solution pipeline flowchart](img/pipeline_flowchart.png)

The project follows CRISP-DM. The stages depend on each other like this:

- **Split before fitting:** the 80/20 host-grouped split (step 6) must happen before any pipeline is fit (step 7). Everything that learns from data (imputing, scaling, encoding) is fit on training data only.
- **The test set is locked:** it is created at step 6 and not used again until step 10. No tuning or model choice looks at it.
- **Cleaning and features feed everything:** the cleaning rules and leakage audit (steps 3-5) decide what the models can see, so any change there means re-running the pipeline, tuning and comparison.
- **Tuning depends on the pipeline:** hyperparameter search (step 9) runs inside the same grouped cross-validation, so scores are comparable across models.
- **Iteration loop:** if cross-validated results miss the target, I return to cleaning or feature engineering. MVP peer feedback feeds the same loop.
- **Interpretation and business impact** (steps 11-12) depend on the final model from step 10. The presentation (step 13) depends on all of them.

## 3. Timeline and Scope

Assumes no work from Dec 20 to Jan 3. The model is frozen and scored once on
the test set in January, after peer feedback.

| Stage                                        | Dates               | What gets done                                                                                                                                            |
| -------------------------------------------- | ------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Dataset finalization and problem formulation | Dec 3 - 9 (done)    | Dataset chosen and checked, repo set up, business problem and metrics defined, baseline and first models run                                              |
| Pitch submission                             | Dec 9 - 11          | Finish 2.4 and timeline; submit Fri Dec 11 (due Dec 12)                                                                                                   |
| Exploratory Data Analysis                    | Dec 14              | `01_eda.ipynb`: distributions, price by room type, size and neighborhood, map, amenity versus price; written insights                                     |
| Data Preprocessing                           | Dec 15              | `02_preprocessing.ipynb`: cleaning and feature code, custom transformer, full sklearn Pipeline, host-grouped 80/20 split                                  |
| Model Development                            | Dec 16              | `03_modeling.ipynb`: Ridge, random forest, gradient boosting; randomized then narrower search with grouped CV; document each iteration                    |
| Model Evaluation and Refinement (pre-MVP)    | Dec 17              | Cross-validated comparison, permutation importance, partial-dependence plots, error analysis, draft conclusions (no test scoring yet)                     |
| MVP post                                     | Dec 18 (due Dec 19) | Project brief, v1 notebook and README, written reflection                                                                                                 |
| Peer review                                  | Dec 18 - 19         | Review a peer's MVP once their posts are up                                                                                                               |
| Buffer / catch-up                            | Dec 12 - 13, Dec 19 | Unscheduled time for anything that slips before the MVP                                                                                                   |
| Break                                        | Dec 20 - Jan 3      | No work                                                                                                                                                   |
| Apply feedback and refine                    | Jan 4               | Read peer feedback, make changes, optional sensitivity check on the price cutoff                                                                          |
| Final evaluation                             | Jan 5               | Freeze model; score once on the held-out test set; compute business metrics                                                                               |
| Documentation and Reporting                  | Jan 6               | Business impact and recommendations, README with run instructions, code comments and cleanup, notebooks run clean, environment file verified from scratch |
| Executive presentation and video             | Jan 7               | Slides for non-technical executives, record video                                                                                                         |
| Final Review and Submission                  | Jan 8 (due Jan 9)   | Quality check, showcase post and peer feedback, submit project and discussion                                                                             |

### Potential challenges / areas needing more research

- Tight schedule: the MVP is due a week after the pitch, and a break follows it, so the core modeling must be done before Dec 18. If I fall behind, I will cut extras (XGBoost, the sensitivity check) before cutting evaluation or documentation.
- Repeated hosts: grouped splitting is needed to avoid inflated scores.
- Messy price data: outliers and listings with missing prices. A sensitivity check will test whether the cleaning rule changes the results.
- Amenities are a long tail (over 2,600 distinct values), so only common ones are kept.
- Interpreting feature importance: amenity effects reflect association, not cause, and I will need to explain this clearly to a non-technical audience.
- New for me: GroupKFold, log-target regression, and tuning with grouped cross-validation.
