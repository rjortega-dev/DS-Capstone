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

## 3. Timeline and Scope
