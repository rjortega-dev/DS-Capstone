# Data

## Source

Inside Airbnb, Denver, Colorado, United States
Website: http://insideairbnb.com/get-the-data/

Files used:

- `listings.csv.gz`: detailed listings data (one row per listing)

## Snapshot

- Date shown on the Inside Airbnb download page: 25 September 2026
- `last_scraped` values in the file: 2026-09-28 to 2026-09-29
- Downloaded on: December 3rd, 2026
- Rows: 4,955 listings, 90 columns

## License and attribution

Inside Airbnb datasets are available under the Creative Commons Attribution 4.0
International (CC BY 4.0) licence. Credit: Inside Airbnb, Denver, Colorado,
United States, listings data dated 25 September 2026,
https://insideairbnb.com/get-the-data/. Publicly available data compiled by
Inside Airbnb from Airbnb listings.

## How to reproduce

1. Go to the Inside Airbnb "Get the Data" page and find Denver.
2. Download `listings.csv.gz` (detailed listings) from the 25 September 2026 snapshot.
3. Save it, unmodified, as `data/raw/listings.csv.gz`.
4. Read it directly with pandas: `pd.read_csv("data/raw/listings.csv.gz")`.

Inside Airbnb keeps roughly the last 12 months of snapshots, so newer data
will differ from what is used here.

## Known data issues

- `price` is the host's asking price, not what guests actually paid.
- About 13.6% of listings have no price. These mostly have no open dates on
  the scrape day, so the data covers listings currently open to booking.
- Some columns are 100% empty in this snapshot (for example `host_since`,
  `host_response_rate`, `instant_bookable`, `bathrooms`).
- A few prices are clearly invalid (for example one listing at $96,899).
- About 85% of listings are entire homes.
