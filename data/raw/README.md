# Faculty data (not included)

The app builds teams from two CSV files that the ADS 5984 course provided: `authors.csv` and
`publications.csv`. They are not redistributed in this repository.

To run the app, put both files here (plain `.csv` or zipped as `.csv.zip`), then build the index:

```bash
python scripts/build_index.py
```

Without them the grants.gov harvester and the solicitation browser still work, and `pytest` skips
the tests that need the faculty files.
