# SmartTriage

Route an English consumer complaint to one of nine financial product teams using the narrative alone. Compare candidate classifiers by macro F1 so that smaller product categories carry equal weight. Reserve the test set for final evaluation.

## Source data

Run `git lfs pull` to retrieve the historical CFPB complaint archive under `data/`. Its SHA-256 is listed in `data/checksums.json`. Use the Consumer complaint narrative as input and Product as the target.
