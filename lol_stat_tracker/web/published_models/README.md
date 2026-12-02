# Published models

Shared models trained on a PC with `python -m lol_stat_tracker.pc` (collect, train, export) and committed here.
The server copies any new ones into its database at startup and loads each the first time a page needs it.

- `manifest.json`: name, version, games, test metrics and checksum of each model.
- `*.bin`: the model itself (joblib, zlib-compressed). Only load files from this repository: they're pickles.
