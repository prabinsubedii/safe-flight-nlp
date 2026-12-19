# Synthetic data

- `synthetic_missions.json` has 192 training, 48 development, and 48 test requests. `python -m safe_flight.generate_data` regenerates it with seed 682.
- `challenge_missions.json` has 40 extra training requests and 16 separate challenge requests.
- `format_examples.json` has the small demo map and sample requests.
- `checker_examples.json` has 13 routes and their expected check results.

Each labeled request has a map ID and a reference answer. The parsers receive the request text and the map.
