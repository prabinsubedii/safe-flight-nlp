# SafeFlight

SafeFlight reads tower inspection requests, plans round trips on a grid, and checks routes for restricted cells and battery limits. It compares regular expressions with two logistic regression parsers. All maps and requests are synthetic.

## Run the demo

Use Python 3.11 or later. No extra packages are needed. Run these commands from the project folder.

```text
python -m safe_flight.train
python -m safe_flight.learned_fields
python -m safe_flight.web
```

Open http://127.0.0.1:8765 and load an example. Choose **Compare all three** to run each parser on the same request. Use **Route checker** to try a prepared route. Press Ctrl+C in the terminal to stop.

## Run the evaluation

```text
python -m safe_flight.compare --split development
python -m safe_flight.compare --split test
python -m safe_flight.compare_challenge
```

Training and evaluation write to `artifacts/`. To repeat the challenge, add `--output-dir artifacts/challenge_repeat`. On the 16 challenge requests, rules got 3 full interpretations right, v1 got 5, and v2 got 13.
