# Native outcome and passive state coverage

Run both verifiers on the same original archive. Each command takes the prospectively frozen per-game registration SHA and writes one JSON report.

```sh
python verify_windowed.py native-full-route.tgz strict-native-check.json --registration-sha256 REGISTRATION_SHA
python verify_adaptive.py native-full-route.tgz outcome-check.json --registration-sha256 REGISTRATION_SHA
```

The strict verifier requires every passive native state. The outcome verifier additionally checks journal CRCs, original input slots, deadlines, and each allowed isolated missing observation against the signed [Endeavor amendment](../../endeavor-outcome-evidence-amendment.json). The fixed-tape duplicate and its natural source require complete observed state in both analyses. Each missing pose has an explicit native clock and null coordinates. A strict result and an outcome-only result should be reported separately. Dependencies are Python 3.11 or newer and NumPy.
