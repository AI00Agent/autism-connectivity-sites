# Are autism connectivity models stable across scanning sites?

Data: ABIDE Preprocessed (CPAC, band-pass filtered, no global signal regression),
AAL region time series. Quality-checked subjects with mean framewise displacement
below 0.2, with equal numbers of autistic and typical participants at each site.

Method: correlation between region pairs; logistic regression and linear SVM;
leave one site out. Stability is the Jaccard overlap of the 100 largest weights,
compared with models trained on labels shuffled within site.

Run: `python abide.py`. Outputs go to `results/`.

## Results

514 subjects, 13 sites. Mean balanced accuracy on held-out sites:
logistic regression 0.632, linear SVM 0.629, age/sex/motion only 0.542.

| Logistic regression | Real | Shuffled | p (100 shuffles) |
|---|---|---|---|
| Accuracy | 0.632 | 0.505 | 0.010 |
| Top-100 overlap, leave one site out | 0.511 | 0.393 | 0.010 |
| Top-100 overlap, single-site models | 0.011 | 0.010 | 0.149 |

Prediction transfers modestly to new sites, but there is no clear evidence
that independent sites select the same connections.

## Limitations

- This is a research exercise, not a diagnostic tool.
- Leave-one-site-out folds share most training data, which inflates overlap.
  The single-site overlap avoids this but uses small samples.
- Large linear weights do not show that a connection causes anything.
- Matching class counts does not match age, sex or motion.

