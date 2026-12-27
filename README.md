---
license: other
license_name: upstream-terms-preserved
license_link: LICENSE.md
task_categories:
- tabular-classification
configs:
- config_name: default
  data_files:
  - split: train
    path: extract/public/train.csv
  - split: validation
    path: extract/public/eval.csv
  - split: test
    path: extract/private/holdout.csv
---

<!-- dataset-factory:links -->
**Dataset Factory · v-dc6d9e53f6fc530a**

[Dataset website](https://earino.github.io/factory-fda-510k-180d-unresolved/versions/v-dc6d9e53f6fc530a/) · [GitHub release](https://github.com/earino/factory-fda-510k-180d-unresolved/releases/tag/v-dc6d9e53f6fc530a) · [Hugging Face](https://huggingface.co/datasets/earino/factory-fda-510k-180d-unresolved/tree/v-dc6d9e53f6fc530a) · [Catalogue](https://earino.github.io/dataset-factory-site/)

Artifact: ad64da0015e9541c9a7bd47ba0922b5859990c0c32244c9ce4027066fb75bf18
<!-- /dataset-factory:links -->

# Will a 510(k) premarket notification remain unresolved 180 days after FDA receipt?

Will a 510(k) premarket notification received by FDA remain without a recorded final decision 180 calendar days after receipt?

Derived from U.S. Food and Drug Administration (openFDA). This is not its official product.

Prediction time: At the FDA Document Control Center receipt date recorded in date_received, before FDA review interactions. All shipped features use values present at receipt or counts of strictly earlier date_received records.

Evaluation scope: `retrospective_research`. Public validation is development data. The downloadable labeled holdout is public; it is not cryptographically sealed. No final holdout benchmark score is claimed.

## Measured baseline

The existing runner was used unchanged on public validation. See `evaluation.json` for rows, controls, per-year results and limitations.

```json
{
  "full_model": {
    "auc": 0.6661679544578494,
    "brier": 0.2218481414425598
  },
  "majority_prior": {
    "auc": 0.5,
    "brier": 0.24418978670279945
  },
  "calendar_identity": {
    "auc": 0.5244281505452442,
    "brier": 0.2438871004955214
  }
}
```

## Limitations

- The openFDA 510(k) endpoint is a releasable/decided-record file; submissions still pending or never recorded are absent, so the frame is conditional on eventual presence and cannot estimate a live pending queue.
- The label uses calendar days from receipt to the recorded decision date; it includes applicant hold time and is not FDA review days or the MDUFA 90-FDA-day decision goal.
- Applicant strings are not normalized to corporate families; repeated applicants create clustering and the prior-submission counts are exact-string counts, not firm-level counts.
- The 180-day threshold is a design choice for launch planning, not a statutory or MDUFA deadline.
- Product codes, clearance types, and review practices drift over 2015-2023; the model is retrospective and should not be read as a historical real-time deployment.
- The K-prefix restriction excludes DEN and BK records; other 510(k) record types and CBER submissions are out of scope.
- The legacy PMN96CUR.ZIP has a stale Data.gov metadata record listing ODC-ODbL; this release deliberately uses the openFDA API under current CC0 terms and does not relicense the ZIP.
- CC0 covers copyright and related rights to the extent allowed by law; it does not grant trademark rights or clear any non-copyright database rights in third countries.
- No contact names, street addresses, or patient data are included; no GMDN content is used.
- The openFDA 510(k) endpoint is a releasable and decided-record file; submissions still pending or never recorded are absent, so the frame is conditional on eventual presence and cannot estimate a live pending queue. This also undercounts submissions that would have been unresolved at the cutoff but had no recorded decision at extraction.
- The label uses calendar days from receipt to the recorded decision date. It includes applicant hold time and is not FDA review days or the MDUFA decision goal.
- Applicant strings are not normalized to corporate families. Prior-submission counts are exact-string counts within the downloaded source universe, not firm-level or all-history counts.
- Product codes, clearance types, and review practices drift across the studied years. The model is retrospective and is not a historical real-time deployment.
- The K-prefix restriction excludes DEN and BK records. Other 510(k) record types and CBER submissions are out of scope. Non-K records are counted and excluded rather than aborting the build.
- The source is a current openFDA snapshot. No as-of revision ledger is published, so historical field availability and backfills are unverified; training_label_timing is unverified.
- Missing categorical values other than state are represented as UNKNOWN. State blanks are retained as publisher-meaningful blanks for foreign applicants. Missing data is not treated as zero.
- Prior counts use the downloaded source universe including embargo-gap records with earlier receipt dates, but exclude pre-2015 history and records not present in the API extract. This is a material interpretation of earlier records.
- No full-row availability ledger exists. Feature availability is documented at prediction time from publisher field semantics, but the historical publication lag of openFDA updates is not measured.
- The build checks publisher source examples and field coverage. If the API changes, the build fails rather than silently redefining the task.
- No persistence reference applies because rows are distinct submissions, not repeated periodic measurements.
- No uncertainty interval; observed differences do not establish universal headroom

## Loading and reproduction

Verify all downloaded files with `verify_dataset.py`. CSV splits live under `extract/`; `meta.json` declares the target and identifiers. `MANIFEST.json` binds data, source snapshot, code and measured evidence.

To reconstruct without network source drift, extract `source-snapshot.tar.gz` into a new cache directory, install `reproduction/requirements.txt` in an isolated Python environment, then run `python reproduction/dataset_run.py --output NEW_EMPTY_DIRECTORY --source-cache CACHE_DIRECTORY`. Compare the qualification artifact digest with this manifest. This performs full validation and baseline evaluation and may need worker resources.

See `LICENSE.md` for source terms and preserved attribution.
