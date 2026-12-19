# Banking GReaT LoRA Adapter

## Status

Banking preprocessing and tests are complete for the user-provided PaySim dataset. Model training and evaluation remain pending: the selected Python environment has CPU-only PyTorch and does not have `be_great` installed.

## Model

- Domain: Banking
- Base model: `tabularisai/Qwen3-0.3B-distil`
- Architecture: GReaT with LoRA
- Adapter location: `models/banking/banking_adapter_<timestamp>/`

## Intended Use

Generate de-identified banking tabular records for development and testing. Do not use generated records as real customer data or for credit decisions.

## Dataset Requirements

Use an appropriately licensed and de-identified dataset. Chronological transaction dates must be preserved. Customer/account identifiers must not leak across splits. Raw and sensitive datasets must remain outside Git.

## Prepared Dataset

The PaySim CSV has 6,362,620 rows and uses an ordinal `step` field instead of a calendar date. A deterministic 10,000-row streaming reservoir sample was pseudonymized and split chronologically. The current split has 6,970 train, 1,481 validation and 1,505 test rows with no sender/recipient entity overlap. Fraud is rare in the sample: 7 training examples, 0 validation examples and 2 test examples. Validation therefore cannot assess positive-fraud fidelity.

## Privacy and Release Gate

Release requires exact record overlap to be zero, no abnormal generated duplicate rate, passed structural validation, and review of held-out statistical and utility metrics. No adapter should be marked approved solely because training completed.

## Known Limitations

The shared trainer does not currently expose checkpoint resumption or validation callbacks. Near-duplicate, membership-inference, sensitive-leakage, TSTR, and baseline-comparison evaluation are also not implemented by this domain module. These checks remain release blockers and need maintainer coordination before changes to shared training code.
