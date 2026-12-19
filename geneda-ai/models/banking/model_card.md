# Banking GReaT LoRA Adapter

## Status

Banking preprocessing and focused tests are complete for the user-provided PaySim dataset. The domain evaluator now implements exact overlap, mixed-type near-duplicate screening, statistical/relationship fidelity, structural validation, and an optional TSTR utility path. A CPU training attempt was stopped at the user's request due to slow throughput; no adapter was saved, so no generated-data evaluation has run.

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

The shared trainer does not currently expose checkpoint resumption or validation callbacks. Membership-inference, sensitive-information leakage, and original-GReaT/statistical-baseline comparison remain unimplemented release checks. TSTR is configured for PaySim's `isFraud` target, but the prepared dataset has only 7 positive training examples, no positive validation examples, and 2 positive test examples; any utility result must be treated as unstable or insufficient. Training, adapter reload/generation, and all generated-data metrics remain pending.
