# Banking GReaT LoRA Adapter

## Status

Implementation and tests are present. Training and evaluation metrics are pending until a legally usable, de-identified banking dataset is supplied and training is run.

## Model

- Domain: Banking
- Base model: `tabularisai/Qwen3-0.3B-distil`
- Architecture: GReaT with LoRA
- Adapter location: `models/banking/banking_adapter_<timestamp>/`

## Intended Use

Generate de-identified banking tabular records for development and testing. Do not use generated records as real customer data or for credit decisions.

## Dataset Requirements

Use an appropriately licensed and de-identified dataset. Chronological transaction dates must be preserved. Customer/account identifiers must not leak across splits. Raw and sensitive datasets must remain outside Git.

## Privacy and Release Gate

Release requires exact record overlap to be zero, no abnormal generated duplicate rate, passed structural validation, and review of held-out statistical and utility metrics. No adapter should be marked approved solely because training completed.

## Known Limitations

The shared trainer does not currently expose checkpoint resumption or validation callbacks. Near-duplicate, membership-inference, sensitive-leakage, TSTR, and baseline-comparison evaluation are also not implemented by this domain module. These checks remain release blockers and need maintainer coordination before changes to shared training code.
