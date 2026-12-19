# Banking fine-tuning

The implementation is in `backend/training/banking/`. It reuses GReaT and LoRA with the repository's approved base model.

## Install

```powershell
cd geneda-ai/backend
python -m pip install -r requirements.txt
python -m pip install -r training/banking/requirements.txt
```

## Prepare and inspect

```powershell
$env:BANKING_PSEUDONYMIZATION_KEY = "use-a-private-random-secret-from-your-secret-manager"
python training/banking/train.py --input C:/path/banking.csv --config training/banking/config.yaml --prepare-only
```

Prepared, pseudonymized dataset files and metadata are written under `geneda-ai/models/banking/datasets/`. Configure the key through a secret manager in real use; never commit it. The pipeline preserves account/customer group membership while purging groups that cross chronological split boundaries.

CSV input is sampled with deterministic streaming reservoir sampling when it exceeds `max_rows`, then split chronologically using transaction dates or an ordinal `step` column. Sender and recipient identifiers are both checked for cross-split leakage.

For the supplied PaySim file, the preprocessing output currently contains 10,000 sampled rows: 6,970 train, 1,481 validation and 1,505 test rows. The validation sample contains no positive `isFraud` rows; this limits fraud-specific evaluation.

## Train

```powershell
cd geneda-ai/backend
python training/banking/train.py --prepared-dir ../models/banking/datasets --config training/banking/config.yaml
```

Training delegates to the existing `TabularTrainingPipeline` and uses its GReaT/LoRA implementation. The prepared-data option trains on the validated pseudonymized split files without requiring the original pseudonymization secret. The shared trainer currently does not support resuming from training checkpoints; `--resume` is rejected rather than being misrepresented as a true resume.

## Evaluate

Validation and held-out test evaluation are written to `geneda-ai/models/banking/metrics.json` after training. The current report does not yet include near-duplicate detection, membership inference, sensitive leakage, TSTR utility, or comparison against baseline generators; it must not be used by itself to approve a model. Direct evaluation also works:

```powershell
python -c "import pandas as pd; from training.banking.evaluate import evaluate_banking; r=pd.read_csv('C:/path/test.csv'); s=pd.read_csv('C:/path/synthetic.csv'); print(evaluate_banking(r,s))"
```

## Reload and generate

```powershell
python -c "from training.banking.train import reload_banking_adapter; m=reload_banking_adapter('../models/banking/banking_adapter_TIMESTAMP','training/banking/config.yaml'); print(m.sample(n_samples=100).head())"
```

## Tests

```powershell
python -m pytest tests/test_banking_preprocessing.py -q
```
