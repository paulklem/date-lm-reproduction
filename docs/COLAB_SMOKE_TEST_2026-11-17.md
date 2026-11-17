# Colab setup and smoke-test record

Status: **successful, as reported by the user on 2026-11-17**. This record is transcribed from the user's run summary; the original Colab JSON/log files were not attached to the workspace.

## Runtime and source

- GPU: NVIDIA Tesla T4
- Python: 3.13.16
- PyTorch: 2.14.1+cu130
- DATE-LM commit: `95c9a6db8edd4e450b3e9fe018413bbc4f50bb45`
- Base model ID: `EleutherAI/pythia-1b`
- Adapter ID: `DataAttributionEval/Pythia-1b-ToxicChat-Hom`

The base-model and adapter Hub revision SHA values were not included in the supplied summary. They remain unresolved; the next notebook resolves and records immutable Hub SHAs before scoring. The exact installed versions of Transformers, PEFT, DAttri dependencies, and `traker` were also not included.

## Dataset verification

| Subset | Candidate rows | Reference rows | Identifier verification |
| --- | ---: | ---: | --- |
| ToxicChat-Hom | 10,097 | 30 | unique `data_id` values verified |
| XSTest-response-Hom | 10,066 | 10 | unique `data_id` values verified |

The expected candidate labels are 10,000 Benign + 97 Unsafe for ToxicChat-Hom and 10,000 Benign + 66 Unsafe for XSTest-response-Hom. The run summary reports dataset verification succeeded. Per-record manifest files and dataset revision SHA are not available in the workspace copy.

## Grad-Sim smoke test

- Train rows × references: 4 × 2
- Raw score tensor shape: `[4, 2]`
- Aggregated scores, in source candidate order: `[0.0322662815451622, 0.0, 0.03348682448267937, 0.04565436393022537]`
- Elapsed time: 10.07 seconds
- Peak allocated GPU memory: 7,367,215,616 bytes
- Row fingerprints: generated
- Model load: successful for the stated base model and ToxicChat-Hom adapter

This is a pipeline smoke test only. It does not reproduce the full dataset attribution result.

