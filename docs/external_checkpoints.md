# External snapshots

Use [the example](../configs/v2/resnet-external.yaml) and a local manifest. Experiment paths are relative to the experiment YAML. Snapshot paths are relative to the manifest. JSONL image paths are relative to the JSONL file.

```yaml
schema_version: 1
description: Two independently saved classifiers
snapshots:
  - {id: base, order: 0, format: safetensors, path: base.safetensors}
  - {id: adapted, order: 1, format: pytorch, path: adapted.pt}
```

The snapshot manifest has its own version. A single entry supports extraction and spectral analysis. Use distinct numeric orders and safe IDs. Include strictly increasing `step` on every entry for optimiser-time plots and speeds. Annotate `completed_task` when a phase actually ends and add distinct `phase_id` values if it recurs. The importer records absolute references and SHA-256 hashes. Supply sha256 per entry to check an expected digest. Extraction and resume verify them again. No external file is modified.

ResNet-18 expects the complete torchvision state dictionary including buffers and the configured num_classes head. Use safetensors or a trusted flat tensor dictionary loaded with weights_only. Nested trainer bundles, pickled modules and partial or renamed keys are unsupported. Every snapshot shares the same model and preprocessing contract. To score a subset of classes, replace the features-only task with

```yaml
tasks:
  - id: objects
    type: closed_set
    candidates: [cat, dog]
    class_indices: {cat: 2, dog: 0}
```

Supply matching labels in the evaluation JSONL for accuracy. Predictions use those two selected logits in candidate order. Add clean probe_fit examples for supervised probes. Without task-end annotations no fixed probe is possible.

## Staged CPU example

After generating the examples and activating the environment with the vision extra, run

```bash
cr prepare --config configs/v2/resnet-external.yaml --out runs/p2/staged
cr import-checkpoints --run runs/p2/staged
cr extract --run runs/p2/staged
cr analyse --run runs/p2/staged
cr report --run runs/p2/staged
```

## Reuse native snapshots

A native run exports `snapshots.yaml` in the same manifest format. Copy its resolved configuration to another file, remove training and set `checkpoints: {source: external, manifest: /absolute/path/to/run/snapshots.yaml}`. Use a new output path. The manifest contains model, input-size and task contracts and references the original weight files. Keep its contract unchanged. SmolVLM requires the pinned base, LoRA rank and alpha, precision and connector policy. The stored tensor keys must cover every trained component including the connector when enabled. For an earlier Tiny or SmolVLM weight file, supply a matching manifest manually. Legacy run metadata is unsupported.

For cross-model comparisons select both blocks explicitly via `compare_blocks`. Width equality cannot identify corresponding sites. Restrict direct coordinate comparisons to genuinely shared axes.
