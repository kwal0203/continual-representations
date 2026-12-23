# Adding a task with JSONL and YAML

The generated three-task example is a complete data-only extension. To reproduce the change manually, start from a copy of [tiny-three-tasks.yaml](../configs/v2/tiny-three-tasks.yaml) with only count and colour. Keep only those records in the initial JSONL. Add a shape question for each scene and place this definition first in the ordered task list.

```yaml
- {id: shape, type: closed_set, candidates: [circle, square, triangle]}
```

An example for a scene containing two blue squares is

```json
{"id":"s042-shape","group_id":"s042","split":"eval","task":"shape","image":"data/s042.png","text":"What shape are the objects?","label":"square"}
```

Repeat for train, probe_fit and eval scenes. The generated fixture already includes these records. Give every example a unique ID and every underlying scene one group ID across tasks. A scene must stay in a single split. Each task gets one example per group. Supply at least one input modality. JSONL media paths stay inside the manifest directory. Optional fields include sha256 and metadata. An image-only classifier can omit text. A fixed prompt template may use `{text}` or literal instructions. Labels are passed only to training and evaluation.

For a fourth task on these same scenes, add a row per scene with task `plural`, question “Is there more than one object?” and the string label “no” for one object or “yes” for two or three. Append `{id: plural, type: closed_set, candidates: ['no', 'yes']}` to tasks. The fixture classifier expands its output vocabulary from ordered unique candidates. Validate that both labels occur in probe_fit. New candidate strings require retraining if they change the classifier head.

By default the task list defines training order. To revisit shape after count and keep colour as an evaluation-only task, specify the following under training.

```yaml
phases:
  - {id: shape-first, task: shape}
  - {id: counting, task: count}
  - {id: shape-return, task: shape}
```

Use `metrics: all` for automatic omission of unsupported analyses such as the colour fixed probe in this schedule. Each completed phase has a distinct snapshot. Fixed probes and task-end comparisons retain the reference ID. Signed forgetting uses the latest completed phase of that task.

For unlabelled extraction choose `type: features_only` and omit candidates. For scored tasks without evaluation labels, scores are stored and accuracy is omitted. To introduce a different task protocol, register a constructor in `registry.tasks` and follow [the task interfaces](../src/continual_representations/tasks/base.py).
