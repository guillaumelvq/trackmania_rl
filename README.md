# TrackmaniaRL project

```powershell
uv sync
uv run trackmaniarl validate run.yaml
uv run pytest
```

## Live Trackmania setup

1. In Openplanet's Plugin Manager, install the signed
   [**TrackmaniaRL Connect**](https://openplanet.dev/plugin/sac_getdata) plugin
   (`SAC_GetData`) version **2.4.0** and enable **School Mode**.
2. Replace every `REPLACE_WITH_YOUR_MAP_UID` value in `run.yaml`, record both
   boundaries, and rebuild geometry with the configured local `.Map.Gbx`.
3. Enter that map with a visible vehicle, then run:

```powershell
uv run trackmaniarl track check --config run.yaml
uv run trackmaniarl smoke run.yaml --transitions 100
```

The `openplanet` directory is a developer-reference source snapshot, not a
second plugin installation path. Do not run its loose script alongside the
managed Plugin Manager installation.

## Actor-critic configurations

`run-sac.yaml`, `run-redq.yaml` and `run-tqc.yaml` provide continuous telemetry
actor-critic models. `run-sd-sac.yaml` uses a categorical actor with the
78-action table. Configure your map in the selected file and use that filename
for validation, training, resume and benchmarking. No custom model code is required.

## Camera vision and PPO

Camera observations work with every RL family. Complete image configurations are
`run-q-vision.yaml`, `run-qr-vision.yaml`, `run-iqn-vision.yaml`,
`run-fqf-vision.yaml`, `run-sac-vision.yaml`, `run-redq-vision.yaml`,
`run-tqc-vision.yaml`, `run-sd-sac-vision.yaml` and `run-ppo-vision.yaml`.

Every RL algorithm also has `run-ALGORITHM-lidar.yaml` and
`run-ALGORITHM-lidar-vision.yaml`. The latter combines boundary lookahead and
telemetry with a camera CNN. Configure the geometry path and capture rectangle.
Both encoders receive gradients during training. `run-bc-lidar-vision.yaml` trains
paired BC from RGB/action archives with aligned 33-field telemetry rows.
Select one for validation, training, resume and benchmarking. Off-policy camera
templates use a 2048-transition replay buffer and batch size 32 to bound memory.

`run-bc-vision.yaml` uses supervised camera behavior cloning. Supply at least three
complete RGB/action archives from the `imitation_learning.vision_data` API, then
run `bc-train run-bc-vision.yaml --demo demonstrations/vision`. Resume with
`--resume artifacts/RUN/checkpoints/bc-latest.pt` and evaluate the selected
`bc-best-validation.pt` with `bc-benchmark`. Telemetry-only recordings lack RGB
frames and cannot train this model.

`run-ppo.yaml` selects supported local on-policy PPO with telemetry.
`run-ppo-vision.yaml` selects PPO with a CNN and four grayscale 84x84 camera frames.
Set map UIDs and paths in the configuration you use. For camera training, install
`uv add "trackmaniarl[trackmania,distributed,vision]"`, set the `capture` rectangle
to the visible game viewport, and keep that viewport unobstructed.

```powershell
uv run trackmaniarl validate run-ppo-vision.yaml
uv run trackmaniarl train run-ppo-vision.yaml
```

PPO runs locally and uses fresh fixed-length rollouts. Its total transition budget
must be divisible by `sequence_length`. Telemetry and geometry still supply rewards
and race termination when the policy uses vision. Camera capture and telemetry
are sampled sequentially, not from an atomic game-engine snapshot.

## Optional Weights & Biases logging

The generated run writes local JSONL logs only. To opt in to W&B, add the extra
and configure an additional logger explicitly:

```powershell
uv add "trackmaniarl[trackmania,distributed,wandb]"
```

```yaml
components:
  additional_loggers:
    - class_path: trackmaniarl.observability.trackers:WandbTracker
      kwargs: {project: my-trackmania-agent}
```

Set `WANDB_API_KEY` in your private environment. Never commit it.
