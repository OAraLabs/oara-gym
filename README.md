# OAra Gym

Local fine-tuning, DPO alignment, and statistical gating **Extension** for
[OAra Prometheus](https://github.com/OAraLabs/Prometheus) and
[OAra Beacon](https://github.com/OAraLabs/Beacon).

- **Out-of-process Extension:** Runs as its own companion service (`127.0.0.1`
  by default) and connects to Prometheus and Beacon through the minimal
  Extension hooks (`GET /integration/manifest`, `GET /v1/status`,
  `GET /v2/status` (`gym-status/2` with ETag/`304` for Beacon desktop & iOS),
  separate `POST /v1/control/*`, and consent-gated local trace export). Zero
  third-party or ML dependencies enter Prometheus core.
- **Single-machine first, multi-host ready:** One `gym.yaml` defaults to
  training and serving on the same local GPU box, with optional remote GPU
  orchestration.
- **Dual-adapter zero-extra-VRAM DPO:** Loads one 4-bit base model and attaches
  both a trainable `"policy"` LoRA and a frozen `"ref"` LoRA (~80 MiB overhead,
  chunked 256-token `log_softmax`, split-backward) so 9B DPO fits comfortably
  on a single 24 GiB GPU.
- **Two-step confirmed control plane:** Separate read-only status service and
  write-scoped control service (`intent` dry-run + `plan_sha256` -> `confirm`
  with 120 s expiry, single use, rate limits, and host `ENABLED`/`STOP` switches).

## Quick start

```bash
pip install -e .              # lightweight status/control + dataset CLI
pip install -e ".[train]"     # adds PyTorch, Unsloth, PEFT, bitsandbytes

oara-gym init                     # writes ~/.config/oara-gym/gym.yaml
oara-gym harvest                  # incrementally pull consented metadata from Prometheus
oara-gym run my-recipe --dry-run  # validate a recipe from ~/.config/oara-gym/recipes/
oara-gym run my-recipe            # execute recipe stages and write unified pipeline_state.json
oara-gym train-sft --help         # standalone LoRA/QLoRA SFT trainer
oara-gym train-dpo --help         # standalone dual-adapter LoRA/QLoRA DPO trainer
oara-gym serve-status             # read-only status + /integration/manifest on 127.0.0.1:18097
oara-gym serve-control            # separate two-step promote/rollback listener on 127.0.0.1:18098
```

## Connect to Prometheus (`prometheus.yaml`)

```yaml
extensions:
  gym:
    enabled: true
    kind: gym
    url: http://127.0.0.1:18097
    token_env: OARA_GYM_READ_TOKEN
    control_url: http://127.0.0.1:18098
    control_token_env: OARA_GYM_CONTROL_TOKEN
```

## Recipes

Keep your own training recipes outside the repository in
`~/.config/oara-gym/recipes/` (configurable via `paths.recipes_dir` in
`gym.yaml`). See `recipes/example-recipe.yaml` for the minimal schema template.

## License

MIT — OAra Labs (`support@oara.ai`).
