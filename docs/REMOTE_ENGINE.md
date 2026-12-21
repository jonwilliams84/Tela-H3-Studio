# Remote engine (`tela serve`)

By default Studio spawns `bin/tela` on the machine it runs on and reads the progress HUD
off that process's stdout. This branch adds a second engine mode: submit the same
invocation to a `tela serve` instance on another host over HTTP. That is what lets the
workbench run in a container on a cluster node while the RTX 3090 box does the rendering.

Nothing else changes. Studio still compiles the command, stages the media, checks the
result and muxes the audio locally; only the transport is different.

## Turning it on

Settings (`POST /api/settings`) or the config file:

| key | meaning |
|---|---|
| `engine_mode` | `local` (default) or `remote` |
| `engine_url` | e.g. `http://10.32.101.50:8765` |
| `engine_api_key` | sent as `Authorization: Bearer <key>` (or `x-api-key`) |
| `engine_remote_timeout` | seconds to wait for a job; `0` waits indefinitely |

Environment variables win over the config, so a container can be pointed at the GPU host
without touching config: `TELA_ENGINE_MODE=remote`, `TELA_ENGINE_URL=...`,
`TELA_ENGINE_API_KEY=...`.

Starting the far end:

```bash
tela serve --checkpoint <h3-checkpoint.safetensors> \
  --quant dit=int8 --vram-budget 18gb --spark on \
  --listen 0.0.0.0:8765 --api-key-file /etc/tela/api.key
```

Anything Studio would otherwise pass per request but the engine only accepts at startup
(`quant`, `vram-budget`, `spill-dir`, `gpu-limit`, `preset`, `text-encoder`, the `*-vae`
flags, `cuda-graph`, `qkv-chunk`, `preload-codecs`, `residency`, `refiner-residency`,
`plato-key`, `dwd-adapter`, `av-lambda`, `keep-int8-blocks`, ...) belongs on that command
line. Studio drops them and logs which ones it ignored:

```
[REMOTE] submitting to http://10.32.101.50:8765
Remote mode: server-pinned settings ignored for this job: quant=dit=int8, cuda-graph=auto, ...
```

## How the mapping works

`studio/services/remote_engine.py` parses the argv Studio already builds:

- rendering flags become top-level JSON fields on `POST /v1/videos`
  (`model`, `prompt`, `size`, `frames`, `seconds`, `seed`, `sampler`, `steps`, `cfg`,
  `audio`, `crf`, `pix_fmt`, `video_codec`, `video_preset`, `preview`, `first_frame`,
  `last_frame`, `window_*`, `pins`, `keyframe_until`, `refs[]`, ...)
- everything else rides in `"options": ["key=value", ...]`, which mirrors the CLI
- `--prompt @file` is read client-side (HTTP never expands `@`)
- `-i <media>` becomes the first `videos[]` / `images[]` slot, by extension
- `-o <path>` is where the finished artefact is written: `GET /v1/videos/{id}/content` for
  video, the decoded `b64_json` for a still
- a still (`--frames 1` or an image output suffix) goes to `POST /v1/images/generations`
  instead of the async video endpoints
- progress comes from `GET /v1/videos/{id}` (`status`, `progress`) and lands in
  `TaskManager.update_hud_status`, so the existing HUD/log broadcast works unchanged
- cancelling deletes the remote job (`DELETE /v1/videos/{id}`) and raises the same
  `任务已取消` the local path raises
- commands with no remote equivalent (`tela doctor`, `tela quantize`, `tela refmod`) fall
  back to the local binary rather than failing

## Not covered yet

- Pre-flight still inspects the local machine: `core/hardware_doctor.py` shells out to
  `nvidia-smi` and probes model files on disk, and `services/model_env_ops.py` downloads
  weights. In remote mode those need to read `GET /health` and `GET /v1/models` from the
  server instead.
- Media must reach the server somehow: `--allow-local-paths` with a shared mount,
  multipart upload, or `data:` URIs. Nothing uploads for you yet, and the server's body cap
  defaults to 256 MiB.
- `--from` (resume from latent/json/mp4) and the live preview frames (`/v1/videos/{id}/preview`)
  are not wired up; progress is polled, not streamed over SSE.
- Server-pinned controls are dropped and logged, not yet shown read-only in the UI.
