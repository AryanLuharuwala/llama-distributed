# GPUnet Python runtime — plugin architecture

Distributed-inference engines as standalone, separately-shippable modules.
A thin **core** owns the transport; each **engine** is its own pip package
discovered at runtime; the **client SDK** lets a workstation route HuggingFace
calls to a pool with a one-line import.

```
gpunet_runtime/              core, pure-stdlib, no ML deps
  wire.py        ACTV frame codec (cross-language contract w/ Go + C++)
  codec.py       C++-compatible tensor codec (SdtTensor/SdcdFrame)
  step_payload.py partitioned-step payload
  engine.py      EngineManifest + Engine/Worker protocols  ← the plugin contract
  serve.py       generic loopback serve loop
  registry.py    engine discovery (entry-points + PYTHONPATH dev fallback)
  __main__.py    python -m gpunet_runtime --engine X --role Y | --list-engines | --probe X

gpunet_engine_diffusion/     diffusion PP engine (SD/SDXL/SD3/Flux/PixArt + video)
gpunet_engine_transformers/  HF causal-LM PP engine (this milestone)
gpunet/                      client SDK: PoolClient, RemoteCausalLM, activate, CLI
dpp_runtime/                 compat shims → re-export the above (legacy launch path)
```

## Writing an engine

An engine package exposes a module-level `ENGINE` with a `manifest`
(`EngineManifest`) and a `make_worker(...)` returning a `Worker`
(`preload()` + `handle(frame) -> frames`).  Register it for production
discovery via the `gpunet.engines` entry-point:

```toml
[project.entry-points."gpunet.engines"]
myengine = "gpunet_engine_myengine:ENGINE"
```

In-repo (no install) it's discovered by the `gpunet_engine_*` PYTHONPATH scan.

The node launches a worker with
`python -m gpunet_runtime --engine <name> --role <role> --model <id> --port 0`,
reads `<handshake_token><port>` from stdout, and connects the loopback socket.

## Install (workstation)

```bash
pip install gpunet                      # client SDK (stdlib only)
pip install gpunet-engine-transformers  # only the engine(s) you run a rig for
```

## Use — route HuggingFace to a pool

```bash
export GPUNET_ENDPOINT=https://mypool.surds.co.in
export GPUNET_API_KEY=...      # if the pool requires it
export GPUNET_POOL_ID=42
```

```python
import gpunet.activate                       # transparent no-op if no pool reachable
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
m   = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B")  # runs on the pool
ids = m.generate(**tok("Hello,", return_tensors="pt"), max_new_tokens=64)
print(tok.decode(ids[0]))
```

Zero-edit mode: `gpunet enable-auto` installs an env-gated `.pth`; then
`GPUNET_AUTO=1 python any_script.py` routes any `transformers` use to the pool
with no code change.  `gpunet doctor` shows discovery status.

## Test

```bash
cd python && PYTHONPATH=$PWD python -m pytest \
  gpunet_runtime gpunet gpunet_engine_transformers dpp_runtime -q
```
