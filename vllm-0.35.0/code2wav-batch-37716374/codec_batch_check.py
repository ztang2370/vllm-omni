"""Check whether Code2Wav's incremental decoder gives a request the same PCM in
every CUDA-graph batch size.

Builds the Qwen3-Omni Code2Wav stage from the checkpoint's code2wav weights with
the deploy file's CUDA connector options, captures the incremental graphs the
server captures, and decodes the same codes for eight requests under several
groupings (one request per call, two, three, four, six, all eight, and mixed
per chunk). Each grouping is compared, request by request, with one request per
call. Chunk 1 has 4 frames and chunk 2 has 25 frames, as in the deploy file.

Usage (one CUDA GPU, VLLM_BATCH_INVARIANT=1, reviewed source on PYTHONPATH):
    python codec_batch_check.py MODEL_DIR DEPLOY_YAML OUT_JSON [--cpu-dry-run]
"""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml
from safetensors import safe_open
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeCode2WavConfig
from vllm.model_executor.determinism.batch_invariant import init_batch_invariance
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm_omni.model_executor.models.qwen3_omni.codec_stream import CodecStream
from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_code2wav import Qwen3OmniMoeCode2Wav

REQUESTS = 8
FIRST, STEADY = 4, 25


def connector_extra(deploy: Path) -> dict:
    data = yaml.safe_load(deploy.read_text())
    extra = dict(data["connectors"]["connector_of_shared_memory"]["extra"])
    extra.update(data["platforms"]["cuda"]["connectors"]["connector_of_shared_memory"]["extra"])
    return extra


def code2wav_weights(model_dir: Path):
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    for shard in sorted({name for key, name in index.items() if key.startswith("code2wav.")}):
        with safe_open(str(model_dir / shard), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if key.startswith("code2wav."):
                    yield key, handle.get_tensor(key)


def build(model_dir: Path, extra: dict, device: str) -> Qwen3OmniMoeCode2Wav:
    config = Qwen3OmniMoeCode2WavConfig(**json.loads((model_dir / "config.json").read_text())["code2wav_config"])
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=config, stage_connector_config={"extra": extra}),
        device_config=SimpleNamespace(device=device),
    )
    with set_default_torch_dtype(torch.bfloat16), torch.device(device):
        model = Qwen3OmniMoeCode2Wav(vllm_config=vllm_config)
    loaded = model.load_weights(code2wav_weights(model_dir))
    missing = sorted({name for name, _ in model.named_parameters()} - set(loaded))
    if missing:
        raise RuntimeError(f"code2wav parameters not loaded: {missing[:8]}")
    model.eval()
    model.precompute_snake_caches()
    model.enable_time_major_conv()
    return model


def decode(stream, model, codes, chunk1_groups, chunk2_groups):
    """Decode chunk 1 (4 frames) then chunk 2 (25 frames, 4 left-context frames)."""
    ids = [f"r{i}" for i in range(REQUESTS)]
    parts = {i: [] for i in range(REQUESTS)}
    for fresh, groups in ((True, chunk1_groups), (False, chunk2_groups)):
        for group in groups:
            if fresh:
                batch, lengths, contexts, seqs = codes[group][..., :FIRST], [FIRST] * len(group), [0] * len(group), [0] * len(group)
            else:
                batch, lengths, contexts, seqs = codes[group], [FIRST + STEADY] * len(group), [FIRST] * len(group), [1] * len(group)
            waves = stream.run(model, batch, lengths, contexts, [ids[i] for i in group], seqs, [fresh] * len(group))
            for i, wave in zip(group, waves, strict=True):
                parts[i].append(wave.float().cpu())
    torch.cuda.synchronize()
    if stream.fallback_rows:
        raise RuntimeError("a row took the windowed fallback; the comparison needs incremental graphs")
    stream.release_requests(ids)
    return [torch.cat(parts[i], dim=-1).flatten() for i in range(REQUESTS)]


def compare(reference, waves, cut):
    rows = []
    for ref, wave in zip(reference, waves, strict=True):
        assert ref.shape == wave.shape, (ref.shape, wave.shape)
        diff = (ref - wave).abs()
        lsb = ((ref.clamp(-1, 1) * 32767).round() - (wave.clamp(-1, 1) * 32767).round()).abs()
        changed = torch.nonzero(diff).flatten()
        rows.append({
            "identical": bool(changed.numel() == 0),
            "max_abs": float(diff.max()),
            "max_abs_int16": int(lsb.max()),
            "first_diff_sample": int(changed[0]) if changed.numel() else None,
            "last_diff_sample": int(changed[-1]) if changed.numel() else None,
            "chunk1_max_abs": float(diff[:cut].max()),
            "chunk2_max_abs": float(diff[cut:].max()),
        })
    return rows


def main():
    model_dir, deploy, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    dry_run = "--cpu-dry-run" in sys.argv[4:]
    extra = connector_extra(deploy)
    if dry_run:
        # CPU check of config, deploy options and weight names; the fused kernels need CUDA.
        model = build(model_dir, {**extra, "codec_fused_snake": False, "codec_time_major_conv": False}, "cpu")
        print("dry run ok:", type(model).__name__, sum(p.numel() for p in model.parameters()), extra)
        return
    assert os.environ.get("VLLM_BATCH_INVARIANT") == "1"
    init_batch_invariance()
    assert extra.get("codec_chunk_ramp") is None and extra["initial_codec_chunk_frames"] == FIRST
    assert extra["codec_chunk_frames"] == STEADY
    model = build(model_dir, extra, "cuda:0")
    stream = CodecStream(int(extra["codec_state_slots"]), FIRST, STEADY)
    graph_sizes = sorted({int(size) for size in extra["codec_graph_batch_sizes"]})
    with torch.inference_mode():
        stream.warmup(model, graph_sizes)
        generator = torch.Generator().manual_seed(20261212)
        config = model.config
        codes = torch.randint(
            config.codebook_size, (REQUESTS, config.num_quantizers, FIRST + STEADY), generator=generator
        ).to("cuda:0")
        each = [[i] for i in range(REQUESTS)]
        groupings = {
            "1 per call (repeat)": (each, each),
            "2 per call": ([[0, 1], [2, 3], [4, 5], [6, 7]],) * 2,
            "3 per call": ([[0, 1, 2], [3, 4, 5], [6, 7]],) * 2,
            "4 per call": ([[0, 1, 2, 3], [4, 5, 6, 7]],) * 2,
            "6 per call": ([[0, 1, 2, 3, 4, 5], [6, 7]],) * 2,
            "8 per call": ([list(range(REQUESTS))],) * 2,
            "chunk 1: 8 per call, chunk 2: 1 per call": ([list(range(REQUESTS))], each),
            "chunk 1: 1 per call, chunk 2: 8 per call": (each, [list(range(REQUESTS))]),
        }
        reference = decode(stream, model, codes, each, each)
        # Chunk 1's emitted length is the boundary between the two chunks' output.
        cut = decode_chunk1_length(stream, model, codes)
        results = {name: compare(reference, decode(stream, model, codes, *groups), cut) for name, groups in groupings.items()}
    report = {
        "torch": torch.__version__,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(0),
        "VLLM_BATCH_INVARIANT": os.environ.get("VLLM_BATCH_INVARIANT"),
        "captured_batch_sizes": stream.batches,
        "samples_per_request": int(reference[0].numel()),
        "chunk1_samples": cut,
        "groupings": {
            name: {"identical_requests": sum(row["identical"] for row in rows), "requests": rows}
            for name, rows in results.items()
        },
    }
    out.write_text(json.dumps(report, indent=1) + "\n")
    for name, value in report["groupings"].items():
        worst = max(row["max_abs_int16"] for row in value["requests"])
        print(f"{name}: {value['identical_requests']}/{REQUESTS} identical to 1 per call; max int16 difference {worst}")


def decode_chunk1_length(stream, model, codes):
    ids = ["probe"]
    wave = stream.run(model, codes[:1, :, :FIRST], [FIRST], [0], ids, [0], [True])[0]
    stream.release_requests(ids)
    return int(wave.numel())


if __name__ == "__main__":
    main()
