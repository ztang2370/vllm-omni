"""Measure closed-loop HTTP concurrency on the repeated H,D1,...,H,D6 trace."""
import argparse
import asyncio
import base64
import gzip
import hashlib
import io
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import wave
from collections import Counter
from pathlib import Path
from uuid import uuid4


TRACE = [name for i in range(1, 7) for name in ("H", f"D{i}")]
ENTRY = re.compile(r"Entry (\d+): (Mercury|Venus|Earth|Mars) has catalogue value (\d+) and observation number (\d+)\.")
FIELDS = ("catalogue value", "observation number")
# The mixed trace repeated eight times: 48 questions about H and eight about each D.
QUESTIONS = Counter(TRACE * 8)
ASR_PROMPT = "Transcribe the speech in this audio exactly. Write every number with digits."
AUDIO_TOKENS = 250  # Talker codec frames for an accuracy answer; timing keeps the deployment cap.
SOURCES = ("local_compute", "local_cache_hit", "external_kv_transfer")
METRIC = re.compile(r'^vllm:([^\s{]+)\{(.*)\} (\S+)')
LABEL = re.compile(r'([a-zA-Z_]\w*)="((?:[^"\\]|\\.)*)"')


def run_client(args, out, tokenizer, documents, write_prompts, port, metrics_port, env):
    # Use exactly the prompts the original CLI would read from its JSONL dataset.
    names = ["warm_short", "warm_long", "H"] + [f"D{i}" for i in range(1, 7)]
    docs = ["Name a colour of the sky."] + documents(tokenizer, 1, args.prefix_tokens, 100000)
    docs += documents(tokenizer, 1, args.prefix_tokens, 100)
    docs += documents(tokenizer, 6, args.prefix_tokens, 1000)
    dataset = out / "prompts.jsonl"
    write_prompts(dataset, docs, 0, args.output_tokens)
    prompts = {key: json.loads(line)["prompt"] for key, line in zip(names, dataset.read_text().splitlines(), strict=True)}
    spec = {
        "model": args.model, "mode": args.mode, "prefix_tokens": args.prefix_tokens,
        "rounds": args.rounds, "requests_per_round": args.requests_per_round, "concurrency": args.concurrency,
        "block_size": args.block_size, "output_tokens": args.output_tokens, "url": f"http://127.0.0.1:{port}",
        "store_url": f"http://127.0.0.1:{metrics_port}", "prompt_names": names,
        "prompt_sha256": {k: hashlib.sha256(p.encode()).hexdigest() for k, p in prompts.items()},
        "accuracy_concurrency": list(args.accuracy_concurrency),
        "accuracy_text_tokens": args.accuracy_text_tokens,
        "transcribe_root": str(args.transcribe_root) if args.transcribe_root else None,
    }
    (out / "trace.json").write_text(json.dumps(spec, indent=2))
    if args.accuracy_concurrency and not args.transcribe_root:
        rows = accuracy_questions(dict(zip(names, docs)), args.accuracy_concurrency)
        (out / "accuracy.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    # The sender is an independent process. Never allow the client to initialize a serving GPU.
    client_env = dict(env, CUDA_VISIBLE_DEVICES="", VLLM_TARGET_DEVICE="cpu")
    subprocess.run([sys.executable, str(Path(__file__).resolve()), str(out)], env=client_env, check=True)


def accuracy_questions(docs, levels):
    """Ask about distinct, uniquely numbered entries spread through each document.

    Each concurrency level gets its own questions, so a later level cannot reuse an
    earlier level's question blocks. Requests follow the timed H,D1,...,H,D6 order.
    """
    picks = {}
    for name, count in QUESTIONS.items():
        matches = list(ENTRY.finditer(docs[name]))
        ids = Counter(match.group(1) for match in matches)
        unique = [match for match in matches if ids[match.group(1)] == 1]
        total = count * len(levels)
        if len(unique) < total:
            raise ValueError(f"{name}: {len(unique)} uniquely numbered entries for {total} questions")
        picks[name] = [unique[k * (len(unique) - 1) // (total - 1)] for k in range(total)]
    rows = []
    for level_index, level in enumerate(levels):
        seen = Counter()
        for slot in range(sum(QUESTIONS.values())):
            name = TRACE[slot % len(TRACE)]
            k = seen[name]
            seen[name] += 1
            match = picks[name][level_index + k * len(levels)]
            field = k % 2
            doc = docs[name]
            rows.append({
                "level": level, "slot": slot, "document": name, "question": k, "entry": match.group(1),
                "field": FIELDS[field], "answer": match.group(3 + field),
                "doc_fraction": round(match.start() / len(doc), 4),
                "prompt": f"{doc}\nQuestion: What is the {FIELDS[field]} of Entry {match.group(1)}? "
                          "Answer with the number only.",
            })
    return rows


def sse_events(buffer):
    """Split complete server-sent events, returning their data fields and the remainder."""
    buffer = buffer.replace(b"\r\n", b"\n")
    events = []
    while b"\n\n" in buffer:
        event, buffer = buffer.split(b"\n\n", 1)
        for line in event.decode().splitlines():
            if line.startswith("data:"):
                events.append(line[5:].strip())
    return events, buffer


def read_counters(text):
    counters = Counter()
    for line in text.splitlines():
        match = METRIC.match(line)
        if not match:
            continue
        name, labels, value = match.groups()
        fields = dict(LABEL.findall(labels))
        if fields.get("stage") != "0":
            continue
        if name == "prompt_tokens_by_source_total":
            key = f"{name}.{fields['source']}"
        elif name.startswith("mooncake_store_operation_") and name.endswith(("keys_total", "seconds_sum", "seconds_count")):
            key = f"{fields['operation']}.{fields['status']}.{name.removeprefix('mooncake_store_operation_')}"
        elif name in {"num_preemptions_total", "request_queue_time_seconds_sum", "request_queue_time_seconds_count",
                      "prefix_cache_hits_total", "external_prefix_cache_hits_total", "prefix_cache_queries_total"}:
            key = name
        else:
            continue
        counters[key] += float(value)
    return dict(counters)


def account_sources(delta, rows, drain_tokens):
    names = [f"prompt_tokens_by_source_total.{name}" for name in SOURCES]
    tokens = {name: delta.get(key, 0) for name, key in zip(SOURCES, names)}
    # A final salted probe forces delayed stats to flush. Depending on the tick,
    # its own tokens or the preceding identical short probe can land in this interval.
    extra = sum(tokens.values()) - sum(row["input_tokens"] or 0 for row in rows)
    valid = (all(row["success"] for row in rows) and all(key in delta for key in names)
             and extra in (0, drain_tokens) and tokens["local_compute"] >= extra)
    if valid:
        tokens["local_compute"] -= extra
    return tokens, valid


async def closed_loop(order, concurrency, send):
    """Hand out the next index as soon as a full HTTP response frees a worker."""
    t0 = time.perf_counter()
    rows = [None] * len(order)
    next_index = 0
    in_flight = peak = 0

    async def worker():
        nonlocal next_index, in_flight, peak
        while next_index < len(order):
            idx = next_index
            next_index += 1
            start = time.perf_counter()
            in_flight += 1
            peak = max(peak, in_flight)
            try:
                result = await send(order[idx])
            except Exception as exc:
                result = {"success": False, "error": f"{type(exc).__name__}: {exc}", "input_tokens": None,
                          "output_tokens": None, "ttft_ms": None, "e2e_ms": None,
                          "audio_ttfp_ms": None, "audio_duration_ms": None}
            finally:
                in_flight -= 1
            end = time.perf_counter()
            rows[idx] = dict(index=idx, doc_id=order[idx], start_s=start-t0, end_s=end-t0, **result)

    await asyncio.gather(*(worker() for _ in range(min(concurrency, len(order)))))
    elapsed = time.perf_counter() - t0
    return {"requested": len(order), "elapsed_seconds": elapsed, "peak_in_flight": peak,
            "mean_in_flight": sum(r["end_s"] - r["start_s"] for r in rows) / elapsed, "requests": rows}


def positive_ms(seconds):
    return 1000 * seconds if seconds and math.isfinite(seconds) and seconds > 0 else None


async def run(out, spec, prompts):
    import aiohttp
    from vllm.benchmarks.lib.endpoint_request_func import RequestFuncInput
    from vllm_omni.benchmarks.patch.patch import async_request_openai_chat_omni_completions

    model, base = spec["model"], spec["url"]
    url = base + "/v1/chat/completions"
    timeout = aiohttp.ClientTimeout(total=300)
    connector = aiohttp.TCPConnector(limit=max(40, max(spec["concurrency"]) + 4))
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        if spec.get("transcribe_root"):
            await transcribe(session, out, spec)
            return

        async def send(doc):
            request = RequestFuncInput(prompt=prompts[doc], api_url=url, prompt_len=0,
                                       output_len=spec["output_tokens"], model=model, ignore_eos=True)
            result = await async_request_openai_chat_omni_completions(request, session)
            ttft = positive_ms(result.ttft)
            e2e = positive_ms(result.latency)
            audio = positive_ms(result.audio_ttfp)
            duration = positive_ms(result.audio_duration)
            good = bool(result.success and ttft and e2e and audio and duration and result.prompt_len > 0
                        and result.output_tokens == spec["output_tokens"])
            return {"success": good, "error": "" if good else (result.error or "invalid text/audio output"),
                    "input_tokens": result.prompt_len, "output_tokens": result.output_tokens,
                    "ttft_ms": ttft, "audio_ttfp_ms": audio, "audio_duration_ms": duration, "e2e_ms": e2e,
                    "text_sha256": hashlib.sha256(result.generated_text.encode()).hexdigest()}

        async def metrics(endpoint, dest):
            async with session.get(endpoint + "/metrics", timeout=30) as response:
                response.raise_for_status()
                text = await response.text()
            with gzip.open(dest, "wt") as file:
                file.write(text)
            return read_counters(text)

        async def drain():
            await asyncio.sleep(1.1)
            body = {"model": model, "messages": [{"role": "user", "content": "Say yes."}],
                    "temperature": 0, "max_tokens": 1, "modalities": ["text"], "cache_salt": uuid4().hex}
            async with session.post(url, json=body, timeout=60) as response:
                response.raise_for_status()
                tokens = (await response.json())["usage"]["prompt_tokens"]
            if not 0 < tokens < spec["block_size"]:
                raise ValueError("Telemetry probe must use less than one cache block")
            return tokens

        async def warm(label, names, cap, required=True):
            wave = await closed_loop(names, cap, send)
            (out / f"{label}.json").write_text(json.dumps(wave, allow_nan=False))
            print(label, sum(row["success"] for row in wave["requests"]), "/", len(names), flush=True)
            await drain()
            if required and any(not row["success"] for row in wave["requests"]):
                raise RuntimeError(f"{label}: failed warmup requests; see {label}.json")

        await warm("warmup-short", ["warm_short"] * 2, 1)
        await warm("warmup-long", ["warm_long"], 1)
        for cap in spec["concurrency"]:
            dest = out / f"c{cap}"
            dest.mkdir()
            if cap > 1:
                # Warm concurrent shapes on the same working set without populating
                # the Store with tens of extra long documents.
                await warm(f"warmup-c{cap}", TRACE * math.ceil(cap / len(TRACE)), cap, required=False)
            await warm(f"fill-c{cap}", list(dict.fromkeys(TRACE)), 1)
            await warm(f"prime-c{cap}", ["H"], 1)
            n = len(TRACE) if cap == 1 else spec["requests_per_round"]
            for r in range(1, spec["rounds"] + 1):
                stem = f"round-{r}"
                before = await metrics(base, dest / f"{stem}-before.txt.gz")
                wave = await closed_loop(TRACE * (n // len(TRACE)), cap, send)
                data = dict(mode=spec["mode"], prefix_tokens=spec["prefix_tokens"], max_concurrency=cap,
                            round=r, drain_input_tokens=None, raw_stage0_deltas={}, source_tokens={},
                            source_tokens_valid=False, **wave)
                target = dest / f"{stem}.json"
                # Keep the measured rows even when a failed server cannot return telemetry.
                target.write_text(json.dumps(data, allow_nan=False))
                try:
                    data["drain_input_tokens"] = await drain()
                    after = await metrics(base, dest / f"{stem}-after.txt.gz")
                    delta = {k: after.get(k, 0) - before.get(k, 0) for k in before.keys() | after.keys()}
                    data["raw_stage0_deltas"] = delta
                    data["source_tokens"], data["source_tokens_valid"] = account_sources(
                        delta, data["requests"], data["drain_input_tokens"])
                    if spec["mode"] in ("mooncake", "two_level"):
                        await metrics(spec["store_url"], dest / f"{stem}-store.txt.gz")
                except Exception as exc:
                    data["telemetry_error"] = f"{type(exc).__name__}: {exc}"
                target.write_text(json.dumps(data, allow_nan=False))
                ok = sum(row["success"] for row in data["requests"])
                print(f"{spec['mode']} {spec['prefix_tokens']} c{cap} r{r}: {ok}/{n} "
                      f"requests; peak={data['peak_in_flight']} elapsed={data['elapsed_seconds']:.1f}s", flush=True)

        if spec.get("accuracy_concurrency"):
            await accuracy(session, out, spec, metrics, drain)


async def stream_answer(session, url, payload):
    """Stream one chat answer, keeping its text and the concatenated PCM audio."""
    start = time.perf_counter()
    text, pcm, params, usage, errors = [], bytearray(), None, {}, []
    ttft = audio_ttfp = None
    chunks = 0
    async with session.post(url, json=payload) as response:
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {(await response.text())[:500]}")
        buffer = b""
        async for piece in response.content.iter_any():
            events, buffer = sse_events(buffer + piece)
            for event in events:
                if event == "[DONE]":
                    continue
                message = json.loads(event)
                if message.get("error") is not None:
                    errors.append(str(message["error"]))
                    continue
                if isinstance(message.get("usage"), dict):
                    for key, value in message["usage"].items():
                        if isinstance(value, int):
                            usage[key] = max(usage.get(key, 0), value)
                        elif key == "prompt_tokens_details" and isinstance(value, dict):
                            usage["cached_tokens"] = value.get("cached_tokens")
                for choice in message.get("choices") or []:
                    delta = choice.get("delta") or {}
                    content = delta.get("content")
                    audio = delta.get("audio") if isinstance(delta.get("audio"), dict) else {}
                    modality = message.get("modality") or (
                        "audio" if audio.get("data") else "text" if content else None)
                    if modality == "text" and content:
                        if ttft is None:
                            ttft = time.perf_counter() - start
                        text.append(content)
                    elif modality == "audio" and (audio.get("data") or content):
                        if audio_ttfp is None:
                            audio_ttfp = time.perf_counter() - start
                        with wave.open(io.BytesIO(base64.b64decode(audio.get("data") or content))) as reader:
                            shape = (reader.getnchannels(), reader.getsampwidth(), reader.getframerate())
                            if params not in (None, shape):
                                raise ValueError(f"audio chunk format changed from {params} to {shape}")
                            params = shape
                            pcm.extend(reader.readframes(reader.getnframes()))
                        chunks += 1
    return {"text": "".join(text), "pcm": bytes(pcm), "params": params, "usage": usage, "errors": errors,
            "chunks": chunks, "ttft": ttft, "audio_ttfp": audio_ttfp, "e2e": time.perf_counter() - start}


async def accuracy(session, out, spec, metrics, drain):
    """Answer document questions concurrently with text and audio after timing."""
    url = spec["url"] + "/v1/chat/completions"
    questions = [json.loads(line) for line in (out / "accuracy.jsonl").read_text().splitlines()]
    stage_override = {"sampling_params_list": [{}, {"max_tokens": AUDIO_TOKENS}]}
    probe = {"model": spec["model"], "messages": [{"role": "user", "content": "Say yes."}],
             "temperature": 0.0, "max_tokens": 2, "stream": True, "cache_salt": uuid4().hex}
    try:
        await stream_answer(session, url, dict(probe, **stage_override))
        override_ok = True
    except Exception as exc:
        print(f"accuracy: per-stage audio cap rejected ({type(exc).__name__}: {exc}); "
              "using the deployment Talker cap", flush=True)
        stage_override, override_ok = {}, False
    for cap in spec["accuracy_concurrency"]:
        dest = out / f"accuracy-c{cap}"
        dest.mkdir()
        rows = [row for row in questions if row["level"] == cap]

        async def ask(index, rows=rows, dest=dest):
            row = rows[index]
            result = {key: row[key] for key in ("slot", "document", "question", "entry", "field", "answer",
                                                 "doc_fraction")}
            result.update(success=False, error="", input_tokens=None, output_tokens=None, cached_tokens=None,
                          ttft_ms=None, audio_ttfp_ms=None, audio_duration_ms=None, e2e_ms=None, text="",
                          wav=None, audio_sha256=None, audio_chunks=0)
            payload = {"model": spec["model"],
                       "messages": [{"role": "user", "content": [{"type": "text", "text": row["prompt"]}]}],
                       "temperature": 0.0, "max_tokens": spec["accuracy_text_tokens"], "stream": True,
                       "stream_options": {"include_usage": True}, **stage_override}
            try:
                answer = await stream_answer(session, url, payload)
            except Exception as exc:
                result["error"] = f"{type(exc).__name__}: {exc}"
                return result
            params, pcm = answer["params"], answer["pcm"]
            if params and pcm:
                path = dest / f"{row['slot']:03d}.wav"
                with wave.open(str(path), "wb") as writer:
                    writer.setnchannels(params[0])
                    writer.setsampwidth(params[1])
                    writer.setframerate(params[2])
                    writer.writeframes(pcm)
                result.update(wav=path.name, audio_sha256=hashlib.sha256(pcm).hexdigest(),
                              audio_duration_ms=1000 * len(pcm) / (params[0] * params[1] * params[2]))
            usage = answer["usage"]
            result.update(
                text=answer["text"], input_tokens=usage.get("prompt_tokens"),
                output_tokens=usage.get("completion_tokens"), cached_tokens=usage.get("cached_tokens"),
                ttft_ms=positive_ms(answer["ttft"]), audio_ttfp_ms=positive_ms(answer["audio_ttfp"]),
                e2e_ms=positive_ms(answer["e2e"]), audio_chunks=answer["chunks"],
                error="; ".join(answer["errors"]))
            result["success"] = bool(answer["text"] and pcm and not answer["errors"] and result["input_tokens"])
            if not result["success"] and not result["error"]:
                result["error"] = "missing text, audio or usage"
            return result

        try:
            before = await metrics(spec["url"], dest / "before.txt.gz")
        except Exception as exc:
            before = None
            print(f"accuracy c{cap}: metrics unavailable ({exc})", flush=True)
        measured = await closed_loop(list(range(len(rows))), cap, ask)
        data = dict(mode=spec["mode"], prefix_tokens=spec["prefix_tokens"], max_concurrency=cap,
                    audio_tokens=AUDIO_TOKENS if override_ok else None, drain_input_tokens=None,
                    raw_stage0_deltas={}, source_tokens={}, source_tokens_valid=False, **measured)
        target = dest / "results.json"
        target.write_text(json.dumps(data, allow_nan=False))
        try:
            data["drain_input_tokens"] = await drain()
            after = await metrics(spec["url"], dest / "after.txt.gz")
            if before is not None:
                delta = {k: after.get(k, 0) - before.get(k, 0) for k in before.keys() | after.keys()}
                data["raw_stage0_deltas"] = delta
                data["source_tokens"], data["source_tokens_valid"] = account_sources(
                    delta, data["requests"], data["drain_input_tokens"])
        except Exception as exc:
            data["telemetry_error"] = f"{type(exc).__name__}: {exc}"
        target.write_text(json.dumps(data, allow_nan=False))
        ok = sum(row["success"] for row in data["requests"])
        print(f"{spec['mode']} {spec['prefix_tokens']} accuracy c{cap}: {ok}/{len(rows)} answered; "
              f"elapsed={data['elapsed_seconds']:.1f}s", flush=True)


async def transcribe(session, out, spec):
    """Transcribe every accuracy answer with the uncached deployment, text output only."""
    root = Path(spec["transcribe_root"])
    files = sorted(root.glob("*/accuracy-c*/*.wav"))
    if not files:
        raise RuntimeError(f"no accuracy audio under {root}")
    url = spec["url"] + "/v1/chat/completions"

    async def send(index):
        path = files[index]
        audio = base64.b64encode(path.read_bytes()).decode()
        body = {"model": spec["model"], "temperature": 0.0, "max_tokens": 64, "modalities": ["text"],
                "cache_salt": uuid4().hex,
                "messages": [{"role": "user", "content": [
                    {"type": "audio_url", "audio_url": {"url": f"data:audio/wav;base64,{audio}"}},
                    {"type": "text", "text": ASR_PROMPT}]}]}
        start = time.perf_counter()
        async with session.post(url, json=body) as response:
            payload = await response.text()
            if response.status != 200:
                return {"success": False, "error": f"HTTP {response.status}: {payload[:300]}", "transcript": None}
        transcript = json.loads(payload)["choices"][0]["message"]["content"]
        return {"success": isinstance(transcript, str), "error": "", "transcript": transcript,
                "e2e_ms": positive_ms(time.perf_counter() - start)}

    result = await closed_loop(list(range(len(files))), 32, send)
    result["files"] = [str(path.relative_to(root)) for path in files]
    result["prompt"] = ASR_PROMPT
    (out / "transcripts.json").write_text(json.dumps(result, allow_nan=False))
    ok = sum(row["success"] for row in result["requests"])
    print(f"transcribed {ok}/{len(files)} answers in {result['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    spec = json.loads((args.output_dir / "trace.json").read_text())
    dataset = (args.output_dir / "prompts.jsonl").read_text().splitlines()
    prompts = {k: json.loads(line)["prompt"] for k, line in zip(spec["prompt_names"], dataset, strict=True)}
    asyncio.run(run(args.output_dir, spec, prompts))
