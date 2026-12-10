"""Record or compare real RTC WebSocket runs in isolated reference/candidate processes."""

import argparse
import asyncio
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def source_snapshot(repo):
    """Identify the Python implementation including local uncommitted edits."""
    repo = repo.resolve()
    hasher = sha256()
    for path in sorted((repo / "posttrain").rglob("*.py")):
        hasher.update(str(path.relative_to(repo)).encode() + b"\0")
        hasher.update(bytes.fromhex(digest(path)))
    head = None
    if (repo / ".git").exists():
        head = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip()
    return {"path": str(repo), "head": head, "python_sha256": hasher.hexdigest()}


def observation(index, fixture):
    if fixture is not None:
        return {
            "state": fixture["state"][index].copy(),
            "image": fixture["image"][index].copy(),
            "lang": str(fixture["prompt"].item()),
        }
    state = np.zeros(38, np.float32)
    angle = 0.32 * index
    state[:7] = [0.12 + 0.02 * index, -0.05, 1.01, np.cos(angle), 0, 0, np.sin(angle)]
    state[7:36] = np.linspace(-0.2, 0.3, 29) + index * 0.015
    state[36:] = [0.3, 0.75]
    return {
        "state": state,
        "image": np.random.RandomState(42 + index).randint(
            256, size=(224, 224, 3), dtype=np.uint8
        ),
        "lang": "place the object",
    }


def make_server(args):
    import functools

    from posttrain.server import msgpack_numpy
    from posttrain.server.model_loading import load_model
    from posttrain.server.websocket_server import WebSocketPolicyServer
    from posttrain.server.service import PolicyService

    kwargs = {"rtc_protocol_version": args.protocol} if args.protocol else {}
    if args.base_vlm:
        kwargs["model_loader"] = functools.partial(load_model, base_vlm=args.base_vlm)
    service = PolicyService(
        str(args.checkpoint), device="cuda", use_bf16=args.bf16, **kwargs
    )
    return (
        service.policy,
        WebSocketPolicyServer(service, "127.0.0.1", 0),
        msgpack_numpy,
    )


async def record(args):
    import torch
    from websockets.asyncio.client import connect
    from websockets.asyncio.server import serve
    import transformers
    import diffusers

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device is unavailable")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    source = source_snapshot(args.repo)
    p, server, codec = make_server(args)
    fixture = np.load(args.observation) if args.observation else None
    a = observation(0, fixture)
    b = observation(1, fixture)
    arrays, statuses = {}, {}
    forced_noise = None
    if args.protocol:
        original = p.model.predict_action

        def predict(*inputs, **kwargs):
            if forced_noise is not None:
                kwargs["initial_noise"] = forced_noise
            return original(*inputs, **kwargs)

        p.model.predict_action = predict
    schema = "humanoid_abs38_v1"
    async with serve(
        server._handler, "127.0.0.1", 0, max_size=None, compression=None
    ) as ws_server:
        port = ws_server.sockets[0].getsockname()[1]
        async with connect(
            f"ws://127.0.0.1:{port}", max_size=None, compression=None
        ) as ws:
            metadata = codec.unpackb(await ws.recv())
            sid, counter = "parity", 0
            packer = codec.Packer()

            async def send(op, payload):
                nonlocal counter
                counter += 1
                msg = {
                    "__rpc__": op,
                    "request_id": f"req-{counter}",
                    "payload": payload,
                }
                if args.protocol == 2:
                    msg.update(
                        session_id=sid, model_instance_id=metadata["model_instance_id"]
                    )
                await ws.send(packer.pack(msg))
                response = codec.unpackb(await ws.recv())
                if not response["ok"]:
                    raise RuntimeError(response)
                return response.get("data")

            async def infer(name, obs, rtc=None):
                payload = dict(obs)
                if rtc is not None:
                    payload["rtc"] = rtc
                data = await send("infer", payload)
                if not data["ready"]:
                    raise RuntimeError(f"not ready: {name}")
                raw = p._sim_to_model_raw_state(*p._split_sim_state(obs["state"]))
                values = dict(
                    state_raw=raw,
                    state_model=p._prepare_model_state(raw),
                    **{
                        k: data[k]
                        for k in ("normalized_actions", "model_actions", "actions")
                    },
                )
                for k, v in values.items():
                    arrays[name + "/" + k] = np.asarray(v).copy()
                statuses[name] = {
                    k: data[k]
                    for k in ("rtc", "actions_start_step", "ready")
                    if k in data
                }
                print("recorded", name, flush=True)
                return data["actions"]

            async def reset(mode):
                nonlocal sid
                sid = "parity-" + mode
                payload = {
                    "rtc_mode": mode,
                    "execution_mode": "sync" if mode == "off" else "async",
                    "schema_id": schema,
                }
                if mode == "off":
                    payload["off_reason"] = "sync"
                await send("reset", payload)

            if args.protocol == 2:
                await reset("off")
            torch.manual_seed(args.seed)
            await infer("off_native", a)
            await infer("off_native_next", b)
            torch.manual_seed(args.seed)
            await infer("off_repeat", a)
            if args.protocol:
                if args.protocol == 2:
                    await reset("inference")

                def context(prev, delay, schedule=None):
                    val = {
                        "version": args.protocol,
                        "previous_actions": prev,
                        "delay_steps": delay,
                    }
                    if args.protocol == 2:
                        val["mode"] = "inference"
                    val["max_guidance_weight"] = 5.0
                    if schedule:
                        val["prefix_attention_schedule"] = schedule
                    return val

                empty = np.empty((0, 38), np.float32)
                first = await infer("bootstrap", a, context(empty, 0))
                await infer(
                    "own_queue", b, context(first[4:8].copy(), 2)
                )
                for i, length in enumerate((4, 12)):
                    delay = 1 if i == 0 else 3
                    prev = np.repeat(a["state"][None], length, axis=0)
                    prev[:, 0] += np.linspace(0.01, 0.11, length)
                    prev[:, 27] = np.linspace(0.1, 1.45, length)
                    prev[:, 36] = np.linspace(0.1, 0.9, length)
                    forced_noise = torch.randn(
                        (1, 50, 40),
                        generator=torch.Generator().manual_seed(args.seed + i),
                    )
                    await infer(
                        f"fixed_{length}",
                        b,
                        context(
                            prev,
                            delay,
                            "linear"
                            if args.protocol == 2 and i == 1
                            else None,
                        ),
                    )
    run = args.checkpoint.parent.parent
    info = {
        "seed": args.seed,
        "protocol": args.protocol,
        "mode": args.mode,
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_id": metadata.get("checkpoint_id"),
        "bf16": args.bf16,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "diffusers": diffusers.__version__,
        "device": torch.cuda.get_device_name(),
        "head_dtype": str(next(p.model.action_model.parameters()).dtype),
        "vlm_dtype": str(next(p.model.qwen_vl_interface.parameters()).dtype),
        "attn": p.model.qwen_vl_interface.model.config._attn_implementation,
        "config_sha256": digest(run / "config.yaml"),
        "stats_sha256": digest(run / "dataset_statistics.json"),
        "observation_sha256": digest(args.observation)
        if args.observation
        else "synthetic-v1",
        "rtc_metadata": metadata.get("rtc"),
        "statuses": statuses,
        "source": source,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)
    args.output.with_suffix(".json").write_text(json.dumps(info, indent=2))


def compare(reference, candidate, report, allowed_metadata=()):
    if reference.samefile(candidate):
        raise ValueError("reference and candidate are the same file")
    a, b = (
        json.loads(p.with_suffix(".json").read_text()) for p in (reference, candidate)
    )
    if (
        not a["protocol"]
        and a["source"]["python_sha256"] == b["source"]["python_sha256"]
    ):
        raise ValueError(
            "ordinary regression needs distinct baseline and candidate implementations"
        )
    # Older servers may emit null for optional, inapplicable capabilities.
    # Compare all populated fields and record any difference in null-field presence.
    metadata = [info.get("rtc_metadata") or {} for info in (a, b)]
    null_fields = sorted(key for key in metadata[0].keys() ^ metadata[1].keys()
                         if metadata[0].get(key) is None and metadata[1].get(key) is None)
    meta_errors = [
        k
        for k in a.keys() | b.keys()
        if k not in ("source", "rtc_metadata", *allowed_metadata) and a.get(k) != b.get(k)
    ]
    rtc_fields = metadata[0].keys() | metadata[1].keys()
    if any(
        metadata[0].get(key) != metadata[1].get(key)
        for key in rtc_fields
        if "rtc_metadata." + key not in allowed_metadata
    ):
        meta_errors.append("rtc_metadata")
    rows = []
    with np.load(reference) as old, np.load(candidate) as new:
        if not old.files or set(old.files) != set(new.files):
            raise ValueError("reference/candidate field sets differ or empty")
        cases = {"off_native", "off_native_next", "off_repeat"}
        if a["protocol"]:
            cases.update(("bootstrap", "own_queue"))
            cases.update(("fixed_4", "fixed_12"))
        if set(a["statuses"]) != cases:
            raise ValueError("reference did not exercise all required requests")
        fields = (
            "state_raw",
            "state_model",
            "normalized_actions",
            "model_actions",
            "actions",
        )
        required = {s + "/" + k for s in cases for k in fields}
        if a["protocol"]:
            for case, status in a["statuses"].items():
                expected = case == "own_queue" or case.startswith("fixed_")
                if status["rtc"]["applied"] != expected:
                    raise ValueError(
                        f"reference selected the wrong sampler state in {case}"
                    )
        if not required or required - set(old.files):
            raise ValueError("missing required reference fields")
        for k in sorted(old.files):
            x, y = old[k], new[k]
            if (
                x.shape != y.shape
                or x.dtype != y.dtype
                or not (np.isfinite(x).all() and np.isfinite(y).all())
            ):
                raise ValueError(f"incompatible field: {k}")
            u, v = x.astype(np.float64).ravel(), y.astype(np.float64).ravel()
            delta = np.abs(u - v)
            same = np.array_equal(x, y)
            denom = np.linalg.norm(u) * np.linalg.norm(v)
            cosine = None
            if denom:
                cosine = 1.0 if same else float(np.clip(u @ v / denom, -1.0, 1.0))
            rows.append(
                dict(
                    field=k,
                    shape=list(x.shape),
                    dtype=str(x.dtype),
                    exact=bool(same),
                    max_abs=float(delta.max()),
                    mae=float(delta.mean()),
                    cosine=cosine,
                )
            )
        repeated = all(
            np.array_equal(d["off_native/" + k], d["off_repeat/" + k])
            for k in fields
            for d in (old, new)
        )
    result = dict(
        reference=str(reference),
        candidate=str(candidate),
        reference_source=a["source"],
        candidate_source=b["source"],
        metadata_differences=meta_errors,
        allowed_metadata_differences=sorted(
            k for k in allowed_metadata
            if (a.get(k) != b.get(k)) or (
                k.startswith("rtc_metadata.")
                and metadata[0].get(k.split(".", 1)[1]) != metadata[1].get(k.split(".", 1)[1])
            )
        ),
        optional_null_metadata_fields=null_fields,
        repeat_exact=repeated,
        passed=not meta_errors and repeated and all(row["exact"] for row in rows),
        rows=rows,
    )
    report.write_text(json.dumps(result, indent=2))
    print(
        "pass:",
        result["passed"],
        "metadata differences:",
        meta_errors,
        "max_abs:",
        max(r["max_abs"] for r in rows),
    )
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="operation", required=True)
    rec = sub.add_parser("record")
    rec.add_argument("--repo", type=Path, required=True)
    rec.add_argument("--base_vlm", default=None, help="Override framework.qwenvl.base_vlm.")
    rec.add_argument("--checkpoint", type=Path, required=True)
    rec.add_argument("--protocol", type=int, choices=(0, 1, 2), required=True)
    rec.add_argument("--mode", choices=("plain", "guided"), required=True)
    rec.add_argument("--bf16", action="store_true")
    rec.add_argument("--observation", type=Path)
    rec.add_argument("--seed", type=int, default=42)
    rec.add_argument("--output", type=Path, required=True)
    cmp = sub.add_parser("compare")
    for k in ("reference", "candidate", "report"):
        cmp.add_argument("--" + k, required=True, type=Path)
    cmp.add_argument(
        "--allow-metadata",
        action="append",
        default=[],
        metavar="KEY",
        help="Metadata key expected to differ (e.g. checkpoint, rtc_metadata.schema_id); repeatable.",
    )
    args = ap.parse_args()
    if args.operation == "compare":
        raise SystemExit(compare(args.reference, args.candidate, args.report, tuple(args.allow_metadata)))
    if (args.mode == "plain") != (args.protocol == 0):
        ap.error("plain uses protocol 0; guided uses protocol 1 or 2")
    sys.path.insert(0, str(args.repo.resolve()))
    asyncio.run(record(args))
