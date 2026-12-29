#!/usr/bin/env python3
"""WebSocket/msgpack inference entrypoint.

Run as ``python -m posttrain.server.websocket_server --ckpt_path ...``. The
first frame sent on a new connection is the service metadata; afterwards the
client exchanges ``{"__rpc__": ..., "payload": {...}}`` msgpack messages.
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import logging
import socket
import sys
import time
import traceback
from pathlib import Path

try:
    import websockets
    import websockets.asyncio.server
except ImportError as exc:  # pragma: no cover - dependency/environment specific
    raise RuntimeError(
        "websockets>=13 is required for `python -m posttrain.server.websocket_server`. "
        "Install it or use PolicyService directly."
    ) from exc

from posttrain.server import msgpack_numpy
from posttrain.server.model_loading import load_model
from posttrain.server.service import PolicyService

logger = logging.getLogger(__name__)


def _summarize(value) -> str:
    try:
        import numpy as np

        if isinstance(value, np.ndarray):
            return f"ndarray(shape={value.shape}, dtype={value.dtype})"
        if isinstance(value, dict):
            return "{" + ", ".join(f"{k}: {_summarize(v)}" for k, v in value.items()) + "}"
        if isinstance(value, (list, tuple)):
            return f"{type(value).__name__}(len={len(value)})"
        return repr(value)
    except Exception:  # pragma: no cover - diagnostics only
        return f"<{type(value).__name__}>"


class WebSocketPolicyServer:
    """Serve PolicyService over WebSocket with msgpack-encoded messages."""

    def __init__(
        self,
        service: PolicyService,
        host: str,
        port: int,
        idle_timeout: int = -1,
    ) -> None:
        self.service = service
        self.host = host
        self.port = port
        self.idle_timeout = idle_timeout
        self.last_active = time.time()

    def serve_forever(self) -> None:
        asyncio.run(self.run())

    async def run(self) -> None:
        async with websockets.asyncio.server.serve(
            self._handler,
            self.host,
            self.port,
            compression=None,
            max_size=None,
        ) as server:
            if self.idle_timeout > 0:
                await self._idle_watchdog(server)
            else:
                await server.serve_forever()

    async def _idle_watchdog(self, server) -> None:
        while True:
            await asyncio.sleep(5)
            if time.time() - self.last_active > self.idle_timeout:
                logger.info("Idle timeout (%ss) reached, shutting down", self.idle_timeout)
                server.close()
                await server.wait_closed()
                break

    async def _handler(self, websocket) -> None:
        if self.service.rtc_session is not None:
            return await self._handler_v2(websocket)
        logger.info("Connection from %s opened", websocket.remote_address)
        packer = msgpack_numpy.Packer()
        await websocket.send(packer.pack(self.service.get_metadata()))

        while True:
            try:
                raw = await websocket.recv()
                msg = msgpack_numpy.unpackb(raw)
                self.last_active = time.time()
                logger.info("Received request: %s", _summarize(msg))
                ret = self.service.handle(msg)
                logger.info("Sending response: %s", _summarize(ret))
                await websocket.send(packer.pack(ret))
            except websockets.ConnectionClosed:
                logger.info("Connection from %s closed", websocket.remote_address)
                break
            except Exception:
                logger.exception("Unhandled websocket handler error")
                try:
                    await websocket.send(traceback.format_exc())
                    await websocket.close(
                        code=websockets.frames.CloseCode.INTERNAL_ERROR,
                        reason="Internal server error. Traceback included in previous frame.",
                    )
                except Exception:
                    logger.exception("Failed to send websocket error response")
                raise

    async def _handler_v2(self, websocket) -> None:
        from posttrain.model.checkpoint_bundle import RTCError
        from posttrain.server.rtc_protocol import envelope

        packer = msgpack_numpy.Packer()
        await websocket.send(packer.pack(self.service.get_metadata()))
        try:
            async for raw in websocket:
                try:
                    request = msgpack_numpy.unpackb(raw)
                    if isinstance(request, dict) and request.get("__rpc__") in ("infer", "reset"):
                        self.last_active = time.time()
                    # The model runs off the event loop, so a concurrent caller can
                    # read metadata and receive BUSY while inference is in flight.
                    future = self.service.submit_v2(request, websocket)
                    result = await asyncio.shield(asyncio.wrap_future(future))
                except Exception as error:
                    result = envelope({}, error=RTCError("INVALID_PREFIX", str(error)))
                await websocket.send(packer.pack(result))
        finally:
            # A cancelled socket does not cancel a model call already in progress.
            await asyncio.to_thread(self.service.disconnect, websocket)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Humanoid VLA WebSocket inference server"
    )
    parser.add_argument("--ckpt_path", "--checkpoint-path", dest="ckpt_path", required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=10101)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--use_bf16", action="store_true", dest="use_bf16")
    parser.add_argument("--no_bf16", action="store_false", dest="use_bf16")
    parser.set_defaults(use_bf16=True)
    parser.add_argument("--quat_order", default="wxyz", choices=["wxyz", "xyzw"])
    parser.add_argument("--right_shoulder_pitch_coords", default="model", choices=["model", "sim"])
    parser.add_argument("--unnorm_key", default=None)
    parser.add_argument("--stats_path", default=None)
    parser.add_argument("--dump_dir", default=None)
    parser.add_argument("--dump_every", type=int, default=1)
    parser.add_argument("--live_log", action="store_true")
    parser.add_argument("--live_log_dir", default=None)
    parser.add_argument("--base_ckpt", default=None)
    parser.add_argument("--lora_adapter", default=None)
    parser.add_argument("--force_lora", action="store_true")
    parser.add_argument(
        "--rtc_protocol_version", type=int, choices=[1, 2], default=None,
        help="Use v2 for trained or inference-time RTC. Version 1 only supports ordinary checkpoints.",
    )
    parser.add_argument("--idle_timeout", type=int, default=-1)
    parser.add_argument("--log_level", default="INFO")
    add_model_config_args(parser)
    return parser


def add_model_config_args(parser: argparse.ArgumentParser) -> None:
    """Config-resolution flags shared by the server entrypoints."""
    parser.add_argument(
        "--base_vlm",
        default=None,
        help="Override framework.qwenvl.base_vlm (local backbone weight dir).",
    )
    parser.add_argument(
        "--config_yaml",
        default=None,
        help="Explicit run config; defaults to <run_dir>/config.yaml.",
    )
    parser.add_argument(
        "--inference_config",
        default=None,
        help="Inference-only override merged on top of the run config.",
    )
    parser.add_argument(
        "--config_override",
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help="Dotlist config override, repeatable (framework.qwenvl.max_pixels=200704).",
    )


def build_model_loader(args):
    """Bind config-resolution flags onto the repository model loader."""
    return functools.partial(
        load_model,
        config_yaml=args.config_yaml,
        inference_config=args.inference_config,
        base_vlm=args.base_vlm,
        overrides=args.config_override,
    )


def main(argv=None) -> int:
    args = build_argparser().parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level.upper()), force=True)
    if not Path(args.ckpt_path).exists():
        logger.error("checkpoint not found: %s", args.ckpt_path)
        return 1

    service = PolicyService(
        checkpoint_path=args.ckpt_path,
        device=args.device,
        use_bf16=args.use_bf16,
        quat_order=args.quat_order,
        right_shoulder_pitch_coords=args.right_shoulder_pitch_coords,
        unnorm_key=args.unnorm_key,
        stats_path=args.stats_path,
        dump_dir=args.dump_dir,
        dump_every=args.dump_every,
        live_log=args.live_log,
        live_log_dir=args.live_log_dir,
        base_ckpt=args.base_ckpt,
        lora_adapter=args.lora_adapter,
        force_lora=args.force_lora,
        model_loader=build_model_loader(args),
        rtc_protocol_version=args.rtc_protocol_version,
    )

    hostname = socket.gethostname()
    try:
        local_ip = socket.gethostbyname(hostname)
    except socket.gaierror:
        local_ip = "127.0.0.1"
    logger.info(
        "Starting WS policy server on %s:%d (host=%s ip=%s)",
        args.host,
        args.port,
        hostname,
        local_ip,
    )
    logger.info("Metadata: %s", service.get_metadata())

    WebSocketPolicyServer(
        service=service,
        host=args.host,
        port=args.port,
        idle_timeout=args.idle_timeout,
    ).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
