"""Transport-free policy inference service.

No sockets, ports, subprocess, or multiprocessing. The service loads a
checkpoint once in ``__init__`` and answers ``ping`` / ``reset`` / ``infer``
via ``handle(request) -> dict`` / ``__call__``.

Infer results live under ``resp["data"]``; ``resp["data"]["actions"]`` is the
executable 38-dim absolute action chunk.

Example wiring with a model-serving framework such as Ray Serve::

    @serve.deployment(ray_actor_options={"num_gpus": 1})
    class PolicyDeployment:
        def __init__(self, checkpoint_path, **kw):
            self._svc = PolicyService(checkpoint_path, **kw)

        async def __call__(self, request: dict) -> dict:
            return self._svc.handle(request)
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor

import threading
import time

from posttrain.server.humanoid_policy import (
    ACTION_HORIZON,
    MODEL_ACTION_DIM,
    MODEL_STATE_DIM,
    SIM_STATE_DIM,
    HumanoidPolicy,
)
from posttrain.server.model_loading import ModelLoader
from posttrain.model.checkpoint_bundle import RTCError
from posttrain.server.rtc_protocol import RTCSession, envelope

# RPC names accepted in the request (under "__rpc__" or legacy "type").
RPC_PING = "ping"
RPC_RESET = "reset"
RPC_INFER = ("infer", "predict_action")

# Environment id sent in the connection metadata.
ENV_NAME = "humanoid_vla"


def build_metadata(policy: HumanoidPolicy) -> dict:
    """Build the connection metadata dict (mirrors the WebSocket server)."""
    result = {
        "env": ENV_NAME,
        "norm_key": policy.norm_key,
        "quat_order": policy.quat_order,
        "right_shoulder_pitch_coords": policy.right_shoulder_pitch_coords,
        "sim_action_dim": SIM_STATE_DIM,
        "model_action_dim": MODEL_ACTION_DIM,
        "model_state_dim": MODEL_STATE_DIM,
        "action_dim": MODEL_ACTION_DIM,
        "action_horizon": getattr(policy, "action_horizon", ACTION_HORIZON),
        "action_layout": policy.sim_action_layout,
        "model_action_layout": policy.model_action_layout,
        "used_lora": policy.used_lora,
    }
    if getattr(policy, "rtc_protocol_version", None) is not None:
        result.update(model_instance_id=policy.model_instance_id, checkpoint_id=policy.bundle.checkpoint_id,
                      action_hz=policy.bundle.contract.get("action_hz", 30),
                      action_mode=policy.action_mode, rtc=policy.rtc_capabilities())
    return result


class PolicyService:
    """Load-once, transport-free humanoid policy service.

    Args:
        checkpoint_path: Absolute path to ``steps_N_pytorch_model.pt`` (the run's
            ``config.yaml`` and ``dataset_statistics.json`` are read from the run
            dir automatically by the model loader).
        device: Torch device string.
        use_bf16: Load the model in bfloat16 (matches the launcher default).
        quat_order: Simulator quaternion order for root_quat ("wxyz" or "xyzw").
        right_shoulder_pitch_coords: "model" if sim already uses training sign;
            "sim" flips J20 shoulder-pitch on input and decoded output.
        unnorm_key: Dataset stats key (auto-resolved for single-dataset ckpts).
        norm_stats: Explicit normalization stats dict (highest priority).
        stats_path: Explicit path to a dataset_statistics.json.
        dump_dir: Optional debug dump root.
        dump_every: Dump one of every N inferences.
        live_log: Emit concise per-step live logs.
        base_ckpt / lora_adapter / force_lora: LoRA merge controls.
        model_loader: Builder for the policy; defaults to the repository loader
            (:func:`posttrain.server.model_loading.load_model`).
    """

    def __init__(
        self,
        checkpoint_path: str,
        device: str = "cuda",
        use_bf16: bool = True,
        quat_order: str = "wxyz",
        right_shoulder_pitch_coords: str = "model",
        unnorm_key: str | None = None,
        norm_stats: dict | None = None,
        stats_path: str | None = None,
        dump_dir: str | None = None,
        dump_every: int = 1,
        live_log: bool = False,
        live_log_dir: str | None = None,
        base_ckpt: str | None = None,
        lora_adapter: str | None = None,
        force_lora: bool = False,
        model_loader: ModelLoader | None = None,
        rtc_protocol_version: int | None = None,
    ) -> None:
        self.policy = HumanoidPolicy(
            ckpt_path=checkpoint_path,
            device=device,
            use_bf16=use_bf16,
            quat_order=quat_order,
            right_shoulder_pitch_coords=right_shoulder_pitch_coords,
            unnorm_key=unnorm_key,
            norm_stats=norm_stats,
            stats_path=stats_path,
            dump_dir=dump_dir,
            dump_every=dump_every,
            live_log=live_log,
            live_log_dir=live_log_dir,
            base_ckpt=base_ckpt,
            lora_adapter=lora_adapter,
            force_lora=force_lora,
            model_loader=model_loader,
            rtc_protocol_version=rtc_protocol_version,
        )
        self.metadata = build_metadata(self.policy)
        self.rtc_session = RTCSession(self.metadata) if rtc_protocol_version == 2 else None
        self._call_lock = threading.Lock()
        self._rtc_worker = (ThreadPoolExecutor(max_workers=1, thread_name_prefix="rtc-model")
                            if self.rtc_session is not None else None)

    # ------------------------------------------------------------------ RPC
    @staticmethod
    def _rpc_type(request: dict) -> str:
        return request.get("__rpc__", request.get("type", "infer"))

    @staticmethod
    def _payload(request: dict) -> tuple[dict, bool]:
        has_payload = isinstance(request.get("payload"), dict)
        return (request["payload"] if has_payload else request), has_payload

    def get_metadata(self) -> dict:
        """Return the connection metadata (parity with WS first-frame metadata)."""
        return dict(self.metadata)

    def submit_v2(self, request, owner) -> Future:
        """Share one inference worker across WebSocket and in-process callers."""
        immediate = Future()
        if not isinstance(request, dict):
            immediate.set_result(envelope({}, error=RTCError("SESSION_MISMATCH", "Expected request object")))
            return immediate
        kind = request.get("__rpc__")
        if kind in ("metadata", "get_metadata", "ping"):
            data = {} if kind == "ping" else self.get_metadata()
            immediate.set_result(envelope(request, data=data, kind=kind))
            return immediate
        reply_kind = "reset" if kind == "reset" else "inference_result"
        if not self._call_lock.acquire(blocking=False):
            immediate.set_result(envelope(request, error=RTCError("BUSY", "Model executor is busy"),
                                          kind=reply_kind))
            return immediate
        try:
            future = self._rtc_worker.submit(self._run_v2, request, owner, kind, reply_kind)
        except BaseException:
            self._call_lock.release()
            raise
        def release_if_cancelled(done):
            if done.cancelled():  # cancelled before the worker entered _run_v2
                self._call_lock.release()
        future.add_done_callback(release_if_cancelled)
        return future

    def handle_v2(self, request, owner):
        return self.submit_v2(request, owner).result()

    def _run_v2(self, request, owner, kind, reply_kind):
        session = self.rtc_session
        try:
            if kind == "reset":
                if session.prepare_reset(request, owner):
                    try:
                        self.policy.reset(request["payload"])
                    except Exception:
                        session.invalidate()
                        raise
                    session.commit_reset(request, owner)
                data = {"accepted_mode": session.config["rtc_mode"], "execution_mode": session.config["execution_mode"],
                        "ready": True}
                if session.config["rtc_mode"] == "off":
                    data["off_reason"] = session.config["off_reason"]
                return envelope(request, data=data, kind=kind)
            if kind != "infer":
                raise RTCError("RTC_MODE_MISMATCH", "v2 requires an explicit reset/infer RPC")
            payload = session.validate_infer(request, owner)
            try:
                result = self.policy.predict_action(dict(payload, request_id=request["request_id"]))
            except RTCError:
                raise
            except Exception:
                session.invalidate()
                raise
            return envelope(request, data=result)
        except Exception as error:
            return envelope(request, error=error, kind=reply_kind)
        finally:
            self._call_lock.release()

    def disconnect(self, owner):
        """Release an owner's v2 session after its last model call has finished."""
        with self._call_lock:
            if self.rtc_session.owner == owner:
                self.rtc_session.invalidate()

    def handle(self, request: dict) -> dict:
        """Route a single request. Never raises: errors are encoded in the envelope.

        Accepts both the simulator RPC form
        ``{"__rpc__": "infer", "request_id": ..., "payload": {...}}`` and the
        legacy flat form ``{"type": "infer", "image": ..., ...}``.
        """
        if getattr(self, "rtc_session", None) is not None:
            return self.handle_v2(request, self)
        if not isinstance(request, dict):
            return {
                "status": "error",
                "ok": False,
                "type": "unknown",
                "request_id": "default",
                "error": {"message": "Message must be a dict", "payload_type": str(type(request))},
            }

        req_id = request.get("request_id", "default")
        mtype = self._rpc_type(request)
        payload, has_payload = self._payload(request)

        if has_payload and getattr(self.policy, "rtc_protocol_version", None) == 1:
            payload = dict(payload, request_id=request.get("request_id") if "rtc" in payload else req_id)

        if mtype == RPC_PING:
            return {"status": "ok", "ok": True, "type": "ping", "request_id": req_id}

        if mtype == RPC_RESET:
            try:
                reset_fn = getattr(self.policy, "reset", None)
                if callable(reset_fn):
                    reset_fn(payload) if has_payload else reset_fn()
            except Exception as e:  # pragma: no cover - defensive
                return {
                    "status": "error",
                    "ok": False,
                    "type": "reset",
                    "request_id": req_id,
                    "error": {"message": str(e)},
                }
            return {"status": "ok", "ok": True, "type": "reset", "request_id": req_id}

        if mtype in RPC_INFER:
            t0 = time.perf_counter()
            try:
                if has_payload:
                    output = self.policy.predict_action(payload)
                else:
                    output = self.policy.predict_action(**payload)
            except Exception as e:
                return {
                    "status": "error",
                    "ok": False,
                    "type": "inference_result",
                    "request_id": req_id,
                    "error": {"message": str(e)},
                }
            infer_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "status": "ok",
                "ok": True,
                "type": "inference_result",
                "request_id": req_id,
                "data": output,
                "server_timing": {"infer_ms": infer_ms},
            }

        return {
            "status": "error",
            "ok": False,
            "type": "unknown",
            "request_id": req_id,
            "error": {"message": f"Unsupported message type '{mtype}'"},
        }

    __call__ = handle
