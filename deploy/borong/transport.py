"""Reliable single-worker WebSocket server for the Borong policy copy."""

from __future__ import annotations

import asyncio
import functools
import logging
import time
from concurrent.futures import ThreadPoolExecutor

import websockets.asyncio.server
import websockets.frames

from . import msgpack_numpy


class BorongWebsocketPolicyServer:
    """Keep GPU inference off the event loop and serialize model requests."""

    def __init__(
        self,
        policy,
        host: str | None = None,
        port: int = 8301,
        metadata: dict | None = None,
        ping_interval: float = 20.0,
        ping_timeout: float = 180.0,
        max_message_size: int = 32 * 1024 * 1024,
    ) -> None:
        self._policy = policy
        self._host = host
        self._port = port
        self._metadata = metadata or {}
        self._ping_interval = ping_interval
        self._ping_timeout = ping_timeout
        self._max_message_size = max_message_size
        self._inference_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="borong-policy-inference",
        )
        logging.getLogger("websockets.server").setLevel(logging.INFO)

    def serve_forever(self) -> None:
        asyncio.run(self.run())

    async def run(self) -> None:
        try:
            async with websockets.asyncio.server.serve(
                self._handler,
                self._host,
                self._port,
                compression=None,
                ping_interval=self._ping_interval,
                ping_timeout=self._ping_timeout,
                max_size=self._max_message_size,
                max_queue=4,
            ) as server:
                await server.serve_forever()
        finally:
            self._inference_executor.shutdown(wait=True, cancel_futures=True)

    async def _handler(self, websocket: websockets.asyncio.server.ServerConnection) -> None:
        logging.info("Borong connection opened from %s", websocket.remote_address)
        connected_at = time.monotonic()
        request_count = 0
        packer = msgpack_numpy.Packer()
        await websocket.send(packer.pack(self._metadata))

        while True:
            try:
                message = msgpack_numpy.unpackb(await websocket.recv())
                request_count += 1
                if isinstance(message, dict) and message.get("type", "infer") == "infer":
                    loop = asyncio.get_running_loop()
                    response = await loop.run_in_executor(
                        self._inference_executor,
                        functools.partial(self._route_message, message),
                    )
                else:
                    response = self._route_message(message)
                await websocket.send(packer.pack(response))
            except websockets.ConnectionClosed as exc:
                logging.info(
                    "Borong connection %s closed after %.1fs/%d messages: code=%s reason=%r",
                    websocket.remote_address,
                    time.monotonic() - connected_at,
                    request_count,
                    exc.code,
                    exc.reason,
                )
                break
            except Exception as exc:
                logging.exception("Borong WebSocket handler failure")
                try:
                    await websocket.send(
                        packer.pack(
                            {
                                "status": "error",
                                "ok": False,
                                "type": "server_error",
                                "request_id": "unknown",
                                "error": {"message": str(exc)},
                            }
                        )
                    )
                finally:
                    await websocket.close(
                        code=websockets.frames.CloseCode.INTERNAL_ERROR,
                        reason="Internal server error",
                    )
                break

    def _route_message(self, message: dict) -> dict:
        if not isinstance(message, dict):
            return self._error("unknown", "Request must be a dict")
        request_id = str(message.get("request_id", "default"))
        message_type = message.get("type", "infer")
        if message_type == "ping":
            return {"status": "ok", "ok": True, "type": "ping", "request_id": request_id}
        if message_type != "infer":
            return self._error(request_id, f"Unsupported message type: {message_type}")
        payload = message.get("payload", message)
        if not isinstance(payload, dict):
            return self._error(request_id, "Inference payload must be a dict")

        received_ns = time.time_ns()
        started = time.perf_counter()
        try:
            output = self._policy.infer(payload)
            response = {
                "status": "ok",
                "ok": True,
                "type": "inference_result",
                "request_id": request_id,
                "client_timestamp_ns": message.get("client_timestamp_ns"),
                "server_received_ns": received_ns,
                "server_completed_ns": time.time_ns(),
                "server_total_s": time.perf_counter() - started,
            }
            response.update(output)
            return response
        except Exception as exc:
            logging.exception("Borong policy inference failed request_id=%s", request_id)
            return {
                "status": "error",
                "ok": False,
                "type": "inference_result",
                "request_id": request_id,
                "client_timestamp_ns": message.get("client_timestamp_ns"),
                "server_received_ns": received_ns,
                "server_completed_ns": time.time_ns(),
                "error": {"message": str(exc)},
            }

    @staticmethod
    def _error(request_id: str, message: str) -> dict:
        return {
            "status": "error",
            "ok": False,
            "type": "inference_result",
            "request_id": request_id,
            "error": {"message": message},
        }
