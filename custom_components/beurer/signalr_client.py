"""Beurer FreshHome SignalR WebSocket client using aiohttp."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Callable

import aiohttp

from .const import SIGNALR_URL, PROTOCOL_VERSION, DEFAULT_SOURCE

_LOGGER = logging.getLogger(__name__)

# SignalR JSON protocol record separator
RECORD_SEPARATOR = chr(0x1E)


def _describe_error(err: Exception) -> str:
    """Return a log-safe description of an exception (no URLs or secrets)."""
    status = getattr(err, "status", None)
    if status is not None:
        return f"{type(err).__name__} (HTTP {status})"
    return type(err).__name__


class BeurerSignalRClient:
    """Async SignalR client for Beurer FreshHome using raw WebSocket."""

    def __init__(
        self,
        access_token: str,
        on_state_callback: Callable[[str, dict[str, Any]], Any] | None,
        on_disconnect_callback: Callable[[str], Any] | None,
        on_connection_lost: Callable[[], Any] | None = None,
    ) -> None:
        self._access_token = access_token
        self._on_state_callback = on_state_callback
        self._on_disconnect_callback = on_disconnect_callback
        self._on_connection_lost = on_connection_lost
        self._logger = _LOGGER

        self._session: aiohttp.ClientSession | None = None
        self._ws: aiohttp.ClientWebSocketResponse | None = None
        self._connected = False
        self._closing = False
        self._receive_task: asyncio.Task | None = None
        self._device_last_seen: dict[str, float] = {}
        self._disconnect_timeout = 15

    @property
    def connected(self) -> bool:
        """Return True if the WebSocket is connected."""
        return self._connected

    async def async_connect(self) -> None:
        """Connect to SignalR hub."""
        if self._connected:
            return

        self._closing = False

        # Build URL with auth token
        hub_url = f"{SIGNALR_URL}?access_token={self._access_token}"

        self._session = aiohttp.ClientSession()

        try:
            self._ws = await self._session.ws_connect(hub_url)
            self._logger.debug("WebSocket connected")

            # Send SignalR handshake
            handshake = {"protocol": "json", "version": 1}
            await self._ws.send_str(json.dumps(handshake) + RECORD_SEPARATOR)
            self._logger.debug("Handshake sent: %s", handshake)

            # Wait for handshake response
            msg = await self._ws.receive()
            if msg.type == aiohttp.WSMsgType.TEXT:
                self._logger.debug("Handshake response: %s", msg.data)

            self._connected = True

            # Start receive loop
            self._receive_task = asyncio.create_task(self._receive_loop())

        except Exception as err:
            # Do not log the exception message: it can contain the WebSocket
            # URL including the access token.
            self._logger.error(
                "Failed to connect to SignalR hub: %s", _describe_error(err)
            )
            await self._close_resources()
            self._connected = False
            raise

    async def _close_resources(self) -> None:
        """Close WebSocket and HTTP session."""
        if self._ws is not None:
            try:
                if not self._ws.closed:
                    await self._ws.close()
            except Exception:
                pass
            self._ws = None

        if self._session is not None:
            try:
                if not self._session.closed:
                    await self._session.close()
            except Exception:
                pass
            self._session = None

    async def async_disconnect(self) -> None:
        """Disconnect from hub."""
        self._closing = True

        if self._receive_task and not self._receive_task.done():
            self._receive_task.cancel()
            try:
                await self._receive_task
            except asyncio.CancelledError:
                pass
        self._receive_task = None

        await self._close_resources()
        self._connected = False

    async def async_send_command(
        self, device_id: str, function: str, value: Any
    ) -> None:
        """Send command to device."""
        if not self._connected or not self._ws:
            raise RuntimeError("Not connected")

        # Build command payload as JSON string (second argument must be string)
        cmd_payload = {
            "function": function,
            "value": value,
            "version": PROTOCOL_VERSION,
            "valueType": "int",
            "type": "cmd",
            "source": DEFAULT_SOURCE,
        }

        # SignalR invocation message format
        invocation = {
            "type": 1,
            "target": "SendCommand",
            "arguments": [
                device_id,
                json.dumps(cmd_payload),
            ],
        }

        await self._ws.send_str(json.dumps(invocation) + RECORD_SEPARATOR)
        self._logger.debug("Command sent: %s", invocation)

    async def _receive_loop(self) -> None:
        """Main receive loop for WebSocket messages."""
        if not self._ws:
            return

        try:
            async for msg in self._ws:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    await self._handle_message(msg.data)
                elif msg.type == aiohttp.WSMsgType.CLOSED:
                    self._logger.debug("WebSocket closed")
                    break
                elif msg.type == aiohttp.WSMsgType.ERROR:
                    self._logger.error("WebSocket error")
                    break
        except asyncio.CancelledError:
            self._logger.debug("Receive loop cancelled")
        except Exception as err:
            self._logger.error(
                "Receive loop error: %s", _describe_error(err)
            )
        finally:
            was_connected = self._connected
            self._connected = False
            if was_connected and not self._closing:
                self._logger.warning("SignalR connection lost")
                await self._notify_connection_lost()

    async def _notify_connection_lost(self) -> None:
        """Notify the owner that the connection dropped unexpectedly."""
        if self._on_connection_lost is None:
            return
        try:
            result = self._on_connection_lost()
            if asyncio.iscoroutine(result):
                await result
        except Exception:
            self._logger.exception("Error in connection lost callback")

    async def _handle_message(self, data: str) -> None:
        """Handle incoming SignalR message."""
        # Split by record separator (messages can be batched)
        for msg_text in data.split(RECORD_SEPARATOR):
            if not msg_text:
                continue

            try:
                msg = json.loads(msg_text)
            except json.JSONDecodeError:
                continue

            msg_type = msg.get("type")

            # Type 1 = Invocation, Type 3 = Completion
            if msg_type == 1:
                # Server invocation (state update)
                target = msg.get("target")
                arguments = msg.get("arguments", [])

                if target == "ReceiveMessage" and len(arguments) >= 2:
                    device_id = arguments[0]
                    payload = arguments[1]
                    await self._handle_state_update(device_id, payload)

            elif msg_type == 3:
                # Completion (command response)
                self._logger.debug("Command completed: %s", msg)

    async def _handle_state_update(
        self, device_id: str, payload: str | dict[str, Any]
    ) -> None:
        """Handle device state update."""
        # Payload may be a JSON string, parse it
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except json.JSONDecodeError:
                return

        if not isinstance(payload, dict) or payload.get("type") != "device":
            return

        self._device_last_seen[device_id] = asyncio.get_event_loop().time()

        state = payload.get("state") or payload

        if self._on_state_callback:
            try:
                result = self._on_state_callback(device_id, state)
                if asyncio.iscoroutine(result):
                    await result
            except Exception:
                self._logger.exception("Error in state callback")
