"""Data update coordinator for Beurer FreshHome integration."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Callable, Dict, Set

from homeassistant.exceptions import (
    ConfigEntryAuthFailed,
    ConfigEntryNotReady,
    HomeAssistantError,
)

from .api import BeurerApiClientError, BeurerAuthError
from .const import DISCONNECT_TIMEOUT
from .models import BeurerDevice, LoginResponse

_LOGGER = logging.getLogger(__name__)

RECONNECT_INITIAL_DELAY = 5
RECONNECT_MAX_DELAY = 300


def _describe_error(err: Exception) -> str:
    """Return a log-safe description of an exception (no URLs or secrets)."""
    status = getattr(err, "status", None)
    if status is not None:
        return f"{type(err).__name__} (HTTP {status})"
    return type(err).__name__


class BeurerDataUpdateCoordinator:
    """Coordinator to manage Beurer devices and real-time updates.

    This class keeps a local cache of device states and notifies registered
    entity callbacks when updates arrive. It also handles token refresh with a
    per-coordinator asyncio.Lock to avoid race conditions and reconnects to
    the SignalR hub with exponential backoff.
    """

    def __init__(self, hass, entry, api_client) -> None:
        self.hass = hass
        self.entry = entry
        self.api_client = api_client
        self.signalr_client = None  # type: Optional[Any]
        self.device_states: Dict[str, Dict[str, Any]] = {}
        self.entity_callbacks: Dict[
            str, Set[Callable[[str, Dict[str, Any]], None]]
        ] = {}
        self._token_lock: asyncio.Lock = asyncio.Lock()
        self._reconnect_task: asyncio.Task | None = None
        self._stopping = False

        # Internal state helpers
        self._initialized = False

    async def async_setup(self) -> None:
        """Initialize coordinator: fetch devices and start SignalR."""
        self._stopping = False

        data = getattr(self.entry, "data", {}) or {}
        email = data.get("email")
        access_token = data.get("access_token") or data.get("token")
        refresh_token = data.get("refresh_token")

        if not email:
            raise ConfigEntryAuthFailed("Missing account e-mail in config entry.")

        # Validate and refresh token if needed before making API calls
        access_token = await self._ensure_valid_token(
            email, access_token, refresh_token
        )
        if not access_token:
            raise ConfigEntryAuthFailed("Unable to obtain a valid access token.")

        if self.api_client is None:
            raise ConfigEntryNotReady("Beurer API client is not available")

        # Load devices from API. Authentication problems require reauth,
        # everything else is treated as a temporary outage so Home Assistant
        # retries setup later.
        devices: list[BeurerDevice]
        try:
            devices = await self.api_client.get_devices(email, access_token)
        except BeurerAuthError as err:
            if not refresh_token:
                raise ConfigEntryAuthFailed(
                    "Refresh token expired or invalid."
                ) from err
            _LOGGER.debug("Device fetch was unauthorized, refreshing token")
            access_token = await self._async_refresh_access_token(refresh_token)
            try:
                devices = await self.api_client.get_devices(email, access_token)
            except BeurerAuthError as retry_err:
                raise ConfigEntryAuthFailed(
                    "Refresh token expired or invalid."
                ) from retry_err
            except BeurerApiClientError as retry_err:
                raise ConfigEntryNotReady(
                    f"Failed to fetch devices: {_describe_error(retry_err)}"
                ) from retry_err
        except BeurerApiClientError as err:
            raise ConfigEntryNotReady(
                f"Failed to fetch devices: {_describe_error(err)}"
            ) from err

        # Initialize device state cache
        now = time.time()
        for d in devices:
            self.device_states[d.id] = {
                "id": d.id,
                "name": d.name,
                "model": d.model,
                "user": d.user,
                "online": True,
                "last_seen": now,
            }

        if not await self._async_connect_signalr(access_token):
            raise ConfigEntryNotReady(
                "Unable to connect to the Beurer SignalR service"
            )

        self._initialized = True

    async def _async_connect_signalr(self, access_token: str | None) -> bool:
        """Connect the SignalR client with the current access token."""
        if not access_token:
            return False

        if self.signalr_client is not None:
            try:
                await self.signalr_client.async_disconnect()
            except Exception as err:  # pragma: no cover - defensive
                _LOGGER.debug(
                    "SignalR disconnect before reconnect failed: %s",
                    _describe_error(err),
                )
            finally:
                self.signalr_client = None

        try:
            from .signalr_client import BeurerSignalRClient

            client = BeurerSignalRClient(
                access_token=access_token,
                on_state_callback=self._on_state_update,
                on_disconnect_callback=self._on_disconnect,
                on_connection_lost=self._handle_connection_lost,
            )
            self.signalr_client = client
            await client.async_connect()
            _LOGGER.info("SignalR client connected successfully")
            return True
        except Exception as err:
            # Never log the exception text itself: it may contain the
            # WebSocket URL with the access token.
            _LOGGER.warning(
                "SignalR connection failed: %s", _describe_error(err)
            )
            self.signalr_client = None
            return False

    def _handle_connection_lost(self) -> None:
        """Schedule a reconnect after an unexpected SignalR disconnect."""
        if self._stopping:
            return
        _LOGGER.warning("SignalR connection lost; scheduling reconnect")
        self._schedule_reconnect()

    def _schedule_reconnect(self) -> None:
        """Start the reconnect loop if it is not already running."""
        if self._stopping:
            return
        if self._reconnect_task is not None and not self._reconnect_task.done():
            return
        self._reconnect_task = self.entry.async_create_background_task(
            self.hass, self._reconnect_loop(), "beurer_reconnect"
        )

    async def _reconnect_loop(self) -> None:
        """Reconnect to SignalR with exponential backoff and a fresh token."""
        delay = RECONNECT_INITIAL_DELAY
        try:
            while not self._stopping:
                await asyncio.sleep(delay)
                if self._stopping:
                    return

                data = getattr(self.entry, "data", {}) or {}
                refresh_token = data.get("refresh_token")
                if not refresh_token:
                    _LOGGER.warning(
                        "No refresh token available; reauthentication required"
                    )
                    self._start_reauth()
                    return

                try:
                    access_token = await self._refresh_and_persist_token(
                        refresh_token
                    )
                except BeurerAuthError:
                    _LOGGER.warning(
                        "Refresh token rejected; reauthentication required"
                    )
                    self._start_reauth()
                    return
                except Exception as err:
                    _LOGGER.debug(
                        "Token refresh during reconnect failed: %s",
                        _describe_error(err),
                    )
                    delay = min(delay * 2, RECONNECT_MAX_DELAY)
                    continue

                if await self._async_connect_signalr(access_token):
                    _LOGGER.info("SignalR client reconnected")
                    return

                delay = min(delay * 2, RECONNECT_MAX_DELAY)
        except asyncio.CancelledError:
            raise

    def _start_reauth(self) -> None:
        """Start the reauthentication flow for this config entry."""
        try:
            self.entry.async_start_reauth(self.hass)
        except Exception:  # pragma: no cover - defensive
            _LOGGER.exception("Unable to start reauthentication flow")

    async def async_shutdown(self) -> None:
        """Cleanup resources and disconnect SignalR client."""
        self._stopping = True

        if self._reconnect_task is not None:
            self._reconnect_task.cancel()
            try:
                await self._reconnect_task
            except asyncio.CancelledError:
                pass
            self._reconnect_task = None

        if self.signalr_client is not None:
            try:
                await self.signalr_client.async_disconnect()
            except Exception as err:
                _LOGGER.debug(
                    "SignalR disconnect failed: %s", _describe_error(err)
                )
            finally:
                self.signalr_client = None

        # Close API client if it provides a close method
        if hasattr(self.api_client, "close"):
            try:
                await self.api_client.close()
            except Exception:  # pragma: no cover
                pass

    async def _ensure_valid_token(
        self,
        email: str | None,
        access_token: str | None,
        refresh_token: str | None,
    ) -> str | None:
        """Ensure we have a valid access token, refreshing if needed.

        Args:
            email: User email (for logging purposes).
            access_token: Current access token to validate.
            refresh_token: Refresh token for token refresh.

        Returns:
            Valid access token or None if authentication fails.
        """
        if not email:
            _LOGGER.debug("No email available for token validation")
            return None

        auth_client = getattr(self.api_client, "_auth_client", None)
        if auth_client is None:
            _LOGGER.debug("No auth client available for token validation")
            return access_token

        # Check if current token is still valid
        if access_token and auth_client.validate_token(access_token):
            _LOGGER.debug("Access token is valid")
            return access_token

        _LOGGER.debug("Access token expired or invalid, attempting refresh")

        # Try to refresh the token
        if refresh_token:
            return await self._async_refresh_access_token(refresh_token)

        _LOGGER.error(
            "Unable to obtain valid access token. "
            "The refresh token may have expired. "
            "Triggering reauthentication."
        )
        raise ConfigEntryAuthFailed("Refresh token expired or invalid.")

    async def _async_refresh_access_token(self, refresh_token: str) -> str:
        """Refresh the access token, translating errors for setup."""
        try:
            return await self._refresh_and_persist_token(refresh_token)
        except BeurerAuthError as err:
            raise ConfigEntryAuthFailed(
                "Refresh token expired or invalid."
            ) from err
        except BeurerApiClientError as err:
            raise ConfigEntryNotReady(
                f"Unable to refresh access token: {_describe_error(err)}"
            ) from err

    async def _refresh_and_persist_token(self, refresh_token: str) -> str:
        """Refresh tokens and persist the result to the config entry."""
        auth_client = getattr(self.api_client, "_auth_client", None)
        if auth_client is None:
            raise BeurerAuthError("Authentication client is not available.")

        async with self._token_lock:
            new_tokens = await auth_client.refresh_token(refresh_token)
            self._persist_tokens(new_tokens)
        _LOGGER.debug("Token refreshed successfully")
        return new_tokens.access_token

    def _persist_tokens(self, new_tokens: LoginResponse) -> None:
        """Persist refreshed tokens in Home Assistant's config entry data."""
        data = dict(getattr(self.entry, "data", {}) or {})
        data["access_token"] = new_tokens.access_token
        data["refresh_token"] = new_tokens.refresh_token or data.get(
            "refresh_token", ""
        )
        data["expires_in"] = new_tokens.expires_in
        data["token_type"] = new_tokens.token_type

        self.hass.config_entries.async_update_entry(self.entry, data=data)

    async def async_send_command(
        self, device_id: str, function: str, value: Any
    ) -> None:
        """Send a command to a device via SignalR."""
        client = self.signalr_client
        if client is None or not client.connected:
            raise HomeAssistantError("Not connected to device")

        try:
            await client.async_send_command(device_id, function, value)
        except Exception as err:
            _LOGGER.error(
                "Failed to send command for device %s: %s",
                device_id,
                _describe_error(err),
            )
            self._schedule_reconnect()
            raise HomeAssistantError(
                f"Failed to send command: {_describe_error(err)}"
            ) from err

    async def async_register_entity(
        self, device_id: str, callback: Callable[[str, Dict[str, Any]], None]
    ) -> None:
        """Register an entity callback for a device state updates."""
        if device_id not in self.entity_callbacks:
            self.entity_callbacks[device_id] = set()
        self.entity_callbacks[device_id].add(callback)

        # Immediately push current state if available
        if device_id in self.device_states:
            try:
                callback(device_id, dict(self.device_states[device_id]))
            except Exception:  # pragma: no cover
                pass

    async def async_unregister_entity(
        self, device_id: str, callback: Callable[[str, Dict[str, Any]], None]
    ) -> None:
        """Unregister a previously registered entity callback."""
        if device_id in self.entity_callbacks:
            self.entity_callbacks[device_id].discard(callback)
            if not self.entity_callbacks[device_id]:
                del self.entity_callbacks[device_id]

    # Internal callbacks used by the SignalR client (if any) or internal updates
    async def _on_state_update(
        self, device_id: str, state_dict: Dict[str, Any]
    ) -> None:
        """Handle a state update for a device and notify registered entities."""
        if device_id not in self.device_states:
            self.device_states[device_id] = {
                "id": device_id,
                "name": state_dict.get("name", self.get_device_name(device_id)),
                "model": state_dict.get("model", self.get_device_model(device_id)),
                "user": state_dict.get("user", None),
                "online": True,
                "last_seen": time.time(),
            }

        # Merge new state into cached device state
        self.device_states[device_id].update(state_dict)
        self.device_states[device_id]["last_seen"] = time.time()
        # Notify all registered callbacks
        callbacks = list(self.entity_callbacks.get(device_id, set()))
        for cb in callbacks:
            try:
                cb(device_id, dict(self.device_states[device_id]))
            except Exception:  # pragma: no cover
                _LOGGER.debug(
                    "Entity callback raised exception for device %s", device_id
                )

    async def _on_disconnect(self, device_id: str) -> None:
        """Handle a device disconnect event (mark as timed out)."""
        if device_id not in self.device_states:
            self.device_states[device_id] = {
                "id": device_id,
                "name": self.get_device_name(device_id),
                "model": self.get_device_model(device_id),
                "user": None,
                "online": False,
                "last_seen": time.time(),
            }
        else:
            self.device_states[device_id]["online"] = False
            self.device_states[device_id]["last_seen"] = time.time()

        # Notify entities about the disconnect
        callbacks = list(self.entity_callbacks.get(device_id, set()))
        for cb in callbacks:
            try:
                cb(device_id, dict(self.device_states[device_id]))
            except Exception:  # pragma: no cover
                _LOGGER.debug(
                    "Entity callback raised exception on disconnect for device %s",
                    device_id,
                )

    def is_device_timed_out(self, device_id: str) -> bool:
        """Return True if the device has not sent an update for 15 seconds."""
        info = self.device_states.get(device_id, {})
        last_seen = info.get("last_seen")
        if last_seen is None:
            return True
        return (time.time() - last_seen) > DISCONNECT_TIMEOUT

    def get_device_model(self, device_id: str) -> str:
        """Return the device model for a given device_id or LR500 by default."""
        info = self.device_states.get(device_id, {})
        model = info.get("model")
        if model:
            return model
        # If we have no model yet, fall back to LR500 as a safe default
        return "LR500"

    def get_device_name(self, device_id: str) -> str:
        """Return the device name for a given device_id or a fallback."""
        info = self.device_states.get(device_id, {})
        name = info.get("name")
        if name:
            return name
        return f"Beurer Device {device_id}" if device_id else "Beurer Device"
