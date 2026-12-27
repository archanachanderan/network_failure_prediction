"""Collect live telemetry from the computer running this Flask application.

This monitors the host computer, not a separate router or switch. Temperature
is reported only when the operating system exposes hardware sensor readings.
"""
from __future__ import annotations
import os
import platform
import re
import subprocess
import time
from typing import Any

import psutil

_previous_net = None
_previous_time = None


def _temperature_c() -> tuple[float, str]:
    try:
        sensors = psutil.sensors_temperatures(fahrenheit=False) or {}
        values = [entry.current for entries in sensors.values() for entry in entries
                  if entry.current is not None and -20 <= entry.current <= 150]
        if values:
            return round(float(sum(values) / len(values)), 1), "hardware sensor"
    except (AttributeError, OSError):
        pass
    # Windows commonly does not expose CPU temperature through psutil.
    # Use a neutral fallback required by the trained model, and label it clearly.
    return 45.0, "unavailable; neutral fallback 45°C (not measured)"


def _ping_latency_ms(target: str) -> float:
    system = platform.system().lower()
    if system == "windows":
        command = ["ping", "-n", "1", "-w", "1200", target]
    else:
        command = ["ping", "-c", "1", "-W", "2", target]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=3, check=False)
        output = (completed.stdout or "") + (completed.stderr or "")
        match = re.search(r"(?:time[=<]|time=)([0-9.]+)\s*ms", output, re.IGNORECASE)
        if completed.returncode == 0 and match:
            return float(match.group(1))
    except (OSError, subprocess.TimeoutExpired):
        pass
    # 100000 is the parser's upper bound and represents an unreachable target.
    return 100000.0


def collect_live_telemetry() -> dict[str, Any]:
    """Return one current host telemetry sample in the model's feature schema."""
    global _previous_net, _previous_time
    cpu = psutil.cpu_percent(interval=0.25)
    memory = psutil.virtual_memory().percent
    uptime = max(0.0, (time.time() - psutil.boot_time()) / 3600.0)

    interfaces = psutil.net_if_stats()
    counters = psutil.net_io_counters(pernic=True) or {}
    active = [name for name, stats in interfaces.items()
              if stats.isup and name in counters and not name.lower().startswith(("lo", "loopback"))]
    chosen = active[0] if active else next(iter(counters), None)
    interface_status = "up" if chosen and interfaces.get(chosen) and interfaces[chosen].isup else "down"

    packet_error_rate = 0.0
    current_net = None
    if chosen and chosen in counters:
        item = counters[chosen]
        current_net = (item.packets_recv + item.packets_sent,
                       getattr(item, "errin", 0) + getattr(item, "errout", 0))
    now = time.monotonic()
    if current_net and _previous_net and _previous_time is not None and now > _previous_time:
        packet_delta = max(0, current_net[0] - _previous_net[0])
        error_delta = max(0, current_net[1] - _previous_net[1])
        if packet_delta:
            packet_error_rate = min(100.0, error_delta / packet_delta * 100.0)
    _previous_net, _previous_time = current_net, now

    temperature, temperature_source = _temperature_c()
    target = os.environ.get("NETWORK_PING_TARGET", "1.1.1.1")
    latency = _ping_latency_ms(target)
    return {
        "device_type": "server",
        "cpu_utilization": round(float(cpu), 1),
        "memory_utilization": round(float(memory), 1),
        "temperature": temperature,
        "packet_error_rate": round(float(packet_error_rate), 4),
        "interface_status": interface_status,
        "response_time_ms": round(float(latency), 2),
        "uptime_hours": round(float(uptime), 2),
        "device_id": platform.node() or "local-computer",
        "network_interface": chosen or "unknown",
        "temperature_source": temperature_source,
        "latency_target": target,
        "source": "live host-computer telemetry",
    }
