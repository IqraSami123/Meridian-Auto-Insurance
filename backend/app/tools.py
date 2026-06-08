"""
Mock backend tools for the FNOL agent.

Every tool:
  * is an async function,
  * simulates network latency (300-800 ms),
  * randomly fails (~10%, where realistic) so retry logic is exercised,
  * returns realistic, deterministic-ish mock data.

The module also exposes:
  * OPENAI_TOOL_SCHEMAS  -> JSON schemas for OpenAI function calling
  * dispatch(name, args) -> runs a tool by name with retry + timing metadata
"""
from __future__ import annotations

import asyncio
import logging
import random
import time
import uuid
from typing import Any, Awaitable, Callable

log = logging.getLogger("meridian.tools")

# Tools that are allowed to randomly fail (transient backend hiccups).
_FLAKY = {
    "lookup_policy",
    "verify_caller_identity",
    "geocode_location",
    "check_existing_claims",
    "create_claim",
    "send_sms",
}
_FAILURE_RATE = 0.10


class ToolError(RuntimeError):
    """Raised when a mock tool's simulated backend fails."""


async def _simulate_io(name: str) -> None:
    """Artificial latency + occasional transient failure."""
    await asyncio.sleep(random.uniform(0.3, 0.8))
    if name in _FLAKY and random.random() < _FAILURE_RATE:
        raise ToolError(f"Upstream service for '{name}' timed out (simulated)")


# --------------------------------------------------------------------------- #
# Tool implementations
# --------------------------------------------------------------------------- #
_MOCK_POLICIES = {
    "MAI-100200": {
        "policy_number": "MAI-100200",
        "holder_name": "Jordan Avery",
        "status": "active",
        "vehicles": [
            {"year": 2021, "make": "Toyota", "model": "Corolla", "plate": "7XYZ123"}
        ],
        "coverage": ["liability", "collision", "comprehensive"],
        "deductible": 500,
    }
}


async def lookup_policy(policy_number: str | None = None, **_: Any) -> dict[str, Any]:
    await _simulate_io("lookup_policy")
    pol = _MOCK_POLICIES.get((policy_number or "").upper())
    if not pol:
        # Return a generic active policy so the demo always flows.
        return {
            "policy_number": (policy_number or "MAI-000000").upper(),
            "holder_name": None,
            "status": "active",
            "vehicles": [],
            "coverage": ["liability", "collision"],
            "deductible": 500,
            "note": "policy found (mock)",
        }
    return pol


async def verify_caller_identity(
    caller_name: str | None = None,
    policy_number: str | None = None,
    **_: Any,
) -> dict[str, Any]:
    await _simulate_io("verify_caller_identity")
    verified = bool(caller_name) and bool(policy_number)
    return {
        "verified": verified,
        "method": "knowledge_based" if verified else "insufficient_data",
        "caller_name": caller_name,
        "policy_number": (policy_number or "").upper() or None,
    }


async def geocode_location(raw_location: str | None = None, **_: Any) -> dict[str, Any]:
    await _simulate_io("geocode_location")
    seed = abs(hash(raw_location or "unknown"))
    lat = round(37.0 + (seed % 1000) / 1000.0, 6)
    lng = round(-122.0 - (seed % 777) / 1000.0, 6)
    return {
        "raw": raw_location,
        "normalized": f"{raw_location}, (geocoded)" if raw_location else None,
        "lat": lat,
        "lng": lng,
        "confidence": round(0.7 + (seed % 30) / 100.0, 2),
    }


async def check_existing_claims(policy_number: str | None = None, **_: Any) -> dict[str, Any]:
    await _simulate_io("check_existing_claims")
    open_claims = random.choice([0, 0, 0, 1])  # usually none
    return {
        "policy_number": (policy_number or "").upper() or None,
        "open_claims": open_claims,
        "claims": (
            [{"claim_id": f"CLM-{random.randint(10000, 99999)}", "status": "open"}]
            if open_claims
            else []
        ),
    }


async def create_claim(fnol_payload: dict[str, Any] | None = None, **_: Any) -> dict[str, Any]:
    await _simulate_io("create_claim")
    claim_id = f"CLM-{uuid.uuid4().hex[:8].upper()}"
    return {
        "claim_id": claim_id,
        "status": "filed",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "next_steps": "An adjuster will contact you within one business day.",
    }


async def send_sms(phone: str | None = None, message: str | None = None, **_: Any) -> dict[str, Any]:
    await _simulate_io("send_sms")
    return {"sent": True, "to": phone, "sid": f"SM{uuid.uuid4().hex[:16]}", "body": message}


async def schedule_callback(
    phone: str | None = None, preferred_time: str | None = None, **_: Any
) -> dict[str, Any]:
    await _simulate_io("schedule_callback")
    return {
        "scheduled": True,
        "phone": phone,
        "preferred_time": preferred_time,
        "callback_id": f"CB-{uuid.uuid4().hex[:6].upper()}",
    }


async def transfer_to_human(reason: str | None = None, **_: Any) -> dict[str, Any]:
    await _simulate_io("transfer_to_human")
    return {
        "transferred": True,
        "reason": reason,
        "queue": "claims_specialist",
        "eta_seconds": random.randint(30, 180),
    }


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
TOOL_FUNCS: dict[str, Callable[..., Awaitable[dict[str, Any]]]] = {
    "lookup_policy": lookup_policy,
    "verify_caller_identity": verify_caller_identity,
    "geocode_location": geocode_location,
    "check_existing_claims": check_existing_claims,
    "create_claim": create_claim,
    "send_sms": send_sms,
    "schedule_callback": schedule_callback,
    "transfer_to_human": transfer_to_human,
}


def _fn(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


# OpenAI function-calling schemas. `update_fnol` is an internal tool that lets the
# model persist structured fields it has collected, which drives FNOL progress events.
OPENAI_TOOL_SCHEMAS: list[dict] = [
    _fn("lookup_policy", "Look up a policy by its number.",
        {"policy_number": {"type": "string"}}, ["policy_number"]),
    _fn("verify_caller_identity", "Verify the caller against the policy. Call before intake.",
        {"caller_name": {"type": "string"}, "policy_number": {"type": "string"}},
        ["caller_name", "policy_number"]),
    _fn("geocode_location", "Normalize a free-text incident location into a structured address + coords.",
        {"raw_location": {"type": "string"}}, ["raw_location"]),
    _fn("check_existing_claims", "Check for open claims on a policy.",
        {"policy_number": {"type": "string"}}, ["policy_number"]),
    _fn("create_claim", "File the claim. Call ONLY after the caller confirms the summary.",
        {"fnol_payload": {"type": "object", "description": "The assembled FNOL JSON object."}},
        ["fnol_payload"]),
    _fn("send_sms", "Send an SMS to the caller (e.g. claim confirmation).",
        {"phone": {"type": "string"}, "message": {"type": "string"}}, ["phone", "message"]),
    _fn("schedule_callback", "Schedule a callback for the caller.",
        {"phone": {"type": "string"}, "preferred_time": {"type": "string"}}, ["phone"]),
    _fn("transfer_to_human", "Escalate to a human specialist (emergencies, refusals, edge cases).",
        {"reason": {"type": "string"}}, ["reason"]),
    _fn(
        "update_fnol",
        "Persist FNOL fields you have collected. Call this whenever you learn a new "
        "detail. Pass only the fields you are updating; omit unknowns (do not guess).",
        {
            "policy_number": {"type": "string"},
            "caller_name": {"type": "string"},
            "consent_to_record": {"type": "boolean"},
            "incident_summary": {"type": "string"},
            "incident_time": {"type": "string"},
            "location_raw": {"type": "string"},
            "location_normalized": {"type": "string"},
            "location_lat": {"type": "number"},
            "location_lng": {"type": "number"},
            "vehicles": {"type": "array", "items": {"type": "object"}},
            "third_parties": {"type": "array", "items": {"type": "object"}},
            "injuries_reported": {"type": "boolean"},
            "police_involved": {"type": "boolean"},
            "witnesses": {"type": "array", "items": {"type": "string"}},
            "notes": {"type": "string"},
        },
        [],
    ),
]


# --------------------------------------------------------------------------- #
# Dispatcher with retry + timing
# --------------------------------------------------------------------------- #
async def dispatch(name: str, args: dict[str, Any], retries: int = 2) -> dict[str, Any]:
    """
    Run a registered tool by name with retry on simulated failure.

    Returns a uniform envelope:
        {"ok": bool, "result"/"error": ..., "attempts": int, "latency_ms": int}
    """
    func = TOOL_FUNCS.get(name)
    if func is None:
        return {"ok": False, "error": f"unknown tool '{name}'", "attempts": 0, "latency_ms": 0}

    start = time.perf_counter()
    last_err: str | None = None
    for attempt in range(1, retries + 2):
        try:
            result = await func(**args)
            return {
                "ok": True,
                "result": result,
                "attempts": attempt,
                "latency_ms": int((time.perf_counter() - start) * 1000),
            }
        except ToolError as exc:
            last_err = str(exc)
            log.warning("tool %s failed (attempt %d/%d): %s", name, attempt, retries + 1, exc)
            await asyncio.sleep(0.2 * attempt)  # small backoff
    return {
        "ok": False,
        "error": last_err or "tool failed",
        "attempts": retries + 1,
        "latency_ms": int((time.perf_counter() - start) * 1000),
    }
