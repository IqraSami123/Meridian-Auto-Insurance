"""
Pydantic models for the FNOL (First Notice of Loss) intake flow and the
structured events streamed to clients over chat / voice WebSockets.

Design rule (from spec): unknown values are `null`, never hallucinated.
Every collectible FNOL field therefore defaults to None / empty.
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


# --------------------------------------------------------------------------- #
# FNOL payload
# --------------------------------------------------------------------------- #
class Location(BaseModel):
    raw: Optional[str] = None          # what the caller said
    normalized: Optional[str] = None   # geocoder's formatted address
    lat: Optional[float] = None
    lng: Optional[float] = None


class Vehicle(BaseModel):
    role: Optional[str] = None         # "insured" | "third_party"
    year: Optional[int] = None
    make: Optional[str] = None
    model: Optional[str] = None
    color: Optional[str] = None
    plate: Optional[str] = None
    damage: Optional[str] = None


class ThirdParty(BaseModel):
    name: Optional[str] = None
    phone: Optional[str] = None
    insurer: Optional[str] = None
    notes: Optional[str] = None


class FNOLPayload(BaseModel):
    """The structured claim record assembled during intake."""
    policy_number: Optional[str] = None
    caller_name: Optional[str] = None
    consent_to_record: Optional[bool] = None
    incident_summary: Optional[str] = None
    incident_time: Optional[str] = None
    location: Location = Field(default_factory=Location)
    vehicles: list[Vehicle] = Field(default_factory=list)
    third_parties: list[ThirdParty] = Field(default_factory=list)
    injuries_reported: Optional[bool] = None
    police_involved: Optional[bool] = None
    witnesses: list[str] = Field(default_factory=list)
    notes: Optional[str] = None
    claim_id: Optional[str] = None


# --------------------------------------------------------------------------- #
# Conversation / flow state
# --------------------------------------------------------------------------- #
class FlowStep(str, Enum):
    GREETING = "greeting"
    CONSENT = "consent"
    SAFETY = "safety"
    IDENTITY = "identity"
    INTAKE = "intake"
    CONFIRM = "confirm"
    SUBMITTED = "submitted"
    ENDED = "ended"


# --------------------------------------------------------------------------- #
# Streamed events (server -> client). `type` discriminates them client-side.
# --------------------------------------------------------------------------- #
class EventType(str, Enum):
    SESSION = "session"
    TOKEN = "token"            # one streamed token of the assistant reply
    MESSAGE = "message"        # a complete assistant message
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    FNOL_UPDATE = "fnol_update"
    STATE = "state"
    REASONING = "reasoning"    # optional debug-panel breadcrumbs
    TTS = "tts"               # voice mode: text handed to (mock) TTS
    ERROR = "error"
    DONE = "done"             # the current turn is complete


def event(type_: EventType | str, **payload: Any) -> dict[str, Any]:
    """Tiny helper to build a JSON-serialisable event dict."""
    t = type_.value if isinstance(type_, EventType) else type_
    return {"type": t, **payload}


# --------------------------------------------------------------------------- #
# Inbound messages (client -> server)
# --------------------------------------------------------------------------- #
class InboundMessage(BaseModel):
    type: str                          # "user_text" | "audio" | "start_call" | "end"
    text: Optional[str] = None
    data: Optional[str] = None         # placeholder for base64 audio chunks


# --------------------------------------------------------------------------- #
# REST chat (non-streaming convenience endpoint)
# --------------------------------------------------------------------------- #
class ChatRequest(BaseModel):
    session_id: Optional[str] = None
    message: str


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    step: FlowStep
    fnol: FNOLPayload
    events: list[dict[str, Any]] = Field(default_factory=list)
