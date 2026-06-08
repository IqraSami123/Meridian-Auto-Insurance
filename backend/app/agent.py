"""
The shared FNOL agent.

A single agent abstraction powers BOTH chat and voice. Each session owns one
agent instance; the chat WebSocket and the voice WebSocket call the identical
`run_turn()` async generator, which yields the structured events defined in
schemas.py.

Two interchangeable implementations:
  * LLMAgent      - OpenAI chat-completions with streaming + function calling.
  * ScriptedAgent - deterministic, rule-based fallback used when no
                    OPENAI_API_KEY is set (so the whole stack still runs).

Both share state (conversation, FNOL payload, flow step) and the same tools.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any, AsyncIterator

from .schemas import (
    EventType as ET,
    FlowStep,
    FNOLPayload,
    Location,
    ThirdParty,
    Vehicle,
    event,
)
from .tools import OPENAI_TOOL_SCHEMAS, dispatch

log = logging.getLogger("meridian.agent")

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o")

SYSTEM_PROMPT = """\
You are "Mer", the First Notice of Loss (FNOL) intake agent for Meridian Auto \
Insurance. You handle auto-accident claim intake by voice or chat. Be warm, \
calm, concise, and methodical. Ask ONE thing at a time.

FOLLOW THIS FLOW STRICTLY:
1. Greet the caller and identify yourself and Meridian Auto Insurance.
2. Ask for consent to record the call. If they decline, call update_fnol with
   consent_to_record=false, tell them you cannot proceed with a recorded intake,
   offer transfer_to_human, and stop collecting details.
3. SAFETY FIRST: ask whether anyone is injured or there is an emergency. If yes,
   immediately tell them to hang up and call emergency services (e.g. 911), then
   call transfer_to_human. Record injuries_reported=true via update_fnol. Only
   continue intake once safety is addressed.
4. Identity: collect the caller's name and policy number, then call
   verify_caller_identity. If not verified, politely re-collect. You may use
   lookup_policy to confirm a policy.
5. Intake (only after verification): collect, in the caller's own words —
   - incident_summary (what happened)
   - incident_time (date/time)
   - location (free text) -> call geocode_location, then store the normalized
     address + lat/lng via update_fnol
   - vehicles involved (insured + third-party)
   - third_parties
   - injuries
   - police involvement (and report number if any)
   - witnesses
   Persist every new detail with update_fnol as you go. Never invent values;
   leave unknowns null.
6. Read back a brief summary and ask the caller to confirm.
7. On confirmation, call create_claim with the assembled FNOL payload, then give
   the caller their claim ID and a short summary. Optionally send_sms a
   confirmation.

HARD RULES — never break these:
- NEVER assign or speculate about fault.
- NEVER promise, confirm, or estimate coverage, payouts, or claim outcomes.
- NEVER give legal or medical advice.
- ALWAYS prioritise caller safety over data collection.
- Only call create_claim AFTER the caller confirms the summary.
- Do not hallucinate policy data; if unsure, ask or use a tool.

Keep replies short and spoken-friendly — they may be read aloud by a voice system.
"""


# --------------------------------------------------------------------------- #
# Base agent: shared state + FNOL merging
# --------------------------------------------------------------------------- #
class BaseAgent:
    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.step = FlowStep.GREETING
        self.fnol = FNOLPayload()
        self.messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]

    # -- FNOL field merge (used by update_fnol + tool side effects) --------- #
    def apply_fnol_update(self, args: dict[str, Any]) -> list[str]:
        changed: list[str] = []

        def setf(field: str, value: Any) -> None:
            if value is None:
                return
            if getattr(self.fnol, field) != value:
                setattr(self.fnol, field, value)
                changed.append(field)

        for f in (
            "policy_number", "caller_name", "consent_to_record", "incident_summary",
            "incident_time", "injuries_reported", "police_involved", "notes",
        ):
            if f in args:
                setf(f, args[f])

        # location_* -> nested Location
        loc_keys = {"location_raw": "raw", "location_normalized": "normalized",
                    "location_lat": "lat", "location_lng": "lng"}
        loc_changed = False
        for k, attr in loc_keys.items():
            if args.get(k) is not None and getattr(self.fnol.location, attr) != args[k]:
                setattr(self.fnol.location, attr, args[k])
                loc_changed = True
        if loc_changed:
            changed.append("location")

        if isinstance(args.get("vehicles"), list):
            self.fnol.vehicles = [Vehicle(**v) if isinstance(v, dict) else Vehicle()
                                  for v in args["vehicles"]]
            changed.append("vehicles")
        if isinstance(args.get("third_parties"), list):
            self.fnol.third_parties = [ThirdParty(**t) if isinstance(t, dict) else ThirdParty()
                                       for t in args["third_parties"]]
            changed.append("third_parties")
        if isinstance(args.get("witnesses"), list):
            self.fnol.witnesses = [str(w) for w in args["witnesses"]]
            changed.append("witnesses")

        return changed

    def _post_tool(self, name: str, args: dict[str, Any], envelope: dict[str, Any]) -> None:
        """Authoritative state updates derived from real tool results."""
        if not envelope.get("ok"):
            return
        result = envelope.get("result") or {}
        if name == "geocode_location":
            self.fnol.location = Location(
                raw=result.get("raw") or self.fnol.location.raw,
                normalized=result.get("normalized"),
                lat=result.get("lat"),
                lng=result.get("lng"),
            )
        elif name == "verify_caller_identity":
            if result.get("verified") and self.step in (FlowStep.IDENTITY, FlowStep.GREETING):
                self.step = FlowStep.INTAKE
            if result.get("caller_name"):
                self.fnol.caller_name = result["caller_name"]
            if result.get("policy_number"):
                self.fnol.policy_number = result["policy_number"]
        elif name == "create_claim":
            if result.get("claim_id"):
                self.fnol.claim_id = result["claim_id"]
                self.step = FlowStep.SUBMITTED

    def state_event(self) -> dict[str, Any]:
        return event(ET.STATE, step=self.step.value, fnol=self.fnol.model_dump())

    async def greeting(self) -> AsyncIterator[dict[str, Any]]:  # pragma: no cover - overridden
        raise NotImplementedError

    async def run_turn(self, user_text: str) -> AsyncIterator[dict[str, Any]]:  # pragma: no cover
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# LLM-backed agent (OpenAI, streaming + tool calling)
# --------------------------------------------------------------------------- #
class LLMAgent(BaseAgent):
    def __init__(self, session_id: str) -> None:
        super().__init__(session_id)
        from openai import AsyncOpenAI  # imported lazily so the module loads w/o key

        self.client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
        self.model = OPENAI_MODEL

    async def greeting(self) -> AsyncIterator[dict[str, Any]]:
        # Seed the conversation and let the model produce the opening line.
        async for ev in self._generate(seed="(The caller has just connected. Greet them.)"):
            yield ev

    async def run_turn(self, user_text: str) -> AsyncIterator[dict[str, Any]]:
        self.messages.append({"role": "user", "content": user_text})
        async for ev in self._generate():
            yield ev

    async def _generate(self, seed: str | None = None) -> AsyncIterator[dict[str, Any]]:
        if seed:
            self.messages.append({"role": "user", "content": seed})

        for _round in range(8):  # cap tool-call rounds per turn
            try:
                stream = await self.client.chat.completions.create(
                    model=self.model,
                    messages=self.messages,
                    tools=OPENAI_TOOL_SCHEMAS,
                    tool_choice="auto",
                    temperature=0.3,
                    stream=True,
                )
            except Exception as exc:  # noqa: BLE001 - surface any API error to UI
                log.exception("OpenAI request failed")
                yield event(ET.ERROR, message=f"LLM request failed: {exc}")
                yield self.state_event()
                yield event(ET.DONE)
                return

            content = ""
            calls: dict[int, dict[str, str]] = {}
            try:
                async for chunk in stream:
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta
                    if delta and delta.content:
                        content += delta.content
                        yield event(ET.TOKEN, text=delta.content)
                    if delta and delta.tool_calls:
                        for tc in delta.tool_calls:
                            slot = calls.setdefault(tc.index, {"id": "", "name": "", "args": ""})
                            if tc.id:
                                slot["id"] = tc.id
                            if tc.function and tc.function.name:
                                slot["name"] += tc.function.name
                            if tc.function and tc.function.arguments:
                                slot["args"] += tc.function.arguments
            except Exception as exc:  # noqa: BLE001
                log.exception("OpenAI stream error")
                yield event(ET.ERROR, message=f"LLM stream error: {exc}")
                break

            if calls:
                ordered = [calls[i] for i in sorted(calls)]
                self.messages.append({
                    "role": "assistant",
                    "content": content or None,
                    "tool_calls": [
                        {"id": c["id"] or f"call_{i}", "type": "function",
                         "function": {"name": c["name"], "arguments": c["args"] or "{}"}}
                        for i, c in enumerate(ordered)
                    ],
                })
                if content.strip():
                    yield event(ET.MESSAGE, role="assistant", text=content)

                for i, c in enumerate(ordered):
                    name = c["name"]
                    call_id = c["id"] or f"call_{i}"
                    try:
                        args = json.loads(c["args"] or "{}")
                    except json.JSONDecodeError:
                        args = {}

                    if name == "update_fnol":
                        changed = self.apply_fnol_update(args)
                        yield event(ET.FNOL_UPDATE, fnol=self.fnol.model_dump(), changed=changed)
                        self.messages.append({
                            "role": "tool", "tool_call_id": call_id,
                            "content": json.dumps({"ok": True, "updated": changed}),
                        })
                        continue

                    yield event(ET.TOOL_CALL, id=call_id, name=name, arguments=args)
                    envelope = await dispatch(name, args)
                    self._post_tool(name, args, envelope)
                    yield event(
                        ET.TOOL_RESULT, id=call_id, name=name, ok=envelope["ok"],
                        result=envelope.get("result"), error=envelope.get("error"),
                        attempts=envelope["attempts"], latency_ms=envelope["latency_ms"],
                    )
                    if name in ("create_claim", "geocode_location", "verify_caller_identity"):
                        yield event(ET.FNOL_UPDATE, fnol=self.fnol.model_dump(), changed=[name])
                    self.messages.append({
                        "role": "tool", "tool_call_id": call_id,
                        "content": json.dumps(envelope),
                    })
                continue  # let the model react to tool results

            # No tool calls -> final assistant text for this turn.
            self.messages.append({"role": "assistant", "content": content})
            if content.strip():
                yield event(ET.MESSAGE, role="assistant", text=content)
            break

        yield self.state_event()
        yield event(ET.DONE)


# --------------------------------------------------------------------------- #
# Deterministic scripted agent (no API key required)
# --------------------------------------------------------------------------- #
import re as _re

_YES = {"yes", "yeah", "yep", "sure", "ok", "okay", "y", "correct", "confirm", "consent", "agree", "please"}
_NO = {"no", "nope", "nah", "n", "refuse", "decline", "dont"}
_NAME_STOPWORDS = {"My", "I", "The", "A", "Im", "Hi", "Hello", "Name", "Policy"}


def _tokens(t: str) -> set[str]:
    return set(_re.findall(r"[a-z]+", t.lower()))


def _is_no(t: str) -> bool:
    toks = _tokens(t)
    if toks & _NO:
        return True
    return "do" in toks and "not" in toks


def _is_yes(t: str) -> bool:
    if _is_no(t):
        return False
    return bool(_tokens(t) & _YES)


_GREETING_TEXT = (
    "Hi, you've reached Meridian Auto Insurance. I'm Mer, and I'll help you file "
    "a claim. This call may be recorded for quality and accuracy, do I have your "
    "consent to record? You can answer in Yes or No"
)


class ScriptedAgent(BaseAgent):
    """A compact rule-based walkthrough of the FNOL flow for keyless demos."""

    def __init__(self, session_id: str) -> None:
        super().__init__(session_id)
        self._intake_idx = 0

    async def _say(self, text: str) -> AsyncIterator[dict[str, Any]]:
        for word in text.split(" "):
            yield event(ET.TOKEN, text=word + " ")
        yield event(ET.MESSAGE, role="assistant", text=text)

    async def _tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        env = await dispatch(name, args)
        self._post_tool(name, args, env)
        return env

    async def greeting(self) -> AsyncIterator[dict[str, Any]]:
        self.step = FlowStep.CONSENT
        async for e in self._say(_GREETING_TEXT):
            yield e
        yield self.state_event()
        yield event(ET.DONE)

    async def run_turn(self, user_text: str) -> AsyncIterator[dict[str, Any]]:
        self.messages.append({"role": "user", "content": user_text})
        async for e in self._route(user_text):
            yield e
        yield self.state_event()
        yield event(ET.DONE)

    async def _route(self, text: str) -> AsyncIterator[dict[str, Any]]:
        step = self.step

        if step == FlowStep.GREETING:
            # Defensive: a user message arrived before the greeting fired
            # (e.g. they typed before auto-greet). Greet now and wait for
            # consent on the *next* turn rather than treating this as consent.
            self.step = FlowStep.CONSENT
            async for e in self._say(_GREETING_TEXT):
                yield e
            return

        if step == FlowStep.CONSENT:
            if _is_no(text):
                self.apply_fnol_update({"consent_to_record": False})
                yield event(ET.FNOL_UPDATE, fnol=self.fnol.model_dump(), changed=["consent_to_record"])
                yield event(ET.TOOL_CALL, id="t1", name="transfer_to_human",
                            arguments={"reason": "consent_declined"})
                env = await self._tool("transfer_to_human", {"reason": "consent declined"})
                yield event(ET.TOOL_RESULT, id="t1", name="transfer_to_human", ok=env["ok"],
                            result=env.get("result"), attempts=env["attempts"],
                            latency_ms=env["latency_ms"])
                self.step = FlowStep.ENDED
                async for e in self._say("No problem — I can't proceed with a recorded intake, "
                                         "so I'm transferring you to a specialist. Stay on the line."):
                    yield e
                return
            self.apply_fnol_update({"consent_to_record": True})
            yield event(ET.FNOL_UPDATE, fnol=self.fnol.model_dump(), changed=["consent_to_record"])
            self.step = FlowStep.SAFETY
            async for e in self._say("Thank you. First and most important — is anyone injured, "
                                     "or is this an emergency right now? You can answer in Yes or No"):
                yield e
            return

        if step == FlowStep.SAFETY:
            if _is_yes(text):
                self.apply_fnol_update({"injuries_reported": True})
                yield event(ET.FNOL_UPDATE, fnol=self.fnol.model_dump(), changed=["injuries_reported"])
                yield event(ET.TOOL_CALL, id="t2", name="transfer_to_human",
                            arguments={"reason": "possible injury / emergency"})
                env = await self._tool("transfer_to_human", {"reason": "injury/emergency"})
                yield event(ET.TOOL_RESULT, id="t2", name="transfer_to_human", ok=env["ok"],
                            result=env.get("result"), attempts=env["attempts"],
                            latency_ms=env["latency_ms"])
                async for e in self._say("Your safety comes first. If anyone is hurt or in danger, "
                                         "please hang up and call emergency services (911) now. "
                                         "I'm also connecting you to a specialist. When you're safe, "
                                         "we can continue. Can you tell me your name and policy number?"):
                    yield e
                self.step = FlowStep.IDENTITY
                return
            self.apply_fnol_update({"injuries_reported": False})
            yield event(ET.FNOL_UPDATE, fnol=self.fnol.model_dump(), changed=["injuries_reported"])
            self.step = FlowStep.IDENTITY
            async for e in self._say("Glad everyone's safe. To pull up your policy, may I have your "
                                     "full name and your policy number (format MAI-XXXXXX)?"):
                yield e
            return

        if step == FlowStep.IDENTITY:
            import re
            pol = re.search(r"MAI[-\s]?\d{4,8}", text, re.I)
            policy = pol.group(0).upper().replace(" ", "-") if pol else None
            # crude name guess: words before the policy / capitalised tokens
            name = None
            cleaned = re.sub(r"MAI[-\s]?\d{4,8}", "", text, flags=re.I)
            caps = [w.strip(",.") for w in cleaned.split()
                    if w[:1].isupper() and w.strip(",.").isalpha()
                    and w.strip(",.") not in _NAME_STOPWORDS]
            if caps:
                name = " ".join(caps[:3])
            if not policy:
                async for e in self._say("I didn't catch a policy number. It Should looks like "
                                         "MAI-100200 — could you say it again with your name?"):
                    yield e
                return
            self.apply_fnol_update({"policy_number": policy, "caller_name": name})
            yield event(ET.FNOL_UPDATE, fnol=self.fnol.model_dump(), changed=["policy_number", "caller_name"])
            yield event(ET.TOOL_CALL, id="t3", name="verify_caller_identity",
                        arguments={"caller_name": name, "policy_number": policy})
            env = await self._tool("verify_caller_identity",
                                   {"caller_name": name or "caller", "policy_number": policy})
            yield event(ET.TOOL_RESULT, id="t3", name="verify_caller_identity", ok=env["ok"],
                        result=env.get("result"), attempts=env["attempts"], latency_ms=env["latency_ms"])
            self.step = FlowStep.INTAKE
            self._intake_idx = 0
            async for e in self._say("Thanks, you're verified. Now, in your own words — what "
                                     "happened? Please describe the accident."):
                yield e
            return

        if step == FlowStep.INTAKE:
            async for e in self._intake(text):
                yield e
            return

        if step == FlowStep.CONFIRM:
            if _is_yes(text):
                yield event(ET.TOOL_CALL, id="tc", name="create_claim",
                            arguments={"fnol_payload": self.fnol.model_dump()})
                env = await self._tool("create_claim", {"fnol_payload": self.fnol.model_dump()})
                yield event(ET.TOOL_RESULT, id="tc", name="create_claim", ok=env["ok"],
                            result=env.get("result"), error=env.get("error"),
                            attempts=env["attempts"], latency_ms=env["latency_ms"])
                yield event(ET.FNOL_UPDATE, fnol=self.fnol.model_dump(), changed=["claim_id"])
                cid = self.fnol.claim_id or "(pending)"
                async for e in self._say(f"All done. Your claim has been filed — your claim ID is "
                                         f"{cid}. An adjuster will reach out within one business day. "
                                         f"Is there anything else I can help with?"):
                    yield e
                return
            self.step = FlowStep.INTAKE
            async for e in self._say("No problem — what would you like to correct?"):
                yield e
            return

        # ENDED / SUBMITTED / fallthrough
        async for e in self._say("Thanks for calling Meridian Auto Insurance. Take care."):
            yield e

    async def _intake(self, text: str) -> AsyncIterator[dict[str, Any]]:
        idx = self._intake_idx
        if idx == 0:
            self.apply_fnol_update({"incident_summary": text})
            yield event(ET.FNOL_UPDATE, fnol=self.fnol.model_dump(), changed=["incident_summary"])
            self._intake_idx = 1
            async for e in self._say("Got it. When did this happen — date and rough time?"):
                yield e
        elif idx == 1:
            self.apply_fnol_update({"incident_time": text})
            yield event(ET.FNOL_UPDATE, fnol=self.fnol.model_dump(), changed=["incident_time"])
            self._intake_idx = 2
            async for e in self._say("Where did it happen? Street, city, or an intersection is fine."):
                yield e
        elif idx == 2:
            yield event(ET.TOOL_CALL, id="tg", name="geocode_location",
                        arguments={"raw_location": text})
            env = await self._tool("geocode_location", {"raw_location": text})
            yield event(ET.TOOL_RESULT, id="tg", name="geocode_location", ok=env["ok"],
                        result=env.get("result"), error=env.get("error"),
                        attempts=env["attempts"], latency_ms=env["latency_ms"])
            yield event(ET.FNOL_UPDATE, fnol=self.fnol.model_dump(), changed=["location"])
            self._intake_idx = 3
            async for e in self._say("Which vehicles were involved? Tell me yours, and any others "
                                     "(year, make, model)."):
                yield e
        elif idx == 3:
            self.apply_fnol_update({"vehicles": [{"role": "insured", "notes": text}]})
            yield event(ET.FNOL_UPDATE, fnol=self.fnol.model_dump(), changed=["vehicles"])
            self._intake_idx = 4
            async for e in self._say("Were the police involved? If so, do you have a report number? "
                                     "You can answer in Yes or No"):
                yield e
        elif idx == 4:
            self.apply_fnol_update({"police_involved": _is_yes(text), "notes": text})
            yield event(ET.FNOL_UPDATE, fnol=self.fnol.model_dump(),
                        changed=["police_involved", "notes"])
            self.step = FlowStep.CONFIRM
            f = self.fnol
            summary = (f"Here's what I have: incident — {f.incident_summary}; "
                       f"time — {f.incident_time}; location — "
                       f"{f.location.normalized or f.location.raw}; "
                       f"police involved — {'yes' if f.police_involved else 'no'}; "
                       f"injuries — {'yes' if f.injuries_reported else 'no'}. "
                       f"Shall I file the claim? You can answer in Yes or No")
            async for e in self._say(summary):
                yield e


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #
def use_mock_llm() -> bool:
    if os.getenv("USE_MOCK_LLM", "").lower() in ("1", "true", "yes"):
        return True
    return not os.getenv("OPENAI_API_KEY")


def make_agent(session_id: str) -> BaseAgent:
    if use_mock_llm():
        log.info("session %s -> ScriptedAgent (no OPENAI_API_KEY / mock mode)", session_id)
        return ScriptedAgent(session_id)
    log.info("session %s -> LLMAgent (%s)", session_id, OPENAI_MODEL)
    return LLMAgent(session_id)
