"""
CHANAKYA Tool Router

Turns a natural-language analyst request into executed tool calls.

The existing orchestrator routes by regex: a message matching "what if" takes one
fixed branch. That is predictable but it cannot compose. "Isolate the host and
show me the next three steps" needs two tools and an argument extracted from
mid-sentence, which a pattern list cannot express without growing unbounded.

This router takes the opposite approach and lets the LLM choose, then executes
what it chose:

    select  ->  execute  ->  observe  ->  (re-select or answer)

Tool selection is the only thing delegated. Arguments are validated and every
result is real model output, so the LLM cannot invent a number; it can only fail
to ask the question.

Two fallbacks keep the system usable when no LLM is configured. A heuristic
router handles the common intents, and a registry check rejects unknown or
malformed calls rather than guessing. In every mode the LLM is confined to
choosing among registered tools.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

__all__ = ["ToolCall", "RoutingPlan", "ToolRouter", "HeuristicToolRouter"]

MAX_TOOL_ITERATIONS = 4


@dataclass
class ToolCall:
    """One selected-and-executed tool invocation."""

    name: str
    arguments: Dict[str, Any] = field(default_factory=dict)
    status: str = "pending"
    result: Any = None
    error: Optional[str] = None
    selected_by: str = "llm"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tool": self.name,
            "arguments": self.arguments,
            "status": self.status,
            "selected_by": self.selected_by,
            "error": self.error,
        }


@dataclass
class RoutingPlan:
    """Everything the router did for one request."""

    calls: List[ToolCall] = field(default_factory=list)
    mode: str = "heuristic"
    iterations: int = 0
    reply: str = ""
    unavailable_reason: Optional[str] = None

    @property
    def ok(self) -> bool:
        return bool(self.calls) and all(c.status == "success" for c in self.calls)

    @property
    def observations(self) -> List[Dict[str, Any]]:
        return [
            {"tool": c.name, "status": c.status, "result": c.result}
            for c in self.calls
        ]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "iterations": self.iterations,
            "all_succeeded": self.ok,
            "calls": [c.to_dict() for c in self.calls],
        }


# ----------------------------------------------------------------------
# Argument validation and coercion
# ----------------------------------------------------------------------

_COERCERS: Dict[str, Tuple[Tuple[type, ...], Callable[[Any], Any]]] = {
    "integer": ((int,), int),
    "number": ((int, float), float),
    "boolean": ((bool,), bool),
    "string": ((str,), str),
}


def _coerce(value: Any, schema: Dict[str, Any]) -> Any:
    """Coerce a single argument to its declared JSON-schema type."""
    kind = schema.get("type")
    if value is None or kind is None:
        return value

    if kind == "array":
        if isinstance(value, str):
            value = [v.strip() for v in value.split(",") if v.strip()]
        if not isinstance(value, list):
            return value
        item_schema = schema.get("items", {"type": "string"})
        return [_coerce(v, item_schema) for v in value]

    if kind == "object":
        return value if isinstance(value, dict) else value

    types, caster = _COERCERS.get(kind, ((), str))
    if isinstance(value, types) and not (kind in ("integer", "number") and isinstance(value, bool)):
        return value
    try:
        return caster(value)
    except (TypeError, ValueError):
        return value


def validate_arguments(
    name: str, arguments: Dict[str, Any], tool_schema: Dict[str, Any]
) -> Tuple[Dict[str, Any], List[str]]:
    """
    Drop unknown keys, coerce declared types, fill declared defaults,
    and enforce declared min/max constraints.
    """
    params = (tool_schema or {}).get("parameters", {}) or {}
    properties = params.get("properties", {}) or {}
    required = set(params.get("required", []) or [])

    clean: Dict[str, Any] = {}
    problems: List[str] = []

    for key, schema in properties.items():
        if key in arguments and arguments[key] is not None:
            clean[key] = _coerce(arguments[key], schema)
        elif "default" in schema:
            clean[key] = schema["default"]

        # Enforce min/max constraints for numeric types
        if key in clean and clean[key] is not None:
            val = clean[key]
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                if "minimum" in schema and val < schema["minimum"]:
                    problems.append(
                        f"argument '{key}' for tool '{name}' must be >= {schema['minimum']} (got {val})"
                    )
                if "maximum" in schema and val > schema["maximum"]:
                    problems.append(
                        f"argument '{key}' for tool '{name}' must be <= {schema['maximum']} (got {val})"
                    )
                # Also check exclusiveMinimum/exclusiveMaximum if present
                if "exclusiveMinimum" in schema and val <= schema["exclusiveMinimum"]:
                    problems.append(
                        f"argument '{key}' for tool '{name}' must be > {schema['exclusiveMinimum']} (got {val})"
                    )
                if "exclusiveMaximum" in schema and val >= schema["exclusiveMaximum"]:
                    problems.append(
                        f"argument '{key}' for tool '{name}' must be < {schema['exclusiveMaximum']} (got {val})"
                    )

    for key in arguments:
        if key not in properties:
            problems.append(f"unknown argument '{key}' for tool '{name}'")

    missing = sorted(required - set(clean))
    for key in missing:
        problems.append(f"missing required argument '{key}' for tool '{name}'")

    return clean, problems


# ----------------------------------------------------------------------
# Heuristic fallback router
# ----------------------------------------------------------------------

_INTENT_RULES: List[Tuple[str, str]] = [
    (r"\bpath|multi[- ]?step|branch|sequence of|next\s+\w+\s+steps?|steps?\s+ahead|further along", "forecast_paths"),
    (r"\bfaithful|justify|why does|explain why|evidence for|attribute|cited factor", "audit_explanation"),
    (r"\bconfiden|uncertain|calibrat|conformal|how sure|reliable|probability set", "quantify_uncertainty"),
    (r"\blookup_actor|\bwho is\b|\bthreat actor\b|\bapt\d|\babout (?:the )?(?:group|campaign)\b", "lookup_actor"),
    (r"\bstability|perturb|stable|drift\b", "check_stability"),
    (r"\bmitigat|isolate|revoke|segment|contain|what if|defend|deploy|block", "simulate_defense"),
    (r"\bwhat.{0,15}next|happen.{0,10}next|next (?:step|stage|move|technique)|about t\d|tactic|forecast|predict|likel|next\b", "run_forecast"),
    (r"\bdefen[sc]e catalog|list defens|available mitigat", "list_defenses"),
    (r"\bstatus|incident state|current|so far\b", "get_incident_status"),
    (r"\bbrief|incident brief|executive summary|generate report|give me.*brief|show.*brief", "generate_brief"),
    (r"\bexplain forecast|why (?:is|was|did|model|forecast|predict|rank)|explain (?:the )?(?:forecast|prediction|ranking)", "explain_forecast"),
    (r"\b(?:explain|describe|what is|what are|tell me about|look up)\b[^.?]{0,40}\b"
     r"(?:t\d{4}(?:\.\d{3})?|about\b)", "lookup_technique"),
    (r"\bhow (?:does|do) [^.?]{0,40}\bdefen[sc]e\b|\bwhat (?:does|do) [^.?]{0,40}\b"
     r"defen[sc]e\b|\bdefen[sc]e (?:is|are)\b", "lookup_defense"),
]

# ATT&CK IDs appear as T#### in analyst text; matching must ignore case.
_TECHNIQUE_RE = re.compile(r"\bt\d{4}(?:\.\d{3})?\b", re.IGNORECASE)

# Words that follow an actor mention but are not part of its name.
_ACTOR_STOPWORDS = {
    "do", "does", "did", "use", "uses", "used", "typically", "usually", "often",
    "attack", "attacks", "the", "and", "or", "in", "of", "is", "are", "what",
    "who", "how", "why", "show", "tell", "list", "know", "look", "check",
}


def _trim_actor(text: str) -> str:
    """Drop trailing function words that were captured with the actor name."""
    words = [w for w in re.split(r"\s+", (text or "").strip()) if w]
    while words and words[-1] in _ACTOR_STOPWORDS:
        words.pop()
    return " ".join(words)


class HeuristicToolRouter:
    """
    Deterministic intent -> tool mapping used when the LLM is unavailable.

    This is a fallback, not the product. It exists so the system degrades to
    predictable behaviour instead of to no behaviour.
    """

    def __init__(self, defense_resolver: Optional[Callable[[str], Optional[str]]] = None):
        self._defense_resolver = defense_resolver

    def plan(self, user_input: str, tool_names: Sequence[str]) -> List[ToolCall]:
        text = (user_input or "").lower()
        available = set(tool_names)
        calls: List[ToolCall] = []

        for pattern, tool in _INTENT_RULES:
            if tool in available and re.search(pattern, text):
                args: Dict[str, Any] = {}
                if tool == "simulate_defense":
                    resolved = self._resolve_defense(user_input)
                    if not resolved:
                        continue
                    args["defense_identifier"] = resolved
                if tool == "forecast_paths":
                    args["horizon"] = self._extract_horizon(text)
                if tool == "quantify_uncertainty":
                    m = re.search(r"(\d{2})\s*%\s*(?:coverage|confiden|sure)", text)
                    if m:
                        args["target_coverage"] = int(m.group(1)) / 100.0
                if tool == "audit_explanation":
                    factors = _TECHNIQUE_RE.findall(user_input or "")
                    args["claimed_factors"] = sorted({f.upper() for f in factors})
                    if not args["claimed_factors"]:
                        continue
                if tool == "lookup_actor":
                    m = re.search(r"\b(apt\d+|group|campaign)\b[\s:]*([a-z0-9\- ]{2,30})", text)
                    if not m:
                        m = re.search(r"\b([a-z][a-z0-9\-]{2,25})\b\s+(?:actor|group)", text)
                    if m:
                        args["actor"] = _trim_actor(m.group(0))
                    else:
                        continue
                if tool == "lookup_technique":
                    found = _TECHNIQUE_RE.findall(user_input or "")
                    if not found:
                        continue
                    args["technique_id"] = found[0].upper()
                if tool == "lookup_defense":
                    resolved = self._resolve_defense(user_input)
                    if not resolved:
                        continue
                    args["defense_id"] = resolved
                calls.append(ToolCall(name=tool, arguments=args, selected_by="heuristic"))

        # Cap so one verbose sentence cannot fan out into the whole registry.
        return calls[:MAX_TOOL_ITERATIONS]

    def _resolve_defense(self, user_input: str) -> Optional[str]:
        if self._defense_resolver is None:
            return None
        words = re.findall(r"[a-z0-9\-]+", (user_input or "").lower())
        return self._defense_resolver(" ".join(words))

    @staticmethod
    def _extract_horizon(text: str) -> int:
        m = re.search(r"(?:next|following|coming|over the next)\s+(\w+)", text)
        if m:
            word = m.group(1)
            table = {"two": 2, "three": 3, "four": 4, "five": 5, "2": 2, "3": 3, "4": 4, "5": 5}
            if word in table:
                return table[word]
        # "4 paths ahead", "3 steps", "next 5 techniques"
        m = re.search(r"\b(\d)\s*(?:paths?|steps?|turns?|moves?|stages?|techniques?)\b", text)
        if m:
            return int(m.group(1))
        return 3


# ----------------------------------------------------------------------
# LLM router
# ----------------------------------------------------------------------

ROUTER_SYSTEM_PROMPT = """You are the tool-selection layer of CHANAKYA, a cyber-threat forecasting system.

You do NOT answer questions. You choose which tools to run so a separate
explanation layer can answer with real model output.

Rules:
- Call a tool only when its result is needed for the request. Do not call every tool.
- Compose multiple calls when the request needs multiple capabilities.
- Use only the tools listed and only the parameters they declare.
- If the request needs no tools, reply with the single word NONE.
- Never state a number, probability or technique as a finding. Only request them.

Examples:
"what happens next" -> run_forecast
"isolate the host and show the next three steps" -> simulate_defense + forecast_paths
"is this forecast reliable" -> quantify_uncertainty
"what does APT28 do" -> lookup_actor"""


def build_defense_resolver(defense_knowledge) -> Callable[[str], Optional[str]]:
    """
    Map free text to a catalog defense ID or name.

    Analyst phrasing ("isolate the host") rarely matches a catalog string
    ("Isolate Affected Host"), so candidates are scored by token overlap rather
    than substring equality.
    """
    if defense_knowledge is None:
        return lambda _text: None

    def resolve(text: str) -> Optional[str]:
        if not text:
            return None
        try:
            exact = defense_knowledge.search_defenses(text)
        except Exception:  # noqa: BLE001 - resolution must never break routing
            exact = []
        if exact:
            return exact[0].defense_id

        tokens = {t for t in re.split(r"[^a-z0-9]+", text.lower()) if len(t) > 2}
        if not tokens:
            return None

        best, best_score = None, 0
        for d in defense_knowledge.get_all_defenses():
            haystack = f"{d.name} {getattr(d, 'd3fend_name', '') or ''}".lower()
            d_tokens = {t for t in re.split(r"[^a-z0-9]+", haystack) if len(t) > 2}
            score = len(tokens & d_tokens)
            if score > best_score:
                best, best_score = d.defense_id, score
        return best if best_score >= 2 else None

    return resolve


class ToolRouter:
    """LLM tool-selection loop with a deterministic fallback."""

    def __init__(
        self,
        tool_registry,
        llm_client=None,
        system_prompt: str = ROUTER_SYSTEM_PROMPT,
        max_iterations: int = MAX_TOOL_ITERATIONS,
        allow_heuristic_fallback: bool = True,
        defense_knowledge=None,
    ):
        self.tools = tool_registry
        self.llm_client = llm_client
        self.system_prompt = system_prompt
        self.max_iterations = max_iterations
        self.allow_heuristic_fallback = allow_heuristic_fallback
        self.heuristic = HeuristicToolRouter(
            defense_resolver=build_defense_resolver(defense_knowledge)
            if defense_knowledge is not None
            else None
        )

        self._schema_cache: Optional[List[Dict[str, Any]]] = None
        self._call_index: Dict[str, Dict[str, Any]] = {}

    # ------------------------------------------------------------------
    def _schemas(self) -> List[Dict[str, Any]]:
        if self._schema_cache is None:
            self._schema_cache = self.tools.list_tools()
            self._call_index = {
                s["function"]["name"]: s["function"] for s in self._schema_cache
            }
        return self._schema_cache

    def _execute(self, raw_name: str, raw_args: Dict[str, Any], selected_by: str) -> ToolCall:
        name = str(raw_name or "").strip()
        if name not in self._call_index:
            return ToolCall(
                name=name or "(empty)", arguments={}, status="error",
                error=f"Tool '{name}' is not registered.",
                selected_by=selected_by,
            )

        schema = self._call_index[name]
        args, problems = validate_arguments(name, dict(raw_args or {}), schema)

        fatal = [p for p in problems if p.startswith("missing required")]
        if fatal:
            return ToolCall(
                name=name, arguments=args, status="error", error="; ".join(fatal),
                selected_by=selected_by,
            )

        result = self.tools.execute(name, **args)
        status = result.get("status", "error") if isinstance(result, dict) else "success"
        payload = result.get("data") if isinstance(result, dict) and status == "success" else result

        return ToolCall(
            name=name,
            arguments=args,
            status=status,
            result=payload,
            error=result.get("message") if isinstance(result, dict) and status != "success" else None,
            selected_by=selected_by,
        )

    # ------------------------------------------------------------------
    def route(self, user_input: str, context: Optional[Dict[str, Any]] = None) -> RoutingPlan:
        """
        Select and execute tools for `user_input`.

        Prefers LLM selection. Falls back to the heuristic router when no LLM is
        configured or the LLM path fails, and says which mode was used so the
        caller never has to guess.
        """
        schemas = self._schemas()
        if not schemas:
            return RoutingPlan(mode="none", unavailable_reason="No tools registered.")

        if self.llm_client is not None:
            try:
                return self._route_llm(user_input, schemas, context)
            except Exception as exc:  # noqa: BLE001 - fallback is the point
                logger.warning("LLM tool routing failed (%s); using heuristic fallback", exc)
                reason = f"LLM routing unavailable: {exc}"
                if self.allow_heuristic_fallback:
                    plan = RoutingPlan(mode="heuristic", unavailable_reason=reason)
                    plan.calls = [self._execute(c.name, c.arguments, "heuristic")
                                  for c in self.heuristic.plan(user_input, list(self._call_index))]
                    return plan
                return RoutingPlan(mode="unavailable", unavailable_reason=reason)

        if not self.allow_heuristic_fallback:
            return RoutingPlan(mode="unavailable", unavailable_reason="No LLM configured.")

        plan = RoutingPlan(
            mode="heuristic",
            unavailable_reason="No LLM configured; used deterministic intent matching.",
        )
        plan.calls = [
            self._execute(c.name, c.arguments, "heuristic")
            for c in self.heuristic.plan(user_input, list(self._call_index))
        ]
        return plan

    # ------------------------------------------------------------------
    def _route_llm(
        self, user_input: str, schemas: List[Dict[str, Any]], context: Optional[Dict[str, Any]]
    ) -> RoutingPlan:
        tools = [s["function"] for s in schemas]
        messages: List[Dict[str, Any]] = [{"role": "system", "content": self.system_prompt}]

        status = self.tools.execute("get_incident_status")
        context_block = json.dumps(status.get("data", {}), default=str)[:1500]
        messages.append({
            "role": "system",
            "content": f"Current incident state:\n{context_block}",
        })
        messages.append({"role": "user", "content": user_input})

        plan = RoutingPlan(mode="llm")

        for iteration in range(1, self.max_iterations + 1):
            plan.iterations = iteration
            message = self.llm_client.chat_with_tools(messages=messages, tools=tools)
            raw_calls = message.get("tool_calls") or []

            if not raw_calls:
                text = (message.get("content") or "").strip()
                plan.reply = "" if text.upper().startswith("NONE") else text
                break

            messages.append({
                "role": "assistant",
                "content": message.get("content") or "",
                "tool_calls": raw_calls,
            })

            for raw in raw_calls:
                fn = raw.get("function", {}) or {}
                call = self._execute(fn.get("name", ""), fn.get("arguments", {}) or {}, "llm")
                plan.calls.append(call)
                messages.append({
                    "role": "tool",
                    "content": json.dumps(
                        {"tool": call.name, "status": call.status,
                         "result": call.result if call.status == "success" else call.error},
                        default=str,
                    )[:3000],
                })

            if all(c.status == "success" for c in plan.calls):
                # Results are sufficient; the explanation layer will narrate them.
                plan.reply = plan.reply or ""
                break

        if not plan.calls and not plan.reply:
            plan.reply = (
                "No tool was selected for that request. The available tools are: "
                + ", ".join(self._call_index)
            )
        return plan