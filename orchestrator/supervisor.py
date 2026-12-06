"""Optional agentic layer (Phase 8): a supervisor that *reads* the pipeline results.

What it does (all optional, the pipeline works without it):

1. **Cloudy-image decisions** — after new images are collected, decide whether to run detection
   now (``use``) or wait for a clearer image (``wait``). Rules decide clear cases; the LLM is asked
   only for borderline ones (``supervisor.ask_llm_between``). Every decision is appended to
   ``data/logs/decisions.jsonl`` with who took it (rules / llm) and why.
2. **French summaries** of high-priority alerts, written **only from database fields**: the LLM
   gets them through a ``get_alert`` tool; any number in its text that is not in those fields
   makes the summary rejected and replaced by a fixed template.
3. **Run report** (``data/logs/run_report_<stamp>.md``): the step table, decisions and alert counts,
   plus (with the LLM) a short French paragraph.

It never changes detections, causes, confidences or priorities: the only field it writes is
``summary_fr``.

LLM provider: Groq, OpenAI-compatible chat completions (https://console.groq.com/docs/openai),
key ``GROQ_API_KEY`` in ``.env``, model in ``config.yaml`` (``llm.model``). No key -> rules and
templates only.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
from pathlib import Path
from typing import Any

from agents.common import get_logger, load_env, project_path

log = get_logger("supervisor")

CAUSE_FR = {"plantation_harvest": "coupe de plantation", "fire": "incendie",
            "agriculture": "conversion agricole", "urban_infrastructure": "urbanisation / infrastructure",
            "degradation_other": "dégradation / autre perte", "unknown": "inconnue"}
PRIORITY_FR = {"high": "haute", "medium": "moyenne", "low": "basse"}
SUMMARY_FIELDS = ("alert_id", "area_ha", "first_detected_date", "confirmed_date", "event_start", "lat", "lon",
                  "province", "region", "cause", "cause_confidence", "cause_reason", "detection_confidence",
                  "priority", "priority_reason")


# --------------------------------------------------------------------------
# Groq client (plain requests, OpenAI-compatible API)
# --------------------------------------------------------------------------
class LLMUnavailable(RuntimeError):
    pass


class GroqClient:
    """Minimal chat-completions client with tool calling."""

    def __init__(self, cfg: dict):
        load_env()
        lc = cfg.get("llm", {})
        self.key = os.environ.get(lc.get("api_key_env", "GROQ_API_KEY"), "").strip()
        if not self.key or self.key.startswith("your-"):
            raise LLMUnavailable("no GROQ_API_KEY in .env")
        self.url = lc.get("base_url", "https://api.groq.com/openai/v1").rstrip("/") + "/chat/completions"
        self.model = lc.get("model", "openai/gpt-oss-120b")
        self.timeout = lc.get("timeout_s", 60)
        self.temperature = lc.get("temperature", 0.2)

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        import requests

        body: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": self.temperature}
        if tools:
            body["tools"] = tools
        r = requests.post(self.url, json=body, timeout=self.timeout,
                          headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"})
        if r.status_code != 200:
            raise LLMUnavailable(f"Groq HTTP {r.status_code}: {r.text[:200]}")
        return r.json()["choices"][0]["message"]


def get_client(cfg: dict, use_llm: bool) -> GroqClient | None:
    if not use_llm:
        return None
    try:
        return GroqClient(cfg)
    except LLMUnavailable as e:
        log.info("LLM off (%s): rules and templates only", e)
        return None


def run_tools(client, messages: list[dict], tools: list[dict], impl: dict, max_turns: int = 4) -> str:
    """Tool-calling loop: call the tools the model asks for until it answers with text."""
    for _ in range(max_turns):
        msg = client.chat(messages, tools)
        calls = msg.get("tool_calls") or []
        if not calls:
            return (msg.get("content") or "").strip()
        messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls})
        for c in calls:
            fn = c["function"]["name"]
            try:
                args = json.loads(c["function"].get("arguments") or "{}")
                out = impl[fn](**args) if fn in impl else {"error": f"unknown tool {fn}"}
            except Exception as e:  # noqa: BLE001 - report the error to the model
                out = {"error": str(e)}
            messages.append({"role": "tool", "tool_call_id": c["id"], "name": fn,
                             "content": json.dumps(out, ensure_ascii=False, default=str)})
    raise LLMUnavailable("no final answer after the tool calls")


# --------------------------------------------------------------------------
# 1. Cloudy-image decisions
# --------------------------------------------------------------------------
def rule_decision(valid_pct: float, sc: dict) -> tuple[str, str]:
    """('use' | 'wait' | 'ask', reason) from the share of clear pixels over the AOI."""
    if valid_pct >= sc["use_min_valid"]:
        return "use", f"{valid_pct:.0f}% clear pixels (>= {sc['use_min_valid']}%)"
    if valid_pct < sc["wait_below_valid"]:
        return "wait", f"only {valid_pct:.0f}% clear pixels (< {sc['wait_below_valid']}%)"
    return "ask", f"{valid_pct:.0f}% clear pixels: borderline"


def decide_images(cfg: dict, new_dates: list[str], use_llm: bool = False) -> list[dict]:
    """One decision per new image date (rules first, the LLM only for borderline images)."""
    from agents.collector import load_index

    sc = cfg["supervisor"]
    if not new_dates:
        return []
    idx = load_index(project_path(cfg["storage"]["index"])).set_index("date")
    client = get_client(cfg, use_llm)
    out = []
    for d in new_dates:
        valid = float(idx.loc[d, "valid_pct"]) if d in idx.index else 0.0
        decision, reason = rule_decision(valid, sc)
        by = "rules"
        if decision == "ask":
            if client is not None:
                try:
                    decision, reason = llm_image_decision(client, d, valid, idx, cfg)
                    by = "llm"
                except (LLMUnavailable, ValueError, KeyError) as e:
                    log.warning("LLM decision failed (%s): rules", e)
            if by == "rules":
                decision = "use" if valid >= sc["borderline_use_valid"] else "wait"
                reason += f" -> {decision} (rule: >= {sc['borderline_use_valid']}% is used)"
        out.append({"date": d, "valid_pct": round(valid, 1), "decision": decision, "by": by, "reason": reason,
                    "at": dt.datetime.now().isoformat(timespec="seconds")})
    return out


def llm_image_decision(client, date: str, valid: float, idx, cfg: dict) -> tuple[str, str]:
    year = date[:4]
    same = [str(i) for i in idx.index if str(i).startswith(year)]
    facts = {"date": date, "clear_pixels_pct": round(valid, 1), "other_images_same_year": len(same) - 1,
             "season_windows": cfg["composites"]["windows"],
             "note": "composites are per-pixel medians with clouds masked; detection compares the same season "
                     "of consecutive years"}
    msg = client.chat([
        {"role": "system", "content": "You supervise a forest-loss monitoring pipeline. Decide if detection should "
                                      "run now with this new Sentinel-2 image ('use') or wait for a clearer image "
                                      "('wait'). Answer only JSON: {\"decision\": \"use\"|\"wait\", \"reason\": "
                                      "\"one sentence\"}."},
        {"role": "user", "content": json.dumps(facts)}])
    m = re.search(r"\{.*\}", msg.get("content") or "", re.S)
    ans = json.loads(m.group(0)) if m else {}
    if ans.get("decision") not in ("use", "wait"):
        raise ValueError("bad LLM decision")
    return ans["decision"], str(ans.get("reason", ""))[:300]


def log_decisions(cfg: dict, decisions: list[dict]) -> Path | None:
    if not decisions:
        return None
    p = project_path(cfg.get("orchestrator", {}).get("logs_dir", "data/logs")) / "decisions.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        for d in decisions:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    for d in decisions:
        log.info("image %s: %s (%s, %s)", d["date"], d["decision"], d["by"], d["reason"])
    return p


# --------------------------------------------------------------------------
# 2. French summaries of high-priority alerts
# --------------------------------------------------------------------------
def alert_facts(a: dict) -> dict:
    """The only information the summary may use."""
    f = {k: a.get(k) for k in SUMMARY_FIELDS}
    for k in ("area_ha", "cause_confidence", "detection_confidence"):
        if f[k] is not None:
            f[k] = round(float(f[k]), 2)
    for k in ("lat", "lon"):
        if f[k] is not None:
            f[k] = round(float(f[k]), 4)
    f["cause_fr"] = CAUSE_FR.get(a.get("cause") or "unknown", a.get("cause"))
    f["priority_fr"] = PRIORITY_FR.get(a.get("priority"), a.get("priority"))
    return f


def template_summary(f: dict) -> str:
    """Deterministic French summary (used without LLM or when the LLM text is rejected)."""
    where = f"{f['lat']:.4f} N, {abs(f['lon']):.4f} O"
    if f.get("province"):
        where += f" (province de {f['province']})"
    s = (f"Alerte de priorité {f['priority_fr']} : perte de couvert forestier d'environ {f['area_ha']:.1f} ha "
         f"détectée le {f['first_detected_date']} près de {where}. "
         f"Cause probable : {f['cause_fr']} (confiance {f['cause_confidence']:.2f}).")
    if f.get("event_start"):
        s += f" Le changement a eu lieu entre le {f['event_start']} et le {f['first_detected_date']}."
    return s


NUM = re.compile(r"\d+(?:[.,]\d+)?")


def numbers_ok(text: str, facts: dict) -> bool:
    """True if every number of ``text`` appears in the facts (dates, areas, coordinates, ...)."""
    allowed = set()
    for v in facts.values():
        for n in NUM.findall(str(v)):
            n = n.replace(",", ".")
            allowed.add(n)
            try:
                x = float(n)
                allowed |= {f"{x:.0f}", f"{x:.1f}", f"{x:.2f}", f"{x:.4f}", f"{abs(x):.4f}", str(int(x))}
                allowed |= {f"{100 * x:.0f}"} if x <= 1 else set()       # 0.85 -> "85 %"
            except ValueError:
                pass
    allowed |= {str(i) for i in range(0, 11)}                           # small counting words
    for n in NUM.findall(text):
        n = n.replace(",", ".")
        if n not in allowed and n.lstrip("0") not in allowed:
            return False
    return True


def llm_summary(client, store, alert_id: str) -> str:
    facts_of = lambda alert_id: alert_facts(store.get(alert_id))  # noqa: E731
    tools = [{"type": "function", "function": {
        "name": "get_alert", "description": "Fields of one forest-loss alert from the alert database.",
        "parameters": {"type": "object", "properties": {"alert_id": {"type": "string"}}, "required": ["alert_id"]}}}]
    messages = [
        {"role": "system", "content": "Tu rédiges des résumés d'alertes de déforestation pour des agents forestiers. "
                                      "Appelle d'abord l'outil get_alert. Écris ensuite 2 à 3 phrases en français, "
                                      "uniquement avec les champs reçus : quoi, où, quand, cause probable et sa "
                                      "confiance, pourquoi la priorité. N'invente aucun chiffre ni lieu."},
        {"role": "user", "content": f"Résume l'alerte {alert_id}."}]
    return run_tools(client, messages, tools, {"get_alert": facts_of})


def summarise_alerts(cfg: dict, store=None, use_llm: bool = True, redo: bool = False) -> dict:
    """Write ``summary_fr`` for the high-priority alerts that have none (LLM if available)."""
    from agents.db import open_store

    store = store or open_store(cfg)
    client = get_client(cfg, use_llm)
    n = {"llm": 0, "template": 0, "rejected": 0}
    for a in store.query(priorities=["high"], levels=["alert"]):
        if a.get("summary_fr") and not redo:
            continue
        facts = alert_facts(a)
        text = ""
        if client is not None:
            try:
                text = llm_summary(client, store, a["alert_id"])
                if not text or not numbers_ok(text, facts):
                    log.warning("%s: LLM summary rejected (number not in the alert fields)", a["alert_id"])
                    n["rejected"] += 1
                    text = ""
            except LLMUnavailable as e:
                log.warning("LLM summary failed (%s): template", e)
        if text:
            n["llm"] += 1
        else:
            text = template_summary(facts)
            n["template"] += 1
        store.set_field(a["alert_id"], summary_fr=text)
    return n


# --------------------------------------------------------------------------
# 3. Run report
# --------------------------------------------------------------------------
def run_report(cfg: dict, run: dict, use_llm: bool = True, store=None) -> Path:
    """Markdown report of one pipeline run (steps, decisions, alerts)."""
    from agents.db import open_store

    store = store or open_store(cfg)
    st = store.stats()
    lines = [f"# Pipeline run — {run['mode']} — {run['started']}", "",
             f"Status: **{run['status']}**", "", "| Step | Status | Time (s) | Attempts | Detail |",
             "|---|---|---|---|---|"]
    for s in run["steps"]:
        detail = s["error"] or ("" if s["detail"] is None else json.dumps(s["detail"], default=str))[:120]
        lines.append(f"| {s['name']} | {s['status']} | {s['seconds']} | {s['attempts']} | {detail} |")
    if run["decisions"]:
        lines += ["", "## Image decisions", "", "| Date | Clear % | Decision | By | Reason |", "|---|---|---|---|---|"]
        lines += [f"| {d['date']} | {d['valid_pct']} | {d['decision']} | {d['by']} | {d['reason']} |"
                  for d in run["decisions"]]
    lines += ["", "## Alerts in the database", "", "| Status | Count |", "|---|---|"]
    lines += [f"| {r['status']} | {r['n']} |" for r in st["by_status"]]
    client = get_client(cfg, use_llm)
    if client is not None:
        facts = {"run": {k: run[k] for k in ("mode", "status")},
                 "steps": [{k: s[k] for k in ("name", "status", "seconds")} for s in run["steps"]],
                 "alerts_by_status": st["by_status"], "decisions": run["decisions"]}
        try:
            text = client.chat([{"role": "system", "content": "Résume ce run de pipeline en 3 phrases en français, "
                                                              "uniquement à partir du JSON fourni."},
                                {"role": "user", "content": json.dumps(facts, default=str)}]).get("content", "")
            if text and numbers_ok(text, {"j": json.dumps(facts, default=str)}):
                lines += ["", "## Résumé (LLM)", "", text.strip()]
        except LLMUnavailable as e:
            log.warning("LLM report failed (%s)", e)
    p = project_path(cfg.get("orchestrator", {}).get("logs_dir", "data/logs")) / \
        f"run_report_{dt.datetime.now():%Y%m%d_%H%M%S}.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p
