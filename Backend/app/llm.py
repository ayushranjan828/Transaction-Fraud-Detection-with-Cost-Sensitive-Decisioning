"""Plain-language explanations from Grok (xAI, OpenAI-compatible chat completions API).

The model's numbers (probability, SHAP contributions, expected costs, dashboard metrics) are computed here;
Grok only turns them into prose for an analyst. It is told to use the figures given and not invent any.
"""
from __future__ import annotations

import json
import logging
import threading
from collections import OrderedDict

import httpx

from . import config

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """Grok is not configured or the call failed; the message is safe to show in the UI."""


NOT_CONFIGURED = ("AI explanations are off: no xAI API key. Set the GROK environment variable (locally in .env; "
                  "on Render under the service's Environment tab) and restart / redeploy the service.")


SYSTEM = """You are a fraud-operations analyst assistant inside a credit-card fraud detection dashboard.
The system: an XGBoost model gives each transaction a fraud probability. A cost-sensitive engine then picks
APPROVE, REVIEW or BLOCK, whichever has the lowest expected cost:
  APPROVE costs p x amount (a missed fraud loses the amount), BLOCK costs (1 - p) x the false-decline cost,
  REVIEW costs a flat analyst fee. The verdict label (GENUINE / SUSPICIOUS / FRAUD) comes from probability bands
  and is separate from the action.
Features: V1-V28 are anonymised PCA components of the original card data. Their real-world meaning is unknown,
so never claim what a V feature "is"; describe it only by how it pushed the risk. Strongly negative V10, V12,
V14 and V17 are typical of fraud in this dataset. Engineered features (rolling amount averages, transaction
velocity, time of day) do have the meanings given.
SHAP contributions are in log-odds: positive raises fraud risk, negative lowers it. SHAP explains what the model
did, not what actually caused a fraud.
Rules: use only the figures in the data provided, quote the important ones, never invent numbers. Write for a
fraud analyst, plainly and briefly. Use short markdown: '### ' headings, '- ' bullets and **bold**; no tables."""

TRANSACTION_PROMPT = """Explain this scored transaction.

### Verdict
One or two sentences: is it genuine, suspicious or fraud, and how confident is the model?
### Why the model thinks so
3-5 bullets on the biggest SHAP drivers, both those raising and those lowering risk, with the behavioural context.
### Why this action
Why {decision} is the cheapest action here, comparing the expected costs. Mention what would change the decision.
### What an analyst should check
2-3 practical next steps.{outcome_line}{defaulted_line}

Data:
{data}"""

PAGE_PROMPTS = {
    "overview": "Summarise this fraud-detection overview: dataset, model quality on the test period, "
                "financial results of the cost-sensitive policy and live API activity.",
    "analytics": "Summarise the transactions scored so far: mix of decisions and verdicts, risk patterns by "
                 "amount and time, the riskiest transactions, and (if labels exist) how well decisions matched "
                 "the true outcomes and what they cost.",
    "performance": "Interpret this model performance on the test period: PR-AUC / ROC-AUC, the confusion matrix "
                   "at the chosen threshold, precision vs recall trade-off and calibration.",
    "costs": "Interpret this cost analysis: which threshold or strategy minimises financial loss under this cost "
             "matrix, how the cost-sensitive policy compares with fixed thresholds and approving everything, and "
             "how sensitive the result is to the cost assumptions.",
    "explainability": "Interpret this global SHAP explainability: which features drive fraud predictions overall "
                      "and in which direction. Remember V features are anonymised.",
    "monitoring": "Interpret this monitoring report: feature and prediction drift per window (PSI or similar), "
                  "performance per window, live drift, and whether anything needs action (retraining, threshold "
                  "change, investigation).",
}
PAGE_FORMAT = """

### Key takeaways
3-5 bullets with the important numbers.
### Watch out for
1-3 bullets on risks, weaknesses or anomalies (say so if there are none).
### Suggested actions
1-3 concrete next steps.

Data:
{data}"""


def compact(obj, max_list: int = 12, digits: int = 4):
    """Shrink dashboard JSON for a prompt: round floats, keep only the ends of long lists."""
    if isinstance(obj, float):
        return round(obj, digits)
    if isinstance(obj, dict):
        return {k: compact(v, max_list, digits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        if len(obj) > max_list:
            half = max_list // 2
            return ([compact(v, max_list, digits) for v in obj[:half]]
                    + [f"... {len(obj) - 2 * half} more ..."]
                    + [compact(v, max_list, digits) for v in obj[-half:]])
        return [compact(v, max_list, digits) for v in obj]
    return obj


def to_prompt_json(obj, limit: int = 14_000) -> str:
    """JSON for the prompt, compacting harder until it fits `limit` characters."""
    for max_list in (12, 6, 3):
        text = json.dumps(compact(obj, max_list), default=str, separators=(",", ":"))
        if len(text) <= limit:
            return text
    return text[:limit] + "...(truncated)"


class GrokClient:
    def __init__(self, api_key: str, model: str, base_url: str, timeout: float):
        self.api_key, self.model, self.base_url, self.timeout = api_key, model, base_url, timeout
        self._cache: OrderedDict[str, str] = OrderedDict()
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    def status(self) -> dict:
        return {"enabled": self.enabled, "provider": "xAI Grok", "model": self.model if self.enabled else None,
                "reason": None if self.enabled else NOT_CONFIGURED}

    def chat(self, prompt: str, cache_key: str | None = None) -> str:
        if not self.enabled:
            raise LLMError(NOT_CONFIGURED)
        if cache_key:
            with self._lock:
                if cache_key in self._cache:
                    return self._cache[cache_key]
        try:
            r = httpx.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={"model": self.model, "temperature": 0.2, "max_tokens": 900,
                      "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]},
                timeout=self.timeout,
            )
        except httpx.HTTPError as exc:
            log.warning("Grok request failed: %s", type(exc).__name__)
            raise LLMError(f"Could not reach Grok ({type(exc).__name__}). Check outbound network access and "
                           f"GROK_BASE_URL, or raise GROK_TIMEOUT.") from exc
        if r.status_code != 200:
            try:
                detail = r.json().get("error") or r.json().get("detail") or r.text
            except ValueError:
                detail = r.text
            if isinstance(detail, dict):
                detail = detail.get("message") or json.dumps(detail)
            hint = " Check the GROK key." if r.status_code in (401, 403) else (
                " Check GROK_MODEL." if r.status_code in (400, 404) else "")
            log.warning("Grok returned %s: %s", r.status_code, str(detail)[:300])
            raise LLMError(f"Grok returned {r.status_code}: {str(detail)[:300]}{hint}")
        try:
            text = r.json()["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, ValueError) as exc:
            raise LLMError("Grok returned an unexpected response.") from exc
        if cache_key:
            with self._lock:
                self._cache[cache_key] = text
                while len(self._cache) > 500:
                    self._cache.popitem(last=False)
        return text

    # ---------- use cases ----------
    def explain_transaction(self, exp: dict, scored_at: str | None) -> str:
        data = {k: exp.get(k) for k in ["transaction_id", "fraud_probability", "verdict", "decision", "risk_level",
                                         "amount", "time", "expected_costs", "decision_basis", "context",
                                         "summary", "actual_class", "outcome"]}
        data["top_factors"] = [{k: f[k] for k in ("feature", "description", "value", "contribution")}
                               for f in exp["factors"][:10]]
        outcome_line = (f"\nThe true label is known ({'fraud' if exp['actual_class'] else 'genuine'}, outcome "
                        f"{exp['outcome']}): say in one line whether the decision was right."
                        if exp.get("actual_class") is not None else "")
        n_def = len(exp.get("defaulted_features") or [])
        defaulted_line = (f"\n{n_def} of 28 PCA features were blank and set to 0: warn that the score is only "
                          f"indicative." if n_def else "")
        prompt = TRANSACTION_PROMPT.format(decision=exp["decision"], outcome_line=outcome_line,
                                           defaulted_line=defaulted_line, data=to_prompt_json(data))
        return self.chat(prompt, cache_key=f"txn:{exp['transaction_id']}:{scored_at}:{self.model}")

    def page_insight(self, page: str, data: dict) -> str:
        return self.chat(PAGE_PROMPTS[page] + PAGE_FORMAT.format(data=to_prompt_json(data)))
