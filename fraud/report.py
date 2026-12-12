"""Print the end-of-run business report.   python -m fraud.report [--json]"""

from __future__ import annotations

import argparse
import json

from fraud.config import get_settings
from fraud.metrics import summary
from fraud.store import Store


def render(m: dict) -> str:
    p = m["prevented_before_it_happened"]
    lines = [
        "=" * 64,
        f" Proactive Fraud Detection report  ({m['transactions']:,} txns, {m['sim_hours']} simulated hours)",
        "=" * 64,
        f" Decisions        approve {m['decisions']['approve']:,} | decline {m['decisions']['decline']:,} | "
        f"step-up {m['decisions']['step_up']:,} | still on hold {m['decisions']['hold']:,}",
        f" Fraud attempts   {m['fraud_attempts']:,}  (${m['fraud_attempts_usd']:,.0f})",
        f" Stopped          {m['fraud_stopped']:,}  (${m['fraud_stopped_usd']:,.0f})   "
        f"+ challenged via step-up {m['fraud_challenged_step_up']:,}",
        f" Missed           {m['fraud_missed']:,}  (${m['fraud_missed_usd']:,.0f})",
        f" Catch rate       {m['fraud_catch_rate']:.1%} declined  "
        f"({m['fraud_stopped_or_challenged_rate']:.1%} incl. step-up challenges)",
        "",
        " Who stopped it",
        f"   ML model (auto-decline)           {m['stopped_by']['model']:,}",
        f"   Investigator agent (grey zone)    {m['stopped_by']['investigator_agent']:,}",
        f"   Proactive card blocks             {m['stopped_by']['proactive_block']:,}",
        "",
        " Prevented BEFORE it happened (attempt hit a card an agent had already blocked)",
        f"   by Sentinel (ring / network)      {p['sentinel']['txns']:,} txns  ${p['sentinel']['usd']:,.0f}",
        f"   by Investigator (card blocks)     {p['investigator']['txns']:,} txns  ${p['investigator']['usd']:,.0f}",
        f"   by analyst (approved bulk blocks) {p['analyst']['txns']:,} txns  ${p['analyst']['usd']:,.0f}",
        "",
        f" Customer friction: false declines {m['false_decline_rate']:.3%} "
        f"(model/agent {m['false_decline_rate_model_agent']:.3%}, "
        f"genuine use of a blocked card {m['blocked_card_genuine_use']:,}) | legit step-ups {m['legit_step_up_rate']:.3%}",
        " Card block / watch precision (cards that really were compromised)",
        *[f"   {k:<24} {v['truly_compromised']:>4}/{v['cards']:<4} "
          f"({v['truly_compromised'] / max(v['cards'], 1):.0%})" for k, v in m['card_block_precision'].items()],
        "",
        " Agent cases",
    ]
    for c in m["agent_cases"]:
        lines.append(f"   {c['kind']:<14} {c['agent_mode']:<6} {c['n']:>5} cases   avg {c['avg_ms']:,} ms")
    lines.append(" Actions")
    for a in m["actions"]:
        lines.append(f"   {a['action']:<22} {a['status']:<24} {a['n']:>5}")
    lines.append("=" * 64)
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    m = summary(Store(get_settings().db_path))
    print(json.dumps(m, indent=2) if args.json else render(m))


if __name__ == "__main__":
    main()
