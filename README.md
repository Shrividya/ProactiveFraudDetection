# Proactive POS Fraud Detection with AI Agents

Real-time card fraud detection on a **Kafka** stream of POS transactions, with an **MLflow**-managed
model, **Airflow** orchestration, and two **Claude Haiku** agents that do more than score: they
investigate, act, and **stop fraud before it happens**.

> Most fraud systems are reactive: score each transaction and decline the bad ones. Fraudsters
> work in sequences: test a stolen card with tiny purchases, then cash it out; clone a card,
> then make follow-on purchases; run dozens of cards through one weak terminal. This demo finds the
> early stage of each sequence and blocks the later, expensive stage before it arrives.

## Architecture

```mermaid
flowchart LR
    POS[POS simulator<br/>fleet of terminals] -->|pos.transactions<br/>key = card_id| K[(Kafka)]
    K --> SC[Stream scorer<br/>features + MLflow champion]
    SC -->|APPROVE / DECLINE| D[fraud.decisions]
    SC -->|grey zone HOLD| R[fraud.review]
    R --> INV[Investigator agent<br/>Claude Haiku + tools]
    INV -->|verdict + card block| D
    INV --> A[fraud.actions]
    SEN[Sentinel agent<br/>network-level hunting] -->|block / watch cards<br/>watchlist merchants| A
    DB[(Operational store)] --- SC & INV & SEN
    AF[Airflow] -->|daily retrain<br/>champion/challenger| ML[(MLflow registry<br/>+ agent traces)]
    DB -->|labelled traffic export<br/>production_labels.csv| AF
    ML -->|hot-swap champion| SC
    DB --> UI[Streamlit dashboard<br/>+ human approval queue]
```

| Component | Role |
|---|---|
| `fraud/simulator.py` | POS fleet emitting legitimate traffic, realistic look-alikes, and three fraud patterns |
| `fraud/scorer.py` | Kafka consumer: features → champion model → APPROVE / DECLINE / HOLD in milliseconds |
| `fraud/agents/investigator.py` | Resolves held transactions with tools; blocks compromised cards |
| `fraud/agents/sentinel.py` | Finds patterns across many cards (testing rings, colluding merchants) and acts before cash-out |
| `fraud/model.py` | Training, MLflow registration, champion/challenger promotion |
| `airflow/dags/` | Airflow 3 (Task SDK) DAG: daily retraining with a champion/challenger gate |
| `dashboard/app.py` | Live KPIs, the agents' audit trails, the human approval queue |

## Fraud patterns and how each is stopped early

| Pattern | What the fraudster does | Proactive response |
|---|---|---|
| **Card testing** | 3–7 tiny keyed-in purchases, then a big gift-card or electronics cash-out | The Investigator declines the probe and **blocks the card**, so the cash-out fails |
| **Card-testing ring** | A crew probes many stolen cards at one kiosk; each probe looks like a coffee | The **Sentinel** sees many cards at one terminal and **blocks every tested card before its cash-out**. Cards with weaker evidence are put on *watch*: their next sizeable purchase goes to the Investigator |
| **Impossible travel** | A cloned card is swiped 1,000+ km away minutes after a real purchase, then used again | The geo-velocity check declines it and the card is blocked, so the follow-on purchases fail |
| **Unusual high value** | A purchase 3–10× the cardholder's norm, often at a colluding "fence" merchant | The cardholder is asked to confirm in their app (STEP_UP); the **Sentinel watchlists merchants** where these cluster |

Each transaction's true label comes from the simulator. The report shows **fraud prevented before it
happened**: fraudulent attempts that hit a card an agent had already blocked.

## Design decisions

- **Card-centric model, network-level agent.** The ML model judges one card's behaviour, as most
  issuer scorers do. Patterns across many cards are deliberately left to the Sentinel. Without the
  Sentinel, the model flags only about 62% of ring probes on its own.
- **Agents only on the grey zone.** About 1–2% of traffic reaches the Investigator; the rest is decided in
  milliseconds. That keeps both delay at the till and LLM cost low.
- **Autonomy with guardrails.** Agents never write to the database directly. `ActionExecutor` checks every plan:
  - IDs must come from the case evidence; anything the agent invents is rejected and logged
  - each agent may bulk-block at most `FRAUD_MAX_AUTO_BLOCK` cards per `FRAUD_AUTO_BLOCK_WINDOW` seconds;
    cards beyond that budget wait for an analyst in the dashboard and are put on watch meanwhile.
    Queued or rejected cards are never proposed again, and analyst decisions are published to `fraud.actions`
- **Auditable agent loop.** A bounded, hand-written tool loop on the Claude Messages API with strict
  tool schemas. Every tool call is saved in the case record and traced to MLflow (`fraud-agents` experiment).
- **Graceful degradation.** If there are no credentials, the request is rate-limited, Claude declines,
  or the loop runs out of turns, the rules agent decides using the same tools. The stream keeps flowing.
- **No PII to the LLM.** Tools return pseudonymous card and merchant IDs only, never names or labels.
- **Training/serving parity.** `compute_features()` builds the training set (by replaying history) and
  scores live events, so the model sees the same features in both.
- **Ordering where it matters.** Kafka keys transactions by `card_id`, so each card's events stay in order,
  which velocity and geo features need. The Investigator runs reviews for different cards in parallel but one
  card's reviews in sequence.
- **At-least-once delivery.** Consumers commit offsets only after a whole batch is processed, so a crash replays
  work instead of losing it; replayed reviews that are already resolved are skipped.
- **Output topics.** `fraud.decisions` and `fraud.actions` have no consumer in this repo on purpose: they are the
  feed a payment switch, case-management or notification system would subscribe to, and you can watch them in Kafka UI.
- **MLOps loop.** Airflow trains a challenger daily and promotes it only if it beats the champion's
  PR-AUC on the same hold-out set. The scorer checks the alias and **hot-swaps the model without a restart**.

## Quick start

Requires Docker and Python 3.12+.

```bash
python -m venv .venv && make install

make infra                      # Kafka, Kafka UI, MLflow, Airflow
make train                      # registers pos-fraud-scorer v1 as champion
make demo                       # full pipeline through Kafka for 5 minutes, then a report
make dashboard                  # http://localhost:8501 (run it alongside the demo)
```

For Claude-powered agents, run `ant auth login` once, or set `ANTHROPIC_API_KEY` in `.env`. Without
either, the agents run in rules mode and everything else works the same.

No Docker? `make demo-local` runs the same pipeline on an in-memory bus with a local MLflow store.

### Databricks-hosted MLflow (optional)

Add to `.env`:

```bash
MLFLOW_TRACKING_URI=databricks
DATABRICKS_HOST=https://<workspace>.cloud.databricks.com
DATABRICKS_TOKEN=<personal access token>
# optional: FRAUD_UC_CATALOG=main  FRAUD_UC_SCHEMA=fraud  FRAUD_DATABRICKS_EXPERIMENT_DIR=/Shared
```


| UI | URL |
|---|---|
| Dashboard | http://localhost:8501 |
| Kafka UI (topics, messages, consumer groups) | http://localhost:8085 |
| MLflow (runs, registry, agent traces) | http://localhost:5001 |
| Airflow (`fraud_model_retraining`) | http://localhost:8080 |

Run components as separate processes instead (one terminal each):
`make score`, `make investigate`, `make sentinel`, `make simulate`.

## Sample result (rules agents, `make demo-local`, 2 real minutes ≈ 1 simulated hour)

```
 Fraud attempts   29  ($32,042)
 Stopped          23  ($22,867)   + challenged via step-up 3
 Catch rate       79.3% declined  (89.7% incl. step-up challenges)
 Who stopped it:  ML model 21 | Investigator agent 1 | proactive card blocks 1
 Customer friction: false declines 0.797% (model/agent 0.342%, genuine use of a blocked card 4)
 Card blocks: investigator 2/2, Sentinel 3/3 truly compromised
```

The catch rate counts only outright declines: step-ups are reported separately because the demo does not
simulate whether the fraudster fails the challenge. False declines include genuine purchases on cards an
agent had blocked. Short runs are noisy; run longer for steadier numbers.

## Configuration

All settings live in `fraud/config.py` and can be overridden with environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `FRAUD_AGENT_MODEL` | `claude-haiku-5-5` | Model the agents use |
| `FRAUD_AGENT_MODE` | `auto` | `auto` (use Claude if credentials exist), `llm`, or `rules` |
| `FRAUD_AGENT_EFFORT` | `medium` | Reasoning effort for the agents |
| `FRAUD_REVIEW_THRESHOLD` / `FRAUD_DECLINE_THRESHOLD` | 0.30 / 0.90 | Score band sent to the Investigator |
| `FRAUD_MAX_AUTO_BLOCK` / `FRAUD_AUTO_BLOCK_WINDOW` | 25 / 600 | Auto-block budget per agent per rolling window (real seconds) |
| `FRAUD_SIM_SPEED` | 30 | Simulated seconds per real second |

## Tests

`make test` covers the simulator patterns, feature correctness, bus ordering, the guardrails, and an end-to-end
rules-mode pipeline that asserts the Sentinel prevents fraud with ≥80% block precision. It needs no Docker or API key.

## Notes

- All data is synthetic. Thresholds, patterns and metrics are illustrative, not tuned on real portfolios.
- Airflow runs in `standalone` mode with login disabled, and SQLite is the operational store. Both are fine for a
  local demo; production would use a managed Airflow, Postgres or a feature store, and Kafka with replication.
- The Airflow container never opens the SQLite DB (WAL is not safe across the Docker VM boundary). It retrains on
  `data/production_labels.csv`, which the host writes with `make export-labels` and at the end of every demo.
  The Sentinel runs live on the host, sweeping every `FRAUD_SENTINEL_EVERY` simulated minutes.
