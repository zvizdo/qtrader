# QTrader Agent Architecture

Double DQN + Prioritized Experience Replay trading bot for **BTCUSD 1-hour bars** on QuantConnect LEAN.

## File Map

```
main.py                          # LEAN QCAlgorithm entry point — all run modes
qtrader_trainer.py               # Training loop: TRAIN iterations + periodic EVAL
qtrader_optimize.py              # Optuna HPO (single trial per process)
qtrader_optimize_runner.py       # Spawns parallel qtrader_optimize.py processes
qtrader_warmup.py                # Parallel pre-computation of indicator cache

qtrader/
  agents/
    base.py                      # BaseAgent, RandomAgent
    dqtp.py                      # DQTPAgent — core agent (act, feedback, learn, features, model)
    bdqtp.py                     # BoltzmannDQTPAgent — softmax exploration variant of DQTPAgent
    expreplay/buffer.py          # PrioritizedReplayBuffer (segment trees, O(log N) sampling)
  environments/
    base.py                      # BaseMarketEnv ABC + get_order_pnl() (FIFO PnL calc)
    lean.py                      # LeanMarketEnv — bridges LEAN API to BaseMarketEnv
    bitstamp.py                  # Legacy Bitstamp env (unused)
    backtesting.py               # Legacy backtesting env (unused)
  stateproviders/
    __init__.py                  # BaseStateProvider, BaseSymbolStateProvider
    basic.py                     # AccountInfo, Position, Trade, OHLCV providers
    indicators.py                # BridgeBands, MACD, TrendMaturity, RegimeFeatures, Trendlines (trendlines unused)
    model.py                     # (exists but empty/unused)
  rlflow/
    __init__.py                  # BaseTask
    state.py                     # StateProviderTask (w/ cache), StateAggregatorTask
    action.py                    # ActTask — calls agent.act(), executes orders
    feedback.py                  # FeedbackTask — computes v_po_change, calls agent.feedback()
    persistence.py               # Persistence providers (diskcache.Index, SQLite, filesystem)
  logging/
    __init__.py                  # exports TrainingLogger
    tb_logger.py                 # TensorBoard logging for train/eval metrics
  dashboard/                     # Streamlit diagnostic dashboard (separate tool)
```

## Data Flow Per Bar

```
1-hour consolidated bar fires _on_consolidated_bar() [main.py:322]
  |
  +-> State providers compute state [main.py:335-390]
  |     AccountInfo, Position, Trade, OHLCV, BB(micro/daily/weekly), MACD(micro/daily/weekly), TrendMaturity, RegimeFeatures (optional)
  |     -> StateAggregatorTask merges into single state dict [main.py:376-390]
  |
  +-> ActTask [main.py:400]
  |     agent.act(state) -> ε-greedy or Boltzmann or greedy prediction
  |     _shape_action() maps to BUY/CLOSE_POSITION/DO_NOTHING
  |     Orders executed via LeanMarketEnv
  |
  +-> FeedbackTask [main.py:413]
  |     Computes v_po_change (portfolio % change)
  |     Calls agent.feedback(state_prev, action, reward, state_current)
  |       -> enriches reward with market_log_return, comm_frac, hold_hours,
  |          upnl_pct_prev, upnl_pct_next
  |       -> generates feature vectors, adds experience to replay buffer
  |
  +-> ready_to_learn() check [main.py:421]
        If n_steps > warmup AND buffer >= batch_size AND n_steps % n_step_update == 0:
          -> soft-update target network (Polyak averaging)
          -> agent.learn() (Double DQN update)
        If n_steps % n_steps_checkpoint == 0:
          -> decay exploration rate, save model checkpoints
```

## Run Modes

| Mode | Learning | Exploration | Agent created | Purpose |
|------|----------|-------------|---------------|---------|
| WARMUP | N/A | N/A | No (None) | Pre-compute & cache indicator state |
| TRAIN | On | ε-greedy or Boltzmann | Yes | Learn from random 140-day windows |
| EVAL | Off | Off (greedy) | Yes (no_learn=True) | Evaluate on 280-day held-out windows |
| LIVE | Off | Off | Yes (no_learn=True) | Live trading |

## Training Loop (`qtrader_trainer.py`)

1. `np.random.seed(42 + step)` per iteration (deterministic windows across trials)
2. Sample random 140-day window from 2016-01-01 to 2023-01-01
3. Run LEAN backtest in TRAIN mode
4. Every `n_test` iterations (default 10): run periodic EVAL on fixed window (2025-01-15 to 2026-01-14, ~0% BTC HODL return)
5. Final iteration: K=5 randomized 280-day eval windows from `[2023-02-01, 2026-01-31]`, aggregated into `stats["aggregated"]` with mean/median/p25/p75 Sharpe, mean trades, mean profit
6. `invest_pct` can be randomized per train iteration via tuple range, e.g. `(0.05, 0.5)`

## Agent Classes

### Agent routing (`main.py:_create_agent`)

`agent_class` param routes to:
- `"epsilon_greedy"` → `DQTPAgent` (expl_max defaults 1.0, expl_min 0.03)
- `"boltzmann"` (default) → `BoltzmannDQTPAgent` (expl_max defaults 3.0, expl_min 0.3)

### DQTPAgent (`agents/dqtp.py`)

Core ε-greedy Double DQN agent. Constructor defaults are fallbacks — actual training uses values from `params.json` via `main.py:_create_agent()`.

### BoltzmannDQTPAgent (`agents/bdqtp.py`)

Inherits DQTPAgent, overrides only `act()`. Uses softmax exploration with uniform-mix floor:

```
probs = (1 - f) * softmax(Q / τ) + f * uniform_over_valid_actions
```

- `τ` (temperature) = `expl_rate` (reuses parent's decay schedule)
- `boltz_uniform_floor` (default 0.05): guarantees minimum exploration regardless of τ decay
- Tracks `boltz_argmax_rate`: fraction of samples where Boltzmann action == greedy argmax

### Neural Network (`_create_model`)

```
Input (72 or 76 features, depending on regime_features flag)
  -> LayerNormalization
  -> Dense(N, activation=model_act_func, GlorotUniform(seed=42))  # repeated per layer
  -> Dense(2, activation='linear')   # Q(FLAT), Q(LONG)

Loss:      Huber(delta=3.0)
Optimizer: Adam(lr=model_lr, clipnorm=1.0)
```

`model_shape="cone"`: each layer halves in size. `model_shape="flat"`: all layers same size.

### Feature Vector (72 or 76 dimensions, `_generate_example`)

| Idx | Group | Count | Computation |
|-----|-------|-------|-------------|
| 0-1 | Time | 2 | sin/cos of weekday(/3) |
| 2 | Position sign | 1 | 0=flat, 1=long |
| 3 | Return on position | 1 | `sign(rop) * log1p(100 * |rop|)` where `rop = profit / cost_basis` |
| 4 | Hold duration | 1 | `min(hold_hours, 360) / 72`, 0 when flat (1.0 = hold cost threshold) |
| 5-7 | PnL trajectory | 3 | `log(close[-i] / entry_price) * 100` for lookbacks [1, 4, 12], 0 when flat or hold_bars < lookback |
| 8-10 | Vol-norm OHLC | 3 | `(1 - open/close) / bb_micro_width` for open, high, low |
| 11 | Candle body ratio | 1 | `|close - open| / (high - low)` |
| 12-14 | Log-returns | 3 | `ln(close/close[-i]) * 100` for lookbacks [1, 24, 72] |
| 15-17 | Relative volume | 3 | `log1p(volume[-i] / mean(volume[-72:]))` for [1, 24, 72] |
| 18-44 | Bridge Bands | 27 | 3 scales x 3 lookbacks x 3 values (width, pos, hurst) |
| 45-62 | MACD | 18 | 3 scales x 3 lookbacks x 2 values (macd, hist) |
| 63-71 | Trend Maturity | 9 | Current bar only: direction, exhaustion, bull/bear waves, extending, retrace depth, impulse ratio, dir bias, efficiency |
| 72-75 | Regime Features | 4 | **Optional** (when `regime_features=True`): VR(12), VR(48), sacf(24), sacf(72) — current bar only. See below. |

**Regime Features** (optional, toggled by `regime_features` param):
- `VR(k)`: Variance ratio `Var(r_k) / (k · Var(r_1))` over rolling window W=3k. VR>1 = trending, VR<1 = mean-reverting, VR≈1 = random walk. Scales: k=12 (12h), k=48 (2-day). NaN fill = 1.0.
- `sacf(τ)`: Sign-autocorrelation `E[sign(r_t) · sign(r_{t-τ})]` over rolling window of τ bars. |ρ|>0.1 = trending, ρ≈0 = chop. Lags: τ=24 (1-day), τ=72 (3-day). NaN fill = 0.0.

**Bridge Bands scales** (from `main.py` state provider params):
- Micro: range/BB/hurst = 12 bars (12h), days_ago=4
- Daily: range/BB/hurst = 96 bars (4 days), days_ago=10
- Weekly: range/BB/hurst = 336 bars (14 days), days_ago=30

**MACD scales**:
- Micro: 6/13/4 (days_ago=4)
- Daily: 24/72/24 (days_ago=10)
- Weekly: 112/240/48 (days_ago=30)

**Trend Maturity** (swing-structure features):
- `swing_order=7` (7h each side), `lookback=120` (5 days), `days_ago=10`
- 9 features (current bar only, no lookbacks — TM is a windowed aggregate with high autocorrelation)

State keys in `sym_state`: `bridge_bnds_micro`, `bridge_bnds_daily`, `bridge_bnds_weekly`, `macd_6_13_4`, `macd_24_72_24`, `macd_112_240_48`, `trend_maturity`, `regime_features` (optional)

### Reward Function (`_reward_active`)

**Symmetric baseline reward with potential-based shaping.** Uses `(p_t − 0.5) · market_return` so both actions have zero unconditional mean regardless of BTC drift, plus Ng/Harada/Russell (1999) potential-based shaping that credits Q(LONG) during hold bars instead of dumping the exit bonus on Q(FLAT) at the exit bar.

```python
R = (p_t - 0.5) * market_return - p_t * hold_cost - trade_cost + phi_shaping + edge_reward
phi_shaping = rl_gamma * Φ(s_{t+1}) - Φ(s_t)
Φ(s)        = exit_bonus_scale * R_BAR * tanh(upnl_pct / TRADE_PNL_REF)   # 0 when flat via tanh(0)
edge_reward = edge_gain * p_t * max(market_return, 0)                     # asymmetric LONG credit
```

- `p_t` = 1 if LONG, 0 if FLAT
- `market_return = clip((market_log_return − drift) × REWARD_SCALE, −1, 1)`. Drift defaults to the global empirical `DRIFT_CORRECTION`; when `drift_window_bars > 0`, it is replaced by the trailing mean log-return over the last `drift_window_bars` samples (warms at 24 samples; fallback to global constant below that).
- `trade_cost = comm_frac × REWARD_SCALE × 0.5 × commission_weight` (halved for symmetric baseline; commission_weight further reduces reward-space penalty)
- `hold_cost`: 0 if hold_hours ≤ `hold_threshold_hours`, else `hold_cost_scale × R_BAR × ((hours − hold_threshold_hours) / 24)^1.5`
- `phi_shaping`: policy-invariant per Ng 1999 — the optimal policy is unchanged, but Q(LONG) absorbs unrealized PnL progress bar-by-bar. Bounded by `|Φ| ≤ exit_bonus_scale × R_BAR`.
- `edge_reward`: breaks Ng-1999 policy invariance on purpose. Gives LONG a strictly positive expectation on up-bars and zero on down-bars; the action-conditional signal breaks the Bellman indifference that Φ alone cannot resolve.

**Locked constants** (class attrs, all in `qtrader/agents/dqtp.py`):
- `_REWARD_SCALE = 75.0` — scales log returns, ~93% coverage in [−1, 1]
- `_R_BAR = 0.59` — sigma_1h × REWARD_SCALE, the core unit for all shaping
- `_TRADE_PNL_REF = 0.01` — normalizes tanh input for 1H BTC unrealized-PnL range
- `_DRIFT_CORRECTION = 5.94e-5` — empirical hourly mean log-return on BTCUSD 2016–2023 (cross-verified across hour/daily/minute Coinbase data)
- `_HOLD_COST_POWER = 1.5`

**Tunable** (instance attrs):
- `hold_cost_scale` (R_bar units) — coefficient on hold cost ramp past threshold
- `hold_threshold_hours` (hours) — free-hold window before the cost ramp begins (default 72)
- `exit_bonus_scale` (R_bar units) — Φ coefficient for potential-based shaping (default 5.0; set to 0 to ablate)
- `edge_gain` (unitless) — asymmetric-edge coefficient; 0 disables edge_reward
- `drift_window_bars` (bars) — rolling drift-subtraction window; 0 uses global constant
- `commission_weight` (unitless) — scales `trade_cost` in reward-space (default 1.0)
- `regime_features` (bool, default False) — when True, appends 4 regime-discrimination features (VR(12), VR(48), sacf(24), sacf(72)) to the feature vector, expanding input from 72 to 76 dimensions

### Reward Enrichment (`feedback`)

The `feedback()` method enriches the reward dict with the raw inputs `_reward_active` needs — no pre-computed reward terms, so all reward math lives in one place:
- `action_private`: chosen action (FLAT / LONG)
- `market_log_return`: `ln(price_future / price_current)`
- `comm_frac`: commission / position_notional (only on bars where the position-indicator flips)
- `hold_hours`: hours since the oldest order of the current trade (0 when flat), via `_compute_hold_hours`
- `upnl_pct_prev`, `upnl_pct_next`: unrealized PnL as a fraction of cost basis before/after the step, via `_compute_upnl_pct`. Flat positions contribute 0.0 and collapse to Φ=0 inside `_reward_active`.

### Learning (`learn`)

1. Sample `exp_mini_batch_size` from PER buffer with IS weights
2. Batch predict: online model on current + future states
3. Double DQN target: online picks action, target evaluates
   - **TD-target clip** is the hardcoded constant `[-10, 10]` (`dqtp.py:~673`). Realistic Q ≈ ±0.3; 10.0 is permissive but catches divergence early. This is NOT `1.5/(1−γ)` — the formula was documented historically but never matched the code.
   - The `td_clip_rate` diagnostic exposes the fraction of TD-targets hitting the clip; anything above ~5% indicates impending Q-divergence.
4. TD errors clipped to [0, 5] for priority updates
5. `model.fit()` with IS weights, 1 epoch
6. Target soft-update happens in `ready_to_learn()`, before `learn()` is called

### Action Selection (`act`)

- **DQTPAgent (ε-greedy):** `rand() < expl_rate` → random, else argmax
- **BoltzmannDQTPAgent:** `softmax(Q/τ)` mixed with uniform floor
- `_possible_actions`: if `action_cooldown_bars > 0` and in position for fewer bars than cooldown, disable FLAT (idx 0)
- `_shape_action`: maps FLAT→CLOSE_POSITION or DO_NOTHING, LONG→BUY or DO_NOTHING

### Exploration Decay (`ready_to_learn`)

- Every `n_steps_checkpoint` steps: `expl_rate *= expl_decay` (clamped to `expl_min`)
- IS beta: `exp_weighting += exp_w_inc` each learn step (clamped to 1.0)

### Diagnostic Tracking

Per-backtest accumulators, emitted via `set_summary_statistic` in `main.py:on_end_of_algorithm`:

| Metric | Source | Purpose |
|--------|--------|---------|
| `action_frac_flat/long` | `_track_action()` env-step counts | Detect death spiral (collapse to 0 or 1) |
| `free_action_frac_flat/long` | `_track_action()`, counted only on bars where FLAT was legal (not cooldown-masked) | Cooldown-unpolluted view of the voluntary policy balance |
| `mean_q_flat/long` | `learn()` batch means | Detect Q-drift asymmetry |
| `mean_commission`, `mean_hold_cost`, `mean_phi_shaping`, `mean_edge_reward` | `_reward_active()` per-sample trackers | Reward component breakdown |
| `mean_phi_long`, `mean_phi_flat` | `_reward_active()` per-action Φ split | Informational per-action Φ credit split. The ≈ −0.04 asymmetry under symmetric Φ is correct credit assignment (LONG holds during drawdowns), not a bug — confirmed Batch 7 |
| `td_clip_rate` | `learn()` before TD clip | Fraction of TD targets saturating `[-10, 10]`. Above ~5% indicates Q-divergence; sustained 0% means clip is non-binding |
| `boltzmann_argmax_rate` | `BoltzmannDQTPAgent.act()` | Exploration health (1.0 = fully deterministic) |
| `mean_td_error`, `mean_loss` | `learn()` | Training convergence |
| `mean_q_value`, `mean_q_value_diff` | `learn()` | Q-value scale and spread |

### Persistence

- Config (expl_rate, n_steps, n_updates, n_checkpoints, exp_weighting): `QAgent-Params` dict
- Replay buffer: pickled to `QAgent-ReplayBuffer.pkl` (atomic write via tmp+replace)
- Models: `QAgent-Model-Online.keras`, `QAgent-Model-Target.keras`

## Replay Buffer (`expreplay/buffer.py`)

- Capacity rounded up to power of 2 internally, cycles at `max_capacity`
- Segment trees (sum + min) for O(log N) priority sampling
- Vectorized batch prefix-sum lookup
- `update_priorities`: clips to `MIN_PRIORITY = 1e-6`, soft-decays `max_priority *= 0.999`
- New samples added at `max_priority`

## LeanMarketEnv (`environments/lean.py`)

- `get_current_market_datetime()`: snaps to bar period boundaries using timedelta arithmetic
- `get_ohlcv()`: reads from `RollingWindow[TradeBar]` via `_fetch_ohlcv_cached` (LRU 128)
- `get_position()`: returns `{size, price_last, value, profit}` where value = price × qty, profit = unrealized
- `get_trades()`: groups filled orders into trades using `trade_builder.closed_trades`, caches order data in `_order_cache`
- `execute_buy_market()`: `qcl.market_order()`
- `execute_close_position()`: `qcl.liquidate()`

## Persistence Providers (`rlflow/persistence.py`)

| Provider | Backend | Used by |
|----------|---------|---------|
| `DiskIndexPersistenceProvider` | diskcache.Index + msgpack | trainer (host-side golden cache) |
| `LeanDiskIndexPersistenceProvider` | diskcache.Index via LEAN object_store | main.py (all modes) |
| `NoPersistenceProvider` | no-op | testing |
| `FileSystemPersistenceProvider` | gzip+JSON files | legacy |
| `SQLitePersistenceProvider` | SQLite + gzip | legacy |
| `CachedSQLitePersistenceProvider` | SQLite + msgpack + in-memory cache | legacy |

Active stack: `LeanDiskIndexPersistenceProvider` with optional `DiskIndexPersistenceProvider` as read-through cache (TRAIN/EVAL modes).

## State Providers

**`StateProviderTask`** (`rlflow/state.py`): wraps any state provider with optional diskcache caching. Cache key: `Flow-State-{symbol}-{YYYYMMDDHHMM}-{ClassName}-{params_md5}`.

| Provider | Returns key | Cached | days_ago | cache_truncate |
|----------|------------|--------|----------|----------------|
| `AccountInfoStateProvider` | `account` (global) | No | N/A | N/A |
| `PositionSymbolStateProvider` | `position` | No | N/A | N/A |
| `TradeSymbolStateProvider` | `trade`, `trades` | No | N/A | N/A |
| `OHLCVSymbolStateProvider` | `ohlcv` | Yes | 4 | 73 |
| `BridgeBandsSymbolStateProvider` | `bridge_bnds_{scale}` | Yes | 4/10/30 | 73 |
| `MACDSymbolStateProvider` | `macd_{s}_{l}_{sig}` | Yes | 4/10/30 | 73 |
| `TrendMaturitySymbolStateProvider` | `trend_maturity` | Yes | 14 | 73 |
| `RegimeFeaturesSymbolStateProvider` | `regime_features` | Yes | 14 | 73 |

`RegimeFeaturesSymbolStateProvider` is conditionally instantiated only when `regime_features=True`. All cached providers use `cache_truncate=73` to support `_LOOKBACKS[-1]=72`.

## main.py Key Details

- `BAR_PERIOD = timedelta(hours=1)`
- `history_window = RollingWindow[TradeBar](1400)` (~58 days)
- Warmup: fetches 60 days of minute bars, pushes through consolidator
- Cash: $1000, Coinbase brokerage model
- `LatestPriceFillModel` on exchange
- Last bar: liquidates all, returns (no agent action)
- `on_end_of_algorithm`: saves model+config (TRAIN only), emits all diagnostic summary stats

## Optuna HPO (`qtrader_optimize.py`)

Single trial per process. Parent-side runner (`qtrader_optimize_runner.py`) spawns `n_jobs` parallel subprocesses, each calling `objective(trial)` in this file.

- **Objective shape.** Chop-weighted squared-gate blend of two fixed eval windows:
  `score = w_chop · gate²(chop_sharpe, chop_trades) + w_bull · gate²(bull_sharpe, bull_trades)`,
  with `gate(s, n) = s · min(1, n/TRADE_FLOOR)`. The exact weights, `TRADE_FLOOR`, and any abstention-floor rules are set per batch.
- **Pruner.** `NopPruner()`, enforced at study creation in `nb_study_monitor.ipynb`. `_report_evals()` reports intermediate scores for dashboard visibility only — it never calls `trial.should_prune()`.
- **Intermediate eval score.** Weighted average of the last 5 periodic-eval squared-gated Sharpe values, with recency weights `[0.45, 0.25, 0.15, 0.1, 0.05]`.
- **Cadence.** Default 150 iterations per trial; periodic eval every `n_test` iterations (default 10).

**Per-batch HPO config lives in `TRIAL_LOG.md`**, including the current search space, locked parameter values, enqueued trial configs, and objective-weight choices. Do not duplicate those here.

## Warmup (`qtrader_warmup.py`)

- Splits date range into N-month chunks (default 4 months)
- Runs each chunk as a LEAN backtest in WARMUP mode (parallel via `ProcessPoolExecutor`)
- Each chunk writes to isolated diskcache, then merged into golden cache sequentially
- Default range: 2016-01-01 to 2026-02-01
- **Note:** Warmup cache must be fully regenerated after any change to BB/MACD/TrendMaturity parameters or bar period, as cache keys include parameter hashes

## Backtest Analysis (`bt_analysis.py`)

CLI script to extract and format LEAN backtest results into an LLM-optimized Markdown summary.

```bash
python bt_analysis.py --dir <path_to_lean_output_folder>
```

Options:
- `--show-trades`: Include a full trade-by-trade breakdown table
