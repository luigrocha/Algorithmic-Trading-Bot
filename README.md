# 🤖 XTB Algorithmic Trading Bot
### Powered by xAPI (X Open Hub) · Machine Learning · AWS Infrastructure

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](LICENSE)
[![AWS](https://img.shields.io/badge/AWS-Lambda%20%7C%20ECS%20%7C%20Timestream-FF9900?style=flat-square&logo=amazon-aws&logoColor=white)](https://aws.amazon.com)
[![WebSocket](https://img.shields.io/badge/Protocol-WebSocket%20xAPI-4A90D9?style=flat-square)](https://developers.xstore.pro/documentation)

> **⚠️ DISCLAIMER:** This software is for educational and research purposes only. Algorithmic trading involves substantial risk of loss. Never trade with money you cannot afford to lose. Past performance does not guarantee future results. This is NOT financial advice.

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Architecture](#-architecture)
- [Features](#-features)
- [Assets & Markets](#-assets--markets)
- [Technical Signals](#-technical-signals)
- [Risk Management](#-risk-management)
- [Prerequisites](#-prerequisites)
- [Local Setup](#-local-setup)
- [Environment Variables](#-environment-variables)
- [Running Locally](#-running-locally)
- [AWS Deployment](#-aws-deployment)
- [Project Structure](#-project-structure)
- [Backtesting](#-backtesting)
- [Contributing](#-contributing)

---

## 🔭 Overview

A professional-grade algorithmic trading system built on top of XTB's **xAPI (X Open Hub)** protocol via WebSockets. The system implements a full pipeline from real-time data ingestion to ML-based signal generation and automated order execution, with strict risk management protocols.

**Core capabilities:**
- Real-time price streaming via WebSocket listener architecture
- Multi-timeframe OHLCV data (15m, 1h, 4h) stored in AWS Timestream
- Feature engineering pipeline with 10+ technical indicators
- ML model for mean-reversion and trend-continuation pattern detection
- Automated order execution with dynamic SL/TP based on ATR
- Trailing stop activation at 1:1 R:R milestone
- Auto-reconnection and fault tolerance

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         XTB xAPI (WebSocket)                        │
│              wss://ws.xtb.com/real  |  wss://ws.xtb.com/demo        │
└─────────────────────────┬───────────────────────────────────────────┘
                          │  Real-time Price Stream
                          ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     WebSocket Listener Service                       │
│              (Auto-reconnect · Heartbeat · Queue)                   │
└────────────┬──────────────────────────┬────────────────────────────┘
             │                          │
             ▼                          ▼
┌────────────────────────┐  ┌──────────────────────────────────────┐
│   AWS Timestream DB    │  │       Feature Engineering Pipeline    │
│  OHLCV: 15m / 1h / 4h │  │  EMA · RSI · MACD · BB · ATR · Vol  │
└────────────┬───────────┘  └───────────────────┬──────────────────┘
             │                                  │
             └──────────────┬───────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      ML Prediction Engine                            │
│         (scikit-learn · Cross-validation · Signal Filtering)        │
└─────────────────────────┬───────────────────────────────────────────┘
                          │  BUY / SELL / HOLD Signal
                          ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     Risk Management Layer                            │
│       ATR-based SL · 1:2 R:R TP · 1-2% Capital Risk · Trailing    │
└─────────────────────────┬───────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    Order Execution Engine                            │
│           (xAPI tradeTransaction · Position Monitoring)             │
└─────────────────────────────────────────────────────────────────────┘
```

**AWS Infrastructure:**

```
AWS ECS (Fargate)          AWS Lambda              AWS Timestream
├── Listener Container     ├── Signal Trigger       ├── ohlcv_15m
├── Executor Container     ├── Risk Calculator      ├── ohlcv_1h
└── Monitor Container      └── Alert Notifier       └── ohlcv_4h
```

---

## ✨ Features

| Feature | Description |
|---|---|
| 🔌 **WebSocket Listener** | Persistent connection to xAPI with auto-reconnect and exponential backoff |
| 📊 **Multi-Timeframe** | OHLCV data at 15m, 1h, and 4h granularity |
| 🧠 **ML Signals** | Scikit-learn classifier trained on engineered features |
| 📉 **10+ Indicators** | EMA, RSI, MACD, Bollinger Bands, ATR, Relative Volume |
| 🛡️ **Risk Protocol** | ATR-based SL, 1:2 R:R minimum, 1-2% max capital risk |
| 🎯 **Trailing Stop** | Automatically activated at 1:1 R:R milestone |
| ☁️ **AWS Native** | Timestream for storage, ECS for containers, Lambda for triggers |
| 🔄 **Cross-Validation** | Time-series aware CV to prevent lookahead bias |
| 📬 **Alerts** | SNS/email notifications on signal and order events |

---

## 📈 Assets & Markets

| Asset | Symbol | Type |
|---|---|---|
| NASDAQ 100 Index | `US100` | Index CFD |
| NVIDIA Corporation | `NVDA.US` | Stock CFD |
| Alphabet Inc. | `GOOG.US` | Stock CFD |

> Additional assets can be registered in `config/assets.yaml`.

---

## 📐 Technical Signals

The feature engineering pipeline computes the following indicators on each candle update:

### Trend
| Indicator | Parameters |
|---|---|
| EMA Fast | 20 periods |
| EMA Medium | 50 periods |
| EMA Slow | 200 periods |
| EMA Alignment Score | Cross-timeframe confluence |

### Momentum
| Indicator | Parameters |
|---|---|
| RSI | 14 periods, overbought/oversold at 70/30 |
| MACD | 12/26/9 — signal line + histogram divergence |

### Volatility
| Indicator | Parameters |
|---|---|
| Bollinger Bands | 20 periods, 2 std deviations |
| ATR | 14 periods — used for SL/TP sizing |

### Volume
| Indicator | Description |
|---|---|
| Relative Volume | Current vs. 20-period average — breakout confirmation |
| Volume Trend | Rising/falling volume in trend context |

---

## 🛡️ Risk Management

```
Position Size = (Account Capital × Risk%) / (ATR × ATR Multiplier)

Stop Loss   = Entry Price ± (ATR × 2.0)
Take Profit = Entry Price ± (ATR × 2.0 × 2)   ← minimum 1:2 R:R

Trailing Stop activates at:
  Long:  Price ≥ Entry + 1× Risk Distance
  Short: Price ≤ Entry - 1× Risk Distance
```

**Hard rules:**
- Max 1–2% of total capital at risk per trade
- No trade opened if volatility (ATR) is abnormally high (> 2σ)
- Consecutive loss circuit breaker: pause after 3 losing trades in a row

---

## 🔧 Prerequisites

- Python **3.10+**
- XTB account (Demo or Real) — [register here](https://www.xtb.com)
- AWS account with permissions for ECS, Lambda, Timestream, SSM
- TA-Lib C library (see installation below)

### Install TA-Lib (C library)

**macOS:**
```bash
brew install ta-lib
```

**Ubuntu / Debian:**
```bash
sudo apt-get install -y build-essential
wget http://prdownloads.sourceforge.net/ta-lib/ta-lib-0.4.0-src.tar.gz
tar -xzf ta-lib-0.4.0-src.tar.gz
cd ta-lib && ./configure --prefix=/usr && make && sudo make install
```

**Windows:**
Download the pre-built wheel from [unofficial binaries](https://www.lfd.uci.edu/~gohlke/pythonlibs/#ta-lib) and install with `pip`.

---

## 🚀 Local Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/xtb-algo-trader.git
cd xtb-algo-trader
```

### 2. Create and activate virtual environment

```bash
python -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Copy and configure environment variables

```bash
cp .env.example .env
# Edit .env with your XTB credentials and AWS config
```

### 5. Verify installation

```bash
python scripts/verify_setup.py
```

---

## 🔑 Environment Variables

Create a `.env` file at the root of the project:

```env
# ─── XTB / xAPI ───────────────────────────────────────────────────
XTB_USER_ID=your_xtb_account_id
XTB_PASSWORD=your_xtb_password
XTB_MODE=demo                        # demo | real
XTB_WS_URL=wss://ws.xtb.com/demo     # use wss://ws.xtb.com/real for live

# ─── Trading Parameters ───────────────────────────────────────────
RISK_PER_TRADE_PCT=1.0               # % of capital per trade (1–2)
ATR_SL_MULTIPLIER=2.0                # Stop Loss = ATR × this value
MIN_RR_RATIO=2.0                     # Minimum Risk:Reward ratio
MAX_CONSECUTIVE_LOSSES=3             # Circuit breaker threshold

# ─── Assets ───────────────────────────────────────────────────────
ACTIVE_SYMBOLS=US100,NVDA.US,GOOG.US

# ─── AWS ──────────────────────────────────────────────────────────
AWS_REGION=us-east-1
AWS_TIMESTREAM_DATABASE=xtb_trading
AWS_TIMESTREAM_TABLE_15M=ohlcv_15m
AWS_TIMESTREAM_TABLE_1H=ohlcv_1h
AWS_TIMESTREAM_TABLE_4H=ohlcv_4h
AWS_SNS_ALERT_TOPIC_ARN=arn:aws:sns:us-east-1:123456789:trading-alerts

# ─── Model ────────────────────────────────────────────────────────
MODEL_PATH=models/trained/signal_classifier.pkl
SIGNAL_CONFIDENCE_THRESHOLD=0.65    # Minimum probability to execute

# ─── Logging ──────────────────────────────────────────────────────
LOG_LEVEL=INFO
LOG_FILE=logs/trader.log
```

> **Security:** Never commit `.env` to git. Add it to `.gitignore`. In production, use AWS SSM Parameter Store or Secrets Manager.

---

## ▶️ Running Locally

### Demo mode (paper trading — recommended first)

```bash
# Start the WebSocket listener + signal engine
python main.py --mode demo

# Run only the data listener (no order execution)
python main.py --mode demo --listen-only

# Run backtesting on historical data
python scripts/backtest.py --symbol US100 --start 2023-01-01 --end 2024-01-01

# Train / retrain the ML model
python scripts/train_model.py --symbol US100 --timeframe 1h
```

### Individual components

```bash
# Test WebSocket connection only
python src/connectivity/ws_listener.py --test

# Run feature engineering on a CSV file
python src/features/pipeline.py --input data/US100_1h.csv

# Inspect current open positions
python scripts/inspect_positions.py
```

### Run with Docker (recommended for local parity with AWS)

```bash
docker build -t xtb-trader .
docker run --env-file .env xtb-trader
```

---

## ☁️ AWS Deployment

### 1. Configure AWS CLI

```bash
aws configure
```

### 2. Create Timestream database and tables

```bash
python scripts/aws/setup_timestream.py
```

### 3. Build and push Docker image to ECR

```bash
aws ecr create-repository --repository-name xtb-trader
./scripts/aws/push_to_ecr.sh
```

### 4. Deploy ECS Fargate service

```bash
./scripts/aws/deploy_ecs.sh
```

### 5. Deploy Lambda functions

```bash
cd infra/lambda
./deploy.sh
```

### Infrastructure as Code (optional)

```bash
cd infra/terraform
terraform init
terraform plan
terraform apply
```

---

## 📁 Project Structure

```
xtb-algo-trader/
│
├── main.py                         # Entry point
├── requirements.txt
├── Dockerfile
├── .env.example
│
├── src/
│   ├── connectivity/
│   │   ├── ws_listener.py          # WebSocket listener with auto-reconnect
│   │   ├── xapi_client.py          # xAPI wrapper (auth, commands)
│   │   └── heartbeat.py            # Keep-alive mechanism
│   │
│   ├── data/
│   │   ├── ohlcv_builder.py        # Tick → OHLCV aggregation
│   │   ├── timestream_writer.py    # AWS Timestream persistence
│   │   └── historical_loader.py    # Fetch historical candles via xAPI
│   │
│   ├── features/
│   │   ├── pipeline.py             # Master feature engineering pipeline
│   │   ├── trend.py                # EMA calculations
│   │   ├── momentum.py             # RSI, MACD
│   │   ├── volatility.py           # Bollinger Bands, ATR
│   │   └── volume.py               # Relative volume analysis
│   │
│   ├── models/
│   │   ├── signal_classifier.py    # ML model wrapper
│   │   ├── trainer.py              # Training pipeline + CV
│   │   └── validator.py            # Walk-forward validation
│   │
│   ├── execution/
│   │   ├── order_manager.py        # Open/close/modify orders via xAPI
│   │   ├── position_monitor.py     # Track open positions + trailing stop
│   │   └── risk_calculator.py      # Position sizing, SL/TP computation
│   │
│   └── utils/
│       ├── logger.py
│       ├── notifier.py             # AWS SNS alerts
│       └── circuit_breaker.py      # Consecutive loss protection
│
├── models/
│   └── trained/                    # Serialized .pkl model files
│
├── scripts/
│   ├── backtest.py
│   ├── train_model.py
│   ├── inspect_positions.py
│   ├── verify_setup.py
│   └── aws/
│       ├── setup_timestream.py
│       ├── push_to_ecr.sh
│       └── deploy_ecs.sh
│
├── infra/
│   ├── terraform/                  # IaC for full AWS stack
│   └── lambda/                     # Lambda function handlers
│
├── config/
│   ├── assets.yaml                 # Symbol definitions
│   └── model_params.yaml           # Hyperparameters
│
├── data/                           # Local CSV cache (gitignored)
├── logs/                           # Log files (gitignored)
└── tests/
    ├── test_features.py
    ├── test_risk_calculator.py
    └── test_ws_listener.py
```

---

## 🧪 Backtesting

The backtesting engine uses walk-forward validation to avoid lookahead bias:

```bash
python scripts/backtest.py \
  --symbol US100 \
  --timeframe 1h \
  --start 2022-01-01 \
  --end 2024-12-31 \
  --initial-capital 10000 \
  --report-output reports/us100_backtest.html
```

**Output includes:**
- Total return, Sharpe ratio, max drawdown
- Win rate, profit factor, average R:R
- Equity curve chart
- Trade log with entry/exit reasoning

---

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch: `git checkout -b feature/my-feature`
3. Commit your changes: `git commit -m 'feat: add my feature'`
4. Push to the branch: `git push origin feature/my-feature`
5. Open a Pull Request

Please follow [Conventional Commits](https://www.conventionalcommits.org/) and ensure all tests pass:

```bash
pytest tests/ -v
```

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 📚 References

- [xAPI / X Open Hub Documentation](https://developers.xstore.pro/documentation)
- [xtb-api-python](https://github.com/federico123579/XTBApi)
- [pandas-ta indicators](https://github.com/twopirllc/pandas-ta)
- [scikit-learn Time Series CV](https://scikit-learn.org/stable/modules/cross_validation.html#time-series-split)
- [AWS Timestream Developer Guide](https://docs.aws.amazon.com/timestream/latest/developerguide/)

---

<div align="center">
  Built with ⚙️ for systematic, disciplined trading · <strong>Trade responsibly.</strong>
</div>
