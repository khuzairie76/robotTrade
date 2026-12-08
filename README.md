# robotTrade

AI-assisted trading analysis for **XAUUSD** (gold), built as an experimental personal project.

The application receives market price data, calculates technical indicators, and combines rule-based analysis with responses from a locally hosted DeepSeek model. It provides a **BUY**, **SELL**, or **HOLD** signal together with confidence and reasoning, and falls back to rule-based logic when the AI response is unavailable or cannot be parsed.

> **Disclaimer:** This repository is for educational and experimental purposes only. It does not provide financial advice or guarantee trading performance. Never trade real funds based solely on generated signals. Test thoroughly in a demo environment and manage risk independently.

## Features

- Analyzes 100 recent XAUUSD price bars
- Uses RSI, MACD, and moving-average/trend indicators
- Integrates with DeepSeek through a local Ollama-compatible OpenAI API
- Generates BUY, SELL, or HOLD recommendations
- Includes confidence scores and AI reasoning
- Falls back to deterministic rule-based signal analysis
- Logs requests, analysis results, errors, and server events
- Exposes a local Flask/HTTP API on port `5000`

## Project status

Experimental and under active development. Repository logs show that AI JSON responses can be incomplete or fail to parse, in which case the system intentionally uses its rule-based fallback.

## Repository contents

- `deepseek_trader.log` — development server and trading-analysis logs

Additional application files may be available in future updates.

## How it works

1. The server receives recent XAUUSD price data.
2. Technical indicators such as RSI and MACD are calculated.
3. Price and indicator context are sent to the DeepSeek model through a local API.
4. The project attempts to extract a structured JSON trade signal.
5. If parsing fails, rule-based signal scoring returns a HOLD or BUY/SELL fallback.

## Example analysis flow

```text
100 price bars
  -> RSI / MACD / trend analysis
  -> Local DeepSeek model
  -> BUY, SELL, or HOLD
  -> Confidence and reasoning
  -> Rule-based fallback if JSON is invalid
```

## Configuration

The repository logs indicate the following example configuration:

```text
DeepSeek model: deepseek-r1:7b
Ollama API: http://localhost:11434/v1
Trading server port: 5000
```

Depending on the implementation, environment variables or a local configuration file may be used for API URLs, model names, indicators, and confidence thresholds.

## Running locally

No complete setup instructions are currently documented in the repository. Before running this project, you should separately verify whether local source files are present and document the required Python dependencies.

A typical setup would require:

1. Python 3
2. Ollama or another compatible local OpenAI API server
3. The `deepseek-r1:7b` model, or a compatible replacement
4. Required Python dependencies

Example service start for an Ollama-compatible server:

```bash
ollama serve
ollama pull deepseek-r1:7b
```

Then start the trading server from the repository directory once its entry-point file and dependencies are identified:

```bash
python app.py
```

> The repository currently exposes this server on port `5000` in the development log. Do not expose it publicly without authentication and proper security controls.

## API endpoints observed in logs

These endpoints appear in repository logs:

- `POST /api/analyze` — submit market data for analysis
- `GET /api/health` — check server and model health

Endpoint request and response schemas should be documented alongside the application source code before production use.

## Limitations

- Experimental rather than production trading software
- AI output may be incomplete or malformed
- Local model availability is required for AI-based analysis
- Historical demonstrations do not establish future profitability
- No verification of execution or broker integration is included
- `deepseek_trader.log` contains development activity and should not be treated as proof of trading results

## Risk management

When extending this project:

- Keep the system in demo or paper-trading mode initially
- Require independent validation of generated signals
- Add position sizing and maximum-loss controls
- Log every decision, market input, and model response
- Backtest against realistic spread, slippage, and transaction costs
- Include kill switches and manual approval for live execution
- Never expose trading controls without authentication

## Development ideas

- Publish a complete source layout and requirements file
- Add automated tests for response parsing and fallback logic
- Add a reproducible setup script
- Introduce paper-trading and backtesting modes
- Compare AI signals against baseline technical strategies
- Add dashboards for signal quality and model performance
- Move secrets and runtime settings into environment variables
- Remove or protect sensitive development logs

## Author

**Nur Khuzairie Zakwan**

- Portfolio: https://khuzairie76.github.io/khuzairie76/
- GitHub: https://github.com/khuzairie76
- LinkedIn: https://linkedin.com/in/khuzairie

## License

No license is currently specified. A license should be added before adopting or redistributing this project.
