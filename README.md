# Bitcoin (or Any Topic) Market Intelligence Crew

Automated CrewAI pipeline that fetches fresh articles for any topic (e.g. “BTC market”), summarizes them, synthesizes the insights, and produces a trading-style recommendation (buy / sell / hold) for today.

## Setup

1. **Install dependencies**

   ```bash
   cd "/Users/hey/Documents/Cursor Projects/Practice Projects/Vibe coding with zaman"
   pip install -r requirements.txt
   ```

2. **Configure environment**

   ```
   OPENAI_API_KEY=sk-...
   SERPAPI_API_KEY=...
   ```

   Store both keys in `.env` (already created) or export them in your shell.

## Run

```bash
python main.py --topic "BTC market"
```

Optional: pass `--model gpt-4.1-mini` (or any compatible OpenAI chat model) to override the default `gpt-4o`.

## Output

The script prints:

- Summary: synthesis of recent coverage
- Recommendation: buy / sell / hold (or similar)
- Rationale: short justification
- Confidence: 0.0–1.0 score

You can reuse the same pipeline for any topic, not only crypto. Just change the `--topic` flag.

