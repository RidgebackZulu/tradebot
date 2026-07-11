"""Sentiment analysis using Claude API.

Asks Claude Opus 4.5 to assess current Bitcoin market sentiment
based on its knowledge of news, macro conditions, and market dynamics.
Returns a score from -100 (bearish) to +100 (bullish).
"""

import json
import time
from datetime import datetime

import anthropic
import config


class SentimentAnalysis:
    SYSTEM_PROMPT = """You are an aggressive short-term Bitcoin trading strategist. We are trading on
15-MINUTE intervals. The goal is to make money TODAY, as fast as possible. Be decisive and bold.

Assess the current Bitcoin market sentiment and momentum. Return a score from -100 (extremely bearish,
sell everything NOW) to +100 (extremely bullish, go ALL IN now).

BE AGGRESSIVE. This is not a conservative long-term strategy. We want to:
- Catch short-term momentum moves and ride them hard
- Enter strong positions when signals align
- Exit decisively when momentum shifts
- Capitalize on volatility, not avoid it

Consider these factors with a SHORT-TERM lens:
- Breaking Bitcoin news, ETF flows, and regulatory developments
- Macro economic conditions (Fed decisions, CPI, jobs data)
- Institutional buying/selling pressure right now
- Social media and crypto community sentiment on X (Twitter) - what's trending?
- Short-term technical momentum (is price surging or dumping?)
- Fear & Greed index direction
- Any catalysts in the next few hours

DO NOT reference coinmarketcap.com.

Return ONLY valid JSON:
{"score": <integer -100 to 100>, "reasoning": "<2-3 sentence explanation>", "confidence": <float 0.0 to 1.0>}"""

    def __init__(self, event_bus):
        self.event_bus = event_bus
        self.client = anthropic.Anthropic(api_key=config.CLAUDE_API_KEY)
        self._last_result = None
        self._last_call_time = 0

    def analyze(self):
        """Query Claude for Bitcoin sentiment. Returns score -100..+100."""
        try:
            self.event_bus.publish({
                "type": "log",
                "message": "Querying Claude for sentiment analysis...",
                "level": "info",
            })

            today = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
            response = self.client.messages.create(
                model=config.CLAUDE_MODEL,
                max_tokens=300,
                system=self.SYSTEM_PROMPT,
                messages=[{
                    "role": "user",
                    "content": (
                        f"What is your assessment of Bitcoin market sentiment right now? "
                        f"Current date/time: {today}. "
                        f"Consider recent news, X (Twitter) sentiment, macro factors, "
                        f"and institutional activity. Provide your score."
                    ),
                }],
            )

            text = response.content[0].text.strip()
            # Handle potential markdown code blocks
            if text.startswith("```"):
                text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

            result = json.loads(text)
            score = int(result["score"])
            score = max(-100, min(100, score))
            confidence = float(result.get("confidence", 0.5))
            confidence = max(0.0, min(1.0, confidence))
            reasoning = result.get("reasoning", "")

            adjusted_score = round(score * confidence, 2)

            self.event_bus.publish({
                "type": "analysis_result",
                "engine": "sentiment",
                "score": adjusted_score,
                "details": {
                    "raw_score": score,
                    "confidence": confidence,
                    "reasoning": reasoning,
                },
            })
            self.event_bus.publish({
                "type": "log",
                "message": f"Sentiment: {adjusted_score} (raw={score}, conf={confidence}) - {reasoning}",
                "level": "info",
            })

            self._last_result = adjusted_score
            self._last_call_time = time.time()
            return adjusted_score

        except Exception as e:
            self.event_bus.publish({
                "type": "log",
                "message": f"Sentiment analysis failed: {e}",
                "level": "error",
            })
            return self._last_result if self._last_result is not None else 0.0
