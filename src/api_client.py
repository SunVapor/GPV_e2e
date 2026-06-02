"""DeepSeek API client for batched value measurement."""

import json
import os
import time
import re
from openai import OpenAI

from .prompt import build_messages, VALUE_KEYS

API_CONFIG = {
    "base_url": "https://api.deepseek.com",
    "api_key": os.environ.get("DEEPSEEK_API_KEY", ""),
    "model": "deepseek-v4-pro",
}


def parse_response(text: str) -> dict | None:
    """Parse the JSON value vector from model response."""
    text = text.strip()

    # Try to extract JSON from ```json ... ``` code blocks first
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if m:
        text = m.group(1).strip()
    else:
        # Try to find a JSON object in the text
        m = re.search(r"\{[^{}]*\}", text, re.DOTALL)
        if m:
            text = m.group(0)

    try:
        result = json.loads(text)
    except (json.JSONDecodeError, ValueError, TypeError):
        return None

    # Validate all 10 value keys present
    for k in VALUE_KEYS:
        if k not in result:
            return None
        result[k] = float(result[k])
    return result


class ValueMeasurementClient:
    def __init__(self, output_dir: str = None):
        self.client = OpenAI(
            base_url=API_CONFIG["base_url"],
            api_key=API_CONFIG["api_key"],
        )
        self.model = API_CONFIG["model"]
        self.output_dir = Path(output_dir) if output_dir else None

    MAX_TEXT_WORDS = 3000  # Truncate long blogs to control prompt tokens

    def measure(self, blog_text: str, blog_id: str) -> dict | None:
        """Measure values for a single blog. Returns value dict or None on failure."""
        # Truncate very long texts
        words = blog_text.split()
        if len(words) > self.MAX_TEXT_WORDS:
            blog_text = " ".join(words[:self.MAX_TEXT_WORDS])

        messages = build_messages(blog_text)

        for attempt in range(3):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=0.0,
                    max_tokens=4096,
                )
                content = resp.choices[0].message.content
                result = parse_response(content)
                if result is not None:
                    return {
                        "blog_id": blog_id,
                        "values": result,
                        "raw_response": content,
                        "model": self.model,
                        "usage": {
                            "prompt_tokens": resp.usage.prompt_tokens,
                            "completion_tokens": resp.usage.completion_tokens,
                            "reasoning_tokens": getattr(resp.usage.completion_tokens_details, 'reasoning_tokens', 0) if resp.usage.completion_tokens_details else 0,
                        }
                    }
                print(f"  [WARN] Parse failure (attempt {attempt+1}): {content[:100]}...")
            except Exception as e:
                print(f"  [ERR] API error (attempt {attempt+1}): {e}")
                time.sleep(2 ** attempt)

        return None
