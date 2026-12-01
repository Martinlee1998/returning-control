"""NativeDeepSeek client used by the ALFWorld Flash backend.

Only credential discovery is adapted to an externally configured environment variable.
This module neither logs nor distributes any credentials.
"""
import os
from pathlib import Path


class NativeDeepSeek:
    def __init__(self, config, output_dir, client=None):
        self.config, self.output_dir, self.client = config, Path(output_dir), client
        self.meters = {role: {"decisions": 0, "requests": 0, "tokens_charged": 0, "successful_usage": {}, "failed_reserved_tokens": 0} for role in ("agent", "user")}

    def _client(self):
        if self.client is None:
            from openai import OpenAI
            key = os.environ.get("DEEPSEEK_API_KEY")
            if not key:
                raise RuntimeError("missing_authorized_deepseek_key")
            self.client = OpenAI(api_key=key, base_url="https://api.deepseek.com", max_retries=0, timeout=self.config["request_timeout_seconds"])
        return self.client
