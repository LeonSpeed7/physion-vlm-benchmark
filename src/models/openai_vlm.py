import base64
import io
import os

from openai import OpenAI

from config import (
    MAX_TOKENS_OPENAI,
    OPENAI_SEED,
    TEMPERATURE_MULTI_SAMPLE,
    TEMPERATURE_SINGLE_SAMPLE,
)
from models.base import VLMModel


def _encode_image(img) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


class OpenAIVLM(VLMModel):
    """Wraps an OpenAI chat model behind the VLMModel interface used by eval.py.

    Consumes the chat-style `messages` produced by prompts.build_messages
    ({"type": "image", "image": PIL.Image} / {"type": "text", "text": ...}) and
    translates them into OpenAI's image_url content format.
    """

    def __init__(self, model: str = "gpt-4o", max_tokens: int = MAX_TOKENS_OPENAI):
        self.model = model
        self.name = model
        self.max_tokens = max_tokens
        self.client = None
        # Set after each generate() call -- OpenAI's own signal that their backend config
        # changed under you (which is what actually breaks determinism, seed or not). eval.py
        # records this per item so a reproducibility break is auditable, not just suspected.
        self.last_system_fingerprint = None
        # Token usage for the most recent generate() call, straight from OpenAI's own response
        # (no estimation). For n_samples>1, completion_tokens is the sum across all samples in
        # that one API call (OpenAI doesn't break it out per-choice), matching how latency_s
        # already represents the whole multi-sample call, not a single sample.
        self.last_usage = None

    def load(self) -> None:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY environment variable is not set")
        self.client = OpenAI(api_key=api_key)

    def _to_openai_content(self, content: list) -> list:
        out = []
        for item in content:
            if item["type"] == "image":
                b64 = _encode_image(item["image"])
                out.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                    }
                )
            else:
                out.append({"type": "text", "text": item["text"]})
        return out

    def generate(self, messages: list, n_samples: int = 1) -> list[str]:
        openai_messages = [
            {"role": m["role"], "content": self._to_openai_content(m["content"])}
            for m in messages
        ]
        # temperature=0 for single-sample calls (zero_shot/cot/few_shot) so results are
        # as close to deterministic as the API allows -- differences
        # then reflect the prompting technique, not sampling noise. self_consistency
        # (n_samples>1) needs temperature>0, since identical greedy samples would make
        # majority voting pointless.
        kwargs = (
            {"temperature": TEMPERATURE_MULTI_SAMPLE}
            if n_samples > 1
            else {"temperature": TEMPERATURE_SINGLE_SAMPLE}
        )
        if n_samples > 1:
            kwargs["n"] = n_samples
        response = self.client.chat.completions.create(
            model=self.model,
            messages=openai_messages,
            max_completion_tokens=self.max_tokens,
            seed=OPENAI_SEED,
            **kwargs,
        )
        self.last_system_fingerprint = response.system_fingerprint
        self.last_usage = (
            {
                "input_tokens": response.usage.prompt_tokens,
                "output_tokens": response.usage.completion_tokens,
            }
            if response.usage
            else None
        )
        return [choice.message.content for choice in response.choices]
