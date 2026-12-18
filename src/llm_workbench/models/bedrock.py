"""AWS Bedrock via boto3. Anthropic uses the Messages API (invoke_model); Meta Llama,
Mistral and Amazon models use the Converse API, which normalizes system prompts, stop
sequences, and the stop reason across models (and handles each model's chat templating
internally).
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import boto3

from llm_workbench.models.base import BaseClient
from llm_workbench.object_types import GenerationRequest, Response, Usage

if TYPE_CHECKING:
    from llm_workbench.config import AWSConfig, LabConfig


_OPTIONAL_CONVERSE_FIELDS = ("stopSequences", "temperature")


class BedrockClient(BaseClient):
    def __init__(self, model_id: str, native: str, aws: "AWSConfig", default_max_tokens: int) -> None:
        super().__init__(model_id)
        self.native = native
        self.max_tokens = default_max_tokens
        self.kind = self._provider_kind(native)
        # Converse inference fields this model rejects (e.g. amazon.ergo rejects stopSequences
        # and temperature); learned on first rejection so later calls skip the failed attempt.
        self.unsupported_fields: set[str] = set()
        session = boto3.Session(profile_name=aws.profile) if aws.profile else boto3.Session()
        self.client = session.client("bedrock-runtime", region_name=aws.region)

    @classmethod
    def from_config(cls, *, model_id: str, native: str, config: "LabConfig") -> "BedrockClient":
        return cls(model_id, native, config.aws, config.default_max_tokens)

    @staticmethod
    def _provider_kind(native: str) -> str:
        n = native.lower()
        if "anthropic" in n or "claude" in n:
            return "anthropic"
        if "meta" in n or "llama" in n:
            return "meta"
        if "mistral" in n:
            return "mistral"
        if "amazon" in n:
            return "amazon"
        raise ValueError(
            f"Unsupported Bedrock model family: {native!r}. "
            "Supported families: anthropic/claude, meta/llama, mistral, amazon."
        )

    def _raw_generate(self, request: GenerationRequest) -> tuple[str, Usage, dict[str, Any] | None]:
        if self.kind == "anthropic":
            return self._anthropic(request)
        return self._converse(request)  # meta, mistral, amazon

    def _anthropic(self, request: GenerationRequest) -> tuple[str, Usage, dict[str, Any] | None]:
        body: dict[str, Any] = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": request.max_tokens or self.max_tokens,
            "messages": [{"role": "user", "content": request.prompt}],
        }
        if request.system:
            body["system"] = request.system
        if request.temperature is not None:
            body["temperature"] = request.temperature
        if request.stop:
            body["stop_sequences"] = request.stop

        params: dict[str, Any] = {"modelId": self.native, "body": json.dumps(body)}
        try:
            resp = self.client.invoke_model(**params)
        except Exception as exc:
            msg = str(exc)
            if "data retention" in msg:  # some models require an explicit trace setting
                params["trace"] = "DISABLED"
                resp = self.client.invoke_model(**params)
            elif "temperature" in msg and "deprecated" in msg:  # newer models reject temperature
                body.pop("temperature", None)
                params["body"] = json.dumps(body)
                resp = self.client.invoke_model(**params)
            else:
                raise
        data = json.loads(resp["body"].read())
        # content is a list of typed blocks; the first isn't guaranteed to be text
        # (reasoning models emit a `thinking` block first, tool use a `tool_use` block),
        # so pull the first text block rather than indexing [0]["text"].
        blocks = data.get("content") or []
        text = next((b["text"] for b in blocks if b.get("type") == "text" and "text" in b), "")
        u = data.get("usage", {})
        usage = Usage.from_in_out(u.get("input_tokens"), u.get("output_tokens"))
        return text, usage, data

    def _converse(self, request: GenerationRequest) -> tuple[str, Usage, dict[str, Any] | None]:
        """Meta Llama, Mistral and Amazon models via the Converse API — one shape for system,
        stop, and stop reason. Converse applies each model's chat template, so we pass the raw
        text."""
        inference: dict[str, Any] = {"maxTokens": request.max_tokens or self.max_tokens}
        if request.temperature is not None:
            inference["temperature"] = request.temperature
        if request.stop:
            inference["stopSequences"] = request.stop
        for name in self.unsupported_fields:
            inference.pop(name, None)
        kwargs: dict[str, Any] = {
            "modelId": self.native,
            "messages": [{"role": "user", "content": [{"text": request.prompt}]}],
            "inferenceConfig": inference,
        }
        if request.system:
            kwargs["system"] = [{"text": request.system}]

        # e.g. amazon.ergo: "This model doesn't support the temperature field". Both fields are
        # best-effort tuning, so drop what the model rejects and retry rather than fail.
        while True:
            try:
                resp = self.client.converse(**kwargs)
                break
            except Exception as exc:
                rejected = next((f for f in _OPTIONAL_CONVERSE_FIELDS
                                 if f in inference and f"support the {f} field" in str(exc)), None)
                if rejected is None:
                    raise
                self.unsupported_fields.add(rejected)
                inference.pop(rejected)
        # content is a list of typed blocks; reasoning models put a `reasoningContent` block
        # before the answer, and an answer can span several text blocks, so join them all.
        blocks = resp.get("output", {}).get("message", {}).get("content", [])
        text = "".join(b["text"] for b in blocks if "text" in b)
        u = resp.get("usage", {})
        usage = Usage(
            input_tokens=u.get("inputTokens"),
            output_tokens=u.get("outputTokens"),
            total_tokens=u.get("totalTokens"),
        )
        return text, usage, resp  # keep the converse dict so _annotate can read stopReason

    def _annotate(self, response: Response) -> Response:
        # Flag output cut off at the token cap. invoke_model (anthropic) reports
        # `stop_reason`, Converse (meta/mistral/amazon) reports `stopReason`; both use "max_tokens".
        if response.error or response.text:
            return response
        raw = response.raw or {}
        if (raw.get("stop_reason") or raw.get("stopReason")) in ("max_tokens", "length"):
            return replace(response, error="truncated before final answer (raise max_tokens)")
        return response
