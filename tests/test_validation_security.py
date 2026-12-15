# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded validation regressions and offline OpenAI-client compatibility checks."""
from fractions import Fraction
from typing import Annotated
import unittest

import httpx
from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError
from typing_extensions import TypedDict


class ValidationSecurityTest(unittest.TestCase):
    def test_json_extra_key_constraints_are_enforced(self):
        class Model(BaseModel):
            model_config = ConfigDict(extra="allow")
            __pydantic_extra__: dict[Annotated[str, Field(pattern=r"^x_")], int]

        self.assertEqual(Model.model_validate_json('{"x_valid":1}').__pydantic_extra__,
                         {"x_valid": 1})
        with self.assertRaises(ValidationError):
            Model.model_validate_json('{"invalid":1}')

    def test_extra_field_cannot_overwrite_validated_alias(self):
        class Record(TypedDict):
            __pydantic_config__ = ConfigDict(extra="allow")
            value: Annotated[int, Field(alias="input_value")]

        adapter = TypeAdapter(Record)
        self.assertEqual(adapter.validate_python({"input_value": 7})["value"], 7)
        try:
            result = adapter.validate_python({"input_value": 7, "value": "unvalidated"})
        except ValidationError:
            return
        self.assertEqual(result["value"], 7)

    def test_fraction_exponent_is_bounded(self):
        adapter = TypeAdapter(Fraction)
        self.assertEqual(adapter.validate_python("1e2"), Fraction(100))
        # Just above the documented limit: bounded and inexpensive even before the fix.
        with self.assertRaises(ValidationError):
            adapter.validate_python("1e4301")

    def test_v1_dataclass_internal_flag_cannot_skip_validation(self):
        from pydantic.v1 import ValidationError as V1ValidationError
        from pydantic.v1.dataclasses import dataclass

        @dataclass(config={"extra": "allow"})
        class Record:
            value: int

        self.assertEqual(Record(value="7").value, 7)
        with self.assertRaises(V1ValidationError):
            Record(value="not an integer", __pydantic_initialised__=True)

    def test_openai_chat_response_and_usage_remain_compatible(self):
        def handler(request):
            self.assertEqual(request.url.path, "/v1/chat/completions")
            return httpx.Response(200, json={
                "id": "trial", "object": "chat.completion", "created": 0,
                "model": "offline-fixture", "choices": [{"index": 0,
                    "message": {"role": "assistant", "content": '{"relations": []}'},
                    "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7},
            })

        with OpenAI(api_key="offline-fixture", base_url="http://fixture.invalid/v1",
                    http_client=httpx.Client(transport=httpx.MockTransport(handler))) as client:
            response = client.chat.completions.create(model="offline-fixture",
                messages=[{"role": "user", "content": "Extract propositions"}],
                response_format={"type": "json_object"})
        self.assertEqual(response.choices[0].message.content, '{"relations": []}')
        self.assertEqual(response.usage.model_dump()["total_tokens"], 7)


if __name__ == "__main__":
    unittest.main()
