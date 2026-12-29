"""Strict parser for `payloadJson` (AC-15).

`json.loads` is not enough: it keeps the last of two equal keys, turns `1.0` and `1e3` into
floats after the text is gone, and lets unpaired surrogates through.
"""

from __future__ import annotations

import json
import re
from enum import StrEnum
from typing import Any

MAX_DEPTH = 64
MAX_INTEGER = 2**53 - 1

_SPACE = re.compile(r"[ \t\n\r]*")
_STRING = re.compile(r'"(?:[^"\\\x00-\x1f]++|\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))*+"')
_NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*+)(\.[0-9]++)?([eE][+-]?[0-9]++)?")
_SURROGATE = re.compile(r"[\ud800-\udfff]")
_WORDS = {"true": True, "false": False, "null": None}


class PayloadProblem(StrEnum):
    NOT_JSON = "NOT_JSON"
    NOT_OBJECT = "NOT_OBJECT"
    DUPLICATE_KEY = "DUPLICATE_KEY"
    NUMBER_FORMAT = "NUMBER_FORMAT"
    INTEGER_RANGE = "INTEGER_RANGE"
    NESTING = "NESTING"
    SURROGATE = "SURROGATE"


_TEXT = {
    PayloadProblem.NOT_JSON: "it is not valid JSON",
    PayloadProblem.NOT_OBJECT: "it must be one JSON object",
    PayloadProblem.DUPLICATE_KEY: "this key appears twice in the same object",
    PayloadProblem.NUMBER_FORMAT: "numbers must be whole, without a fraction or exponent, and not -0",
    PayloadProblem.INTEGER_RANGE: "this number is too large; send it as a string",
    PayloadProblem.NESTING: f"it is nested more than {MAX_DEPTH} levels deep",
    PayloadProblem.SURROGATE: "this string has half of a surrogate pair",
}


class PayloadError(ValueError):
    """The first problem in a payload. `position` counts characters from 0. Never holds payload text."""

    def __init__(self, problem: PayloadProblem, position: int) -> None:
        super().__init__(f"payloadJson was refused at character {position}: {_TEXT[problem]}.")
        self.problem = problem
        self.position = position


def parse_payload(text: str) -> dict[str, Any]:
    """Parse the text of one JSON object, or raise `PayloadError`. Nothing is ever repaired."""
    parser = _Parser(text)
    start = parser.skip(0)
    value, end = parser.value(start, 1)
    end = parser.skip(end)
    if end != len(text):
        raise PayloadError(PayloadProblem.NOT_JSON, end)
    if not isinstance(value, dict):
        raise PayloadError(PayloadProblem.NOT_OBJECT, start)
    return value


class _Parser:
    def __init__(self, text: str) -> None:
        self.text = text

    def skip(self, at: int) -> int:
        match = _SPACE.match(self.text, at)
        return match.end() if match else at

    def value(self, at: int, depth: int) -> tuple[Any, int]:
        char = self.text[at : at + 1]
        if char in ("{", "["):
            if depth > MAX_DEPTH:
                raise PayloadError(PayloadProblem.NESTING, at)
            return self.object(at, depth) if char == "{" else self.array(at, depth)
        if char == '"':
            return self.string(at)
        for word, value in _WORDS.items():
            if self.text.startswith(word, at):
                return value, at + len(word)
        return self.number(at)

    def object(self, at: int, depth: int) -> tuple[dict[str, Any], int]:
        result: dict[str, Any] = {}
        at = self.skip(at + 1)
        if self.text.startswith("}", at):
            return result, at + 1
        while True:
            key_at = at
            key, at = self.string(at)
            if key in result:
                raise PayloadError(PayloadProblem.DUPLICATE_KEY, key_at)
            at = self.skip(self.expect(":", self.skip(at)))
            result[key], at = self.value(at, depth + 1)
            at = self.skip(at)
            if self.text.startswith("}", at):
                return result, at + 1
            at = self.skip(self.expect(",", at))

    def array(self, at: int, depth: int) -> tuple[list[Any], int]:
        result: list[Any] = []
        at = self.skip(at + 1)
        if self.text.startswith("]", at):
            return result, at + 1
        while True:
            item, at = self.value(at, depth + 1)
            result.append(item)
            at = self.skip(at)
            if self.text.startswith("]", at):
                return result, at + 1
            at = self.skip(self.expect(",", at))

    def string(self, at: int) -> tuple[str, int]:
        match = _STRING.match(self.text, at)
        if not match:
            raise PayloadError(PayloadProblem.NOT_JSON, at)
        value: str = json.loads(match.group())
        if _SURROGATE.search(value):
            raise PayloadError(PayloadProblem.SURROGATE, at)
        return value, match.end()

    def number(self, at: int) -> tuple[int, int]:
        match = _NUMBER.match(self.text, at)
        if not match:
            raise PayloadError(PayloadProblem.NOT_JSON, at)
        digits = match.group()
        if match.group(1) or match.group(2) or digits == "-0":
            raise PayloadError(PayloadProblem.NUMBER_FORMAT, at)
        # The length check also keeps int() away from very long texts.
        if len(digits) > 17 or abs(int(digits)) > MAX_INTEGER:
            raise PayloadError(PayloadProblem.INTEGER_RANGE, at)
        return int(digits), match.end()

    def expect(self, char: str, at: int) -> int:
        if not self.text.startswith(char, at):
            raise PayloadError(PayloadProblem.NOT_JSON, at)
        return at + 1
