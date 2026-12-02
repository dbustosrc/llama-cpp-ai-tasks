"""Typed decision schemas and response validation, independent of Home Assistant."""

import json
import math
from typing import Any


def object_schema(properties: dict[str, Any]) -> dict[str, Any]:
    """Require exactly the specified properties."""
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def decision_schema(questions: dict[str, Any]) -> dict[str, Any]:
    """Ask the LLM for bounded probabilities, deriving choices and scores locally."""
    probability = {"type": "number", "minimum": 0, "maximum": 1}
    answers = {}
    for key, question in questions.items():
        match question["type"]:
            case "noul":
                answer = object_schema({"noul": probability})
            case "choice":
                answer = object_schema(
                    {
                        "probabilities": object_schema(
                            dict.fromkeys(question["criteria"], probability)
                        )
                    }
                )
            case "score":
                count = len(question["criteria"])
                answer = object_schema(
                    {
                        "probabilities": {
                            "type": "array",
                            "items": probability,
                            "minItems": count,
                            "maxItems": count,
                        }
                    }
                )
            case _:
                raise ValueError("Unsupported decision question type")
        answers[key] = answer
    if not answers:
        raise ValueError("At least one question is required")
    return object_schema({"answers": object_schema(answers)})


def _reject_constant(value: str) -> None:
    raise ValueError("Non-finite JSON number")


def parse_json(text: str) -> Any:
    """Reject malformed JSON and non-finite JSON extensions."""
    return json.loads(text, parse_constant=_reject_constant)


def _number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Probability must be a number")
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Probability must be finite and between zero and one")
    return float(value)


def _distribution(values: list[Any]) -> list[float]:
    result = [_number(value) for value in values]
    if not math.isclose(sum(result), 1, rel_tol=0, abs_tol=0.001):
        raise ValueError("Probabilities must sum to one")
    return result


def parse_decisions(text: str, questions: dict[str, Any]) -> dict[str, Any]:
    """Validate every answer; never silently accept partial or invented choices."""
    data = parse_json(text)
    if not isinstance(data, dict) or set(data) != {"answers"}:
        raise ValueError("Decision response must contain only answers")
    answers = data["answers"]
    if not isinstance(answers, dict) or set(answers) != set(questions):
        raise ValueError("Decision response must answer exactly the supplied questions")
    result = {}
    for key, question in questions.items():
        answer = answers[key]
        kind = question["type"]
        expected = "noul" if kind == "noul" else "probabilities"
        if not isinstance(answer, dict) or set(answer) != {expected}:
            raise ValueError("Unexpected decision answer fields")
        if kind == "noul":
            result[key] = {"type": kind, "noul": _number(answer["noul"])}
        elif kind == "choice":
            probabilities = answer["probabilities"]
            labels = list(question["criteria"])
            if not isinstance(probabilities, dict) or set(probabilities) != set(labels):
                raise ValueError("Choice probabilities do not match the offered options")
            values = _distribution([probabilities[label] for label in labels])
            result[key] = {
                "type": kind,
                "choice": labels[max(range(len(values)), key=values.__getitem__)],
                "probabilities": dict(zip(labels, values, strict=True)),
            }
        elif kind == "score":
            values = answer["probabilities"]
            if not isinstance(values, list) or len(values) != len(question["criteria"]):
                raise ValueError("Score probabilities do not match the offered levels")
            values = _distribution(values)
            result[key] = {
                "type": kind,
                "score": sum(i * p for i, p in enumerate(values)),
                "probabilities": values,
            }
        else:
            raise ValueError("Unsupported decision question type")
    return result
