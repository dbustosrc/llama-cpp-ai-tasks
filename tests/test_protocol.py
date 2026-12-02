"""Decision contracts, including invalid responses a grammar cannot prevent."""

import json

import pytest

from custom_components.llama_cpp_ai_tasks.protocol import decision_schema, parse_decisions

QUESTIONS = {
    "present": {"type": "noul", "instructions": "Is someone present?"},
    "action": {
        "type": "choice",
        "instructions": "Choose",
        "criteria": {"wait": "Wait", "notify": "Notify"},
    },
    "level": {"type": "score", "instructions": "Rate", "criteria": ["low", "medium", "high"]},
}
ANSWERS = {
    "present": {"noul": 0.9},
    "action": {"probabilities": {"notify": 0.8, "wait": 0.2}},
    "level": {"probabilities": [0.1, 0.3, 0.6]},
}


def test_typed_decisions():
    result = parse_decisions(json.dumps({"answers": ANSWERS}), QUESTIONS)
    assert result["present"] == {"type": "noul", "noul": 0.9}
    assert result["action"]["choice"] == "notify"
    assert result["level"]["score"] == pytest.approx(1.5)
    schema = decision_schema(QUESTIONS)
    assert schema["additionalProperties"] is False
    assert schema["properties"]["answers"]["required"] == list(QUESTIONS)


@pytest.mark.parametrize("value", [-0.1, 1.1, True, None, "0.9", float("nan"), float("inf")])
def test_invalid_probability(value):
    with pytest.raises(ValueError):
        parse_decisions(
            json.dumps({"answers": {"present": {"noul": value}}}), {"present": QUESTIONS["present"]}
        )


@pytest.mark.parametrize(
    "answer",
    [
        {"probabilities": {"wait": 0.4, "notify": 0.4}},
        {"probabilities": {"wait": 0.5, "invented": 0.5}},
        {"probabilities": {"wait": 1}},
        {"probabilities": [0.2, 0.8]},
        {"probabilities": {"wait": 0.2, "notify": 0.8}, "choice": "wait"},
    ],
)
def test_invalid_choice(answer):
    with pytest.raises(ValueError):
        parse_decisions(
            json.dumps({"answers": {"action": answer}}), {"action": QUESTIONS["action"]}
        )


@pytest.mark.parametrize(
    "text",
    ["{}", '{"answers":{}}', "```json\n{}\n```", '{"answers":', '{"answers": [], "extra": 1}'],
)
def test_reject_partial_or_non_json(text):
    with pytest.raises(ValueError):
        parse_decisions(text, QUESTIONS)


@pytest.mark.parametrize("probabilities", [[1, 0], [0.2, 0.2, 0.2], [0.2, -0.1, 0.9], {"0": 1}])
def test_invalid_score(probabilities):
    with pytest.raises(ValueError):
        parse_decisions(
            json.dumps({"answers": {"level": {"probabilities": probabilities}}}),
            {"level": QUESTIONS["level"]},
        )


def test_tie_and_boundary_values():
    questions = {"action": QUESTIONS["action"]}
    result = parse_decisions(
        '{"answers":{"action":{"probabilities":{"notify":0.5,"wait":0.5}}}}', questions
    )
    assert result["action"]["choice"] == "wait"
    for value in (0, 1):
        assert (
            parse_decisions(
                json.dumps({"answers": {"present": {"noul": value}}}),
                {"present": QUESTIONS["present"]},
            )["present"]["noul"]
            == value
        )
